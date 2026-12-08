"""Global compact decision profile for replication-factor verdicts.

The verdict is a single threshold rule over the six review features; the
library (entity) id carries no label signal -- the same feature vector is
judged by the same rule in every library.  The old implementation instead
built a per-entity profile table with a hard capacity of ten entities:
only the first ten entities seen in the stream ever got a profile and
``score`` answered every other entity with the fixed constant ``0``.
When the fleet grew to hundreds of libraries with a handful of rows each,
most queries fell back to that constant answer and balanced accuracy
collapsed to roughly 0.5, while the serialized table stayed near 140
bytes.

This module fits one compact depth-limited threshold tree over the *whole*
review stream (all entities) and optionally sharpens its thresholds by
coordinate ascent on training balanced accuracy.  The on-disk artifact is a
deterministic tag-per-node byte encoding of that one tree, so its size is
bounded by the tree shape (well under the 192-byte budget) and does not
grow with the number of libraries or review rows.
"""

from __future__ import annotations

HEADER = b"PF2"

# Acceptance budget is 192 bytes; a depth-3 binary tree encodes to at most
# HEADER + 7 internal nodes * 3 bytes + 8 leaves * 2 bytes = 41 bytes.
MAX_DEPTH = 3
MIN_LEAF = 2
MAX_THRESHOLD = 255

# Node tuples share the wire tags:
#   leaf:     (0, label)
#   internal: (1, feature, threshold, left, right)
LEAF_TAG = 0
NODE_TAG = 1


def _impurity(positives, total):
    if total == 0:
        return 0.0
    p = positives / total
    q = 1.0 - p
    return 1.0 - (p * p + q * q)


def _leaf_label(positives, total):
    # Ties go to the positive class, matching the original profile leaves.
    return 1 if positives * 2 >= total else 0


def _best_split(rows, feature_count):
    """Best Gini-gain threshold boundary over all features.

    Candidate thresholds are observed feature values that separate two
    distinct sorted values; the split routes ``feature <= threshold`` left.
    Iteration order (features ascending, thresholds ascending) plus the
    strict-gain update makes the choice fully deterministic.
    """
    total = len(rows)
    total_pos = sum(1 for _feats, label in rows if label)
    base = _impurity(total_pos, total)
    best = None  # (gain, feature, threshold)
    for feature in range(feature_count):
        ordered = sorted((feats[feature], label) for feats, label in rows)
        left_total = 0
        left_pos = 0
        for index in range(total - 1):
            value, label = ordered[index]
            left_total += 1
            left_pos += label
            if ordered[index + 1][0] == value:
                continue
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _impurity(left_pos, left_total)
                + right_total * _impurity(right_pos, right_total)
            ) / total
            gain = base - weighted
            if gain > (best[0] if best is not None else 0.0) + 1e-12:
                best = (gain, feature, value)
    if best is None:
        return None
    _gain, feature, threshold = best
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    return feature, threshold, left, right


def _grow(rows, depth, feature_count):
    """Grow a mutable list-form tree (see module docstring for tags)."""
    labels = {label for _feats, label in rows}
    positives = sum(1 for _feats, label in rows if label)
    if depth >= MAX_DEPTH or len(labels) < 2 or len(rows) < 2 * MIN_LEAF:
        return [LEAF_TAG, _leaf_label(positives, len(rows))]
    split = _best_split(rows, feature_count)
    if split is None:
        return [LEAF_TAG, _leaf_label(positives, len(rows))]
    feature, threshold, left_rows, right_rows = split
    return [
        NODE_TAG,
        feature,
        threshold,
        _grow(left_rows, depth + 1, feature_count),
        _grow(right_rows, depth + 1, feature_count),
    ]


def _walk(node, feats):
    while node[0] == NODE_TAG:
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return int(node[1])


def _collect_leaves(node, leaves):
    if node[0] == LEAF_TAG:
        leaves.append(node)
    else:
        _collect_leaves(node[3], leaves)
        _collect_leaves(node[4], leaves)


def _balanced_accuracy(tree, rows, leaf_index=None):
    """Route rows, re-majority every leaf, and return balanced accuracy.

    ``leaf_index`` may be a precomputed ``id(leaf) -> index`` map so a
    threshold sweep over the fixed topology does not rebuild it per trial.
    """
    if leaf_index is None:
        leaves = []
        _collect_leaves(tree, leaves)
        leaf_index = {id(leaf): i for i, leaf in enumerate(leaves)}
    leaf_count = len(leaf_index)
    positives = [0] * leaf_count
    totals = [0] * leaf_count
    row_leaf = [0] * len(rows)

    for row_index, (feats, label) in enumerate(rows):
        node = tree
        while node[0] == NODE_TAG:
            _tag, feature, threshold, left, right = node
            node = left if feats[feature] <= threshold else right
        leaf_id = leaf_index[id(node)]
        row_leaf[row_index] = leaf_id
        totals[leaf_id] += 1
        positives[leaf_id] += label

    leaf_pred = [_leaf_label(positives[i], totals[i]) for i in range(leaf_count)]

    tp = fp = tn = fn = 0
    for row_index, (_feats, real) in enumerate(rows):
        pred = leaf_pred[row_leaf[row_index]]
        if pred and real:
            tp += 1
        elif pred and not real:
            fp += 1
        elif real:
            fn += 1
        else:
            tn += 1
    if tp + fn == 0 or tn + fp == 0:
        return 0.0
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def _assign_leaf_labels(tree, rows):
    """Re-majority leaf node labels against ``rows`` and mutate them in place."""
    leaves = []
    _collect_leaves(tree, leaves)
    leaf_index = {id(leaf): i for i, leaf in enumerate(leaves)}
    positives = [0] * len(leaves)
    totals = [0] * len(leaves)
    for feats, label in rows:
        node = tree
        while node[0] == NODE_TAG:
            _tag, feature, threshold, left, right = node
            node = left if feats[feature] <= threshold else right
        leaf_id = leaf_index[id(node)]
        totals[leaf_id] += 1
        positives[leaf_id] += label
    for i, leaf in enumerate(leaves):
        leaf[1] = _leaf_label(positives[i], totals[i])


def _refine_thresholds(tree, rows, passes=3):
    """Coordinate-ascent sharpening of every split threshold.

    Topology and features stay fixed; each threshold is swept over all byte
    values and kept if it raises training balanced accuracy.  Ascending
    sweep with strict improvement gives deterministic tie handling.
    """
    internals = []

    def collect(node):
        if node[0] == NODE_TAG:
            internals.append(node)
            collect(node[3])
            collect(node[4])

    collect(tree)
    leaves = []
    _collect_leaves(tree, leaves)
    leaf_index = {id(leaf): i for i, leaf in enumerate(leaves)}

    best_ba = _balanced_accuracy(tree, rows, leaf_index)
    for _ in range(passes):
        changed = False
        for node in internals:
            current = node[2]
            best_threshold = current
            local_best = best_ba
            for threshold in range(MAX_THRESHOLD + 1):
                node[2] = threshold
                ba = _balanced_accuracy(tree, rows, leaf_index)
                if ba > local_best:
                    local_best = ba
                    best_threshold = threshold
            node[2] = best_threshold
            if best_threshold != current:
                changed = True
            best_ba = local_best
        if not changed:
            break
    _assign_leaf_labels(tree, rows)  # freeze-ready labels for final thresholds
    return tree


def _freeze(node):
    """Convert mutable list nodes to the canonical tuple representation."""
    if node[0] == LEAF_TAG:
        return (LEAF_TAG, int(node[1]))
    return (
        NODE_TAG,
        int(node[1]),
        int(node[2]),
        _freeze(node[3]),
        _freeze(node[4]),
    )


def fit(samples):
    """Fit one global compact tree from all ``(entity, features, label)`` rows."""
    rows = []
    for _entity, feats, label in samples:
        rows.append((tuple(int(value) for value in feats), 1 if int(label) else 0))
    if not rows:
        return {"tree": (LEAF_TAG, 0)}
    feature_count = len(rows[0][0])
    tree = _grow(rows, 0, feature_count)
    if len({label for _feats, label in rows}) > 1:
        tree = _refine_thresholds(tree, rows)
    return {"tree": _freeze(tree)}


def score(model, queries):
    """Return one deterministic 0/1 verdict per query, in query order."""
    tree = model["tree"]
    verdicts = []
    for _entity, feats in queries:
        features = tuple(int(value) for value in feats)
        verdicts.append(_walk(tree, features))
    return verdicts


def _write(node, out):
    tag = node[0]
    out.append(int(tag))
    if tag == LEAF_TAG:
        out.append(int(node[1]) & 0x01)
        return
    _tag, feature, threshold, left, right = node
    out.append(int(feature) & 0xFF)
    out.append(int(threshold) & 0xFF)
    _write(left, out)
    _write(right, out)


def serialize(model):
    """Canonical byte encoding of the decision tree."""
    body = bytearray(HEADER)
    _write(model["tree"], body)
    return bytes(body)


def _read(data, pos):
    tag = data[pos]
    if tag == LEAF_TAG:
        return (LEAF_TAG, data[pos + 1] & 0x01), pos + 2
    if tag != NODE_TAG:
        raise ValueError("bad profile node tag")
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read(data, pos + 3)
    right, pos = _read(data, pos)
    return (NODE_TAG, feature, threshold, left, right), pos


def deserialize(data):
    """Inverse of :func:`serialize`; rejects truncated or trailing bytes."""
    data = bytes(data)
    if not data.startswith(HEADER):
        raise ValueError("bad profile header")
    tree, pos = _read(data, len(HEADER))
    if pos != len(data):
        raise ValueError("trailing bytes")
    return {"tree": tree}
