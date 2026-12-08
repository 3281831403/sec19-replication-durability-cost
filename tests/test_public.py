"""Public acceptance tests for sec19-replication-durability-cost (multi-objective)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _candidate in (
    _HERE.parents[1] / "src",
    _HERE.parents[2] / "sec19-replication-durability-cost" / "src",
):
    if (_candidate / "repfactor" / "__init__.py").is_file():
        sys.path.insert(0, str(_candidate))
        break

import repfactor as mod  # noqa: E402

QUALITY_MIN = 0.80
SIZE_MAX = 192


FEATURES = 6


def make_workload(seed, entities=120, per_entity=5, qn=160, noise=0.02, shift=0, dup=0):
    """Deterministic workload: per-entity rows, query rows and ground truth."""
    rng = random.Random(seed)

    def label(feats):
        if feats[1] >= t1 and feats[2] >= t2:
            return 1
        return 1 if feats[0] >= t3 else 0

    probes = [tuple(rng.randrange(256) for _ in range(FEATURES)) for _ in range(200)]
    t1 = t2 = t3 = 0
    for _attempt in range(60):
        t1 = rng.randint(70, 150)
        t2 = rng.randint(80, 170)
        t3 = rng.randint(60, 140)
        rate = sum(label(probe) for probe in probes) / len(probes)
        if 0.38 <= rate <= 0.62:
            break

    def draw():
        feats = tuple((rng.randrange(256) + shift) % 256 for _ in range(FEATURES))
        truth = label(feats)
        if rng.random() < noise:
            truth = 1 - truth
        return feats, truth

    samples = []
    for entity in range(entities):
        for _ in range(per_entity):
            feats, value = draw()
            samples.append((entity + 1, feats, value))
    for index in range(min(dup, len(samples))):
        samples.append(samples[index])
    queries = []
    truth = []
    while len(queries) < qn or len(set(truth)) < 2:
        entity = rng.randrange(entities) + 1
        feats, value = draw()
        queries.append((entity, feats))
        truth.append(value)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """balanced accuracy, in [0, 1]."""
    if len(preds) != len(truth):
        return 0.0
    tp = fp = tn = fn = 0
    for pred, real in zip(preds, truth):
        pred = 1 if pred else 0
        real = 1 if real else 0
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


def _evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"])
    assert all(pred in (0, 1) for pred in preds)
    assert mod.score(restored, workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data), workload, model, restored


def _check(seed, **kwargs):
    quality, size, workload = _evaluate(seed, **kwargs)[:3]
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    return quality, size, workload


def test_public_many_entities_tradeoff():
    quality, size, workload = _check(101, **{'entities': 120, 'per_entity': 5, 'qn': 160})
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    assert len(workload["samples"]) > len(workload["queries"])
    assert len({entity for entity, _feats in workload["queries"]}) > 10


def test_public_roundtrip_keeps_decisions():
    quality, size, workload, model, restored = _evaluate(113, **{'entities': 90, 'per_entity': 6, 'qn': 140})
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])


def test_public_bytes_are_stable():
    quality, size, workload, model, restored = _evaluate(127, **{'entities': 64, 'per_entity': 8, 'qn': 120})
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    assert mod.serialize(restored) == mod.serialize(model)


def test_public_two_deployment_sizes():
    for seed, kwargs in (
        (139, {"entities": 200, "per_entity": 3, "qn": 180}),
        (149, {"entities": 40, "per_entity": 12, "qn": 140}),
    ):
        quality, size, workload, model, restored = _evaluate(seed, **kwargs)
        assert quality >= QUALITY_MIN
        assert size <= SIZE_MAX


def test_public_noisy_rows():
    quality, size, workload = _check(157, **{'entities': 80, 'per_entity': 5, 'qn': 120, 'noise': 0.04})
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
