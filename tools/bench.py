"""Benchmark the current decision data at two deployment sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
    python tools/bench.py --scale both

The script rebuilds a deterministic workload, restores the decision data from
its bytes, scores the queries and prints quality and size next to the
acceptance thresholds.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from repfactor import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.80
SIZE_MAX = 192

SCENES = {
    "small": {"entities": 9, "per_entity": 40, "qn": 90, "noise": 0.02},
    "large": {"entities": 180, "per_entity": 4, "qn": 220, "noise": 0.02},
}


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

def run(scale, seed):
    options = dict(SCENES[scale])
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    passed = quality >= QUALITY_MIN and len(data) <= SIZE_MAX
    print(
        "scale=%-5s entities=%3d samples=%4d queries=%3d quality=%.4f (min %.2f) "
        "size=%4d bytes (max %d) pass=%s"
        % (
            scale,
            options["entities"],
            len(workload["samples"]),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            passed,
        )
    )
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description="decision data benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args(argv)
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
