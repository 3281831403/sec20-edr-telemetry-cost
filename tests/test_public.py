"""Public acceptance tests for sec20-edr-telemetry-cost."""

from __future__ import annotations

import random

from edrsig import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 1024

CORE = (1, 2, 4)


def make_workload(seed, vocab=200, count=1600, probes=300, template_pool=None,
                  attack_rate=0.5, shuffle=False):
    rng = random.Random(seed)
    pool = [kind for kind in range(vocab) if kind not in CORE]
    extras = len(pool) if template_pool is None else min(template_pool, len(pool))
    candidates = pool[:extras]
    samples = []
    for _ in range(count):
        attack = rng.random() < attack_rate
        if attack:
            events = list(CORE) + rng.sample(candidates, 3)
        else:
            events = rng.sample(pool, rng.randint(3, 6))
        samples.append({"events": sorted(events), "label": 1 if attack else 0})
    queries = []
    truth = []
    for _ in range(probes):
        attack = rng.random() < attack_rate
        if attack:
            events = list(CORE) + rng.sample(candidates, 3)
        else:
            events = rng.sample(pool, rng.randint(3, 6))
        queries.append({"events": sorted(events)})
        truth.append(1 if attack else 0)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = 0
    for pred, actual in zip(preds, truth):
        if int(pred) and int(actual):
            tp += 1
        elif int(pred):
            fp += 1
        elif int(actual):
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def check_output(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(seed, **options):
    workload = make_workload(seed, **options)
    payload = serialize(fit(workload["samples"]))
    preds = score(deserialize(payload), workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload


def assert_balanced(seed, **options):
    quality, size, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


CASES = {
    "open_pool": dict(seed=251, vocab=200, count=1600, probes=300),
    "huge_pool": dict(seed=352, vocab=260, count=1800, probes=300),
    "mid_pool": dict(seed=453, vocab=160, count=1400, probes=260),
    "rebuild": dict(seed=554, vocab=180, count=1500, probes=280),
    "shuffled_rows": dict(seed=655, vocab=220, count=1700, probes=300, shuffle=True),
}


def test_open_pool():
    assert_balanced(**CASES["open_pool"])


def test_huge_pool():
    assert_balanced(**CASES["huge_pool"])


def test_mid_pool():
    assert_balanced(**CASES["mid_pool"])


def test_rebuild_is_deterministic():
    first = measure(**CASES["rebuild"])
    second = measure(**CASES["rebuild"])
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(**CASES["rebuild"])


def test_shuffled_rows():
    assert_balanced(**CASES["shuffled_rows"])