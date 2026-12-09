"""Local benchmark for the EDR behavior matcher.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from edrsig import deserialize, fit, score, serialize  # noqa: E402

SCALES = {
    "small": dict(seed=7, vocab=12, count=320, probes=200, template_pool=4),
    "large": dict(seed=7, vocab=200, count=1600, probes=300),
}


def _workload_module():
    spec = importlib.util.spec_from_file_location(
        "_bench_workload", _ROOT / "tests" / "test_public.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(scale):
    options = dict(SCALES[scale])
    work = _workload_module()
    data = work.make_workload(**options)
    payload = serialize(fit(data["samples"]))
    preds = score(deserialize(payload), data["queries"])
    quality = work.quality_of(preds, data["truth"])
    quality_ok = quality >= work.QUALITY_MIN
    size_ok = len(payload) <= work.SIZE_MAX
    print("scale=%s windows=%d probes=%d kinds=%d"
          % (scale, len(data["samples"]), len(data["queries"]), options["vocab"]))
    print("quality=%.4f min=%s %s" % (quality, work.QUALITY_MIN, "ok" if quality_ok else "FAIL"))
    print("size=%d max=%s %s" % (len(payload), work.SIZE_MAX, "ok" if size_ok else "FAIL"))
    print("verdict=%s" % ("PASS" if (quality_ok and size_ok) else "FAIL"))
    return 0 if (quality_ok and size_ok) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="print detection F1 and snapshot size")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    raise SystemExit(main())