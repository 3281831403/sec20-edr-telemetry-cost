"""EDR behavior matcher (current build).

Attack behaviour is learned as a *core* of event kinds rather than as one exact
signature per training window.  A kind joins the core when it shows up in almost
every attack window while staying rare in benign windows; the volatile events
that make each attack window look unique are ignored.  A window is reported when
it contains every core kind, so an attack that carries one extra (or different)
event still matches.

Because the snapshot only stores the core kinds, its size depends on the number
of stable core kinds instead of the number of training windows or the size of
the event vocabulary, which keeps the resident footprint bounded on the device.
"""

from __future__ import annotations

import struct

_MAGIC = b"ED1"

# A core kind must appear in at least this fraction of attack windows ...
_POS_MIN = 0.8
# ... and in at most this fraction of benign windows.
_NEG_MAX = 0.05


def _event_set(events):
    return {int(v) for v in events}


def fit(samples):
    if not samples:
        raise ValueError("samples are required")

    attack_windows = []
    benign_count = 0
    attack_hits = {}
    benign_hits = {}

    for item in samples:
        kinds = _event_set(item["events"])
        if int(item["label"]):
            attack_windows.append(kinds)
            for kind in kinds:
                attack_hits[kind] = attack_hits.get(kind, 0) + 1
        else:
            benign_count += 1
            for kind in kinds:
                benign_hits[kind] = benign_hits.get(kind, 0) + 1

    if not attack_windows:
        return {"core": []}

    attack_total = len(attack_windows)
    core = []
    for kind, hits in attack_hits.items():
        pos_rate = hits / attack_total
        neg_rate = benign_hits.get(kind, 0) / benign_count if benign_count else 0.0
        if pos_rate >= _POS_MIN and neg_rate <= _NEG_MAX:
            core.append(kind)

    return {"core": sorted(core)}


def score(model, queries):
    core = set(model["core"])
    out = []
    for query in queries:
        kinds = _event_set(query["events"])
        out.append(1 if core and core.issubset(kinds) else 0)
    return out


def serialize(model):
    core = model["core"]
    body = struct.pack("<%dH" % len(core), *core) if core else b""
    return _MAGIC + struct.pack("<B", len(core)) + body


def deserialize(data):
    head = len(_MAGIC) + 1
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    width = data[len(_MAGIC)]
    span = 2 * width
    if len(data) != head + span:
        raise ValueError("truncated snapshot")
    values = struct.unpack("<%dH" % width, data[head:]) if width else ()
    return {"core": list(values)}
