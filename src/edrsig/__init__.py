"""EDR behavior matcher.

The previous build memorised every exact attack window (its full sorted event
set) and only reported windows identical to a remembered one.  That missed any
variant carrying one extra event, and the resident snapshot grew with the
number of distinct attack windows and the event vocabulary.

This build learns the small set of marker events: kinds present in nearly all
attack windows and nearly absent from benign ones.  A new window is reported
when it contains every marker.  The snapshot stores only the markers, so its
size stays constant as the vocabulary and window count grow.
"""

from __future__ import annotations

import struct

_MAGIC = b"ED1"

# A kind becomes a marker when it shows up in at least _ATTACK_MIN of the
# attack windows and at most _BENIGN_MAX of the benign ones.
_ATTACK_MIN = 0.95
_BENIGN_MAX = 0.05


def _event_set(events):
    return {int(v) for v in events}


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    attack_counts = {}
    benign_counts = {}
    n_attack = 0
    n_benign = 0
    for item in samples:
        events = _event_set(item["events"])
        if int(item["label"]):
            n_attack += 1
            counts = attack_counts
        else:
            n_benign += 1
            counts = benign_counts
        for value in events:
            counts[value] = counts.get(value, 0) + 1
    markers = []
    if n_attack:
        for value, count in attack_counts.items():
            if count < _ATTACK_MIN * n_attack:
                continue
            if benign_counts.get(value, 0) > _BENIGN_MAX * n_benign:
                continue
            markers.append(value)
    markers.sort()
    return {"markers": markers}


def score(model, queries):
    markers = set(model["markers"])
    out = []
    for query in queries:
        if not markers:
            out.append(0)
            continue
        out.append(1 if markers <= _event_set(query["events"]) else 0)
    return out


def serialize(model):
    markers = sorted(int(v) for v in model["markers"])
    body = struct.pack("<%dH" % len(markers), *markers) if markers else b""
    return _MAGIC + struct.pack("<I", len(markers)) + body


def deserialize(data):
    head = len(_MAGIC) + 4
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<I", data[len(_MAGIC):head])[0]
    offset = head
    span = 2 * total
    if offset + span > len(data):
        raise ValueError("truncated snapshot")
    if offset + span != len(data):
        raise ValueError("trailing snapshot bytes")
    markers = list(struct.unpack("<%dH" % total, data[offset:offset + span])) if total else []
    return {"markers": markers}
