"""EDR behavior matcher (current build).

Every attack window seen during training is turned into an exact signature: the
sorted set of event kinds it contains.  A new window is reported when its event
set is identical to a remembered one.  Behaviours that vary by a single extra
event are therefore invisible.
"""

from __future__ import annotations

import struct

_MAGIC = b"ED0"


def _signature(events):
    return tuple(sorted({int(v) for v in events}))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    signatures = set()
    for item in samples:
        if int(item["label"]):
            signatures.add(_signature(item["events"]))
    return {"signatures": sorted(signatures)}


def score(model, queries):
    known = set(model["signatures"])
    out = []
    for query in queries:
        out.append(1 if _signature(query["events"]) in known else 0)
    return out


def serialize(model):
    body = bytearray()
    for signature in model["signatures"]:
        body.extend(struct.pack("<B", len(signature)))
        if signature:
            body.extend(struct.pack("<%dH" % len(signature), *signature))
    return _MAGIC + struct.pack("<I", len(model["signatures"])) + bytes(body)


def deserialize(data):
    head = len(_MAGIC) + 4
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<I", data[len(_MAGIC):head])[0]
    offset = head
    signatures = []
    for _ in range(total):
        if offset >= len(data):
            raise ValueError("truncated snapshot")
        width = data[offset]
        offset += 1
        span = 2 * width
        if offset + span > len(data):
            raise ValueError("truncated snapshot")
        values = struct.unpack("<%dH" % width, data[offset:offset + span]) if width else ()
        signatures.append(tuple(values))
        offset += span
    if offset != len(data):
        raise ValueError("trailing snapshot bytes")
    return {"signatures": signatures}