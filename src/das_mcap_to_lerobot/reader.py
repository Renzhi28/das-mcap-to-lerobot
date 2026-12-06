"""MCAP Protobuf/H264 readers adapted from the local DAS conversion pipeline.
See THIRD_PARTY_NOTICES.md for source and license.
"""

from fractions import Fraction

import av
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory


def decoded(path, topics):
    with open(path, "rb") as f:
        yield from make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=topics)


def camera_frames(path, topic):
    """Decode in source order. Packet PTS tracks the MCAP message through decoder delay."""
    codec = av.CodecContext.create("h264", "r")
    started = False
    sequence = 0
    last = None
    for _, _, message, msg in decoded(path, [topic]):
        if msg.format.lower() not in ("h264", "h.264"):
            raise ValueError(f"{topic}: expected H264, got {msg.format!r}")
        payload = bytes(msg.data)
        if not started:
            import re

            if not any((n[0] & 31) == 7 for n in re.split(b"\x00\x00\x01|\x00\x00\x00\x01", payload) if n):
                continue
            started = True
        packet = av.Packet(payload)
        packet.pts = int(message.log_time)
        packet.time_base = Fraction(1, 10**9)
        for frame in codec.decode(packet):
            if frame.pts is None:
                raise ValueError(f"{topic}: decoded frame lacks source timestamp")
            ts = int(Fraction(frame.pts) * frame.time_base * 10**9)
            if last is not None and ts <= last:
                raise ValueError(f"{topic}: non-increasing decoded timestamps")
            last = ts
            yield ts, sequence, frame.to_ndarray(format="bgr24")
            sequence += 1
    if started:
        for frame in codec.decode(None):
            if frame.pts is None:
                raise ValueError(f"{topic}: flushed frame lacks timestamp")
            ts = int(Fraction(frame.pts) * frame.time_base * 10**9)
            if last is not None and ts <= last:
                raise ValueError(f"{topic}: non-increasing flushed timestamp")
            last = ts
            yield ts, sequence, frame.to_ndarray(format="bgr24")
            sequence += 1


def strict_times(ts, label, max_gap_ns):
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) < 2 or np.any(np.diff(ts) <= 0):
        raise ValueError(f"{label}: require at least two strictly increasing samples")
    if np.max(np.diff(ts)) > max_gap_ns:
        raise ValueError(f"{label}: data gap exceeds {max_gap_ns / 1e6:g} ms")
    return ts


def nearest_indices(source, target, limit_ns):
    j = np.searchsorted(source, target).clip(0, len(source) - 1)
    previous = np.maximum(j - 1, 0)
    j = np.where(np.abs(source[previous] - target) < np.abs(source[j] - target), previous, j)
    if np.any(np.abs(source[j] - target) > limit_ns):
        raise ValueError("Camera matching exceeds maximum timestamp difference")
    return j
