"""Decode source streams sequentially before selecting/repeating video frames."""

from fractions import Fraction

import av
import numpy as np

from .reader import camera_frames


def render(source, target, topic, camera, fps):
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = camera["selected"]
    n = 0
    sums = np.zeros(3)
    squares = np.zeros(3)
    low, high = np.ones(3), np.zeros(3)
    pixels_count = 0
    with av.open(str(target), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height = camera["size"]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for _, idx, image in camera_frames(source, topic):
            if n >= len(wanted):
                break
            if idx != wanted[n]:
                continue
            while n < len(wanted) and wanted[n] == idx:
                # reader emits BGR; encoded image and statistics are RGB.
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = n, Fraction(1, fps)
                for packet in stream.encode(frame):
                    out.mux(packet)
                pixels = frame.reformat(width=32, height=32).to_ndarray(format="rgb24")
                pixels = pixels.reshape(-1, 3).astype("float64") / 255
                sums += pixels.sum(axis=0)
                squares += (pixels * pixels).sum(axis=0)
                low, high = np.minimum(low, pixels.min(axis=0)), np.maximum(high, pixels.max(axis=0))
                pixels_count += len(pixels)
                n += 1
        if n != len(wanted):
            raise ValueError("Sequential decoding produced inconsistent frame count")
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(target)) as video:
        decoded_count = sum(1 for _ in video.decode(video=0))
    if decoded_count != n:
        raise ValueError(f"Encoded video frame count {decoded_count} != {n}")
    mean = sums / pixels_count
    stats = dict(min=low, max=high, mean=mean, std=np.sqrt(np.maximum(0, squares / pixels_count - mean**2)))
    return {**{k: v.reshape(3, 1, 1).tolist() for k, v in stats.items()}, "count": [n]}
