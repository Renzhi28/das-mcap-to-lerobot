"""Synchronize both hands without changing their fused coordinate frame."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .reader import camera_frames, decoded, nearest_indices, strict_times

FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper_width")
NAMES = [f"{side}.{field}" for side in ("left", "right") for field in FIELDS]


def prepare(path, cfg):
    prefixes = [cfg["left_prefix"], cfg["right_prefix"]]
    signals = {p: {"pose": [], "grip": []} for p in prefixes}
    frames = {p: set() for p in prefixes}
    topics = [f"/{p}/{tail}" for p in prefixes for tail in (cfg["pose_topic"], "sensor/magnetic_encoder")]
    for _, channel, message, msg in decoded(path, topics):
        p = channel.topic.split("/")[1]
        if channel.topic.endswith("/" + cfg["pose_topic"]):
            v = msg.pose
            val = [
                v.position.x,
                v.position.y,
                v.position.z,
                v.orientation.x,
                v.orientation.y,
                v.orientation.z,
                v.orientation.w,
            ]
            signals[p]["pose"].append((message.log_time, val))
            frames[p].add(msg.frame_id)
        else:
            signals[p]["grip"].append((message.log_time, [msg.value]))
    # A matching label is necessary, but cannot prove the fusion is correct.
    frame_ids = set.union(*frames.values())
    if len(frame_ids) != 1 or not next(iter(frame_ids), ""):
        raise ValueError(f"Pose frame_id must be nonempty and identical for both hands: {frames}")
    ranges, cameras = [], {}
    gap = round(cfg["max_gap_ms"] * 1e6)
    for p in prefixes:
        for kind, records in signals[p].items():
            ts = strict_times([t for t, _ in records], f"{p}/{kind}", gap)
            values = np.asarray([v for _, v in records])
            if not np.isfinite(values).all():
                raise ValueError(f"{p}/{kind}: non-finite values")
            if kind == "pose" and np.any(np.linalg.norm(values[:, 3:], axis=1) < 1e-8):
                raise ValueError(f"{p}: zero quaternion")
            ranges.append((int(ts[0]), int(ts[-1])))
        if cfg["no_images"]:
            continue
        times, size = [], None
        topic = f"/{p}/sensor/{cfg['camera']}/compressed"
        for ts, _, image in camera_frames(path, topic):
            current = [image.shape[1], image.shape[0]]
            if size and current != size:
                raise ValueError(f"{p}: image dimensions changed")
            size = current
            times.append(ts)
        ts = strict_times(times, topic, gap)
        if any(n % 2 for n in size):
            raise ValueError("H264 yuv420p requires even dimensions")
        cameras[p] = {"times": ts, "size": size}
        ranges.append((int(ts[0]), int(ts[-1])))
    start, end = max(r[0] for r in ranges), min(r[1] for r in ranges)
    if end <= start:
        raise ValueError("No common time range across required streams")
    n = (end - start) * cfg["fps"] // 10**9 + 1
    if n < 2:
        raise ValueError("Common time range contains fewer than two output frames")
    timeline = start + np.rint(np.arange(n) * 1e9 / cfg["fps"]).astype("int64")
    states = []
    for p in prefixes:
        ps, gs = signals[p]["pose"], signals[p]["grip"]
        pt = np.asarray([t for t, _ in ps], dtype="int64")
        pv = np.asarray([v for _, v in ps])
        gt = np.asarray([t for t, _ in gs], dtype="int64")
        gv = np.asarray([v[0] for _, v in gs])
        x = (timeline - start) / 1e9
        pos = np.stack([np.interp(x, (pt - start) / 1e9, pv[:, i]) for i in range(3)], axis=1)
        q = Slerp((pt - start) / 1e9, Rotation.from_quat(pv[:, 3:]))(x).as_quat()
        # Equivalent q/-q should not create discontinuities for policy training.
        for i in range(1, len(q)):
            if np.dot(q[i - 1], q[i]) < 0:
                q[i] *= -1
        g = np.interp(x, (gt - start) / 1e9, gv) * cfg["gripper_scale"]
        states.append(np.column_stack([pos, q, g]))
        if p in cameras:
            cameras[p]["selected"] = nearest_indices(
                cameras[p]["times"], timeline, round(cfg["max_camera_delta_ms"] * 1e6)
            )
    state = np.hstack(states).astype("float32")
    if not np.isfinite(state).all():
        raise ValueError("Interpolated state contains non-finite values")
    actions = np.concatenate([state[1:], state[-1:]]) if cfg["action_mode"] == "next" else state.copy()
    return timeline, state, actions, cameras, next(iter(frame_ids))
