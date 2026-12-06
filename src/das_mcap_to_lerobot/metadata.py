"""LeRobot v3.0 and v2.1 storage, without a training framework dependency."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .trajectory import NAMES

CHUNK_SIZE = 1000


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def data_path(version, episode):
    if version == "v3.0":
        return f"data/chunk-{episode // CHUNK_SIZE:03d}/file-{episode % CHUNK_SIZE:03d}.parquet"
    return f"data/chunk-{episode // CHUNK_SIZE:03d}/episode_{episode:06d}.parquet"


def video_path(version, episode, key):
    if version == "v3.0":
        return f"videos/{key}/chunk-{episode // CHUNK_SIZE:03d}/file-{episode % CHUNK_SIZE:03d}.mp4"
    return f"videos/chunk-{episode // CHUNK_SIZE:03d}/{key}/episode_{episode:06d}.mp4"


def statistics(values):
    a = np.asarray(values, dtype="float64")
    if a.ndim == 1:
        a = a[:, None]
    return {**{k: getattr(a, k)(axis=0).tolist() for k in ("min", "max", "mean", "std")}, "count": [len(a)]}


def write_table(path, states, actions, episode, offset, fps):
    n = len(states)
    columns = {
        "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 16)),
        "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 16)),
        "timestamp": pa.array(np.arange(n, dtype="float32") / fps),
        "frame_index": pa.array(np.arange(n, dtype="int64")),
        "episode_index": pa.array(np.full(n, episode, dtype="int64")),
        "index": pa.array(np.arange(offset, offset + n, dtype="int64")),
        "task_index": pa.array(np.zeros(n, dtype="int64")),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return {k: statistics(v.to_pylist()) for k, v in columns.items()}


def aggregate(episodes):
    result = {}
    for key in episodes[0]["stats"]:
        items = [e["stats"][key] for e in episodes]
        weights = np.asarray([s["count"][0] for s in items], dtype="float64")
        means = np.asarray([s["mean"] for s in items])
        stds = np.asarray([s["std"] for s in items])
        mean = np.average(means, axis=0, weights=weights)
        var = np.average(stds**2 + (means - mean) ** 2, axis=0, weights=weights)
        result[key] = {
            "min": np.min([s["min"] for s in items], axis=0).tolist(),
            "max": np.max([s["max"] for s in items], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "count": [int(weights.sum())],
        }
    return result


def write_metadata(root, cfg, episodes):
    version = cfg["format"]
    n = sum(e["length"] for e in episodes)
    features = {
        k: {
            "dtype": "float32",
            "shape": [16],
            "names": NAMES,
            "units": ["m", "m", "m", "1", "1", "1", "1", "m"] * 2,
        }
        for k in ("observation.state", "action")
    }
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        features[k] = {"dtype": "float32" if k == "timestamp" else "int64", "shape": [1], "names": None}
    for p, (width, height) in episodes[0]["sizes"].items():
        features[f"observation.images.{p}_camera"] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": cfg["fps"],
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
                "video.channels": 3,
            },
        }
    if version == "v3.0":
        for feature in features.values():
            if feature["dtype"] != "video":
                feature["fps"] = cfg["fps"]
    semantics = (
        "Next synchronized absolute fused VIO pose and gripper width; last frame repeats."
        if cfg["action_mode"] == "next"
        else "Same-frame absolute fused VIO pose and gripper width."
    )
    info = {
        "codebase_version": version,
        "robot_type": "das_gripper_bimanual",
        "fps": cfg["fps"],
        "total_episodes": len(episodes),
        "total_frames": n,
        "total_tasks": 1,
        "chunks_size": CHUNK_SIZE,
        "features": features,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": (
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            if version == "v3.0"
            else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        ),
        "video_path": None
        if cfg["no_images"]
        else (
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            if version == "v3.0"
            else "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "action_semantics": semantics + " Derived demonstration target; no controller command is recorded.",
        "coordinate_frame": episodes[0]["frame_id"],
        "quaternion_order": "xyzw",
        "hand_mapping": {"left": cfg["left_prefix"], "right": cfg["right_prefix"]},
        "source_timestamp": "MCAP log_time (ns)",
        "image_statistics": "RGB values in [0,1], bilinear 32x32 samples before H264 encoding",
    }
    if version == "v3.0":
        info.update(data_files_size_in_mb=100, video_files_size_in_mb=500)
    else:
        info.update(
            total_chunks=(len(episodes) - 1) // CHUNK_SIZE + 1,
            total_videos=len(episodes) * len(episodes[0]["sizes"]),
        )
    dump(root / "meta/info.json", info)
    if version == "v2.1":
        for name, records in {
            "tasks": [{"task_index": 0, "task": cfg["task"]}],
            "episodes": [
                {"episode_index": e["episode_index"], "tasks": [cfg["task"]], "length": e["length"]}
                for e in episodes
            ],
            "episodes_stats": [{"episode_index": e["episode_index"], "stats": e["stats"]} for e in episodes],
        }.items():
            (root / f"meta/{name}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            )
    else:
        pd.DataFrame({"task_index": [0]}, index=[cfg["task"]]).to_parquet(root / "meta/tasks.parquet")
        rows, offset = [], 0
        for e in episodes:
            i = e["episode_index"]
            row = {
                "episode_index": i,
                "tasks": [cfg["task"]],
                "length": e["length"],
                "dataset_from_index": offset,
                "dataset_to_index": offset + e["length"],
                "data/chunk_index": i // CHUNK_SIZE,
                "data/file_index": i % CHUNK_SIZE,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
            for p in e["sizes"]:
                prefix = f"videos/observation.images.{p}_camera"
                row.update(
                    {
                        f"{prefix}/chunk_index": i // CHUNK_SIZE,
                        f"{prefix}/file_index": i % CHUNK_SIZE,
                        f"{prefix}/from_timestamp": 0.0,
                        f"{prefix}/to_timestamp": e["length"] / cfg["fps"],
                    }
                )
            for key, stats in e["stats"].items():
                for kind, value in stats.items():
                    row[f"stats/{key}/{kind}"] = value
            rows.append(row)
            offset += e["length"]
        path = root / "meta/episodes/chunk-000/file-000.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
        dump(root / "meta/stats.json", aggregate(episodes))
