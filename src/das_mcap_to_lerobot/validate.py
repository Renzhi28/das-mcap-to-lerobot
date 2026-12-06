"""Check numeric/temporal integrity and optionally use the real LeRobot reader."""

import json

import av
import numpy as np
import pyarrow.parquet as pq

from .converter import verify_artifacts
from .metadata import data_path, video_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(root, official=False):
    report = json.loads((root / "conversion_report.json").read_text())
    require(report["status"] == "complete", "Conversion is incomplete")
    verify_artifacts(root, report)
    cfg = report["identity"]["config"]
    info = json.loads((root / "meta/info.json").read_text())
    total = 0
    for e in report["episodes"]:
        i, n = e["episode_index"], e["length"]
        table = pq.read_table(root / data_path(cfg["format"], i))
        require(table.num_rows == n, f"Episode {i}: parquet row count mismatch")
        s = np.asarray(table["observation.state"].to_pylist())
        a = np.asarray(table["action"].to_pylist())
        require(s.shape == a.shape == (n, 16), "Expected 16D state/action")
        require(np.isfinite(s).all() and np.isfinite(a).all(), "Non-finite state/action")
        for start in (3, 11):
            require(
                np.allclose(np.linalg.norm(s[:, start : start + 4], axis=1), 1, atol=1e-5),
                "Quaternions must have unit norm",
            )
        target = np.concatenate([s[1:], s[-1:]]) if cfg["action_mode"] == "next" else s
        require(np.array_equal(a, target), "Action targets do not match documented semantics")
        require(
            np.allclose(table["timestamp"].to_numpy(), np.arange(n) / cfg["fps"], atol=1e-5),
            "Timestamp cadence mismatch",
        )
        for key, expected in (
            ("frame_index", np.arange(n)),
            ("index", np.arange(total, total + n)),
            ("episode_index", np.full(n, i)),
            ("task_index", np.zeros(n)),
        ):
            require(np.array_equal(table[key].to_numpy(), expected), f"Invalid {key}")
        for pref, size in e["sizes"].items():
            key = f"observation.images.{pref}_camera"
            with av.open(str(root / video_path(cfg["format"], i, key))) as container:
                times = []
                for frame in container.decode(video=0):
                    require([frame.width, frame.height] == size, "Video dimensions mismatch")
                    times.append(float(frame.pts * frame.time_base))
            require(len(times) == n, f"Episode {i}: video frame count mismatch")
            require(np.allclose(times, np.arange(n) / cfg["fps"], atol=1e-5), "Video PTS mismatch")
        total += n
    require(total == info["total_frames"], "Metadata total_frames mismatch")
    if official:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise RuntimeError(
                "Official validation requires LeRobot and its reader dependencies. "
                "Use LeRobot 0.4.4 for v3.0, or 0.3.3 with datasets 3.6.0 for v2.1. "
                "See README.md. "
                f"Import error: {exc}"
            ) from exc
        ds = LeRobotDataset(repo_id="local/das_gripper_bimanual", root=root, video_backend="pyav")
        require(len(ds) == total, "Official loader length mismatch")
        offset = 0
        for e in report["episodes"]:
            table = pq.read_table(root / data_path(cfg["format"], e["episode_index"]))
            for index in sorted({offset, offset + e["length"] // 2, offset + e["length"] - 1}):
                sample = ds[index]
                require(tuple(sample["observation.state"].shape) == (16,), "Official state shape mismatch")
                require(tuple(sample["action"].shape) == (16,), "Official action shape mismatch")
                require(sample["task"] == cfg["task"], "Official task mismatch")
                for key in ("observation.state", "action"):
                    expected = table[key][index - offset].as_py()
                    require(
                        np.array_equal(sample[key].cpu().numpy(), expected),
                        f"Official {key} values differ from stored trajectory",
                    )
                for key, ft in info["features"].items():
                    if ft["dtype"] == "video":
                        require(
                            tuple(sample[key].shape) == (3, ft["shape"][0], ft["shape"][1]),
                            "Official video shape mismatch",
                        )
                print(f"Official LeRobot loaded frame {index}")
            offset += e["length"]
    return {
        "status": "validated",
        "episodes": len(report["episodes"]),
        "frames": total,
        "official_loader": official,
    }
