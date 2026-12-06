"""Per-episode staging, content-checked resume and atomic publication."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .metadata import data_path, dump, video_path, write_metadata, write_table
from .trajectory import prepare
from .video import render


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def conversion_identity(files, cfg):
    return {
        "config": cfg,
        "inputs": [{"path": p, "sha256": digest(p)} for p in files],
        "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


def resolve_inputs(inputs, recursive=False):
    files = set()
    for value in inputs:
        p = Path(value).expanduser().resolve()
        found = sorted(p.rglob("*.mcap") if recursive else p.glob("*.mcap")) if p.is_dir() else [p]
        if not found:
            raise ValueError(f"No MCAP files found: {p}")
        for file in found:
            if not file.is_file() or file.suffix.lower() != ".mcap":
                raise ValueError(f"Not an MCAP file: {file}")
            files.add(str(file.resolve()))
    if not files:
        raise ValueError("No input MCAP files")
    return sorted(files)


def verify_artifacts(root, report):
    for relative, sha in report.get("metadata_artifacts", {}).items():
        if not (root / relative).is_file() or digest(root / relative) != sha:
            raise ValueError(f"Metadata artifact missing or modified: {relative}")
    for e in report["episodes"]:
        for relative, sha in e["artifacts"].items():
            file = root / relative
            if not file.is_file() or digest(file) != sha:
                raise ValueError(f"Completed artifact missing or modified: {file}")


def convert(inputs, output, cfg, *, resume=False, check_only=False, recursive=False):
    files = resolve_inputs(inputs, recursive)
    if cfg["left_prefix"] == cfg["right_prefix"]:
        raise ValueError("Assign different topic prefixes to left and right hands")
    for p in (cfg["left_prefix"], cfg["right_prefix"], cfg["camera"]):
        if not p or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in p
        ):
            raise ValueError(f"Invalid topic prefix/camera: {p!r}")
    if cfg["pose_topic"] not in ("vio/eef_pose", "vio/eef_pose_no_loop"):
        raise ValueError("Use an absolute eef_pose topic; relative poses are not interchangeable")
    if cfg["fps"] <= 0 or cfg["fps"] > 1000:
        raise ValueError("FPS must be between 1 and 1000")
    for key in ("max_gap_ms", "max_camera_delta_ms", "gripper_scale"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not cfg["task"].strip():
        raise ValueError("Task must be nonempty")
    identity = conversion_identity(files, cfg)
    report = {"identity": identity, "status": "running", "episodes": [], "failures": []}
    if check_only:
        for p in files:
            try:
                timeline, _, _, cams, frame = prepare(p, cfg)
                report["episodes"].append(
                    {
                        "source": p,
                        "length": len(timeline),
                        "frame_id": frame,
                        "sizes": {k: v["size"] for k, v in cams.items()},
                    }
                )
            except Exception as exc:
                report["failures"].append({"source": p, "error": str(exc)})
        report["status"] = "check_failed" if report["failures"] else "checked"
        return report
    out = Path(output).expanduser().resolve()
    work = out.with_name(out.name + ".partial")
    if out.exists():
        if resume and (out / "conversion_report.json").exists():
            old = json.loads((out / "conversion_report.json").read_text())
            if old["identity"] == identity and old["status"] == "complete":
                verify_artifacts(out, old)
                return old
        raise ValueError(f"Output exists; refusing overwrite or incompatible resume: {out}")
    if work.exists():
        if not resume:
            raise ValueError(f"Partial output exists: {work}; use --resume with the same configuration")
        report = json.loads((work / "conversion_report.json").read_text())
        if report["identity"] != identity:
            raise ValueError("Resume input/configuration/implementation differs")
        verify_artifacts(work, report)
        report["failures"] = []
    else:
        work.mkdir(parents=True)
    dump(work / "conversion_report.json", report)
    done = {e["source"] for e in report["episodes"]}
    offset = sum(e["length"] for e in report["episodes"])
    for p in files:
        if p in done:
            continue
        i = len(report["episodes"])
        stage = work / "_episode_stage"
        if stage.exists():
            shutil.rmtree(stage)
        try:
            print(f"Episode {i}: {p}", flush=True)
            timeline, state, action, cams, frame = prepare(p, cfg)
            sizes = {k: v["size"] for k, v in cams.items()}
            if report["episodes"]:
                first = report["episodes"][0]
                if sizes != first["sizes"] or frame != first["frame_id"]:
                    raise ValueError("Video sizes or coordinate frame differ across episodes")
            stats = write_table(stage / data_path(cfg["format"], i), state, action, i, offset, cfg["fps"])
            for pref, cam in cams.items():
                key = f"observation.images.{pref}_camera"
                stats[key] = render(
                    p,
                    stage / video_path(cfg["format"], i, key),
                    f"/{pref}/sensor/{cfg['camera']}/compressed",
                    cam,
                    cfg["fps"],
                )
            path = stage / f"provenance/episode_{i:06d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["frame_index", "timeline_ns", "action_target_ns"]
                    + [
                        f"{pref}_{name}"
                        for pref in cams
                        for name in ("source_frame", "source_log_time_ns", "delta_ns")
                    ]
                )
                for j, ts in enumerate(timeline):
                    target = min(j + 1, len(timeline) - 1) if cfg["action_mode"] == "next" else j
                    row = [j, int(ts), int(timeline[target])]
                    for cam in cams.values():
                        idx = cam["selected"][j]
                        source_ts = cam["times"][idx]
                        row.extend([int(idx), int(source_ts), int(source_ts - ts)])
                    writer.writerow(row)
            artifacts = {str(f.relative_to(stage)): digest(f) for f in stage.rglob("*") if f.is_file()}
            for f in stage.rglob("*"):
                if f.is_file():
                    target = work / f.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    f.replace(target)
            report["episodes"].append(
                {
                    "source": p,
                    "episode_index": i,
                    "length": len(timeline),
                    "frame_id": frame,
                    "sizes": sizes,
                    "stats": stats,
                    "artifacts": artifacts,
                    "max_camera_delta_ms": {
                        pref: float(np.max(np.abs(cam["times"][cam["selected"]] - timeline)) / 1e6)
                        for pref, cam in cams.items()
                    },
                }
            )
            offset += len(timeline)
        except Exception as exc:
            report["failures"].append({"source": p, "error": str(exc)})
            print(f"FAILED: {exc}", flush=True)
            # Stop here to preserve deterministic episode indices when resuming.
            break
        finally:
            if stage.exists():
                shutil.rmtree(stage)
            dump(work / "conversion_report.json", report)
    if not report["failures"] and report["episodes"]:
        write_metadata(work, cfg, report["episodes"])
        report["metadata_artifacts"] = {
            str(p.relative_to(work)): digest(p) for p in (work / "meta").rglob("*") if p.is_file()
        }
        report["status"] = "complete"
        dump(work / "conversion_report.json", report)
        work.rename(out)
    else:
        report["status"] = "incomplete"
        dump(work / "conversion_report.json", report)
    return report
