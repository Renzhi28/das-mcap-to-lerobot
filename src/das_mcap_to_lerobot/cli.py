import argparse
import json
import sys
from pathlib import Path

from mcap.reader import make_reader

from . import __version__
from .converter import convert, resolve_inputs


def parser():
    p = argparse.ArgumentParser(description="Convert fused bimanual DAS MCAP to LeRobot v3.0 / v2.1")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="List MCAP topics, schemas and message counts")
    inspect.add_argument("inputs", nargs="+")
    inspect.add_argument("--recursive", action="store_true")
    extra = sub.add_parser("append", help="Append new MCAP episodes using the existing dataset configuration")
    extra.add_argument(
        "inputs", nargs="+", help="MCAP files or directories; previously imported files are skipped"
    )
    extra.add_argument("-o", "--output", required=True, help="Existing dataset made by this tool")
    extra.add_argument("--recursive", action="store_true")
    extra.add_argument("--resume", action="store_true", help="Resume an interrupted append")
    for command in ("convert", "check"):
        c = sub.add_parser(
            command,
            help="Convert MCAP episodes" if command == "convert" else "Decode and check input streams",
        )
        c.add_argument("inputs", nargs="+", help="MCAP files or directories (one file per episode)")
        c.add_argument("-o", "--output", required=command == "convert", default=None)
        c.add_argument("--format", choices=["v3.0", "v2.1"], default="v3.0")
        c.add_argument("--fps", type=int, default=30)
        c.add_argument(
            "--task", required=True, help="Task description shared by all episodes in this dataset"
        )
        c.add_argument("--left-prefix", default="robot0")
        c.add_argument("--right-prefix", default="robot1")
        c.add_argument("--camera", default="camera0")
        c.add_argument(
            "--pose-topic", choices=["vio/eef_pose", "vio/eef_pose_no_loop"], default="vio/eef_pose"
        )
        c.add_argument("--action-mode", choices=["next", "same"], default="next")
        c.add_argument(
            "--gripper-scale",
            type=float,
            default=1.0,
            help="Multiplier to convert recorded gripper width to meters (default: 1)",
        )
        c.add_argument("--max-gap-ms", type=float, default=100.0)
        c.add_argument("--max-camera-delta-ms", type=float, default=50.0)
        c.add_argument("--no-images", action="store_true", help="Export trajectories without video")
        c.add_argument("--recursive", action="store_true", help="Include MCAP files in subdirectories")
        c.add_argument("--resume", action="store_true")
    validate = sub.add_parser("validate", help="Validate artifacts, numeric data and decoded video")
    validate.add_argument("root", type=Path)
    validate.add_argument(
        "--official",
        action="store_true",
        help="Also load samples using a compatible installed LeRobot version",
    )
    return p


def main():
    args = vars(parser().parse_args())
    command = args.pop("command")
    try:
        if command == "inspect":
            for p in resolve_inputs(args["inputs"], args["recursive"]):
                print(p)
                with open(p, "rb") as f:
                    summary = make_reader(f).get_summary()
                    if summary is None or summary.statistics is None:
                        raise ValueError("MCAP has no summary/statistics; a finalized DAS MCAP is required")
                    for c in sorted(summary.channels.values(), key=lambda c: c.topic):
                        schema = summary.schemas.get(c.schema_id)
                        print(
                            f"  {c.topic}  {c.message_encoding}  {schema.name if schema else '-'}  "
                            f"{summary.statistics.channel_message_counts.get(c.id, 0)}"
                        )
            return 0
        if command == "append":
            from .append import append

            result = append(**args)
        elif command == "validate":
            from .validate import validate

            result = validate(args["root"].resolve(), official=args["official"])
        else:
            inputs, output = args.pop("inputs"), args.pop("output")
            resume, recursive = args.pop("resume"), args.pop("recursive")
            result = convert(
                inputs, output, args, resume=resume, recursive=recursive, check_only=command == "check"
            )
        if command == "check":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            summary = {
                k: result[k]
                for k in ("status", "frames", "official_loader", "failures", "added_episodes")
                if k in result
            }
            if "skipped_files" in result:
                summary["skipped_files"] = len(result["skipped_files"])
            if isinstance(result.get("episodes"), list):
                summary["episodes"] = len(result["episodes"])
                summary["frames"] = sum(e["length"] for e in result["episodes"])
            else:
                summary["episodes"] = result.get("episodes")
            print(json.dumps(summary, ensure_ascii=False))
        return 1 if result.get("failures") else 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
