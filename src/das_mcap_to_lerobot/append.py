"""Append new MCAP episodes while keeping the published dataset intact until commit."""

import copy
import ctypes
import fcntl
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .converter import conversion_identity, convert, digest, resolve_inputs, verify_artifacts
from .metadata import dump


def exchange_directories(first, second):
    """Linux atomic directory exchange: readers never see a partially updated tree."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RuntimeError("Atomic append requires Linux renameat2 support")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(first), -100, os.fsencode(second), 2) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def clone_dataset(source, destination):
    """Hard-link immutable episode assets; copy metadata which will be regenerated."""

    def copy_file(src, dst):
        relative = Path(src).relative_to(source)
        if relative.parts[0] in ("data", "videos", "provenance"):
            return os.link(src, dst)
        return shutil.copy2(src, dst)

    shutil.copytree(source, destination, copy_function=copy_file)


def append(inputs, output, *, recursive=False, resume=False):
    out = Path(output).expanduser().resolve()
    if not out.is_dir() or not (out / "conversion_report.json").is_file():
        raise ValueError("Append requires an existing dataset made by this tool, with conversion_report.json")
    # The persistent lock inode must not be unlinked: a second writer may hold it.
    lock_path = out.with_name("." + out.name + ".append.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another append process is already working on this dataset") from None
        return _append(inputs, out, recursive=recursive, resume=resume)


def _append(inputs, out, *, recursive, resume):
    journal = out.with_name("." + out.name + ".append")
    transaction_path = journal / "transaction.json"
    staged = journal / "dataset"
    partial = journal / "dataset.partial"
    report_path = out / "conversion_report.json"
    old = json.loads(report_path.read_text())
    if old["status"] != "complete" or not old["episodes"]:
        raise ValueError("Append requires a complete, nonempty dataset")
    cfg = old["identity"]["config"]
    base_sha = digest(report_path)
    transaction = json.loads(transaction_path.read_text()) if transaction_path.exists() else None
    # A crash after the atomic exchange leaves the old tree in the journal.
    if transaction and transaction.get("committed_report_sha256") == base_sha:
        verify_artifacts(out, old)
        shutil.rmtree(journal)
        transaction = None
    files = resolve_inputs(inputs, recursive)
    identity = conversion_identity(files, cfg)
    prior = old["identity"]["inputs"]
    by_path = {r["path"]: r["sha256"] for r in prior}
    seen = {r["sha256"] for r in prior}
    new, skipped = [], []
    for record in identity["inputs"]:
        if record["path"] in by_path and by_path[record["path"]] != record["sha256"]:
            raise ValueError(f"Previously imported input was changed: {record['path']}")
        if record["sha256"] in seen:
            skipped.append(record["path"])
        else:
            new.append(record)
            seen.add(record["sha256"])
    identity["inputs"] = new
    if transaction:
        if not resume:
            raise ValueError("An unfinished append exists; repeat the same append command with --resume")
        if transaction["base_report_sha256"] != base_sha or transaction["identity"] != identity:
            raise ValueError("Append resume dataset/input/configuration/implementation differs")
    elif journal.exists():
        # A crash before writing the transaction cannot have changed the dataset.
        raise ValueError(
            f"Incomplete append initialization; remove the temporary directory before retrying: {journal}"
        )
    if not new:
        return {**old, "added_episodes": 0, "skipped_files": skipped}
    print(
        f"Appending {len(new)} new MCAP(s); skipping {len(skipped)} already imported/duplicate file(s)",
        flush=True,
    )
    verify_artifacts(out, old)
    if not transaction:
        journal.mkdir()
        transaction = {"base_report_sha256": base_sha, "identity": identity, "seed_ready": False}
        dump(transaction_path, transaction)
    if not transaction["seed_ready"]:
        if partial.exists():
            shutil.rmtree(partial)
        clone_dataset(out, partial)
        seed = copy.deepcopy(old)
        seed.update(identity=identity, status="running", failures=[])
        seed.pop("metadata_artifacts", None)
        dump(partial / "conversion_report.json", seed)
        transaction["seed_ready"] = True
        dump(transaction_path, transaction)
    if not staged.exists():
        result = convert([r["path"] for r in new], staged, cfg, resume=True)
        if result["status"] != "complete":
            print(
                "Append incomplete; published dataset is unchanged. Repeat append with --resume.", flush=True
            )
            return {**result, "added_episodes": 0, "skipped_files": skipped}
    result = json.loads((staged / "conversion_report.json").read_text())
    if not transaction.get("committed_report_sha256"):
        result["identity"]["inputs"] = prior + new
        # Keep the original implementation fingerprint for the original episodes.
        history = copy.deepcopy(old.get("append_history", []))
        history.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "base_report_sha256": base_sha,
                "previous_implementation": old["identity"]["implementation"],
                "added_implementation": identity["implementation"],
                "first_episode_index": len(old["episodes"]),
                "added_episodes": len(result["episodes"]) - len(old["episodes"]),
                "inputs": new,
            }
        )
        result["append_history"] = history
        dump(staged / "conversion_report.json", result)
        transaction["committed_report_sha256"] = digest(staged / "conversion_report.json")
        dump(transaction_path, transaction)
    if digest(staged / "conversion_report.json") != transaction["committed_report_sha256"]:
        raise ValueError("Staged append report was modified")
    verify_artifacts(staged, result)
    if digest(report_path) != base_sha:
        raise ValueError("Published dataset changed during append")
    exchange_directories(out, staged)
    shutil.rmtree(journal)
    return {
        **result,
        "added_episodes": len(result["episodes"]) - len(old["episodes"]),
        "skipped_files": skipped,
    }
