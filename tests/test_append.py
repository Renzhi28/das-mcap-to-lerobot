import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from fixtures import recording
from test_conversion import config

from das_mcap_to_lerobot.append import append
from das_mcap_to_lerobot.converter import convert, digest
from das_mcap_to_lerobot.metadata import data_path
from das_mcap_to_lerobot.validate import validate


class AppendTests(unittest.TestCase):
    def test_append_both_formats_keeps_old_assets_and_updates_indices_stats(self):
        for version in ("v3.0", "v2.1"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                first, second, renamed = root / "a.mcap", root / "b.mcap", root / "copy.mcap"
                recording(first)
                recording(second, start_ns=2 * 10**9)
                shutil.copy2(first, renamed)
                out = root / "dataset"
                original = convert([str(first)], out, config(format=version))
                old_assets = {
                    r: (digest(out / r), (out / r).stat().st_ino)
                    for r in original["episodes"][0]["artifacts"]
                }
                # Existing MCAP files need not remain available to append.
                first.unlink()
                (out / "README.md").write_text("lab instructions\n")
                result = append([str(second), str(renamed)], out)
                self.assertEqual(result["added_episodes"], 1)
                self.assertEqual(len(result["skipped_files"]), 1)
                self.assertEqual(len(result["episodes"]), 2)
                self.assertEqual(validate(out)["frames"], 24)
                self.assertEqual((out / "README.md").read_text(), "lab instructions\n")
                for r, expected in old_assets.items():
                    self.assertEqual((digest(out / r), (out / r).stat().st_ino), expected)
                table = pq.read_table(out / data_path(version, 1))
                np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(12, 24))
                np.testing.assert_array_equal(table["episode_index"].to_numpy(), np.ones(12))
                self.assertEqual(result["append_history"][0]["first_episode_index"], 1)
                if version == "v3.0":
                    stats = json.loads((out / "meta/stats.json").read_text())
                    self.assertEqual(stats["index"]["count"], [24])
                    self.assertEqual(stats["index"]["mean"], [11.5])
                self.assertEqual(append([str(second), str(renamed)], out)["added_episodes"], 0)

    def test_failure_and_resume_do_not_publish_partial_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f"{letter}.mcap" for letter in "abc"]
            for i, p in enumerate(files):
                recording(p, start_ns=(i + 1) * 10**9)
            out = root / "dataset"
            convert([str(files[0])], out, config())
            original_hash = digest(out / "conversion_report.json")
            from das_mcap_to_lerobot.video import render

            calls = 0

            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("simulated interruption")
                return render(*args, **kwargs)

            with patch("das_mcap_to_lerobot.converter.render", side_effect=interrupted):
                result = append([str(p) for p in files], out)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(digest(out / "conversion_report.json"), original_hash)
            self.assertEqual(validate(out)["episodes"], 1)
            with self.assertRaises(ValueError):
                append([str(p) for p in files], out)
            with patch("das_mcap_to_lerobot.converter.render", wraps=render) as encoder:
                result = append([str(p) for p in files], out, resume=True)
            self.assertEqual(encoder.call_count, 2)  # Only final episode needed encoding.
            self.assertEqual(result["added_episodes"], 2)
            self.assertEqual(validate(out)["episodes"], 3)

    def test_publish_interruption_and_recovery_before_and_after_exchange(self):
        import importlib

        module = importlib.import_module("das_mcap_to_lerobot.append")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "a.mcap", root / "b.mcap"
            recording(first)
            recording(second, start_ns=2 * 10**9)
            out = root / "dataset"
            convert([str(first)], out, config(no_images=True))
            with patch.object(module, "exchange_directories", side_effect=OSError("publish failed")):
                with self.assertRaises(OSError):
                    append([str(second)], out)
            self.assertEqual(validate(out)["episodes"], 1)
            exchange = module.exchange_directories

            def exchanged_then_interrupted(*args):
                exchange(*args)
                raise RuntimeError("crash after commit")

            with patch.object(module, "exchange_directories", side_effect=exchanged_then_interrupted):
                with self.assertRaises(RuntimeError):
                    append([str(second)], out, resume=True)
            self.assertEqual(validate(out)["episodes"], 2)
            result = append([str(second)], out, resume=True)
            self.assertEqual(result["added_episodes"], 0)
            self.assertFalse((root / ".dataset.append").exists())

    def test_bad_input_changed_input_and_writer_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, bad = root / "a.mcap", root / "b.mcap"
            recording(first)
            recording(bad, mismatch=True, start_ns=2 * 10**9)
            out = root / "dataset"
            convert([str(first)], out, config(no_images=True))
            recording(first, start_ns=3 * 10**9)
            with self.assertRaisesRegex(ValueError, "Previously imported"):
                append([str(first)], out)
            lock = root / ".dataset.append.lock"
            with lock.open("a") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "Another append"):
                    append([str(bad)], out)
            result = append([str(bad)], out)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(validate(out)["episodes"], 1)

    def test_cli_inherits_config_and_supports_repeated_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f"{i}.mcap" for i in range(3)]
            for i, p in enumerate(files):
                recording(p, start_ns=(i + 1) * 10**9)
            out = root / "dataset"
            cfg = config(fps=60, left_prefix="robot1", right_prefix="robot0", action_mode="same")
            convert([str(files[0])], out, cfg)
            for source in files[1:]:
                command = [sys.executable, "-m", "das_mcap_to_lerobot", "append", str(source), "-o", str(out)]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads(result.stdout.splitlines()[-1])["added_episodes"], 1)
            report = json.loads((out / "conversion_report.json").read_text())
            self.assertEqual(report["identity"]["config"], cfg)
            self.assertEqual(len(report["append_history"]), 2)
            self.assertEqual(len(report["identity"]["inputs"]), 3)
            self.assertEqual(validate(out)["episodes"], 3)
            table = pq.read_table(out / data_path("v3.0", 2))
            self.assertAlmostEqual(table["observation.state"][0].as_py()[0], 1.0)


if __name__ == "__main__":
    unittest.main()
