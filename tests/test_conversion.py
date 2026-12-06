import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pyarrow.parquet as pq
from fixtures import recording

from das_mcap_to_lerobot.cli import parser
from das_mcap_to_lerobot.converter import convert
from das_mcap_to_lerobot.metadata import aggregate, data_path
from das_mcap_to_lerobot.validate import validate


def config(**options):
    args = vars(parser().parse_args(["convert", "fixture.mcap", "-o", "out", "--task", "pick blocks"]))
    for key in ("command", "inputs", "output", "resume", "recursive"):
        args.pop(key)
    return {**args, **options}


class ConversionTests(unittest.TestCase):
    def test_both_formats_swapped_hands_resampling_actions_video_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a.mcap"
            second = root / "b.mcap"
            recording(source)
            recording(second)
            for version in ("v3.0", "v2.1"):
                cfg = config(format=version, fps=60, left_prefix="robot1", right_prefix="robot0")
                out = root / version
                report = convert([str(source), str(second)], out, cfg)
                self.assertEqual(report["status"], "complete")
                self.assertEqual(len(report["episodes"]), 2)
                self.assertEqual(validate(out)["status"], "validated")
                info = json.loads((out / "meta/info.json").read_text())
                path_args = (
                    dict(episode_chunk=0, episode_index=0)
                    if version == "v2.1"
                    else dict(chunk_index=0, file_index=0)
                )
                self.assertTrue((out / info["data_path"].format(**path_args)).is_file())
                table = pq.read_table(out / data_path(version, 0))
                states = np.array(table["observation.state"].to_pylist())
                actions = np.array(table["action"].to_pylist())
                self.assertAlmostEqual(states[0, 0], 1.0)
                self.assertAlmostEqual(states[1, 0], 1.005, places=5)
                np.testing.assert_array_equal(actions[:-1], states[1:])
                np.testing.assert_array_equal(actions[-1], states[-1])
                self.assertTrue(np.all(np.sum(states[1:, 3:7] * states[:-1, 3:7], axis=1) > 0.99))
                video = next(out.rglob("*.mp4"))
                hand = 0 if "robot0" in str(video) else 1
                with av.open(str(video)) as c:
                    pixels = next(c.decode(video=0)).to_ndarray(format="rgb24").mean(axis=(0, 1))
                self.assertEqual(int(np.argmax(pixels)), hand)
                self.assertEqual(
                    convert([str(source), str(second)], out, cfg, resume=True)["status"], "complete"
                )
                with self.assertRaises(ValueError):
                    convert([str(source), str(second)], out, {**cfg, "fps": 20}, resume=True)
                (out / "meta/info.json").write_text("corrupt")
                with self.assertRaises(ValueError):
                    convert([str(source), str(second)], out, cfg, resume=True)

    def test_missing_video_can_export_trajectory_only_and_same_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a.mcap"
            recording(source, images=False)
            cfg = config(no_images=True, action_mode="same", gripper_scale=0.001)
            result = convert([str(source)], root / "out", cfg)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(validate(root / "out")["status"], "validated")
            table = pq.read_table(root / "out" / data_path("v3.0", 0))
            self.assertAlmostEqual(table["observation.state"][0].as_py()[7], 0.00003, places=8)
            check = convert([str(source)], None, config(), check_only=True)
            self.assertEqual(check["status"], "check_failed")

    def test_reject_unfused_frames_duplicate_times_and_recover_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "a.mcap", root / "b.mcap"
            recording(first)
            recording(second, mismatch=True)
            cfg = config(no_images=True)
            result = convert([str(first), str(second)], root / "out", cfg)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(len(result["episodes"]), 1)
            self.assertFalse((root / "out").exists())
            again = convert([str(first), str(second)], root / "out", cfg, resume=True)
            self.assertEqual(len(again["episodes"]), 1)
            self.assertEqual(len(again["failures"]), 1)
            # Changed source content must not reuse old episodes unnoticed.
            recording(second)
            with self.assertRaises(ValueError):
                convert([str(first), str(second)], root / "out", cfg, resume=True)
            recording(second, duplicate=True)
            check = convert([str(second)], None, cfg, check_only=True)
            self.assertEqual(check["status"], "check_failed")
            self.assertIn("strictly increasing", check["failures"][0]["error"])

    def test_statistics_combine_variance_and_chunk_boundary(self):
        def stats(mean, std, n):
            return {
                "stats": {"x": {"min": [mean], "max": [mean], "mean": [mean], "std": [std], "count": [n]}}
            }

        combined = aggregate([stats(1, 0, 2), stats(3, 0, 2)])["x"]
        self.assertEqual(combined["mean"], [2.0])
        self.assertEqual(combined["std"], [1.0])
        self.assertEqual(data_path("v3.0", 1000), "data/chunk-001/file-000.parquet")

    def test_resume_after_transient_encoder_failure_preserves_episode_order(self):
        from das_mcap_to_lerobot.video import render

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / "a.mcap", root / "b.mcap"]
            for p in files:
                recording(p)
            calls = 0

            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("simulated encoder interruption")
                return render(*args, **kwargs)

            cfg = config()
            with patch("das_mcap_to_lerobot.converter.render", side_effect=interrupted):
                result = convert([str(p) for p in files], root / "out", cfg)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(len(result["episodes"]), 1)
            resumed = convert([str(p) for p in files], root / "out", cfg, resume=True)
            self.assertEqual(resumed["status"], "complete")
            self.assertEqual([e["source"] for e in resumed["episodes"]], [str(p) for p in files])
            self.assertEqual(validate(root / "out")["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
