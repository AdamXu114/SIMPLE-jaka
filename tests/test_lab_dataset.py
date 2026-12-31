"""Exercise the offline pipeline without starting Isaac Sim."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import render_jaka_lab_lerobot as render
from simple.datasets.jaka_schema import OPENHLM_ACTION_NAMES, OPENHLM_STATE_NAMES
from simple.jaka_lab import layout


def recording():
    info = {
        "anchor_body_name": "base_link",
        "quaternion_order": "wxyz",
        "frequency": 30,
        "state_names": OPENHLM_STATE_NAMES,
        "action_names": OPENHLM_ACTION_NAMES,
        "state_dim": 30,
        "action_dim": 40,
        "video": {"cameras": {"head_image_left": {}}},
    }
    rows = []
    for i in range(2):
        state, actions = [0.0] * 30, [0.0] * 40
        state[13], state[26], state[29] = 0.25, 0.2 * i, 0.5
        actions[13] = -0.25
        pos, quat = [0.1 * i, 0, 0.8], [1, 0, 0, 0]
        actions[33:] = pos + quat
        rows.append(
            {
                "idx": i,
                "timestamp_ns": i * 33_333_333,
                "state": state,
                "actions": actions,
                "head_image_left": {
                    "video_path": "videos/head_image_left.mp4",
                    "frame_index": i,
                },
                "raw": {
                    "state": {
                        "base_pos_w": [2 + 0.05 * i, 1, 0.8],
                        "sim_base_quat_wxyz": quat,
                    },
                    "motion": {"anchor_pos_w": pos, "anchor_quat_wxyz": quat},
                },
            }
        )
    return {"info": info, "text": {"goal": "Tilt the head"}, "data": rows}


class LabDatasetTest(unittest.TestCase):
    def test_forward_kinematics_uses_feedback(self):
        data = recording()
        world = render.trajectory(data)
        aligned = render.trajectory(data, aligned=True)
        start, cube = layout()
        self.assertEqual(world.shape, (2, 29, 7))
        np.testing.assert_allclose(world[1, 0], [2.05, 1, 0.8, 1, 0, 0, 0])
        np.testing.assert_allclose(world[1, 27, 3:], [np.cos(0.1), 0, np.sin(0.1), 0])
        np.testing.assert_allclose(world[:, 28], [[*cube, 1, 0, 0, 0]] * 2)
        world[:, :28, :2] += start[:2] - [2, 1]
        np.testing.assert_allclose(aligned, world, atol=1e-12)

    def test_missing_sim_pose_is_rejected(self):
        data = recording()
        state = data["data"][0]["raw"]["state"]
        state["base_quat_wxyz"] = state.pop("sim_base_quat_wxyz")
        with self.assertRaisesRegex(ValueError, "sim_base_quat_wxyz"):
            render.trajectory(data)

    @unittest.skipUnless(find_spec("lerobot"), "LeRobot required for export")
    def test_export_and_verify_only(self):
        import cv2
        import pyarrow.parquet as pq
        from PIL import Image

        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "episode_0042", Path(tmp) / "out"
            (src / "videos").mkdir(parents=True)
            (src / "data.json").write_text(json.dumps(recording()))
            video = cv2.VideoWriter(
                str(src / "videos/head_image_left.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30,
                (64, 48),
            )
            try:
                for _ in range(2):
                    video.write(np.zeros((48, 64, 3), np.uint8))
            finally:
                video.release()

            def capture(cmd, *, check):
                job = Path(cmd[-1])
                with np.load(job / "poses.npz") as frames:
                    self.assertEqual(frames["names"][27], "Neck_pitch_Link")
                    rgb = np.zeros(
                        (len(frames["poses"]), *frames["resolution"], 3), np.uint8
                    )
                rgb[0, :, :, 0] = rgb[1, :, :, 2] = 240
                np.save(job / "rgb.npy", rgb)
                (job / "complete").touch()

            argv = ["render", "--data-dir", str(src), "--output", str(out)]
            with (
                patch.object(render, "subprocess") as worker,
                redirect_stdout(io.StringIO()),
            ):
                worker.run.side_effect = capture
                with patch.object(sys, "argv", argv):
                    render.main()
                with patch.object(sys, "argv", [*argv, "--verify-only"]):
                    render.main()
                worker.run.assert_called_once()

            path = next((out / "lerobot/data").glob("chunk-*/episode_*.parquet"))
            first, last = pq.read_table(path).to_pylist()
            self.assertEqual(first["state"][0], 0.25)
            self.assertEqual(first["state"][29], 0.5)
            self.assertEqual(first["actions"][0], -0.25)
            self.assertEqual(first["actions"][29:33], [0, 3, 0, 0])
            self.assertEqual(last["actions"][29:33], [0, 0, 0, 0])
            for row, channel in ((first, 0), (last, 2)):
                with Image.open(io.BytesIO(row["head_image_left"]["bytes"])) as image:
                    self.assertGreater(image.getpixel((0, 0))[channel], 220)
