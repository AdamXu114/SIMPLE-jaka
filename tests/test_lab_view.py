"""Exercise the viewer's real ZMQ subscribers without importing Isaac Sim."""

import json
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import zmq

from scripts import view_jaka_lab as viewer
from simple import jaka_lab as lab


class LabViewTest(unittest.TestCase):
    def receive(self, payload, *, sdk=False):
        # Use disposable endpoints so the test cannot interact with a running SDK.
        with zmq.Context.instance().socket(zmq.PUB) as pub:
            addr = "tcp://127.0.0.1:*" if sdk else f"ipc://@lab-test-{uuid4().hex}"
            pub.bind(addr)
            endpoint = pub.getsockopt_string(zmq.LAST_ENDPOINT)
            with (
                patch.object(lab, "ENDPOINT", endpoint),
                patch.object(viewer, "apply_frame") as apply,
            ):
                deadline = time.monotonic() + 5
                app = Mock()

                def send():
                    # PUB may drop the first message before the subscription arrives.
                    pub.send(payload)
                    time.sleep(0.005)

                app.is_running.side_effect = lambda: (
                    not apply.called and time.monotonic() < deadline
                )
                app.update.side_effect = send
                viewer.follow(app, lab.body_names(), endpoint if sdk else None)
                apply.assert_called_once()
                return apply.call_args.args[1]

    def test_binary_ipc_preserves_moving_cube(self):
        names, frame = lab.initial_frame()
        self.assertEqual(len(set(names)), 29)
        self.assertEqual(names[25], "Right_wrist_yaw__Link")
        self.assertEqual(names[-1], "grasp_cube")
        frame[-1, 2] += 0.1
        self.assertEqual(frame.nbytes, 1624)
        np.testing.assert_array_equal(self.receive(frame.tobytes()), frame)

    def test_sdk_state_uses_simulation_pose(self):
        state = {
            "joint_pos": [0.0] * 26 + [0.2],
            "body_pos_w": [[1, 2, 0.7]] + [[0, 0, 0]] * 27,
            "body_quat_w": [[1, 0, 0, 0]] * 28,
            "sim_base_quat_wxyz": [0, 0, 0, 1],
        }
        frame = self.receive(json.dumps(state).encode(), sdk=True)
        np.testing.assert_allclose(frame[0], [1, 2, 0.7, 0, 0, 0, 1])
        np.testing.assert_allclose(frame[27, 3:], [0, -np.sin(0.1), 0, np.cos(0.1)])
        np.testing.assert_allclose(frame[-1], [*lab.layout()[1], 1, 0, 0, 0])

    def test_reject_imu_only_state(self):
        with self.assertRaisesRegex(ValueError, "sim_base_quat_wxyz"):
            lab.LabKinematics().sdk_frame(
                {"body_pos_w": [[0, 0, 0]], "body_quat_w": [[1, 0, 0, 0]]}
            )
