"""Replay one JAKA MF episode in the laboratory. Run from SIMPLE with .venv/bin/python."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

DATA = Path(__file__).resolve().parents[1] / "data"
CONFIG = DATA / "jaka_mf/latest56k_pico_dr.yaml"
HZ = 50


def reference(path, cfg, folder):
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation, Slerp
    from simple.jaka_rl.config import JOINT_NAMES

    table = pq.read_table(path, columns=["actions", "timestamp"])
    a = np.asarray(table["actions"].to_pylist(), dtype=float)
    t = table["timestamp"].to_numpy().astype(float)
    if a.shape != (len(t), 40) or len(t) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected at least two finite 40-D JAKA actions")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing timestamps in seconds")
    t -= t[0]
    clock = np.minimum(np.arange(round(t[-1] * HZ) + 1) / HZ, t[-1])
    if np.any(np.linalg.norm(a[:, 36:40], axis=1) < 1e-8):
        raise ValueError(
            "Missing waist quaternion. Check for empty Pico frames in the recording."
        )
    # Recorded waist pose avoids long-term drift from integrating velocity.
    rot = Rotation.from_quat(a[:, [37, 38, 39, 36]])
    heading = Rotation.from_euler("z", -rot[0].as_euler("ZYX")[0])
    quat = (heading * Slerp(t, rot)(clock)).as_quat()[:, [3, 0, 1, 2]]
    pos = heading.apply(a[:, 33:36] - [a[0, 33], a[0, 34], 0])
    motion = cfg["motion"]
    order = [JOINT_NAMES.index(name) for name in motion["npz_joint_names"]]

    def sample(values):
        return np.column_stack([np.interp(clock, t, v) for v in values.T])

    joints = sample(a[:, order])
    # The MF observation reads only the waist from the body arrays.
    xyz = np.zeros((len(clock), len(motion["npz_body_names"]), 3))
    wxyz = np.zeros((*xyz.shape[:2], 4))
    wxyz[:, :, 0] = 1
    anchor = motion["npz_body_names"].index(motion["anchor_body_name"])
    xyz[:, anchor] = sample(pos)
    wxyz[:, anchor] = quat
    motion["motion_path"] = str(folder / "ref.npz")
    np.savez(
        motion["motion_path"],
        joint_pos=joints,
        joint_vel=np.zeros_like(joints),
        body_pos_w=xyz,
        body_quat_w=wxyz,
        body_lin_vel_w=np.zeros_like(xyz),
        body_ang_vel_w=np.zeros_like(xyz),
        fps=HZ,
    )
    config = folder / "policy.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return config, len(clock)


def simulate(path, folder):
    import gymnasium as gym
    import mujoco
    import simple.envs  # noqa: F401
    from simple.agents.jaka_mf_agent import JakaMFAgent
    from simple.jaka_rl.config import DEFAULT_QPOS
    from simple.jaka_lab import body_names, poses as world_poses

    config, count = reference(path, yaml.safe_load(CONFIG.read_text()), folder)
    env = gym.make(
        "simple/JakaLabTeleop-v0",
        lab_camera=False,
        obs_visual=False,
        sim_mode="mujoco",
        headless=True,
        render_hz=HZ,
        physics_dt=0.002,
    )
    try:
        env.reset()
        robot = env.unwrapped.task.robot
        m, d = robot.mjModel, robot.mjData
        d.qpos[:34] = DEFAULT_QPOS[:34]
        d.qpos[:3] = env.unwrapped.task.base_position
        names = body_names()
        ids = [m.body(name).id for name in names]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        agent = JakaMFAgent(
            robot,
            policy_config=str(config),
            policy_model=str(CONFIG.with_suffix(".onnx")),
            controller="offline",
            motion_backend="raw_npz",
            inference_backend="onnx-cpu",
            rl_rate=HZ,
            num_substeps=10,
        )
        try:
            robot.elastic_band.enable = False
            agent.policy.set_policy_mode(source="parquet")
            frames = []
            for i in range(count):
                # StateProcessor advances before inference. Hold frame zero for one tick.
                agent.policy.state_dict["paused"] = i == 0
                cmd = agent.get_action(None)
                robot.step(cmd)
                mujoco.mj_forward(m, d)
                frames.append(world_poses(d, ids))
            poses = np.stack(frames)
            if not np.isfinite(poses).all():
                raise RuntimeError("Non-finite simulation result")
            print(
                f"{count} MF frames, base height {poses[:, 0, 2].min():.3f}..{poses[:, 0, 2].max():.3f} m",
                flush=True,
            )
            np.savez(
                folder / "poses.npz",
                poses=poses,
                names=names,
                fps=HZ,
            )
        finally:
            agent.close()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--parquet", type=Path)
    src.add_argument(
        "--data-dir", type=Path, help="LeRobot level directory (or JAKA_DATA_DIR)"
    )
    parser.add_argument("--episode", type=int, help="Episode index (default 0)")
    parser.add_argument(
        "--once", action="store_true", help="Hold the last frame instead of looping"
    )
    parser.add_argument(
        "--check", action="store_true", help="Only run the MF simulation"
    )
    args = parser.parse_args()
    path = args.parquet
    if path is not None and args.episode is not None:
        parser.error(
            "--episode selects a file under --data-dir and cannot accompany --parquet"
        )
    if path is None:
        episode = args.episode or 0
        if episode < 0:
            parser.error("--episode must be non-negative")
        root = args.data_dir or os.environ.get("JAKA_DATA_DIR")
        if not root:
            # Keep the short local command usable without pinning a particular recording.
            roots = sorted((DATA / "teleop_jaka_mf").glob("*/level-0/data/chunk-*"))
            if not roots:
                parser.error(
                    "Pass --parquet or --data-dir. For a sample run scripts/check_jaka.py --demo-dir .test-output/jaka"
                )
            root = roots[-1].parents[1]
        matches = list(Path(root).glob(f"data/chunk-*/episode_{episode:06d}.parquet"))
        if len(matches) != 1:
            parser.error(
                f"Expected one episode {episode} under {root}, found {len(matches)}"
            )
        path = matches[0]
    if not path.is_file():
        parser.error(f"Episode not found: {path}")
    print(path, flush=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        simulate(path, folder)
        if not args.check:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("view_jaka_lab.py")),
                    "--trajectory",
                    str(folder / "poses.npz"),
                    *(["--once"] if args.once else []),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
