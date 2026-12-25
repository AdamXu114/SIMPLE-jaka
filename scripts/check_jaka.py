"""Offline JAKA handoff check. No display, external publisher or recording required."""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCENE = DATA / "scenes/1203_Laboratory_IsaacSim.usdz"


def check_assets():
    """Catch missing assets and Git LFS pointers before loading native libraries."""
    robot = DATA / "robots/jaka/Khan_mini_simplified"
    required = [
        SCENE,
        DATA / "scenes/conference_table.xml",
        DATA / "jaka_mf/teleop_jaka_mf.yaml",
        DATA / "jaka_mf/latest56k_pico_dr.yaml",
        DATA / "jaka_mf/latest56k_pico_dr.onnx",
        DATA / "robots/jaka/Khan_mini_simplified_new_bigfeet.xml",
        robot / "Khan_mini_simplified.usd",
        *[
            robot / f"configuration/Khan_mini_simplified_{part}.usd"
            for part in ("base", "physics", "sensor")
        ],
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.relative_to(ROOT)}")
        with path.open("rb") as stream:
            header = stream.read(64)
        if not header or header.startswith(b"version https://git-lfs"):
            raise ValueError(f"Run git lfs pull for {path.relative_to(ROOT)}")
    with zipfile.ZipFile(SCENE) as archive:
        if (
            not archive.namelist()[0].endswith((".usd", ".usdc", ".usda"))
            or archive.testzip()
        ):
            raise ValueError(f"Invalid USDZ archive: {SCENE}")
    print("OK: robot, policy, XML and USDZ archive", flush=True)


def check_layout():
    import mujoco
    import numpy as np
    from simple.jaka_lab import CUBE, TABLE, initial_frame

    names, frame = initial_frame()
    if len(set(names)) != 29 or frame.shape != (29, 7):
        raise ValueError("Expected 28 JAKA links and a cube")
    base, cube = frame[names.index("base_link")], frame[names.index(CUBE)]
    model = mujoco.MjModel.from_xml_path(str(TABLE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = np.array([-1], np.int32)
    distance = mujoco.mj_ray(
        model,
        data,
        np.array([*base[:2], 0.74]),
        np.array([1.0, 0.0, 0.0]),
        None,
        1,
        -1,
        geom,
    )
    if geom[0] < 0 or model.geom_bodyid[geom[0]] != model.body("conference_table").id:
        raise ValueError("No conference table ahead of JAKA")
    if not np.isclose(distance, 1, atol=0.01) or not np.isclose(cube[1], base[1]):
        raise ValueError(f"Unexpected starting layout: {base}, {cube}")
    np.testing.assert_allclose(model.geom(CUBE).size, 0.125)
    mujoco.mj_step(model, data, nstep=round(2 / model.opt.timestep))
    if not data.ncon or np.linalg.norm(data.body(CUBE).xpos - cube[:3]) > 0.005:
        raise ValueError("Cube did not settle on the tabletop")
    print(f"OK: 29 poses, table {distance:.3f} m ahead, cube stable", flush=True)


def make_demo(folder):
    """Generate two seconds of elbow motion in the recorder and fake hub layouts."""
    import mujoco
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from simple.jaka_lab import ROBOT
    from simple.jaka_rl.config import (
        DEFAULT_QPOS,
        JOINT_NAMES,
        NPZ_BODY_NAMES,
        NPZ_JOINT_NAMES,
    )

    folder.mkdir(parents=True, exist_ok=True)
    parquet = folder / "demo.parquet"
    npz = folder / "demo.npz"
    if parquet.exists() or npz.exists():
        raise FileExistsError(
            f"Choose a new --demo-dir, samples already exist in {folder}"
        )
    model = mujoco.MjModel.from_xml_path(str(ROBOT))
    data = mujoco.MjData(model)
    data.qpos[:] = DEFAULT_QPOS
    ids = [model.body(name).id for name in NPZ_BODY_NAMES]
    order = [JOINT_NAMES.index(name) for name in NPZ_JOINT_NAMES]
    times = np.arange(101) / 50
    joints, positions, quats = [], [], []
    velocities = np.empty((len(times), len(ids), 6))
    elbow = data.joint("Left_elbow_joint")
    rest = elbow.qpos[0]
    for i, t in enumerate(times):
        elbow.qpos[0] = rest - 0.35 * np.sin(np.pi * t / 2) ** 2
        elbow.qvel[0] = -0.175 * np.pi * np.sin(np.pi * t)
        mujoco.mj_forward(model, data)
        for j, body_id in enumerate(ids):
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocities[i, j], 0
            )
        joints.append(data.qpos[7:].copy())
        positions.append(data.xpos[ids])
        quats.append(data.xquat[ids])
    anchor = NPZ_BODY_NAMES.index("waist_yaw_Link")
    # The waist is stationary with identity orientation throughout this clip.
    actions = np.column_stack(
        (
            joints,
            np.zeros((len(times), 6)),
            np.asarray(positions)[:, anchor],
            np.asarray(quats)[:, anchor],
        )
    )
    pq.write_table(
        pa.table(
            {
                "timestamp": times,
                "actions": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 40)),
            }
        ),
        parquet,
    )
    np.savez(
        npz,
        fps=[50],
        joint_pos=np.asarray(joints)[:, order],
        joint_vel=np.gradient(np.asarray(joints)[:, order], times, axis=0),
        body_lin_vel_w=velocities[:, :, 3:],
        body_ang_vel_w=velocities[:, :, :3],
        body_pos_w=positions,
        body_quat_w=quats,
    )
    return parquet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo-dir",
        type=Path,
        help="Keep new demo.parquet and demo.npz in this directory",
    )
    args = parser.parse_args()
    check_assets()
    check_layout()
    with TemporaryDirectory() as tmp:
        path = make_demo(args.demo_dir or Path(tmp))
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/replay_jaka_lab.py"),
                "--parquet",
                str(path.resolve()),
                "--check",
            ],
            cwd=ROOT,
            check=True,
        )
    print("OK: synthetic Parquet replay with the MF policy")


if __name__ == "__main__":
    main()
