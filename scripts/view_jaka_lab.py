"""View JAKA Lab in Isaac Sim from live ZMQ feedback or an exported trajectory."""

import argparse
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
LAB = DATA / "scenes/1203_Laboratory_IsaacSim.usdz"
JAKA = DATA / "robots/jaka/Khan_mini_simplified/Khan_mini_simplified.usd"


def compose_lab():
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # Keep all viewer edits in the temporary stage.
    stage.DefinePrim("/World/Lab").GetReferences().AddReference(str(LAB))
    UsdGeom.Xform.Define(stage, "/World/JakaMount")
    robot = stage.DefinePrim("/World/JakaMount/JAKA")
    robot.GetReferences().AddReference(str(JAKA))
    neck = robot.GetChild("Neck_pitch_Link")
    if not neck or not stage.GetPrimAtPath("/World/Lab/Laboratory"):
        raise RuntimeError("Could not compose the laboratory or JAKA USD")

    # Camera_Link offset in the neck frame. USD cameras look down -Z.
    camera = UsdGeom.Camera.Define(stage, neck.GetPath().AppendChild("JakaHead"))
    eye = Gf.Vec3d(0.0665, 0, 0.055)
    pose = Gf.Matrix4d().SetLookAt(eye, eye + Gf.Vec3d.XAxis(), Gf.Vec3d.ZAxis())
    camera.AddTransformOp().Set(pose.GetInverse())
    camera.CreateClippingRangeAttr((0.05, 100.0))
    camera.CreateHorizontalApertureAttr(20.0)
    camera.CreateFocalLengthAttr(7.0)

    from simple.jaka_lab import initial_frame

    names, initial = initial_frame()
    ops = pose_ops(stage, robot, names)
    apply_frame(ops, initial)
    return names, initial, ops, camera


def view(app, trajectory=None, once=False, live=False, state_zmq_connect=None):
    import omni.ui as ui
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import (
        create_viewport_window,
        get_active_viewport_window,
    )

    from simple.jaka_lab import CUBE

    names, initial, ops, camera = compose_lab()
    main = get_active_viewport_window()
    x, y = initial[names.index("base_link"), :2]
    cube_x = initial[names.index(CUBE), 0]
    set_camera_view(eye=[x - 0.6, y - 2.25, 1.65], target=[(x + cube_x) / 2, y, 0.78])
    head = create_viewport_window("JAKA Head", width=640, height=480)
    head.viewport_api.camera_path = str(camera.GetPath())
    head.viewport_api.resolution = (640, 480)
    app.update()
    ui.Workspace.get_window(head.title).dock_in(
        ui.Workspace.get_window(main.title), ui.DockPosition.RIGHT, 0.42
    )
    print("JAKA dual view ready", flush=True)
    if trajectory:
        play(app, ops, names, trajectory, once)
    elif live or state_zmq_connect:
        follow(app, ops, state_zmq_connect)
    while app.is_running():
        app.update()


def pose_ops(stage, robot, names):
    from pxr import UsdGeom

    from simple.jaka_lab import CUBE

    ops = []
    for name in names:
        link = (
            stage.GetPrimAtPath(f"/World/Lab/{CUBE}")
            if name == CUBE
            else robot.GetChild(name)
        )
        if not link:
            raise ValueError(f"Missing USD body: {name}")
        ops.append(UsdGeom.Xformable(link).MakeMatrixXform())
    return ops


def apply_frame(ops, frame):
    from pxr import Gf, Sdf

    with Sdf.ChangeBlock():
        for op, (x, y, z, w, i, j, k) in zip(ops, frame, strict=True):
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Quatd(w, i, j, k))
            op.Set(matrix.SetTranslateOnly(Gf.Vec3d(x, y, z)))


def follow(app, ops, state_zmq_connect=None):
    import numpy as np
    import zmq

    from simple.jaka_lab import ENDPOINT, LabKinematics

    fk = LabKinematics() if state_zmq_connect else None
    endpoint = state_zmq_connect or ENDPOINT
    with zmq.Context.instance().socket(zmq.SUB) as sock:
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.subscribe(b"")
        sock.connect(endpoint)
        print(
            f"Following {'SDK state' if fk else 'lab poses'} at {endpoint}", flush=True
        )
        while app.is_running():
            if sock.poll(0):
                if fk:
                    frame = fk.sdk_frame(sock.recv_json())
                else:
                    frame = np.frombuffer(sock.recv(), dtype=np.float64).reshape(
                        len(ops), 7
                    )
                apply_frame(ops, frame)
            app.update()


def play(app, ops, names, trajectory, once):
    import numpy as np

    with np.load(trajectory) as data:
        order = list(data["names"])
        poses = data["poses"][:, [order.index(n) for n in names]]
        fps = float(data["fps"])
    start = time.monotonic()
    previous = -1
    while app.is_running():
        index = int((time.monotonic() - start) * fps)
        index = min(index, len(poses) - 1) if once else index % len(poses)
        if index != previous:
            apply_frame(ops, poses[index])
            previous = index
            if once and index == len(poses) - 1:
                return
        app.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trajectory", type=Path)
    source.add_argument(
        "--live", action="store_true", help="Subscribe to binary lab poses over IPC"
    )
    source.add_argument(
        "--state-zmq-connect",
        metavar="URL",
        help="Subscribe to C++ SDK simulation state JSON, e.g. tcp://127.0.0.1:28731",
    )
    parser.add_argument("--once", action="store_true")
    args, sys.argv[1:] = parser.parse_known_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": False,
            "multi_gpu": False,
            "window_width": 1680,
            "window_height": 900,
            "width": 960,
            "height": 720,
        }
    )
    try:
        view(app, args.trajectory, args.once, args.live, args.state_zmq_connect)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
