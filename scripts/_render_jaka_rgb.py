"""Isaac worker. Keep Kit in its own process, separate from LeRobot and PyArrow."""

import argparse
import sys
from pathlib import Path


def render(app, job):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from view_jaka_lab import apply_frame, compose_lab

    with np.load(job / "poses.npz") as src:
        poses = src["poses"]
        names = list(src["names"])
        height, width = map(int, src["resolution"])
    order, _, ops, camera = compose_lab()
    if names != order:
        raise ValueError("Inconsistent body names")
    camera.CreateVerticalApertureAttr(20.0 * height / width)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(camera.GetPath()), (width, height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    try:
        apply_frame(ops, poses[0])
        for _ in range(60):
            app.update()
        for _ in range(1500):
            if not omni.usd.get_context().get_stage_loading_status()[2]:
                break
            app.update()
        else:
            raise RuntimeError("Lab assets not ready")
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0)
        dest = np.lib.format.open_memmap(
            job / "rgb.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(poses), height, width, 3),
        )
        for i, frame in enumerate(poses):
            apply_frame(ops, frame)
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0)
            pixels = rgb.get_data()
            if (
                pixels.shape[:2] != (height, width)
                or pixels.dtype != np.uint8
                or not pixels[..., :3].any()
            ):
                raise ValueError(f"Invalid head RGB at frame {i}: {pixels.shape}")
            dest[i] = pixels[..., :3]
            if i % 25 == 0 or i == len(poses) - 1:
                print(f"Captured {i + 1}/{len(poses)}", flush=True)
        dest.flush()
        (job / "complete").touch()
    finally:
        rgb.detach(product)
        product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "width": 640,
            "height": 360,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 0,
        }
    )
    try:
        render(app, args.job)
    finally:
        app.close()
