"""Re-render recorded JAKA base poses and joints, then export OpenHLM LeRobot v2.1."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from simple.datasets import convert_jaka_raw_to_lerobot as converter
from simple.datasets.jaka_schema import JAKA_JOINT_NAMES
from simple.jaka_lab import LabKinematics, body_names


def trajectory(data, aligned=False):
    info = data["info"]
    if info["anchor_body_name"] != "base_link" or info["quaternion_order"] != "wxyz":
        raise ValueError("Requires base_link and wxyz")
    if info["state_names"][:27] != JAKA_JOINT_NAMES:
        raise ValueError("Expected raw JAKA joint order")
    fk = LabKinematics()
    frames = []
    for i, row in enumerate(data["data"]):
        if row["idx"] != i:
            raise ValueError(f"Expected contiguous frame index {i}")
        state = (row.get("raw") or {}).get("state") or {}
        if "base_pos_w" not in state or "sim_base_quat_wxyz" not in state:
            raise ValueError(
                f"Frame {i} requires raw.state.base_pos_w and sim_base_quat_wxyz. "
                "Use an SDK recording with simulation base poses."
            )
        try:
            position = np.array(state["base_pos_w"], dtype=np.float64)
            if aligned:
                if i == 0:
                    offset = fk.start[:2] - position[:2]
                position[:2] += offset
            frame = fk.frame(position, state["sim_base_quat_wxyz"], row["state"][:27])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid recorded pose at {i}: {exc}") from exc
        frames.append(frame)
    return np.stack(frames)


def render_episode(ep, raw, job, aligned):
    import shutil

    import cv2

    data = json.loads((ep.path / "data.json").read_text())
    frames = trajectory(data, aligned)
    h, w, c = ep.image_shape
    if c != 3 or w % 2 or h % 2:
        raise ValueError("Expected even RGB dimensions for MP4")
    job.mkdir(parents=True)
    np.savez(
        job / "poses.npz",
        poses=frames,
        names=body_names(),
        resolution=[h, w],
        fps=ep.frequency,
    )
    worker = Path(__file__).with_name("_render_jaka_rgb.py")
    subprocess.run([sys.executable, str(worker), str(job)], check=True)
    if not (job / "complete").exists():
        raise RuntimeError(f"Incomplete capture in {job}")
    rgb = np.load(job / "rgb.npy", mmap_mode="r")
    if rgb.shape != (len(frames), h, w, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB array {rgb.shape}")
    raw.mkdir(parents=True)
    video = raw / "videos/head_image_left.mp4"
    video.parent.mkdir()
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), ep.frequency, (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot encode {video}")
    try:
        for row, image in zip(data["data"], rgb, strict=True):
            row["head_image_left"]["video_path"] = "videos/head_image_left.mp4"
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    del rgb
    (job / "rgb.npy").unlink()
    video_info = data["info"]["video"]
    video_info["codec"] = "mp4v"
    video_info["cameras"]["head_image_left"].update(
        path="videos/head_image_left.mp4",
        codec="mp4v",
        frames=len(frames),
        height=h,
        width=w,
    )
    data["info"]["render"] = {
        "source": str(ep.path),
        "engine": "Isaac Sim",
        "camera": "JakaHead",
        "base": "aligned" if aligned else "world",
        "cube": "static",
    }
    (raw / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    if (ep.path / "data.parquet").is_file():
        shutil.copyfile(ep.path / "data.parquet", raw / "data.parquet")


def verify(output, sources):
    """Compare every exported label to the original conversion and RGB to the new video."""
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    info = json.loads((output / "lerobot/meta/info.json").read_text())
    files = sorted((output / "lerobot/data").glob("chunk-*/episode_*.parquet"))
    if info["codebase_version"] != "v2.1" or len(files) != len(sources):
        raise ValueError("Unexpected dataset version or episode count")
    for key, names in (
        ("state", converter.POLICY_STATE_NAMES),
        ("actions", converter.POLICY_ACTION_NAMES),
    ):
        if info["features"][key]["names"] != names:
            raise ValueError(f"Unexpected {key} order")
    for idx, (source, path) in enumerate(zip(sources, files, strict=True)):
        ep = converter.inspect_episode(source)
        states, actions = converter.reorder(ep.states, ep.actions)
        reader = converter.VideoReader(output / "rendered_raw" / f"episode_{idx:04d}")
        count = 0
        previous = None
        changes = 0
        try:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
                for row in batch.to_pylist():
                    if row["frame_index"] != count or row["episode_index"] != idx:
                        raise ValueError("Incorrect row order")
                    np.testing.assert_allclose(
                        row["timestamp"], count / ep.frequency, atol=1e-5
                    )
                    np.testing.assert_array_equal(row["state"], states[count])
                    np.testing.assert_array_equal(row["actions"], actions[count])
                    image = np.asarray(
                        Image.open(io.BytesIO(row["head_image_left"]["bytes"]))
                    )
                    expected = reader.read(
                        {
                            "head_image_left": {
                                "video_path": "videos/head_image_left.mp4",
                                "frame_index": count,
                            }
                        }
                    )
                    np.testing.assert_array_equal(image, expected)
                    if not image.any():
                        raise ValueError(f"Black frame {count}")
                    if previous is not None and not np.array_equal(previous, image):
                        changes += 1
                    previous = image
                    count += 1
            reader.check_end()
        finally:
            reader.close()
        if count != len(ep.rows):
            raise ValueError("Frame count mismatch")
        print(
            f"Verified episode {idx}: {count} paired RGB/state/actions, {changes} changed images"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="simple/jaka_lab")
    parser.add_argument(
        "--aligned", action="store_true", help="Translate initial XY to lab start"
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--task", help="Optional instruction override for the training dataset"
    )
    args = parser.parse_args()
    sources = converter.find_episodes(args.data_dir.resolve())
    out = args.output.resolve()
    if not args.verify_only:
        if out.is_relative_to(args.data_dir.resolve()):
            raise ValueError("Keep output outside the input dataset")
        out.mkdir(parents=True, exist_ok=False)
        for i, source in enumerate(sources):
            name = f"episode_{i:04d}"
            render_episode(
                converter.inspect_episode(source),
                out / "rendered_raw" / name,
                out / "playback" / name,
                args.aligned,
            )
        flags = [
            "--data-dir",
            str(out / "rendered_raw"),
            "--output",
            str(out / "lerobot"),
            "--repo-id",
            args.repo_id,
        ]
        if args.task:
            flags += ["--task", args.task]
        if converter.main(flags):
            raise RuntimeError("LeRobot conversion failed")
    verify(out, sources)


if __name__ == "__main__":
    main()
