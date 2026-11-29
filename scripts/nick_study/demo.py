"""Render the first held-out reset using each policy's saved qpos; no rerolling."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from deployment import OUT, SCENE
from PIL import Image, ImageDraw, ImageFont


def render(out, clips, command=0.5, show_position=False):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth = 92
    camera.elevation = -10
    camera.distance = 2.65
    width, height = 420, 288
    tracks = [np.load(p) for _, p in clips]
    span = max(len(x) for x in tracks)
    writer = imageio_ffmpeg.write_frames(
        str(out),
        (width * len(clips), height + 48),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "21", "-movflags", "+faststart"],
        macro_block_size=2,
    )
    writer.send(None)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    try:
        with mujoco.Renderer(model, height, width) as renderer:
            for k in range(0, span, 2):
                frame = Image.new("RGB", (width * len(clips), height + 48), "#182129")
                draw = ImageDraw.Draw(frame)
                for col, ((name, _), q) in enumerate(zip(clips, tracks)):
                    index = min(k, len(q) - 1)
                    data.qpos[:] = q[index]
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = [data.qpos[0], data.qpos[1], 0.65]
                    renderer.update_scene(data, camera=camera)
                    frame.paste(Image.fromarray(renderer.render()), (col * width, 48))
                    state = "fell" if len(q) < 500 and k >= len(q) - 1 else "walking"
                    draw.text((col * width + 10, 4), name, fill="white", font=font)
                    detail = f"{(k + 1) * 0.02:.1f} s     {state}     command {command:.1f} m/s"
                    if show_position:
                        detail = f"{(k + 1) * 0.02:.1f} s   {state}   x {data.qpos[0]:.1f} m    y {data.qpos[1]:+.1f} m"
                    draw.text(
                        (col * width + 10, 25),
                        detail,
                        fill="#c9dce7",
                        font=font,
                    )
                writer.send(np.asarray(frame).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["transfer", "adapt", "calibration", "fresh"])
    mode = parser.parse_args().mode
    target = Path("logs/nick_overnight")
    if mode == "transfer":
        clips = [
            ("FastSAC | seed 1", OUT / "full/baseline_1.npy"),
            ("FastSAC + SEM | seed 1", OUT / "full/sem_1.npy"),
            ("Frozen CMA gait | seed 11", OUT / "full/nominal_11.npy"),
        ]
    elif mode == "calibration":
        clips = [
            ("Original command | FastSAC seed 1", target / "calibration/identity.npy"),
            ("Calibrated command | same policy", target / "calibration/selected.npy"),
        ]
    elif mode == "fresh":
        clips = [
            ("CMA gait | 0.6 m/s", target / "warp_transfer/cma_raw.npy"),
            ("FastSAC | 0.6 m/s", target / "warp_transfer/fastsac_raw.npy"),
            ("FastSAC + gain and path | 0.6 m/s", target / "warp_transfer/fastsac_gain_path.npy"),
        ]
    else:
        clips = [
            ("Frozen CMA gait | seed 11", OUT / "full/nominal_11.npy"),
            ("Target-adapted CMA | seed 11", target / "adapt/source_11.npy"),
            ("Cold-start CMA | seed 11", target / "adapt/cold_11.npy"),
        ]
    render(target / (mode + ".mp4"), clips, command=0.6 if mode == "fresh" else 0.5, show_position=mode == "fresh")
