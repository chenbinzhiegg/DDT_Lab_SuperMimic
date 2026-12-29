"""Render a saved 50 Hz trajectory, with a second slow-motion view."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.mj import build


def render(source):
    poses = np.load(source)
    m = build(visual=True, egg=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [.25,0,.38]
    cam.distance, cam.elevation, cam.azimuth = 1.9, -26, 138
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    with mj.Renderer(m, 448, 640) as scene, imageio.get_writer(
        source.with_suffix(".mp4"), fps=25, codec="libx264", quality=8
    ) as video:
        for slow in (False, True):
            if slow:
                cam.elevation = -65
            for i in (range(32,111) if slow else range(0,len(poses),2)):
                d.qpos[:] = poses[i]
                mj.mj_forward(m,d)
                scene.update_scene(d,camera=cam)
                im = Image.fromarray(scene.render())
                draw = ImageDraw.Draw(im)
                yaw = np.degrees(np.arctan2(d.xmat[1,3],d.xmat[1,0]))
                draw.rectangle((0,0,640,34),fill="#102334")
                draw.text((12,7),f"D1H   /   {source.stem}    {0.25 if slow else 1}x    "
                          f"{i/50:.2f} s    Heading {yaw:+.1f} deg",font=font)
                for _ in range(2 if slow else 1):
                    video.append_data(np.asarray(im))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    render(p.parse_args().source)
