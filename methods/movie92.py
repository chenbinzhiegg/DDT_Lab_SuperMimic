"""Synchronized J92 baseline and policy video, from unmodified MuJoCo poses."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.mj import build


def render(folder,dest):
    report = json.loads((folder/'summary.json').read_text())
    m = build(visual=True,egg=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0 if report['stage']=='A' else .42,0,.36]
    cam.distance,cam.elevation,cam.azimuth = 1.82,-16,113
    font = ImageFont.truetype('DejaVuSans.ttf',16)
    head = ImageFont.truetype('DejaVuSans-Bold.ttf',20)
    names = ['base','policy']
    poses = [np.load(folder/f'{n}.npy') for n in names]
    traces = [np.load(folder/f'{n}-trace.npy') for n in names]
    colors = ['#ffb960','#58e6cb']
    with mj.Renderer(m,384,512) as renderer,imageio.get_writer(
            dest,fps=25,codec='libx264',quality=8) as video:
        for slow in [False,True]:
            for i in (range(63,140) if slow else range(0,150,2)):
                frame = Image.new('RGB',(1024,544),'#101f30')
                draw = ImageDraw.Draw(frame)
                draw.text((18,12),f"D1H   /   J92-{report['stage']}      MuJoCo      "
                          f"{i/50:.2f} s      {0.25 if slow else 1}x",font=head)
                for j,n in enumerate(names):
                    x = 512*j
                    d.qpos[:] = poses[j][i]
                    mj.mj_forward(m,d)
                    renderer.update_scene(d,camera=cam)
                    frame.paste(Image.fromarray(renderer.render()),(x,82))
                    r = report[n]['clean']
                    label = 'Original controller' if not j else 'Learned flexion + soft PD'
                    draw.text((x+18,52),label,font=head,fill=colors[j])
                    draw.text((x+18,474),f"Landing peak  {r['peak_N']:.0f} N    |    "
                              f"Rebound  {r['bounce_ms']} ms",font=font)
                    for k,side in enumerate(['L','R']):
                        load = traces[j][i*10,k]
                        a = x+18+k*240
                        draw.text((a,509),f"{side}  {load:4.0f} N",font=font)
                        draw.rectangle((a+94,514,a+225,524),fill='#344658')
                        if load>=5:
                            draw.rectangle((a+94,514,a+94+min(131,load*.13),524),fill=colors[j])
                for _ in range(2 if slow else 1):
                    video.append_data(np.asarray(frame))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    render(**vars(p.parse_args()))
