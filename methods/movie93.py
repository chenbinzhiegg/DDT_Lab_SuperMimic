"""Render a J93 clean trajectory alongside measured yaw and wheel load."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from methods.landing import spans
from supermimic.mj import build


def render(folder,dest):
    trace = np.load(folder/'trace.npy')
    poses = np.load(folder/'poses.npy')
    yaw = np.degrees(np.unwrap(trace[:,4]))
    a,b = max(spans((trace[:,:2]<5).all(1)),key=lambda p:p[1]-p[0])
    load = trace[:,:2].sum(1)
    m = build(visual=True,egg=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [.42,0,.35]
    cam.distance,cam.azimuth = 2.05,125
    small = ImageFont.truetype('DejaVuSans.ttf',15)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf',22)
    teal,gold = '#5fe7c4','#ffbf65'
    with mj.Renderer(m,416,576) as renderer,imageio.get_writer(
            dest,fps=25,codec='libx264',quality=8) as video:
        for slow in [False,True]:
            cam.elevation = -66 if slow else -18
            for i in (range(37,110) if slow else range(0,150,2)):
                k = 10*i
                frame = Image.new('RGB',(960,480),'#0e1b2c')
                draw = ImageDraw.Draw(frame)
                d.qpos[:] = poses[i]
                mj.mj_forward(m,d)
                renderer.update_scene(d,camera=cam)
                frame.paste(Image.fromarray(renderer.render()),(0,64))
                draw.text((18,18),'D1H   /   J93     Launch & landing',font=bold)
                draw.text((611,23),f'MuJoCo    {i/50:.2f} s      {0.25 if slow else 1}x',font=small)
                for y,values,scale,label,color in [(130,yaw,110,'Heading  (deg)',teal),
                                                     (305,load,1800,'Wheel load  (N)',gold)]:
                    draw.text((610,y-34),label,font=small)
                    draw.text((855,y-40),f'{values[k]:.1f}',font=bold,fill=color)
                    draw.rectangle((610,y,934,y+104),fill='#182b42')
                    draw.rectangle((610+a*.216,y,610+b*.216,y+104),fill='#275064')
                    if y==130:
                        draw.line((610,y+19,934,y+19),fill='#62828c')
                    pts = [(610+t*.216,y+104-104*values[t]/scale) for t in range(0,k+1,2)]
                    if len(pts)>1:
                        draw.line(pts,fill=color,width=2)
                    draw.line((610+k*.216,y,610+k*.216,y+104),fill='white')
                draw.text((610,433),f'Flight  {(b-a)*2} ms    /    {yaw[b-1]-yaw[a-1]:.2f} deg',
                          fill=teal,font=small)
                for _ in range(2 if slow else 1):
                    video.append_data(np.asarray(frame))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    render(**vars(p.parse_args()))
