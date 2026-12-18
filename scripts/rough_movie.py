"""合成三组同步 MuJoCo 视频和对应的机身横滚曲线。"""
import argparse
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.getenv("CJK_FONT",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), size)


def movie(folder, output):
    ff = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not ff:
        from imageio_ffmpeg import get_ffmpeg_exe
        ff = get_ffmpeg_exe()
    names = ["zero","active","learned"]
    titles = ["对称站姿 · 无差动", "手写横滚反馈", "世界模型 + BPTT"]
    colors = ["#f3a55a","#95baff","#52e5be"]
    run = json.loads((folder/"config.json").read_text())
    records = [json.loads((folder/f"{n}-65/result.json").read_text()) for n in names]
    rows = [np.loadtxt(folder/f"{n}-65/physics.csv",delimiter=",",skiprows=1) for n in names]
    times = rows[0][:,0]
    rolls = [np.degrees(r[:,10]) for r in rows]
    if [r["controller"] for r in records] != names or not all(
            r["geometry"] == records[0]["geometry"] for r in records):
        raise ValueError("对照组或地形不一致")
    args = [ff,"-loglevel","error"]
    for n in names:
        args.extend(["-i",str(folder/f"{n}.mp4")])
    filt = "".join(f"[{i}:v]crop=1280:540:0:84,scale=640:270[v{i}];" for i in range(3))
    args += ["-filter_complex",filt+"[v0][v1][v2]hstack=inputs=3",
             "-frames:v","163","-pix_fmt","rgb24","-f","rawvideo","-"]
    enc = [ff,"-loglevel","error","-n","-f","rawvideo","-s","1920x900","-pix_fmt","rgb24",
           "-r","25","-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
           "-movflags","+faststart",str(output)]
    base = Image.new("RGB",(1920,900),"#0b1626")
    draw = ImageDraw.Draw(base)
    def text(x,y,label,size,color="#f4f8ff",anchor="lm"):
        draw.text((x,y),label,font=font(size),fill=color,anchor=anchor)
    text(40,46,"D1H   /   崎岖地形上的横滚控制",37)
    text(1876,46,f"MuJoCo    ·    峰高 6.5 cm    ·    训练种子 {run['seed']}",24,"#aec4da","rm")
    for j, title in enumerate(titles):
        x = 640*j
        draw.rectangle((x+1,88,x+638,146),fill="#162840")
        text(x+25,116,title,26,colors[j])
        text(x+25,459,f"全程峰值 {records[j]['peak_roll_deg']:.2f}°",25,colors[j])
        text(x+610,459,f"最大侧偏 {100*records[j]['peak_y_m']:.1f} cm",22,"#d5dfed","rm")
    text(42,530,"机身横滚角  (°)",26)
    text(1870,530,"轮速平衡与基础站姿共用，学习策略决定左右腿屈膝量之差",22,"#a6bfd7","rm")
    xs = 110 + times * 270
    for v in range(-6,7,3):
        y = 694 - v*17
        draw.line((110,y,1865,y), fill="#50677e" if v==0 else "#23364b",width=2)
        text(88,y,str(v),20,"#aec4da","rm")
    for i in range(7):
        text(110+i*270,840,f"{i} s",20,"#aec4da","mm")
    with subprocess.Popen(args,stdout=subprocess.PIPE) as decoder, subprocess.Popen(enc,stdin=subprocess.PIPE) as writer:
        for i in range(163):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            pixels = decoder.stdout.read(1920*270*3)
            frame.paste(Image.frombytes("RGB",(1920,270),pixels),(0,147))
            n = (2*i+1)*10
            x = xs[n-1]
            draw.line((x,575,x,810),fill="#d1e0ee",width=1)
            for j, r in enumerate(rolls):
                y = 694-r[n-1]*17
                draw.line(list(zip(xs[:n:3],694-r[:n:3]*17)),fill=colors[j],width=4)
                draw.ellipse((x-6,y-6,x+6,y+6),fill=colors[j])
                text(640*j+610,116,f"{r[n-1]:+.2f}°",25,colors[j],"rm")
            if i==95:
                frame.save(output.with_suffix(".png"))
            writer.stdin.write(frame.tobytes())
    if decoder.returncode or writer.returncode:
        raise RuntimeError("视频合成失败")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    movie(a.folder,a.output)
