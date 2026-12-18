"""Generate a 50 Hz planar reference and 25 fps teaching video. Requires Pillow and FFmpeg."""

import csv
import os
import subprocess
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "media/trajectory"
TEAL, ORANGE, INK, SOFT = "#4ce1c0", "#ffb568", "#101d32", "#9aacc2"
DT = 0.02


def commands(t):
    ramp = min(1.0, max(0.0, min(t - 1, 11 - t)))
    speed = 0.72 * (1 - cos(pi * ramp)) / 2
    for start, duration, sign in [(2, 2, 1), (4, 4, -1), (8, 2, 1)]:
        if start <= t < start + duration:
            return speed, sign * 0.9 * sin(pi * (t - start) / duration) ** 2
    return speed, 0.0


def trajectory():
    x = y = yaw = 0.0
    for k in range(601):
        t = k / 50
        v, w = commands(t)
        yield t, v, w, x, y, yaw
        mid = yaw + 0.5 * w * DT
        x += v * cos(mid) * DT
        y += v * sin(mid) * DT
        yaw += w * DT


rows = list(trajectory())
scale = 960 / rows[-1][3]
path = [(150 + x * scale, 401 - y * scale) for _, _, _, x, y, _ in rows]


@lru_cache(None)
def font(size, bold):
    name = "STHeiti Medium.ttc" if bold else "STHeiti Light.ttc"
    return ImageFont.truetype(
        os.getenv("CJK_FONT", "/System/Library/Fonts/" + name), size
    )


def label(d, x, y, s, size, color="white", bold=False, anchor="lm"):
    d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)


def base():
    im = Image.new("RGB", (1280, 720), INK)
    d = ImageDraw.Draw(im)
    label(d, 50, 50, "D1H   /   双移线", 35, "white", True)
    label(d, 386, 52, "目标轨迹   ·   非仿真回放", 22, SOFT)
    d.rounded_rectangle((42, 98, 1238, 475), 20, fill="#192c44")
    spacing = scale / 2
    for k in range(-1, 14):
        for j in range(-3, 2):
            x, y = 150 + k * spacing, 401 + j * spacing
            if 55 < x < 1225 and 105 < y < 470:
                d.ellipse((x - 2, y - 2, x + 2, y + 2), "#38516b")
    for j in range(0, 600, 10):
        d.line(path[j : j + 6], fill="#7991ad", width=4)
    for x, y in (path[0], path[-1]):
        d.ellipse((x - 11, y - 11, x + 11, y + 11), outline="white", width=2)
    label(d, 150, 453, "起点", 18, SOFT, anchor="mm")
    label(d, 1110, path[-1][1] - 63, "终点", 18, SOFT, anchor="mm")
    d.line((1020, 453, 1020 + spacing, 453), SOFT, 3)
    label(d, 1030 + spacing, 453, "0.5 m", 17, SOFT)
    for j, baseline, amp, c, name in [
        (1, 559, 60, TEAL, "前进速度"),
        (2, 635, 45, ORANGE, "转向角速度"),
    ]:
        label(d, 52, baseline - 34, name, 20, SOFT)
        d.line((310, baseline, 1210, baseline), "#455970", 1)
        d.line(
            [(310 + i * 1.5, baseline - r[j] * amp) for i, r in enumerate(rows)], c, 4
        )
    for i in range(0, 13, 2):
        label(d, 310 + i * 75, 697, str(i) + " s", 16, SOFT, anchor="mm")
    return im


def frame(bg, i):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    t, v, w, _x, _y, yaw = rows[i]
    phase = next(
        s
        for stop, s in [
            (1, "站稳"),
            (2, "加速"),
            (4, "左转"),
            (8, "右转"),
            (10, "回正"),
            (11, "减速"),
            (13, "停稳"),
        ]
        if t < stop
    )
    label(d, 1230, 52, f"{t:05.2f}  /  12.00 s", 24, SOFT, anchor="rm")
    label(d, 83, 142, phase, 26, TEAL, True)
    label(d, 83, 183, f"航向角   {yaw * 180 / pi:+.1f}°", 20, SOFT)
    if i:
        d.line(path[: i + 1], TEAL, 6)
    # A schematic overhead icon. Heading is positive counterclockwise.
    cx, cy = path[i]

    def polygon(points, color):
        d.polygon(
            [
                (cx + u * cos(yaw) - z * sin(yaw), cy - u * sin(yaw) - z * cos(yaw))
                for u, z in points
            ],
            color,
        )

    def box(a, b, c, e, color):
        polygon([(a, b), (a, e), (c, e), (c, b)], color)

    box(-7, -29, 7, 29, "#839ab3")
    for h in (-27, 27):
        box(-22, h - 7, 22, h + 7, "#08121e")
        for k in range(-17, 19, 7):
            box(k, h - 5, k + 2, h + 5, "#475d76")
    box(-24, -18, 24, 18, "#e2ebf4")
    box(-17, -13, 17, 13, "#263f59")
    polygon([(-6, -9), (10, 0), (-6, 9)], TEAL)
    polygon([(32, -8), (45, 0), (32, 8)], "white")
    label(d, 52, 563, f"{v:.2f} m/s", 26, TEAL, True)
    label(d, 52, 647, f"{w:+.2f} rad/s", 26, ORANGE, True)
    px = 310 + i * 1.5
    d.line((px, 493, px, 679), "white", 2)
    for py, c in [(559 - v * 60, TEAL), (635 - w * 45, ORANGE)]:
        d.ellipse((px - 7, py - 7, px + 7, py + 7), c, "white", 2)
    return im


if __name__ == "__main__":
    assert abs(rows[-1][5]) < 1e-8 and rows[-1][1:3] == (0.0, 0.0)
    with (DOCS / "references/d1h_s_reference.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["t_s", "vx_m_s", "yaw_rate_rad_s", "x_m", "y_m", "yaw_rad"])
        writer.writerows([[f"{z:.8f}" for z in r] for r in rows])
    bg = base()
    frame(bg, 326).save(OUT / "d1h_s_reference.png")
    cmd = [
        os.getenv("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "d1h_s_reference.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for i in range(0, 600, 2):
            p.stdin.write(frame(bg, i).tobytes())
    if p.returncode:
        raise SystemExit(p.returncode)
