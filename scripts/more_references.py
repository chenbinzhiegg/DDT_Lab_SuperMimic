"""Generate two more tests using the same 50 Hz convention as reference_s.py."""

import csv
from math import cos, pi, sin
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs/references"


def turn(t):
    # Eight seconds, one second smooth ramp on each end, integral 2*pi.
    return pi / 7 * (1 - cos(pi * max(0, min(1, t, 8 - t))))


def generate(name):
    x = y = yaw = 0.0
    with (OUT / f"d1h_{name}_reference.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["t_s", "vx_m_s", "yaw_rate_rad_s", "x_m", "y_m", "yaw_rad"])
        for i in range((10 if name == "spin" else 18) * 50 + 1):
            t = i / 50
            w = turn(t - 1)
            if name == "eight":
                w -= turn(t - 9)
            v = 0.8 * abs(w) if name == "eight" else 0.0
            writer.writerow([f"{z:.8f}" for z in [t, v, w, x, y, yaw]])
            x += 0.02 * v * cos(yaw + 0.01 * w)
            y += 0.02 * v * sin(yaw + 0.01 * w)
            yaw += w * 0.02


if __name__ == "__main__":
    for task in ("spin", "eight"):
        generate(task)
