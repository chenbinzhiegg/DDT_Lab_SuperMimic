"""Reference metrics use only the first uninterrupted episode of each robot."""

import csv

import torch


def measure(folder, ref, poses, data):
    # poses [N, T+1, 3] are world x,y,yaw sampled at control boundaries.
    valid = (~data["done"]).int().cumprod(1).bool()
    start = poses[:, :1]
    dx, dy, angle = (poses[:, 1:] - start).unbind(-1)
    c, s = start[..., 2].cos(), start[..., 2].sin()
    x, y = dx * c + dy * s, dy * c - dx * s
    target = ref[1:]
    dist = torch.hypot(x - target[:, 3], y - target[:, 4])
    angle_error = angle - target[:, 5]
    heading = torch.atan2(angle_error.sin(), angle_error.cos()).abs()
    with (folder / "track.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "env",
                "t_s",
                "valid",
                "x_ref",
                "y_ref",
                "x",
                "y",
                "yaw",
                "v_ref",
                "v",
                "w_ref",
                "w",
                "error_m",
            ]
        )
        for j in range(len(valid)):
            for i, ok in enumerate(valid[j]):
                if not ok:
                    writer.writerow([j, float(target[i, 0]), 0] + [""] * 10)
                    break
                writer.writerow(
                    [
                        j,
                        float(target[i, 0]),
                        1,
                        *target[i, 3:5].tolist(),
                        float(x[j, i]),
                        float(y[j, i]),
                        float(angle[j, i]),
                        float(ref[i, 1]),
                        float(data["next"][j, i, 0]),
                        float(ref[i, 2]),
                        float(data["next"][j, i, 5]),
                        float(dist[j, i]),
                    ]
                )
    complete = valid[:, -1]
    return {
        "completion": complete.float().mean().item(),
        "valid_steps": int(valid.sum()),
        "path_mae_m": dist[valid].mean().item() if valid.any() else None,
        "heading_mae_rad": heading[valid].mean().item() if valid.any() else None,
        "endpoint_m": dist[complete, -1].mean().item() if complete.any() else None,
    }


def yaw_of(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def guide(ref, pos, quat):
    """World pose feedback to velocity commands, only during trajectory evaluation."""
    yaw = yaw_of(quat)
    dx, dy = (ref[3:5] - pos).unbind(-1)
    forward = yaw.cos() * dx + yaw.sin() * dy
    lateral = -yaw.sin() * dx + yaw.cos() * dy
    err = ref[5] - yaw
    v = ref[1] + 1.1 * forward
    w = ref[2] + 2.4 * torch.atan2(err.sin(), err.cos()) + 3 * ref[1] * lateral
    return torch.stack((v, w), -1).clamp(-1, 1)
