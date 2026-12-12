"""Independent image-plane geometry with a calibrated floor line."""

import numpy as np


def analyze(points, ground, baseline=None):
    keys = ["head", "shoulder", "hip", "knee", "ankle"]
    if not all(k in points for k in keys):
        raise ValueError("Missing keypoint")
    p = np.asarray([points[k] for k in keys], dtype=float)
    g = np.asarray(ground, dtype=float)
    if (
        p.shape != (5, 2)
        or g.shape != (2, 2)
        or not np.isfinite(p).all()
        or not np.isfinite(g).all()
    ):
        raise ValueError("Expected finite 2D keypoints")
    line = g[1] - g[0]
    length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    if np.linalg.norm(line) < 1e-6 or length < 1e-6:
        raise ValueError("Degenerate calibration")
    normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
    height = abs(float((p[0] - g[0]) @ normal)) / length
    torso = p[2] - p[1]
    if np.linalg.norm(torso) < 1e-6:
        raise ValueError("Missing torso direction")
    tilt = np.degrees(
        np.arccos(np.clip(abs(torso @ normal) / np.linalg.norm(torso), 0, 1))
    )
    drop = None if baseline is None else float(baseline - height)
    return {
        "relative_head_height": float(height),
        "tilt_deg": float(tilt),
        "height_change": drop,
        "low_horizontal_pose": bool(
            height < 0.35 and tilt > 55 and (drop is None or drop > 0.3)
        ),
    }


def experiment():
    ground = [[0, 100], [140, 100]]
    keys = ["head", "shoulder", "hip", "knee", "ankle"]
    upright = dict(zip(keys, [[20, y] for y in [10, 30, 55, 78, 100]]))
    flat = dict(zip(keys, [[x, 92] for x in [10, 30, 55, 78, 100]]))
    before = analyze(upright, ground)
    return {
        "synthetic": True,
        "upright": before,
        "horizontal": analyze(flat, ground, before["relative_head_height"]),
    }
