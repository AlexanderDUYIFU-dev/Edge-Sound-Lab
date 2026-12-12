"""Measure one projected bearing per LOCATA Task 1 DICIT recording."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from edge_sound.spatial import bearing


def position(path, prefix=""):
    data = np.genfromtxt(path, names=True, delimiter="\t", encoding="utf-8")
    return np.array([np.median(data[prefix + axis]) for axis in "xyz"])


def measure(folder):
    array = folder / "position_array_dicit.txt"
    (source,) = folder.glob("position_source_*.txt")
    a, b = position(array, "mic5_"), position(array, "mic10_")
    target = position(source)
    d = np.linalg.norm(b - a)
    if not np.isclose(d, 0.16, atol=0.001):
        raise ValueError("Unexpected DICIT microphone geometry")
    distance_difference = np.linalg.norm(target - b) - np.linalg.norm(target - a)
    reference = np.rad2deg(np.arcsin(np.clip(distance_difference / d, -1, 1)))
    data, rate = sf.read(
        folder / "audio_array_dicit.wav", dtype="float32", always_2d=True
    )
    if data.shape[1] != 15:
        raise ValueError("Expected DICIT array")
    pair = data[:, [4, 9]]
    windows = pair[: len(pair) // rate * rate].reshape(-1, rate, 2)
    rms = np.sqrt(np.mean(windows**2, axis=(1, 2)))
    angles = [bearing(w, rate, d)["angle_deg"] for w in windows[rms > 0.1 * rms.max()]]
    if not angles:
        raise ValueError("No active one-second windows")
    estimate = float(np.median(angles))
    return {
        "recording": folder.name,
        "rate": rate,
        "spacing": float(d),
        "reference_deg": float(reference),
        "estimate_deg": estimate,
        "absolute_error_deg": float(abs(reference - estimate)),
        "windows_deg": angles,
    }


def main():
    rows = [measure(Path("data/locata") / f"recording{i}") for i in (1, 2, 3)]
    result = {
        "dataset": "LOCATA dev task 1 DICIT channels 5,10",
        "rows": rows,
        "mae_deg": float(np.mean([r["absolute_error_deg"] for r in rows])),
    }
    path = Path("runs/locata.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
