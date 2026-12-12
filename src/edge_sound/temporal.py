import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .audio import MEL, SR, features, read_audio, windows
from .learn import load


def merge(starts, scores, duration, threshold=0.5):
    if not 0 <= threshold <= 1 or duration <= 0:
        raise ValueError("Invalid threshold or duration")
    spans = []
    for offset, p in zip(starts, scores, strict=True):
        if p < threshold:
            continue
        left, right = offset / SR, min(duration, offset / SR + 1)
        if spans and left <= spans[-1]["end"]:
            spans[-1]["end"] = max(spans[-1]["end"], right)
            spans[-1]["confidence"] = max(spans[-1]["confidence"], float(p))
        else:
            spans.append({"start": left, "end": right, "confidence": float(p)})
    return spans


@torch.inference_mode()
def detect(path, checkpoint, out):
    model = load(checkpoint)
    out.mkdir(exist_ok=True, parents=True)
    audio = read_audio(path)[0]
    secs = len(audio) / SR
    starts, clips = windows(audio, SR // 4)
    scores = torch.cat([model(features(x)).sigmoid() for x in clips.split(32)]).tolist()
    spans = merge(starts, scores, secs)
    result = {
        "file": path.name,
        "seconds": secs,
        "intervals": spans,
        "windows": [[s / SR, p] for s, p in zip(starts, scores)],
    }
    (out / "intervals.json").write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 6),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 2, 1]},
    )
    fig.suptitle(
        path.name + "   /   channel 1",
        x=0.075,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    axes[0].plot(np.arange(len(audio)) / SR, audio.numpy(), lw=0.4, color="#105e66")
    axes[0].set_ylabel("Amplitude")
    spec = 10 * torch.log10(
        MEL(audio if len(audio) > 256 else clips[0]).clamp_min(1e-10)
    )
    axes[1].imshow(
        spec.numpy(),
        origin="lower",
        aspect="auto",
        extent=[0, secs, 0, 48],
        cmap="magma",
    )
    axes[1].set_ylabel("Log-Mel band")
    axes[2].plot(
        np.minimum(np.array(starts) / SR + 0.5, secs),
        scores,
        "o-",
        ms=3,
        color="#105e66",
    )
    axes[2].axhline(0.5, color="gray", ls="--")
    for span in spans:
        for ax in [axes[0], axes[2]]:
            ax.axvspan(span["start"], span["end"], color="#e8933d", alpha=0.2)
    axes[2].set(
        xlabel="Time (s)", ylabel="Window score", ylim=(-0.05, 1.05), xlim=(0, secs)
    )
    fig.savefig(out / "detection.png", dpi=120)
    plt.close(fig)
    print(path.name, spans)
    return result
