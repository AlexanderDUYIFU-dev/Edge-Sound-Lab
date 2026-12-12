"""One second, mono, log-Mel frames. Keep direction estimation separate."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

SR = 16000
MELS = 48
MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR,
    n_fft=512,
    win_length=400,
    hop_length=160,
    n_mels=MELS,
    f_min=40,
    f_max=7800,
    power=2.0,
)


def read_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Empty or non-finite audio")
    data = torch.from_numpy(audio.T.copy())
    if rate != SR:
        data = torchaudio.functional.resample(data, rate, SR)
    return data


def windows(mono, step=SR):
    if mono.ndim != 1 or not mono.numel() or not 0 < step <= SR:
        raise ValueError("Expected nonempty mono audio and a valid step")
    starts = list(range(0, max(1, len(mono) - SR + 1), step))
    if starts[-1] + SR < len(mono):
        starts.append(len(mono) - SR)
    x = torch.nn.functional.pad(mono, (0, max(0, SR - len(mono))))
    return starts, torch.stack([x[i : i + SR] for i in starts])


def features(clips):
    return (10 * torch.log10(MEL(clips).clamp_min(1e-10))).unsqueeze(1)


@dataclass(frozen=True)
class Recording:
    path: Path
    label: int
    group: str
    split: str
    digest: str


def manifest(folder):
    records, hashes = [], set()
    for path in sorted(Path(folder).glob("*.wav")):
        match = re.fullmatch(r"(normal|anomaly)_id_(00|02|04|06)_\d+\.wav", path.name)
        if not match:
            raise ValueError(f"Unrecognized recording {path.name}")
        label = int(match[1] == "anomaly")
        group = match[2]
        split = {"00": "train", "02": "train", "04": "val", "06": "test"}[group]
        samples = read_audio(path)
        digest = hashlib.sha256(samples.numpy().tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate decoded audio in {path.name}")
        hashes.add(digest)
        records.append(Recording(path, label, group, split, digest))
    for split in ["train", "val", "test"]:
        if {r.label for r in records if r.split == split} != {0, 1}:
            raise ValueError(f"Missing class in {split}")
    return records


class Clips(Dataset):
    """In-memory feature cache for a small, pre-partitioned corpus."""

    def __init__(self, records, split):
        self.files = [r for r in records if r.split == split]
        feats, labels, ids = [], [], []
        for idx, r in enumerate(self.files):
            _, clips = windows(read_audio(r.path)[0])
            feats.append(features(clips))
            labels.extend([r.label] * len(clips))
            ids.extend([idx] * len(clips))
        self.x = torch.cat(feats)
        self.y = torch.tensor(labels, dtype=torch.float32)
        self.ids = torch.tensor(ids)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.ids[idx]


def simulated(seed, seconds, interval=None):
    rng = np.random.default_rng(seed)
    t = np.arange(SR * seconds) / SR
    hz = rng.uniform(130, 260)
    x = (
        0.09 * np.sin(2 * np.pi * hz * t)
        + 0.045 * np.sin(4 * np.pi * hz * t)
        + rng.normal(0, 0.025, len(t))
    )
    if interval:
        mask = (t >= interval[0]) & (t < interval[1])
        f = rng.uniform(2100, 3000)
        x[mask] += (
            0.20
            * np.sin(2 * np.pi * f * t[mask])
            * (0.65 + 0.35 * np.cos(2 * np.pi * 9 * t[mask]))
        )
    return x.astype(np.float32)


def make_demo(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for group in [0, 2, 4, 6]:
        for label, name in enumerate(["normal", "anomaly"]):
            for i in range(10):
                x = simulated(
                    group * 100 + i + label * 50, 2, (0, 2) if label else None
                )
                sf.write(folder / f"{name}_id_{group:02}_{i:04}.wav", x, SR)
    sf.write(folder.parent / "synthetic_sequence.wav", simulated(8888, 7, (2, 5)), SR)
