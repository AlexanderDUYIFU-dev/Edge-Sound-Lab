"""Validation selects the epoch. Scores are aggregated once per recording."""

import json
from dataclasses import asdict

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from .audio import Clips, manifest


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(1.0))
        blocks = []
        for a, b in [(1, 8), (8, 12), (12, 16)]:
            blocks += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Linear(16 * 6, 1)

    def forward(self, x):
        hidden = self.encoder((x - self.center) / self.scale)
        return self.head(hidden.mean(dim=3).flatten(1)).squeeze(1)


def load(path):
    model = Detector()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def metrics(y, p):
    y = np.asarray(y)
    predicted = np.asarray(p) >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "confusion": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    sums = torch.zeros(len(data.files))
    counts = torch.zeros_like(sums)
    for x, _, ids in DataLoader(data, batch_size=32):
        sums.index_add_(0, ids, model(x).sigmoid())
        counts.index_add_(0, ids, torch.ones(len(ids)))
    p = sums / counts
    y = torch.tensor([r.label for r in data.files], dtype=torch.float32)
    return {
        **metrics(y.numpy(), p.numpy()),
        "loss": nn.functional.binary_cross_entropy(p, y).item(),
        "scores": {r.path.name: float(v) for r, v in zip(data.files, p)},
    }


def train(folder, out, epochs=10):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(42)
    out.mkdir(exist_ok=True, parents=True)
    rows = manifest(folder)
    (out / "split.json").write_text(
        json.dumps([asdict(r) | {"path": r.path.name} for r in rows], indent=2)
    )
    train_data, val = Clips(rows, "train"), Clips(rows, "val")
    batches = DataLoader(train_data, batch_size=32, shuffle=True)
    model = Detector()
    model.center.copy_(train_data.x.mean())
    model.scale.copy_(train_data.x.std().clamp_min(1e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    best, history, best_epoch = float("inf"), [], None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y, _ in batches:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        score = evaluate(model, val)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(train_data),
                "val_loss": score["loss"],
                "val_auc": score["roc_auc"],
            }
        )
        if score["loss"] < best:
            best, best_epoch = score["loss"], epoch
            torch.save(model.state_dict(), out / "best.pt")
    test = evaluate(load(out / "best.pt"), Clips(rows, "test"))
    report = {
        "dataset": folder.name,
        "seed": 42,
        "selected_epoch": best_epoch,
        "history": history,
        "recordings": {
            s: sum(r.split == s for r in rows) for s in ["train", "val", "test"]
        },
        "test": test,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(folder.name, best_epoch, {k: v for k, v in test.items() if k != "scores"})
    return report
