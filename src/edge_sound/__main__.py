import argparse
import json
import os
from pathlib import Path

import soundfile as sf
import torch

from . import pose, spatial
from .audio import make_demo
from .learn import train
from .temporal import detect


def main():
    parser = argparse.ArgumentParser(description="Local WAV experiments on CPU")
    parser.add_argument(
        "task", choices=["demo", "train", "detect", "array", "locate", "pose", "bench"]
    )
    parser.add_argument("--data", type=Path, default=Path("data/pump"))
    parser.add_argument("--out", type=Path, default=Path("runs/pump"))
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--spacing", type=float, default=0.16)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.task in ("detect", "locate") and not args.wav:
        parser.error("provide --wav")
    out = args.out if args.task != "demo" else Path("runs/demo")
    try:
        torch.set_num_threads(int(os.getenv("AUDIO_THREADS", "1")))
        out.mkdir(exist_ok=True, parents=True)
        if args.task == "demo":
            folder = Path("data/synthetic")
            make_demo(folder)
            train(folder, out, args.epochs)
            detect(folder.parent / "synthetic_sequence.wav", out / "best.pt", out)
            spatial.experiment(out)
        elif args.task == "train":
            train(args.data, out, args.epochs)
        elif args.task == "detect":
            detect(args.wav, out / "best.pt", out)
        elif args.task == "array":
            spatial.experiment(out)
        elif args.task == "locate":
            pair, sr = sf.read(args.wav, always_2d=True)
            print(spatial.bearing(pair, sr, args.spacing))
        elif args.task == "pose":
            result = pose.experiment()
            (out / "pose.json").write_text(json.dumps(result, indent=2))
            print(result)
        elif args.task == "bench":
            from .bench import benchmark

            benchmark(args.data, out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Experiment failed: {exc}\n")


if __name__ == "__main__":
    main()
