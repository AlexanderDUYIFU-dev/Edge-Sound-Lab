# Edge-Sound-Lab

`PyTorch` `Audio DSP` `GCC-PHAT` `ONNX`

How small can an audio detector be, and what can two microphones tell us about the direction of a sound?

[Run the demo](#quick-start) · [Measurements](TESTING.md) · [Datasets](docs/DATA.md) · [中文学习笔记](LEARNING_GUIDE_CN.md) · [CI](https://github.com/AlexanderDUYIFU-dev/Edge-Sound-Lab/actions/workflows/ci.yml)

![Synthetic tone from 2 to 5 seconds, plotted with the waveform, log-Mel bands and CNN scores](docs/synthetic.png)

The **synthetic** tone lasts from 2 to 5 seconds. Merging the positive one-second windows marks 1.5 to 5.5 seconds. The extra half-second on each side shows how window length affects timing.

## Three measurements

|Question|Observed result|
|---|---|
|Does the CNN generalize to a different pump?|[F1 0.629](docs/pump_metrics.json) on 32 recordings from one held-out machine. Five misses and eight false alarms.|
|Can two microphones estimate direction?|[4.97° mean absolute error](docs/locata.json) on three static LOCATA recordings, projected onto one microphone pair.|
|Did INT8 run faster?|[FP32 ONNX took 0.092 ms at P95](docs/benchmark.json) versus 0.295 ms for INT8. Laptop CPU, model only.|

## Key features and architecture
- SoundFile → TorchAudio resampling and log-Mel features → 2,833-parameter PyTorch CNN → recording scores and time intervals.
- NumPy GCC-PHAT for a microphone pair, evaluated on known synthetic delays and public LOCATA recordings.
- Export to ONNX Runtime, compare FP32 and static INT8 QDQ in a local CPU benchmark.
- Independent, supplied-keypoint pose geometry experiment. No video or identity analysis.

See [design](ARCHITECTURE.md), [licenses and data](docs/DATA.md), [measurements](TESTING.md) and [Chinese lab guide](LEARNING_GUIDE_CN.md).

## Installation
Use Python 3.13 on Windows x64. Run these commands in the repository root.
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\Activate.ps1
```
If shell activation is unavailable substitute `.\.venv\Scripts\python.exe` for python in the commands below.

## Quick start
```powershell
python -m edge_sound demo
python -m edge_sound locate --wav runs/demo/pair_35deg.wav
python -m edge_sound pose --out runs/demo
```
The offline demo generates WAV fixtures in data/synthetic, trains, reloads the best checkpoint and scores a new sequence. It also evaluates known delays. See runs/demo for split.json, metrics.json, intervals.json, detection.png and localization.json. Generated outputs are replaced on rerun.

![Known synthetic 2 to 5 second signal with window predictions](docs/synthetic.png)

## Usage examples with real recordings
Read [data terms](docs/DATA.md) before downloading. The two fetch scripts retrieve selected files from public archives and cache them locally. Run at the project root.
```powershell
python scripts/fetch_pump.py
python -m edge_sound train
python -m edge_sound detect --wav data/pump/anomaly_id_06_00000001.wav
python -m edge_sound bench
python scripts/fetch_locata.py
python scripts/evaluate_locata.py
```
The training command defaults to data/pump and runs/pump. Detect can also read your own WAV, using the first channel and the selected output directory's best.pt. For synthetic-only benchmarking use `python -m edge_sound bench --data data/synthetic --out runs/demo`. Keep the same dataset and checkpoint together. For your own synchronized pair use `python -m edge_sound locate --wav pair.wav --spacing 0.16` with spacing in meters and a short stereo clip.

## Testing and results
Run `python -m pytest -q` offline. The small supervised pump pilot obtained F1 0.629 and ROC-AUC 0.680 on 32 files from one held-out machine. The LOCATA two-microphone projection yielded 4.97° MAE on three static recordings. See [experimental limits](PROJECT_STATUS.md). No hardware deployment is claimed.

## Limitations and future improvements
Only one supervised split, file-level labels, archive-prefix samples and a fixed threshold. Investigate wider machine coverage, normal-only baselines, time annotations and calibration. Measure streaming feature extraction and power on the target device. Pose requires supplied keypoints and camera-specific calibration.

---

<sub>Built with Codex assistance. The test notes document what was measured and where the results stop.</sub>
