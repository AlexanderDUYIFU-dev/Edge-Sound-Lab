# Measurement record · 2026-12-12
Windows 11, i9-13980HX laptop, Python 3.13.7, torch 2.8.0+cpu, torchaudio 2.8.0. Installed into an isolated venv, pip check clean. Commands in README run from the repository root.

## Detection
The synthetic regression uses 80 generated clips (40 training, 20 validation, 20 test). Their deliberately easy added tone yielded F1 and AUC of 1.0. This checks the pipeline only. On an independent 7 s generated sequence with an inserted signal from 2 to 5 s, the window union was 1.5 to 5.5 s, peak score 0.9909, IoU 0.75.

The DCASE pump pilot uses 128 actual files, 16 per class and machine ID. Training on 00 and 02, validation on 04 and test on 06 produced 64/32/32 recordings. Fixed seed 42, 10 epochs, validation file BCE selected epoch 1. Threshold 0.5. Precision 11/19 = 0.5789, recall 11/16 = 0.6875, F1 0.6286, ROC-AUC 0.6797. Rows are true class and columns are prediction.

|Class|Normal|Anomaly|
|---|---:|---:|
|Normal|8|8|
|Anomaly|5|11|

The first anomalous 06 file scored 0.2227 and produced no intervals. The second scored 0.5760 and the sliding detector flagged 0–10 s. These examples illustrate a miss and a hit. No interval labels exist for this experiment. No threshold tuning on the test group.

## Model-only CPU latency
One precomputed tensor, batch 1, one CPU thread, 15 warm-ups and 150 timed calls. Timer excludes file IO, log-Mel conversion and plotting. One local run, no hardware isolation. The process RSS of 398.28 MiB includes feature caches, Python, and multiple runtimes. It is neither peak memory nor model-only memory.

|Runtime|File bytes|P50 ms|P95 ms|Max absolute logit error vs Torch|
|---|---:|---:|---:|---:|
|Torch state dict|18253|0.49065|0.63970|baseline|
|ONNX FP32|13674|0.08700|0.09227|0.00000119|
|ONNX INT8 QDQ|12946|0.28590|0.29530|0.43970|

2,833 parameters. Both exported graphs passed the ONNX checker. QDQ calibration sampled 40 training windows. Quantization kept F1 at 0.6286, AUC was 0.6875. FP32 was faster on this CPU. Quantization emitted an advisory about graph preprocessing, no equivalence claim is made for INT8. The checked-in [benchmark](docs/benchmark.json) records this run.

## Synthetic bearing and pose
At 16 kHz with 16 cm spacing, angle MAE in degrees over 28 trials per SNR was 0.669 at −10 dB, 0.239 at 0 dB, 0.216 at 10 dB and 0.216 at 20 dB. Reopened a generated 35° WAV and estimated 34.71°. A silent pair and mono audio are rejected. Two constructed poses yielded normalized heights 1.0 and 0.0889. These are synthetic checks only.

## Failure log
The initial demo failed on an unsupported Matplotlib suptitle argument, leaving no array WAV. Using explicit title coordinates fixed rendering and allowed the remaining steps. Initial pytest run had 9 passes and 3 setup errors due to a missing temporary directory parent. Changed to .pytest-tmp and reran successfully, 12/12. See tests/test_pipeline.py for shape, resampling, leakage, metrics, intervals, training, channel reversal and geometry tests.

## Real array check
Ran scripts/fetch_locata.py and scripts/evaluate_locata.py. For static Task 1, median microphone and source coordinates define reference angle asin((distance to mic 10 − distance to mic 5) / spacing). Audio remained at 48 kHz. Use nonoverlapping whole seconds whose pair RMS exceeds 10% of maximum, take the median angle per recording, then average absolute errors across recordings.

|Recording|Reference °|Estimate °|Absolute error °|
|---|---:|---:|---:|
|1|−57.514|−62.579|5.065|
|2|57.926|51.662|6.264|
|3|20.968|17.378|3.590|

MAE 4.973° on three static recordings, a two-channel projection only. This is not an official LOCATA challenge metric or a result for moving sources. See [window outputs](docs/locata.json).

## Reproduction check
A second training run produced the same metrics JSON, and a second LOCATA evaluation reproduced the original projection file byte for byte. The second FP32 ONNX latency run measured 0.081 ms at P50 and 0.098 ms at P95.
