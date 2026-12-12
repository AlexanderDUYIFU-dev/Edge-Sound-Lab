"""Measure model-only latency on one CPU thread with precomputed features."""

import json
import platform
import time

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from .audio import Clips, manifest
from .learn import load, metrics


class Calibration(CalibrationDataReader):
    def __init__(self, train):
        # Stratified across the sorted dataset instead of the first class only.
        indices = np.linspace(0, len(train) - 1, min(40, len(train)), dtype=int)
        self.rows = iter([{"mel": train.x[i : i + 1].numpy()} for i in indices])

    def get_next(self):
        return next(self.rows, None)


def latency(call):
    for _ in range(15):
        call()
    durations = []
    for _ in range(150):
        start = time.perf_counter_ns()
        call()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
    }


def benchmark(folder, out):
    rows = manifest(folder)
    train, test = Clips(rows, "train"), Clips(rows, "test")
    checkpoint = out / "best.pt"
    model = load(checkpoint)
    sample = test.x[:1]
    graph, compact = out / "detector.onnx", out / "detector.int8.onnx"
    torch.onnx.export(
        model,
        sample,
        str(graph),
        input_names=["mel"],
        output_names=["logit"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(graph))
    quantize_static(
        str(graph),
        str(compact),
        Calibration(train),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm"],
    )
    qgraph = onnx.load(compact)
    onnx.checker.check_model(qgraph)
    if not any(node.op_type == "QuantizeLinear" for node in qgraph.graph.node):
        raise RuntimeError("Quantization not applied")
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1

    def session(path):
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    fp, q = session(graph), session(compact)

    def forward(engine, x):
        return engine.run(None, {"mel": x})[0]

    x = sample.numpy()
    with torch.inference_mode():
        ref = torch.cat([model(a) for a in test.x.split(32)]).numpy()
        result = {
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "torch": str(torch.__version__),
            "ort": ort.__version__,
            "threads": torch.get_num_threads(),
            "warmup": 15,
            "repeats": 150,
            "parameters": sum(p.numel() for p in model.parameters()),
            "torch_cpu": {
                **latency(lambda: model(sample)),
                "bytes": checkpoint.stat().st_size,
            },
        }
    for name, engine, path in [("onnx_cpu", fp, graph), ("qdq_cpu", q, compact)]:
        logits = np.concatenate([forward(engine, a[None].numpy()) for a in test.x])
        delta = float(np.max(np.abs(logits - ref)))
        if engine is fp and not np.allclose(logits, ref, atol=2e-5, rtol=1e-4):
            raise ValueError(f"ONNX mismatch {delta}")
        probs = torch.from_numpy(logits).sigmoid()
        scores = [float(probs[test.ids == i].mean()) for i in range(len(test.files))]
        result[name] = {
            **latency(lambda engine=engine: forward(engine, x)),
            "bytes": path.stat().st_size,
            "max_logit_delta": delta,
            "test": metrics([r.label for r in test.files], scores),
        }
    result["process_rss_mib"] = psutil.Process().memory_info().rss / 2**20
    (out / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result
