import numpy as np
import pytest
import soundfile as sf
import torch

from edge_sound.audio import SR, features, make_demo, manifest, read_audio, windows
from edge_sound.learn import load, metrics, train
from edge_sound.pose import analyze, experiment
from edge_sound.spatial import bearing, simulate
from edge_sound.temporal import detect, merge

torch.set_num_threads(1)


def test_resample_and_mel(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.sin(np.arange(4000) * 0.3), 8000)
    x = read_audio(path)
    assert x.shape == (1, 8000)
    _, frames = windows(x[0])
    mel = features(frames)
    assert mel.shape == (1, 1, 48, 101)
    assert torch.isfinite(mel).all()
    assert torch.isfinite(features(torch.zeros_like(frames))).all()


def test_windows_tail_and_invalid():
    starts, _ = windows(torch.zeros(24001), 4000)
    assert starts == [0, 4000, 8000, 8001]
    with pytest.raises(ValueError):
        windows(torch.zeros(2, 8))
    with pytest.raises(ValueError):
        windows(torch.zeros(8), 0)


def test_disjoint_groups_and_duplicate_guard(tmp_path):
    folder = tmp_path / "waves"
    make_demo(folder)
    rows = manifest(folder)
    groups = [{r.group for r in rows if r.split == s} for s in ("train", "val", "test")]
    assert groups == [{"00", "02"}, {"04"}, {"06"}]
    (folder / "normal_id_06_0099.wav").write_bytes(rows[0].path.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        manifest(folder)


def test_metrics():
    scores = metrics([0, 0, 1, 1], [0.1, 0.6, 0.8, 0.9])
    assert scores["confusion"] == [[1, 1], [0, 2]]
    assert scores["f1"] == pytest.approx(0.8)
    assert scores["roc_auc"] == 1
    assert metrics([0], [0.5])["roc_auc"] is None


def test_merging_and_clip():
    spans = merge([0, 4000, 8000, 32000], [0.5, 0.9, 0.2, 0.8], 2.5)
    assert spans == [
        {"start": 0.0, "end": 1.25, "confidence": 0.9},
        {"start": 2.0, "end": 2.5, "confidence": 0.8},
    ]
    assert merge([0], [0.1], 0.5) == []


def test_learning_checkpoint_and_time(tmp_path):
    folder = tmp_path / "demo"
    make_demo(folder)
    report = train(folder, tmp_path, 10)
    assert report["recordings"] == {"train": 40, "val": 20, "test": 20}
    assert not load(tmp_path / "best.pt").training
    assert report["test"]["roc_auc"] > 0.9
    r = detect(tmp_path / "synthetic_sequence.wav", tmp_path / "best.pt", tmp_path)
    assert (tmp_path / "detection.png").exists()
    assert any(
        s["start"] <= 2.5 and s["end"] >= 4.5 and s["end"] - s["start"] < 5.5
        for s in r["intervals"]
    )


@pytest.mark.parametrize("angle", [-50, 0, 35, 60])
def test_known_delays(angle):
    x = simulate(angle, 10)
    assert abs(bearing(x, SR)["angle_deg"] - angle) < 1.5
    assert abs(bearing(x[:, ::-1], SR)["angle_deg"] + angle) < 1.5


def test_reject_mono_and_silence():
    for x in [np.zeros((100, 1)), np.zeros((80, 2))]:
        with pytest.raises(ValueError):
            bearing(x, SR)


def test_pose_scale_and_calibration():
    summary = experiment()
    assert not summary["upright"]["low_horizontal_pose"]
    assert summary["horizontal"]["low_horizontal_pose"]
    keys = ["head", "shoulder", "hip", "knee", "ankle"]
    points = dict(zip(keys, [[2, 2], [2, 4], [2, 8], [2, 10], [2, 14]]))
    ground = [[0, 14], [30, 14]]
    measured = analyze(points, ground)
    doubled = {k: np.array(v) * 2 for k, v in points.items()}
    assert analyze(doubled, np.array(ground) * 2) == measured
    with pytest.raises(ValueError):
        analyze(points, [[0, 0], [0, 0]])
    with pytest.raises(ValueError):
        analyze({}, ground)
