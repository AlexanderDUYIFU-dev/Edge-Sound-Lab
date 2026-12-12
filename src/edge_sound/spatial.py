"""Far-field two-microphone bearing relative to broadside, in degrees."""

import json

import numpy as np
import soundfile as sf

C = 343.0


def simulate(angle, snr, seed=42, fs=16000, spacing=0.16):
    if abs(angle) > 90 or spacing <= 0:
        raise ValueError("Invalid geometry")
    delay = spacing * np.sin(np.deg2rad(angle)) * fs / C
    rng = np.random.default_rng(seed)
    # Band-limited fractional delay with guard samples, no integer-lag rounding.
    n = fs + 512
    signal = rng.normal(size=n)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n)
    spectrum[freqs > 0.43] = 0
    a = np.fft.irfft(spectrum, n)
    b = np.fft.irfft(spectrum * np.exp(-2j * np.pi * freqs * delay), n)
    pair = np.stack([a, b], axis=1)[256:-256]
    pair += rng.normal(size=pair.shape) * np.std(pair) * 10 ** (-snr / 20)
    return (pair / (1.05 * np.max(np.abs(pair)))).astype(np.float32)


def bearing(pair, fs, spacing=0.16):
    if pair.ndim != 2 or pair.shape[1] != 2 or len(pair) < 64:
        raise ValueError("Exactly two synchronized channels required")
    if (
        spacing <= 0
        or fs <= 0
        or not np.isfinite(pair).all()
        or np.min(pair.std(axis=0)) < 1e-8
    ):
        raise ValueError("Invalid array or silent signal")
    n = 2 ** int(np.ceil(np.log2(2 * len(pair))))
    x, y = np.fft.rfft(pair.T, n=n)
    cross = y * x.conj()
    phat = cross / np.maximum(1e-12, np.abs(cross))
    interp = 16
    corr = np.fft.irfft(phat, n=n * interp)
    bound = min(int(np.ceil(spacing * fs * interp / C)), len(corr) // 2 - 1)
    region = np.r_[corr[-bound:], corr[: bound + 1]]
    lag = (np.argmax(region) - bound) / interp
    angle = np.rad2deg(np.arcsin(np.clip(lag * C / (spacing * fs), -1, 1)))
    return {"angle_deg": float(angle), "tdoa_s": float(lag / fs)}


def experiment(out):
    out.mkdir(parents=True, exist_ok=True)
    trials, summary = [], {}
    for snr in [-10, 0, 10, 20]:
        errors = []
        for i, angle in enumerate([-60, -35, -15, 0, 15, 35, 60]):
            for rep in range(4):
                pair = simulate(angle, snr, 1000 + i * 4 + rep)
                result = bearing(pair, 16000)
                err = abs(result["angle_deg"] - angle)
                trials.append(
                    dict(snr_db=snr, angle=angle, rep=rep, **result, error_deg=err)
                )
                errors.append(err)
        summary[str(snr)] = float(np.mean(errors))
    sf.write(out / "pair_35deg.wav", simulate(35, 10), 16000)
    (out / "localization.json").write_text(
        json.dumps({"synthetic": True, "mae_deg": summary, "trials": trials}, indent=2)
    )
    print("Synthetic MAE (deg)", summary)
    return summary
