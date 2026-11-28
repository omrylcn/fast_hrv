"""Smoke test of the installed wheel: run from outside the repository after `pip install <wheel>`.

Checks what a new user does first: import, HRV from NN intervals (ms), the ECG pipeline, and the
full metric set / presets / window report / detrending.
"""
import sys

import numpy as np

import fast_hrv_rs as f


def main():
    rr = np.array([800, 810, 790, 805, 795, 820, 780, 800, 815, 790], dtype=float)
    expected = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    got = f.rmssd(rr)
    assert abs(got - expected) < 1e-9, (got, expected)
    m = f.hrv_metrics(rr)
    assert abs(m["rmssd"] - expected) < 1e-9 and abs(m["mean"] - rr.mean()) < 1e-9, m

    fs = 512
    t = np.arange(0, 60, 1 / fs)
    beats = np.arange(0.5, 60, 0.8)
    ecg = np.zeros_like(t)
    for b in beats:
        ecg += 1000 * np.exp(-(((t - b) / 0.012) ** 2))
    out = f.process_ecg(ecg, fs)
    peaks = np.asarray(out["rpeaks"])
    assert abs(len(peaks) - len(beats)) <= 2, (len(peaks), len(beats))
    assert np.all(np.abs(np.diff(peaks) / fs - 0.8) < 0.01), np.diff(peaks)[:5]
    assert f.__version__.count(".") == 2, f.__version__

    # full metric set, catalogue, presets, window report, detrending (60 s, breathing 15 /min)
    t, nn = 0.0, []
    while t < 60.0:
        v = 850.0 + 40.0 * np.sin(2 * np.pi * 0.25 * t)
        nn.append(v)
        t += v / 1000.0
    nn = np.array(nn)
    cat = f.metric_catalogue()
    h = f.hrv(nn)
    assert set(h) == set(cat) and len(cat) > 50, (len(h), len(cat))
    assert abs(h["rmssd"] - float(np.sqrt(np.mean(np.diff(nn) ** 2)))) < 1e-9
    assert cat["lf_hf"]["min_s"] == 180.0
    metrics, prov = f.hrv_with_preset(nn, "neurokit")
    assert prov["preset"] == "neurokit" and prov["version"] == f.__version__, prov
    assert set(metrics) == set(cat)
    try:
        f.hrv_with_preset(nn, "nope")
        raise AssertionError("unknown preset accepted")
    except ValueError:
        pass
    corrected = np.zeros(len(nn), dtype=bool)
    corrected[30:32] = True
    w = f.window_report(nn, corrected, 15.0)
    assert w["n_corrected"] == 2 and w["longest_corrected_run"] == 2, w
    assert w["metrics"]["rmssd"]["verdict"] == "warning", w["metrics"]["rmssd"]
    assert "consecutive_corrections" in w["metrics"]["rmssd"]["reasons"]
    assert w["metrics"]["lf_hf"]["verdict"] == "suppressed"
    assert f.window_report(nn)["metrics"]["mean_hr"]["verdict"] == "valid"
    d = f.smoothness_priors(nn, 500.0)
    assert d.shape == nn.shape and abs(float(d.mean())) < 5.0
    try:
        f.smoothness_priors(nn, 1e7)
        raise AssertionError("lambda above the limit accepted")
    except ValueError:
        pass
    print("fast_hrv_rs", f.__version__, "smoke ok", file=sys.stderr)


if __name__ == "__main__":
    main()
