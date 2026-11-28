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
    # live pipeline: same windows for any packet size
    ecg2 = np.zeros(int(130 * fs))
    tt = np.arange(len(ecg2)) / fs
    for b in np.arange(0.5, 129, 0.8):
        ecg2 += 1000 * np.exp(-(((tt - b) / 0.012) ** 2))
    runs = []
    for packet in (32, 1000):
        live = f.LiveEcg(fs, window_s=60.0, step_s=10.0)
        peaks, windows = [], []
        for i in range(0, len(ecg2), packet):
            out = live.push(ecg2[i:i + packet])
            peaks.extend(out["peaks"].tolist())
            windows.extend(out["windows"])
        out = live.flush()
        peaks.extend(out["peaks"].tolist())
        windows.extend(out["windows"])
        runs.append((peaks, windows))
    (p1, w1), (p2, w2) = runs
    assert p1 == p2 and len(p1) > 150, len(p1)
    assert len(w1) == len(w2) >= 6, (len(w1), len(w2))
    assert [w["end_s"] for w in w1] == [w["end_s"] for w in w2]
    assert w1[0]["metrics"]["mean_hr"]["verdict"] == "valid", w1[0]["metrics"]["mean_hr"]
    assert abs(w1[0]["metrics"]["mean_hr"]["value"] - 75.0) < 0.5
    # exclusion, concordance: a compensated premature beat is excluded, not moved
    pos = np.cumsum(np.r_[0.5 * fs, nn / 1000 * fs])
    pos[40] = pos[39] + 0.65 * (pos[40] - pos[39])
    ex = f.exclusion(pos, fs)
    assert ex["nn_valid"].dtype == bool and not ex["nn_valid"].all()
    assert ex["time"]["n_pairs"] < len(nn) - 1 and ex["ectopy_ratio"] > 0, ex["time"]
    cc = f.concordance(pos, fs)
    assert cc["n_changed"] > 0 and abs(cc["metrics"]["rmssd"]["rel_diff"]) > 0.01, cc
    # baseline statistics
    days = np.arange(10, dtype=np.int64)
    vals = np.array([3.8, 3.9, 4.0, 4.1, 3.9, 4.0, 3.95, 4.05, 4.0, 3.9])
    r7 = f.rolling(days, vals, 7, 3, "mean")
    assert np.isnan(r7[1]) and abs(r7[6] - vals[:7].mean()) < 1e-12
    med = np.median(vals)
    assert abs(f.robust_z(4.3, vals) - (4.3 - med) / (1.4826 * np.median(np.abs(vals - med)))) < 1e-12
    s, lo, mean, hi = f.swc(vals, "sd", 0.5)
    assert abs(s - 0.5 * vals.std(ddof=1)) < 1e-12 and abs(hi - lo - 2 * s) < 1e-12
    assert abs(f.ewma(np.array([2.0, 4.0]), 0.5)[1] - 3.0) < 1e-12
    cu = f.cusum(np.array([0.0, -1.5, -1.5, -1.5]), 0.5, 2.5)
    assert cu["alarms"] == [(3, "down")], cu["alarms"]
    # motion context: still sensor, then a 90 degree posture change halfway
    still = np.tile([0.0, 0.0, 1.0], (30, 1))
    m = f.motion_context(still)
    assert m["activity"] == "rest" and not m["posture_change"], m
    turned = np.vstack([still[:15], np.tile([1.0, 0.0, 0.0], (15, 1))])
    assert f.motion_context(turned)["posture_change"]
    try:
        f.motion_context(np.zeros((5, 2)))
        raise AssertionError("bad shape accepted")
    except ValueError:
        pass
    try:
        f.smoothness_priors(nn, 1e7)
        raise AssertionError("lambda above the limit accepted")
    except ValueError:
        pass
    print("fast_hrv_rs", f.__version__, "smoke ok", file=sys.stderr)


if __name__ == "__main__":
    main()
