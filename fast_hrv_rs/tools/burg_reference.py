"""Reference values for the Burg AR estimate: NeuroKit2 `_signal_arma_burg` / `_signal_psd_burg`.

    python tools/burg_reference.py      # needs neurokit2 (writes tests/fixtures/neurokit_burg.json)

The input is a deterministic 4 Hz series (two sines + noise from a fixed seed), mean removed, stored in
the fixture. Also records the integral of NeuroKit2's Burg PSD against the series variance: NeuroKit2
0.3.0 applies the one-sided factor 2 twice (in `_signal_psd_from_arma` and again in `_signal_psd_burg`),
so its PSD integrates to ~2x the variance; fast-hrv's `ar_psd` integrates to the variance.
"""
import json
import os

import neurokit2 as nk
import numpy as np
import sys

sp = sys.modules["neurokit2.signal.signal_psd"]  # the package re-exports a function of the same name

fs, n = 4.0, 1200
t = np.arange(n) / fs
rng = np.random.default_rng(7)
x = 40 * np.sin(2 * np.pi * 0.25 * t) + 25 * np.sin(2 * np.pi * 0.1 * t) + 10 * rng.standard_normal(n)
x = x - x.mean()
cases = []
for order in (4, 16):
    ar, rho, _ = sp._signal_arma_burg(x, order=order, criteria=None)
    nperseg = 600
    f, p = sp._signal_psd_burg(x, sampling_rate=fs, order=order, criteria=None, nperseg=nperseg)
    integral = float(np.trapezoid(p, f))
    cases.append(dict(order=order, ar=np.real(ar).tolist(), rho=float(rho), nfft=2 * nperseg,
                      freqs=f.tolist(), psd=p.tolist(), psd_integral=integral))
out = dict(neurokit2=nk.__version__, fs=fs, x=x.tolist(), variance=float(np.mean(x ** 2)), cases=cases)
path = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "neurokit_burg.json")
json.dump(out, open(path, "w"))
for c in cases:
    print(f"order {c['order']}: rho {c['rho']:.4f}, NK PSD integral / variance = {c['psd_integral'] / out['variance']:.3f}")
