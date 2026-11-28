"""Reference ratios for `frequency_domain_neurokit`: `nk.hrv_frequency(peaks, sampling_rate=512)` defaults
on `nk.ecg_simulate` ECG (writes tests/fixtures/neurokit_frequency.json).

    python tools/neurokit_frequency_reference.py      # needs neurokit2

NeuroKit2 normalises its PSD, so only ratios are compared: LF/HF, VLF/LF and VHF/HF.
"""
import json
import os
import warnings

import neurokit2 as nk
import numpy as np

warnings.filterwarnings("ignore")
FS = 512
CASES = [(120, 70, 3), (300, 62, 7), (300, 85, 11), (1800, 70, 7)]


def ratio(a, b):
    a, b = float(a), float(b)
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else None


cases = []
for dur, hr, seed in CASES:
    ecg = nk.ecg_simulate(duration=dur, sampling_rate=FS, heart_rate=hr, random_state=seed)
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=FS), sampling_rate=FS)
    peaks = np.asarray(info["ECG_R_Peaks"])
    rri = (np.diff(peaks) / FS * 1000).tolist()
    f = nk.hrv_frequency(peaks, sampling_rate=FS)
    cases.append({
        "name": f"{dur // 60}min_hr{hr}_s{seed}",
        "rri": rri,
        "lf_hf": float(f["HRV_LFHF"].iloc[0]),
        "vlf_over_lf": ratio(f["HRV_VLF"].iloc[0], f["HRV_LF"].iloc[0]),
        "vhf_over_hf": ratio(f["HRV_VHF"].iloc[0], f["HRV_HF"].iloc[0]),
    })
out = {
    "neurokit2": nk.__version__,
    "note": "nk.hrv_frequency(peaks, sampling_rate=512) defaults on nk.ecg_simulate ECG; ratios only "
            "(NeuroKit2 normalises the PSD)",
    "cases": cases,
}
path = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "neurokit_frequency.json")
json.dump(out, open(path, "w"))
print("wrote", path)
