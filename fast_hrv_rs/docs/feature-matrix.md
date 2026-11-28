# Feature matrix

[← README](../README.md)

What fast-hrv covers next to the most used HRV tools. ✓ supported, ◐ partly (see the details), ✗ not
supported, ? could not be verified. The other tools' cells come only from their own source code or
documentation (versions and links below), checked on 2026-11-28. fast-hrv's column describes the current
`main`. This page is updated with every feature change.

| Feature | fast-hrv | NeuroKit2 | Kubios | pyHRV | hrv-analysis | systole | RHRV | HeartPy |
|---|---|---|---|---|---|---|---|---|
| ECG cleaning / filtering | ✓ | ✓ | ◐ | ◐ | ✗ | ◐ | ✗ | ✓ |
| R-peak detection from raw ECG (# methods) | ✓ | ✓ | ✓ | ◐ | ✗ | ✓ | ✗ | ✓ |
| PPG peak detection | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ |
| Sub-sample (interpolated) R-peak | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Real-time / streaming | ✓ | ✗ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ |
| ECG signal-quality indices | ✓ | ✓ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ |
| Artifact / ectopic correction | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ◐ | ◐ |
| SDNN, RMSSD, pNN50 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| HRV triangular index / TINN | ✓ | ✓ | ✓ | ✓ | ◐ | ✗ | ✓ | ✗ |
| Baevsky stress index | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| SDANN / SDNNI | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ |
| Freq: Welch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| Freq: Lomb–Scargle | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ |
| Freq: AR (Burg / AR) | ✓ | ✓ | ✓ | ◐ | ✗ | ✗ | ✓ | ✗ |
| Smoothness-priors detrending (Tarvainen 2002) | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| ULF / VHF bands | ◐ | ✓ | ✗ | ◐ | ✗ | ◐ | ◐ | ✗ |
| Poincaré SD1/SD2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| SampEn, ApEn | ✓ | ✓ | ✓ | ◐ | ◐ | ✗ | ◐ | ✗ |
| Multiscale / fuzzy / Shannon entropy | ✗ | ✓ | ◐ | ✗ | ✗ | ◐ | ◐ | ✗ |
| DFA α1, α2 | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ |
| MFDFA, Higuchi/Katz, Lempel-Ziv | ✗ | ✓ | ◐ | ◐ | ✗ | ✗ | ◐ | ✗ |
| RQA | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ |
| Heart rate asymmetry | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Heart rate fragmentation | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| ECG-derived respiration | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| RSA indices | ◐ | ✓ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Accelerometer / motion context | ✓ | ✗ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Per-window quality verdict | ✓ | ◐ | ◐ | ✗ | ◐ | ✗ | ✗ | ◐ |
| Presets / settings provenance | ✓ | ◐ | ◐ | ◐ | ✗ | ◐ | ◐ | ✗ |
| Personal baseline / trend stats | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Proprietary composite indices | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |

Language, licence and GUI: fast-hrv Rust with a Python binding, MIT or Apache-2.0, no GUI. NeuroKit2: Python / MIT / no; Kubios: compiled MATLAB, Win+macOS / proprietary (Lite free for non-commercial use; full 735 USD, academic 425 USD) / yes; pyHRV: Python / BSD-3 / no; hrv-analysis: Python / GPL-3.0 / no; systole: Python / Apache-2.0 in repo (PyPI 0.3.1 metadata says GPL-3.0) / partial (Jupyter ipywidgets Viewer/Editor, HTML reports); RHRV: R / GPL-2 / no (tcltk `EditNIHR` interactive plot only); HeartPy: Python / MIT / no.

What stands out: fast-hrv is the only one of these with streaming HRV that equals the batch result, a
per-metric validity verdict, and personal-baseline statistics. NeuroKit2 has the widest metric catalogue
(complexity measures, asymmetry, RQA, many detectors); fast-hrv leaves out complexity measures that have no
evidence in 60 s – 5 min windows. Kubios is the
de-facto reference for published defaults.

## Details

### fast-hrv

- **ECG cleaning / filtering**: NeuroKit2-identical zero-phase cleaning; causal streaming filter with optional notch
- **R-peak detection from raw ECG (# methods)**: 2 detectors (NeuroKit2 method; Elgendi with NeuroKit2 2010/2013 presets), run together with bSQI
- **Sub-sample (interpolated) R-peak**: parabolic interpolation on the cleaned ECG; choice of fiducial (extremum / centroid / adaptive)
- **Real-time / streaming**: filter, detector and HRV windows (with artifact correction and verdicts) packet by packet, identical to batch; ~60 KiB state per stream; also from Python (`LiveEcg`)
- **ECG signal-quality indices**: flat line, saturation, kSQI, pSQI, basSQI, bSQI, template correlation, RR plausibility, averageQRS
- **Artifact / ectopic correction**: Lipponen–Tarvainen (NeuroKit2-identical) with per-beat change record; exclusion mode as alternative
- **HRV triangular index / TINN**: HTI and TINN
- **Baevsky stress index**: SI and √SI (Kubios definitions, without VLF detrending)
- **SDANN / SDNNI**: 1/2/5 min, NeuroKit2-identical
- **Freq: Welch**: default (4 Hz cubic spline, 64 s segments; 300 s in the Kubios-like preset)
- **Freq: Lomb–Scargle**: on the uneven beat times, no interpolation
- **Freq: AR (Burg / AR)**: Burg, order 16 (NeuroKit2-identical coefficients)
- **Smoothness-priors detrending (Tarvainen 2002)**: opt-in; used by the Kubios-like preset
- **ULF / VHF bands**: VHF (0.4–0.5 Hz) in every frequency method; no ULF (24 h recordings only)
- **DFA α1, α2**: α1, α2
- **Heart rate asymmetry**: GI, PI, slope and area index, SD1d/a, C1d/a, SD2d/a, C2d/a, SDNNd/a, Cd/Ca (NeuroKit2-identical)
- **Heart rate fragmentation**: PIP, IALS, PSS, PAS
- **ECG-derived respiration**: R-amplitude and RR modulation, accepted only when both agree
- **RSA indices**: no RSA index; HF band centred on the measured breathing rate
- **Accelerometer / motion context**: activity class, ENMO, tilt, posture change
- **Per-window quality verdict**: valid / warning / suppressed for every metric, with reason codes
- **Presets / settings provenance**: named presets (Task Force, Kubios-like, NeuroKit) with a provenance record
- **Personal baseline / trend stats**: rolling mean/median/CV over calendar days, robust z, SWC, EWMA, CUSUM
- **Proprietary composite indices**: by design

### Other tools (verified notes)

| Feature | NeuroKit2 | Kubios HRV Scientific | pyHRV | hrv-analysis | systole | RHRV | HeartPy |
|---|---|---|---|---|---|---|---|
| ECG cleaning / filtering | yes: `ecg_clean`, 8 pipelines (neurokit, biosppy, pantompkins1985, hamilton2002, elgendi2010/2013, engzeemod2012, vg/emrich2023, templateconvolution) | partial: band-pass is built into the QRS detector; notch + high-pass only for ECG waveform analysis (full) | partial: delegated to BioSPPy `ecg()` when a raw signal is passed to `hrv()` | no (input is RR only) | partial: band-pass only inside each detector, no standalone cleaner | no (input is beat positions) | yes: `filter_signal` (low/high/band-pass, notch), `remove_baseline_wander`, hampel, `enhance_ecg_peaks`, `denoise_convolutions`, smoothing |
| R-peak detection from raw ECG (# methods) | yes: 17 detectors + ProMAC ensemble (`ecg_findpeaks`) | yes: 1 (in-house Pan–Tompkins-based) (full) | partial: via BioSPPy `ecg()` (1 detector; which segmenter is ?) | no | yes: 6 (sleepecg, hamilton, christov, engelse-zeelenberg, pan-tompkins, moving-average) | no (reads beat files / WFDB annotations) | yes: 1 (adaptive moving-average threshold; ECG supported, built mainly for PPG) |
| PPG peak detection | yes: 4 (elgendi, bishop/MSPTD, charlton MSPTDfast v1/v2) | yes: matched-filter pulse detector (full) | no | no | yes: 2 (msptd, rolling_average) | no | yes (main target) |
| Sub-sample (interpolated) R-peak | no | yes: R-wave interpolated to 2000 Hz (full) | no | no | no | no | yes: `high_precision` upsamples ±100 ms around each peak (default 1000 Hz) |
| Real-time / streaming | no | no (guide covers only offline analysis of files) | no | no | partial: `Oximeter.add_paquet` detects PPG peaks sample by sample (Nonin device); HRV metrics are batch only | no | no |
| ECG signal-quality indices | yes: `ecg_quality` (averageQRS, templatematch, dissimilarity, zhao2018, ho2025) | partial: automatic noise-segment detection from ECG + RR, 4 levels (full) | no | no | no | no | partial: peak rejection + `check_binary_quality` (10-beat chunks); not ECG-specific |
| Artifact / ectopic correction | yes: `signal_fixpeaks` "Kubios" (Lipponen–Tarvainen 2019) or "neurokit" | yes: automatic (Lipponen–Tarvainen 2019, full) + threshold (all tiers) + manual | no | yes: Malik, Kamath, Karlsson, Acar, custom; `remove_outliers`; interpolation | yes: `rr_artefacts`/`correct_rr`/`correct_peaks` (Lipponen–Tarvainen 2019) | partial: `FilterNIHR` adaptive threshold (removes beats); `EditNIHR` manual | partial: RR outlier rejection (quotient filter, IQR, modified z-score); no ectopic interpolation |
| SDNN, RMSSD, pNN50 | yes | yes | yes | yes | yes | yes | yes |
| HRV triangular index / TINN | yes (HTI, TINN) | yes | yes | partial: triangular index yes; TINN returns `None` (TODO in code) | no | yes (HRVi, TINN) | no |
| Baevsky stress index | no (`HRV_SI` is the asymmetry Slope Index) | yes (square root of Baevsky SI) | no | no | no | no | no |
| SDANN / SDNNI | yes (1/2/5-min windows) | yes | yes | no | no | yes (SDANN, SDNNIDX) | no |
| Freq: Welch | yes (default) | yes (default; 300 s window, 50% overlap) | yes | yes | yes (only method) | no (`pgram` = smoothed periodogram; STFT/wavelet band powers) | yes (also fft, periodogram) |
| Freq: Lomb–Scargle | yes (needs astropy) | yes (preference, replaces Welch; full) | yes | yes (astropy) | no | yes (`lomb`) | no |
| Freq: AR (Burg / AR) | yes: Burg (`psd_method="burg"`) | yes: AR order 16, optional spectral factorization; estimator not stated (Burg ?) | partial: AR via Yule–Walker (`spectrum.pyule`), not Burg | no | no | yes: `spec.ar` (default Yule–Walker; R's spec.ar method selectable) | no |
| Smoothness-priors detrending (Tarvainen 2002) | yes, opt-in (`detrend="tarvainen2002"`; default none) | yes (default) | no (mean removal only) | no (mean removal only) | no | no | no |
| ULF / VHF bands | yes (both) | no (VLF/LF/HF only; limits adjustable) | partial: optional ULF; no VHF | no | partial: custom `fbands` dict; defaults VLF/LF/HF | partial: ULF yes; no VHF | no |
| Poincaré SD1/SD2 | yes | yes | yes | yes | yes | yes | yes |
| SampEn, ApEn | yes (both) | yes (both) | partial: SampEn only | partial: SampEn only (nolds) | no | partial: SampEn; ApEn deprecated (`CalculateApEn`) | no |
| Multiscale / fuzzy / Shannon entropy | yes (MSEn, CMSEn, RCMSEn, FuzzyEn, ShanEn) | partial: MSE τ=1–20 (full); ShanEn of RPA lines; no fuzzy | no | no | partial: only RQA line-length Shannon entropy | partial: only RQA ENTR | no |
| DFA α1, α2 | yes | yes (N1 4–12, N2 13–64) | yes (4–16, 17–64) | no | no | yes (exponents for user-chosen regression ranges) | no |
| MFDFA, Higuchi/Katz, Lempel-Ziv | yes (MFDFA_alpha1/2, HFD, KFD, LZC) | partial: correlation dimension D2 only (full) | partial: Lyapunov exponent only | no | no | partial: corr./info. dimension, max Lyapunov, PSD slope; no MFDFA/Higuchi/Katz/LZ | no |
| RQA | yes (`hrv_rqa`) | yes (RPA: REC, DET, Lmean, Lmax, ShanEn; full) | no | no | yes (REC, DET, Lmax, Lmean, ShanEn) | yes (`RQA`) | no |
| Heart rate asymmetry | yes (GI, SI, AI, PI, C1d/a, C2d/a, SD1d/a, SD2d/a, SDNNd/a…) | no | no | no | no | no | no |
| Heart rate fragmentation | yes (PIP, IALS, PSS, PAS) | no | no | no | no | no | no |
| ECG-derived respiration | yes: `ecg_rsp` (vangent2019, sarkar2015, charlton2016, soni2019; from the ECG rate signal) | yes: RESP from ECG + RR (full) | no | no | no | no | yes: `calc_breathing` from RR series (0.1–0.4 Hz) |
| RSA indices | yes: `hrv_rsa` (P2T, Porges–Bohrer, Gates; needs RSP signal) | partial: RSA magnitude, E-I, E/I in deep-breathing ANS test (full) | no | no | no | no | no |
| Accelerometer / motion context | no | partial: shows extra channels (e.g. ACC from EDF/KDF/FIT) for viewing only (full) | no | no | no | no | no |
| Per-window quality verdict | partial: zhao2018 gives a signal-level 3-class verdict | partial: warning if a sample has >5% corrected beats; time-varying windows skipped if <50% effective data | no | partial: `is_valid_sample` (outlier ratio ≤4%) | no (manual bad segments only) | no | partial: segmentwise rejection (`reject_segmentwise`, rejected segments) |
| Presets / settings provenance | partial: named pipelines (`method=`); `ppg_process`/`rsp_process` can write an HTML methods report | partial: analysis parameters saved in CSV/MAT/SPSS exports; MAT session reopen; sample-definition CSV | partial: settings (bands, interpolation, nfft) in the JSON export and PDF/TXT/CSV reports | no | partial: Editor saves a JSON of manual corrections | partial: settings (size, shift, type, wavelet) kept in the HRVData object | no |
| Personal baseline / trend stats | no | no (SPSS batch CSV for repeated recordings, no baseline stats; PNS/SNS scaled to population norms) | no | no | no | no | no |
| Proprietary composite indices | no | yes: PNS & SNS index (all tiers incl. Lite) | no | no | no | no | no |
| Language / licence / GUI | Python / MIT / no | compiled MATLAB, Win+macOS / proprietary (Lite free for non-commercial use; full 735 USD, academic 425 USD) / yes | Python / BSD-3 / no | Python / GPL-3.0 / no | Python / Apache-2.0 in repo (PyPI 0.3.1 metadata says GPL-3.0) / partial (Jupyter ipywidgets Viewer/Editor, HTML reports) | R / GPL-2 / no (tcltk `EditNIHR` interactive plot only) | Python / MIT / no |

Kubios: the current product line is Kubios HRV Scientific (full) and the free Scientific Lite, v4.3
(March 2026); "full" in the notes means not in Lite. NeuroKit2's `HRV_SI` is the asymmetry slope index,
not Baevsky's stress index.

## Sources (accessed 2026-11-28)

**NeuroKit2**: PyPI 0.3.0 (2026-11-01). Source: github.com/neuropsychology/NeuroKit master @ f49ad48 (2026-11-01). Docs site still says "0.2.14.dev115".
- https://neuropsychology.github.io/NeuroKit/functions/hrv.html , …/ecg.html , …/rsp.html , …/signal.html
- Source files: neurokit2/ecg/{ecg_clean,ecg_findpeaks,ecg_peaks,ecg_quality,ecg_rsp,ecg_process}.py; ppg/{ppg_findpeaks,ppg_methods,ppg_process}.py; signal/{signal_fixpeaks,signal_psd,signal_detrend}.py; hrv/{hrv_time,hrv_frequency,hrv_nonlinear,hrv_rqa,hrv_rsa,intervals_process}.py; LICENSE

**Kubios HRV Scientific / Lite** v4.3 (Mar 2026)
- User's Guide 2026: https://www.kubios.com/downloads/HRV-Scientific-Users-Guide.pdf (48 pp; screenshots of v4.3.0)
- Brochure: https://www.kubios.com/downloads/Kubios-HRV-Scientific.pdf
- https://www.kubios.com/hrv-scientific/ , https://www.kubios.com/hrv-scientific-lite/ (Lite vs full table, prices), https://www.kubios.com/news/introducing-kubios-hrv-scientific-4-3-0/
- Old v3.5 guide (Nov 2021, Standard/Premium), for tier history only: https://www.kubios.com/downloads/Kubios_HRV_Users_Guide.pdf

**pyHRV**: PyPI 0.5.0 (2026-06-17). Source: github.com/PGomes92/pyhrv master @ e90219c (2026-06-17). Docs site still says "0.4".
- https://pyhrv.readthedocs.io/en/latest/ ; …/_pages/api/frequency.html
- Source: pyhrv/{hrv,time_domain,frequency_domain,nonlinear,tools}.py, pyhrv/report/, setup.py, LICENSE.txt

**hrv-analysis**: PyPI 1.0.6 (2026-06-02). Source: github.com/Aura-healthcare/hrv-analysis master @ 4fd889a (2026-06-02). Docs site says "1.0.0".
- https://aura-healthcare.github.io/hrv-analysis/
- Source: hrvanalysis/{extract_features,preprocessing}.py, pyproject.toml, LICENSE

**systole**: PyPI 0.3.1 (2025-04-07). Source/docs 0.3.5: github.com/embodied-computation-group/systole master @ 0930389 (2026-10-14).
- https://embodied-computation-group.github.io/systole/
- Source: systole/{detection,correction,hrv,recording,utils}.py, systole/detectors/, systole/interact/interact.py, setup.py, LICENSE

**RHRV**: CRAN 5.0.0 (published 2024-09-30; still the current CRAN version)
- https://cran.r-project.org/web/packages/RHRV/index.html ; reference manual https://cran.r-project.org/web/packages/RHRV/RHRV.pdf
- Source tarball https://cran.r-project.org/src/contrib/RHRV_5.0.0.tar.gz: NAMESPACE, R/{CreateTimeAnalysis,StationaryFrequencyAnalysis,CalculatePowerBand,FilterNIHR,CalculateApEn,CalculateFracDim,poincarePlot}.R, man/*.Rd
- http://rhrv.r-forge.r-project.org/ timed out (not used)

**HeartPy**: PyPI 1.2.7 (2021-03-20). Repo setup.py says 1.2.8 (unreleased); master @ ef48d23 (2025-12-30). Docs site says "1.2.5".
- https://python-heart-rate-analysis-toolkit.readthedocs.io/en/latest/
- Source: heartpy/{heartpy,analysis,filtering,peakdetection,preprocessing}.py, LICENSE

## Cells marked "?"

- **pyHRV, R-peak detection: which detector.** pyHRV calls BioSPPy `ecg()` with no segmenter argument, so it uses BioSPPy's default. I did not check BioSPPy's source, so the exact detector and filter are not verified. The cell is "partial" for ECG cleaning and R-peaks; only the detector name is "?".
- **Kubios, AR estimator (Burg vs other).** The guide documents an AR spectrum with model order 16 and optional spectral factorization, but never names the estimator. "AR: yes" is verified; "Burg" is not.
- Not a "?" but limited in scope: the **Kubios real-time, baseline and readiness** cells cover only the desktop Scientific software, as described in its guide. The Kubios HRV mobile app and Team Readiness are separate products and were not assessed.
