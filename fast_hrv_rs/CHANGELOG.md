# Changelog

All notable changes to this crate. The format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.10.0] - 2026-11-29

First published release: crate `fast-hrv` on crates.io, Python package `fast-hrv` on PyPI (import name
`fast_hrv_rs`). It contains everything listed under 0.8.0–0.9.17 below, which were developed without being
published. Since 0.9 there were API breaks (new public struct fields, `Fiducial` and `Preset` serde names) and
one default change (`RefineConfig::rescue_ratio`, 0.9.14), hence the minor version.

Also in this release:

- Python: the distribution is named `fast-hrv` (import name `fast_hrv_rs` unchanged). Type stubs
  (`fast_hrv_rs.pyi`, `py.typed`) cover every function and `LiveEcg`, checked with `mypy.stubtest`.
  Package metadata: licence `MIT OR Apache-2.0` (was "MIT"), project URLs.
- Speed figure re-measured with 0.10.0: full pipeline 42× (1 min) to 182× (60 min) faster than NeuroKit2
  0.3.0, same R peaks, RMSSD / SDNN / SampEn equal to < 1e-14 (`docs/img/data/neurokit_benchmark.json`).
- Docs: the crate-level documentation (docs.rs landing page) is rewritten for the current API. All
  remaining non-English doc comments are translated. The README uses absolute links so it renders on
  crates.io and PyPI.

- Release tooling: `.github/workflows/release.yml` builds wheels for Linux x86_64/aarch64, macOS
  arm64/x86_64 and Windows x64 (CPython 3.10–3.14) and the sdist. On a `fast-hrv-v<version>` tag it
  publishes to PyPI (trusted publishing) and crates.io through the approval-gated `release` environment.
  Checklist in `docs/releasing.md`. Crate metadata updated (description, docs.rs). README images use
  absolute URLs so they render on crates.io. `cargo publish --dry-run` passes (125 files, 1.0 MiB
  compressed).

## [0.9.17] - unpublished (in 0.10.0)

- Python binding: `exclusion(positions, fs, alpha=None, physiological_rr_s=None)`, `concordance(positions,
  fs)`, `robust_z`, `rolling(days, values, window_days, min_periods, stat)`, `swc(reference, "sd"|"percent",
  k)`, `ewma`, `cusum`, `motion_context(xyz, reference=None)`. All are covered by the wheel smoke test.
- `tools/mitdb_timing.py --gate-bsqi T`: leaves out beats in 10 s windows whose bSQI (live primary vs
  secondary) is below `T` and reports the share of windows dropped. On 18 records, 0.8 gives median / mean
  |RMSSD error| 0.32 % / 1.09 % (no gate: 0.34 % / 1.56 %), but drops up to 44 % of the windows on records
  that were already accurate (231). A fixed bSQI gate is therefore not a library default; the threshold
  belongs to the application.

## [0.9.16] - unpublished (in 0.10.0)

- Python binding: PyO3 and rust-numpy 0.22 → 0.30, needed for current Python. Wheels built and smoke-tested
  locally on CPython 3.12, 3.13 and 3.14. CI builds and tests the wheel on 3.10, 3.12 and 3.14.
  `requires-python` is now ≥ 3.10; 3.9 reached end of life in October 2025 and current CI runners no
  longer provide it. `cargo clippy --all-features` is clean again (0.22's macros produced
  E0133 warnings). The Python API is unchanged.

## [0.9.15] - unpublished (in 0.10.0)

- `concordance(positions, fs, &ExclusionParams)`: Kubios correction vs the exclusion mode on the same beats.
  Gives both values and the relative difference for MeanNN, SDNN, RMSSD, SDSD, pNN50 and MeanHR, plus
  `max_rel_diff` and the counts of changed / removed beats and excluded intervals.
- Heart-rate dependence helpers: `hr_normalised(value, mean_nn_ms, k)` (Gąsior 2016; `k` required),
  `ln_rmssd_to_mean_nn` (Plews' saturation ratio), `duration_weighted_mean_nn`.

## [0.9.14] - unpublished (in 0.10.0)

- **Default change:** `RefineConfig::rescue_ratio` (default `Some(0.2)`, `RESCUE_RATIO`). A refined peak below
  0.2 × the window's median peak value is moved to the dominant extremum within ±150 ms, if that reaches the
  threshold and stays ≥ 200 ms from its neighbours. This catches detections on a P wave or the QRS onset
  (MIT-BIH 119: 12 normal beats 117–157 ms early at ~2 % of the R amplitude). 18 MIT-BIH records: no
  record worse, seven better; median |RMSSD error| 0.54 % → 0.34 %, mean 13.4 % → 1.6 %, worst 145 % →
  11.8 % (119: +34 % → −0.4 %, 109: +145 % → +0.4 %). `None` restores the old behaviour. Stream = batch
  is kept, and the de-dup bound accounts for the shift.
- MIT-BIH figure and table updated (0.9.13 vs 0.9.14 default); `examples/peak_timing.rs` reads `RESCUE`.

## [0.9.13] - unpublished (in 0.10.0)

- Asymmetry: slope index and area index (Yan 2017; NeuroKit2 `HRV_SI` / `HRV_AI`), SD2d/a, C2d/a, SDNNd/a,
  Cd/Ca (Piskorski & Guzik 2011). Equal to NeuroKit2 to ≤ 1.1e-14. `Asymmetry` / `AsymmetryResult` gained
  fields.
- VHF band (0.4–0.5 Hz, `FrequencyDomain::vhf`) in Welch, AR, Lomb–Scargle and the NeuroKit2-compatible
  mode, where VHF/HF equals NeuroKit2 to < 1e-6. ULF is deliberately not computed (24 h only).
- `tools/neurokit_frequency_reference.py`: generator for `tests/fixtures/neurokit_frequency.json` (there
  was none). The fixture was regenerated with pinned versions; its RR series differ from the old one in
  rounding, so the ratios were re-derived.

## [0.9.12] - unpublished (in 0.10.0)

- Time domain: `mcvnn` (MadNN / MedianNN), `sdann1/2/5` and `sdnni1/2/5` with NeuroKit2's segmentation
  (equal to NeuroKit2 to ≤ 1e-15; the reference fixture gained a 21 min record). Catalogue entries with the
  Task Force 24 h recommendation; the window report warns below it (`below_recommended_length`).
- `aggregate_windows`: coverage-weighted median of short-window values (`Aggregate { value, n_used,
  total_coverage }`).
- Live HRV windows: `LiveHrv` takes the confirmed peaks of `StreamDetector` and emits a `WindowReport`
  every `step_s` over the last `window_s` (default 60 s every 10 s). Each window is Kubios-corrected with
  `context_s` of earlier beats (never later ones), and corrected intervals are flagged. `live_windows`
  gives the same windows from a complete list of positions. Raw ECG → stream filter → `StreamDetector`
  → `LiveHrv` equals the batch chain for packets of 1, 32 and 777 samples (`tests/live.rs`). About
  0.2 ms per window (`examples/live_cost.rs`). A window counts as `window_s` long when its edge beats
  are within one interval of the edges.
- Python: `LiveEcg(sampling_rate, window_s, step_s, context_s, notch_hz)` with `push(samples)`,
  `gap(next_index)`, `flush()`. It returns the new R-peak positions and the finished windows (verdicts
  and values per metric); the smoke test checks that two packet sizes give identical output.
- `docs/feature-matrix.md`: fast-hrv next to NeuroKit2, Kubios HRV Scientific, pyHRV, hrv-analysis,
  systole, RHRV and HeartPy, every other-tool cell verified from its source or documentation, with links.
- `TimeDomain` gained fields (breaks struct literals without `..`).

## [0.9.11] - unpublished (in 0.10.0)

- Burg autoregressive spectrum: `burg(x, order)` (coefficients and noise variance, equal to NeuroKit2's
  `_signal_arma_burg` to ~1e-15; `tests/neurokit_burg.rs`, `tools/burg_reference.py`), `ar_psd` (one-sided
  density that integrates to the variance) and `frequency_domain_ar(rri, order, opts)` with the same
  resampling, bands and rules as Welch; `AR_ORDER` = 16 (Kubios). NeuroKit2 0.3.0's Burg PSD is 2× too
  large (one-sided factor applied twice); documented, ratios unaffected.

## [0.9.10] - unpublished (in 0.10.0)

- Python binding: `hrv(rr)` (every catalogue metric), `metric_catalogue()`, `hrv_with_preset(rr, preset)`
  returning `(metrics, provenance)`, `window_report(rr, corrected=None, respiration_bpm=None)` and
  `smoothness_priors(x, lam)`; the wheel smoke test (`tests/python/smoke.py`) covers them.

## [0.9.9] - unpublished (in 0.10.0)

- `baseline` module: personal-baseline statistics without policy. `ln_values`, calendar-day `rolling`
  mean / median / CV with `min_periods`, `robust_z` (median / MAD), `swc` (`SdFraction`, `FixedPercent`)
  and `normal_band`, `typical_error`, `ewma`, two-sided `cusum` with alarms, `mean_difference`
  (reactivity / recovery), `baseline_status`. All policy parameters are required arguments.

## [0.9.8] - unpublished (in 0.10.0)

Fixes from an independent review of 0.9.5–0.9.7.

- Repository: build artifacts that were committed by mistake in 0.9.7 (`fast_hrv_rs/target-wr/`) are
  removed; `.gitignore` covers every `target*/` directory.
- `detrend::smoothness_priors`: `lambda` above `MAX_LAMBDA` (1e6) is now `InvalidParameter("lambda")`;
  before, λ ≥ ~1e8 returned `Ok` with all values NaN and λ ~1e7 a trend wrong by several ms. Pivots that
  are not positive and non-finite results are errors too.
- `Fiducial` parameters are validated (`Fiducial::validate`, called by `refine_peaks` and therefore by
  the windowed functions and `StreamDetector::new`); `ambiguous_morphology` returns `None` below 25 Hz
  instead of panicking; `energy_centroids` no longer overflows on a huge window. The streaming
  de-duplication bound accounts for the centroid's shift.
- Serde: `RefineConfig::fiducial` defaults to `Extremum` when missing (configs written by 0.9.6 load
  again); `Fiducial` serialises in snake_case (`"extremum"`, `{"adaptive": {…}}`); `Preset::NeuroKit`
  serialises as `"neurokit"`, equal to `Preset::name()`.
- `window_report`: new warning `below_recommended_length` for length-dependent metrics (SDNN, CVNN,
  SDRMSSD, SD2, total power, VLF, HTI, TINN) shorter than their `recommended_s`.
- Documentation: the MIT-BIH medians were the upper middle value, not the median; corrected
  (`tools/mitdb_timing.py` now uses `statistics.median`): extremum 0.54 %, adaptive 0.40 %, centroid
  0.56 %. Live-path delay 8–14 ms (not 11–14), centroid offset up to ~17 ms, and the RR step where the
  adaptive decision switches is now documented. `KubiosLike`: the detrending cut-off on the per-beat
  series is ≈ 0.009–0.011 Hz, not the 0.035 Hz quoted for a 4 Hz series. LF's strict length is
  effectively its 120 s technical minimum (the 90 s study value is below it). Smaller fixes in the
  window-report table, links and wording.
- Compatibility: the new public fields of 0.9.6 (`FrequencyOptions::welch_segment_s`) and 0.9.7
  (`RefineConfig::fiducial`) break struct literals without `..Default::default()`.

## [0.9.7] - unpublished (in 0.10.0)

- `RefineConfig::fiducial` (`Fiducial::{Extremum (default), Centroid, Adaptive}`): which point of the
  QRS is reported by windowed and streaming detection. `Fiducial::ADAPTIVE` uses the QRS energy centroid
  in windows whose median beat is ambiguous (two or more comparable extremes within ±80 ms, e.g. bundle
  branch blocks) and the extremum otherwise, decided by the majority of the last 6 windows of the
  segment; the memory resets at gaps, so `StreamDetector` stays bit-identical to the batch functions.
  MIT-BIH, 18 records (`tools/mitdb_timing.py --env FIDUCIAL=adaptive`): median |RMSSD error|
  0.54 % → 0.40 %, mean 13.4 % → 3.6 % (median corrected in 0.9.8; first published as 0.68 % → 0.42 %). Opt-in; the default is unchanged.
- `detect::energy_centroids`, `detect::ambiguous_morphology`, `detect::FiducialMemory`.
- `examples/peak_timing.rs`: `FIDUCIAL=extremum|centroid|adaptive`; `tools/mitdb_timing.py` prints the
  mean error too.
- Documentation: shorter README with a pipeline diagram and figures (speed vs NeuroKit2, fiducial error
  on MIT-BIH); the reference sections moved to `docs/` (detection, artifacts, metrics, accuracy) and now
  cover the 0.9.5–0.9.7 additions. `tools/readme_figures.py` redraws the figures from `docs/img/data/`.
  `examples/window_report.rs`; `examples/readme_quickstart.rs` also compiles the crate README snippets.

## [0.9.6] - unpublished (in 0.10.0)

### Added
- `window_report(&HrvReport, &WindowContext)` / `window_report_rri(rri, corrected, breathing)`: a
  verdict per metric (valid / warning / suppressed) with reason codes, from the window length
  (`min_s`, `strict_min_s()`), the share and runs of corrected or excluded beats
  (`max_artifact_ratio()`), and the breathing rate (LF/HF, LFnu, HFnu suppressed when breathing is in
  the LF band; HF warned outside 9–24 /min). Computed values stay separate from what may be shown
  (`WindowReport::shown`).
- `HrvReport::value(name)`: every metric of `METRICS` by name.
- Presets and provenance: `Preset::{TaskForce, KubiosLike, NeuroKit}`, `hrv_with_preset(rri, preset)`
  returns the report and a `Provenance` record (library, version, preset, detrending λ, frequency
  method, intervals, duration; serialisable with `serde`). Kubios-like = smoothness priors λ = 500 +
  Welch 300 s (published defaults; λ not checked against a Kubios export).
- `FrequencyOptions::welch_segment_s` (default 64 s, unchanged behaviour).
- `respiratory_hf(rri, breathing_bpm, &opts)`: power in a band centred on the breathing rate (± 0.1 Hz,
  convention), with flags when breathing is below the HF band (< 9 /min: respiratory peak in LF) or
  above it (> 24 /min). `band_power_rri(rri, band, &opts)`: power of any band with the default
  resampling and Welch estimate.
- `motion_context(xyz, reference, &MotionConfig)`: accelerometer context of a window — magnitude mean
  and SD, ENMO, activity level (rest / light / active / unknown; thresholds are parameters), gravity
  direction, tilt against a reference vector, posture shift between the two halves of the window and
  a posture-change flag. `angle_deg(a, b)`.

### Changed (breaking for struct literals)
- New field `FrequencyOptions::welch_segment_s` (use `..FrequencyOptions::default()`).

## [0.9.5] - unpublished (in 0.10.0)

### Added
- `smoothness_priors(x, λ)` / `smoothness_priors_trend` / `smoothness_priors_cutoff_hz` (Tarvainen et
  al. 2002): the detrending Kubios applies to the RR series before frequency and nonlinear analysis.
  Banded LDLᵀ solve, O(N). Equal to NeuroKit2 `signal_detrend(method="tarvainen2002")` to ≤ 7e-10
  relative (test `tarvainen2002_matches_neurokit`, λ = 10 and 500). The cut-off helper gives the −3 dB
  point of the high-pass (λ = 500 on a 4 Hz series: 0.035 Hz).
- `MetricInfo::strict_min_s()`: shortest length with validated agreement against 5 min under strict
  criteria (Shaffer, Meehan & Zerr 2020; e.g. RMSSD 60 s, LF 90 s, HF and LF/HF 180 s), never below
  `min_s`. `MetricInfo::max_artifact_ratio()`: largest share of corrected or excluded beats for which a
  metric is reported (5 % by default, Kubios convention; DFA α1 3 %, Rogers & Gronwald 2022).

### Changed
- `METRICS`: DFA α2 `min_s` 300 → 1200 s (scales of 16–64 beats need ≥ 20 min).

## [0.9.4] - unpublished (in 0.10.0)

### Added
- `RefineConfig::smoothing_hz` (default `None`): search the R-peak extremum in a zero-phase low-pass
  (Butterworth order 2) of the signal. Wide or notched QRS complexes (bundle branch blocks; e.g. the
  double-bottomed S wave of MIT-BIH 118) otherwise make the chosen point jump between two nearly equal
  extremes from beat to beat, which adds jitter to RR intervals. With 15 Hz on 18 MIT-BIH records the
  median RMSSD error fell from 0.54 % to 0.31 % (118: +1.12 % → −0.15 %, 111: +31 % → +10 %,
  109: +145 % → +71 %), but some noisy records got worse (108: +10 % → +25 %), so it is opt-in.
- `tools/mitdb_timing.py` + `examples/peak_timing.rs`: reproducible timing benchmark of the live detector
  on MIT-BIH (F1 at ±50 and ±150 ms, median offset, beat-to-beat jitter of the fiducial, RMSSD error over
  consecutive conducted beats). The live path adds a constant ~8–14 ms (causal filter delay), which
  cancels in RR intervals; jitter is what reaches HRV.

### Known limitation
- On wide QRS complexes (left bundle branch block) the fiducial point remains unstable (MIT-BIH 109:
  RMSSD +71 % even with smoothing). Template alignment of each beat to a running average beat is the
  planned fix.

## [0.9.3] - unpublished (in 0.10.0)

### Fixed (Python packaging and getting started; found by an independent review)
- Python binding: the PyO3 module was named `fast_hrv` while the wheel is built as `fast_hrv_rs`, so the
  wheel installed but `import fast_hrv_rs` failed (`PyInit_fast_hrv_rs` missing). The module is now
  `fast_hrv_rs` (no clash with the pure-Python package `fast_hrv`), exposes `__version__`, and the wheel
  version follows the crate version (was a fixed 0.1.0).
- `process_ecg(signal, sampling_rate, correct_artifacts=True)`: `correct_artifacts` now has a default;
  `ecg_clean` docstring describes the NeuroKit2 cleaning it performs.
- Pure-Python `fast_hrv.hrv.compute_hrv` rejects input that is not R-peak sample indices (it silently took
  RR intervals and returned a wrong mean RR); the package docstring example is corrected.
- READMEs: the Python HRV imports, the Rust `use` path (`fast_hrv`), the test instructions and the LF
  minimum (computed from 120 s, reportable from 180 s per `METRICS`) now match the code.

### Added
- CI builds the wheel, installs it in a clean virtual environment and runs `tests/python/smoke.py` from
  outside the repository (import, HRV from NN intervals, ECG pipeline, version).
- `examples/readme_quickstart.rs`: the README's Rust quick start, compiled in CI.

## [0.9.2] - unpublished (in 0.10.0)

### Added
- `frequency_domain_neurokit`: frequency-domain metrics computed the way `nk.hrv_frequency` does with its
  defaults (100 Hz quadratic spline as `interp1d(kind="quadratic")`, mean removed, Welch with Hann windows
  of half the series and FFT length 2·nperseg, in-band trapezoid). LF/HF matches NeuroKit2 to ≤ 3e-13
  relative on simulated ECG (2, 5 and 30 min; test `neurokit_frequency_parity`). Band powers stay in ms²
  (NeuroKit2 divides its PSD by the maximum) and no minimum durations are applied, as in NeuroKit2.
- The default `frequency_domain` is unchanged (Task Force / Kubios practice: 4 Hz cubic spline, 64 s Welch
  segments, exact band integration). The two differ mainly through the window length; on the same
  record LF/HF can differ by several percent (up to ~25 % on short records), which is why LF/HF should be
  compared only within one method.
- DFT of any length (Bluestein) and the SciPy-equivalent quadratic interpolating spline (internal).

## [0.9.1] - unpublished (in 0.10.0)

### Performance
- `ecg_clean` (NeuroKit2-compatible, zero-phase) about 2× faster on long records: 60 min at 512 Hz
  76 → ~35 ms, now faster than NeuroKit2 (SciPy) on every record length measured. Same output: the
  high-pass is bit-identical; the powerline moving average differs from the direct sum only at rounding
  level (≤ 1e-13 relative, test `moving_average_fast_path_matches_direct_form`); NeuroKit2 parity tests
  unchanged.
  - `sosfiltfilt`: one buffer for both passes, backward pass without reversing, SOS cascades of 2–4
    sections with coefficients and state in registers (same arithmetic, same order).
  - `filtfilt_ba` with a moving average (`b` all equal, `a = [a0]`): running window sum, exact sum
    recomputed every 1024 samples.
  - `ecg_clean_neurokit`: no copy of the input when it has no missing values.
- FIR branch of `lfilter_ba`: no per-sample bounds checks (same summation order).

### Added
- `tools/neurokit_benchmark.py` + `examples/neurokit_bench.rs`: reproducible speed and agreement benchmark
  against NeuroKit2 (1 / 5 / 30 / 60 min, one thread, peak / RMSSD / SDNN / SampEn / LF/HF agreement).
- `examples/clean_profile.rs`: timing of the `ecg_clean` parts.

## [0.9.0] - unpublished (in 0.10.0)

### Added
- Baevsky stress index: `TimeDomain::stress_index` (`SI = AMo / (2 · Mo · MxDMn)`, Kubios definitions: Mo =
  median NN, AMo = share in the tallest 50 ms bin, MxDMn = max − min) and `stress_index_sqrt` (the form Kubios
  reports). No VLF detrending (Kubios applies smoothness priors first), so it matches Kubios on stationary
  windows. Hand-computed tests; documented as artifact-sensitive and not a stress diagnosis.
- NeuroKit2 metrics that were missing: `TimeDomain::sdrmssd`, `prc20_nn`, `prc80_nn`; `NonLinear::s` (Poincaré
  ellipse area), `csi_modified`. Identical to NeuroKit2 (≤ 2.2e-15).
- `METRICS` rows for the new fields.

### Changed (breaking for struct literals)
- New public fields on `TimeDomain` and `NonLinear`.

## [0.8.0] - unpublished (in 0.10.0)

### Added
- `respiration` module, breathing rate from a single-lead ECG (EDR): `r_amplitudes` (R amplitude over the
  PR baseline), `modulation_rate` (Lomb–Scargle peak in 0.1–0.5 Hz on the uneven beat series),
  `respiratory_rate` (amplitude + RR modulation, smart fusion: mean when they agree within 4 breaths/min,
  otherwise invalid; Karlen 2013), `hf_band_for` (HF band centred on the breathing rate).
  Modulation quality = share of the band power within ±1/T of the peak (default ≥ 0.25, ≈ 3× white noise).
  Synthetic ECG 9–22/min: error ≤ 0.01/min. NeuroKit2 ECGSYN (15/min): 5 of 6 windows valid, error ≤ 0.7/min,
  the other rejected (no wrong value). Not yet validated against a reference respiration signal.

## [0.7.0] - unreleased

### Added
- `frequency_domain_lomb(times_s, nn_ms, &FrequencyOptions)` and `lomb_scargle(t, y, freqs)`:
  Lomb–Scargle frequency domain for unevenly spaced NN (intervals removed by the exclusion mode or short
  gaps are left out, nothing is interpolated). Matches astropy `LombScargle(fit_mean=False,
  normalization="psd")` to 1e-9 of the peak; density scaled like Welch (a sine of amplitude A → A²/2).
- Heart rate fragmentation (Costa 2017): `fragmentation(nn_ms) -> Fragmentation { pip, ials, pss, pas }`,
  also in `HrvReport::fragmentation`. NeuroKit2 definitions (identical to 1.4e-16).
- `TimeDomain::ln_rmssd` (also in `time_domain_masked`) and `FrequencyDomain::lnhf` (NeuroKit2 `LnHF`).
- `metrics::METRICS` / `metric_info(name)`: shortest and recommended resting recording length per metric,
  with the source, so applications read their window rules from one place.

### Changed (breaking for struct literals)
- New public fields: `TimeDomain::ln_rmssd`, `FrequencyDomain::lnhf`, `HrvReport::fragmentation`.

## [0.6.1] - unreleased

### Documentation
- Per-band frequency-domain minimums (HF ≥ 60 s, LF ≥ 120 s, VLF ≥ 300 s) are documented as technical
  lower limits; recommended: LF and LF/HF ≥ 180 s, ≥ 300 s when reported or compared. No behaviour change.

### Changed
- `ExclusionParams::exclude_inserted_removed` now defaults to `false`. Measured on a real wearable
  recording set and on injected synthetic data: coverage identical, and `true` never improved RMSSD
  accuracy (slightly worse with 1–2 % artifacts, e.g. 60 s p90 7.9 % vs 7.1 %), because the interval
  spanning a removed extra beat is the true interval and an inserted beat sits at the midpoint with a
  small error. Set it to `true` explicitly to get the 0.6.0 behaviour.

## [0.6.0] - unreleased

### Added
- `KubiosParams::threshold_floor_s` (default `0.0` = off): absolute lower bound in seconds on both
  time-varying Lipponen–Tarvainen thresholds (Th1 for dRR, Th2 for mRR). With the default the floor is not
  applied at all, so the output is bit-identical to 0.5.0 and to NeuroKit2. Th2 is also the missed/extra
  tolerance, which a floor widens. `alpha` (default 5.2) documented as the threshold multiplier.
- `exclusion` module, an alternative to Kubios correction/interpolation that moves no beat:
  `classify_beats` (f64 positions), `classify_peaks` (integer indices), `classify_segments`, `concat_nn`;
  `ExclusionParams { kubios, premature_factor (0.85), compensatory_factor (0.5), two_stage (true),
  suspect_move_s (0.030), exclude_inserted_removed (true), physiological_rr_s (None) }`.
  Artifact passes insert missed / remove extra beats only; one detection pass classifies **ectopic** beats
  (Kubios `ectopic` flag mapped to the beat between the short and the long interval, or the premature +
  compensatory pattern) and **suspects** (other flags); optional two-stage detection on a copy with the
  ectopic beats at their neighbours' midpoint (detection only). Result `BeatExclusion`: output positions,
  per output beat `BeatFlags` (`BeatClass::{Normal, Ectopic, Suspect, Disagreement, Inserted}`, Kubios /
  pattern source, suspect stage and required midpoint move, disagreement), per input beat classes (also
  `Missed`, `Extra`, `PhysiologicalLimit`), `input_to_output`, removed beats, physiological splits,
  `nn_valid` / `nn_usable` masks; `kept_count`, `usable_count`, `kept_share`, `ectopic_count`,
  `ectopy_ratio`, `artifact_counts` / `artifact_counts_with` / `artifact_ratio` (`ArtifactCounts`:
  inserted, removed, physiological, far suspects, caller-given primary/secondary disagreement; ectopic
  beats excluded), `summary_between` (`ExclusionSummary` for a window), `nn_ms`, `time_domain`, `rmssd`.
- `time_domain::time_domain_masked(nn_ms, valid)` → `MaskedTimeDomain { time, n_nn, n_pairs }`: RMSSD,
  SDSD, pNN50, pNN20, CVSD only from successive differences of adjacent valid (and finite) NN intervals;
  distribution metrics on the valid NN; fewer than `MIN_MASKED_PAIRS` (2) pairs → NaN; all valid →
  bit-identical to `time_domain`. Also `masked_differences`, `rmssd_masked` (`Option`).
- `tools/exclusion_reference.py` and `tests/data/kubios_floor_reference.json`,
  `tests/data/exclusion_reference.json`: synthetic references from the Python research port (floor / alpha
  variants and the exclusion mode, compared bit for bit); `tests/kubios_floor.rs`, `tests/exclusion.rs`.

### Changed
- `KubiosParams` has a new public field `threshold_floor_s` (breaking only for code that builds it with all
  fields and no `..Default::default()`); `KubiosParams` and `ExclusionParams` derive `Serialize` /
  `Deserialize` with the `serde` feature.
- The correction APIs (`fix_peaks*`, `fix_positions_with*`, `detect_artifacts*`) are unchanged; NeuroKit2
  Kubios fixtures still 26/26 identical.

## [0.5.0] - unreleased

### Added
- Per-beat Kubios result: `KubiosOutput::corrections` (`Corrections`) with `status: Vec<BeatStatus>`
  (`Unchanged` / `Moved` / `Inserted` for every output beat), `removed` (deleted extra beats),
  `input_to_output`, and `n_output`, `n_input`, `moved_count`, `inserted_count`, `removed_count`,
  `changed_count`, `changed_ratio`, `changed_mask`, `output_to_input`. Decided by comparing the final
  peaks with the input: a beat flagged and then restored is `Unchanged`. `KubiosOutput::changed_count()`
  / `changed_ratio()` shortcuts. Ratio definition: (moved + inserted) / output beats; removed separately.
- `gaps::segment_changed_counts`, `total_changed`, `total_removed`, `overall_changed_ratio` (generic over
  `AsRef<Corrections>`).
- Kubios on sub-sample positions: `fix_positions_with(positions: &[f64], fs, params)` →
  `KubiosPositions { positions, artifacts, passes, corrections }` (`changed_count`, `changed_ratio`,
  `rri_ms`). Same algorithm with RR from the `f64` positions; unchanged beats keep their input positions
  bit for bit; inserted / moved beats at the exact neighbour midpoint. `fix_positions_with_midpoint` with
  `KubiosMidpoint::{Exact, Floor}`: `Floor` on integer-valued positions is bit-identical to
  `fix_peaks_with` (tested on the 26 NeuroKit2 fixtures). `detect_artifacts_positions` (one pass).
- Convenience paths: `RefinedPeaks::fix_kubios`, `stream::peak_positions`, `stream::fix_stream_peaks`,
  `gaps::fix_positions_segmented`.
- Tests: per-beat corrections (unit + fixtures), integer-valued / constant-offset / per-beat sub-sample
  positions against the integer path, refined synthetic ECG with a missed beat through Kubios.

### Changed
- Docs: `Artifacts::total_count()` (and `gaps::total_artifacts`) count artifact **flags** over all passes,
  including flags that change nothing; they are not a corrected-beat ratio. Use `changed_ratio()`.
- `KubiosOutput` has a new public field `corrections` (breaking only for code that builds or
  destructures `KubiosOutput` with all fields).

## [0.4.0] - unreleased

### Added
- `stream` module: `StreamDetector` with `StreamConfig`, `StreamPeak`, `StreamPeaks`, `StreamWindow`.
  Live, packet-by-packet form of the windowed detection pipeline: clean samples in packets of any size,
  each 10 s window (plus 2 s margins) processed as soon as its right margin is complete, primary
  (Elgendi + refinement) and optionally secondary (`dual_detect`) peaks emitted as absolute indices plus
  sub-sample positions. Output bit-identical to `elgendi_refined_windowed` / `dual_detect_windowed` for
  any packetisation. `push` / `push_with` (per-window callback with the chunk, its detections and bSQI),
  `flush`, `reset_at(next_index)` (gap; returns the `gaps::Gap`), `state_bytes`, `max_latency_samples`,
  `next_window_ready_at`. Latency 2.3–12 s (worst case ~12.3 s) with the defaults; state 59.9 KiB per
  stream at 512 Hz, allocated once.
- `detect::dual_detect_windowed` → `WindowedDual { primary, secondary }`: both detectors of `dual_detect`
  over a long recording on the absolute window grid (batch reference of `StreamDetector`).
- `tests/stream_detect.rs`: raw → `EcgStreamFilter` → `StreamDetector` vs the batch path for 1/32/33/512/
  7168/random packet sizes and seven start offsets, other grids and sampling rates, the window callback,
  gaps / `reset_at`, a 30 min synthetic run with artifacts (latency and state size printed); a
  de-duplication stress test with a dense fake detector (unit test).
- `benches/capacity.rs -- --stream`: stage 2a through `StreamDetector` (SQI in the window callback, no
  clean-sample ring per session).

## [0.3.0] - unreleased

### Added
- `detect` module:
  - `elgendi_peaks` / `elgendi_filter` / `elgendi_detect` with `ElgendiConfig`: Elgendi two-moving-average
    QRS detector (8–20 Hz Butterworth order 2, squared signal, 97 ms / 611 ms moving averages,
    β = 0.08, minimum block = QRS window, 0.3 s refractory). Presets `neurokit2013()` and
    `neurokit2010()` reproduce NeuroKit2 0.3.0 `elgendi2013` / `elgendi2010` peaks exactly;
    `DetectorFilter::ZeroPhase` option; `moving_average_causal` (bit-identical to NeuroKit2's MWA).
  - `refine_peaks` with `RefineConfig` / `Polarity` (`Auto`, `Positive`, `Negative`, `Absolute`) →
    `RefinedPeaks { indices, positions, sign }`: local extremum within ±50 ms on the clean signal plus
    3-point parabolic interpolation (sub-sample positions); `parabolic_offset`, `auto_polarity`.
  - `dual_detect` with `DualConfig` → `DualDetection`: Elgendi + refinement (primary) and the NeuroKit2
    method (secondary) on the same window, plus `sqi::Bsqi` (default tolerance 0.15 s). No gate.
  - `detect_windowed` / `elgendi_refined_windowed` with `WindowConfig`: fixed windows anchored at absolute
    sample indices (default 10 s, 2 s margin, 0.15 s de-duplication), detector restarted per window.
- `rri_from_positions`, `rri_from_times`, `try_rri_from_times`: RR intervals from sub-sample peaks.
- NeuroKit2 Elgendi fixtures (`tests/data/neurokit_elgendi.json`, `tools/detect_reference.py`) and
  `tests/detect.rs` (parity, refinement accuracy on synthetic ECG with known R, dual detector, 30 min
  windowed recording, start-index invariance); detector rows in `benches/throughput.rs`.
- `benches/capacity.rs` and `CAPACITY.md`: per-user CPU and memory of the planned live pipeline
  (500 interleaved synthetic sessions, aligned vs staggered schedules, per-second load spikes).

### Changed (breaking)
- `HrvError` has a new variant `InvalidParameter(&'static str)` (exhaustive matches must handle it).

## [0.2.0] - unreleased

First release of the `fast-hrv` crate, based on `fast_hrv_rs` (omrylcn/fast_hrv, commit `e969cb7`).

### Added
- `time_domain`, `frequency_domain` and `report::hrv()`: 41 HRV metrics in one call
  (17 time domain, 9 frequency domain, 9 nonlinear, 6 asymmetry).
- `filter` module: SciPy-equivalent Butterworth design (`butter_sos`, low/high/band-pass/band-stop),
  `iirnotch`, `sosfilt`, `sosfilt_zi`, `sosfiltfilt` and `filtfilt_ba` with SciPy's default padding,
  and `SosFilter`, a causal cascade that keeps its state between calls.
- ECG cleaning: `ecg_clean_neurokit` (`nk.ecg_clean(method="neurokit")` equivalent), `EcgStreamFilter` /
  `EcgFilterConfig` / `ecg_clean_causal` for live packet-by-packet processing (default 0.5–40 Hz,
  optional notch), `ecg_clean_zero_phase`.
- `sqi` module: absolute ECG signal quality indices (flat line, saturation, kSQI, pSQI, basSQI, bSQI,
  template correlation, RR plausibility, zhao2018 fusion) with NeuroKit2-compatible PSD mode.
- `gaps` module: gap-aware RR intervals (`split_at_gaps`, `split_peak_times`, `rri_with_gaps`,
  `fix_peaks_segmented`).
- Kubios: `detect_artifacts`, `KubiosParams`, `fix_peaks_with` → `KubiosOutput` (per-pass artifacts),
  pandas-compatible `rolling_quantile_centered` / `rolling_median_centered`.
- `FrequencyOptions` / `frequency_domain_with`: per-band minimum durations.
- `HrvError` and validating APIs (`try_rri_from_peaks`, `butter_sos`, `fix_peaks_with`, …).
- NeuroKit2 / SciPy parity tests with committed synthetic references (`tests/data`, generated by
  `tools/*.py` at development time), streaming and robustness tests, `benches/throughput.rs`.
- `rust-toolchain.toml` (Rust 1.100.0), LICENSE-MIT, LICENSE-APACHE.

### Changed (breaking behaviour)
- `ecg_clean` is now NeuroKit2-compatible (0.5 Hz HP order 5 zero-phase + 50 Hz moving average) instead of
  an approximate 0.5–40 Hz band-pass; output values change.
- `design_butterworth_bandpass` returns real Butterworth sections (SciPy order semantics); invalid
  parameters return an empty vector.
- `fix_peaks` / `fix_peaks_default` return artifacts cumulative over all correction passes; unsorted
  input is sorted and de-duplicated instead of panicking.
- `frequency_domain`: band edges integrated exactly (no double-counted trapezoids); HF/LF/VLF need
  60/120/300 s of RR data, otherwise `NaN`; constant RR gives zero power and `NaN` ratios.
- HTI/TINN histogram on the 0-based 7.8125 ms grid (as NeuroKit2); TINN is `NaN` when the RR range
  exceeds 2048 bins (16 s).
- `rri_from_peaks`: non-increasing peak pairs give `NaN` instead of overflowing.
- Python module renamed to `fast_hrv` (was `fast_hrv_rs`, which did not match the library name).
- `parallel` feature is a no-op (rayon removed); `serde_json` is a dev-dependency only.

### Fixed
- Kubios: removed an extra loop increment that skipped the beat after every long/short check; rolling
  thresholds and median now match pandas `rolling(center=True, min_periods=1)` (also for < 45 beats);
  `np.pad(..., "reflect")` subspaces.
- Panics on empty input (`compute_poincare`, `compute_asymmetry`), `NaN` input (`time_domain`,
  `frequency_domain`), unsorted peaks, non-contiguous / negative arrays in the Python bindings.
- TINN cost: O(B²) separable search with a bin cap (a 69 s RR took ~0.8 s, now ~2 ms).
