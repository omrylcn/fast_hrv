//! Python bindings using PyO3.
//!
//! Build with `maturin develop --release` (the `python` feature is set in `pyproject.toml`), then
//! `import fast_hrv_rs`. The module name must equal `module-name` in `pyproject.toml`, otherwise the
//! wheel installs but `import` fails (`PyInit_*` not found); the CI smoke test checks this from a clean
//! environment.
//!
//! Arrays may be non-contiguous (they are copied); negative peak indices raise `ValueError`.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;

/// Two NumPy float arrays returned together.
type ArrayPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

use crate::{
    compute_apen, compute_dfa, compute_pnn20, compute_pnn50, compute_poincare, compute_quality,
    compute_rmssd, compute_sampen, ecg_clean, find_peaks_default, fix_peaks_default, mean,
    process_ecg, std_ddof,
};

/// Convert peak indices from Python, rejecting negative values.
fn to_indices(a: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    a.as_array()
        .iter()
        .map(|&x| {
            usize::try_from(x).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!("negative peak index {x}"))
            })
        })
        .collect()
}

// =============================================================================
// ECG Processing
// =============================================================================

/// Clean ECG signal as NeuroKit2 `ecg_clean(method="neurokit")`: 0.5 Hz high-pass (order 5,
/// zero-phase) and a 50 Hz powerline moving average.
#[pyfunction]
#[pyo3(name = "ecg_clean")]
fn py_ecg_clean<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    sampling_rate: u32,
) -> Bound<'py, PyArray1<f64>> {
    let signal = &signal.as_array().to_vec();
    let cleaned = ecg_clean(signal, sampling_rate);
    cleaned.to_pyarray(py)
}

/// Find R-peaks in ECG signal
#[pyfunction]
#[pyo3(name = "find_peaks")]
fn py_find_peaks<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    sampling_rate: u32,
) -> Bound<'py, PyArray1<i64>> {
    let signal = &signal.as_array().to_vec();
    let peaks = find_peaks_default(signal, sampling_rate);
    let peaks_i64: Vec<i64> = peaks.into_iter().map(|x| x as i64).collect();
    peaks_i64.to_pyarray(py)
}

/// Fix peak artifacts using Kubios method
#[pyfunction]
#[pyo3(name = "fix_peaks")]
fn py_fix_peaks<'py>(
    py: Python<'py>,
    peaks: PyReadonlyArray1<'py, i64>,
    sampling_rate: u32,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Py<PyAny>)> {
    let peaks: Vec<usize> = to_indices(&peaks)?;
    let (fixed, artifacts) = fix_peaks_default(&peaks, sampling_rate);

    let fixed_i64: Vec<i64> = fixed.into_iter().map(|x| x as i64).collect();

    // Create artifacts dict
    let artifacts_dict = pyo3::types::PyDict::new(py);
    artifacts_dict.set_item("ectopic", artifacts.ectopic)?;
    artifacts_dict.set_item("missed", artifacts.missed)?;
    artifacts_dict.set_item("extra", artifacts.extra)?;
    artifacts_dict.set_item("longshort", artifacts.longshort)?;

    Ok((fixed_i64.to_pyarray(py), artifacts_dict.into()))
}

/// Compute ECG signal quality
#[pyfunction]
#[pyo3(name = "compute_quality")]
fn py_compute_quality<'py>(
    py: Python<'py>,
    ecg_cleaned: PyReadonlyArray1<'py, f64>,
    rpeaks: PyReadonlyArray1<'py, i64>,
    sampling_rate: u32,
) -> PyResult<ArrayPair<'py>> {
    let ecg_cleaned = &ecg_cleaned.as_array().to_vec();
    let rpeaks: Vec<usize> = to_indices(&rpeaks)?;

    let (quality, quality_per_beat) = compute_quality(ecg_cleaned, &rpeaks, sampling_rate);

    Ok((quality.to_pyarray(py), quality_per_beat.to_pyarray(py)))
}

/// Full ECG processing pipeline
#[pyfunction]
#[pyo3(name = "process_ecg", signature = (signal, sampling_rate, correct_artifacts = true))]
fn py_process_ecg<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    sampling_rate: u32,
    correct_artifacts: bool,
) -> PyResult<Py<PyAny>> {
    let signal = &signal.as_array().to_vec();
    let result = process_ecg(signal, sampling_rate, correct_artifacts);

    let dict = pyo3::types::PyDict::new(py);

    // ECG cleaned signal
    dict.set_item("ecg_cleaned", result.ecg_cleaned.to_pyarray(py))?;

    // Quality
    dict.set_item("quality", result.quality.to_pyarray(py))?;

    // R-peaks
    let rpeaks_i64: Vec<i64> = result.rpeaks.into_iter().map(|x| x as i64).collect();
    dict.set_item("rpeaks", rpeaks_i64.to_pyarray(py))?;

    // Stats
    let stats_dict = pyo3::types::PyDict::new(py);
    stats_dict.set_item("n_peaks", result.stats.n_peaks)?;
    stats_dict.set_item("mean_hr_bpm", result.stats.mean_hr_bpm)?;
    stats_dict.set_item("std_hr_bpm", result.stats.std_hr_bpm)?;
    stats_dict.set_item("min_hr_bpm", result.stats.min_hr_bpm)?;
    stats_dict.set_item("max_hr_bpm", result.stats.max_hr_bpm)?;
    stats_dict.set_item("mean_rr_ms", result.stats.mean_rr_ms)?;
    stats_dict.set_item("std_rr_ms", result.stats.std_rr_ms)?;
    stats_dict.set_item("min_rr_ms", result.stats.min_rr_ms)?;
    stats_dict.set_item("max_rr_ms", result.stats.max_rr_ms)?;
    stats_dict.set_item("mean_quality", result.stats.mean_quality)?;
    stats_dict.set_item("sdnn_ms", result.stats.sdnn_ms)?;
    stats_dict.set_item("rmssd_ms", result.stats.rmssd_ms)?;
    stats_dict.set_item("pnn50", result.stats.pnn50)?;
    stats_dict.set_item("pnn20", result.stats.pnn20)?;
    stats_dict.set_item("sdsd_ms", result.stats.sdsd_ms)?;
    dict.set_item("stats", stats_dict)?;

    Ok(dict.into())
}

// =============================================================================
// HRV Metrics
// =============================================================================

/// Compute RMSSD (Root Mean Square of Successive Differences)
#[pyfunction]
#[pyo3(name = "rmssd")]
fn py_rmssd(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_rmssd(&rr.as_array().to_vec())
}

/// Compute SDNN (Standard Deviation of NN intervals)
#[pyfunction]
#[pyo3(name = "sdnn")]
fn py_sdnn(rr: PyReadonlyArray1<f64>) -> f64 {
    std_ddof(&rr.as_array().to_vec(), 1)
}

/// Compute mean of array
#[pyfunction]
#[pyo3(name = "mean")]
fn py_mean(data: PyReadonlyArray1<f64>) -> f64 {
    mean(&data.as_array().to_vec())
}

/// Compute standard deviation with ddof
#[pyfunction]
#[pyo3(name = "std")]
fn py_std(data: PyReadonlyArray1<f64>, ddof: usize) -> f64 {
    std_ddof(&data.as_array().to_vec(), ddof)
}

/// Compute pNN50
#[pyfunction]
#[pyo3(name = "pnn50")]
fn py_pnn50(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_pnn50(&rr.as_array().to_vec())
}

/// Compute pNN20
#[pyfunction]
#[pyo3(name = "pnn20")]
fn py_pnn20(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_pnn20(&rr.as_array().to_vec())
}

/// Compute Approximate Entropy (ApEn)
#[pyfunction]
#[pyo3(name = "apen")]
fn py_apen(data: PyReadonlyArray1<f64>, m: usize, r: f64) -> f64 {
    compute_apen(&data.as_array().to_vec(), m, Some(r))
}

/// Compute Sample Entropy (SampEn)
#[pyfunction]
#[pyo3(name = "sampen")]
fn py_sampen(data: PyReadonlyArray1<f64>, m: usize, r: f64) -> f64 {
    compute_sampen(&data.as_array().to_vec(), m, Some(r))
}

/// Compute DFA alpha1 (short-term)
#[pyfunction]
#[pyo3(name = "dfa_alpha1")]
fn py_dfa_alpha1(rr: PyReadonlyArray1<f64>) -> f64 {
    let result = compute_dfa(&rr.as_array().to_vec(), (4, 16), (16, None));
    result.alpha1
}

/// Compute Poincaré SD1
#[pyfunction]
#[pyo3(name = "poincare_sd1")]
fn py_poincare_sd1(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_poincare(&rr.as_array().to_vec()).sd1
}

/// Compute Poincaré SD2
#[pyfunction]
#[pyo3(name = "poincare_sd2")]
fn py_poincare_sd2(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_poincare(&rr.as_array().to_vec()).sd2
}

/// Compute Poincaré CSI (Cardiac Sympathetic Index)
#[pyfunction]
#[pyo3(name = "poincare_csi")]
fn py_poincare_csi(rr: PyReadonlyArray1<f64>) -> f64 {
    compute_poincare(&rr.as_array().to_vec()).csi
}

/// Compute all HRV metrics at once
#[pyfunction]
#[pyo3(name = "hrv_metrics")]
fn py_hrv_metrics(py: Python<'_>, rr: PyReadonlyArray1<f64>) -> PyResult<Py<PyAny>> {
    let rr = &rr.as_array().to_vec();

    let dict = pyo3::types::PyDict::new(py);

    // Time domain
    dict.set_item("mean", mean(rr))?;
    dict.set_item("sdnn", std_ddof(rr, 1))?;
    dict.set_item("rmssd", compute_rmssd(rr))?;
    dict.set_item("pnn50", compute_pnn50(rr))?;
    dict.set_item("pnn20", compute_pnn20(rr))?;

    // Nonlinear
    let r = 0.2 * std_ddof(rr, 1); // Standard r value
    dict.set_item("apen", compute_apen(rr, 2, Some(r)))?;
    dict.set_item("sampen", compute_sampen(rr, 2, Some(r)))?;

    // DFA
    let dfa = compute_dfa(rr, (4, 16), (16, None));
    dict.set_item("dfa_alpha1", dfa.alpha1)?;
    dict.set_item("dfa_alpha2", dfa.alpha2)?;

    // Poincaré
    let poincare = compute_poincare(rr);
    dict.set_item("sd1", poincare.sd1)?;
    dict.set_item("sd2", poincare.sd2)?;
    dict.set_item("csi", poincare.csi)?;
    dict.set_item("cvi", poincare.cvi)?;

    Ok(dict.into())
}

// =============================================================================
// Full metric set, presets, per-window report, detrending
// =============================================================================

fn report_dict<'py>(
    py: Python<'py>,
    r: &crate::HrvReport,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    for m in crate::METRICS {
        d.set_item(m.name, r.value(m.name).unwrap_or(f64::NAN))?;
    }
    Ok(d)
}

fn value_error(e: crate::HrvError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// All metrics of the catalogue (`metric_names()`) from NN intervals in ms, as a dict
/// `{name: value}`; values that cannot be computed are NaN.
#[pyfunction]
#[pyo3(name = "hrv")]
fn py_hrv(py: Python<'_>, rr: PyReadonlyArray1<f64>) -> PyResult<Py<PyAny>> {
    let rr = rr.as_array().to_vec();
    Ok(report_dict(py, &crate::hrv(&rr))?.into())
}

/// Names of the metric catalogue, with `(min_s, recommended_s)` window lengths: a dict
/// `{name: {"domain", "unit", "min_s", "recommended_s", "strict_min_s", "max_artifact_ratio"}}`.
#[pyfunction]
#[pyo3(name = "metric_catalogue")]
fn py_metric_catalogue(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let out = pyo3::types::PyDict::new(py);
    for m in crate::METRICS {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("domain", m.domain)?;
        d.set_item("unit", m.unit)?;
        d.set_item("min_s", m.min_s)?;
        d.set_item("recommended_s", m.recommended_s)?;
        d.set_item("strict_min_s", m.strict_min_s())?;
        d.set_item("max_artifact_ratio", m.max_artifact_ratio())?;
        out.set_item(m.name, d)?;
    }
    Ok(out.into())
}

/// `hrv` with a named preset (`"task_force"`, `"kubios_like"`, `"neurokit"`); returns
/// `(metrics, provenance)`, both dicts.
#[pyfunction]
#[pyo3(name = "hrv_with_preset")]
fn py_hrv_with_preset(
    py: Python<'_>,
    rr: PyReadonlyArray1<f64>,
    preset: &str,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let preset = match preset {
        "task_force" => crate::Preset::TaskForce,
        "kubios_like" => crate::Preset::KubiosLike,
        "neurokit" => crate::Preset::NeuroKit,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown preset {other:?} (task_force, kubios_like, neurokit)"
            )));
        }
    };
    let rr = rr.as_array().to_vec();
    let (r, p) = crate::hrv_with_preset(&rr, preset);
    let prov = pyo3::types::PyDict::new(py);
    prov.set_item("library", p.library)?;
    prov.set_item("version", p.version)?;
    prov.set_item("preset", p.preset)?;
    prov.set_item("detrend_lambda", p.detrend_lambda)?;
    prov.set_item("frequency_method", p.frequency_method)?;
    prov.set_item("n_intervals", p.n_intervals)?;
    prov.set_item("duration_s", p.duration_s)?;
    Ok((report_dict(py, &r)?.into(), prov.into()))
}

/// Per-window verdicts: which metrics of the window may be shown. `corrected` marks intervals that
/// were corrected or excluded (same length as `rr`, or None); `respiration_bpm` is the breathing
/// rate if known. Returns `{"duration_s", "n_beats", "n_corrected", "longest_corrected_run",
/// "artifact_ratio", "metrics": {name: {"value", "verdict", "reasons"}}}` with verdict
/// `"valid"`, `"warning"` or `"suppressed"`.
#[pyfunction]
#[pyo3(name = "window_report", signature = (rr, corrected=None, respiration_bpm=None))]
fn py_window_report(
    py: Python<'_>,
    rr: PyReadonlyArray1<f64>,
    corrected: Option<PyReadonlyArray1<bool>>,
    respiration_bpm: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let rr = rr.as_array().to_vec();
    let flags: Vec<bool> = corrected.map(|c| c.as_array().to_vec()).unwrap_or_default();
    if !flags.is_empty() && flags.len() != rr.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "corrected must have the same length as rr",
        ));
    }
    let w = crate::window_report_rri(&rr, &flags, respiration_bpm);
    Ok(window_report_dict(py, &w)?.into())
}

fn window_report_dict<'py>(
    py: Python<'py>,
    w: &crate::WindowReport,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let out = pyo3::types::PyDict::new(py);
    out.set_item("duration_s", w.context.duration_s)?;
    out.set_item("n_beats", w.context.n_beats)?;
    out.set_item("n_corrected", w.context.n_corrected)?;
    out.set_item("longest_corrected_run", w.context.longest_corrected_run)?;
    out.set_item("artifact_ratio", w.artifact_ratio)?;
    let ms = pyo3::types::PyDict::new(py);
    for m in &w.metrics {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("value", m.value)?;
        d.set_item(
            "verdict",
            match m.verdict {
                crate::Verdict::Valid => "valid",
                crate::Verdict::Warning => "warning",
                crate::Verdict::Suppressed => "suppressed",
            },
        )?;
        d.set_item("reasons", m.reasons.clone())?;
        ms.set_item(m.name, d)?;
    }
    out.set_item("metrics", ms)?;
    Ok(out)
}

/// Live ECG → HRV pipeline: causal filter, streaming R-peak detection and live HRV windows, fed
/// packet by packet. `push(samples)` returns `{"peaks": array of new R-peak positions (absolute
/// samples, sub-sample), "windows": [ {"end_s", "n_beats", "n_removed", **window_report} ]}`;
/// `gap(next_index)` closes the segment when samples were lost (no window spans a gap); `flush()`
/// ends the recording. Results equal the batch computation for any packet size.
#[pyclass(name = "LiveEcg")]
struct PyLiveEcg {
    fs: f64,
    filt: crate::ecg::EcgStreamFilter,
    det: crate::stream::StreamDetector,
    live: crate::live::LiveHrv,
    peaks: crate::stream::StreamPeaks,
}

impl PyLiveEcg {
    fn drain(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut windows = Vec::new();
        self.live
            .push(&self.peaks.primary, &mut windows)
            .map_err(value_error)?;
        let positions: Vec<f64> = self.peaks.primary.iter().map(|p| p.position).collect();
        // delivered peaks are dropped, so memory stays bounded
        self.peaks.primary.clear();
        self.peaks.secondary.clear();
        let out = pyo3::types::PyDict::new(py);
        out.set_item("peaks", positions.to_pyarray(py))?;
        let list = pyo3::types::PyList::empty(py);
        for w in &windows {
            let d = window_report_dict(py, &w.report)?;
            d.set_item("end_s", w.end / self.fs)?;
            d.set_item("n_beats", w.n_beats)?;
            d.set_item("n_removed", w.n_removed)?;
            list.append(d)?;
        }
        out.set_item("windows", list)?;
        Ok(out.into())
    }
}

#[pymethods]
impl PyLiveEcg {
    #[new]
    #[pyo3(signature = (sampling_rate, window_s=60.0, step_s=10.0, context_s=60.0, notch_hz=None))]
    fn new(
        sampling_rate: f64,
        window_s: f64,
        step_s: f64,
        context_s: f64,
        notch_hz: Option<f64>,
    ) -> PyResult<Self> {
        let mut fcfg = crate::ecg::EcgFilterConfig::default();
        if let Some(f) = notch_hz {
            fcfg = fcfg.with_notch(f, 30.0);
        }
        let cfg = crate::live::LiveConfig {
            window_s,
            step_s,
            context_s,
            ..crate::live::LiveConfig::default()
        };
        Ok(Self {
            fs: sampling_rate,
            filt: crate::ecg::EcgStreamFilter::new(sampling_rate, &fcfg).map_err(value_error)?,
            det: crate::stream::StreamDetector::new(
                sampling_rate,
                0,
                crate::stream::StreamConfig::default(),
            )
            .map_err(value_error)?,
            live: crate::live::LiveHrv::new(sampling_rate, cfg).map_err(value_error)?,
            peaks: crate::stream::StreamPeaks::default(),
        })
    }

    /// Feed raw ECG samples (any packet size).
    fn push(&mut self, py: Python<'_>, samples: PyReadonlyArray1<f64>) -> PyResult<Py<PyAny>> {
        let x = samples.as_array().to_vec();
        let clean = self.filt.process(&x);
        self.det
            .push(&clean, &mut self.peaks)
            .map_err(value_error)?;
        self.drain(py)
    }

    /// Samples were lost: the next pushed sample has absolute index `next_index`.
    fn gap(&mut self, py: Python<'_>, next_index: u64) -> PyResult<Py<PyAny>> {
        self.det
            .reset_at(next_index, &mut self.peaks)
            .map_err(value_error)?;
        self.filt.reset();
        let out = self.drain(py)?;
        self.live.reset();
        Ok(out)
    }

    /// End of the recording: emits the remaining peaks and windows.
    fn flush(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.det.flush(&mut self.peaks).map_err(value_error)?;
        self.drain(py)
    }

    /// Absolute index of the next sample.
    fn next_index(&self) -> u64 {
        self.det.next_index()
    }
}

/// Smoothness-priors detrending (Tarvainen 2002): returns `x − trend`. `lam` in (0, 1e6].
#[pyfunction]
#[pyo3(name = "smoothness_priors")]
fn py_smoothness_priors<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<f64>,
    lam: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_array().to_vec();
    let d = crate::smoothness_priors(&x, lam).map_err(value_error)?;
    Ok(d.to_pyarray(py))
}

// =============================================================================
// Exclusion mode, concordance, baseline statistics, motion context
// =============================================================================

fn masked_time_dict<'py>(
    py: Python<'py>,
    t: &crate::time_domain::MaskedTimeDomain,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    for (k, v) in [
        ("mean_nn", t.time.mean_nn),
        ("sdnn", t.time.sdnn),
        ("rmssd", t.time.rmssd),
        ("ln_rmssd", t.time.ln_rmssd),
        ("sdsd", t.time.sdsd),
        ("pnn50", t.time.pnn50),
        ("pnn20", t.time.pnn20),
        ("mean_hr", t.time.mean_hr),
    ] {
        d.set_item(k, v)?;
    }
    d.set_item("n_nn", t.n_nn)?;
    d.set_item("n_pairs", t.n_pairs)?;
    Ok(d)
}

/// Exclusion mode on R-peak positions (samples, sub-sample allowed): ectopic and suspect beats are
/// classified, never moved; the intervals around them are marked invalid. Returns `{"nn_ms",
/// "nn_valid", "time" (time domain from valid NN / adjacent valid pairs), "kept_count",
/// "kept_share", "artifact_ratio", "ectopy_ratio"}`. `alpha` is the Kubios threshold factor;
/// `physiological_rr_s=(lo, hi)` additionally splits at implausible intervals.
#[pyfunction]
#[pyo3(name = "exclusion", signature = (positions, sampling_rate, alpha=None, physiological_rr_s=None))]
fn py_exclusion(
    py: Python<'_>,
    positions: PyReadonlyArray1<f64>,
    sampling_rate: f64,
    alpha: Option<f64>,
    physiological_rr_s: Option<(f64, f64)>,
) -> PyResult<Py<PyAny>> {
    let pos = positions.as_array().to_vec();
    let mut params = crate::ExclusionParams::default();
    if let Some(a) = alpha {
        params.kubios.alpha = a;
    }
    params.physiological_rr_s = physiological_rr_s;
    let out = crate::classify_beats(&pos, sampling_rate, &params, None).map_err(value_error)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("nn_ms", out.nn_ms().to_pyarray(py))?;
    d.set_item("nn_valid", out.nn_valid.to_pyarray(py))?;
    d.set_item("time", masked_time_dict(py, &out.time_domain())?)?;
    d.set_item("kept_count", out.kept_count())?;
    d.set_item("kept_share", out.kept_share())?;
    d.set_item("artifact_ratio", out.artifact_ratio())?;
    d.set_item("ectopy_ratio", out.ectopy_ratio())?;
    Ok(d.into())
}

/// Kubios correction vs exclusion on the same R-peak positions: `{"metrics": {name: {"corrected",
/// "excluded", "rel_diff"}}, "max_rel_diff", "n_changed", "n_removed", "n_excluded_nn"}`.
#[pyfunction]
#[pyo3(name = "concordance")]
fn py_concordance(
    py: Python<'_>,
    positions: PyReadonlyArray1<f64>,
    sampling_rate: f64,
) -> PyResult<Py<PyAny>> {
    let pos = positions.as_array().to_vec();
    let c = crate::concordance(&pos, sampling_rate, &crate::ExclusionParams::default())
        .map_err(value_error)?;
    let d = pyo3::types::PyDict::new(py);
    let ms = pyo3::types::PyDict::new(py);
    for m in &c.metrics {
        let e = pyo3::types::PyDict::new(py);
        e.set_item("corrected", m.corrected)?;
        e.set_item("excluded", m.excluded)?;
        e.set_item("rel_diff", m.rel_diff)?;
        ms.set_item(m.name, e)?;
    }
    d.set_item("metrics", ms)?;
    d.set_item("max_rel_diff", c.max_rel_diff)?;
    d.set_item("n_changed", c.n_changed)?;
    d.set_item("n_removed", c.n_removed)?;
    d.set_item("n_excluded_nn", c.n_excluded_nn)?;
    Ok(d.into())
}

/// Robust z of `x` against `reference`: `(x − median) / (1.4826 · MAD)`.
#[pyfunction]
#[pyo3(name = "robust_z")]
fn py_robust_z(x: f64, reference: PyReadonlyArray1<f64>) -> f64 {
    let r = reference.as_array().to_vec();
    crate::baseline::robust_z(x, &r)
}

/// Rolling statistic over calendar days (`stat`: "mean", "median" or "cv"); `days` are integer day
/// indices, non-decreasing.
#[pyfunction]
#[pyo3(name = "rolling")]
fn py_rolling<'py>(
    py: Python<'py>,
    days: PyReadonlyArray1<i64>,
    values: PyReadonlyArray1<f64>,
    window_days: u32,
    min_periods: usize,
    stat: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let stat = match stat {
        "mean" => crate::baseline::Rolling::Mean,
        "median" => crate::baseline::Rolling::Median,
        "cv" => crate::baseline::Rolling::Cv,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown stat {other:?} (mean, median, cv)"
            )));
        }
    };
    let d = days.as_array().to_vec();
    let v = values.as_array().to_vec();
    let out =
        crate::baseline::rolling(&d, &v, window_days, min_periods, stat).map_err(value_error)?;
    Ok(out.to_pyarray(py))
}

/// Smallest worthwhile change of `reference`: `method="sd"` → k × SD, `method="percent"` → k % of
/// the mean. Returns `(swc, low, mean, high)` with the normal band `mean ± swc`.
#[pyfunction]
#[pyo3(name = "swc")]
fn py_swc(
    reference: PyReadonlyArray1<f64>,
    method: &str,
    k: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    let m = match method {
        "sd" => crate::baseline::Swc::SdFraction(k),
        "percent" => crate::baseline::Swc::FixedPercent(k),
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown method {other:?} (sd, percent)"
            )));
        }
    };
    let r = reference.as_array().to_vec();
    let (lo, mean, hi) = crate::baseline::normal_band(&r, m);
    Ok((crate::baseline::swc(&r, m), lo, mean, hi))
}

/// Exponentially weighted moving average, `lam` in (0, 1].
#[pyfunction]
#[pyo3(name = "ewma")]
fn py_ewma<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<f64>,
    lam: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v = x.as_array().to_vec();
    Ok(crate::baseline::ewma(&v, lam)
        .map_err(value_error)?
        .to_pyarray(py))
}

/// Two-sided CUSUM on standardised values: `{"upper", "lower", "alarms": [(index, "up"|"down")]}`.
#[pyfunction]
#[pyo3(name = "cusum")]
fn py_cusum(py: Python<'_>, z: PyReadonlyArray1<f64>, k: f64, h: f64) -> PyResult<Py<PyAny>> {
    let v = z.as_array().to_vec();
    let c = crate::baseline::cusum(&v, k, h).map_err(value_error)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("upper", c.upper.to_pyarray(py))?;
    d.set_item("lower", c.lower.to_pyarray(py))?;
    let alarms: Vec<(usize, &str)> = c
        .alarms
        .iter()
        .map(|(i, dir)| {
            (
                *i,
                match dir {
                    crate::baseline::Direction::Up => "up",
                    crate::baseline::Direction::Down => "down",
                },
            )
        })
        .collect();
    d.set_item("alarms", alarms)?;
    Ok(d.into())
}

/// Accelerometer context of a window: `xyz` is an (n, 3) array in g; `reference` an optional gravity
/// vector recorded in a known posture. Returns magnitude statistics, ENMO, activity class
/// ("rest" / "light" / "active" / "unknown"), gravity direction, tilt and posture change.
#[pyfunction]
#[pyo3(name = "motion_context", signature = (xyz, reference=None))]
fn py_motion_context(
    py: Python<'_>,
    xyz: PyReadonlyArray2<f64>,
    reference: Option<[f64; 3]>,
) -> PyResult<Py<PyAny>> {
    let a = xyz.as_array();
    if a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "xyz must have shape (n, 3)",
        ));
    }
    let rows: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let m = crate::motion_context(&rows, reference, &crate::MotionConfig::default());
    let d = pyo3::types::PyDict::new(py);
    d.set_item("n_samples", m.n_samples)?;
    d.set_item("magnitude_mean_g", m.magnitude_mean_g)?;
    d.set_item("magnitude_sd_g", m.magnitude_sd_g)?;
    d.set_item("enmo_mean_g", m.enmo_mean_g)?;
    d.set_item(
        "activity",
        match m.activity {
            crate::Activity::Rest => "rest",
            crate::Activity::Light => "light",
            crate::Activity::Active => "active",
            crate::Activity::Unknown => "unknown",
        },
    )?;
    d.set_item("gravity", m.gravity.to_vec())?;
    d.set_item("tilt_deg", m.tilt_deg)?;
    d.set_item("posture_shift_deg", m.posture_shift_deg)?;
    d.set_item("posture_change", m.posture_change)?;
    Ok(d.into())
}

// =============================================================================
// Module Definition
// =============================================================================

/// fast_hrv_rs - Fast HRV analysis in Rust (`import fast_hrv_rs`)
/// Python module `fast_hrv_rs` (the pure-Python package of this repository is `fast_hrv`; the
/// binding keeps its own name so both can be installed together). Must match `module-name` in
/// `pyproject.toml`, otherwise the wheel installs but `import` fails (`PyInit_*` not found).
#[pymodule]
fn fast_hrv_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // ECG functions
    m.add_function(wrap_pyfunction!(py_ecg_clean, m)?)?;
    m.add_function(wrap_pyfunction!(py_find_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(py_fix_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_quality, m)?)?;
    m.add_function(wrap_pyfunction!(py_process_ecg, m)?)?;

    // HRV functions
    m.add_function(wrap_pyfunction!(py_rmssd, m)?)?;
    m.add_function(wrap_pyfunction!(py_sdnn, m)?)?;
    m.add_function(wrap_pyfunction!(py_mean, m)?)?;
    m.add_function(wrap_pyfunction!(py_std, m)?)?;
    m.add_function(wrap_pyfunction!(py_pnn50, m)?)?;
    m.add_function(wrap_pyfunction!(py_pnn20, m)?)?;
    m.add_function(wrap_pyfunction!(py_apen, m)?)?;
    m.add_function(wrap_pyfunction!(py_sampen, m)?)?;
    m.add_function(wrap_pyfunction!(py_dfa_alpha1, m)?)?;
    m.add_function(wrap_pyfunction!(py_poincare_sd1, m)?)?;
    m.add_function(wrap_pyfunction!(py_poincare_sd2, m)?)?;
    m.add_function(wrap_pyfunction!(py_poincare_csi, m)?)?;
    m.add_function(wrap_pyfunction!(py_hrv_metrics, m)?)?;

    // Full metric set, presets, window report, detrending
    m.add_function(wrap_pyfunction!(py_hrv, m)?)?;
    m.add_function(wrap_pyfunction!(py_metric_catalogue, m)?)?;
    m.add_function(wrap_pyfunction!(py_hrv_with_preset, m)?)?;
    m.add_function(wrap_pyfunction!(py_window_report, m)?)?;
    m.add_function(wrap_pyfunction!(py_smoothness_priors, m)?)?;
    m.add_class::<PyLiveEcg>()?;
    m.add_function(wrap_pyfunction!(py_exclusion, m)?)?;
    m.add_function(wrap_pyfunction!(py_concordance, m)?)?;
    m.add_function(wrap_pyfunction!(py_robust_z, m)?)?;
    m.add_function(wrap_pyfunction!(py_rolling, m)?)?;
    m.add_function(wrap_pyfunction!(py_swc, m)?)?;
    m.add_function(wrap_pyfunction!(py_ewma, m)?)?;
    m.add_function(wrap_pyfunction!(py_cusum, m)?)?;
    m.add_function(wrap_pyfunction!(py_motion_context, m)?)?;

    Ok(())
}
