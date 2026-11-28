//! Python bindings using PyO3.
//!
//! Build with: `maturin develop --release --features python`, then `import fast_hrv`.
//! The module name equals the `[lib] name` in Cargo.toml (`fast_hrv`), so the shared library
//! exports `PyInit_fast_hrv` as Python expects. (Before 0.2.0 the module was declared as
//! `fast_hrv_rs`, which did not match the library file name and failed to import.)
//!
//! Arrays may be non-contiguous (they are copied); negative peak indices raise `ValueError`.

// `useless_conversion` / `type_complexity` are triggered by PyO3 0.22 macro expansion.
#![allow(clippy::useless_conversion, clippy::type_complexity)]

use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::prelude::*;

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
    cleaned.to_pyarray_bound(py)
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
    peaks_i64.to_pyarray_bound(py)
}

/// Fix peak artifacts using Kubios method
#[pyfunction]
#[pyo3(name = "fix_peaks")]
fn py_fix_peaks<'py>(
    py: Python<'py>,
    peaks: PyReadonlyArray1<'py, i64>,
    sampling_rate: u32,
) -> PyResult<(Bound<'py, PyArray1<i64>>, PyObject)> {
    let peaks: Vec<usize> = to_indices(&peaks)?;
    let (fixed, artifacts) = fix_peaks_default(&peaks, sampling_rate);

    let fixed_i64: Vec<i64> = fixed.into_iter().map(|x| x as i64).collect();

    // Create artifacts dict
    let artifacts_dict = pyo3::types::PyDict::new_bound(py);
    artifacts_dict.set_item("ectopic", artifacts.ectopic)?;
    artifacts_dict.set_item("missed", artifacts.missed)?;
    artifacts_dict.set_item("extra", artifacts.extra)?;
    artifacts_dict.set_item("longshort", artifacts.longshort)?;

    Ok((fixed_i64.to_pyarray_bound(py), artifacts_dict.into()))
}

/// Compute ECG signal quality
#[pyfunction]
#[pyo3(name = "compute_quality")]
fn py_compute_quality<'py>(
    py: Python<'py>,
    ecg_cleaned: PyReadonlyArray1<'py, f64>,
    rpeaks: PyReadonlyArray1<'py, i64>,
    sampling_rate: u32,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let ecg_cleaned = &ecg_cleaned.as_array().to_vec();
    let rpeaks: Vec<usize> = to_indices(&rpeaks)?;

    let (quality, quality_per_beat) = compute_quality(ecg_cleaned, &rpeaks, sampling_rate);

    Ok((
        quality.to_pyarray_bound(py),
        quality_per_beat.to_pyarray_bound(py),
    ))
}

/// Full ECG processing pipeline
#[pyfunction]
#[pyo3(name = "process_ecg", signature = (signal, sampling_rate, correct_artifacts = true))]
fn py_process_ecg<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    sampling_rate: u32,
    correct_artifacts: bool,
) -> PyResult<PyObject> {
    let signal = &signal.as_array().to_vec();
    let result = process_ecg(signal, sampling_rate, correct_artifacts);

    let dict = pyo3::types::PyDict::new_bound(py);

    // ECG cleaned signal
    dict.set_item("ecg_cleaned", result.ecg_cleaned.to_pyarray_bound(py))?;

    // Quality
    dict.set_item("quality", result.quality.to_pyarray_bound(py))?;

    // R-peaks
    let rpeaks_i64: Vec<i64> = result.rpeaks.into_iter().map(|x| x as i64).collect();
    dict.set_item("rpeaks", rpeaks_i64.to_pyarray_bound(py))?;

    // Stats
    let stats_dict = pyo3::types::PyDict::new_bound(py);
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
fn py_hrv_metrics(py: Python<'_>, rr: PyReadonlyArray1<f64>) -> PyResult<PyObject> {
    let rr = &rr.as_array().to_vec();

    let dict = pyo3::types::PyDict::new_bound(py);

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
    let d = pyo3::types::PyDict::new_bound(py);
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
fn py_hrv(py: Python<'_>, rr: PyReadonlyArray1<f64>) -> PyResult<PyObject> {
    let rr = rr.as_array().to_vec();
    Ok(report_dict(py, &crate::hrv(&rr))?.into())
}

/// Names of the metric catalogue, with `(min_s, recommended_s)` window lengths: a dict
/// `{name: {"domain", "unit", "min_s", "recommended_s", "strict_min_s", "max_artifact_ratio"}}`.
#[pyfunction]
#[pyo3(name = "metric_catalogue")]
fn py_metric_catalogue(py: Python<'_>) -> PyResult<PyObject> {
    let out = pyo3::types::PyDict::new_bound(py);
    for m in crate::METRICS {
        let d = pyo3::types::PyDict::new_bound(py);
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
) -> PyResult<(PyObject, PyObject)> {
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
    let prov = pyo3::types::PyDict::new_bound(py);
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
) -> PyResult<PyObject> {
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
    let out = pyo3::types::PyDict::new_bound(py);
    out.set_item("duration_s", w.context.duration_s)?;
    out.set_item("n_beats", w.context.n_beats)?;
    out.set_item("n_corrected", w.context.n_corrected)?;
    out.set_item("longest_corrected_run", w.context.longest_corrected_run)?;
    out.set_item("artifact_ratio", w.artifact_ratio)?;
    let ms = pyo3::types::PyDict::new_bound(py);
    for m in &w.metrics {
        let d = pyo3::types::PyDict::new_bound(py);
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
    fn drain(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        let mut windows = Vec::new();
        self.live
            .push(&self.peaks.primary, &mut windows)
            .map_err(value_error)?;
        let positions: Vec<f64> = self.peaks.primary.iter().map(|p| p.position).collect();
        // delivered peaks are dropped, so memory stays bounded
        self.peaks.primary.clear();
        self.peaks.secondary.clear();
        let out = pyo3::types::PyDict::new_bound(py);
        out.set_item("peaks", positions.to_pyarray_bound(py))?;
        let list = pyo3::types::PyList::empty_bound(py);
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
    fn push(&mut self, py: Python<'_>, samples: PyReadonlyArray1<f64>) -> PyResult<PyObject> {
        let x = samples.as_array().to_vec();
        let clean = self.filt.process(&x);
        self.det
            .push(&clean, &mut self.peaks)
            .map_err(value_error)?;
        self.drain(py)
    }

    /// Samples were lost: the next pushed sample has absolute index `next_index`.
    fn gap(&mut self, py: Python<'_>, next_index: u64) -> PyResult<PyObject> {
        self.det
            .reset_at(next_index, &mut self.peaks)
            .map_err(value_error)?;
        self.filt.reset();
        let out = self.drain(py)?;
        self.live.reset();
        Ok(out)
    }

    /// End of the recording: emits the remaining peaks and windows.
    fn flush(&mut self, py: Python<'_>) -> PyResult<PyObject> {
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
    Ok(d.to_pyarray_bound(py))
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

    Ok(())
}
