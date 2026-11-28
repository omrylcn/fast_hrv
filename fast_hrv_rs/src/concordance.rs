//! Does the artifact handling change the result? The same beats analysed two ways.
//!
//! Correction (Kubios: moved or inserted beats, interpolated intervals) and exclusion (flagged beats
//! left in place, the intervals around them dropped) are both defensible, and on clean windows they
//! agree. Where they disagree, the window's value depends on a processing choice rather than on the
//! heart. Reporting that sensitivity is recommended by the 2024 SPR guideline (Quigley et al. 2024);
//! even 0.1 % uncorrected artifacts bias RMSSD (Choi & Shin 2018). [`concordance`] runs both on the
//! same positions and returns the relative difference per time-domain metric, so an application can
//! flag (or drop) windows where the choice matters, e.g. `max_rel_diff > 0.05`.

use crate::error::HrvError;
use crate::exclusion::{ExclusionParams, classify_beats};
use crate::peaks::fix_positions_with;
use crate::report::rri_from_positions;
use crate::time_domain::{TimeDomain, time_domain};

/// One metric under both treatments.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MetricConcordance {
    pub name: &'static str,
    /// Kubios-corrected intervals.
    pub corrected: f64,
    /// Exclusion mode (distribution metrics on valid NN, pair metrics on adjacent valid pairs).
    pub excluded: f64,
    /// `(excluded − corrected) / corrected`; NaN if either is NaN or `corrected` is 0.
    pub rel_diff: f64,
}

/// Result of [`concordance`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Concordance {
    /// MeanNN, SDNN, RMSSD, SDSD, pNN50, MeanHR.
    pub metrics: Vec<MetricConcordance>,
    /// Beats the correction moved or inserted, and input beats it removed.
    pub n_changed: usize,
    pub n_removed: usize,
    /// NN intervals the exclusion mode dropped.
    pub n_excluded_nn: usize,
    /// Largest |rel_diff| over the metrics (NaN only if every metric is NaN).
    pub max_rel_diff: f64,
}

impl Concordance {
    pub fn get(&self, name: &str) -> Option<&MetricConcordance> {
        self.metrics.iter().find(|m| m.name == name)
    }
}

fn pick(t: &TimeDomain) -> [(&'static str, f64); 6] {
    [
        ("mean_nn", t.mean_nn),
        ("sdnn", t.sdnn),
        ("rmssd", t.rmssd),
        ("sdsd", t.sdsd),
        ("pnn50", t.pnn50),
        ("mean_hr", t.mean_hr),
    ]
}

/// Kubios correction (`params.kubios`) and the exclusion mode (`params`) on the same beat
/// `positions` (samples, sorted, one gap-free segment), compared metric by metric.
pub fn concordance(
    positions: &[f64],
    sampling_rate: f64,
    params: &ExclusionParams,
) -> Result<Concordance, HrvError> {
    let fixed = fix_positions_with(positions, sampling_rate, &params.kubios)?;
    let corrected = time_domain(&rri_from_positions(&fixed.positions, sampling_rate));
    let excl = classify_beats(positions, sampling_rate, params, None)?;
    let excluded = excl.time_domain().time;
    let metrics: Vec<MetricConcordance> = pick(&corrected)
        .iter()
        .zip(pick(&excluded).iter())
        .map(|(&(name, c), &(_, e))| MetricConcordance {
            name,
            corrected: c,
            excluded: e,
            rel_diff: if c.is_finite() && e.is_finite() && c != 0.0 {
                (e - c) / c
            } else {
                f64::NAN
            },
        })
        .collect();
    let max_rel_diff = metrics
        .iter()
        .map(|m| m.rel_diff.abs())
        .filter(|v| v.is_finite())
        .fold(f64::NAN, f64::max);
    Ok(Concordance {
        metrics,
        n_changed: fixed.changed_count(),
        n_removed: fixed.corrections.removed,
        n_excluded_nn: excl.nn_valid.iter().filter(|v| !**v).count(),
        max_rel_diff,
    })
}
