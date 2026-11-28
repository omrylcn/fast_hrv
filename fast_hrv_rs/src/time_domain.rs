//! Time-domain HRV metrics (Task Force 1996 definitions; NeuroKit2 names).
//!
//! Input: NN (RR) intervals in milliseconds. Single pass without copies (one sorted copy).

use crate::hrv::{compute_pnn20, compute_pnn50, compute_rmssd, compute_sdsd, mean, std_ddof};

/// All time-domain metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeDomain {
    /// Ortalama NN (ms)
    pub mean_nn: f64,
    /// Standard deviation of NN (ms)
    pub sdnn: f64,
    /// Root mean square of successive differences (ms)
    pub rmssd: f64,
    /// ln(RMSSD) (RMSSD in ms); the usual scale for statistics and baselines
    pub ln_rmssd: f64,
    /// Standard deviation of successive differences (ms)
    pub sdsd: f64,
    /// Share (%) of successive differences with |difference| > 50 ms
    pub pnn50: f64,
    /// Share (%) of successive differences with |difference| > 20 ms
    pub pnn20: f64,
    /// Medyan NN (ms)
    pub median_nn: f64,
    /// Scaled median absolute deviation (ms; 1.4826 × MAD, equals SDNN for normal data)
    pub mad_nn: f64,
    /// Interquartile range (ms)
    pub iqr_nn: f64,
    /// Smallest and largest NN (ms)
    pub min_nn: f64,
    pub max_nn: f64,
    /// Coefficients of variation: SDNN / MeanNN, RMSSD / MeanNN
    pub cvnn: f64,
    pub cvsd: f64,
    /// Mean and standard deviation of the heart rate (beats/min)
    pub mean_hr: f64,
    pub sd_hr: f64,
    /// HRV triangular index (number of NN / histogram peak, bin width 1/128 s)
    pub hti: f64,
    /// Triangular interpolation of the NN histogram: base width (ms)
    pub tinn: f64,
    /// SDNN / RMSSD (Sollers 2007; NeuroKit2 `HRV_SDRMSSD`)
    pub sdrmssd: f64,
    /// 20th and 80th percentile of the NN intervals (ms; NeuroKit2 `HRV_Prc20NN` / `HRV_Prc80NN`)
    pub prc20_nn: f64,
    pub prc80_nn: f64,
    /// Baevsky stress index `SI = AMo / (2 · Mo · MxDMn)` (Baevsky & Chernikova 2017; Kubios
    /// definitions): Mo = median NN (s), AMo = share of the intervals in the tallest 50 ms bin of the
    /// NN histogram (%, bins on a grid starting at 0), MxDMn = max − min NN (s). Unit %/s², usually
    /// quoted without a unit. Very sensitive to artifacts (MxDMn) and to slow heart-rate drift.
    /// Recommended window ≥ 5 min of clean NN. A geometric HRV metric, not a stress diagnosis.
    pub stress_index: f64,
    /// `√SI`, the form Kubios HRV reports (closer to a normal distribution). Kubios also removes the
    /// very-low-frequency trend (smoothness priors) before computing it; this crate does not, so values
    /// match Kubios only on stationary windows.
    pub stress_index_sqrt: f64,
    /// MadNN / MedianNN (NeuroKit2 `HRV_MCVNN`), a robust coefficient of variation.
    pub mcvnn: f64,
    /// SDANN over 1, 2 and 5 min segments: SD (n − 1) of the segment mean NN (NeuroKit2
    /// `HRV_SDANN1/2/5`, same segmentation). NaN with fewer than 3 segments (records < 2.5 segments).
    /// Task Force 1996 defines SDANN on 24 h with 5 min segments; on short records it is a
    /// within-recording trend measure, not the Holter index.
    pub sdann1: f64,
    pub sdann2: f64,
    pub sdann5: f64,
    /// SDNNI over 1, 2 and 5 min segments: mean of the per-segment SDNN (NeuroKit2 `HRV_SDNNI1/2/5`).
    pub sdnni1: f64,
    pub sdnni2: f64,
    pub sdnni5: f64,
}

/// Percentile with linear interpolation (as NumPy `percentile`). `sorted` must be ascending.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

const HIST_BIN_MS: f64 = 1000.0 / 128.0; // 7.8125 ms (Task Force standard)

/// Largest number of histogram bins for TINN (2048 × 7.8125 ms = 16 s of RR range). A wider spread (e.g.
/// a gap entered as one RR) gives TINN = NaN and keeps the O(B²) cost bounded.
pub const MAX_TINN_BINS: usize = 2048;

/// NN histogram on a fixed grid starting at 0 (the same bins as NeuroKit2 `np.arange(0, max + bin,
/// bin)`). Only the occupied range `[k_min, k_last]` is kept: `(k_min, counts)`. `None` (nothing
/// allocated) if more than `max_bins` bins would be needed.
fn histogram(sorted: &[f64], max_bins: usize) -> Option<(usize, Vec<usize>)> {
    let max = sorted[sorted.len() - 1];
    // numpy arange length: ceil((max + bin) / bin) edges → edges − 1 bins; the last bin is closed on the right
    let n_edges = ((max + HIST_BIN_MS) / HIST_BIN_MS).ceil() as usize;
    let k_last = n_edges.saturating_sub(2);
    let bin = |x: f64| ((x / HIST_BIN_MS).floor() as usize).min(k_last);
    let k_min = bin(sorted[0]);
    let width = k_last - k_min + 1;
    if width > max_bins {
        return None;
    }
    let mut h = vec![0usize; width];
    for &x in sorted {
        h[bin(x) - k_min] += 1;
    }
    Some((k_min, h))
}

/// Count of the tallest bin (HTI denominator) without allocating a histogram (run lengths in the sorted series).
fn histogram_peak(sorted: &[f64]) -> usize {
    let max = sorted[sorted.len() - 1];
    let n_edges = ((max + HIST_BIN_MS) / HIST_BIN_MS).ceil() as usize;
    let k_last = n_edges.saturating_sub(2);
    let bin = |x: f64| ((x / HIST_BIN_MS).floor() as usize).min(k_last);
    let (mut best, mut run, mut cur) = (0usize, 0usize, usize::MAX);
    for &x in sorted {
        let k = bin(x);
        if k == cur {
            run += 1;
        } else {
            cur = k;
            run = 1;
        }
        best = best.max(run);
    }
    best
}

/// TINN: base (M − N) of the triangle fitted to both sides of the histogram peak with the least squared error.
///
/// The error separates as `E(N, M) = A(N) + B(M)` (the left edge depends only on N, the right only on M),
/// so both edges are searched separately: O(B²) instead of the full O(B³) search, same result. The peak
/// is the first bin of maximal height (as NeuroKit's `argmax`).
fn tinn(hist: &[usize]) -> f64 {
    let len = hist.len();
    if len < 3 {
        return f64::NAN;
    }
    let peak_h = *hist.iter().max().unwrap();
    let peak = hist.iter().position(|&v| v == peak_h).unwrap();
    if peak == 0 || peak + 1 >= len {
        return f64::NAN;
    }
    let h = peak_h as f64;
    let sq = |v: usize| (v as f64) * (v as f64);
    // Sol: A(n) = Σ_{i<=n} v² + Σ_{n<i<=peak} (v_i − h (i−n)/(peak−n))²
    let mut best_n = (f64::INFINITY, 0usize);
    let mut below = 0.0;
    for n in 0..peak {
        below += sq(hist[n]);
        let mut err = below;
        for (i, &v) in hist.iter().enumerate().take(peak + 1).skip(n + 1) {
            let q = h * (i - n) as f64 / (peak - n) as f64;
            err += (v as f64 - q).powi(2);
        }
        if err < best_n.0 {
            best_n = (err, n);
        }
    }
    // right: B(m) = Σ_{peak<i<m} (v_i − h (m−i)/(m−peak))² + Σ_{i>=m} v²
    let mut best_m = (f64::INFINITY, 0usize);
    let mut above: f64 = hist[peak + 1..].iter().map(|&v| sq(v)).sum();
    for m in (peak + 1)..len {
        let mut err = above;
        for (i, &v) in hist.iter().enumerate().take(m).skip(peak + 1) {
            let q = h * (m - i) as f64 / (m - peak) as f64;
            err += (v as f64 - q).powi(2);
        }
        if err < best_m.0 {
            best_m = (err, m);
        }
        above -= sq(hist[m]);
    }
    (best_m.1 - best_n.1) as f64 * HIST_BIN_MS
}

/// All time-domain metrics. Needs at least 3 intervals; with fewer, or with a NaN / infinite value, every
/// field is NaN (no panic).
///
/// HTI and TINN use the 7.8125 ms grid starting at 0 (the same bins as NeuroKit2). TINN is NaN if the
/// spread exceeds [`MAX_TINN_BINS`] bins.
pub fn time_domain(rri: &[f64]) -> TimeDomain {
    let nan = f64::NAN;
    if rri.len() < 3 || rri.iter().any(|x| !x.is_finite()) {
        return TimeDomain {
            mean_nn: nan,
            sdnn: nan,
            rmssd: nan,
            ln_rmssd: nan,
            sdsd: nan,
            pnn50: nan,
            pnn20: nan,
            median_nn: nan,
            mad_nn: nan,
            iqr_nn: nan,
            min_nn: nan,
            max_nn: nan,
            cvnn: nan,
            cvsd: nan,
            mean_hr: nan,
            sd_hr: nan,
            hti: nan,
            tinn: nan,
            sdrmssd: nan,
            prc20_nn: nan,
            prc80_nn: nan,
            stress_index: nan,
            stress_index_sqrt: nan,
            mcvnn: nan,
            sdann1: nan,
            sdann2: nan,
            sdann5: nan,
            sdnni1: nan,
            sdnni2: nan,
            sdnni5: nan,
        };
    }
    let mut sorted = rri.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean_nn = mean(rri);
    let sdnn = std_ddof(rri, 1);
    let rmssd = compute_rmssd(rri);
    let median_nn = percentile_sorted(&sorted, 50.0);
    let mut abs_dev: Vec<f64> = rri.iter().map(|x| (x - median_nn).abs()).collect();
    abs_dev.sort_by(f64::total_cmp);
    let hr: Vec<f64> = rri.iter().map(|x| 60_000.0 / x).collect();
    let (min_nn, max_nn) = (sorted[0], sorted[sorted.len() - 1]);
    let peak = histogram_peak(&sorted) as f64;
    let tinn_ms = histogram(&sorted, MAX_TINN_BINS).map_or(nan, |(_, h)| tinn(&h));
    let si = stress_index(&sorted);
    let mad_nn = 1.4826 * percentile_sorted(&abs_dev, 50.0);
    let (sdann1, sdnni1) = sdann_sdnni(rri, 1.0);
    let (sdann2, sdnni2) = sdann_sdnni(rri, 2.0);
    let (sdann5, sdnni5) = sdann_sdnni(rri, 5.0);

    TimeDomain {
        mean_nn,
        sdnn,
        rmssd,
        ln_rmssd: if rmssd > 0.0 { rmssd.ln() } else { nan },
        sdsd: compute_sdsd(rri),
        pnn50: compute_pnn50(rri),
        pnn20: compute_pnn20(rri),
        median_nn,
        mad_nn,
        iqr_nn: percentile_sorted(&sorted, 75.0) - percentile_sorted(&sorted, 25.0),
        min_nn,
        max_nn,
        cvnn: sdnn / mean_nn,
        cvsd: rmssd / mean_nn,
        mean_hr: mean(&hr),
        sd_hr: std_ddof(&hr, 1),
        hti: rri.len() as f64 / peak,
        tinn: tinn_ms,
        sdrmssd: sdnn / rmssd,
        prc20_nn: percentile_sorted(&sorted, 20.0),
        prc80_nn: percentile_sorted(&sorted, 80.0),
        stress_index: si,
        stress_index_sqrt: si.sqrt(),
        mcvnn: mad_nn / median_nn,
        sdann1,
        sdann2,
        sdann5,
        sdnni1,
        sdnni2,
        sdnni5,
    }
}

/// Sample SD (n − 1) of the finite values; NaN below 2.
fn nan_sd(v: &[f64]) -> f64 {
    let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if f.len() < 2 {
        return f64::NAN;
    }
    let m = f.iter().sum::<f64>() / f.len() as f64;
    (f.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (f.len() - 1) as f64).sqrt()
}

/// SDANN and SDNNI with NeuroKit2's segmentation: segment `i` covers the intervals whose cumulative
/// time (ms, ending at that interval) lies in `[i·w, (i+1)·w)`; the number of segments is the total
/// time divided by `w`, rounded half to even (`np.round`); fewer than 3 gives NaN.
fn sdann_sdnni(rri: &[f64], window_min: f64) -> (f64, f64) {
    let w = window_min * 60_000.0;
    let mut cum = Vec::with_capacity(rri.len());
    let mut acc = 0.0;
    for &r in rri {
        acc += r;
        cum.push(acc);
    }
    let n_seg = (acc / w).round_ties_even();
    if n_seg.is_nan() || n_seg < 3.0 {
        return (f64::NAN, f64::NAN);
    }
    let (mut means, mut sds) = (Vec::new(), Vec::new());
    for i in 0..n_seg as usize {
        let start = i as f64 * w;
        let first = cum.iter().position(|&c| c >= start);
        let last = cum.iter().rposition(|&c| c < start + w);
        let seg: &[f64] = match (first, last) {
            (Some(a), Some(b)) if a <= b => &rri[a..=b],
            _ => &[],
        };
        means.push(if seg.is_empty() {
            f64::NAN
        } else {
            seg.iter().sum::<f64>() / seg.len() as f64
        });
        sds.push(nan_sd(seg));
    }
    let finite_sds: Vec<f64> = sds.iter().copied().filter(|x| x.is_finite()).collect();
    let sdnni = if finite_sds.is_empty() {
        f64::NAN
    } else {
        finite_sds.iter().sum::<f64>() / finite_sds.len() as f64
    };
    (nan_sd(&means), sdnni)
}

// =============================================================================
// Heart-rate dependence helpers
// =============================================================================
//
// HRV values depend on the mean heart rate partly for mathematical reasons: the same variability of
// the sinus node gives larger RR fluctuations at slower rates. Comparisons across different heart
// rates (rest vs work, morning vs evening) should report the uncorrected and a corrected value side
// by side (de Geus et al. 2019). Dividing by a power of the mean RR improved test–retest reliability
// in Gąsior et al. 2016, but the exponent depends on the metric and the population, so it is a
// required argument here, never a constant. CVSD (RMSSD / MeanNN) and CVNN (SDNN / MeanNN) are the
// k = 1 case, de Geus' "coefficient of variation" form.

/// `value / (mean_nn_ms / 1000)^k`: an HRV value normalised by the mean RR (in s) to the power `k`
/// (Gąsior et al. 2016; k is metric- and population-specific). NaN for non-positive or non-finite
/// inputs.
pub fn hr_normalised(value: f64, mean_nn_ms: f64, k: f64) -> f64 {
    if !(value.is_finite() && mean_nn_ms.is_finite() && mean_nn_ms > 0.0 && k.is_finite()) {
        return f64::NAN;
    }
    value / (mean_nn_ms / 1000.0).powf(k)
}

/// lnRMSSD / MeanNN (ln(ms) per ms) of the intervals: a falling ratio at a low heart rate is used as a
/// sign of parasympathetic saturation, where lnRMSSD stops rising with MeanNN (Plews et al. 2012).
/// NaN below 3 intervals.
pub fn ln_rmssd_to_mean_nn(rri: &[f64]) -> f64 {
    let t = time_domain(rri);
    t.ln_rmssd / t.mean_nn
}

/// Duration-weighted mean heart period `Σ RR² / Σ RR` (ms): the RR interval in effect at a random point
/// in time, rather than the mean over beats (long intervals weigh more). NaN for an empty or invalid
/// series.
pub fn duration_weighted_mean_nn(rri: &[f64]) -> f64 {
    if rri.is_empty() || rri.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return f64::NAN;
    }
    rri.iter().map(|r| r * r).sum::<f64>() / rri.iter().sum::<f64>()
}

#[cfg(test)]
mod hr_dependence_tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(hr_normalised(40.0, 800.0, 1.0), 50.0);
        assert!((hr_normalised(40.0, 1000.0, 2.7) - 40.0).abs() < 1e-12);
        assert!(hr_normalised(40.0, 0.0, 1.0).is_nan());
        // 3 × 600 ms and 1 × 1200 ms: beat mean 750, time-weighted (3·360000 + 1440000) / 3000 = 840
        assert!((duration_weighted_mean_nn(&[600.0, 600.0, 600.0, 1200.0]) - 840.0).abs() < 1e-9);
        let rri = [800.0, 820.0, 790.0, 810.0, 805.0];
        let t = time_domain(&rri);
        assert!((ln_rmssd_to_mean_nn(&rri) - t.rmssd.ln() / t.mean_nn).abs() < 1e-15);
        // CVSD is the k = 1 form of RMSSD
        assert!((hr_normalised(t.rmssd, t.mean_nn, 1.0) / 1000.0 - t.cvsd).abs() < 1e-15);
    }
}

/// Bin width of the Baevsky stress index histogram (ms).
pub const STRESS_INDEX_BIN_MS: f64 = 50.0;

/// Baevsky stress index of sorted NN intervals (ms); NaN if the spread is zero.
fn stress_index(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    let mo_s = percentile_sorted(sorted, 50.0) / 1000.0;
    let mxdmn_s = (sorted[n - 1] - sorted[0]) / 1000.0;
    if !(mxdmn_s > 0.0 && mo_s > 0.0) {
        return f64::NAN;
    }
    let (mut best, mut run, mut cur) = (0usize, 0usize, i64::MIN);
    for &x in sorted {
        let k = (x / STRESS_INDEX_BIN_MS).floor() as i64;
        if k == cur {
            run += 1;
        } else {
            cur = k;
            run = 1;
        }
        best = best.max(run);
    }
    let amo_pct = best as f64 / n as f64 * 100.0;
    amo_pct / (2.0 * mo_s * mxdmn_s)
}

// =============================================================================
// MASKED (EXCLUSION) TIME DOMAIN
// =============================================================================

/// Fewest successive differences for the pair-based masked metrics (RMSSD, SDSD, pNNx); fewer give
/// `NaN`. Two, as [`time_domain`] (≥ 3 intervals = ≥ 2 differences) and as SDSD needs.
pub const MIN_MASKED_PAIRS: usize = 2;

/// Result of [`time_domain_masked`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaskedTimeDomain {
    /// Metrics: distribution metrics on the valid NN, pair metrics on the valid adjacent pairs.
    pub time: TimeDomain,
    /// Valid NN intervals used.
    pub n_nn: usize,
    /// Successive differences used (pairs of adjacent valid NN).
    pub n_pairs: usize,
}

/// `true` where NN interval `k` is used: `valid[k]` and finite.
fn used(nn_ms: &[f64], valid: &[bool], k: usize) -> bool {
    valid.get(k).copied().unwrap_or(false) && nn_ms[k].is_finite()
}

/// Successive differences `nn[k+1] − nn[k]` (ms) over the pairs of **adjacent** NN intervals that
/// are both valid (and finite). No difference spans an excluded interval, a `NaN` entry or a gap
/// marker.
pub fn masked_differences(nn_ms: &[f64], valid: &[bool]) -> Vec<f64> {
    (0..nn_ms.len().saturating_sub(1))
        .filter(|&k| used(nn_ms, valid, k) && used(nn_ms, valid, k + 1))
        .map(|k| nn_ms[k + 1] - nn_ms[k])
        .collect()
}

/// RMSSD (ms) from the valid adjacent pairs only ([`masked_differences`]); `None` with fewer than
/// [`MIN_MASKED_PAIRS`] pairs.
pub fn rmssd_masked(nn_ms: &[f64], valid: &[bool]) -> Option<f64> {
    let d = masked_differences(nn_ms, valid);
    (d.len() >= MIN_MASKED_PAIRS).then(|| rmssd_of_differences(&d))
}

fn rmssd_of_differences(d: &[f64]) -> f64 {
    // same operations and order as `compute_rmssd`
    let sum_sq: f64 = d.iter().map(|x| x.powi(2)).sum();
    (sum_sq / d.len() as f64).sqrt()
}

/// Time-domain metrics with an NN validity mask (exclusion mode, [`crate::exclusion`]).
///
/// `nn_ms[k]` is used if `valid[k]` is `true` and the value is finite (a missing `valid` entry counts
/// as invalid; a `NaN` entry can mark a gap between segments, see [`crate::exclusion::concat_nn`]).
///
/// - **Pair metrics** RMSSD, SDSD, pNN50, pNN20 (and CVSD = RMSSD / MeanNN) use only the successive
///   differences of **adjacent** intervals that are both used: an excluded interval or a gap breaks
///   the series and no difference spans it. Fewer than [`MIN_MASKED_PAIRS`] differences → `NaN`.
/// - **Distribution metrics** (MeanNN, SDNN, median, MAD, IQR, min, max, CVNN, heart rate, HTI,
///   TINN) are [`time_domain`] of the used intervals (≥ 3, else `NaN`).
///
/// With every interval valid and finite the result equals [`time_domain`] bit for bit.
pub fn time_domain_masked(nn_ms: &[f64], valid: &[bool]) -> MaskedTimeDomain {
    let kept: Vec<f64> = (0..nn_ms.len())
        .filter(|&k| used(nn_ms, valid, k))
        .map(|k| nn_ms[k])
        .collect();
    let d = masked_differences(nn_ms, valid);
    let mut time = time_domain(&kept);
    if d.len() >= MIN_MASKED_PAIRS {
        let n = d.len() as f64;
        time.rmssd = rmssd_of_differences(&d);
        time.sdsd = std_ddof(&d, 1);
        time.pnn50 = (d.iter().filter(|x| x.abs() > 50.0).count() as f64 / n) * 100.0;
        time.pnn20 = (d.iter().filter(|x| x.abs() > 20.0).count() as f64 / n) * 100.0;
        time.cvsd = time.rmssd / time.mean_nn;
        time.ln_rmssd = if time.rmssd > 0.0 {
            time.rmssd.ln()
        } else {
            f64::NAN
        };
        time.sdrmssd = time.sdnn / time.rmssd;
    } else {
        time.rmssd = f64::NAN;
        time.ln_rmssd = f64::NAN;
        time.sdrmssd = f64::NAN;
        time.sdsd = f64::NAN;
        time.pnn50 = f64::NAN;
        time.pnn20 = f64::NAN;
        time.cvsd = f64::NAN;
    }
    MaskedTimeDomain {
        time,
        n_nn: kept.len(),
        n_pairs: d.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const RRI: [f64; 10] = [
        800.0, 850.0, 790.0, 820.0, 880.0, 750.0, 810.0, 860.0, 800.0, 830.0,
    ];

    #[test]
    fn basic_statistics() {
        let t = time_domain(&RRI);
        assert_relative_eq!(t.mean_nn, 819.0, epsilon = 1e-10);
        assert_relative_eq!(t.median_nn, 815.0, epsilon = 1e-10);
        assert_relative_eq!(t.min_nn, 750.0);
        assert_relative_eq!(t.max_nn, 880.0);
        // NumPy: np.percentile(RRI, 75) - np.percentile(RRI, 25) = 845 - 800
        assert_relative_eq!(t.iqr_nn, 45.0, epsilon = 1e-10);
        assert_relative_eq!(t.cvnn, t.sdnn / t.mean_nn, epsilon = 1e-12);
        assert_relative_eq!(t.cvsd, t.rmssd / t.mean_nn, epsilon = 1e-12);
        // MAD: |x - 815| = [65,25,15,15,5,5,15,35,45,65] → medyan 20 → ×1.4826
        assert_relative_eq!(t.mad_nn, 1.4826 * 20.0, epsilon = 1e-10);
    }

    #[test]
    fn heart_rate_from_rri() {
        let t = time_domain(&[1000.0, 1000.0, 1000.0, 500.0]);
        assert_relative_eq!(t.mean_hr, (60.0 * 3.0 + 120.0) / 4.0, epsilon = 1e-10);
    }

    #[test]
    fn percentile_like_numpy() {
        let s = [1.0, 2.0, 3.0, 4.0];
        assert_relative_eq!(percentile_sorted(&s, 25.0), 1.75);
        assert_relative_eq!(percentile_sorted(&s, 50.0), 2.5);
    }

    #[test]
    fn too_short_is_nan() {
        assert!(time_domain(&[800.0, 810.0]).sdnn.is_nan());
    }

    #[test]
    fn triangular_index_and_tinn_positive() {
        let t = time_domain(&RRI);
        assert!(t.hti > 0.0 && t.hti <= RRI.len() as f64);
        assert!(t.tinn >= 0.0);
    }

    /// The former full O(B³) search; the separated O(B²) version must give the same result.
    fn tinn_brute(hist: &[usize]) -> f64 {
        let peak_h = *hist.iter().max().unwrap();
        let peak = hist.iter().position(|&v| v == peak_h).unwrap();
        let h = peak_h as f64;
        let mut best = (f64::INFINITY, 0usize, 0usize);
        for n in 0..peak {
            for m in (peak + 1)..hist.len() {
                let mut err = 0.0;
                for (i, &v) in hist.iter().enumerate() {
                    let q = if i <= n || i >= m {
                        0.0
                    } else if i <= peak {
                        h * (i - n) as f64 / (peak - n) as f64
                    } else {
                        h * (m - i) as f64 / (m - peak) as f64
                    };
                    err += (v as f64 - q).powi(2);
                }
                if err < best.0 - 1e-9 {
                    best = (err, n, m);
                }
            }
        }
        (best.2 - best.1) as f64 * HIST_BIN_MS
    }

    #[test]
    fn tinn_separable_equals_brute_force() {
        let mut state = 12345u64;
        for _ in 0..200 {
            let len = 3 + (state % 30) as usize;
            let hist: Vec<usize> = (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) % 20) as usize
                })
                .collect();
            let peak = hist
                .iter()
                .position(|&v| v == *hist.iter().max().unwrap())
                .unwrap();
            if peak == 0 || peak + 1 >= len {
                continue;
            }
            assert_eq!(tinn(&hist), tinn_brute(&hist), "{hist:?}");
        }
    }

    #[test]
    fn nan_input_gives_nan_not_panic() {
        let mut v = RRI.to_vec();
        v[3] = f64::NAN;
        let t = time_domain(&v);
        assert!(t.sdnn.is_nan() && t.tinn.is_nan() && t.hti.is_nan());
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn masked_all_valid_equals_time_domain() {
        let v: Vec<f64> = (0..300)
            .map(|i| 800.0 + (i as f64 * 0.37).sin() * 40.0 + (i % 7) as f64 * 3.0)
            .collect();
        for rri in [&RRI[..], &v[..]] {
            let t = time_domain(rri);
            let m = time_domain_masked(rri, &vec![true; rri.len()]);
            assert_eq!((m.n_nn, m.n_pairs), (rri.len(), rri.len() - 1));
            let (a, b) = (m.time, t);
            for (x, y) in [
                (a.mean_nn, b.mean_nn),
                (a.sdnn, b.sdnn),
                (a.rmssd, b.rmssd),
                (a.sdsd, b.sdsd),
                (a.pnn50, b.pnn50),
                (a.pnn20, b.pnn20),
                (a.median_nn, b.median_nn),
                (a.mad_nn, b.mad_nn),
                (a.iqr_nn, b.iqr_nn),
                (a.cvnn, b.cvnn),
                (a.cvsd, b.cvsd),
                (a.mean_hr, b.mean_hr),
                (a.sd_hr, b.sd_hr),
                (a.hti, b.hti),
                (a.tinn, b.tinn),
            ] {
                assert!(same(x, y), "{x} vs {y}");
            }
            assert_eq!(rmssd_masked(rri, &vec![true; rri.len()]), Some(b.rmssd));
        }
    }

    #[test]
    fn masked_pairs_do_not_span_excluded_intervals() {
        let nn = [800.0, 900.0, 600.0, 1000.0, 810.0, 820.0, 790.0];
        let valid = [true, true, false, false, true, true, true];
        assert_eq!(masked_differences(&nn, &valid), vec![100.0, 10.0, -30.0]);
        let m = time_domain_masked(&nn, &valid);
        assert_eq!((m.n_nn, m.n_pairs), (5, 3));
        let want = ((100.0f64.powi(2) + 10.0f64.powi(2) + 30.0f64.powi(2)) / 3.0).sqrt();
        assert_relative_eq!(m.time.rmssd, want, epsilon = 1e-12);
        assert_relative_eq!(m.time.pnn50, 100.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(
            m.time.mean_nn,
            (800.0 + 900.0 + 810.0 + 820.0 + 790.0) / 5.0
        );
        // a NaN entry (gap marker) breaks the series like an invalid one
        let nn2 = [800.0, 900.0, f64::NAN, 1000.0, 810.0, 820.0, 790.0];
        let m2 = time_domain_masked(&nn2, &[true; 7]);
        assert_eq!(m2.n_pairs, 4);
        // shorter mask: missing entries are invalid
        assert_eq!(masked_differences(&nn, &[true, true]), vec![100.0]);
    }

    #[test]
    fn masked_too_few_pairs_is_nan() {
        let nn = [800.0, 810.0, 790.0, 805.0, 800.0];
        // valid NN 0, 2, 4: three intervals but no adjacent pair
        let valid = [true, false, true, false, true];
        let m = time_domain_masked(&nn, &valid);
        assert_eq!((m.n_nn, m.n_pairs), (3, 0));
        assert!(m.time.rmssd.is_nan() && m.time.sdsd.is_nan() && m.time.pnn50.is_nan());
        assert!(m.time.cvsd.is_nan());
        assert!(m.time.mean_nn.is_finite() && m.time.sdnn.is_finite());
        assert_eq!(rmssd_masked(&nn, &valid), None);
        // one pair only
        assert_eq!(rmssd_masked(&nn, &[true, true, false, false, false]), None);
        assert!(time_domain_masked(&[], &[]).time.rmssd.is_nan());
    }

    #[test]
    fn huge_rr_is_bounded() {
        // a single 69 s RR (a gap) makes TINN NaN without blowing up the run time
        let mut v: Vec<f64> = (0..400).map(|i| 800.0 + (i as f64).sin() * 30.0).collect();
        v[100] = 69_000.0;
        let t0 = std::time::Instant::now();
        let t = time_domain(&v);
        assert!(t.tinn.is_nan());
        assert!(t.hti.is_finite());
        assert!(t0.elapsed().as_millis() < 500);
    }
}
