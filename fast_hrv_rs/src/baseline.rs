//! Personal-baseline statistics: the building blocks of a per-person "normal range", without the
//! policy.
//!
//! Practice (sport science, wearables): a daily value such as lnRMSSD from a short morning or
//! shift-start recording is smoothed with a rolling mean over the last days and compared with the
//! person's own normal range, baseline mean ± the smallest worthwhile change (SWC). Typical numbers:
//! day-to-day CV of lnRMSSD ≈ 10–20 %; a 7-day mean needs at least 3 valid days a week (Plews,
//! doctoral thesis); SWC as 0.5 × or 1 × the CV (Buchheit 2014, who also notes there is no evidence
//! that any particular fraction marks a meaningful change). Rolling medians make robust alarm
//! baselines for resting heart rate (Alavi et al. 2022). EWMA and CUSUM are standard sequential
//! detectors; neither has been validated on daily HRV for stress or fatigue.
//!
//! So this module only computes. Every choice that is a policy (window length, minimum days, the SWC
//! method and its factor, the EWMA weight, the CUSUM slack and threshold) is a **required argument**
//! with no default; the application decides and records them.
//!
//! Days are integer calendar-day indices (e.g. days since an epoch, in the person's local time), so
//! a missing day is a gap, not a shorter window. Non-finite values are treated as missing.

use crate::error::HrvError;

/// Consistency constant that makes the MAD an estimate of the SD for normal data.
pub const MAD_TO_SD: f64 = 1.4826;

/// `ln(x)` per value; non-positive or non-finite values give `NaN` (missing).
pub fn ln_values(x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&v| {
            if v.is_finite() && v > 0.0 {
                v.ln()
            } else {
                f64::NAN
            }
        })
        .collect()
}

fn finite(x: &[f64]) -> Vec<f64> {
    x.iter().copied().filter(|v| v.is_finite()).collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Sample SD (n − 1); `NaN` below 2 values.
fn sd(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return f64::NAN;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Statistic of a rolling window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rolling {
    Mean,
    Median,
    /// Coefficient of variation SD / mean (sample SD), as a fraction.
    Cv,
}

/// Rolling statistic over calendar days, aligned with the input: for entry `i` the window holds the
/// finite values whose day `d` satisfies `days[i] − window_days < d ≤ days[i]` (the current day and
/// the `window_days − 1` days before it). Fewer than `min_periods` values (or fewer than 2 for
/// `Cv`) give `NaN`. `days` must be non-decreasing (several values on one day are allowed).
pub fn rolling(
    days: &[i64],
    values: &[f64],
    window_days: u32,
    min_periods: usize,
    stat: Rolling,
) -> Result<Vec<f64>, HrvError> {
    if days.len() != values.len() {
        return Err(HrvError::InvalidParameter("days"));
    }
    if window_days == 0 {
        return Err(HrvError::InvalidParameter("window_days"));
    }
    if let Some(i) = days.windows(2).position(|w| w[1] < w[0]) {
        return Err(HrvError::UnsortedPeaks { index: i + 1 });
    }
    let mut out = Vec::with_capacity(days.len());
    let mut lo = 0;
    // include every value up to the last one of the current day
    let mut hi = 0;
    for &d in days {
        while hi < days.len() && days[hi] <= d {
            hi += 1;
        }
        while days[lo] <= d.saturating_sub(window_days as i64) {
            lo += 1;
        }
        let mut w = finite(&values[lo..hi]);
        let need = match stat {
            Rolling::Cv => min_periods.max(2),
            _ => min_periods.max(1),
        };
        out.push(if w.len() < need {
            f64::NAN
        } else {
            match stat {
                Rolling::Mean => mean(&w),
                Rolling::Median => median(&mut w),
                Rolling::Cv => sd(&w) / mean(&w),
            }
        });
    }
    Ok(out)
}

/// Robust z of `x` against a reference set: `(x − median) / (1.4826 · MAD)`. `NaN` with fewer than
/// 3 finite reference values or a zero MAD.
pub fn robust_z(x: f64, reference: &[f64]) -> f64 {
    let mut r = finite(reference);
    if r.len() < 3 || !x.is_finite() {
        return f64::NAN;
    }
    let med = median(&mut r);
    let mut dev: Vec<f64> = r.iter().map(|v| (v - med).abs()).collect();
    let mad = median(&mut dev);
    if mad == 0.0 {
        return f64::NAN;
    }
    (x - med) / (MAD_TO_SD * mad)
}

/// How the smallest worthwhile change is derived from the reference values.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Swc {
    /// `k × SD` of the reference values. On lnRMSSD this is the usual "0.5 × CV" rule (Buchheit
    /// 2014; Plews): the SD of a log series is approximately the CV of the raw one, and k × CV × mean
    /// equals k × SD on any series.
    SdFraction(f64),
    /// A fixed percentage of the mean (e.g. 3 % for rMSSD in app data; Altini & Plews 2021).
    FixedPercent(f64),
}

/// Smallest worthwhile change in the units of the reference values. `NaN` with fewer than 2 finite
/// values or an invalid factor.
pub fn swc(reference: &[f64], method: Swc) -> f64 {
    let r = finite(reference);
    if r.len() < 2 {
        return f64::NAN;
    }
    let m = mean(&r);
    match method {
        Swc::SdFraction(k) if k.is_finite() && k > 0.0 => k * sd(&r),
        Swc::FixedPercent(p) if p.is_finite() && p > 0.0 => p / 100.0 * m,
        _ => f64::NAN,
    }
}

/// The normal range `mean ± swc` of the reference values: `(low, mean, high)`.
pub fn normal_band(reference: &[f64], method: Swc) -> (f64, f64, f64) {
    let r = finite(reference);
    if r.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let m = mean(&r);
    let s = swc(&r, method);
    (m - s, m, m + s)
}

/// Typical error of measurement from paired test–retest values: `SD(retest − test) / √2`
/// (Hopkins 2000). Pairs with a missing value are skipped; `NaN` below 2 pairs.
pub fn typical_error(test: &[f64], retest: &[f64]) -> Result<f64, HrvError> {
    if test.len() != retest.len() {
        return Err(HrvError::InvalidParameter("retest"));
    }
    let d: Vec<f64> = test
        .iter()
        .zip(retest)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| b - a)
        .collect();
    Ok(sd(&d) / std::f64::consts::SQRT_2)
}

/// Exponentially weighted moving average `s_t = λ·x_t + (1 − λ)·s_{t−1}`, started at the first
/// finite value; a missing value keeps the previous level (output `NaN` until the first value).
/// `lambda` in (0, 1].
pub fn ewma(x: &[f64], lambda: f64) -> Result<Vec<f64>, HrvError> {
    if !(lambda.is_finite() && lambda > 0.0 && lambda <= 1.0) {
        return Err(HrvError::InvalidParameter("lambda"));
    }
    let mut s = f64::NAN;
    Ok(x.iter()
        .map(|&v| {
            if v.is_finite() {
                s = if s.is_finite() {
                    lambda * v + (1.0 - lambda) * s
                } else {
                    v
                };
            }
            s
        })
        .collect())
}

/// Direction of a CUSUM alarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum Direction {
    Up,
    Down,
}

/// Result of [`cusum`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Cusum {
    /// Upper and lower cumulative sums after each value (the lower one is ≤ 0).
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
    /// Index and direction of every alarm; the sum that crossed `h` restarts at 0.
    pub alarms: Vec<(usize, Direction)>,
}

/// Two-sided tabular CUSUM on standardised values (e.g. robust z against the baseline):
/// `U_t = max(0, U_{t−1} + z_t − k)`, `L_t = min(0, L_{t−1} + z_t + k)`, alarm when `U_t > h` or
/// `L_t < −h`. Missing values leave the sums unchanged. `k ≥ 0` (slack) and `h > 0` (threshold) are
/// required; common textbook values are k = 0.5, h = 4–5 for unit-variance input, not validated for
/// HRV.
pub fn cusum(z: &[f64], k: f64, h: f64) -> Result<Cusum, HrvError> {
    if !(k.is_finite() && k >= 0.0) {
        return Err(HrvError::InvalidParameter("k"));
    }
    if !(h.is_finite() && h > 0.0) {
        return Err(HrvError::InvalidParameter("h"));
    }
    let (mut u, mut l) = (0.0f64, 0.0f64);
    let mut out = Cusum {
        upper: Vec::with_capacity(z.len()),
        lower: Vec::with_capacity(z.len()),
        alarms: Vec::new(),
    };
    for (i, &v) in z.iter().enumerate() {
        if v.is_finite() {
            u = (u + v - k).max(0.0);
            l = (l + v + k).min(0.0);
            if u > h {
                out.alarms.push((i, Direction::Up));
                u = 0.0;
            }
            if l < -h {
                out.alarms.push((i, Direction::Down));
                l = 0.0;
            }
        }
        out.upper.push(u);
        out.lower.push(l);
    }
    Ok(out)
}

/// Mean of the finite values of `later` minus that of `earlier`: reactivity with (task, baseline),
/// recovery with (after, task). `NaN` if either side has no finite value.
pub fn mean_difference(later: &[f64], earlier: &[f64]) -> f64 {
    let (a, b) = (finite(later), finite(earlier));
    if a.is_empty() || b.is_empty() {
        return f64::NAN;
    }
    mean(&a) - mean(&b)
}

/// Whether a baseline has enough valid days.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case", tag = "status"))]
pub enum BaselineStatus {
    /// Fewer than `need` distinct days with a finite value in the window.
    Building {
        have: usize,
        need: usize,
    },
    Ready {
        days: usize,
    },
}

/// Distinct days with a finite value in `(last_day − window_days, last_day]`, compared with
/// `min_days`. `days` and `values` as in [`rolling`].
pub fn baseline_status(
    days: &[i64],
    values: &[f64],
    last_day: i64,
    window_days: u32,
    min_days: usize,
) -> Result<BaselineStatus, HrvError> {
    if days.len() != values.len() {
        return Err(HrvError::InvalidParameter("days"));
    }
    let mut seen: Vec<i64> = days
        .iter()
        .zip(values)
        .filter(|(d, v)| {
            v.is_finite() && **d <= last_day && **d > last_day.saturating_sub(window_days as i64)
        })
        .map(|(d, _)| *d)
        .collect();
    seen.sort_unstable();
    seen.dedup();
    Ok(if seen.len() >= min_days {
        BaselineStatus::Ready { days: seen.len() }
    } else {
        BaselineStatus::Building {
            have: seen.len(),
            need: min_days,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn rolling_uses_calendar_days_not_samples() {
        // days 0,1,2,5,6 (3 and 4 missing); 3-day window
        let days = [0, 1, 2, 5, 6];
        let v = [1.0, 2.0, 3.0, 10.0, 20.0];
        let m = rolling(&days, &v, 3, 1, Rolling::Mean).unwrap();
        assert!(close(m[2], 2.0)); // days 0..2
        assert!(close(m[3], 10.0)); // only day 5 (days 3, 4 missing)
        assert!(close(m[4], 15.0)); // days 5, 6
        let m2 = rolling(&days, &v, 3, 2, Rolling::Mean).unwrap();
        assert!(m2[0].is_nan() && m2[3].is_nan() && close(m2[4], 15.0));
        let med = rolling(
            &days,
            &[1.0, 9.0, 2.0, f64::NAN, 4.0],
            7,
            1,
            Rolling::Median,
        )
        .unwrap();
        assert!(close(med[2], 2.0) && close(med[3], 2.0) && close(med[4], 3.0));
        let cv = rolling(&[0, 1], &[2.0, 4.0], 7, 1, Rolling::Cv).unwrap();
        assert!(cv[0].is_nan() && close(cv[1], 2f64.sqrt() / 3.0));
        assert!(rolling(&[1, 0], &[1.0, 1.0], 3, 1, Rolling::Mean).is_err());
    }

    #[test]
    fn same_day_values_share_the_window() {
        let m = rolling(&[0, 0, 1], &[1.0, 3.0, 5.0], 1, 1, Rolling::Mean).unwrap();
        assert!(close(m[0], 2.0) && close(m[1], 2.0) && close(m[2], 5.0));
    }

    #[test]
    fn robust_z_swc_band_and_typical_error() {
        let r = [1.0, 2.0, 3.0, 4.0, 100.0]; // median 3, MAD 1
        assert!(close(robust_z(5.0, &r), 2.0 / MAD_TO_SD));
        assert!(robust_z(1.0, &[2.0, 2.0, 2.0]).is_nan());
        let r = [4.0, 4.2, 3.8, 4.1, 3.9];
        let s = sd(&r);
        assert!(close(swc(&r, Swc::SdFraction(0.5)), 0.5 * s));
        assert!(close(swc(&r, Swc::FixedPercent(3.0)), 0.12));
        assert!(swc(&r, Swc::SdFraction(-1.0)).is_nan());
        let (lo, m, hi) = normal_band(&r, Swc::FixedPercent(3.0));
        assert!(close(m, 4.0) && close(lo, 3.88) && close(hi, 4.12));
        // retest − test = [1, −1, 1, −1] → SD = √(4/3), TE = √(2/3)
        let te = typical_error(&[1.0, 2.0, 3.0, 4.0], &[2.0, 1.0, 4.0, 3.0]).unwrap();
        assert!(close(te, (2.0f64 / 3.0).sqrt()));
    }

    #[test]
    fn ewma_and_cusum() {
        let e = ewma(&[f64::NAN, 2.0, 4.0, f64::NAN, 0.0], 0.5).unwrap();
        assert!(e[0].is_nan());
        assert!(close(e[1], 2.0) && close(e[2], 3.0) && close(e[3], 3.0) && close(e[4], 1.5));
        assert!(ewma(&[1.0], 0.0).is_err());
        // a sustained shift of −1.5 SD trips the lower sum after 3 values with k 0.5, h 2.5
        let z = [0.0, 0.2, -0.1, -1.5, -1.5, -1.5, 0.0];
        let c = cusum(&z, 0.5, 2.5).unwrap();
        assert_eq!(c.alarms, vec![(5, Direction::Down)]);
        assert!(close(c.lower[4], -2.0));
        assert!(close(c.lower[5], 0.0)); // restarted after the alarm
        assert!(cusum(&z, 0.5, 0.0).is_err());
    }

    #[test]
    fn status_and_differences() {
        let days = [0, 1, 1, 3, 9];
        let v = [1.0, 1.0, 1.0, f64::NAN, 1.0];
        assert_eq!(
            baseline_status(&days, &v, 6, 7, 3).unwrap(),
            BaselineStatus::Building { have: 2, need: 3 }
        );
        assert_eq!(
            baseline_status(&days, &v, 9, 10, 3).unwrap(),
            BaselineStatus::Ready { days: 3 }
        );
        assert!(close(mean_difference(&[3.0, 5.0], &[1.0, f64::NAN]), 3.0));
        assert!(mean_difference(&[], &[1.0]).is_nan());
        assert!(ln_values(&[0.0, -1.0, f64::NAN])[0].is_nan());
        assert!(close(ln_values(&[std::f64::consts::E])[0], 1.0));
    }
}
