//! Aggregating short windows into a longer block.
//!
//! Ambulatory recordings rarely give a clean 5 min stretch, but they give many clean 60 s windows.
//! The guideline approach (Quigley et al. 2024) is to combine several short epochs instead of
//! forcing one long one. Averaging three 10 s RMSSD values already agrees with 5 min RMSSD at
//! r = 0.94 (Munoz et al. 2015). [`aggregate_windows`] combines per-window values of one metric (for
//! example lnRMSSD of each valid 60 s window inside a 5–15 min block) into one value. It uses a
//! coverage-weighted median, which is robust to the occasional bad window. Only windows that passed
//! the caller's quality checks should be given, e.g. those with a `Valid` verdict in
//! [`crate::window_report::window_report`].

/// Result of [`aggregate_windows`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Aggregate {
    /// Coverage-weighted median of the used windows; `NaN` if the requirements are not met.
    pub value: f64,
    /// Windows used (finite value and coverage ≥ the minimum).
    pub n_used: usize,
    /// Sum of the coverages of the used windows (e.g. seconds of valid data, or fractions).
    pub total_coverage: f64,
}

/// Coverage-weighted median of `values` (one per window). `coverage[i]` is the amount of valid data
/// in window i (seconds or a 0–1 fraction; the same unit for all), used as its weight. Windows with a
/// non-finite value or coverage below `min_coverage` are left out. The value is `NaN` when fewer than
/// `min_windows` windows remain. Ties at exactly half the total weight average the two middle values,
/// so equal weights give the ordinary median.
pub fn aggregate_windows(
    values: &[f64],
    coverage: &[f64],
    min_coverage: f64,
    min_windows: usize,
) -> Aggregate {
    let mut used: Vec<(f64, f64)> = values
        .iter()
        .zip(coverage)
        .filter(|(v, c)| v.is_finite() && c.is_finite() && **c > 0.0 && **c >= min_coverage)
        .map(|(v, c)| (*v, *c))
        .collect();
    let total: f64 = used.iter().map(|u| u.1).sum();
    let n_used = used.len();
    if n_used == 0 || n_used < min_windows.max(1) || values.len() != coverage.len() {
        return Aggregate {
            value: f64::NAN,
            n_used,
            total_coverage: total,
        };
    }
    used.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = total / 2.0;
    let mut acc = 0.0;
    let mut value = used[n_used - 1].0;
    for (i, (v, w)) in used.iter().enumerate() {
        acc += w;
        // relative tolerance so that sums of equal weights hit "exactly half"
        if (acc - half).abs() <= 1e-12 * total && i + 1 < n_used {
            value = 0.5 * (v + used[i + 1].0);
            break;
        }
        if acc > half {
            value = *v;
            break;
        }
    }
    Aggregate {
        value,
        n_used,
        total_coverage: total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_weights_give_the_median() {
        let a = aggregate_windows(&[3.0, 1.0, 2.0], &[60.0; 3], 0.0, 1);
        assert_eq!((a.value, a.n_used, a.total_coverage), (2.0, 3, 180.0));
        let b = aggregate_windows(&[4.0, 1.0, 3.0, 2.0], &[1.0; 4], 0.0, 1);
        assert_eq!(b.value, 2.5);
    }

    #[test]
    fn weights_filters_and_minimum() {
        // the 30 s window weighs half as much; the 10 s one is below the minimum coverage
        let a = aggregate_windows(&[1.0, 2.0, 10.0, 3.0], &[60.0, 60.0, 10.0, 30.0], 20.0, 2);
        assert_eq!(a.n_used, 3);
        assert_eq!(a.total_coverage, 150.0);
        // sorted 1 (60), 2 (60), 3 (30): cumulative 60, 120 > 75 → 2
        assert_eq!(a.value, 2.0);
        let b = aggregate_windows(&[1.0, f64::NAN, 5.0], &[60.0; 3], 0.0, 3);
        assert!(b.value.is_nan() && b.n_used == 2);
        // one heavy outlier window cannot move the result past the majority
        let c = aggregate_windows(&[3.0, 3.1, 2.9, 40.0], &[60.0; 4], 0.0, 1);
        assert!((c.value - 3.05).abs() < 1e-12);
        assert!(
            aggregate_windows(&[1.0], &[1.0, 2.0], 0.0, 1)
                .value
                .is_nan()
        );
    }
}
