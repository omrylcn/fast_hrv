//! Every HRV metric in one call: time domain, frequency domain, nonlinear, asymmetry, fragmentation.
//!
//! ```
//! let rri = vec![812.0, 790.5, 845.0, 801.2, 830.0, 815.5, 798.0, 822.3, 808.8, 840.1, 795.0, 818.0];
//! let r = fast_hrv::hrv(&rri);
//! assert!(r.time.rmssd > 0.0);
//! ```

use crate::{
    error::HrvError,
    frequency::{FrequencyDomain, frequency_domain},
    hrv::{compute_apen, compute_asymmetry, compute_dfa, compute_poincare, compute_sampen},
    time_domain::{TimeDomain, time_domain},
};

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NonLinear {
    /// Poincaré: short- and long-term variability (ms) and their ratio
    pub sd1: f64,
    pub sd2: f64,
    pub sd1_sd2: f64,
    /// Cardiac sympathetic and vagal indices (Toichi): CSI = SD2 / SD1, CVI = log10(SD1 · SD2 · 16)
    pub csi: f64,
    pub cvi: f64,
    /// Modified CSI (Jeppesen 2014): `(4·SD2)² / (4·SD1)`
    pub csi_modified: f64,
    /// Area of the Poincaré ellipse `π · SD1 · SD2` (ms²)
    pub s: f64,
    /// Sample and approximate entropy (m = 2, r = 0.2 × SDNN)
    pub sampen: f64,
    pub apen: f64,
    /// DFA short-term (4–16 beats) and long-term (16–64 beats) scaling exponents
    pub dfa_alpha1: f64,
    pub dfa_alpha2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Asymmetry {
    /// Guzik and Porta indices (%)
    pub gi: f64,
    pub pi: f64,
    /// Deceleration / acceleration contributions
    pub sd1d: f64,
    pub sd1a: f64,
    pub c1d: f64,
    pub c1a: f64,
    /// Slope and area indices (Yan 2017; %), see [`crate::hrv::AsymmetryResult`].
    pub slope_index: f64,
    pub area_index: f64,
    /// SD2 and SDNN split into decelerations / accelerations and their shares (Piskorski & Guzik 2011).
    pub sd2d: f64,
    pub sd2a: f64,
    pub c2d: f64,
    pub c2a: f64,
    pub sdnnd: f64,
    pub sdnna: f64,
    pub cd: f64,
    pub ca: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HrvReport {
    /// Number of intervals used
    pub n: usize,
    pub time: TimeDomain,
    pub frequency: FrequencyDomain,
    pub nonlinear: NonLinear,
    pub asymmetry: Asymmetry,
    /// Heart rate fragmentation (Costa 2017; NeuroKit2 definitions).
    pub fragmentation: crate::fragmentation::Fragmentation,
}

impl HrvReport {
    /// A metric by its name in [`crate::METRICS`] (`"rmssd"`, `"lf_hf"`, …); `None` if unknown.
    pub fn value(&self, name: &str) -> Option<f64> {
        let (t, f, n, a, g) = (
            &self.time,
            &self.frequency,
            &self.nonlinear,
            &self.asymmetry,
            &self.fragmentation,
        );
        Some(match name {
            "mean_nn" => t.mean_nn,
            "mean_hr" => t.mean_hr,
            "sd_hr" => t.sd_hr,
            "rmssd" => t.rmssd,
            "ln_rmssd" => t.ln_rmssd,
            "sdsd" => t.sdsd,
            "cvsd" => t.cvsd,
            "sdnn" => t.sdnn,
            "cvnn" => t.cvnn,
            "pnn50" => t.pnn50,
            "pnn20" => t.pnn20,
            "median_nn" => t.median_nn,
            "mad_nn" => t.mad_nn,
            "iqr_nn" => t.iqr_nn,
            "min_nn" => t.min_nn,
            "max_nn" => t.max_nn,
            "sdrmssd" => t.sdrmssd,
            "prc20_nn" => t.prc20_nn,
            "prc80_nn" => t.prc80_nn,
            "stress_index" => t.stress_index,
            "stress_index_sqrt" => t.stress_index_sqrt,
            "mcvnn" => t.mcvnn,
            "sdann1" => t.sdann1,
            "sdann2" => t.sdann2,
            "sdann5" => t.sdann5,
            "sdnni1" => t.sdnni1,
            "sdnni2" => t.sdnni2,
            "sdnni5" => t.sdnni5,
            "hti" => t.hti,
            "tinn" => t.tinn,
            "vlf" => f.vlf,
            "lf" => f.lf,
            "hf" => f.hf,
            "vhf" => f.vhf,
            "total_power" => f.total_power,
            "lf_hf" => f.lf_hf,
            "lnhf" => f.lnhf,
            "lfnu" => f.lfnu,
            "hfnu" => f.hfnu,
            "lf_peak" => f.lf_peak,
            "hf_peak" => f.hf_peak,
            "sd1" => n.sd1,
            "sd2" => n.sd2,
            "sd1_sd2" => n.sd1_sd2,
            "csi" => n.csi,
            "cvi" => n.cvi,
            "csi_modified" => n.csi_modified,
            "s" => n.s,
            "sampen" => n.sampen,
            "apen" => n.apen,
            "dfa_alpha1" => n.dfa_alpha1,
            "dfa_alpha2" => n.dfa_alpha2,
            "gi" => a.gi,
            "pi" => a.pi,
            "sd1d" => a.sd1d,
            "sd1a" => a.sd1a,
            "c1d" => a.c1d,
            "c1a" => a.c1a,
            "slope_index" => a.slope_index,
            "area_index" => a.area_index,
            "sd2d" => a.sd2d,
            "sd2a" => a.sd2a,
            "c2d" => a.c2d,
            "c2a" => a.c2a,
            "sdnnd" => a.sdnnd,
            "sdnna" => a.sdnna,
            "cd" => a.cd,
            "ca" => a.ca,
            "pip" => g.pip,
            "ials" => g.ials,
            "pss" => g.pss,
            "pas" => g.pas,
            _ => return None,
        })
    }
}

/// Every metric from NN intervals (ms). Metrics that cannot be computed on a short record are NaN:
/// time domain ≥ 3 intervals; frequency domain per band HF ≥ 60 s, LF ≥ 120 s, VLF ≥ 300 s (sum of RR);
/// entropy / DFA ≥ 16 intervals.
///
/// A NaN or infinite interval makes every metric NaN (no panic).
pub fn hrv(rri: &[f64]) -> HrvReport {
    let nan = f64::NAN;
    if rri.iter().any(|x| !x.is_finite()) {
        return HrvReport::nan(rri.len());
    }
    let (poincare, asym) = if rri.len() >= 3 {
        (Some(compute_poincare(rri)), Some(compute_asymmetry(rri)))
    } else {
        (None, None)
    };
    let (sampen, apen, dfa) = if rri.len() >= 16 {
        (
            compute_sampen(rri, 2, None),
            compute_apen(rri, 2, None),
            Some(compute_dfa(rri, (4, 16), (16, Some(64)))),
        )
    } else {
        (nan, nan, None)
    };
    HrvReport {
        n: rri.len(),
        time: time_domain(rri),
        frequency: frequency_domain(rri),
        nonlinear: NonLinear {
            sd1: poincare.as_ref().map_or(nan, |p| p.sd1),
            sd2: poincare.as_ref().map_or(nan, |p| p.sd2),
            sd1_sd2: poincare.as_ref().map_or(nan, |p| p.sd1 / p.sd2),
            csi: poincare.as_ref().map_or(nan, |p| p.csi),
            cvi: poincare.as_ref().map_or(nan, |p| p.cvi),
            csi_modified: poincare
                .as_ref()
                .map_or(nan, |p| (4.0 * p.sd2).powi(2) / (4.0 * p.sd1)),
            s: poincare
                .as_ref()
                .map_or(nan, |p| std::f64::consts::PI * p.sd1 * p.sd2),
            sampen,
            apen,
            dfa_alpha1: dfa.as_ref().map_or(nan, |d| d.alpha1),
            dfa_alpha2: dfa.as_ref().map_or(nan, |d| d.alpha2),
        },
        asymmetry: Asymmetry {
            gi: asym.as_ref().map_or(nan, |a| a.gi),
            pi: asym.as_ref().map_or(nan, |a| a.pi),
            sd1d: asym.as_ref().map_or(nan, |a| a.sd1d),
            sd1a: asym.as_ref().map_or(nan, |a| a.sd1a),
            c1d: asym.as_ref().map_or(nan, |a| a.c1d),
            c1a: asym.as_ref().map_or(nan, |a| a.c1a),
            slope_index: asym.as_ref().map_or(nan, |a| a.slope_index),
            area_index: asym.as_ref().map_or(nan, |a| a.area_index),
            sd2d: asym.as_ref().map_or(nan, |a| a.sd2d),
            sd2a: asym.as_ref().map_or(nan, |a| a.sd2a),
            c2d: asym.as_ref().map_or(nan, |a| a.c2d),
            c2a: asym.as_ref().map_or(nan, |a| a.c2a),
            sdnnd: asym.as_ref().map_or(nan, |a| a.sdnnd),
            sdnna: asym.as_ref().map_or(nan, |a| a.sdnna),
            cd: asym.as_ref().map_or(nan, |a| a.cd),
            ca: asym.as_ref().map_or(nan, |a| a.ca),
        },
        fragmentation: crate::fragmentation::fragmentation(rri),
    }
}

/// NN intervals (ms) from R-peak sample indices and the sampling rate.
///
/// No panic: an unsorted or repeated pair of peaks (interval ≤ 0) or `sampling_rate == 0` gives NaN for
/// that interval. For validation with an error use [`try_rri_from_peaks`]; for records with gaps
/// [`crate::gaps::rri_with_gaps`].
pub fn rri_from_peaks(peaks: &[usize], sampling_rate: u32) -> Vec<f64> {
    peaks
        .windows(2)
        .map(|w| {
            if w[1] > w[0] && sampling_rate > 0 {
                (w[1] - w[0]) as f64 * 1000.0 / sampling_rate as f64
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// [`rri_from_peaks`] with validation: peaks must be strictly increasing and `sampling_rate > 0`.
pub fn try_rri_from_peaks(peaks: &[usize], sampling_rate: u32) -> Result<Vec<f64>, HrvError> {
    if sampling_rate == 0 {
        return Err(HrvError::InvalidSamplingRate(0.0));
    }
    if let Some(i) = peaks.windows(2).position(|w| w[1] <= w[0]) {
        return Err(HrvError::UnsortedPeaks { index: i + 1 });
    }
    Ok(rri_from_peaks(peaks, sampling_rate))
}

/// NN intervals (ms) from sub-sample R-peak positions (in samples, e.g.
/// [`crate::detect::RefinedPeaks::positions`]) and the sampling rate.
///
/// Same conventions as [`rri_from_peaks`]: a non-increasing pair, a non-finite position or an invalid
/// `sampling_rate` gives `NaN` for that interval (no panic).
pub fn rri_from_positions(positions: &[f64], sampling_rate: f64) -> Vec<f64> {
    let ok_fs = sampling_rate.is_finite() && sampling_rate > 0.0;
    positions
        .windows(2)
        .map(|w| {
            if ok_fs && w[0].is_finite() && w[1].is_finite() && w[1] > w[0] {
                (w[1] - w[0]) * 1000.0 / sampling_rate
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// NN intervals (ms) from R-peak times in seconds (e.g. [`crate::detect::RefinedPeaks::times_s`]).
/// A non-increasing or non-finite pair gives `NaN` for that interval.
pub fn rri_from_times(times_s: &[f64]) -> Vec<f64> {
    rri_from_positions(times_s, 1.0)
}

/// [`rri_from_times`] with validation: times must be finite and strictly increasing.
pub fn try_rri_from_times(times_s: &[f64]) -> Result<Vec<f64>, HrvError> {
    if times_s.iter().any(|t| !t.is_finite()) {
        return Err(HrvError::NonFinite);
    }
    if let Some(i) = times_s.windows(2).position(|w| w[1] <= w[0]) {
        return Err(HrvError::UnsortedPeaks { index: i + 1 });
    }
    Ok(rri_from_times(times_s))
}

impl HrvReport {
    /// Report with every metric NaN.
    pub fn nan(n: usize) -> Self {
        let nan = f64::NAN;
        let mut r = hrv(&[]);
        r.n = n;
        r.nonlinear = NonLinear {
            sd1: nan,
            sd2: nan,
            sd1_sd2: nan,
            csi: nan,
            cvi: nan,
            csi_modified: nan,
            s: nan,
            sampen: nan,
            apen: nan,
            dfa_alpha1: nan,
            dfa_alpha2: nan,
        };
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_counts_and_short_records() {
        let r = hrv(&[800.0, 810.0]);
        assert_eq!(r.n, 2);
        assert!(r.time.sdnn.is_nan());
        assert!(r.frequency.lf.is_nan());
        assert!(r.nonlinear.sampen.is_nan());
    }

    #[test]
    fn five_minute_record_fills_everything() {
        // 5 min, respiratory (0.25 Hz) + baroreflex (0.1 Hz) modulation
        let mut rri = Vec::new();
        let mut t = 0.0;
        while t < 300.0 {
            let w = 2.0 * std::f64::consts::PI;
            rri.push(800.0 + 25.0 * (w * 0.25 * t).sin() + 15.0 * (w * 0.1 * t).sin());
            t += rri.last().unwrap() / 1000.0;
        }
        let r = hrv(&rri);
        for (name, v) in [
            ("sdnn", r.time.sdnn),
            ("rmssd", r.time.rmssd),
            ("hti", r.time.hti),
            ("lf", r.frequency.lf),
            ("hf", r.frequency.hf),
            ("lf_hf", r.frequency.lf_hf),
            ("sd1", r.nonlinear.sd1),
            ("sampen", r.nonlinear.sampen),
            ("dfa_alpha1", r.nonlinear.dfa_alpha1),
            ("gi", r.asymmetry.gi),
        ] {
            assert!(v.is_finite(), "{name} = {v}");
        }
        assert!(
            r.frequency.hf > r.frequency.lf,
            "the respiratory modulation is the larger one"
        );
    }

    #[test]
    fn invalid_inputs_do_not_panic() {
        let r = rri_from_peaks(&[100, 50, 50, 600], 512);
        assert!(r[0].is_nan() && r[1].is_nan() && r[2].is_finite());
        assert!(try_rri_from_peaks(&[100, 50], 512).is_err());
        assert!(rri_from_peaks(&[0, 512], 0)[0].is_nan());
        let mut v: Vec<f64> = (0..400).map(|i| 800.0 + (i as f64).sin() * 30.0).collect();
        v[5] = f64::NAN;
        let rep = hrv(&v);
        assert!(
            rep.time.rmssd.is_nan() && rep.frequency.lf.is_nan() && rep.nonlinear.sampen.is_nan()
        );
    }

    #[test]
    fn rri_from_peak_indices() {
        assert_eq!(
            rri_from_peaks(&[0, 512, 1024, 1536], 512),
            vec![1000.0, 1000.0, 1000.0]
        );
    }
}
