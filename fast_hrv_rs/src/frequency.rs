//! Frequency-domain HRV: Welch (default, on an evenly resampled series), Burg AR
//! ([`frequency_domain_ar`]), Lomb–Scargle ([`frequency_domain_lomb`], on the uneven beat times) and a
//! NeuroKit2-compatible mode ([`crate::frequency_nk`]).
//!
//! Steps (Task Force 1996 / NeuroKit2 logic):
//! 1. The beat times are taken from the cumulative RR intervals.
//! 2. The RR series is resampled at 4 Hz with a natural cubic spline.
//! 3. The mean is removed; Welch: Hann window, 50 % overlap, 256-sample segments (64 s; the whole record if shorter).
//! 4. The density (ms²/Hz) is integrated per band with the trapezoid rule, clipped at the band edges
//!    (a trapezoid on an edge is not counted in both bands).
//! 5. Minimum duration per band: HF ≥ 60 s, LF ≥ 120 s, VLF ≥ 300 s; NaN below ([`FrequencyOptions`]).
//!    A constant RR series (variability at numerical noise level) gives 0 power and NaN ratios.
//!
//! Bantlar: VLF 0.0033–0.04, LF 0.04–0.15, HF 0.15–0.4 Hz. Normalize: LFnu = LF / (LF + HF) × 100.
//! No external dependency (in-crate radix-2 FFT).

use std::f64::consts::PI;

use crate::error::HrvError;

pub const RESAMPLE_HZ: f64 = 4.0;
pub const VLF: (f64, f64) = (0.0033, 0.04);
pub const LF: (f64, f64) = (0.04, 0.15);
pub const HF: (f64, f64) = (0.15, 0.4);
/// Very-high-frequency band (NeuroKit2 default). ULF (< 0.0033 Hz) is not computed: it needs 24 h
/// recordings and a frequency resolution that short-term estimates do not have.
pub const VHF: (f64, f64) = (0.4, 0.5);

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrequencyDomain {
    /// Band powers (ms²)
    pub vlf: f64,
    pub lf: f64,
    pub hf: f64,
    /// 0.4–0.5 Hz (ms²), NeuroKit2 `HRV_VHF`; same minimum duration as HF. Not part of `total_power`.
    pub vhf: f64,
    /// VLF + LF + HF (ms²)
    pub total_power: f64,
    pub lf_hf: f64,
    /// ln(HF) (HF in ms²), NeuroKit2 `HRV_LnHF`
    pub lnhf: f64,
    /// Normalised powers (%): LF / (LF + HF), HF / (LF + HF)
    pub lfnu: f64,
    pub hfnu: f64,
    /// Peak frequencies in the LF and HF bands (Hz)
    pub lf_peak: f64,
    pub hf_peak: f64,
}

impl FrequencyDomain {
    pub(crate) fn nan_pub() -> Self {
        Self::nan()
    }

    fn nan() -> Self {
        let n = f64::NAN;
        Self {
            vlf: n,
            lf: n,
            hf: n,
            vhf: n,
            total_power: n,
            lf_hf: n,
            lnhf: n,
            lfnu: n,
            hfnu: n,
            lf_peak: n,
            hf_peak: n,
        }
    }
}

/// Natural cubic spline through `(x, y)`, evaluated at `xs`. `x` must be increasing.
pub fn cubic_spline(x: &[f64], y: &[f64], xs: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 3 {
        return xs
            .iter()
            .map(|_| y.first().copied().unwrap_or(f64::NAN))
            .collect();
    }
    // second derivatives (natural boundary: 0 at the ends), tridiagonal system (Thomas algorithm)
    let mut m = vec![0.0; n];
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    for i in 1..n - 1 {
        let h0 = x[i] - x[i - 1];
        let h1 = x[i + 1] - x[i];
        let a = h0;
        let b = 2.0 * (h0 + h1);
        let cc = h1;
        let rhs = 6.0 * ((y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0);
        let denom = b - a * c[i - 1];
        c[i] = cc / denom;
        d[i] = (rhs - a * d[i - 1]) / denom;
    }
    for i in (1..n - 1).rev() {
        m[i] = d[i] - c[i] * m[i + 1];
    }
    let mut out = Vec::with_capacity(xs.len());
    let mut k = 0;
    for &t in xs {
        while k < n - 2 && t > x[k + 1] {
            k += 1;
        }
        let h = x[k + 1] - x[k];
        let a = (x[k + 1] - t) / h;
        let b = (t - x[k]) / h;
        out.push(
            a * y[k]
                + b * y[k + 1]
                + ((a.powi(3) - a) * m[k] + (b.powi(3) - b) * m[k + 1]) * h * h / 6.0,
        );
    }
    out
}

/// In-place iterative radix-2 FFT. `re.len()` must be a power of two.
pub(crate) fn fft_pow2(re: &mut [f64], im: &mut [f64]) {
    fft(re, im)
}

fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * cr - im[b] * ci;
                let ti = re[b] * ci + im[b] * cr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
        len <<= 1;
    }
}

/// Welch power spectral density, one-sided, density scaling (as SciPy
/// `welch(..., window='hann', scaling='density')`). Returns (frequencies in Hz, PSD in unit²/Hz).
pub fn welch(signal: &[f64], fs: f64, nperseg: usize) -> (Vec<f64>, Vec<f64>) {
    let nperseg = nperseg.min(signal.len()).max(2);
    let nfft = nperseg.next_power_of_two();
    let step = (nperseg / 2).max(1);
    // periodic Hann window (SciPy get_window('hann') default)
    let win: Vec<f64> = (0..nperseg)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / nperseg as f64).cos())
        .collect();
    let win_pow: f64 = win.iter().map(|w| w * w).sum();
    let n_freq = nfft / 2 + 1;
    let mut psd = vec![0.0; n_freq];
    let mut segments = 0;
    let mut start = 0;
    while start + nperseg <= signal.len() {
        let seg = &signal[start..start + nperseg];
        let seg_mean = seg.iter().sum::<f64>() / nperseg as f64; // SciPy detrend='constant'
        let mut re = vec![0.0; nfft];
        let mut im = vec![0.0; nfft];
        for i in 0..nperseg {
            re[i] = (seg[i] - seg_mean) * win[i];
        }
        fft(&mut re, &mut im);
        for k in 0..n_freq {
            psd[k] += re[k] * re[k] + im[k] * im[k];
        }
        segments += 1;
        start += step;
    }
    let scale = 1.0 / (fs * win_pow * segments.max(1) as f64);
    for (k, p) in psd.iter_mut().enumerate() {
        *p *= scale;
        if k != 0 && !(nfft % 2 == 0 && k == n_freq - 1) {
            *p *= 2.0; // one-sided
        }
    }
    let freqs = (0..n_freq).map(|k| k as f64 * fs / nfft as f64).collect();
    (freqs, psd)
}

/// Exact integral of the piecewise-linear PSD over `[lo, hi]` (trapezoids clipped at the band edges,
/// PSD linearly interpolated there). Adjacent bands share their edge, so no trapezoid is counted twice
/// and VLF + LF + HF equals the integral over 0.0033–0.4 Hz.
fn band_power(freqs: &[f64], psd: &[f64], (lo, hi): (f64, f64)) -> f64 {
    let mut p = 0.0;
    for k in 1..freqs.len() {
        let (f0, f1) = (freqs[k - 1], freqs[k]);
        let a = f0.max(lo);
        let b = f1.min(hi);
        if b <= a {
            continue;
        }
        let at = |f: f64| psd[k - 1] + (psd[k] - psd[k - 1]) * (f - f0) / (f1 - f0);
        p += 0.5 * (at(a) + at(b)) * (b - a);
    }
    p
}

fn band_peak(freqs: &[f64], psd: &[f64], (lo, hi): (f64, f64)) -> f64 {
    freqs
        .iter()
        .zip(psd)
        .filter(|(f, _)| **f >= lo && **f < hi)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(f, _)| *f)
        .unwrap_or(f64::NAN)
}

/// Minimum record durations per band (seconds of RR data, i.e. the sum of the intervals).
/// Below the minimum the band's power, its ratios and its peak frequency are NaN.
/// Defaults follow the Task Force (1996) recommendation: about 10 cycles of the band's lowest
/// frequency (HF ≥ 1 min, LF ≥ 2 min, VLF ≥ 5 min).
///
/// These defaults are **technical lower limits** (below them the band cannot be estimated), not
/// recommended analysis lengths: for interpretable LF and LF/HF use ≥ 180 s at the very least and
/// ≥ 300 s when reporting or comparing them (see `docs/metrics.md`, "Minimum data").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencyOptions {
    pub min_duration_hf_s: f64,
    pub min_duration_lf_s: f64,
    pub min_duration_vlf_s: f64,
    /// Welch segment length (s of the 4 Hz resampled series), Hann window, 50 % overlap; capped at
    /// the record length. Default 64 s (256 samples). Kubios uses 300 s by default (one segment for a
    /// 5 min record: finer frequency resolution, more variance).
    pub welch_segment_s: f64,
}

impl Default for FrequencyOptions {
    fn default() -> Self {
        Self {
            min_duration_hf_s: 60.0,
            min_duration_lf_s: 120.0,
            min_duration_vlf_s: 300.0,
            welch_segment_s: 64.0,
        }
    }
}

/// Relative numerical floor: band powers below `POWER_FLOOR_REL × mean(RR)²` are rounding noise
/// (e.g. a constant RR series) and are reported as 0, with undefined ratios (NaN).
pub const POWER_FLOOR_REL: f64 = 1e-12;

/// Frequency-domain metrics from RR intervals (ms) with the default minimum durations (HF ≥ 60 s,
/// LF ≥ 120 s, VLF ≥ 300 s; see [`FrequencyOptions`]). Needs at least 10 intervals.
pub fn frequency_domain(rri: &[f64]) -> FrequencyDomain {
    frequency_domain_with(rri, &FrequencyOptions::default())
}

/// [`frequency_domain`] with explicit per-band minimum durations.
///
/// - Bands whose minimum duration is not reached are NaN (power, peak, and every ratio using them;
///   `total_power` needs all three bands).
/// - A (near-)constant RR series gives 0 power and NaN for LF/HF, LFnu, HFnu and the peaks.
/// - NaN, infinite or non-positive intervals give all NaN.
pub fn frequency_domain_with(rri: &[f64], opts: &FrequencyOptions) -> FrequencyDomain {
    if rri.len() < 10 || rri.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return FrequencyDomain::nan();
    }
    let record_s = rri.iter().sum::<f64>() / 1000.0;
    // beat times (s): the end of the first interval is t0
    let mut t = Vec::with_capacity(rri.len());
    let mut acc = 0.0;
    for &r in rri {
        acc += r / 1000.0;
        t.push(acc);
    }
    let duration = t[t.len() - 1] - t[0];
    let min_any = opts
        .min_duration_hf_s
        .min(opts.min_duration_lf_s)
        .min(opts.min_duration_vlf_s);
    if record_s < min_any || duration * RESAMPLE_HZ < 2.0 {
        return FrequencyDomain::nan();
    }
    let n = (duration * RESAMPLE_HZ).floor() as usize + 1;
    let grid: Vec<f64> = (0..n).map(|i| t[0] + i as f64 / RESAMPLE_HZ).collect();
    let resampled = cubic_spline(&t, rri, &grid);
    let nperseg = (opts.welch_segment_s * RESAMPLE_HZ).round().max(8.0) as usize;
    let (freqs, psd) = welch(&resampled, RESAMPLE_HZ, nperseg);

    let mean_rr = rri.iter().sum::<f64>() / rri.len() as f64;
    let floor = POWER_FLOOR_REL * mean_rr * mean_rr;
    let band = |b: (f64, f64), min_s: f64| -> f64 {
        if record_s < min_s {
            return f64::NAN;
        }
        let p = band_power(&freqs, &psd, b);
        if p <= floor { 0.0 } else { p }
    };
    let vlf = band(VLF, opts.min_duration_vlf_s);
    let lf = band(LF, opts.min_duration_lf_s);
    let hf = band(HF, opts.min_duration_hf_s);
    let mut out = bands_to_domain(&freqs, &psd, vlf, lf, hf);
    out.vhf = band(VHF, opts.min_duration_hf_s);
    out
}

pub(crate) fn bands_to_domain_pub(
    freqs: &[f64],
    psd: &[f64],
    vlf: f64,
    lf: f64,
    hf: f64,
) -> FrequencyDomain {
    bands_to_domain(freqs, psd, vlf, lf, hf)
}

/// Power (ms²) of the RR series in an arbitrary band `(lo, hi)` Hz, with the same resampling and Welch
/// estimate as [`frequency_domain_with`] (exact integration up to the band edges). NaN when the record
/// is shorter than ten cycles of `lo` (at least 60 s) or the series is invalid.
pub fn band_power_rri(rri: &[f64], band: (f64, f64), opts: &FrequencyOptions) -> f64 {
    if rri.len() < 10
        || rri.iter().any(|r| !(r.is_finite() && *r > 0.0))
        || band.1.partial_cmp(&band.0) != Some(std::cmp::Ordering::Greater)
    {
        return f64::NAN;
    }
    let record_s = rri.iter().sum::<f64>() / 1000.0;
    if record_s < (10.0 / band.0.max(1e-9)).max(60.0) {
        return f64::NAN;
    }
    let mut t = Vec::with_capacity(rri.len());
    let mut acc = 0.0;
    for &r in rri {
        acc += r / 1000.0;
        t.push(acc);
    }
    let duration = t[t.len() - 1] - t[0];
    let n = (duration * RESAMPLE_HZ).floor() as usize + 1;
    let grid: Vec<f64> = (0..n).map(|i| t[0] + i as f64 / RESAMPLE_HZ).collect();
    let resampled = cubic_spline(&t, rri, &grid);
    let nperseg = (opts.welch_segment_s * RESAMPLE_HZ).round().max(8.0) as usize;
    let (freqs, psd) = welch(&resampled, RESAMPLE_HZ, nperseg);
    band_power(&freqs, &psd, band)
}

/// Builds the result from the band powers (shared by Welch and Lomb–Scargle).
fn bands_to_domain(freqs: &[f64], psd: &[f64], vlf: f64, lf: f64, hf: f64) -> FrequencyDomain {
    let positive = |p: f64| p.is_finite() && p > 0.0;
    let lfhf_sum = lf + hf;
    let peak = |p: f64, b: (f64, f64)| {
        if positive(p) {
            band_peak(freqs, psd, b)
        } else {
            f64::NAN
        }
    };
    FrequencyDomain {
        vlf,
        lf,
        hf,
        vhf: f64::NAN,
        lnhf: if positive(hf) { hf.ln() } else { f64::NAN },
        total_power: vlf + lf + hf,
        lf_hf: if positive(hf) && lf.is_finite() {
            lf / hf
        } else {
            f64::NAN
        },
        lfnu: if positive(lfhf_sum) {
            lf / lfhf_sum * 100.0
        } else {
            f64::NAN
        },
        hfnu: if positive(lfhf_sum) {
            hf / lfhf_sum * 100.0
        } else {
            f64::NAN
        },
        lf_peak: peak(lf, LF),
        hf_peak: peak(hf, HF),
    }
}

/// Oversampling of the Lomb–Scargle frequency grid: step = 1 / (`LOMB_OVERSAMPLE` · T) (astropy's
/// `samples_per_peak` default).
pub const LOMB_OVERSAMPLE: f64 = 5.0;
/// Highest frequency evaluated by [`frequency_domain_lomb`] (Hz).
pub const LOMB_MAX_HZ: f64 = 0.5;

/// One-sided Lomb–Scargle power spectral density of `y` observed at times `t` (s), evaluated at
/// `freqs` (Hz, > 0), in units of y²/Hz.
///
/// Classical periodogram (Lomb 1976; Scargle 1982) of the mean-removed series, with the time offset τ
/// per frequency. With `P(f)` the classical value (astropy `normalization="psd"`, `fit_mean=False`),
/// the density is `2 · (T / N) · P(f)` (T = time span, N = samples), so that, as for Welch, a sine of
/// amplitude A contributes A² / 2 to the integrated band power. Uneven sampling needs no
/// interpolation: excluded or missing intervals are simply absent.
///
/// `t` must be strictly increasing and finite; otherwise (or with fewer than 3 samples) every value is
/// NaN. Cost O(N · F) with a trigonometric recurrence (no trig call in the inner loop).
pub fn lomb_scargle(t: &[f64], y: &[f64], freqs: &[f64]) -> Vec<f64> {
    let n = t.len();
    if n < 3
        || y.len() != n
        || t.windows(2).any(|w| w[1] <= w[0])
        || t.iter().chain(y).any(|v| !v.is_finite())
    {
        return vec![f64::NAN; freqs.len()];
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    let span = t[n - 1] - t[0];
    let t0 = t[0];
    let f = freqs.len();
    let (mut c, mut s, mut cc, mut cs) = (vec![0.0; f], vec![0.0; f], vec![0.0; f], vec![0.0; f]);
    // frequencies on a uniform grid allow the recurrence; otherwise evaluate directly
    let uniform = f >= 2 && {
        let d = freqs[1] - freqs[0];
        freqs
            .windows(2)
            .all(|w| ((w[1] - w[0]) - d).abs() <= 1e-9 * d.abs().max(1e-12))
    };
    for i in 0..n {
        let yi = y[i] - mean;
        let ti = t[i] - t0;
        if uniform {
            let w0 = 2.0 * PI * freqs[0] * ti;
            let dw = 2.0 * PI * (freqs[1] - freqs[0]) * ti;
            let (mut zr, mut zi) = (w0.cos(), w0.sin());
            let (rr, ri) = (dw.cos(), dw.sin());
            for k in 0..f {
                c[k] += yi * zr;
                s[k] += yi * zi;
                cc[k] += zr * zr;
                cs[k] += zr * zi;
                let nr = zr * rr - zi * ri;
                zi = zr * ri + zi * rr;
                zr = nr;
            }
        } else {
            for k in 0..f {
                let w = 2.0 * PI * freqs[k] * ti;
                let (zr, zi) = (w.cos(), w.sin());
                c[k] += yi * zr;
                s[k] += yi * zi;
                cc[k] += zr * zr;
                cs[k] += zr * zi;
            }
        }
    }
    let scale = 2.0 * span / n as f64;
    (0..f)
        .map(|k| {
            let ss = n as f64 - cc[k];
            // time offset: tan(2ωτ) = 2·CS / (CC − SS)
            let wt = 0.5 * (2.0 * cs[k]).atan2(cc[k] - ss);
            let (ct, st) = (wt.cos(), wt.sin());
            let yc = c[k] * ct + s[k] * st;
            let ys = s[k] * ct - c[k] * st;
            let cct = cc[k] * ct * ct + 2.0 * cs[k] * ct * st + ss * st * st;
            let sst = ss * ct * ct - 2.0 * cs[k] * ct * st + cc[k] * st * st;
            let a = if cct > 0.0 { yc * yc / cct } else { 0.0 };
            let b = if sst > 0.0 { ys * ys / sst } else { 0.0 };
            0.5 * (a + b) * scale
        })
        .collect()
}

/// Frequency-domain metrics with the Lomb–Scargle periodogram, for **unevenly spaced** NN intervals:
/// `nn_ms[i]` is observed at `times_s[i]` (e.g. the time of the beat that ends the interval).
///
/// Unlike [`frequency_domain_with`] (cubic-spline resampling + Welch), intervals removed by the
/// exclusion mode or lost in short gaps are simply left out; nothing is interpolated. Pass only the
/// valid intervals (NaN entries are dropped). Grid: step 1 / (5 · T) up to 0.5 Hz; the bands, the
/// per-band minimum durations (measured on the time span) and the outputs are the same as Welch's.
/// The two estimators are not identical; compare values only within one method.
pub fn frequency_domain_lomb(
    times_s: &[f64],
    nn_ms: &[f64],
    opts: &FrequencyOptions,
) -> FrequencyDomain {
    if times_s.len() != nn_ms.len() {
        return FrequencyDomain::nan();
    }
    let (t, y): (Vec<f64>, Vec<f64>) = times_s
        .iter()
        .zip(nn_ms)
        .filter(|(a, b)| a.is_finite() && b.is_finite() && **b > 0.0)
        .map(|(a, b)| (*a, *b))
        .unzip();
    if t.len() < 10 || t.windows(2).any(|w| w[1] <= w[0]) {
        return FrequencyDomain::nan();
    }
    let span = t[t.len() - 1] - t[0];
    let min_any = opts
        .min_duration_hf_s
        .min(opts.min_duration_lf_s)
        .min(opts.min_duration_vlf_s);
    if span < min_any {
        return FrequencyDomain::nan();
    }
    let df = 1.0 / (LOMB_OVERSAMPLE * span);
    let nf = (LOMB_MAX_HZ / df).floor() as usize;
    let freqs: Vec<f64> = (1..=nf).map(|k| k as f64 * df).collect();
    let psd = lomb_scargle(&t, &y, &freqs);
    let mean_rr = y.iter().sum::<f64>() / y.len() as f64;
    let floor = POWER_FLOOR_REL * mean_rr * mean_rr;
    let band = |b: (f64, f64), min_s: f64| -> f64 {
        if span < min_s {
            return f64::NAN;
        }
        let p = band_power(&freqs, &psd, b);
        if p <= floor { 0.0 } else { p }
    };
    let vlf = band(VLF, opts.min_duration_vlf_s);
    let lf = band(LF, opts.min_duration_lf_s);
    let hf = band(HF, opts.min_duration_hf_s);
    let mut out = bands_to_domain(&freqs, &psd, vlf, lf, hf);
    out.vhf = band(VHF, opts.min_duration_hf_s);
    out
}

// =============================================================================
// Autoregressive (Burg) spectrum
// =============================================================================

/// Default AR model order: 16, as Kubios HRV and the recommendation to report AR orders of at least
/// 16 for HRV (Boardman et al. 2002; Laborde et al. 2017).
pub const AR_ORDER: usize = 16;

/// Points of the AR spectrum between 0 and fs/2 (2049 → 0.00098 Hz steps at 4 Hz).
pub const AR_GRID_POINTS: usize = 2049;

/// Burg estimate of an AR model of fixed `order` for a (mean-removed) real series: returns the
/// coefficients `a[1..=order]` of `x_t + a_1·x_{t−1} + … + a_p·x_{t−p} = e_t` and the driving-noise
/// variance `rho`. Same recursion as NeuroKit2 `signal_psd(method="burg")` (Spectrum's `arburg`) with
/// a fixed order (`order_criteria=None`). Errors: `order` of 0 or ≥ n − 1, non-finite input, or a
/// non-positive prediction error (order too high for the data).
pub fn burg(x: &[f64], order: usize) -> Result<(Vec<f64>, f64), HrvError> {
    let n = x.len();
    if order == 0 || order + 1 >= n {
        return Err(HrvError::InvalidParameter("order"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(HrvError::NonFinite);
    }
    let mut rho = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
    let mut den = rho * 2.0 * n as f64;
    let mut ef = x.to_vec(); // forward prediction error
    let mut eb = x.to_vec(); // backward prediction error
    let mut ar: Vec<f64> = Vec::with_capacity(order);
    let mut temp = 1.0;
    for k in 0..order {
        // next reflection coefficient
        let mut num = 0.0;
        for j in k + 1..n {
            num += ef[j] * eb[j - 1];
        }
        den = temp * den - ef[k] * ef[k] - eb[n - 1] * eb[n - 1];
        let kp = -2.0 * num / den;
        temp = 1.0 - kp * kp;
        rho *= temp;
        if !(rho.is_finite() && rho > 0.0) {
            return Err(HrvError::InvalidParameter("order"));
        }
        // Levinson update of the coefficients
        ar.push(kp);
        if k > 0 {
            for j in 0..k.div_ceil(2) {
                let prev = ar[j];
                ar[j] = prev + kp * ar[k - j - 1];
                if j != k - j - 1 {
                    ar[k - j - 1] += kp * prev;
                }
            }
        }
        // prediction errors, last to first
        for j in (k + 1..n).rev() {
            let prev = ef[j];
            ef[j] = prev + kp * eb[j - 1];
            eb[j] = eb[j - 1] + kp * prev;
        }
    }
    Ok((ar, rho))
}

/// One-sided power spectral density of an AR model on `n_points` frequencies from 0 to fs/2:
/// `2 · rho / fs / |1 + Σ a_k e^{−i2πfk/fs}|²` (not doubled at 0 and fs/2), so that its integral over
/// [0, fs/2] is the process variance — the same scaling as [`welch`].
pub fn ar_psd(ar: &[f64], rho: f64, fs: f64, n_points: usize) -> (Vec<f64>, Vec<f64>) {
    let n_points = n_points.max(2);
    let mut freqs = Vec::with_capacity(n_points);
    let mut psd = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let f = i as f64 * (fs / 2.0) / (n_points - 1) as f64;
        let w = 2.0 * PI * f / fs;
        let (mut re, mut im) = (1.0, 0.0);
        for (k, a) in ar.iter().enumerate() {
            let phase = w * (k + 1) as f64;
            re += a * phase.cos();
            im -= a * phase.sin();
        }
        let two_sided = rho / fs / (re * re + im * im);
        let edge = i == 0 || i == n_points - 1;
        freqs.push(f);
        psd.push(if edge { two_sided } else { 2.0 * two_sided });
    }
    (freqs, psd)
}

/// [`frequency_domain_with`] with a Burg AR spectrum of the given `order` (default [`AR_ORDER`])
/// instead of Welch: same 4 Hz cubic-spline resampling, mean removal, bands, minimum durations and
/// outputs. Kubios HRV reports this estimate next to Welch (order 16). Values from AR and Welch are
/// not interchangeable; compare within one method. NaN if the AR model cannot be fitted.
pub fn frequency_domain_ar(rri: &[f64], order: usize, opts: &FrequencyOptions) -> FrequencyDomain {
    if rri.len() < 10 || rri.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return FrequencyDomain::nan();
    }
    let record_s = rri.iter().sum::<f64>() / 1000.0;
    let mut t = Vec::with_capacity(rri.len());
    let mut acc = 0.0;
    for &r in rri {
        acc += r / 1000.0;
        t.push(acc);
    }
    let duration = t[t.len() - 1] - t[0];
    let min_any = opts
        .min_duration_hf_s
        .min(opts.min_duration_lf_s)
        .min(opts.min_duration_vlf_s);
    if record_s < min_any || duration * RESAMPLE_HZ < 2.0 {
        return FrequencyDomain::nan();
    }
    let n = (duration * RESAMPLE_HZ).floor() as usize + 1;
    let grid: Vec<f64> = (0..n).map(|i| t[0] + i as f64 / RESAMPLE_HZ).collect();
    let mut resampled = cubic_spline(&t, rri, &grid);
    let mean = resampled.iter().sum::<f64>() / resampled.len() as f64;
    for v in resampled.iter_mut() {
        *v -= mean;
    }
    let Ok((ar, rho)) = burg(&resampled, order) else {
        return FrequencyDomain::nan();
    };
    let (freqs, psd) = ar_psd(&ar, rho, RESAMPLE_HZ, AR_GRID_POINTS);
    let mean_rr = rri.iter().sum::<f64>() / rri.len() as f64;
    let floor = POWER_FLOOR_REL * mean_rr * mean_rr;
    let band = |b: (f64, f64), min_s: f64| -> f64 {
        if record_s < min_s {
            return f64::NAN;
        }
        let p = band_power(&freqs, &psd, b);
        if p <= floor { 0.0 } else { p }
    };
    let vlf = band(VLF, opts.min_duration_vlf_s);
    let lf = band(LF, opts.min_duration_lf_s);
    let hf = band(HF, opts.min_duration_hf_s);
    let mut out = bands_to_domain(&freqs, &psd, vlf, lf, hf);
    out.vhf = band(VHF, opts.min_duration_hf_s);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn fft_matches_dft() {
        let x = [1.0, 2.0, 0.0, -1.0, 3.0, 0.5, -2.0, 1.0];
        let (mut re, mut im) = (x.to_vec(), vec![0.0; 8]);
        fft(&mut re, &mut im);
        for k in 0..8 {
            let (mut r, mut i) = (0.0, 0.0);
            for (n, v) in x.iter().enumerate() {
                let a = -2.0 * PI * (k * n) as f64 / 8.0;
                r += v * a.cos();
                i += v * a.sin();
            }
            assert_relative_eq!(re[k], r, epsilon = 1e-9);
            assert_relative_eq!(im[k], i, epsilon = 1e-9);
        }
    }

    #[test]
    fn spline_reproduces_linear_and_knots() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 2.0, 4.0, 6.0];
        let v = cubic_spline(&x, &y, &[0.5, 1.0, 2.5]);
        assert_relative_eq!(v[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(v[1], 2.0, epsilon = 1e-12);
        assert_relative_eq!(v[2], 5.0, epsilon = 1e-12);
    }

    #[test]
    fn welch_parseval_white_noise_density() {
        // a sine: its peak frequency must be found
        let fs = 4.0;
        let f0 = 0.25;
        let x: Vec<f64> = (0..1024)
            .map(|i| (2.0 * PI * f0 * i as f64 / fs).sin())
            .collect();
        let (f, p) = welch(&x, fs, 256);
        let peak = f
            .iter()
            .zip(&p)
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_relative_eq!(*peak, f0, epsilon = fs / 256.0);
        // power of the sine (amplitude²/2 = 0.5) ≈ integral of the PSD
        let total: f64 = (1..f.len())
            .map(|k| 0.5 * (p[k - 1] + p[k]) * (f[k] - f[k - 1]))
            .sum();
        assert_relative_eq!(total, 0.5, epsilon = 0.05);
    }

    #[test]
    fn respiratory_modulation_lands_in_hf() {
        // RR modulated at 0.25 Hz (breathing) → power in HF, small LF/HF
        let mut rri = Vec::new();
        let mut t = 0.0;
        while t < 300.0 {
            let r = 800.0 + 40.0 * (2.0 * PI * 0.25 * t).sin();
            rri.push(r);
            t += r / 1000.0;
        }
        let fd = frequency_domain(&rri);
        assert!(fd.hf > fd.lf * 5.0, "HF={} LF={}", fd.hf, fd.lf);
        assert!((fd.hf_peak - 0.25).abs() < 0.02, "hf_peak={}", fd.hf_peak);
        assert!(fd.lfnu < 20.0);
    }

    #[test]
    fn baroreflex_modulation_lands_in_lf() {
        let mut rri = Vec::new();
        let mut t = 0.0;
        while t < 300.0 {
            let r = 800.0 + 40.0 * (2.0 * PI * 0.1 * t).sin();
            rri.push(r);
            t += r / 1000.0;
        }
        let fd = frequency_domain(&rri);
        assert!(fd.lf > fd.hf * 5.0);
        assert!((fd.lf_peak - 0.1).abs() < 0.02);
        assert!(fd.lf_hf > 5.0);
    }

    #[test]
    fn band_edges_are_not_counted_twice() {
        // flat PSD of 1: band power must equal the band width exactly
        let freqs: Vec<f64> = (0..129).map(|k| k as f64 * 4.0 / 256.0).collect();
        let psd = vec![1.0; freqs.len()];
        for b in [VLF, LF, HF] {
            assert_relative_eq!(band_power(&freqs, &psd, b), b.1 - b.0, epsilon = 1e-12);
        }
        let total = band_power(&freqs, &psd, (VLF.0, HF.1));
        let sum = band_power(&freqs, &psd, VLF)
            + band_power(&freqs, &psd, LF)
            + band_power(&freqs, &psd, HF);
        assert_relative_eq!(total, sum, epsilon = 1e-12);
    }

    #[test]
    fn constant_rr_has_no_lf_hf() {
        let fd = frequency_domain(&[800.0; 500]);
        assert!(
            fd.lf_hf.is_nan() && fd.lfnu.is_nan() && fd.hfnu.is_nan(),
            "{fd:?}"
        );
        assert_eq!(fd.lf, 0.0);
        assert_eq!(fd.hf, 0.0);
        assert!(fd.lf_peak.is_nan());
    }

    #[test]
    fn per_band_minimum_durations() {
        let series = |secs: f64| {
            let mut rri = Vec::new();
            let mut t = 0.0;
            while t < secs {
                let r =
                    800.0 + 30.0 * (2.0 * PI * 0.25 * t).sin() + 20.0 * (2.0 * PI * 0.1 * t).sin();
                rri.push(r);
                t += r / 1000.0;
            }
            rri
        };
        let f90 = frequency_domain(&series(90.0));
        assert!(f90.hf.is_finite() && f90.lf.is_nan() && f90.vlf.is_nan() && f90.lf_hf.is_nan());
        assert!(f90.hf_peak.is_finite() && f90.lf_peak.is_nan() && f90.total_power.is_nan());
        let f150 = frequency_domain(&series(150.0));
        assert!(
            f150.hf.is_finite()
                && f150.lf.is_finite()
                && f150.vlf.is_nan()
                && f150.lf_hf.is_finite()
        );
        let f300 = frequency_domain(&series(300.0));
        assert!(f300.vlf.is_finite() && f300.total_power.is_finite());
        assert!(frequency_domain(&series(50.0)).hf.is_nan());
        // custom thresholds
        let o = FrequencyOptions {
            min_duration_hf_s: 30.0,
            min_duration_lf_s: 30.0,
            min_duration_vlf_s: 30.0,
            ..FrequencyOptions::default()
        };
        assert!(frequency_domain_with(&series(50.0), &o).vlf.is_finite());
    }

    #[test]
    fn short_record_is_nan() {
        assert!(frequency_domain(&[800.0; 20]).lf.is_nan()); // 16 s < 60 s (HF minimum)
    }
}
