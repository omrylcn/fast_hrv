//! Live HRV windows from streaming R peaks.
//!
//! [`crate::stream::StreamDetector`] emits confirmed peaks; [`LiveHrv`] turns them into a
//! [`WindowReport`] every `step_s` seconds over the last `window_s` seconds. Each window is
//! corrected with the Kubios algorithm on its own beats plus `context_s` seconds of earlier beats
//! (never later ones). Intervals touching a moved or inserted beat count as corrected, so the
//! report's artifact limits and verdicts apply.
//!
//! The output depends only on the peak positions, never on how they were packetised:
//! [`live_windows`] computes the same windows from a complete list of positions (`tests/live.rs`).
//! A gap ends the segment ([`LiveHrv::reset`]); windows never span a gap.
//!
//! Duration rule: a window counts as `window_s` long when its first and last beats are each within
//! one interval of the window edges (no beat missing at the edges), otherwise as the span of its
//! beats.
//!
//! Cost: one Kubios pass and one [`crate::report::hrv`] call per emitted window, about 0.2 ms at 60 s windows
//! with 60 s context (`examples/live_cost.rs`), i.e. 0.37 s of CPU per 30 min of signal even with
//! `step_s = 1`.

use std::collections::VecDeque;

use crate::error::HrvError;
use crate::peaks::{BeatStatus, KubiosParams, fix_positions_with};
use crate::report::rri_from_positions;
use crate::stream::StreamPeak;
use crate::window_report::{WindowContext, WindowReport, window_report};

/// Settings of [`LiveHrv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LiveConfig {
    /// Window length (s). Default 60.
    pub window_s: f64,
    /// Time between window ends (s). Default 10.
    pub step_s: f64,
    /// Earlier beats given to the artifact correction as context (s). Default 60.
    pub context_s: f64,
    /// Kubios parameters of the correction.
    pub kubios: KubiosParams,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            window_s: 60.0,
            step_s: 10.0,
            context_s: 60.0,
            kubios: KubiosParams::default(),
        }
    }
}

/// One emitted window.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveWindow {
    /// Window end (absolute sample position, exclusive); the window covers
    /// `[end − window_s·fs, end)`.
    pub end: f64,
    /// Beats in the window after correction.
    pub n_beats: usize,
    /// Detected beats in the window that the correction removed (extra beats).
    pub n_removed: usize,
    /// Verdicts and values of every metric.
    pub report: WindowReport,
}

fn validate(fs: f64, cfg: &LiveConfig) -> Result<(), HrvError> {
    if !(fs.is_finite() && fs > 0.0) {
        return Err(HrvError::InvalidSamplingRate(fs));
    }
    let pos = |v: f64| v.is_finite() && v > 0.0;
    if !pos(cfg.window_s) {
        return Err(HrvError::InvalidParameter("window_s"));
    }
    if !pos(cfg.step_s) {
        return Err(HrvError::InvalidParameter("step_s"));
    }
    if !(cfg.context_s.is_finite() && cfg.context_s >= 0.0) {
        return Err(HrvError::InvalidParameter("context_s"));
    }
    Ok(())
}

/// The window ending at `end` from beats sorted by position (only `[end − (window+context)·fs, end)`
/// is used).
fn window_at(positions: &[f64], end: f64, fs: f64, cfg: &LiveConfig) -> LiveWindow {
    let start = end - cfg.window_s * fs;
    let ctx_start = start - cfg.context_s * fs;
    let beats: Vec<f64> = positions
        .iter()
        .copied()
        .filter(|&p| p >= ctx_start && p < end)
        .collect();
    let (out_pos, changed, removed_in_window) = match fix_positions_with(&beats, fs, &cfg.kubios) {
        Ok(k) => {
            let changed: Vec<bool> = k
                .corrections
                .status
                .iter()
                .map(|s| *s != BeatStatus::Unchanged)
                .collect();
            let removed = beats
                .iter()
                .zip(&k.corrections.input_to_output)
                .filter(|(p, o)| o.is_none() && **p >= start)
                .count();
            (k.positions, changed, removed)
        }
        // too few beats for the correction: report them uncorrected
        Err(_) => (beats.clone(), vec![false; beats.len()], 0),
    };
    let idx: Vec<usize> = (0..out_pos.len())
        .filter(|&i| out_pos[i] >= start && out_pos[i] < end)
        .collect();
    let sel: Vec<f64> = idx.iter().map(|&i| out_pos[i]).collect();
    let rri = rri_from_positions(&sel, fs);
    let flags: Vec<bool> = idx
        .windows(2)
        .map(|w| changed[w[0]] || changed[w[1]])
        .collect();
    // Duration covered: the window spans `window_s` of signal. If its first and last beats are each
    // within one (longest) interval of the window edges, no beat is missing at the edges and the
    // whole window counts; otherwise only the span of the beats does. Without this a full 60 s
    // window would count as 59.x s (the sum of its intervals) for the length rules.
    let mut ctx = WindowContext::from_flags(&rri, &flags, None);
    if let (Some(&first), Some(&last)) = (sel.first(), sel.last()) {
        let longest = rri.iter().fold(0.0f64, |m, &r| m.max(r)) / 1000.0;
        let lead = (first - start) / fs;
        let tail = (end - last) / fs;
        if longest > 0.0 && lead <= longest && tail <= longest {
            ctx.duration_s = cfg.window_s;
        }
    }
    LiveWindow {
        end,
        n_beats: sel.len(),
        n_removed: removed_in_window,
        report: window_report(&crate::report::hrv(&rri), &ctx),
    }
}

/// Every window of one gap-free segment, as [`LiveHrv`] emits them: the first ends `window_s`
/// after the first beat, then every `step_s`, and a window is emitted once a beat at or after its
/// end exists. `positions` are absolute sample positions, sorted.
pub fn live_windows(
    positions: &[f64],
    fs: f64,
    cfg: &LiveConfig,
) -> Result<Vec<LiveWindow>, HrvError> {
    let mut live = LiveHrv::new(fs, *cfg)?;
    let mut out = Vec::new();
    for &p in positions {
        live.push_position(p, &mut out)?;
    }
    Ok(out)
}

/// Streaming state; see the module documentation.
#[derive(Debug, Clone)]
pub struct LiveHrv {
    fs: f64,
    cfg: LiveConfig,
    positions: VecDeque<f64>,
    next_end: Option<f64>,
}

impl LiveHrv {
    pub fn new(fs: f64, cfg: LiveConfig) -> Result<Self, HrvError> {
        validate(fs, &cfg)?;
        Ok(Self {
            fs,
            cfg,
            positions: VecDeque::new(),
            next_end: None,
        })
    }

    /// Adds confirmed peaks (in order) and appends every window that became complete.
    pub fn push(
        &mut self,
        peaks: &[StreamPeak],
        out: &mut Vec<LiveWindow>,
    ) -> Result<(), HrvError> {
        for p in peaks {
            self.push_position(p.position, out)?;
        }
        Ok(())
    }

    /// [`LiveHrv::push`] for one position (samples).
    pub fn push_position(&mut self, pos: f64, out: &mut Vec<LiveWindow>) -> Result<(), HrvError> {
        if !pos.is_finite() {
            return Err(HrvError::NonFinite);
        }
        if let Some(&last) = self.positions.back() {
            if pos <= last {
                return Err(HrvError::UnsortedPeaks {
                    index: self.positions.len(),
                });
            }
        }
        let next = *self
            .next_end
            .get_or_insert(pos + self.cfg.window_s * self.fs);
        let mut end = next;
        // windows ending at or before this beat are complete (no later beat can fall inside them)
        while pos >= end {
            let buf: Vec<f64> = self.positions.iter().copied().collect();
            out.push(window_at(&buf, end, self.fs, &self.cfg));
            end += self.cfg.step_s * self.fs;
        }
        self.next_end = Some(end);
        self.positions.push_back(pos);
        // keep what the next window (and its context) can still use
        let keep_from = end - (self.cfg.window_s + self.cfg.context_s) * self.fs;
        while self.positions.front().is_some_and(|&p| p < keep_from) {
            self.positions.pop_front();
        }
        Ok(())
    }

    /// End of the segment (a gap): forgets the beats; the next segment starts its own windows.
    pub fn reset(&mut self) {
        self.positions.clear();
        self.next_end = None;
    }

    /// Beats currently held.
    pub fn buffered(&self) -> usize {
        self.positions.len()
    }
}
