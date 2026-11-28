//! `LiveHrv`: windows from streaming peaks equal the batch computation (`live_windows`), for any
//! packetisation, end to end from raw ECG; corrected beats are flagged in the report. Synthetic
//! signals only.
use fast_hrv::detect::{DualConfig, WindowConfig, dual_detect_windowed};
use fast_hrv::ecg::{EcgFilterConfig, EcgStreamFilter, ecg_clean_causal};
use fast_hrv::stream::{StreamConfig, StreamDetector, StreamPeaks};
use fast_hrv::{LiveConfig, LiveHrv, LiveWindow, Verdict, live_windows};

const FS: f64 = 512.0;

/// Raw-like ECG (ADC counts) with RR modulated at 0.25 Hz and small noise.
fn ecg(seconds: f64) -> Vec<f64> {
    let n = (seconds * FS) as usize;
    let mut x = vec![0.0; n];
    let mut t = 0.5;
    let mut st = 99u64;
    while t < seconds - 0.6 {
        let lo = ((t - 0.3) * FS) as usize;
        let hi = (((t + 0.4) * FS) as usize).min(n);
        for (i, xi) in x.iter_mut().enumerate().take(hi).skip(lo) {
            let ti = i as f64 / FS - t;
            for (a, off, s) in [(1.0, 0.0, 0.009), (-0.2, 0.035, 0.008), (0.3, 0.28, 0.045)] {
                let z: f64 = (ti - off) / s;
                *xi += a * (-0.5 * z * z).exp();
            }
        }
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let jitter = ((st >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.04;
        t += 0.8 + 0.05 * (2.0 * std::f64::consts::PI * 0.25 * t).sin() + jitter;
    }
    x.iter().map(|v| 400.0 + 1000.0 * v).collect()
}

fn same(a: &[LiveWindow], b: &[LiveWindow]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.end.to_bits(), y.end.to_bits());
        assert_eq!((x.n_beats, x.n_removed), (y.n_beats, y.n_removed));
        assert_eq!(format!("{:?}", x.report), format!("{:?}", y.report));
    }
}

#[test]
fn raw_ecg_to_live_windows_equals_batch_for_any_packetisation() {
    let raw = ecg(200.0);
    let cfg = LiveConfig::default();
    // batch: causal cleaning, windowed detection, then all windows at once
    let clean = ecg_clean_causal(&raw, FS, &EcgFilterConfig::default()).unwrap();
    let batch_peaks = dual_detect_windowed(
        &clean,
        FS,
        0,
        &WindowConfig::default(),
        &DualConfig::default(),
    )
    .unwrap();
    let want = live_windows(&batch_peaks.primary, FS, &cfg).unwrap();
    // windows every 10 s once 60 s are covered, emitted when a later beat confirms the end
    assert!(want.len() >= 12, "{}", want.len());
    for packet in [1usize, 32, 777] {
        let mut filt = EcgStreamFilter::new(FS, &EcgFilterConfig::default()).unwrap();
        let mut det = StreamDetector::new(FS, 0, StreamConfig::default()).unwrap();
        let mut live = LiveHrv::new(FS, cfg).unwrap();
        let (mut peaks, mut got) = (StreamPeaks::default(), Vec::new());
        let mut done = 0;
        for chunk in raw.chunks(packet) {
            det.push(&filt.process(chunk), &mut peaks).unwrap();
            live.push(&peaks.primary[done..], &mut got).unwrap();
            done = peaks.primary.len();
        }
        det.flush(&mut peaks).unwrap();
        live.push(&peaks.primary[done..], &mut got).unwrap();
        same(&got, &want);
        assert!(live.buffered() < 200, "bounded buffer: {}", live.buffered());
    }
    // a clean signal: RMSSD valid in every window, no corrections
    for w in &want {
        let r = w.report.get("rmssd").unwrap();
        assert_eq!(
            r.verdict,
            Verdict::Valid,
            "{} {:?} {:?}",
            w.end / FS,
            r.reasons,
            w.report.context
        );
        assert_eq!(w.report.context.n_corrected, 0);
    }
}

#[test]
fn a_missed_beat_is_corrected_and_flagged() {
    // 0.8 s beats for 150 s, one beat dropped at ~100 s
    let mut pos: Vec<f64> = (0..187).map(|i| (0.5 + 0.8 * i as f64) * FS).collect();
    pos.remove(125);
    let cfg = LiveConfig::default();
    let w = live_windows(&pos, FS, &cfg).unwrap();
    let hit: Vec<&LiveWindow> = w
        .iter()
        .filter(|x| x.end > pos[125] && x.end - cfg.window_s * FS <= pos[124])
        .collect();
    assert!(!hit.is_empty());
    for x in &hit {
        // the inserted beat makes two corrected intervals
        assert_eq!(x.report.context.n_corrected, 2, "end {}", x.end / FS);
        assert!(
            x.report
                .get("rmssd")
                .unwrap()
                .reasons
                .contains(&"consecutive_corrections")
        );
    }
    // windows before the gap are clean
    assert_eq!(w[0].report.context.n_corrected, 0);
}

#[test]
fn reset_starts_a_new_segment_and_inputs_are_checked() {
    let pos: Vec<f64> = (0..100).map(|i| (0.5 + 0.8 * i as f64) * FS).collect();
    let cfg = LiveConfig::default();
    let mut live = LiveHrv::new(FS, cfg).unwrap();
    let mut out = Vec::new();
    for &p in &pos {
        live.push_position(p, &mut out).unwrap();
    }
    let n1 = out.len();
    live.reset();
    // second segment far later: its first window ends window_s after its own first beat
    let later: Vec<f64> = pos.iter().map(|p| p + 1_000_000.0).collect();
    for &p in &later {
        live.push_position(p, &mut out).unwrap();
    }
    assert_eq!(out.len(), 2 * n1);
    assert_eq!(
        out[n1].end.to_bits(),
        (later[0] + cfg.window_s * FS).to_bits()
    );
    assert!(live.push_position(0.0, &mut out).is_err());
    assert!(LiveHrv::new(FS, LiveConfig { step_s: 0.0, ..cfg }).is_err());
}
