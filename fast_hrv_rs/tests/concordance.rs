//! `concordance`: correction and exclusion agree on clean beats and disagree, visibly, around ectopy.
use fast_hrv::{ExclusionParams, concordance};

const FS: f64 = 512.0;

/// Beat positions (samples): 0.8 s ± 40 ms breathing modulation and a little jitter.
fn sinus(n: usize) -> Vec<f64> {
    let (mut t, mut out, mut st) = (0.5, Vec::with_capacity(n), 5u64);
    for _ in 0..n {
        out.push(t * FS);
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((st >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.01;
        t += 0.8 + 0.04 * (2.0 * std::f64::consts::PI * 0.25 * t).sin() + j;
    }
    out
}

#[test]
fn clean_beats_agree_closely() {
    // Kubios and the exclusion mode occasionally flag a jittery normal beat; the metrics barely move
    let c = concordance(&sinus(300), FS, &ExclusionParams::default()).unwrap();
    assert!(c.n_changed <= 3 && c.n_excluded_nn <= 6, "{c:?}");
    for name in ["mean_nn", "sdnn", "rmssd", "sdsd", "mean_hr"] {
        let m = c.get(name).unwrap();
        assert!(m.rel_diff.abs() < 0.01, "{m:?}");
    }
    assert_eq!(c.metrics.len(), 6);
}

#[test]
fn ectopic_beats_make_the_treatments_differ() {
    let mut pos = sinus(300);
    // three compensated premature beats: 35 % early, the next beat unchanged
    for k in [60usize, 140, 220] {
        let prev = pos[k - 1];
        pos[k] = prev + 0.65 * (pos[k] - prev);
    }
    let c = concordance(&pos, FS, &ExclusionParams::default()).unwrap();
    assert!(c.n_excluded_nn > 0 && c.n_changed > 0, "{c:?}");
    let r = c.get("rmssd").unwrap();
    assert!(r.rel_diff.abs() > 0.01, "{r:?}");
    assert!(c.max_rel_diff >= r.rel_diff.abs());
    // MeanNN barely depends on the choice
    assert!(c.get("mean_nn").unwrap().rel_diff.abs() < 0.01);
}
