//! Cost of `LiveHrv` per emitted window (60 s windows, 60 s context, 1 s step), 30 min of beats.
//! `cargo run --release --example live_cost`
use fast_hrv::{LiveConfig, live_windows};

fn main() {
    let fs = 512.0;
    let (mut t, mut pos, mut st) = (0.5, Vec::new(), 7u64);
    while t < 1800.0 {
        pos.push(t * fs);
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((st >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.06;
        t += 0.8 + 0.05 * (2.0 * std::f64::consts::PI * 0.25 * t).sin() + j;
    }
    for step in [1.0, 10.0] {
        let cfg = LiveConfig {
            step_s: step,
            ..LiveConfig::default()
        };
        let t0 = std::time::Instant::now();
        let w = live_windows(&pos, fs, &cfg).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "step {step} s: {} windows, {:.1} µs per window, {:.2} ms per 30 min of signal",
            w.len(),
            1e6 * dt / w.len() as f64,
            1e3 * dt
        );
    }
}
