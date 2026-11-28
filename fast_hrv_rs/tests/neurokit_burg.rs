//! Burg AR estimate against NeuroKit2 (`tests/fixtures/neurokit_burg.json`, `tools/burg_reference.py`):
//! same coefficients and noise variance; the PSD equals NeuroKit2's divided by 2 (NeuroKit2 0.3.0
//! applies the one-sided factor twice), and integrates to the series variance.
use fast_hrv::{FrequencyOptions, ar_psd, burg, frequency_domain_ar, frequency_domain_with};

fn arr(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

#[test]
fn burg_matches_neurokit() {
    let txt = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/neurokit_burg.json"
    ))
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
    let x = arr(&v["x"]);
    let fs = v["fs"].as_f64().unwrap();
    let variance = v["variance"].as_f64().unwrap();
    for c in v["cases"].as_array().unwrap() {
        let order = c["order"].as_u64().unwrap() as usize;
        let (ar, rho) = burg(&x, order).unwrap();
        let e_ar = max_rel(&ar, &arr(&c["ar"]));
        let e_rho = (rho - c["rho"].as_f64().unwrap()).abs() / rho;
        let n_points = c["nfft"].as_u64().unwrap() as usize / 2 + 1;
        let (freqs, psd) = ar_psd(&ar, rho, fs, n_points);
        let want = arr(&c["psd"]);
        // NeuroKit2 doubles every point but the last once more (see module docs)
        let halved: Vec<f64> = want[..want.len() - 1].iter().map(|p| p / 2.0).collect();
        let e_psd = max_rel(&psd[..psd.len() - 1], &halved);
        let e_f = max_rel(&freqs, &arr(&c["freqs"]));
        let mut integral = 0.0;
        for k in 1..freqs.len() {
            integral += 0.5 * (psd[k] + psd[k - 1]) * (freqs[k] - freqs[k - 1]);
        }
        eprintln!(
            "order {order}: ar {e_ar:e}, rho {e_rho:e}, psd {e_psd:e}, integral/variance {:.4}",
            integral / variance
        );
        assert!(e_ar < 1e-10 && e_rho < 1e-10 && e_psd < 1e-9 && e_f < 1e-15);
        assert!((integral / variance - 1.0).abs() < 0.01);
    }
}

#[test]
fn ar_frequency_domain_agrees_with_welch_on_a_clean_series() {
    // 5 min of RR with breathing at 0.25 Hz, a 0.1 Hz component and beat-to-beat noise (pure sines
    // would give needle-like AR peaks narrower than the grid): both estimators put the power in the
    // right bands, within 20 %.
    let (mut t, mut rr, mut st) = (0.0, Vec::new(), 12345u64);
    while t < 300.0 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let noise = ((st >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 30.0;
        let v = 900.0
            + 40.0 * (2.0 * std::f64::consts::PI * 0.25 * t).sin()
            + 25.0 * (2.0 * std::f64::consts::PI * 0.1 * t).sin()
            + noise;
        rr.push(v);
        t += v / 1000.0;
    }
    let opts = FrequencyOptions::default();
    let ar = frequency_domain_ar(&rr, fast_hrv::AR_ORDER, &opts);
    let w = frequency_domain_with(&rr, &opts);
    eprintln!(
        "AR lf {:.1} hf {:.1}; Welch lf {:.1} hf {:.1}",
        ar.lf, ar.hf, w.lf, w.hf
    );
    assert!((ar.hf / w.hf - 1.0).abs() < 0.2 && (ar.lf / w.lf - 1.0).abs() < 0.2);
    assert!((ar.hf_peak - 0.25).abs() < 0.01 && (ar.lf_peak - 0.1).abs() < 0.01);
    // invalid order → NaN, not a panic
    assert!(frequency_domain_ar(&rr, 0, &opts).hf.is_nan());
    assert!(frequency_domain_ar(&rr[..20], 16, &opts).hf.is_nan());
}
