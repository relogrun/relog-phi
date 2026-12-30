use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_06_electromagnetism::{
    self, GaussConfig, MaxwellWaveConfig,
};

#[test]
fn gauss_law_exact_and_coulomb_inverse_square_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for &seed in &seeds {
            hs.push(s.spawn(move || {
                let cfg = GaussConfig {
                    seed,
                    target_nodes: 24_000,
                    max_ticks: 200,
                    graph: GraphConfig::closed_s3(),
                    charge_q: 100_000,
                    em_c2_q: 64,
                    em_damp_q: 160,
                    relax_ticks: 260,
                };
                cfg.validate().unwrap();
                let r_on = exp_06_electromagnetism::run_gauss_coulomb(&cfg);
                let mut cfg_off = cfg;
                cfg_off.em_c2_q = 0;
                cfg_off.em_damp_q = 0;
                cfg_off.relax_ticks = 20;
                let r_off = exp_06_electromagnetism::run_gauss_coulomb(&cfg_off);
                (seed, r_on, r_off)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut sum_p = 0.0;
    for (seed, r, r_off) in &results {
        println!(
            "[gauss seed={seed:>4}] div_err={} H_E: {}->{} ({:.2}x) flux_r1..6={:?} mean~1/r^{:.3} | med~1/r^{:.3} (R2={:.4}) CV={:.3} | off: H_E={}->{} med_p={:.2} CV={:.2}",
            r.max_div_error,
            r.h_e_init,
            r.h_e_final,
            r.h_e_final as f64 / r.h_e_init.max(1) as f64,
            &r.shell_fluxes[..r.shell_fluxes.len().min(6)],
            r.coulomb_power,
            r.median_e_power,
            r.median_e_r2,
            r.mean_shell_cv,
            r_off.h_e_init,
            r_off.h_e_final,
            r_off.median_e_power,
            r_off.mean_shell_cv
        );
        // 1. Exact 0-bit irrotational electrostatics (`curl E == 0` on every 3-ary triangle).
        assert_eq!(r.max_div_error, 0, "seed {seed}: static curl E must be exact to 0 bit error");
        // 2. Shell flux conservation across bulk shells (`r = 3..=6`) outside the compact `B = +1` core.
        let bulk_fluxes: Vec<f64> = r
            .shell_fluxes
            .iter()
            .filter(|&&(sh, _)| (3..=6).contains(&sh))
            .map(|&(_, f)| f as f64)
            .collect();
        assert!(bulk_fluxes.len() >= 3, "seed {seed}: missing bulk shells");
        let f_mean = bulk_fluxes.iter().sum::<f64>() / bulk_fluxes.len() as f64;
        assert!(f_mean > 10_000.0, "seed {seed}: bulk electric flux too small: {f_mean}");
        let f_max_dev = bulk_fluxes
            .iter()
            .map(|&f| (f - f_mean).abs() / f_mean)
            .fold(0.0f64, f64::max);
        assert!(
            f_max_dev < 0.08,
            "seed {seed}: bulk shell flux drifted by {:.2}% (fluxes={:?})",
            f_max_dev * 100.0,
            bulk_fluxes
        );
        // 3. Static `φ` from topological `B = ±1` charges relaxes causally from rest (`H_E: 0 -> >0`)
        //    into a genuinely isotropic per-edge 3D `1/r^2` Coulomb field.
        assert!(
            r.h_e_init == 0 && r.h_e_final > 100,
            "seed {seed}: causal Coulomb field must build from rest ({} -> {})",
            r.h_e_init,
            r.h_e_final
        );
        assert!(
            (1.65..=2.35).contains(&r.coulomb_power) && r.coulomb_r2 > 0.98,
            "seed {seed}: shell-mean radial falloff out of range: 1/r^{:.3} (R2={:.4})",
            r.coulomb_power,
            r.coulomb_r2
        );
        assert!(
            (1.55..=2.45).contains(&r.median_e_power) && r.median_e_r2 > 0.95,
            "seed {seed}: per-edge median |E_r| must follow 1/r^2 (got 1/r^{:.3}, R2={:.4})",
            r.median_e_power,
            r.median_e_r2
        );
        assert!(
            r.mean_shell_cv < 1.20,
            "seed {seed}: field must be isotropic across shells (CV={:.3})",
            r.mean_shell_cv
        );
        // 4. Falsification control: with `em_c2_q = 0`, no field propagates (`H_E == 0`, `median == 0`).
        assert_eq!(r_off.h_e_final, 0);
        assert_eq!(r_off.median_e_power, 0.0, "seed {seed}: em_c2=0 control must have zero median power");
        sum_p += r.median_e_power;
    }
    let avg_p = sum_p / seeds.len() as f64;
    println!("[gauss 5-seed avg per-edge median] E_med ~ 1/r^{avg_p:.3}");
    assert!((1.75..=2.25).contains(&avg_p), "5-seed avg per-edge median Coulomb exponent: {avg_p:.3}");
}

#[test]
fn coulomb_opposite_attracts_and_like_repels_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for &seed in &seeds {
            hs.push(s.spawn(move || (seed, exp_06_electromagnetism::run_coulomb_pairs(seed, 10_000, 300))));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (seed, r) in &results {
        println!(
            "[coulomb pairs seed={seed:>4}] div_err={} points(d, V_like, V_opp, sym_err)={:?}",
            r.max_div_error, r.points
        );
        assert_eq!(r.max_div_error, 0, "seed {seed}: Gauss's law violated during pair relaxation");
        assert_eq!(r.points.len(), 3);
        let (_, vl2, vo2, s2) = r.points[0];
        let (_, vl4, vo4, s4) = r.points[1];
        let (_, vl6, vo6, s6) = r.points[2];

        // Like charges strictly repel (`V_like > 0`), opposite charges strictly attract (`V_opp < 0`).
        assert!(vl2 > 0 && vl4 > 0 && vl6 > 0, "seed {seed}: (+,+) must be repulsive");
        assert!(vo2 < 0 && vo4 < 0 && vo6 < 0, "seed {seed}: (+,-) must be attractive");
        // Strictly monotonic weakening with distance (`d = 2 -> 4 -> 6`).
        assert!(vl2 > vl4 && vl4 > vl6, "seed {seed}: repulsion must weaken with distance: {vl2} > {vl4} > {vl6}");
        assert!(vo2 < vo4 && vo4 < vo6, "seed {seed}: attraction well must deepen as distance shrinks: {vo2} < {vo4} < {vo6}");
        // Charge-conjugation symmetry `V_like ≈ -V_opp`.
        assert!(s2 < 0.05 && s4 < 0.05 && s6 < 0.05, "seed {seed}: charge symmetry broken ({s2:.3}, {s4:.3}, {s6:.3})");
    }
}

#[test]
fn maxwell_waves_magnetic_flux_light_cone_and_dispersion_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for &seed in &seeds {
            hs.push(s.spawn(move || {
                let cfg = MaxwellWaveConfig {
                    seed,
                    target_nodes: 20_000,
                    max_ticks: 200,
                    graph: GraphConfig::closed_s3(),
                    kick_e: 40_000,
                    em_c2_q: 128,
                    evolve_ticks: 64,
                };
                cfg.validate().unwrap();
                let r = exp_06_electromagnetism::run_maxwell_wave(&cfg);
                let mut cfg_off = cfg.clone();
                cfg_off.em_c2_q = 0;
                let r_off = exp_06_electromagnetism::run_maxwell_wave(&cfg_off);
                (seed, r, r_off)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (seed, r, r_off) in &results {
        println!(
            "[maxwell seed={seed:>4}] div_err={} leaks={} H: {}->{} (drift={:.3}%) max_HB={} ({:.1}%) c_em={:.3} (R2={:.4}) max_r={} | off max_HB={} max_r={}",
            r.max_div_error,
            r.light_cone_leaks,
            r.h_init,
            r.h_final,
            r.energy_drift_pct,
            r.max_hb,
            r.max_hb_fraction * 100.0,
            r.c_em,
            r.c_em_r2,
            r.max_wave_r,
            r_off.max_hb,
            r_off.max_wave_r
        );
        assert_eq!(r.max_div_error, 0, "seed {seed}: exact Gauss's law violated");
        assert_eq!(r.light_cone_leaks, 0, "seed {seed}: Maxwell wave leaked outside causal light cone");
        assert!(r.energy_drift_pct < 1.0, "seed {seed}: lossless Maxwell energy drifted {:.3}%", r.energy_drift_pct);
        assert!(r.max_hb > 0 && r.max_hb_fraction > 0.25, "seed {seed}: magnetic flux B_t failed to develop");
        assert!(r.c_em > 0.05 && r.c_em < 0.85 && r.c_em_r2 > 0.98, "seed {seed}: non-linear EM wave speed c={:.3} R2={:.4}", r.c_em, r.c_em_r2);
        assert!(r.max_wave_r >= 8, "seed {seed}: EM wave did not propagate far enough (max_r={})", r.max_wave_r);
        // Falsification control: with `em_c2_q = 0`, no magnetic flux and no propagation beyond the source triangle.
        assert_eq!(r_off.max_hb, 0);
        assert!(r_off.max_wave_r <= 2);
    }

    // Dispersion scaling check on seed 42: `c_em(128) / c_em(32)` should follow `√(128 / 32) = 2.0`.
    let r_lo = exp_06_electromagnetism::run_maxwell_wave(&MaxwellWaveConfig {
        seed: 42,
        target_nodes: 20_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        kick_e: 40_000,
        em_c2_q: 32,
        evolve_ticks: 160,
    });
    let r_hi = exp_06_electromagnetism::run_maxwell_wave(&MaxwellWaveConfig {
        seed: 42,
        target_nodes: 20_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        kick_e: 40_000,
        em_c2_q: 128,
        evolve_ticks: 64,
    });
    let ratio = r_hi.c_em / r_lo.c_em.max(1e-6);
    println!("[maxwell dispersion] c(32)={:.3} c(128)={:.3} ratio={:.3} (theory ~2.0)", r_lo.c_em, r_hi.c_em, ratio);
    assert!((1.65..=2.35).contains(&ratio), "EM speed must scale with sqrt(em_c2_q), got ratio={ratio:.3}");
}

#[test]
fn coupled_s3_u1_gauge_invariance_radiation_and_aharonov_bohm_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for &seed in &seeds {
            hs.push(s.spawn(move || (seed, exp_06_electromagnetism::run_coupled_u1(seed))));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (seed, r) in &results {
        println!(
            "[coupled S3+U1 seed={seed:>4}] gauge_em_diff={:.5} gauge_matter_rms={:.5} (max={:.5}) | rad H_E={} H_B={} (ctrl {}, {}) | AB I(0)={} I(pi)={} I(2pi)={}",
            r.gauge_em_rel_diff,
            r.gauge_matter_rms_diff,
            r.gauge_matter_max_diff,
            r.radiated_he,
            r.radiated_hb,
            r.control_he,
            r.control_hb,
            r.ab_i_zero,
            r.ab_i_pi,
            r.ab_i_two_pi
        );
        // 1. Local U(1) gauge invariance under arbitrary vertex-wise phase shifts `α_u ∈ [-π, π]`.
        assert!(
            r.gauge_em_rel_diff < 0.005
                && r.gauge_matter_rms_diff < 0.005
                && r.gauge_matter_max_diff < 0.02,
            "seed {seed}: U(1) gauge invariance broken (em={:.5}, matter_rms={:.5}, max={:.5})",
            r.gauge_em_rel_diff,
            r.gauge_matter_rms_diff,
            r.gauge_matter_max_diff
        );
        // 2. Charged S³ current spontaneously radiates real E & B waves; control `g = 0` stays zero.
        assert!(r.radiated_he > 10 && r.radiated_hb > 0, "seed {seed}: S³ failed to radiate U(1) EM waves");
        assert_eq!(r.control_he, 0);
        assert_eq!(r.control_hb, 0);
        // 3. Aharonov–Bohm on real amorphous S³: strong destructive suppression at `Φ = π`, full return at `Φ = 2π`.
        assert!(r.ab_i_zero > 100, "seed {seed}: AB constructive signal too small ({})", r.ab_i_zero);
        assert!(
            r.ab_i_pi * 4 < r.ab_i_zero,
            "seed {seed}: AB destructive cancellation failed on S³ (I(pi)={} vs I(0)={})",
            r.ab_i_pi,
            r.ab_i_zero
        );
        let return_ratio = r.ab_i_two_pi as f64 / r.ab_i_zero.max(1) as f64;
        assert!(
            (0.95..=1.05).contains(&return_ratio),
            "seed {seed}: AB 2pi return failed ({return_ratio:.4})"
        );
    }
}
