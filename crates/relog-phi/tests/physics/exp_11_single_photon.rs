use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_10_isospin_weak::IsospinWeakParams;
use relog_phi::experiments::exp_11_single_photon::{
    AtomPhotoelectricConfig, BeamSplitterG2Config, SingleClickInterferenceConfig,
    run_atom_photoelectric, run_beam_splitter_g2, run_single_click_interference,
};

#[test]
fn exp_11a_single_photon_beam_splitter_g2_and_controls() {
    for seed in [7u32, 42, 137] {
        let cfg = BeamSplitterG2Config {
            seed,
            target_nodes: 5_000,
            max_ticks: 180,
            graph: GraphConfig::closed_s3(),
            em_c2_q: 192,
            kick_e: 1_000_000,
            evolve_ticks: 45,
            trials: 60,
        };
        let r = run_beam_splitter_g2(&cfg);
        println!(
            "[11A seed={seed}] div_err={} wave_A={:.1}% | 1-ph A/B/AB={}/{}/{} g2={:.3} | 2-ph AB={} g2_cnt={:.3} | cls A/B/AB={}/{}/{} g2={:.3}",
            r.max_div_err,
            r.wave_frac_a * 100.0,
            r.one_hits_a,
            r.one_hits_b,
            r.one_hits_both,
            r.g2_one_photon,
            r.two_hits_both,
            r.g2_two_photons_count,
            r.cls_hits_a,
            r.cls_hits_b,
            r.cls_hits_both,
            r.g2_classical,
        );
        assert_eq!(r.max_div_err, 0, "seed={seed}: U(1) Gauss law must be bit-exact");
        assert_eq!(r.one_hits_both, 0, "seed={seed}: single photon must never double-click");
        assert_eq!(r.g2_one_photon, 0.0);
        assert!(
            r.one_hits_a >= 12 && r.one_hits_b >= 12,
            "seed={seed}: 50/50 split must reach both arms ({}/{})",
            r.one_hits_a,
            r.one_hits_b
        );
        assert!(
            r.g2_two_photons_count > 0.25 && r.g2_two_photons_count < 0.78,
            "seed={seed}: 2-photon Fock control must show g2 ~ 0.50, got {:.3}",
            r.g2_two_photons_count
        );
        assert!(
            r.g2_classical > 0.85,
            "seed={seed}: classical continuous control must show g2 ~ 1.0, got {:.3}",
            r.g2_classical
        );
    }
}

#[test]
fn exp_11b_two_path_single_click_interference() {
    for seed in [7u32, 42, 137] {
        let cfg = SingleClickInterferenceConfig {
            seed,
            target_nodes: 5_000,
            max_ticks: 180,
            graph: GraphConfig::closed_s3(),
            em_c2_q: 192,
            kick_e: 1_000_000,
            evolve_ticks: 45,
            trials: 60,
        };
        let r = run_single_click_interference(&cfg);
        println!(
            "[11B seed={seed}] div_err={} wave_V={:.3} | Δφ=0 mid/side={}/{} | Δφ=π mid/side={}/{} | max_clicks={} click_V={:.3}",
            r.max_div_err,
            r.wave_visibility,
            r.clicks_mid_0,
            r.clicks_side_0,
            r.clicks_mid_pi,
            r.clicks_side_pi,
            r.max_clicks_per_trial,
            r.click_visibility,
        );
        assert_eq!(r.max_div_err, 0);
        assert!(r.max_clicks_per_trial <= 1, "single photon cannot click more than once");
        assert!(
            r.click_visibility > 0.15,
            "seed={seed}: single-click interference visibility must be > 0.15, got {:.3}",
            r.click_visibility
        );
    }
}

#[test]
fn exp_11c_hydrogen_atom_photoelectric_threshold_and_linear_slope() {
    for seed in [7u32, 42, 137] {
        let cfg = AtomPhotoelectricConfig {
            seed,
            target_nodes: 10_000,
            max_ticks: 180,
            graph: GraphConfig::closed_s3(),
            matter: IsospinWeakParams::default(),
            em_c2_q: 256,
            kick_e: 40_000,
            work_fn: 580,
            kick_scale: 80_000,
            relax_ticks: 25,
            evolve_ticks: 215,
        };
        let r = run_atom_photoelectric(&cfg);
        println!(
            "[11C seed={seed}] div_err={} | RED(T=110, 4x amp): ω_q={} clicks={} dKE={} | G/B/V(T=44,30,22, hold_val=1): ω_q={:?} clicks={:?} dKE={:?} R²={:.4} | BZNL={:?}",
            r.max_div_err,
            r.red_measured_omega_q,
            r.sub_threshold_clicks_4x_wave,
            r.sub_threshold_dke,
            r.measured_omega_q,
            r.clicks_per_color,
            r.delta_ke_e,
            r.linear_r2,
            r.final_bznl,
        );
        assert_eq!(r.max_div_err, 0);
        assert_eq!(
            r.sub_threshold_clicks_4x_wave, 0,
            "seed={seed}: RED sub-threshold wave must produce 0 clicks even at 4x amplitude (16x intensity)"
        );
        assert_eq!(
            r.sub_threshold_dke, 0,
            "seed={seed}: RED sub-threshold wave must inject 0 photoelectric ΔKE"
        );
        assert_eq!(r.clicks_per_color, [1, 1, 1]);
        assert!(
            r.red_measured_omega_q < cfg.work_fn
                && r.measured_omega_q[0] >= cfg.work_fn
                && r.measured_omega_q[1] > r.measured_omega_q[0]
                && r.measured_omega_q[2] > r.measured_omega_q[1],
            "seed={seed}: live measured U(1) wave frequency must increase monotonically: red={} vs {:?}",
            r.red_measured_omega_q,
            r.measured_omega_q
        );
        assert!(
            r.delta_ke_e[0] > 0
                && r.delta_ke_e[1] > r.delta_ke_e[0]
                && r.delta_ke_e[2] > r.delta_ke_e[1],
            "seed={seed}: electron ΔKE must increase strictly with real U(1) wave frequency: {:?}",
            r.delta_ke_e
        );
        assert!(
            r.linear_r2 > 0.85,
            "seed={seed}: ΔKE vs true U(1) drive frequency ω must be strongly linear (R² > 0.85), got {:.4}",
            r.linear_r2
        );
        assert_eq!(r.final_bznl, (1, 1, 0, 1), "seed={seed}: H atom charges must stay conserved");
    }
}
