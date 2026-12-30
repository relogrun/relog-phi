use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_10_isospin_weak::{
    BetaDecayConfig, IsospinWeakParams, NeutronNeutralityConfig, RealIsotopesConfig,
    run_beta_decay, run_neutron_neutrality, run_real_isotopes,
};

#[test]
fn exp_10_neutron_neutrality_vs_proton_coulomb() {
    for seed in [7u32, 42, 137] {
        let mut params = IsospinWeakParams {
            iso_bias_q: 0,
            weak_g_q: 0,
            ..IsospinWeakParams::default()
        };
        params.matter.nuclear.keep_bulk_q = 4010;
        params.matter.e_keep_bulk_q = 4010;
        let cfg = NeutronNeutralityConfig {
            seed,
            target_nodes: 16_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params,
            relax_ticks: 30,
            dress_ticks: 40,
            evolve_ticks: 200,
        };
        let r = run_neutron_neutrality(&cfg);
        println!(
            "[10-1 seed={seed}] n0_phi_max={} p+_phi_max={} | n+e: {:.2}->{:.2} BZNL={:?} | p+e: {:.2}->{:.2} BZNL={:?}",
            r.n_phi_max, r.p_phi_max, r.d_ne_init, r.d_ne_final, r.ne_bznl, r.d_pe_init, r.d_pe_final, r.pe_bznl,
        );
        assert!(r.n_phi_max <= 10, "seed={seed}: neutral neutron must generate ~0 φ, got {}", r.n_phi_max);
        assert!(r.p_phi_max > 5_000, "seed={seed}: proton must generate strong +φ, got {}", r.p_phi_max);
        assert_eq!(r.ne_bznl, (1, 0, 1, 1));
        assert_eq!(r.pe_bznl, (1, 1, 0, 1));
        assert!(
            (r.d_ne_final - r.d_ne_init).abs() < 0.6,
            "seed={seed}: neutral n0 + e- must stay flat (no Coulomb pull)"
        );
        assert!(
            r.d_pe_final < r.d_pe_init - 2.5,
            "seed={seed}: proton p+ + e- must attract strongly via Coulomb"
        );
    }
}

#[test]
fn exp_10_real_isotopes_deuteron_and_helium4() {
    for seed in [7u32, 42, 137] {
        let mut params = IsospinWeakParams {
            iso_bias_q: 0,
            weak_g_q: 0,
            ..IsospinWeakParams::default()
        };
        params.matter.nuclear.keep_bulk_q = 3980;
        params.matter.e_keep_bulk_q = 3980;
        let cfg = RealIsotopesConfig {
            seed,
            target_nodes: 20_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params,
            relax_ticks: 30,
            evolve_ticks: 180,
        };
        let r = run_real_isotopes(&cfg);
        println!(
            "[10-2 seed={seed}] 2H(p+n) d={:.2} Hc={} BZNL={:?} | 2He(p+p) d={:.2} Hc={} BZNL={:?} | D-atom BZNL={:?} fold={:?} | 4He BZNL={:?} fold={:?}",
            r.d_2h_final, r.hc_2h, r.h2_iso_bznl,
            r.d_2he_final, r.hc_2he, r.he2_iso_bznl,
            r.d_atom_bznl, r.d_atom_fold,
            r.he4_bznl, r.he4_fold,
        );
        assert_eq!(r.h2_iso_bznl, (2, 1, 1, 0));
        assert_eq!(r.he2_iso_bznl, (2, 2, 0, 0));
        assert!(r.d_2h_final < r.d_2he_final - 1.0 && r.hc_2h < r.hc_2he);
        assert_eq!(r.d_atom_bznl, (2, 1, 1, 1));
        assert_eq!(r.d_atom_fold, (false, 1));
        assert_eq!(r.he4_bznl, (4, 2, 2, 2));
        assert_eq!(r.he4_fold, (true, 2));
    }
}

#[test]
fn exp_10_free_neutron_beta_decay_vs_bound_deuteron_stability() {
    for seed in [7u32, 42, 137] {
        let cfg = BetaDecayConfig {
            seed,
            target_nodes: 16_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params: IsospinWeakParams::default(),
            relax_ticks: 30,
            decay_ticks: 240,
        };
        let r = run_beta_decay(&cfg);
        println!(
            "[10-3 seed={seed}] FREE n0: {:?} -> {:?} (phi_max={} recoil_wave={:.2}) | BOUND 2H(p+n): {:?} -> {:?} | BOUND 4He2+(2p+2n): {:?} -> {:?}",
            r.free_init_bznl, r.free_final_bznl, r.free_phi_final_max, r.free_recoil_wave,
            r.bound_init_bznl, r.bound_final_bznl,
            r.he4_init_bznl, r.he4_final_bznl,
        );
        assert_eq!(r.free_init_bznl, (1, 0, 1, 0));
        assert_eq!(r.free_final_bznl, (1, 1, 0, 1));
        assert!(r.free_recoil_wave > 1.0, "expected outgoing recoil/neutrino wave");
        assert_eq!(r.bound_init_bznl, (2, 1, 1, 0));
        assert_eq!(r.bound_final_bznl, (2, 1, 1, 0));
        assert_eq!(r.he4_init_bznl, (4, 2, 2, 0));
        assert_eq!(r.he4_final_bznl, (4, 2, 2, 0));
    }
    // Scale-invariance regression check on a larger 24k S³ mesh (guards against spurious
    // bound-neutron electron pumping and finite-size wrap-around dependence).
    let cfg_24k = BetaDecayConfig {
        seed: 42,
        target_nodes: 24_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        params: IsospinWeakParams::default(),
        relax_ticks: 30,
        decay_ticks: 240,
    };
    let r24 = run_beta_decay(&cfg_24k);
    println!(
        "[10-3 N=24000 seed=42] FREE n0: {:?} -> {:?} | BOUND 2H: {:?} -> {:?} | BOUND 4He2+: {:?} -> {:?}",
        r24.free_init_bznl,
        r24.free_final_bznl,
        r24.bound_init_bznl,
        r24.bound_final_bznl,
        r24.he4_init_bznl,
        r24.he4_final_bznl,
    );
    assert_eq!(r24.free_final_bznl, (1, 1, 0, 1));
    assert_eq!(r24.bound_final_bznl, (2, 1, 1, 0));
    assert_eq!(r24.he4_final_bznl, (4, 2, 2, 0));
}

#[test]
#[ignore]
fn exp_10_beta_decay_scale_sweep() {
    for nodes in [16_000usize, 24_000, 32_000, 48_000] {
        for seed in [7u32, 42, 137, 2026, 9999] {
            let cfg = BetaDecayConfig {
                seed,
                target_nodes: nodes,
                max_ticks: 200,
                graph: GraphConfig::closed_s3(),
                params: IsospinWeakParams::default(),
                relax_ticks: 30,
                decay_ticks: 240,
            };
            let r = run_beta_decay(&cfg);
            let ok_free = r.free_final_bznl == (1, 1, 0, 1);
            let ok_2h = r.bound_final_bznl == (2, 1, 1, 0);
            let ok_he4 = r.he4_final_bznl == (4, 2, 2, 0);
            println!(
                "[audit N={nodes:>5} seed={seed:>4}] FREE {:?}->{:?}({}) | 2H {:?}->{:?}({}) | 4He {:?}->{:?}({})",
                r.free_init_bznl,
                r.free_final_bznl,
                if ok_free { "OK" } else { "FAIL" },
                r.bound_init_bznl,
                r.bound_final_bznl,
                if ok_2h { "OK" } else { "FAIL" },
                r.he4_init_bznl,
                r.he4_final_bznl,
                if ok_he4 { "OK" } else { "FAIL" },
            );
        }
    }
}
