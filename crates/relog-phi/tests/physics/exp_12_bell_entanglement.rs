use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_12_bell_entanglement::{
    BellAnnihilationConfig, BellEntanglementConfig, run_bell_chsh, run_bell_decoherence,
    run_bell_from_annihilation, run_bell_order_symmetry,
};

fn default_cfg(seed: u32) -> BellEntanglementConfig {
    BellEntanglementConfig {
        seed,
        target_nodes: 4_000,
        max_ticks: 160,
        graph: GraphConfig::closed_s3(),
        em_c2_q: 256,
        kick_e: 1_000_000,
        evolve_ticks: 45,
        runs_per_setting: 50,
        pairs_per_run: 12,
    }
}

#[test]
fn exp_12a_bell_chsh_er_epr_vs_cut_classical_and_no_signaling() {
    for seed in [7u32, 42, 137] {
        let cfg = default_cfg(seed);
        let r = run_bell_chsh(&cfg);
        println!(
            "[12A seed={seed}] div_err={} d_AB>={} | UNCUT ER=EPR: S={:.3} E={:?} P(A+)={:.3} P(B+)={:.3} NS=({:.3},{:.3}) t=({:.1},{:.1}) | CUT 3D: S={:.3} NS=({:.3},{:.3})",
            r.max_div_err,
            r.min_pair_bfs_sep,
            r.uncut.s_chsh,
            r.uncut.correlators.map(|x| (x * 1000.0).round() / 1000.0),
            r.uncut.mean_p_a_plus,
            r.uncut.mean_p_b_plus,
            r.uncut.max_no_signaling_a,
            r.uncut.max_no_signaling_b,
            r.uncut.mean_t_alice,
            r.uncut.mean_t_bob,
            r.cut.s_chsh,
            r.cut.max_no_signaling_a,
            r.cut.max_no_signaling_b,
        );
        assert_eq!(r.max_div_err, 0);
        assert!(r.min_pair_bfs_sep >= 10, "Alice and Bob must be separated by >= 10 3D hops");
        assert!(
            r.uncut.mean_t_alice >= 4.0 && r.uncut.mean_t_bob > r.uncut.mean_t_alice + 2.0,
            "causal wave arrival must reach Alice before Bob"
        );
        assert!(
            r.uncut.s_chsh > 2.55 && r.uncut.s_chsh <= 3.05,
            "seed={seed}: uncut ER=EPR must violate Bell CHSH (S ~ 2.83), got {:.3}",
            r.uncut.s_chsh
        );
        assert!(
            r.cut.s_chsh <= 2.00,
            "seed={seed}: cut manifested 3D automaton must obey Bell limit S <= 2.00, got {:.3}",
            r.cut.s_chsh
        );
        assert!(
            r.uncut.max_no_signaling_a < 0.10 && r.uncut.max_no_signaling_b < 0.10,
            "seed={seed}: strict no-signaling violated: ({:.3}, {:.3})",
            r.uncut.max_no_signaling_a,
            r.uncut.max_no_signaling_b
        );
        let expected_pairs = 4 * cfg.runs_per_setting * cfg.pairs_per_run;
        assert!(
            r.uncut.resolved_pairs * 100 >= expected_pairs * 98
                && r.cut.resolved_pairs * 100 >= expected_pairs * 98,
            "seed={seed}: detection loophole check failed: resolved ({},{}) / {expected_pairs}",
            r.uncut.resolved_pairs,
            r.cut.resolved_pairs
        );
        assert!(
            (r.uncut.mean_p_a_plus - 0.5).abs() < 0.06
                && (r.uncut.mean_p_b_plus - 0.5).abs() < 0.06,
            "seed={seed}: local marginals must be 50/50"
        );
    }
}

#[test]
fn exp_12b_bell_causal_order_symmetry() {
    for seed in [7u32, 42, 137] {
        let cfg = default_cfg(seed);
        let r = run_bell_order_symmetry(&cfg);
        println!(
            "[12B seed={seed}] div_err={} | ALICE-FIRST: S={:.3} t=({:.1}->{:.1}) NS=({:.3},{:.3}) | BOB-FIRST: S={:.3} t=({:.1}<-{:.1}) NS=({:.3},{:.3})",
            r.max_div_err,
            r.alice_first.s_chsh,
            r.alice_first.mean_t_alice,
            r.alice_first.mean_t_bob,
            r.alice_first.max_no_signaling_a,
            r.alice_first.max_no_signaling_b,
            r.bob_first.s_chsh,
            r.bob_first.mean_t_alice,
            r.bob_first.mean_t_bob,
            r.bob_first.max_no_signaling_a,
            r.bob_first.max_no_signaling_b,
        );
        assert_eq!(r.max_div_err, 0);
        assert!(r.alice_first.mean_t_alice + 2.0 < r.alice_first.mean_t_bob);
        assert!(r.bob_first.mean_t_bob + 2.0 < r.bob_first.mean_t_alice);
        assert!(r.alice_first.s_chsh > 2.55 && r.bob_first.s_chsh > 2.55);
        assert!(
            (r.alice_first.s_chsh - r.bob_first.s_chsh).abs() < 0.30,
            "seed={seed}: CHSH violation must be symmetric under causal arrival order"
        );
        let expected_pairs = 4 * cfg.runs_per_setting * cfg.pairs_per_run;
        assert!(
            r.alice_first.resolved_pairs * 100 >= expected_pairs * 98
                && r.bob_first.resolved_pairs * 100 >= expected_pairs * 98,
            "seed={seed}: detection loophole check failed in 11B"
        );
        assert!(r.alice_first.max_no_signaling_a < 0.10 && r.alice_first.max_no_signaling_b < 0.10);
        assert!(r.bob_first.max_no_signaling_a < 0.10 && r.bob_first.max_no_signaling_b < 0.10);
    }
}

#[test]
fn exp_12c_bell_manifestation_decoherence_boundary() {
    for seed in [7u32, 42, 137] {
        let cfg = default_cfg(seed);
        let r = run_bell_decoherence(&cfg);
        println!(
            "[12C seed={seed}] p_cut={:?} -> S={:?} | max_NS={:.3}",
            r.p_cuts,
            r.s_values.map(|x| (x * 1000.0).round() / 1000.0),
            r.max_no_signaling,
        );
        assert!(r.s_values[0] > 2.55, "p_cut=0.00 must be deep in quantum regime");
        assert!(r.s_values[1] > 2.15, "p_cut=0.25 must remain above Bell bound 2.0");
        assert!(r.s_values[3] < 2.00, "p_cut=0.75 must cross below Bell bound 2.0");
        assert!(r.s_values[4] < 1.75, "p_cut=1.00 must settle in classical manifested regime");
        assert!(
            r.s_values[0] > r.s_values[1]
                && r.s_values[1] > r.s_values[2]
                && r.s_values[2] > r.s_values[3]
                && r.s_values[3] > r.s_values[4],
            "seed={seed}: S(p_cut) must decrease strictly monotonically across the manifestation boundary: {:?}",
            r.s_values
        );
        assert!(r.max_no_signaling < 0.10);
    }
}

#[test]
fn exp_12d_bell_from_soliton_annihilation() {
    for seed in [7u32, 42, 137] {
        let cfg = BellAnnihilationConfig {
            seed,
            target_nodes: 8_000,
            max_ticks: 190,
            graph: GraphConfig::closed_s3(),
            soliton_radius: 2.60,
            separation: 5.0,
            stiffness_q: 64,
            skyrme_q: 3_500,
            pion_m_q: 8,
            keep_bulk_q: 4_070,
            em_c2_q: 192,
            coul_g_q: 512,
            evolve_ticks: 130,
            runs_per_setting: 45,
            pairs_per_run: 12,
        };
        let r = run_bell_from_annihilation(&cfg);
        println!(
            "[12D seed={seed}] core={}->{} B0={} unfold@t={} rest_div_err={} d_AB>={} peak_U1={} pol_dot={:.3} | UNCUT: S={:.3} E={:?} P=({:.3},{:.3}) NS=({:.3},{:.3}) t=({:.1},{:.1}) n={} | CUT: S={:.3} NS=({:.3},{:.3}) n={}",
            r.core_init,
            r.core_final,
            r.b_init,
            r.unfold_tick,
            r.rest_zone_div_err,
            r.min_pair_bfs_sep,
            r.peak_u1_flux,
            r.mean_pol_dot,
            r.uncut.s_chsh,
            r.uncut.correlators.map(|x| (x * 1000.0).round() / 1000.0),
            r.uncut.mean_p_a_plus,
            r.uncut.mean_p_b_plus,
            r.uncut.max_no_signaling_a,
            r.uncut.max_no_signaling_b,
            r.uncut.mean_t_alice,
            r.uncut.mean_t_bob,
            r.uncut.resolved_pairs,
            r.cut.s_chsh,
            r.cut.max_no_signaling_a,
            r.cut.max_no_signaling_b,
            r.cut.resolved_pairs,
        );
        assert!(r.core_init >= 30 && r.core_final == 0, "pair must annihilate completely");
        assert_eq!(r.b_init, 0, "(+1, -1) pair must have B = 0");
        assert!(r.unfold_tick > 0, "native Fold must unfold upon annihilation");
        assert_eq!(r.rest_zone_div_err, 0, "per-vertex local Gauss law in distant rest zone must hold");
        assert!(r.min_pair_bfs_sep >= 11, "detectors must be separated by >= 11 3D hops");
        assert!(
            r.mean_pol_dot < -0.60,
            "seed={seed}: live S³ annihilation wave must stay antiparallel across amorphous S³ (got {:.3})",
            r.mean_pol_dot
        );
        assert!(
            r.uncut.s_chsh > 2.45 && r.uncut.s_chsh <= 3.10,
            "seed={seed}: uncut annihilation Bell CHSH must exceed 2.45, got {:.3}",
            r.uncut.s_chsh
        );
        assert!(
            r.cut.s_chsh <= 2.00,
            "seed={seed}: cut manifested 3D annihilation wave must obey S <= 2.00, got {:.3}",
            r.cut.s_chsh
        );
        let expected_pairs = 4 * cfg.runs_per_setting * cfg.pairs_per_run;
        assert!(
            r.uncut.resolved_pairs * 100 >= expected_pairs * 95
                && r.cut.resolved_pairs * 100 >= expected_pairs * 95,
            "seed={seed}: detection loophole check failed in 11D: ({},{}) / {expected_pairs}",
            r.uncut.resolved_pairs,
            r.cut.resolved_pairs
        );
        assert!(
            r.uncut.mean_t_alice >= 20.0 && r.uncut.mean_t_bob > r.uncut.mean_t_alice + 10.0,
            "seed={seed}: causal arrival order violated in 11D: t=({:.1},{:.1})",
            r.uncut.mean_t_alice,
            r.uncut.mean_t_bob
        );
        assert!(
            (r.uncut.mean_p_a_plus - 0.5).abs() < 0.08
                && (r.uncut.mean_p_b_plus - 0.5).abs() < 0.08,
            "seed={seed}: local 50/50 marginals violated in 11D: ({:.3},{:.3})",
            r.uncut.mean_p_a_plus,
            r.uncut.mean_p_b_plus
        );
        assert!(
            r.uncut.max_no_signaling_a < 0.14 && r.uncut.max_no_signaling_b < 0.14,
            "seed={seed}: no-signaling exceeded: ({:.3}, {:.3})",
            r.uncut.max_no_signaling_a,
            r.uncut.max_no_signaling_b
        );
    }
}
