use relog_phi::core::algebra::{FieldConfig, Q_R};
use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_05_spin_pairs::{
    self, PairConfig, PairMode, SpinBeltConfig,
};

#[test]
fn spin_720_unwinds_while_360_traps_and_2d_so2_control_blocks_both() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let field = FieldConfig {
        stiffness_q: 2048,
        skyrme_q: 0,
        keep_bulk_q: 3840,
        ..FieldConfig::default()
    };

    let belt_results: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                s.spawn(move || {
                    let r360 = exp_05_spin_pairs::run_spin_belt(&SpinBeltConfig {
                        seed,
                        target_nodes: 8_000,
                        max_ticks: 200,
                        graph: GraphConfig::closed_s3(),
                        field,
                        turns_half: 1,
                        planar_s1: false,
                        evolve_ticks: 400,
                    });
                    let r720 = exp_05_spin_pairs::run_spin_belt(&SpinBeltConfig {
                        seed,
                        target_nodes: 8_000,
                        max_ticks: 200,
                        graph: GraphConfig::closed_s3(),
                        field,
                        turns_half: 2,
                        planar_s1: false,
                        evolve_ticks: 450,
                    });
                    (seed, r360, r720)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (seed, r360, r720) in belt_results {
        println!(
            "[3D S³ belt seed={seed:>4}] 360°: E2 {}->{} ({:.3}x) min_q0={:+.2} | 720°: E2 {}->{} ({:.4}x) min_q0={:+.2}",
            r360.e2_init, r360.e2_final, r360.e2_ratio, r360.min_q0_final,
            r720.e2_init, r720.e2_final, r720.e2_ratio, r720.min_q0_final
        );
        // `720°` starts with much higher energy than `360°`, yet unwinds almost completely to rest.
        assert!(r720.e2_init > r360.e2_init * 2);
        assert!(r360.e2_final > 50_000, "360° twist should remain trapped in S³, got E2={}", r360.e2_final);
        assert!(r360.min_q0_final < -0.95, "360° core must stay antipodal, got {:+.2}", r360.min_q0_final);
        assert!(
            r720.e2_ratio < 0.02 && r720.e2_final * 20 < r360.e2_final,
            "720° twist must unwind to rest in S³ (ratio={:.4}, e2_720={} vs e2_360={})",
            r720.e2_ratio,
            r720.e2_final,
            r360.e2_final
        );
        assert!(r720.min_q0_final > 0.90, "720° belt should relax to +I rest, got {:+.2}", r720.min_q0_final);
    }

    // 2D SO(2) / S¹ falsification control on closed 2-sphere `S²`: the exact same `turns_half = 2`
    // (`+I → -I → +I`) loop CANNOT unwind on S¹ (`π₁(SO(2)) = ℤ`), staying trapped at >100 000x
    // the residual energy of 3D S³ (`~22`), and `2-turn` (`turns_half = 4`) also remains trapped.
    let r2d_1 = exp_05_spin_pairs::run_spin_belt(&SpinBeltConfig {
        seed: 42,
        target_nodes: 8_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s2(),
        field,
        turns_half: 2,
        planar_s1: true,
        evolve_ticks: 500,
    });
    let r2d_2 = exp_05_spin_pairs::run_spin_belt(&SpinBeltConfig {
        seed: 42,
        target_nodes: 8_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s2(),
        field,
        turns_half: 4,
        planar_s1: true,
        evolve_ticks: 500,
    });
    println!(
        "[2D SO(2) control] 1-turn: E2 {}->{} ({:.3}x) min_q0={:+.2} | 2-turn: E2 {}->{} ({:.3}x) min_q0={:+.2}",
        r2d_1.e2_init, r2d_1.e2_final, r2d_1.e2_ratio, r2d_1.min_q0_final,
        r2d_2.e2_init, r2d_2.e2_final, r2d_2.e2_ratio, r2d_2.min_q0_final
    );
    assert!(r2d_1.e2_ratio > 0.25 && r2d_1.e2_final > 1_000_000 && r2d_1.min_q0_final < -0.90, "2D S¹ 1-turn must stay trapped");
    assert!(
        r2d_2.e2_final > 1_000_000 && r2d_2.min_q0_final < -0.90,
        "2D S¹ 2-turn must stay trapped (cannot unwind to rest like 3D S³ 720°), got E2={} min_q0={:+.2}",
        r2d_2.e2_final,
        r2d_2.min_q0_final
    );
}

#[test]
fn native_fold_lift_unfold_revise_discovers_spinor_doublet_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let results: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&seed| s.spawn(move || (seed, exp_05_spin_pairs::run_spinor_fold_revise(seed))))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (seed, r) in results {
        println!(
            "[Fold->Unfold->Revise seed={seed:>4}] rest=({},inv={:+}) unfold360={} revised={} (rev360={}) 360=({},inv={:+},lift_q0={},E2={}) 720=({},inv={:+},lift_q0={},E2={},min_q0={:+.2})",
            r.closed_at_rest, r.invariant_at_rest, r.unfolded_on_360, r.revised_to_spinor, r.revisions_after_360,
            r.closed_at_360, r.invariant_at_360, r.lifted_q0_at_360, r.e2_trapped_360,
            r.closed_at_720, r.invariant_at_720, r.lifted_q0_at_720, r.e2_unwound_720, r.min_q0_after_720
        );
        assert!(r.closed_at_rest && r.invariant_at_rest == 1);
        assert!(r.unfolded_on_360, "coarse SO(3) Fold must Unfold on trapped 360° twist");
        assert!(r.revised_to_spinor && r.revisions_after_360 == 1, "regime must Revise once on 360° to promote AXIS_SPINOR");
        assert!(r.closed_at_360 && r.invariant_at_360 == -1 && r.lifted_q0_at_360 == -Q_R);
        assert!(r.e2_trapped_360 > 50_000);
        assert!(r.closed_at_720 && r.invariant_at_720 == 1 && r.lifted_q0_at_720 == Q_R);
        assert!(r.e2_unwound_720 * 20 < r.e2_trapped_360);
        assert!(r.min_q0_after_720 > 0.90);
    }
}

#[test]
fn soliton_pairs_annihilation_vs_same_charge_conservation_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let make_cfg = |mode: PairMode, seed: u32| PairConfig {
        mode,
        seed,
        target_nodes: 20_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 32,
            skyrme_q: 1600,
            keep_bulk_q: 4064,
            pion_m_q: 4,
            v4_q: 0,
        },
        soliton_radius: 3.0,
        separation: 5.8,
        relax_ticks: 35,
        relax_keep_q: 2400,
        evolve_ticks: 400,
    };

    let results: Vec<_> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for &seed in &seeds {
            for mode in [PairMode::Annihilate, PairMode::SameRepulsive, PairMode::SameAttractive] {
                let cfg = make_cfg(mode, seed);
                handles.push(s.spawn(move || (seed, exp_05_spin_pairs::run_soliton_pair(&cfg))));
            }
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (idx, &seed) in seeds.iter().enumerate() {
        let r_ann = results[idx * 3].1;
        let r_rep = results[idx * 3 + 1].1;
        let r_att = results[idx * 3 + 2].1;
        for (tag, r) in [("(+1,-1) ann", r_ann), ("(+1,+1) rep", r_rep), ("(+1,+1) att", r_att)] {
            println!(
                "[pair seed={seed:>4} {tag}] B: {:+.2}->{:+.2} core: {}->{} (cnt {}->{}) rms: {:.2}->{:.2} min_q0: {:+.2}->{:+.2} H: {}->{} ({:.2}x) fold: init={} fin={} unfolds={}",
                r.b_init, r.b_final, r.core_nodes_init, r.core_nodes_final, r.core_count_init, r.core_count_final,
                r.core_rms_init, r.core_rms_final, r.min_q0_init, r.min_q0_final,
                r.h_init, r.h_final, r.h_retained_ratio, r.fold_closed_initially, r.fold_closed_finally, r.fold_unfolds
            );
        }
    }

    for (idx, &seed) in seeds.iter().enumerate() {
        let r_ann = results[idx * 3].1;
        let r_rep = results[idx * 3 + 1].1;
        let r_att = results[idx * 3 + 2].1;

        // 1. Opposite pair (+1, -1) annihilates into waves and triggers native Fold Unfold.
        assert!(r_ann.b_init.abs() < 0.25 && r_ann.core_nodes_init >= 100);
        assert!(r_ann.fold_closed_initially, "seed {seed}: pair Fold should close initially");
        assert_eq!(r_ann.core_nodes_final, 0, "seed {seed}: (+1,-1) pair must annihilate completely");
        assert!(r_ann.min_q0_final > 0.40, "seed {seed}: (+1,-1) must relax toward rest, got {:+.2}", r_ann.min_q0_final);
        assert!(r_ann.b_final.abs() < 0.10, "seed {seed}: (+1,-1) final B must be ~0, got {:+.2}", r_ann.b_final);
        assert!(r_ann.fold_unfolds >= 1, "seed {seed}: annihilation must trigger native relog-dc Unfold");

        // 2. Same-charge pairs (+1, +1) strictly conserve exact π₃(S³) charge B = +2 from
        //    start to finish and keep native relog-dc Fold closed.
        for (name, r_same) in [("repulsive", r_rep), ("attractive", r_att)] {
            assert!(
                (r_same.b_init - 2.0).abs() < 0.05 && r_same.core_nodes_init >= 200,
                "seed {seed} {name}: initial exact π₃(S³) B must be +2, got {:+.2} (core={})",
                r_same.b_init,
                r_same.core_nodes_init
            );
            assert!(
                (r_same.b_final - 2.0).abs() < 0.05,
                "seed {seed} {name}: final exact π₃(S³) B must remain +2, got {:+.2}",
                r_same.b_final
            );
            assert!(
                r_same.core_nodes_final >= 400 && r_same.min_q0_final < -0.90,
                "seed {seed} {name}: (+1,+1) pair lost core (nodes={}, min_q0={:+.2})",
                r_same.core_nodes_final,
                r_same.min_q0_final
            );
            assert!(
                r_same.h_retained_ratio > r_ann.h_retained_ratio + 0.30,
                "seed {seed} {name}: (+1,+1) must retain much more localized energy than (+1,-1) ({:.2}x vs {:.2}x)",
                r_same.h_retained_ratio,
                r_ann.h_retained_ratio
            );
            assert!(
                r_same.fold_closed_initially && r_same.fold_closed_finally && r_same.fold_unfolds == 0,
                "seed {seed} {name}: (+1,+1) Fold must remain intact (init={} fin={} unfolds={})",
                r_same.fold_closed_initially,
                r_same.fold_closed_finally,
                r_same.fold_unfolds
            );
        }

        // 3. Initial Skyrme channel force: the 180° iso-rotated channel starts strictly tighter
        //    and lower energy than the 0° repulsive channel, before both settle into the unique
        //    B = +2 bound torus (`B_final = +2.00`, `Fold` intact).
        assert!(
            r_att.core_rms_init < r_rep.core_rms_init && r_att.h_init < r_rep.h_init,
            "seed {seed}: 180° attractive channel should start tighter and lower energy than 0° repulsive (rms {:.2} vs {:.2}, H {} vs {})",
            r_att.core_rms_init,
            r_rep.core_rms_init,
            r_att.h_init,
            r_rep.h_init
        );
    }
}
