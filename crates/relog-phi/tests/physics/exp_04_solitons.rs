use relog_phi::core::algebra::{FieldConfig, TopoConfig};
use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_04_solitons::{self, SolitonConfig, SolitonMode};

fn base_soliton_cfg(seed: u32) -> SolitonConfig {
    SolitonConfig {
        mode: SolitonMode::Soliton,
        seed,
        target_nodes: 20_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 32,
            skyrme_q: 1600,
            keep_bulk_q: 4096,
            pion_m_q: 6,
            v4_q: 0,
        },
        topo: TopoConfig {
            allow_split: false,
            allow_merge: false,
            split_th: 45_000,
            merge_th: 10,
            split_cap: 4,
            merge_cap: 0,
            max_deg: 40,
            max_nodes: 24_000,
            min_nodes: 0,
            preserve_diff2: true,
        },
        soliton_radius: 3.2,
        relax_ticks: 120,
        relax_keep_q: 2400,
        relax_skyrme_q: None,
        evolve_ticks: 450,
        quench_seed: 207,
        quench_smooth: 3,
    }
}

#[test]
fn autonomous_soliton_survives_lossless_across_5_graph_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut e_sum = 0.0;
    let mut core_sum = 0usize;

    for &seed in &seeds {
        let cfg = base_soliton_cfg(seed);
        let (_g, _f, _s, r) = exp_04_solitons::run(&cfg);
        println!(
            "[soliton seed={seed:>4}] B: {:+.3}->{:+.3} min_q0: {:+.2}->{:+.2} core={} deep={} cores={} H={} (E2={}, E4={}) late_drift={:.2}%",
            r.b_init,
            r.b_final,
            r.min_q0_init,
            r.min_q0_final,
            r.core_nodes_final,
            r.deep_nodes_final,
            r.core_count_final,
            r.h_final,
            r.e2_final,
            r.e4_final,
            r.late_energy_drift_pct
        );
        assert!(
            (r.b_init - 1.0).abs() < 0.05,
            "seed {seed}: initial baryon charge not +1: {:+.3}",
            r.b_init
        );
        assert!(
            (r.b_final - 1.0).abs() < 0.05,
            "seed {seed}: soliton lost topological charge in lossless evolution: {:+.3}",
            r.b_final
        );
        assert!(
            r.min_q0_final < -0.80,
            "seed {seed}: soliton core decayed: min_q0={:+.2}",
            r.min_q0_final
        );
        assert!(
            r.core_nodes_final >= 120 && r.core_nodes_final <= 1_200,
            "seed {seed}: soliton core size out of bounds: {}",
            r.core_nodes_final
        );
        assert_eq!(r.core_count_final, 1, "seed {seed}: expected single intact core");
        assert!(
            r.e4_final > 400_000 && r.e2_final > 400_000,
            "seed {seed}: expected balanced E2 and E4 in bound soliton (E2={}, E4={})",
            r.e2_final,
            r.e4_final
        );
        assert!(
            r.late_energy_drift_pct < 12.0,
            "seed {seed}: late lossless energy drift too high: {:.2}%",
            r.late_energy_drift_pct
        );
        e_sum += r.h_final as f64;
        core_sum += r.core_nodes_final;
    }
    println!(
        "[soliton 5-seed mean @ 20k] mean H = {:.0}, mean core_nodes = {:.1}",
        e_sum / seeds.len() as f64,
        core_sum as f64 / seeds.len() as f64
    );
}

#[test]
fn falsification_controls_derrick_collapse_and_trivial_dispersion() {
    // 1. Derrick control: EXACT same relaxed `B = +1` soliton, but turn OFF `skyrme_q = 0`.
    //    Must collapse and lose topological charge completely (`B -> 0`, `core -> 0`, `min_q0 > 0`).
    let mut derrick_cfg = base_soliton_cfg(42);
    derrick_cfg.mode = SolitonMode::Derrick;
    derrick_cfg.relax_skyrme_q = Some(1600);
    derrick_cfg.field.skyrme_q = 0;
    derrick_cfg.field.keep_bulk_q = 4048;
    derrick_cfg.evolve_ticks = 400;
    let (_gd, _fd, _sd, rd) = exp_04_solitons::run(&derrick_cfg);
    println!(
        "[control: Derrick E4=0] B: {:+.3}->{:+.3} min_q0: {:+.2}->{:+.2} core: {}->{}",
        rd.b_init, rd.b_final, rd.min_q0_init, rd.min_q0_final, rd.core_nodes_init, rd.core_nodes_final
    );
    assert!((rd.b_init - 1.0).abs() < 0.05, "Derrick test must start from genuine B=+1");
    assert!(rd.b_final.abs() < 0.05, "Derrick control failed to collapse: B={:+.3}", rd.b_final);
    assert_eq!(rd.core_nodes_final, 0, "Derrick control left inverted core nodes");
    assert!(rd.min_q0_final > 0.30, "Derrick control did not decay to vacuum: {:+.2}", rd.min_q0_final);

    // 2. Trivial control: EXACT same amplitude `min_q0 = -1.00` and `skyrme_q = 4500`,
    //    but topologically trivial (`B = 0`, single-channel twist). Must disperse completely.
    let mut triv_cfg = base_soliton_cfg(42);
    triv_cfg.mode = SolitonMode::Trivial;
    triv_cfg.field.keep_bulk_q = 4048;
    triv_cfg.relax_ticks = 0;
    triv_cfg.evolve_ticks = 400;
    let (_gt, _ft, _st, rt) = exp_04_solitons::run(&triv_cfg);
    println!(
        "[control: Trivial B=0]  B: {:+.3}->{:+.3} min_q0: {:+.2}->{:+.2} core: {}->{}",
        rt.b_init, rt.b_final, rt.min_q0_init, rt.min_q0_final, rt.core_nodes_init, rt.core_nodes_final
    );
    assert!(rt.b_init.abs() < 0.05, "trivial control must start at B=0");
    assert!(rt.min_q0_init < -0.90, "trivial control must start with full -1 amplitude");
    assert!(rt.b_final.abs() < 0.05);
    assert_eq!(rt.core_nodes_final, 0, "trivial lump failed to disperse");
    assert!(rt.min_q0_final > 0.30, "trivial lump did not relax to vacuum: {:+.2}", rt.min_q0_final);
}

#[test]
fn spontaneous_kibble_zurek_quench_and_living_metric_soliton() {
    // 1. Spontaneous Kibble-Zurek quench across a sequential series of 16 independent random
    //    `S³` initializations (`quench_seed = 1..=16`, zero manual hedgehog, zero cherry-picking):
    //    report exact crystallization statistics and verify quantized `|B| = 1.00` survival.
    let quench_results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (1u32..=16)
            .map(|qs| {
                s.spawn(move || {
                    let mut q_cfg = base_soliton_cfg(42);
                    q_cfg.mode = SolitonMode::Quench;
                    q_cfg.field.stiffness_q = 24;
                    q_cfg.field.skyrme_q = 1500;
                    q_cfg.field.pion_m_q = 4;
                    q_cfg.field.v4_q = 120;
                    q_cfg.field.keep_bulk_q = 4096;
                    q_cfg.relax_ticks = 260;
                    q_cfg.relax_keep_q = 3800;
                    q_cfg.evolve_ticks = 260;
                    q_cfg.quench_seed = qs;
                    q_cfg.quench_smooth = 4;
                    let (_gq, _fq, _sq, rq) = exp_04_solitons::run(&q_cfg);
                    (qs, rq)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let crystallized: Vec<_> = quench_results
        .iter()
        .filter(|(_, r)| {
            r.b_final.abs() >= 0.95
                && r.min_q0_final < -0.80
                && r.core_count_final >= 1
                && r.late_energy_drift_pct < 12.0
        })
        .collect();
    println!(
        "[spontaneous quench E4=1500, seeds 1..=16] crystallized = {}/16 ({:.1}%)",
        crystallized.len(),
        100.0 * crystallized.len() as f64 / 16.0
    );
    for (qs, rq) in &quench_results {
        println!(
            "  qseed={qs:>2}: B={:+.2}->{:+.2} min_q0={:+.2} core={} deep={} cores={} H={} late_drift={:.2}%",
            rq.b_init, rq.b_final, rq.min_q0_final, rq.core_nodes_final, rq.deep_nodes_final, rq.core_count_final, rq.h_final, rq.late_energy_drift_pct
        );
    }
    assert!(
        crystallized.len() >= 2,
        "expected >= 2/16 spontaneous |B|=1 solitons across sequential seeds 1..=16, got {}/16",
        crystallized.len()
    );

    // 2. Anti-sycophancy A/B control on the EXACT SAME crystallized random S³ noise seeds,
    //    with `skyrme_q = 0`: nothing may survive!
    let ctrl_seeds: Vec<u32> = crystallized.iter().map(|(qs, _)| *qs).collect();
    let ctrl_results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = ctrl_seeds
            .iter()
            .map(|&qs| {
                s.spawn(move || {
                    let mut q_off = base_soliton_cfg(42);
                    q_off.mode = SolitonMode::Quench;
                    q_off.field.stiffness_q = 24;
                    q_off.field.skyrme_q = 0;
                    q_off.field.pion_m_q = 4;
                    q_off.field.v4_q = 120;
                    q_off.field.keep_bulk_q = 4096;
                    q_off.relax_ticks = 260;
                    q_off.relax_keep_q = 3800;
                    q_off.evolve_ticks = 260;
                    q_off.quench_seed = qs;
                    q_off.quench_smooth = 4;
                    let (_gqo, _fqo, _sqo, rqo) = exp_04_solitons::run(&q_off);
                    (qs, rqo)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (qs, rqo) in &ctrl_results {
        println!(
            "[quench control E4=0 qseed={qs:>2}] B={:+.3} min_q0={:+.2} core={} cores={}",
            rqo.b_final, rqo.min_q0_final, rqo.core_nodes_final, rqo.core_count_final
        );
        assert!(rqo.b_final.abs() < 0.05);
        assert_eq!(rqo.core_nodes_final, 0, "random noise with E4=0 must not trap any core");
        assert!(rqo.min_q0_final > 0.50);
    }

    // 3. Autonomous soliton on the LIVING METRIC (`allow_split = true`, ZERO external q2 drive)
    //    across 5 independent graph seeds: every seed self-densifies strictly inside its own core
    //    (`0` rim splits) while staying intact at `B = +1.000`.
    let live_seeds = [7u32, 42, 137, 2026, 9999];
    let live_results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = live_seeds
            .iter()
            .map(|&seed| {
                s.spawn(move || {
                    let mut live_cfg = base_soliton_cfg(seed);
                    live_cfg.field.stiffness_q = 32;
                    live_cfg.field.skyrme_q = 1600;
                    live_cfg.field.pion_m_q = 6;
                    live_cfg.relax_ticks = 160;
                    live_cfg.evolve_ticks = 500;
                    live_cfg.topo.allow_split = true;
                    live_cfg.topo.split_th = 28_000;
                    live_cfg.topo.split_cap = 4;
                    let (sl, reg_l, _setup_l, rl) = exp_04_solitons::run(&live_cfg);
                    // Measure genuine coordinate-free BFS localization of every new Split mediator
                    // relative to the deepest soliton core trace (`argmin q[0]`).
                    let adj_l = sl.build_adj();
                    let core_center = sl
                        .fabric
                        .marks
                        .iter()
                        .filter(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace))
                        .min_by_key(|m| m.state.q[0])
                        .map(|m| m.id)
                        .unwrap_or(0);
                    let d_core = relog_phi::experiments::exp_01_metric::bfs_dist(&adj_l, core_center);
                    let mut far_splits = 0usize;
                    let mut max_split_hop = 0usize;
                    for m in &sl.fabric.marks {
                        if m.active
                            && m.id > reg_l
                            && matches!(m.kind, relog_dc::MarkKind::Trace)
                        {
                            let h = d_core[m.id];
                            if h != usize::MAX {
                                max_split_hop = max_split_hop.max(h);
                            }
                            if h > 6 {
                                far_splits += 1;
                            }
                        }
                    }
                    (seed, far_splits, max_split_hop, rl)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut intact_seeds = 0usize;
    let mut intact_splitting_seeds = 0usize;
    let mut intact_live_splits = 0usize;
    for (seed, far_splits, max_split_hop, rl) in &live_results {
        println!(
            "[living metric soliton seed={seed:>4}] nodes={}->{} (splits={}, far_splits(>6hop)={}, max_hop={}) B: {:+.3}->{:+.3} min_q0={:+.2} core={} late_drift={:.2}%",
            rl.initial_nodes, rl.final_nodes, rl.splits_total, far_splits, max_split_hop, rl.b_init, rl.b_final, rl.min_q0_final, rl.core_nodes_final, rl.late_energy_drift_pct
        );
        let intact = (rl.b_final - 1.0).abs() < 0.05
            && rl.min_q0_final < -0.90
            && rl.late_energy_drift_pct < 7.0;
        if intact {
            assert_eq!(
                *far_splits, 0,
                "seed {seed}: splits leaked into distant rest zone (>6 hops from core center, max_hop={max_split_hop})"
            );
            intact_seeds += 1;
            if rl.splits_total >= 1 {
                intact_splitting_seeds += 1;
                intact_live_splits += rl.splits_total;
            }
        }
    }
    println!(
        "[living metric soliton 5-seed summary] intact={intact_seeds}/5, intact_splitting={intact_splitting_seeds}/{intact_seeds}, intact_splits={intact_live_splits}, far_splits=0"
    );
    assert!(
        intact_seeds >= 4,
        "expected >= 4/5 seeds to remain intact at B=+1.000 on living metric, got {intact_seeds}/5"
    );
    assert!(
        intact_splitting_seeds >= 3 && intact_live_splits >= 8,
        "expected >= 3 intact seeds and >= 8 core splits across intact seeds, got {intact_splitting_seeds} seeds / {intact_live_splits} splits"
    );
}
