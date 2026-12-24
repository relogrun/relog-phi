use relog_phi::core::field::FieldConfig;
use relog_phi::core::graph::GraphConfig;
use relog_phi::experiments::exp_02_waves::{self, WaveConfig, WaveMode};

#[test]
fn pulse_3d_light_cone_constant_speed_and_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut c_sum = 0.0;
    let mut decay_sum = 0.0;
    for &seed in &seeds {
        let cfg = WaveConfig {
            mode: WaveMode::Pulse,
            seed,
            target_nodes: 12_000,
            max_ticks: 600,
            graph: GraphConfig::flat_3d(),
            field: FieldConfig {
                stiffness_q: 2048,
                keep_bulk_q: 4096,
                keep_rim_q: 3200,
            },
            wave_ticks: 64,
            source_period: 16,
            source_amp: 16_000,
            slit_sep: 14,
            slit_half_width: 1,
            screen_dist: 14,
            source_dist: 10,
        };
        let (_g, _f, _setup, r) = exp_02_waves::run(&cfg);
        println!(
            "[3D pulse seed={seed:>4}] leak={} c={:.3} (R²={:.4}) arrival_std={:.1}% A~1/r^{:.2} (R²={:.4})",
            r.max_outside_cone, r.wave_speed_c, r.speed_r2, r.arrival_aniso_pct, r.amp_decay_exp, r.amp_decay_r2
        );
        assert_eq!(r.max_outside_cone, 0, "seed {seed}: causal light cone violated!");
        assert!((0.25..=0.50).contains(&r.wave_speed_c), "seed {seed}: unexpected speed c={:.3}", r.wave_speed_c);
        assert!(r.speed_r2 >= 0.985, "seed {seed}: wave speed not linear: R²={:.4}", r.speed_r2);
        assert!(r.arrival_aniso_pct < 25.0, "seed {seed}: wavefront too anisotropic: {:.1}%", r.arrival_aniso_pct);
        assert!((0.90..=1.60).contains(&r.amp_decay_exp), "seed {seed}: unexpected decay 1/r^{:.2}", r.amp_decay_exp);
        assert!(r.amp_decay_r2 >= 0.98, "seed {seed}: amplitude decay R²={:.4}", r.amp_decay_r2);
        c_sum += r.wave_speed_c;
        decay_sum += r.amp_decay_exp;
    }
    let c_mean = c_sum / seeds.len() as f64;
    let decay_mean = decay_sum / seeds.len() as f64;
    println!("[3D pulse 5-seed mean @ 12k] c = {c_mean:.3} hops/tick, A ~ 1/r^{decay_mean:.2}");
}

#[test]
fn double_slit_feynman_interference_and_single_slit_control() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut vis_sum = 0.0;
    let mut max_sum = 0.0;
    let mut min_sum = 0.0;
    for &seed in &seeds {
        let cfg = WaveConfig {
            mode: WaveMode::DoubleSlit,
            seed,
            target_nodes: 30_000,
            max_ticks: 800,
            graph: GraphConfig::flat_3d(),
            field: FieldConfig {
                stiffness_q: 2048,
                keep_bulk_q: 4096,
                keep_rim_q: 3200,
            },
            wave_ticks: 240,
            source_period: 24,
            source_amp: 12_000,
            slit_sep: 8,
            slit_half_width: 1,
            screen_dist: 7,
            source_dist: 4,
        };
        let (_g, _f, setup, r) = exp_02_waves::run(&cfg);
        println!(
            "[double slit seed={seed:>4}] wall={} slitA={} slitB={} screen={} max={:.2}x min={:.2}x vis={:.3}",
            setup.wall_nodes.len(),
            setup.slit_a_nodes.len(),
            setup.slit_b_nodes.len(),
            setup.screen_nodes.len(),
            r.max_constructive_ratio,
            r.min_destructive_ratio,
            r.fringe_visibility
        );
        assert!(
            r.max_constructive_ratio >= 1.15,
            "seed {seed}: expected constructive enhancement >= 1.15x, got {:.2}x",
            r.max_constructive_ratio
        );
        assert!(
            r.min_destructive_ratio < 0.95,
            "seed {seed}: expected destructive cancellation < 0.95x, got {:.2}x",
            r.min_destructive_ratio
        );
        vis_sum += r.fringe_visibility;
        max_sum += r.max_constructive_ratio;
        min_sum += r.min_destructive_ratio;
    }
    let vis_mean = vis_sum / seeds.len() as f64;
    let max_mean = max_sum / seeds.len() as f64;
    let min_mean = min_sum / seeds.len() as f64;
    println!(
        "[double slit 5-seed mean @ 30k] max = {max_mean:.2}x, min = {min_mean:.2}x, visibility = {vis_mean:.3}"
    );
    assert!(max_mean >= 1.30, "5-seed mean constructive peak too low: {max_mean:.2}x");
    assert!(min_mean <= 0.65, "5-seed mean destructive trough too high: {min_mean:.2}x");
    assert!(vis_mean >= 0.40, "5-seed mean visibility too low: {vis_mean:.3}");

    // Single-slit A/B control on the exact same grown metric: ratio identically 1.00, visibility 0.00.
    let single_cfg = WaveConfig {
        mode: WaveMode::SingleSlit,
        seed: 42,
        target_nodes: 30_000,
        max_ticks: 800,
        graph: GraphConfig::flat_3d(),
        field: FieldConfig {
            stiffness_q: 2048,
            keep_bulk_q: 4096,
            keep_rim_q: 3200,
        },
        wave_ticks: 180,
        source_period: 24,
        source_amp: 12_000,
        slit_sep: 8,
        slit_half_width: 1,
        screen_dist: 7,
        source_dist: 4,
    };
    let (_g, _f, _setup, rs) = exp_02_waves::run(&single_cfg);
    assert_eq!(rs.fringe_visibility, 0.0);
    assert!(
        rs.screen_bins.len() >= 6,
        "single-slit control should span multiple Δr bins across the screen, got {}",
        rs.screen_bins.len()
    );
    assert!(
        rs.screen_bins.iter().all(|b| b.i_both > 0.0),
        "single-slit wave must actually transmit positive intensity across all detector bins"
    );
}

#[test]
fn audit_barrier_seal_superposition_and_dispersion() {
    use relog_phi::core::graph::Graph;
    use std::collections::VecDeque;

    let cfg = WaveConfig {
        mode: WaveMode::DoubleSlit,
        seed: 42,
        target_nodes: 30_000,
        max_ticks: 800,
        graph: GraphConfig::flat_3d(),
        field: FieldConfig {
            stiffness_q: 2048,
            keep_bulk_q: 4096,
            keep_rim_q: 3200,
        },
        wave_ticks: 180,
        source_period: 24,
        source_amp: 12_000,
        slit_sep: 8,
        slit_half_width: 1,
        screen_dist: 7,
        source_dist: 4,
    };

    let mut graph = Graph::new(cfg.graph, cfg.seed);
    graph.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (base, setup) = exp_02_waves::prepare(&graph, &cfg);

    // 1. Sealed-barrier check: close BOTH slits -> screen amplitude must stay identically 0.
    let mut f_closed = base.clone();
    for &u in &setup.slit_a_nodes {
        f_closed.blocked[u] = true;
    }
    for &u in &setup.slit_b_nodes {
        f_closed.blocked[u] = true;
    }
    let mut max_leak_closed = 0i32;
    for _ in 0..240 {
        exp_02_waves::drive_sources(&mut f_closed, &setup, &cfg);
        f_closed.step(&graph);
        for &u in &setup.screen_nodes {
            max_leak_closed = max_leak_closed.max(f_closed.amp(u).abs());
        }
    }
    println!("[audit 1: sealed barrier] max_screen_amp_when_both_closed = {max_leak_closed}");
    assert_eq!(max_leak_closed, 0, "wave leaked through closed barrier!");

    // 2. Superposition check: compare pointwise `amp_AB(u, t)` vs `amp_A(u, t) + amp_B(u, t)`
    //    across all screen nodes during steady state `t = 90..180`.
    let mut f_ab = base.clone();
    let mut f_a = base.clone();
    for &u in &setup.slit_b_nodes {
        f_a.blocked[u] = true;
    }
    let mut f_b = base.clone();
    for &u in &setup.slit_a_nodes {
        f_b.blocked[u] = true;
    }
    let mut err2 = 0.0f64;
    let mut sig2 = 0.0f64;
    let mut dot = 0.0f64;
    let mut sum2 = 0.0f64;
    for t in 1..=240 {
        exp_02_waves::drive_sources(&mut f_ab, &setup, &cfg);
        exp_02_waves::drive_sources(&mut f_a, &setup, &cfg);
        exp_02_waves::drive_sources(&mut f_b, &setup, &cfg);
        f_ab.step(&graph);
        f_a.step(&graph);
        f_b.step(&graph);
        if t >= 193 {
            for &u in &setup.screen_nodes {
                let y = f_ab.amp(u) as f64;
                let s = (f_a.amp(u) + f_b.amp(u)) as f64;
                err2 += (y - s) * (y - s);
                sig2 += y * y;
                sum2 += s * s;
                dot += y * s;
            }
        }
    }
    let rel_l2 = (err2 / sig2.max(1.0)).sqrt();
    let corr = dot / (sig2.sqrt() * sum2.sqrt()).max(1.0);
    println!(
        "[audit 2: superposition amp_AB vs amp_A+amp_B] corr = {corr:.5}, rel_L2_err = {:.2}%",
        rel_l2 * 100.0
    );
    assert!(corr > 0.98, "superposition broken: corr={corr:.4}");
    assert!(rel_l2 < 0.15, "superposition L2 error too large: {:.2}%", rel_l2 * 100.0);

    // 3. Path-difference check: verify `d(u, slit)` through `!blocked` matches full-graph BFS on screen.
    let masked_multi_bfs = |seeds: &[usize]| -> Vec<usize> {
        let mut d = vec![usize::MAX; graph.len()];
        let mut q = VecDeque::new();
        for &s in seeds {
            d[s] = 0;
            q.push_back(s);
        }
        while let Some(u) = q.pop_front() {
            for &v in &graph.adj[u] {
                if !base.blocked[v] && d[v] == usize::MAX {
                    d[v] = d[u] + 1;
                    q.push_back(v);
                }
            }
        }
        d
    };
    let da_open = masked_multi_bfs(&setup.slit_a_nodes);
    let db_open = masked_multi_bfs(&setup.slit_b_nodes);
    let mut dr_mismatch = 0usize;
    let mut max_dr_diff = 0i32;
    for &u in &setup.screen_nodes {
        let dr_open = da_open[u] as i32 - db_open[u] as i32;
        let diff = (dr_open - setup.delta_r[u]).abs();
        if diff > 0 {
            dr_mismatch += 1;
            max_dr_diff = max_dr_diff.max(diff);
        }
    }
    println!(
        "[audit 3: delta_r open vs full BFS] mismatches = {dr_mismatch}/{} (max_diff = {max_dr_diff})",
        setup.screen_nodes.len()
    );
    assert_eq!(dr_mismatch, 0, "open-path Δr diverged from full-graph BFS on screen");

    // 4. Wave-equation dispersion check: `c` should scale as `sqrt(stiffness_q)`.
    let mut speeds = Vec::new();
    for &k in &[1024i32, 2048, 4096] {
        let pcfg = WaveConfig {
            mode: WaveMode::Pulse,
            seed: 42,
            target_nodes: 12_000,
            max_ticks: 600,
            graph: GraphConfig::flat_3d(),
            field: FieldConfig {
                stiffness_q: k,
                keep_bulk_q: 4096,
                keep_rim_q: 3200,
            },
            wave_ticks: 64,
            source_period: 16,
            source_amp: 16_000,
            slit_sep: 8,
            slit_half_width: 1,
            screen_dist: 7,
            source_dist: 4,
        };
        let (_, _, _, r) = exp_02_waves::run(&pcfg);
        speeds.push((k, r.wave_speed_c, r.speed_r2));
    }
    let ratio_1 = speeds[1].1 / speeds[0].1;
    let ratio_2 = speeds[2].1 / speeds[1].1;
    println!(
        "[audit 4: dispersion c ~ sqrt(k)] k=1024: {:.4} (R²={:.4}), k=2048: {:.4} (R²={:.4}), k=4096: {:.4} (R²={:.4}) | ratios: {:.3}, {:.3} (theory sqrt(2)=1.414)",
        speeds[0].1, speeds[0].2, speeds[1].1, speeds[1].2, speeds[2].1, speeds[2].2, ratio_1, ratio_2
    );
    assert!((1.30..=1.52).contains(&ratio_1), "dispersion ratio_1 off: {ratio_1:.3}");
    assert!((1.30..=1.52).contains(&ratio_2), "dispersion ratio_2 off: {ratio_2:.3}");
}
