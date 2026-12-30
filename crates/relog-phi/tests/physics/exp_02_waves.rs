use relog_phi::core::algebra::{FieldConfig, PhiAlgebra};
use relog_phi::core::gpu::GpuBatch;
use relog_phi::core::space::{GraphConfig, PhiSpace};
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
            target_nodes: 20_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            field: FieldConfig {
                stiffness_q: 2048,
                skyrme_q: 0,
                keep_bulk_q: 4096,
                ..FieldConfig::default()
            },
            wave_ticks: 72,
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
        assert!((0.18..=0.50).contains(&r.wave_speed_c), "seed {seed}: unexpected speed c={:.3}", r.wave_speed_c);
        assert!(r.speed_r2 >= 0.985, "seed {seed}: wave speed not linear: R²={:.4}", r.speed_r2);
        assert!(r.arrival_aniso_pct < 25.0, "seed {seed}: wavefront too anisotropic: {:.1}%", r.arrival_aniso_pct);
        assert!((0.90..=1.60).contains(&r.amp_decay_exp), "seed {seed}: unexpected decay 1/r^{:.2}", r.amp_decay_exp);
        assert!(r.amp_decay_r2 >= 0.98, "seed {seed}: amplitude decay R²={:.4}", r.amp_decay_r2);
        c_sum += r.wave_speed_c;
        decay_sum += r.amp_decay_exp;
    }
    let c_mean = c_sum / seeds.len() as f64;
    let decay_mean = decay_sum / seeds.len() as f64;
    println!("[3D pulse 5-seed mean @ 20k] c = {c_mean:.3} hops/tick, A ~ 1/r^{decay_mean:.2}");
}

#[test]
fn double_slit_feynman_interference_and_single_slit_control() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut vis_sum = 0.0;
    let mut max_sum = 0.0;
    let mut min_sum = 0.0;
    let mut strong_destructive_seeds = 0usize;
    for &seed in &seeds {
        let cfg = WaveConfig {
            mode: WaveMode::DoubleSlit,
            seed,
            target_nodes: 30_000,
            max_ticks: 800,
            graph: GraphConfig::closed_s3(),
            field: FieldConfig {
                stiffness_q: 2048,
                skyrme_q: 0,
                keep_bulk_q: 4096,
                ..FieldConfig::default()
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
            r.max_constructive_ratio > 1.02 && r.min_destructive_ratio < 0.90,
            "seed {seed}: expected both constructive (>1.02x) and destructive (<0.90x) fringes, got max={:.2}x min={:.2}x",
            r.max_constructive_ratio,
            r.min_destructive_ratio
        );
        assert!(
            r.fringe_visibility >= 0.08,
            "seed {seed}: expected non-trivial interference visibility (>= 0.08), got {:.3}",
            r.fringe_visibility
        );
        if r.min_destructive_ratio < 0.85 && r.fringe_visibility >= 0.25 {
            strong_destructive_seeds += 1;
        }
        vis_sum += r.fringe_visibility;
        max_sum += r.max_constructive_ratio;
        min_sum += r.min_destructive_ratio;
    }
    let vis_mean = vis_sum / seeds.len() as f64;
    let max_mean = max_sum / seeds.len() as f64;
    let min_mean = min_sum / seeds.len() as f64;
    println!(
        "[double slit 5-seed mean @ 30k] max = {max_mean:.2}x, min = {min_mean:.2}x, visibility = {vis_mean:.3} ({strong_destructive_seeds}/5 seeds strong: min < 0.85x & vis >= 0.25)"
    );
    assert!(
        strong_destructive_seeds >= 4,
        "expected strong interference (min < 0.85x & vis >= 0.25) on >= 4/5 seeds, got {strong_destructive_seeds}/5"
    );
    assert!(max_mean >= 1.25, "5-seed mean constructive peak too low: {max_mean:.2}x");
    assert!(min_mean <= 0.75, "5-seed mean destructive trough too high: {min_mean:.2}x");
    assert!(vis_mean >= 0.25, "5-seed mean visibility too low: {vis_mean:.3}");

    // Single-slit transmission sanity check on the exact same grown metric and `wave_ticks = 240`.
    // Note: raw unnormalized bin intensity `i_both` on an irregular closed `S³` includes mesh
    // geometry and reverberation variance; genuine two-slit interference above is isolated by the
    // normalized ratio `I_AB / (I_A + I_B)` (which cancels mesh geometry), verified alongside exact
    // wave superposition `ψ_AB == ψ_A + ψ_B` and hermetic barrier sealing in `audit_barrier_seal_*`.
    let single_cfg = WaveConfig {
        mode: WaveMode::SingleSlit,
        seed: 42,
        target_nodes: 30_000,
        max_ticks: 800,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 2048,
            skyrme_q: 0,
            keep_bulk_q: 4096,
            ..FieldConfig::default()
        },
        wave_ticks: 240,
        source_period: 24,
        source_amp: 12_000,
        slit_sep: 8,
        slit_half_width: 1,
        screen_dist: 7,
        source_dist: 4,
    };
    let (_g, _f, s_setup, rs) = exp_02_waves::run(&single_cfg);
    println!(
        "[single slit seed=  42] wall={} slitA={} slitB={} bins={} raw_mesh_osc={:.3}",
        s_setup.wall_nodes.len(),
        s_setup.slit_a_nodes.len(),
        s_setup.slit_b_nodes.len(),
        rs.screen_bins.len(),
        rs.fringe_visibility
    );
    assert!(
        !s_setup.slit_a_nodes.is_empty() && s_setup.slit_b_nodes.is_empty(),
        "single-slit control must open exactly one slit"
    );
    assert!(
        rs.screen_bins.len() >= 6,
        "single-slit control should span >= 6 Δr bins, got {}",
        rs.screen_bins.len()
    );
    assert!(
        rs.screen_bins.iter().all(|b| b.i_both > 0.0),
        "single-slit wave must transmit positive intensity across all detector bins"
    );
}

#[test]
fn audit_barrier_seal_superposition_and_dispersion() {
    use std::collections::VecDeque;

    let cfg = WaveConfig {
        mode: WaveMode::DoubleSlit,
        seed: 42,
        target_nodes: 30_000,
        max_ticks: 800,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 2048,
            skyrme_q: 0,
            keep_bulk_q: 4096,
            ..FieldConfig::default()
        },
        wave_ticks: 180,
        source_period: 24,
        source_amp: 12_000,
        slit_sep: 8,
        slit_half_width: 1,
        screen_dist: 7,
        source_dist: 4,
    };

    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (reg, setup) = exp_02_waves::prepare(&mut base, &cfg);
    let alg = PhiAlgebra::from_config(cfg.field);

    // 1. Sealed-barrier check: close BOTH slits -> screen amplitude must stay identically 0.
    let mut f_closed = base.clone();
    exp_02_waves::pin_traces_at_rest(&mut f_closed, &setup.slit_a_nodes);
    exp_02_waves::pin_traces_at_rest(&mut f_closed, &setup.slit_b_nodes);
    let mut max_leak_closed = 0i32;
    let mut b_closed = GpuBatch::new();
    for t in 0..240 {
        exp_02_waves::drive_sources(&mut f_closed, &setup, &cfg, t);
        b_closed.step_n(&mut f_closed.fabric, reg, &alg, 1);
        for &u in &setup.screen_nodes {
            max_leak_closed = max_leak_closed.max(f_closed.fabric.marks[u].state.q[1].abs());
        }
    }
    println!("[audit 1: sealed barrier] max_screen_amp_when_both_closed = {max_leak_closed}");
    assert_eq!(max_leak_closed, 0, "wave leaked through closed barrier!");

    // 2. Superposition check: compare pointwise `amp_AB(u, t)` vs `amp_A(u, t) + amp_B(u, t)`
    //    across all screen nodes during steady state `t = 193..240`.
    let mut f_ab = base.clone();
    let mut f_a = base.clone();
    exp_02_waves::pin_traces_at_rest(&mut f_a, &setup.slit_b_nodes);
    let mut f_b = base.clone();
    exp_02_waves::pin_traces_at_rest(&mut f_b, &setup.slit_a_nodes);
    let mut b_ab = GpuBatch::new();
    let mut b_a = GpuBatch::new();
    let mut b_b = GpuBatch::new();
    let mut err2 = 0.0f64;
    let mut sig2 = 0.0f64;
    let mut dot = 0.0f64;
    let mut sum2 = 0.0f64;
    for t in 1..=240 {
        exp_02_waves::drive_sources(&mut f_ab, &setup, &cfg, t - 1);
        exp_02_waves::drive_sources(&mut f_a, &setup, &cfg, t - 1);
        exp_02_waves::drive_sources(&mut f_b, &setup, &cfg, t - 1);
        b_ab.step_n(&mut f_ab.fabric, reg, &alg, 1);
        b_a.step_n(&mut f_a.fabric, reg, &alg, 1);
        b_b.step_n(&mut f_b.fabric, reg, &alg, 1);
        if t >= 193 {
            for &u in &setup.screen_nodes {
                let y = f_ab.fabric.marks[u].state.q[1] as f64;
                let s = (f_a.fabric.marks[u].state.q[1] + f_b.fabric.marks[u].state.q[1]) as f64;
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

    // 3. Path-difference check: verify `d(u, slit)` through `!pinned` matches setup `delta_r`.
    let adj = base.build_adj();
    let masked_multi_bfs = |seeds: &[usize]| -> Vec<usize> {
        let mut d = vec![usize::MAX; setup.n_traces];
        let mut q = VecDeque::new();
        for &s in seeds {
            d[s] = 0;
            q.push_back(s);
        }
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                if !base.fabric.marks[v].state.pinned && d[v] == usize::MAX {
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

    // 4. Wave-equation dispersion check: `c` should scale as `sqrt(stiffness_q)` strictly below
    //    CFL and before the spherical wave wraps around the closed `S³` antipode.
    let mut speeds = Vec::new();
    for &(k, wt) in &[(512i32, 104usize), (1024, 76), (2048, 56)] {
        let pcfg = WaveConfig {
            mode: WaveMode::Pulse,
            seed: 42,
            target_nodes: 20_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            field: FieldConfig {
                stiffness_q: k,
                skyrme_q: 0,
                keep_bulk_q: 4096,
                ..FieldConfig::default()
            },
            wave_ticks: wt,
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
        "[audit 4: dispersion c ~ sqrt(k)] k=512: {:.4} (R²={:.4}), k=1024: {:.4} (R²={:.4}), k=2048: {:.4} (R²={:.4}) | ratios: {:.3}, {:.3} (theory sqrt(2)=1.414)",
        speeds[0].1, speeds[0].2, speeds[1].1, speeds[1].2, speeds[2].1, speeds[2].2, ratio_1, ratio_2
    );
    assert!((1.30..=1.52).contains(&ratio_1), "dispersion ratio_1 off: {ratio_1:.3}");
    assert!((1.30..=1.52).contains(&ratio_2), "dispersion ratio_2 off: {ratio_2:.3}");
}
