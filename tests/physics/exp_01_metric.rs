use relog_phi::core::graph::GraphConfig;
use relog_phi::experiments::exp_01_metric::{self, MetricConfig};

#[test]
fn flat_3d_scale_invariance_and_5_seeds() {
    // 1. Scale invariance on seed 42: `8k -> 12k -> 20k` stays near `D ≈ 3.00`
    let mut dims_by_scale = Vec::new();
    for &target_nodes in &[8_000usize, 12_000, 20_000] {
        let cfg = MetricConfig {
            seed: 42,
            target_nodes,
            max_ticks: 600,
            graph: GraphConfig::flat_3d(),
        };
        let (_g, r) = exp_01_metric::run(&cfg);
        println!(
            "[scale N={target_nodes}] ticks={} D={:.2} (R²={:.3}) Δφ=1/r^{:.2} (R²={:.3}, std/avg={:.1}%) deg_max={} deg<=2={:.2}% Δgen<={}",
            r.ticks, r.dim, r.r2_s, r.beta_flux, r.r2_flux, r.phi_aniso_pct, r.deg_max, r.deg_le_2_pct, r.max_edge_gen_gap
        );
        assert_eq!(r.nodes, target_nodes);
        assert!(r.max_edge_gen_gap <= 1, "causal phase invariant violated: Δgen={}", r.max_edge_gen_gap);
        assert!((2.75..=3.20).contains(&r.dim), "D out of 3D band at N={target_nodes}: {:.2}", r.dim);
        assert!(r.r2_flux >= 0.98, "Δφ R² too low at N={target_nodes}: {:.4}", r.r2_flux);
        assert!(r.phi_aniso_pct < 35.0, "harmonic shells too anisotropic at N={target_nodes}: {:.1}%", r.phi_aniso_pct);
        assert!(r.deg_max <= 24, "deg_max too high: {}", r.deg_max);
        assert!(r.deg_le_2_pct < 1.0, "too many degenerate vertices: {:.2}%", r.deg_le_2_pct);
        dims_by_scale.push(r.dim);
    }
    let drift = (dims_by_scale[2] - dims_by_scale[0]).abs();
    println!("[scale drift 8k -> 20k] |ΔD| = {drift:.3}");
    assert!(drift <= 0.25, "flat 3D drifted across scales: {dims_by_scale:?}");

    // 2. Multi-seed reproducibility: 5 independent integer seeds at N = 12_000
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut d_sum = 0.0;
    let mut f_sum = 0.0;
    for &seed in &seeds {
        let cfg = MetricConfig {
            seed,
            target_nodes: 12_000,
            max_ticks: 600,
            graph: GraphConfig::flat_3d(),
        };
        let (_g, r) = exp_01_metric::run(&cfg);
        println!(
            "[seed {seed:>4}] D={:.2} (R²={:.3}) Δφ=1/r^{:.2} (R²={:.3}, std/avg={:.1}%) deg_max={} deg<=2={:.2}% Δgen<={}",
            r.dim, r.r2_s, r.beta_flux, r.r2_flux, r.phi_aniso_pct, r.deg_max, r.deg_le_2_pct, r.max_edge_gen_gap
        );
        assert!(r.max_edge_gen_gap <= 1);
        assert!((2.75..=3.20).contains(&r.dim), "seed {seed} D={:.2}", r.dim);
        assert!((1.75..=2.25).contains(&r.beta_flux), "seed {seed} Δφ={:.2}", r.beta_flux);
        assert!(r.r2_flux >= 0.985, "seed {seed} r2_flux={:.4}", r.r2_flux);
        assert!(r.phi_aniso_pct < 35.0, "seed {seed} aniso={:.1}%", r.phi_aniso_pct);
        assert!(r.deg_max <= 24);
        d_sum += r.dim;
        f_sum += r.beta_flux;
    }
    let d_mean = d_sum / seeds.len() as f64;
    let f_mean = f_sum / seeds.len() as f64;
    println!("[5-seed mean @ 12k] D = {d_mean:.2}, Δφ = 1/r^{f_mean:.2}");
    assert!((2.85..=3.15).contains(&d_mean));
}

#[test]
fn regimes_and_ab_controls() {
    // 1D tube (`max_rank = Some(0)`): constant shell area -> D ≈ 1.00
    let (_, r1d) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 600,
        max_ticks: 1200,
        graph: GraphConfig::tube_1d(),
    });
    assert!(r1d.max_edge_gen_gap <= 1);
    assert!(r1d.dim < 1.25, "1D tube should have D ≈ 1.0, got {:.2}", r1d.dim);

    // Flat 2D disk (`C_6` + `max_rank = Some(1)`): D ≈ 2.00, Flux ~ 1/r
    let (_, r2d) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 4_000,
        max_ticks: 800,
        graph: GraphConfig::flat_2d(),
    });
    assert!(r2d.max_edge_gen_gap <= 1);
    assert!((1.80..=2.20).contains(&r2d.dim), "flat 2D should have D ≈ 2.0, got {:.2}", r2d.dim);
    assert!((0.80..=1.20).contains(&r2d.beta_flux), "flat 2D flux should be ~1/r, got 1/r^{:.2}", r2d.beta_flux);

    // Hyperbolic (`max_rank = None` at 20k): D drifts noticeably above 3.25
    let (_, r_hyp) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 20_000,
        max_ticks: 600,
        graph: GraphConfig::hyperbolic(),
    });
    assert!(r_hyp.max_edge_gen_gap <= 1);
    assert!(r_hyp.dim > 3.25, "hyperbolic regime at 20k should drift above 3.25, got {:.2}", r_hyp.dim);

    // A/B control 1: Disable `2↔2` edge flips -> metric and flux degrade sharply
    let mut no_flips = GraphConfig::flat_3d();
    no_flips.edge_flips = false;
    no_flips.flip_passes = 0;
    let (_, r_nf) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 12_000,
        max_ticks: 600,
        graph: no_flips,
    });
    assert!(r_nf.r2_flux < 0.96, "disabling flips should degrade flux R², got {:.4}", r_nf.r2_flux);

    // A/B control 2: Disable token spreading (`spread_passes = 0`) at 20k -> elongated diameter
    let mut no_spread = GraphConfig::flat_3d();
    no_spread.spread_passes = 0;
    let (_, r_ns) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 20_000,
        max_ticks: 600,
        graph: no_spread,
    });
    let (_, r_ok) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 20_000,
        max_ticks: 600,
        graph: GraphConfig::flat_3d(),
    });
    assert!(
        r_ns.diameter >= r_ok.diameter + 5,
        "disabling token spread should elongate diameter ({} vs {})",
        r_ns.diameter,
        r_ok.diameter
    );
}
