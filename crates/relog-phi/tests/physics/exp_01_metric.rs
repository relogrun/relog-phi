use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_01_metric::{self, MetricConfig};

#[test]
fn flat_3d_scale_invariance_and_5_seeds() {
    // 1. Scale invariance on seed 42: `12k -> 20k -> 36k` on closed `S³` stays near `D ≈ 3.00`
    let mut dims_by_scale = Vec::new();
    for &target_nodes in &[12_000usize, 20_000, 36_000] {
        let cfg = MetricConfig {
            seed: 42,
            target_nodes,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
        };
        let (g, r) = exp_01_metric::run(&cfg);
        let bad_faces = g.verify_closed_s3_boundary();
        println!(
            "[S³ scale N={target_nodes}] ticks={} D={:.2} (R²={:.3}) Δφ=1/r^{:.2} (R²={:.3}, std/avg={:.1}%) deg_max={} deg<=2={:.2}% ∂T_bad={bad_faces}",
            r.ticks, r.dim, r.r2_s, r.beta_flux, r.r2_flux, r.phi_aniso_pct, r.deg_max, r.deg_le_2_pct
        );
        assert_eq!(r.nodes, target_nodes);
        assert_eq!(bad_faces, 0, "closed S³ must be strictly boundary-free ∂T=0");
        assert!((2.75..=3.25).contains(&r.dim), "D out of 3D band at N={target_nodes}: {:.2}", r.dim);
        assert!(r.r2_flux >= 0.98, "Δφ R² too low at N={target_nodes}: {:.4}", r.r2_flux);
        assert!(r.phi_aniso_pct < 35.0, "harmonic shells too anisotropic at N={target_nodes}: {:.1}%", r.phi_aniso_pct);
        assert!(r.deg_max <= 40, "deg_max too high: {}", r.deg_max);
        assert!(r.deg_le_2_pct < 1.0, "too many degenerate vertices: {:.2}%", r.deg_le_2_pct);
        dims_by_scale.push(r.dim);
    }
    let drift = (dims_by_scale[2] - dims_by_scale[0]).abs();
    println!("[S³ scale drift 12k -> 36k] |ΔD| = {drift:.3}");
    assert!(drift <= 0.25, "closed S³ drifted across scales: {dims_by_scale:?}");

    // 2. Multi-seed reproducibility: 5 independent integer seeds at N = 36_000
    //    (large enough S³ radius so local interior shells `r <= 7` exhibit clean 3D `1/r²` flux).
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut d_sum = 0.0;
    let mut f_sum = 0.0;
    for &seed in &seeds {
        let cfg = MetricConfig {
            seed,
            target_nodes: 36_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
        };
        let (g, r) = exp_01_metric::run(&cfg);
        assert_eq!(g.verify_closed_s3_boundary(), 0);
        println!(
            "[S³ seed {seed:>4}] D={:.2} (R²={:.3}) Δφ=1/r^{:.2} (R²={:.3}, std/avg={:.1}%) deg_max={} deg<=2={:.2}%",
            r.dim, r.r2_s, r.beta_flux, r.r2_flux, r.phi_aniso_pct, r.deg_max, r.deg_le_2_pct
        );
        assert!((2.75..=3.25).contains(&r.dim), "seed {seed} D={:.2}", r.dim);
        assert!((1.75..=2.25).contains(&r.beta_flux), "seed {seed} Δφ={:.2}", r.beta_flux);
        assert!(r.r2_flux >= 0.985, "seed {seed} r2_flux={:.4}", r.r2_flux);
        assert!(r.phi_aniso_pct < 25.0, "seed {seed} aniso={:.1}%", r.phi_aniso_pct);
        assert!(r.deg_max <= 40);
        d_sum += r.dim;
        f_sum += r.beta_flux;
    }
    let d_mean = d_sum / seeds.len() as f64;
    let f_mean = f_sum / seeds.len() as f64;
    println!("[S³ 5-seed mean @ 36k] D = {d_mean:.2}, Δφ = 1/r^{f_mean:.2}");
    assert!((2.85..=3.20).contains(&d_mean));
}

#[test]
fn regimes_and_ab_controls() {
    // 1D closed circle `S¹` (`4`-trace seed + `diff1 + Split`): exact `deg = 2`, `D ≈ 1.00`
    let (_, r1d) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 600,
        max_ticks: 200,
        graph: GraphConfig::closed_s1(),
    });
    println!(
        "[S¹ 1D seed=42] N={} ticks={} D={:.2} deg_max={}",
        r1d.nodes, r1d.ticks, r1d.dim, r1d.deg_max
    );
    assert_eq!(r1d.nodes, 600);
    assert_eq!(r1d.deg_max, 2, "closed S¹ must have exact degree 2");
    assert!(r1d.dim < 1.25, "1D circle should have D ≈ 1.0, got {:.2}", r1d.dim);

    // 2D closed sphere `S²` (`6`-trace octahedron + `diff1 + Split`): `∂S = 0`, `D ≈ 2.00`, `Δφ ~ 1/r`
    let (g2d, r2d) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 8_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s2(),
    });
    let bad_s2 = g2d.verify_closed_s2_boundary();
    println!(
        "[S² 2D seed=42] N={} ticks={} D={:.2} Δφ=1/r^{:.2} (R²={:.3}, aniso={:.1}%) deg_max={} ∂S_bad={bad_s2}",
        r2d.nodes, r2d.ticks, r2d.dim, r2d.beta_flux, r2d.r2_flux, r2d.phi_aniso_pct, r2d.deg_max
    );
    assert_eq!(bad_s2, 0, "closed S² must be strictly boundary-free ∂S = 0");
    assert!((1.80..=2.25).contains(&r2d.dim), "closed S² should have D ≈ 2.0, got {:.2}", r2d.dim);
    assert!(
        (0.75..=1.25).contains(&r2d.beta_flux),
        "closed S² flux should be ~1/r, got 1/r^{:.2}",
        r2d.beta_flux
    );

    // A/B falsification control on closed `S³`: disable longest-`diff1` Rivara ordering
    // (`random_split = true`) -> hubs explode (`deg_max` spikes far above longest-edge `S³`).
    let (_, r_rnd) = exp_01_metric::run(&MetricConfig {
        seed: 42,
        target_nodes: 12_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3_random_control(),
    });
    println!(
        "[random_split control seed=42] N={} D={:.2} Δφ=1/r^{:.2} (R²={:.4}) aniso={:.1}% deg_max={}",
        r_rnd.nodes, r_rnd.dim, r_rnd.beta_flux, r_rnd.r2_flux, r_rnd.phi_aniso_pct, r_rnd.deg_max
    );
    assert!(
        r_rnd.deg_max > 50,
        "random split control without diff1 ordering should spike degree hubs (deg_max={})",
        r_rnd.deg_max
    );
}
