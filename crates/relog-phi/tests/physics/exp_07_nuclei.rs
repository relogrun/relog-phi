use relog_phi::core::algebra::{FieldConfig, TopoConfig};
use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_07_nuclei::{
    self, GrowingNucleationConfig, MultiVortexConfig, NucleusConfig,
};

#[test]
fn lightly_bound_v4_compactification_in_open_fabric() {
    let seeds = [7u32, 42, 137];
    let mut b1_shrink_sum = 0.0;
    let mut b2_shrink_sum = 0.0;
    let mut bind_e2_sum = 0.0;

    for &seed in &seeds {
        let (base, pos) =
            exp_07_nuclei::grow_calm_fabric(GraphConfig::closed_s3(), seed, 24_000, 200);

        let make_cfg = |b: usize, mpi: i32, v4: i32, off: [f64; 3]| NucleusConfig {
            seed,
            target_nodes: 24_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            field: FieldConfig {
                stiffness_q: 64,
                skyrme_q: 1600,
                keep_bulk_q: 4096,
                pion_m_q: mpi,
                v4_q: v4,
            },
            topo: TopoConfig::default(),
            baryon_b: b,
            nucleon_radius: 3.2,
            center_offset: off,
            relax_ticks: 800,
            relax_keep_q: 3800,
        };

        // Measure B=1 at the exact two loci (-2.4, +2.4) of the B=2 pair to cancel local
        // amorphous graph density variance cleanly.
        let (r1_0l, r1_0r, r2_0, r1_vl, r1_vr, r2_v4) = std::thread::scope(|s| {
            let br = &base;
            let pr = &pos;
            let c1_0l = make_cfg(1, 0, 0, [-2.4, 0.0, 0.0]);
            let c1_0r = make_cfg(1, 0, 0, [2.4, 0.0, 0.0]);
            let c2_0 = make_cfg(2, 0, 0, [0.0, 0.0, 0.0]);
            let c1_vl = make_cfg(1, 3, 120, [-2.4, 0.0, 0.0]);
            let c1_vr = make_cfg(1, 3, 120, [2.4, 0.0, 0.0]);
            let c2_v = make_cfg(2, 3, 120, [0.0, 0.0, 0.0]);
            let h1 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c1_0l));
            let h2 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c1_0r));
            let h3 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c2_0));
            let h4 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c1_vl));
            let h5 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c1_vr));
            let h6 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c2_v));
            (
                h1.join().unwrap(),
                h2.join().unwrap(),
                h3.join().unwrap(),
                h4.join().unwrap(),
                h5.join().unwrap(),
                h6.join().unwrap(),
            )
        });

        let e_sep_0 = (r1_0l.h_final + r1_0r.h_final) as f64;
        let e_sep_v4 = (r1_vl.h_final + r1_vr.h_final) as f64;
        let e2_sep_0 = (r1_0l.e2_final + r1_0r.e2_final) as f64;
        let e2_sep_v4 = (r1_vl.e2_final + r1_vr.e2_final) as f64;
        let bind_0 = (e_sep_0 - r2_0.h_final as f64) / e_sep_0 * 100.0;
        let bind_v4 = (e_sep_v4 - r2_v4.h_final as f64) / e_sep_v4 * 100.0;
        let bind_e2_0 = (e2_sep_0 - r2_0.e2_final as f64) / e2_sep_0 * 100.0;
        let bind_e2_v4 = (e2_sep_v4 - r2_v4.e2_final as f64) / e2_sep_v4 * 100.0;
        let s1 = 1.0
            - (r1_vl.core_nodes + r1_vr.core_nodes) as f64
                / (r1_0l.core_nodes + r1_0r.core_nodes).max(1) as f64;
        let s2 = 1.0 - r2_v4.core_nodes as f64 / r2_0.core_nodes.max(1) as f64;
        println!(
            "[07A seed={seed:>3}] base: B1={:+.2}/{:+.2} B2={:+.2}(core={},rms={:.2}) bindH={:+.2}% bindE2={:+.2}% | V4: B1={:+.2}/{:+.2}(-{:.1}%) B2={:+.2}(core={},rms={:.2},-{:.1}%) bindH={:+.2}% bindE2={:+.2}%",
            r1_0l.b_final, r1_0r.b_final, r2_0.b_final, r2_0.core_nodes, r2_0.core_rms, bind_0, bind_e2_0,
            r1_vl.b_final, r1_vr.b_final, s1 * 100.0, r2_v4.b_final, r2_v4.core_nodes, r2_v4.core_rms, s2 * 100.0, bind_v4, bind_e2_v4,
        );

        // Exact topological charge conservation across base and V4 regimes (zero pinned walls!).
        assert!((r1_0l.b_final - 1.0).abs() < 0.05 && (r1_0r.b_final - 1.0).abs() < 0.05 && (r2_0.b_final - 2.0).abs() < 0.05);
        assert!((r1_vl.b_final - 1.0).abs() < 0.05 && (r1_vr.b_final - 1.0).abs() < 0.05 && (r2_v4.b_final - 2.0).abs() < 0.05);

        // Genuine positive total Hamiltonian binding (`H(2) < H(1,-a) + H(1,+a)`) in BOTH regimes,
        // AND Gillard–Harland–Speight lightly-bound reduction: `0 < bind_v4 < bind_0`.
        assert!(
            bind_0 > 1.5 && bind_v4 > 0.2 && bind_v4 < bind_0,
            "seed {seed}: expected lightly-bound total Hamiltonian binding (bind_0 > 1.5%, 0.2% < bind_v4 < bind_0), got base={bind_0:+.2}% v4={bind_v4:+.2}%"
        );
        assert!(
            bind_e2_0 > 5.0 && bind_e2_v4 > 5.0,
            "seed {seed}: expected >5% E2 binding, got base={bind_e2_0:+.2}% v4={bind_e2_v4:+.2}%"
        );

        // m_pi + V4 compactifies both B=1 and B=2 cores dramatically in volume (`core_nodes`),
        // and strictly shrinks each individual B=1 nucleon's graph-BFS radius (`core_rms`).
        // (For B=2, V4 prevents full core melting into one blob so the two compact nucleons retain
        // distinct centers, which increases pairwise BFS span from one core center while cutting
        // total core volume by ~60–70%.)
        assert!(
            r1_vl.core_rms < r1_0l.core_rms && r1_vr.core_rms < r1_0r.core_rms,
            "seed {seed}: B=1 nucleon BFS radius must strictly shrink with V4 ({:.2}->{:.2}, {:.2}->{:.2})",
            r1_0l.core_rms,
            r1_vl.core_rms,
            r1_0r.core_rms,
            r1_vr.core_rms
        );
        assert!(r2_v4.core_nodes < r2_0.core_nodes);
        assert!(s1 > 0.30 && s2 > 0.30, "seed {seed}: expected >30% core volume compactification");

        b1_shrink_sum += s1;
        b2_shrink_sum += s2;
        bind_e2_sum += bind_e2_v4;
    }
    println!(
        "[07A 3-seed summary] mean V4 compactification: B1=-{:.1}%, B2=-{:.1}%, mean E2 binding=+{:.2}%",
        b1_shrink_sum / 3.0 * 100.0,
        b2_shrink_sum / 3.0 * 100.0,
        bind_e2_sum / 3.0,
    );
}

#[test]
fn triton_b3_v4_compactification_in_open_fabric() {
    // 7B: Light nucleus B = 3 (triton) in open rest fabric (`pinned = false`):
    // exact B = +3.00 conserved both without and with m_pi + V4, with strict V4 compactification.
    let (base42, pos42) =
        exp_07_nuclei::grow_calm_fabric(GraphConfig::closed_s3(), 42, 24_000, 200);
    let make_b3 = |mpi: i32, v4: i32| NucleusConfig {
        seed: 42,
        target_nodes: 24_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 16,
            skyrme_q: 1400,
            keep_bulk_q: 4096,
            pion_m_q: mpi,
            v4_q: v4,
        },
        topo: TopoConfig::default(),
        baryon_b: 3,
        nucleon_radius: 3.3,
        center_offset: [0.0, 0.0, 0.0],
        relax_ticks: 320,
        relax_keep_q: 2800,
    };
    let (r3_0, r3_v4) = std::thread::scope(|s| {
        let br = &base42;
        let pr = &pos42;
        let c0 = make_b3(0, 0);
        let cv = make_b3(3, 120);
        let h0 = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &c0));
        let hv = s.spawn(move || exp_07_nuclei::run_nucleus_on(br, pr, &cv));
        (h0.join().unwrap(), hv.join().unwrap())
    });
    let s3 = 1.0 - r3_v4.core_nodes as f64 / r3_0.core_nodes.max(1) as f64;
    println!(
        "[07B B=3 triton open fabric] base: B={:+.2}->{:+.2} H={} core={} rms={:.2} mq={:+.2} | V4: B={:+.2}->{:+.2} H={} core={} rms={:.2} (-{:.1}%) mq={:+.2}",
        r3_0.b_init, r3_0.b_final, r3_0.h_final, r3_0.core_nodes, r3_0.core_rms, r3_0.min_q0,
        r3_v4.b_init, r3_v4.b_final, r3_v4.h_final, r3_v4.core_nodes, r3_v4.core_rms, s3 * 100.0, r3_v4.min_q0,
    );
    assert!((r3_0.b_init - 3.0).abs() < 0.05 && (r3_0.b_final - 3.0).abs() < 0.05);
    assert!((r3_v4.b_init - 3.0).abs() < 0.05 && (r3_v4.b_final - 3.0).abs() < 0.05);
    assert!(r3_v4.core_nodes < r3_0.core_nodes && r3_v4.core_rms < r3_0.core_rms && s3 > 0.05);
    assert!(r3_0.min_q0 < -0.95 && r3_v4.min_q0 < -0.95);
}

#[test]
fn box_free_spontaneous_vortex_nucleation_in_actively_growing_fabric() {
    // Zero pre-built box, zero pinned walls: fabric actively expands >7x (2500 -> 18_000)
    // in ONE unified regime [AXIS_E2, AXIS_E4, AXIS_V4, AXIS_DAMP] + Split while
    // random waves self-knot into topological |B| = 1 vortices!
    let make_cfg = |ws: u32, k4: i32| GrowingNucleationConfig {
        graph_seed: 42,
        wave_seed: ws,
        start_nodes: 2_500,
        grow_target: 18_000,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 24,
            skyrme_q: k4,
            keep_bulk_q: 4096,
            pion_m_q: 4,
            v4_q: 100,
        },
        grow_ticks: 380,
        grow_keep_q: 3800,
        settle_ticks: 160,
        smooth_passes: 1,
    };

    let runs: Vec<_> = std::thread::scope(|s| {
        (1u32..=6)
            .map(|ws| {
                let cfg = make_cfg(ws, 1600);
                s.spawn(move || (ws, exp_07_nuclei::run_growing_wave_nucleation(&cfg)))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });

    let mut survivors = Vec::new();
    for &(ws, r) in &runs {
        println!(
            "[07C growing 2.5k->18k E4=1600 wseed={ws}] N={}->{} max_deg={} cores={} core_nodes={} min_q0={:+.2} B={:+.2}",
            r.nodes_start, r.nodes_final, r.max_degree, r.core_count, r.core_nodes, r.min_q0, r.baryon_b
        );
        assert!(r.nodes_final >= 17_500 && r.nodes_final > r.nodes_start * 6);
        assert!(r.max_degree <= 44, "growing fabric degree exploded: {}", r.max_degree);
        if r.baryon_b.abs() >= 0.92 && r.min_q0 < -0.80 && r.core_nodes >= 120 {
            survivors.push(ws);
        }
    }
    println!(
        "[07C growing-fabric summary] crystallized = {}/6 ({:.1}%)",
        survivors.len(),
        survivors.len() as f64 * 100.0 / 6.0
    );
    assert!(
        survivors.len() >= 2,
        "expected >= 2/6 spontaneous |B|=1 vortices inside actively growing fabric, got {}/6",
        survivors.len()
    );

    // Anti-sycophancy A/B control (`E4 = 0`) on the exact same surviving wave seeds: 0 survivors.
    let ctrls: Vec<_> = std::thread::scope(|s| {
        survivors
            .iter()
            .map(|&ws| {
                let cfg = make_cfg(ws, 0);
                s.spawn(move || (ws, exp_07_nuclei::run_growing_wave_nucleation(&cfg)))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    for (ws, rc) in ctrls {
        println!(
            "[07C control E4=0 wseed={ws}] N={}->{} cores={} core_nodes={} min_q0={:+.2} B={:+.2}",
            rc.nodes_start, rc.nodes_final, rc.core_count, rc.core_nodes, rc.min_q0, rc.baryon_b
        );
        assert_eq!(rc.core_nodes, 0, "E4=0 control must leave 0 core nodes");
        assert!(rc.baryon_b.abs() < 0.05 && rc.min_q0 > 0.50);
    }
}

#[test]
fn compact_v4_multi_vortex_coexistence_from_random_waves() {
    let (base, pos) =
        exp_07_nuclei::grow_calm_fabric(GraphConfig::closed_s3(), 42, 24_000, 200);
    let adj = base.build_adj();

    let make_cfg = |ws: u32, k4: i32| MultiVortexConfig {
        graph_seed: 42,
        wave_seed: ws,
        target_nodes: 24_000,
        max_ticks: 200,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 24,
            skyrme_q: k4,
            keep_bulk_q: 4096,
            pion_m_q: 4,
            v4_q: 120,
        },
        smooth_passes: 3,
        cool_ticks: 260,
        cool_keep_q: 3800,
        evolve_ticks: 240,
    };

    let runs: Vec<_> = std::thread::scope(|s| {
        let br = &base;
        let pr = &pos;
        let ar = &adj;
        (1u32..=8)
            .map(|ws| {
                let cfg = make_cfg(ws, 1500);
                s.spawn(move || (ws, exp_07_nuclei::run_multi_vortex_waves_on(br, pr, ar, &cfg)))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });

    let mut nucleated = Vec::new();
    let mut multi_seeds = Vec::new();
    for &(ws, r) in &runs {
        println!(
            "[07D multi-vortex E4=1500 m_pi=4 V4=120 wseed={ws}] cores={} charged={} B_tot={:+} core_nodes={} deep={} min_q0={:+.2} H={}",
            r.core_count, r.charged_cores, r.b_total, r.core_nodes, r.deep_nodes, r.min_q0, r.h_final
        );
        if r.charged_cores >= 1 && r.min_q0 < -0.85 && r.core_nodes >= 100 {
            nucleated.push(ws);
            if r.charged_cores >= 2 {
                multi_seeds.push(ws);
            }
        }
    }
    println!(
        "[07D summary] nucleated={}/8 ({:.1}%), multi-vortex (>=2 diff3-charged cores)={}/8 ({:.1}%)",
        nucleated.len(),
        nucleated.len() as f64 * 100.0 / 8.0,
        multi_seeds.len(),
        multi_seeds.len() as f64 * 100.0 / 8.0,
    );
    assert!(nucleated.len() >= 4, "expected >= 4/8 compact wave nucleation seeds, got {}/8", nucleated.len());
    assert!(multi_seeds.len() >= 2, "expected >= 2/8 multi-vortex coexistence seeds, got {}/8", multi_seeds.len());

    // A/B control (`E4 = 0`) on the exact multi-vortex seeds: 0 surviving charged cores.
    let ctrls: Vec<_> = std::thread::scope(|s| {
        let br = &base;
        let pr = &pos;
        let ar = &adj;
        multi_seeds
            .iter()
            .map(|&ws| {
                let cfg = make_cfg(ws, 0);
                s.spawn(move || (ws, exp_07_nuclei::run_multi_vortex_waves_on(br, pr, ar, &cfg)))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    for (ws, rc) in ctrls {
        println!(
            "[07D control E4=0 wseed={ws}] cores={} charged={} B_tot={:+} core_nodes={} deep={} min_q0={:+.2}",
            rc.core_count, rc.charged_cores, rc.b_total, rc.core_nodes, rc.deep_nodes, rc.min_q0
        );
        assert_eq!(rc.core_count, 0);
        assert_eq!(rc.charged_cores, 0);
        assert_eq!(rc.b_total, 0);
        assert_eq!(rc.deep_nodes, 0);
        assert!(rc.min_q0 > 0.0);
    }
}
