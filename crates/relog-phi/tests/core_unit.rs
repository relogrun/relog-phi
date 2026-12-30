use relog_dc::{MarkKind, RegimeSpec, check_algebra_axioms};
use relog_phi::core::algebra::{
    AXIS_BELL, AXIS_CHARGE_B, AXIS_CHARGE_L, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM,
    AXIS_ISOSPIN, AXIS_QUANTUM, AXIS_V4, AXIS_WEAK, FieldConfig, PhiAlgebra, PhiState, Q_R,
    Q_SCALE, TopoConfig, U1_PI, U1_TWO_PI, coulomb_energy_fabric, em_div_energy_fabric,
    em_energy_fabric, energy_components_fabric, kick_velocity, layer_energy_components_fabric,
    potential_energy_fabric, project_s3, s3_equator_spinor, s3_spin_vec, trace_energy_e2,
    u1_transport,
};
use relog_phi::core::rng::Rng;
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::ExperimentConfig;

#[test]
fn rng_is_deterministic_and_non_degenerate() {
    let mut a = Rng::new(0);
    let mut b = Rng::new(0);
    let mut c = Rng::new(1);
    let mut diff_ac = 0usize;
    for _ in 0..64 {
        let va = a.next_u64();
        let vb = b.next_u64();
        let vc = c.next_u64();
        assert_eq!(va, vb);
        if va != vc {
            diff_ac += 1;
        }
    }
    assert!(diff_ac > 60);

    let mut r1 = Rng::new(42);
    let mut r2 = Rng::new(42);
    for bound in [2usize, 3, 7, 13, 100, 1024] {
        let expected = (r1.next_u64() % (bound as u64)) as usize;
        assert_eq!(r2.usize_below(bound), expected);
    }
}

#[test]
fn space_is_deterministic_undirected_and_manifold() {
    let mut s1 = PhiSpace::new(GraphConfig::closed_s3(), 42);
    let mut s2 = PhiSpace::new(GraphConfig::closed_s3(), 42);
    s1.grow_to(1_000, 200);
    s2.grow_to(1_000, 200);

    assert_eq!(s1.active_trace_count(), 1_000);
    assert_eq!(s1.verify_closed_s3_boundary(), 0);
    let adj1 = s1.build_adj();
    let adj2 = s2.build_adj();
    assert_eq!(adj1, adj2);

    for (u, nbrs) in adj1.iter().enumerate() {
        for (idx, &v) in nbrs.iter().enumerate() {
            assert_ne!(u, v, "self-loop at trace {u}");
            assert!(s1.has_edge(v, u), "directed asymmetry {u} -> {v}");
            assert!(!nbrs[idx + 1..].contains(&v), "duplicate hold ({u}, {v})");
        }
    }

    // Verify 3-ary holds born during unfolding match 100% of 1-hop triangles.
    assert_exact_triples(&s1);
}

fn assert_exact_triples(s: &PhiSpace) {
    use std::collections::BTreeSet;
    let adj = s.build_adj();
    let mut expected = BTreeSet::new();
    for (u, nbrs) in adj.iter().enumerate() {
        for (a, &i) in nbrs.iter().enumerate() {
            if i <= u {
                continue;
            }
            for &j in nbrs.iter().skip(a + 1) {
                if j <= u {
                    continue;
                }
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                if adj[lo].contains(&hi) {
                    expected.insert([u, lo, hi]);
                }
            }
        }
    }
    let mut actual = BTreeSet::new();
    let mut active_3 = 0usize;
    for h in &s.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 3 {
            active_3 += 1;
            let mut t = [h.members[0], h.members[1], h.members[2]];
            t.sort_unstable();
            assert!(actual.insert(t), "duplicate 3-ary hold {:?}", t);
        }
    }
    assert_eq!(active_3, expected.len(), "3-ary hold count mismatch");
    assert_eq!(actual, expected, "3-ary holds diverged from 1-hop triangles");
}

#[test]
fn config_validation_rejects_bad_inputs() {
    let ok_json = r#"{
        "experiment": "metric",
        "seed": 42,
        "target_nodes": 1000,
        "graph": {
            "seed_shape": "closed_s3",
            "random_split": false
        }
    }"#;
    let parsed: ExperimentConfig = serde_json::from_str(ok_json).expect("valid config");
    assert!(parsed.validate().is_ok());

    let typo_json = ok_json.replace("\"random_split\": false", "\"random_splits\": false");
    assert!(serde_json::from_str::<ExperimentConfig>(&typo_json).is_err());

    let bad_shape_json = ok_json.replace("\"closed_s3\"", "\"ball3d\"");
    assert!(serde_json::from_str::<ExperimentConfig>(&bad_shape_json).is_err());

    let bad_nodes_json = ok_json.replace("\"target_nodes\": 1000", "\"target_nodes\": 9999999");
    let bad_nodes: ExperimentConfig = serde_json::from_str(&bad_nodes_json).expect("parses");
    assert!(bad_nodes.validate().is_err());
}

#[test]
fn fabric_preserves_s3_norm_and_determinism() {
    let mut s1 = PhiSpace::new(GraphConfig::closed_s2(), 42);
    s1.grow_to(300, 120);
    let n = s1.len();
    for u in 0..n {
        if s1.is_trace(u) {
            s1.fabric.marks[u].state = PhiState::rest();
            s1.fabric.marks[u].prev = PhiState::rest();
        }
    }
    let reg = s1.fabric.add_regime(
        RegimeSpec {
            tag: 1,
            active_axes: vec![AXIS_E2, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s1.fabric.bind_scope(reg, (0..n).collect());
    let mut s2 = s1.clone();

    let alg = PhiAlgebra::from_config(FieldConfig::default());
    kick_velocity(&mut s1.fabric, 0, 12_000);
    kick_velocity(&mut s2.fabric, 0, 12_000);

    for _ in 0..20 {
        s1.fabric.step_regime(reg, &alg);
        s2.fabric.step_regime(reg, &alg);
    }

    for u in 0..n {
        assert_eq!(s1.fabric.marks[u].state.q, s2.fabric.marks[u].state.q);
        let q = s1.fabric.marks[u].state.q;
        let norm2 = q[0] as i64 * q[0] as i64
            + q[1] as i64 * q[1] as i64
            + q[2] as i64 * q[2] as i64
            + q[3] as i64 * q[3] as i64;
        let target = Q_R as i64 * Q_R as i64;
        let rel_err = (norm2 - target).abs() as f64 / target as f64;
        assert!(rel_err < 1e-3, "S³ norm drifted at trace {u}: rel_err={rel_err}");
    }
}

#[test]
fn hamiltonian_energy_is_conserved_and_rotation_invariant() {
    let mut s = PhiSpace::new(GraphConfig::closed_s3(), 42);
    s.grow_to(2_000, 200);
    let n = s.len();
    for u in 0..n {
        if s.is_trace(u) {
            s.fabric.marks[u].state = PhiState::rest();
            s.fabric.marks[u].prev = PhiState::rest();
        }
    }
    let adj = s.build_adj();
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 1,
            active_axes: vec![AXIS_E2],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, (0..n).collect());

    let fcfg = FieldConfig {
        stiffness_q: 2048,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    };
    let alg = PhiAlgebra::from_config(fcfg);
    kick_velocity(&mut s.fabric, 0, 4_000);
    for &nb in &adj[0] {
        kick_velocity(&mut s.fabric, nb, 2_000);
    }
    s.fabric.step_regime(reg, &alg);
    s.fabric.step_regime(reg, &alg);

    let (ke0, e2_0, _) = energy_components_fabric(&s.fabric, fcfg.stiffness_q, 0);
    let e0 = ke0 + e2_0;
    assert!(e0 > 100, "initial wave packet energy too small: {e0}");

    // Global S³ rotation must keep energy strictly identical.
    let mut s_rot = s.clone();
    for m in s_rot.fabric.marks.iter_mut().take(n) {
        let q = m.state.q;
        let p = m.prev.q;
        m.state.q = [q[2], q[1], -q[0], q[3]];
        m.prev.q = [p[2], p[1], -p[0], p[3]];
    }
    let (kr, e2r, _) = energy_components_fabric(&s_rot.fabric, fcfg.stiffness_q, 0);
    assert_eq!(kr + e2r, e0, "energy must be invariant under global S³ rotations");

    let sum_local: i64 = (0..n)
        .map(|u| trace_energy_e2(&s.fabric, u, fcfg.stiffness_q))
        .sum();
    let local_err = (sum_local - e0).abs() as f64 / e0 as f64;
    assert!(local_err < 0.01, "local trace energy sum diverged: {:.2}%", local_err * 100.0);

    // Closed lossless evolution over 80 ticks conserves Hamiltonian tightly.
    let mut max_rel_drift = 0.0f64;
    for _ in 0..80 {
        s.fabric.step_regime(reg, &alg);
        let (ket, e2t, _) = energy_components_fabric(&s.fabric, fcfg.stiffness_q, 0);
        let rel = ((ket + e2t) - e0).abs() as f64 / e0 as f64;
        if rel > max_rel_drift {
            max_rel_drift = rel;
        }
    }
    assert!(max_rel_drift < 0.01, "Hamiltonian drifted too much: {:.2}%", max_rel_drift * 100.0);
}

#[test]
fn split_and_merge_preserve_fabric_integrity() {
    let mut s = PhiSpace::new(GraphConfig::closed_s3(), 42);
    s.grow_to(1_500, 200);
    let n = s.len();
    for u in 0..n {
        if s.is_trace(u) {
            s.fabric.marks[u].state = PhiState::rest();
            s.fabric.marks[u].prev = PhiState::rest();
        }
    }
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 1,
            active_axes: vec![AXIS_E2, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, (0..n).collect());

    let alg = PhiAlgebra::from_config(FieldConfig::default());
    let split_cfg = TopoConfig {
        allow_split: true,
        allow_merge: false,
        split_th: 200,
        merge_th: 2,
        split_cap: 32,
        merge_cap: 0,
        max_deg: 40,
        max_nodes: 3_000,
        min_nodes: 0,
        preserve_diff2: false,
    };

    let mut total_splits = 0usize;
    for _ in 0..10 {
        let q = project_s3([Q_R as i64, 0, 24_000, 0], [Q_R, 0, 0, 0]);
        s.fabric.marks[0].state.q = q;
        s.fabric.marks[0].prev.q = q;
        let (sp, _) = s.step_coupled(reg, &alg, &split_cfg, None);
        total_splits += sp;
    }
    assert!(total_splits > 10, "expected splits around excited trace, got {total_splits}");
    assert_exact_triples(&s);

    let n_before_merge = s.active_trace_count();
    let mut protected = vec![false; s.fabric.marks.len()];
    protected[0] = true;
    protected[1] = true;
    let merge_cfg = TopoConfig {
        allow_split: false,
        allow_merge: true,
        split_th: 10_000,
        merge_th: 50,
        split_cap: 0,
        merge_cap: 32,
        max_deg: 40,
        max_nodes: 3_000,
        min_nodes: 0,
        preserve_diff2: false,
    };
    for _ in 0..10 {
        s.step_coupled(reg, &alg, &merge_cfg, Some(&protected));
    }
    assert!(s.active_trace_count() < n_before_merge, "expected calm holds to merge back");
    assert!(s.fabric.marks[0].active && s.fabric.marks[1].active, "protected traces must remain active");

    // Verify single connected component across all active traces.
    let adj = s.build_adj();
    let mut visited = vec![false; adj.len()];
    let mut q = std::collections::VecDeque::new();
    visited[0] = true;
    q.push_back(0usize);
    let mut seen = 0usize;
    while let Some(u) = q.pop_front() {
        seen += 1;
        for &nb in &adj[u] {
            if !visited[nb] {
                visited[nb] = true;
                q.push_back(nb);
            }
        }
    }
    assert_eq!(seen, s.active_trace_count(), "fabric disconnected after splits/merges");
    assert_exact_triples(&s);
}

#[test]
fn skyrme_e4_is_so4_invariant_and_energy_consistent() {
    let mut s = PhiSpace::new(GraphConfig::closed_s3(), 42);
    s.grow_to(1_000, 200);
    let n = s.len();
    let adj = s.build_adj();
    assert!(s.fabric.active_hold_count(3) > 1_000, "3-ary holds must already exist from unfolding");

    for u in 0..n {
        if s.is_trace(u) {
            s.fabric.marks[u].state = PhiState::rest();
            s.fabric.marks[u].prev = PhiState::rest();
        }
    }
    let d0 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 0);
    let d2 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 2);
    let d3 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 3);
    let d4 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 4);
    let d5 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 5);
    let d6 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 6);
    let d7 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 7);
    for u in 0..n {
        let r = d0[u];
        if r <= 4 {
            let env = (5 - r) as i64 * 6_000;
            let q1 = (d3[u] as i64 - d2[u] as i64) * env;
            let q2 = (d5[u] as i64 - d4[u] as i64) * env;
            let q3 = (d7[u] as i64 - d6[u] as i64) * env;
            s.fabric.marks[u].state.q = project_s3([Q_R as i64, q1, q2, q3], [Q_R, 0, 0, 0]);
        }
    }
    for _ in 0..2 {
        let prev_q: Vec<[i32; 4]> = (0..n).map(|u| s.fabric.marks[u].state.q).collect();
        for u in 0..n {
            let mut acc = [
                prev_q[u][0] as i64 * 2,
                prev_q[u][1] as i64 * 2,
                prev_q[u][2] as i64 * 2,
                prev_q[u][3] as i64 * 2,
            ];
            for &nb in &adj[u] {
                for c in 0..4 {
                    acc[c] += prev_q[nb][c] as i64;
                }
            }
            s.fabric.marks[u].state.q = project_s3(acc, prev_q[u]);
        }
    }
    for m in s.fabric.marks.iter_mut().take(n) {
        m.prev = m.state;
    }

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 1,
            active_axes: vec![AXIS_E2, AXIS_E4],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, (0..n).collect());

    let fcfg = FieldConfig {
        stiffness_q: 32,
        skyrme_q: 1400,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    };
    let alg = PhiAlgebra::from_config(fcfg);
    s.fabric.step_regime(reg, &alg);
    s.fabric.step_regime(reg, &alg);

    let (ke0, e2_0, e4_0) = energy_components_fabric(&s.fabric, fcfg.stiffness_q, fcfg.skyrme_q);
    let h0 = ke0 + e2_0 + e4_0;
    assert!(e4_0 > 500, "expected substantial Skyrme E4 energy, got {e4_0}");

    let mut s_rot = s.clone();
    for m in &mut s_rot.fabric.marks {
        if m.active && matches!(m.kind, MarkKind::Trace) {
            let q = m.state.q;
            let p = m.prev.q;
            m.state.q = [q[2], -q[3], -q[0], q[1]];
            m.prev.q = [p[2], -p[3], -p[0], p[1]];
        }
    }
    assert_eq!(
        energy_components_fabric(&s_rot.fabric, fcfg.stiffness_q, fcfg.skyrme_q),
        (ke0, e2_0, e4_0),
        "E2+E4 energy must be invariant under global SO(4) rotations"
    );

    let mut max_rel_drift = 0.0f64;
    for _ in 0..60 {
        s.fabric.step_regime(reg, &alg);
        let (ket, e2t, e4t) = energy_components_fabric(&s.fabric, fcfg.stiffness_q, fcfg.skyrme_q);
        let rel = ((ket + e2t + e4t) - h0).abs() as f64 / h0.max(1) as f64;
        if rel > max_rel_drift {
            max_rel_drift = rel;
        }
    }
    assert!(max_rel_drift < 0.05, "E2+E4 lossless Hamiltonian drifted too far: {:.2}%", max_rel_drift * 100.0);
}

#[test]
fn phi_algebra_satisfies_relog_dc_axioms() {
    let alg = PhiAlgebra {
        stiffness_q: 2048,
        skyrme_q: 256,
        keep_bulk_q: 4096,
        merge_ke_th: 0,
        em_c2_q: 256,
        em_damp_q: 64,
        em_g_q: 512,
        pion_m_q: 16,
        v4_q: 200,
        e_stiffness_q: 1024,
        e_skyrme_q: 384,
        e_keep_bulk_q: 4096,
        e_pion_m_q: 8,
        e_v4_q: 120,
        em_ge_q: 256,
        coul_damp_q: 512,
        coul_m2_q: 16,
        coul_g_q: 64,
        coul_f_q: 128,
        iso_k_q: 512,
        iso_keep_q: 3600,
        iso_well_q: 120,
        iso_bias_q: 48,
        weak_g_q: 640,
        q_flux_shift: 16,
        q_rearm: 100_000,
        q_work_fn: 500,
        q_kick_scale: 400,
        q_warmup_ticks: 28,
        q_ready_ticks: 48,
    };
    let mut s1 = PhiState::with_pair(
        project_s3([40_000, 50_000, 0, 0], [Q_R, 0, 0, 0]),
        project_s3([48_000, -32_000, 30_000, 0], [Q_R, 0, 0, 0]),
        false,
    );
    s1.phi = 1_200;
    s1.iso = Q_R;
    let mut s2 = PhiState::with_pair(
        project_s3([0, 40_000, 50_000, 0], [Q_R, 0, 0, 0]),
        project_s3([-20_000, 40_000, 42_000, 20_000], [Q_R, 0, 0, 0]),
        false,
    );
    s2.phi = -750;
    s2.iso = -Q_R / 2;
    let mut s3 = PhiState::with_pair(
        project_s3([-30_000, 0, 40_000, 45_000], [Q_R, 0, 0, 0]),
        project_s3([15_000, -45_000, 12_000, -42_000], [Q_R, 0, 0, 0]),
        false,
    );
    s3.phi = 420;
    s3.iso = Q_R / 3;
    let mut s4 = PhiState::with_pair(
        project_s3([-Q_R as i64, 5_000, -5_000, 8_000], [Q_R, 0, 0, 0]),
        project_s3([-Q_R as i64, -7_000, 6_000, -4_000], [Q_R, 0, 0, 0]),
        false,
    );
    s4.phi = -2_100;
    s4.iso = -Q_R;
    let samples = [PhiState::rest(), s1, s2, s3, s4];
    check_algebra_axioms(&alg, &samples, &[AXIS_E2, AXIS_E4, AXIS_DAMP, AXIS_CHARGE_B])
        .expect("PhiAlgebra (field axes) must satisfy all relog-dc axioms");
    check_algebra_axioms(&alg, &samples, &[AXIS_E2, AXIS_E4, AXIS_DAMP, AXIS_EM])
        .expect("PhiAlgebra (S³ + AXIS_EM axes) must satisfy all relog-dc axioms");
    check_algebra_axioms(&alg, &samples, &[AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM])
        .expect("PhiAlgebra (S³ + V4 + AXIS_EM axes) must satisfy all relog-dc axioms");
    check_algebra_axioms(
        &alg,
        &samples,
        &[AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_CHARGE_L],
    )
    .expect("PhiAlgebra (two-layer S³_p × S³_e + AXIS_EM axes) must satisfy all relog-dc axioms");
    check_algebra_axioms(
        &alg,
        &samples,
        &[
            AXIS_E2,
            AXIS_ELECTRON,
            AXIS_E4,
            AXIS_V4,
            AXIS_EM,
            AXIS_ISOSPIN,
            AXIS_WEAK,
            AXIS_QUANTUM,
        ],
    )
    .expect("PhiAlgebra (full S³_p × S³_e + AXIS_EM + ISOSPIN + WEAK + QUANTUM) must satisfy all relog-dc axioms");
    check_algebra_axioms(&alg, &samples, &[AXIS_EM, AXIS_BELL])
        .expect("PhiAlgebra (AXIS_EM + AXIS_BELL) must satisfy all relog-dc axioms");
    // Verify exact integer Hopf spinor identity: `s3_spin_vec(s3_equator_spinor(θ, ±1)) == ±(cos θ, sin θ, 0)`.
    for k in 0..8i64 {
        let ang = (U1_TWO_PI * k) / 8;
        let su = s3_spin_vec(s3_equator_spinor(ang, 1));
        let sd = s3_spin_vec(s3_equator_spinor(ang, -1));
        assert!((su[0] + sd[0]).abs() <= 4 && (su[1] + sd[1]).abs() <= 4 && su[2].abs() <= 4);
    }
}

#[test]
fn v4_and_pion_mass_conserve_symplectic_hamiltonian() {
    use relog_phi::experiments::exp_01_metric::bfs_dist;

    let mut s = PhiSpace::new(GraphConfig::closed_s3(), 42);
    s.grow_to(800, 200);
    let n = s.len();
    let adj = s.build_adj();
    let d = bfs_dist(&adj, 0);
    for u in 0..n {
        if !s.is_trace(u) {
            continue;
        }
        let q = match d[u] {
            0 => project_s3([42_000, 32_000, 26_000, 24_000], [Q_R, 0, 0, 0]),
            1 => project_s3([54_000, 22_000, 18_000, 16_000], [Q_R, 0, 0, 0]),
            2 => project_s3([61_000, 14_000, 11_000, 10_000], [Q_R, 0, 0, 0]),
            _ => [Q_R, 0, 0, 0],
        };
        s.fabric.marks[u].state = PhiState::with_q(q, false);
        s.fabric.marks[u].prev = s.fabric.marks[u].state;
    }
    let run_drift = |k4: i32, mpi: i32, v4: i32| -> f64 {
        let mut sc = s.clone();
        let fc = FieldConfig {
            stiffness_q: 32,
            skyrme_q: k4,
            keep_bulk_q: 4096,
            pion_m_q: mpi,
            v4_q: v4,
        };
        let alg = PhiAlgebra::from_config(fc);
        let reg = sc.fabric.add_regime(
            RegimeSpec {
                tag: 70,
                active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4],
                ..Default::default()
            },
            PhiState::rest(),
        );
        sc.fabric.bind_scope(reg, (0..n).filter(|&u| sc.is_trace(u)).collect());
        sc.fabric.step_regime(reg, &alg);
        sc.fabric.step_regime(reg, &alg);
        let h_of = |sp: &PhiSpace| -> i64 {
            let (ke, e2, e4) = energy_components_fabric(&sp.fabric, fc.stiffness_q, fc.skyrme_q);
            let (epi, ev4) = potential_energy_fabric(&sp.fabric, alg.pion_m_q, alg.v4_q);
            ke + e2 + e4 + epi + ev4
        };
        let h0 = h_of(&sc);
        let mut max_rel = 0.0f64;
        for _ in 0..60 {
            sc.fabric.step_regime(reg, &alg);
            let rel = (h_of(&sc) - h0).abs() as f64 / h0.max(1) as f64;
            if rel > max_rel { max_rel = rel; }
        }
        max_rel
    };
    let d_pi = run_drift(0, 128, 0);
    let d_v4 = run_drift(0, 0, 1024);
    let d_all = run_drift(1400, 128, 1024);
    assert!(d_pi < 0.03 && d_v4 < 0.03 && d_all < 0.05);
}

#[test]
fn simultaneous_unfolding_and_field_in_single_regime() {
    use relog_phi::experiments::exp_01_metric::bfs_dist;

    let mut space = PhiSpace::new(GraphConfig::closed_s3(), 42);
    space.grow_to(500, 200);
    let n0 = space.active_trace_count();
    for u in 0..space.len() {
        if space.is_trace(u) {
            space.fabric.marks[u].state = PhiState::rest();
            space.fabric.marks[u].prev = PhiState::rest();
        }
    }
    kick_velocity(&mut space.fabric, 0, 12_000);

    // Enable simultaneous unfolding (`Split`) + lossless S³ wave evolution in ONE regime.
    if let Some(spec) = space.fabric.regime_spec_mut(space.growth_reg) {
        spec.active_axes = vec![AXIS_E2];
        spec.allow_split = true;
        spec.hold_limit = 1;
        spec.split_min_common = 3;
        spec.max_degree = 44;
        spec.split_cap = 48;
        spec.shuffle_seed = 42;
    }
    let field = FieldConfig {
        stiffness_q: 1024,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    };
    let alg = PhiAlgebra::from_config(field);

    for _ in 0..35 {
        space.step_with(4_000, &alg);
    }
    let n_mid = space.active_trace_count();
    let adj = space.build_adj();
    let d = bfs_dist(&adj, 0);
    let max_wave_r = (0..space.len())
        .filter(|&u| space.is_trace(u) && d[u] != usize::MAX && space.fabric.marks[u].state.q[1].abs() > 50)
        .map(|u| d[u])
        .max()
        .unwrap_or(0);

    assert!(n_mid > n0 * 2, "fabric must unfold simultaneously: {n0} -> {n_mid}");
    assert!(max_wave_r >= 5, "wave must propagate into newly unfolded shells, max_wave_r={max_wave_r}");
    assert_eq!(space.verify_closed_s3_boundary(), 0, "simultaneous unfolding must keep ∂T = 0");
    assert!(space.max_degree() <= 44, "max_degree too high: {}", space.max_degree());

    // Pausing unfolding freezes trace count strictly while the wave keeps evolving.
    if let Some(spec) = space.fabric.regime_spec_mut(space.growth_reg) {
        spec.allow_split = false;
    }
    let q_before = space.fabric.marks[0].state.q;
    for _ in 0..10 {
        space.step_with(4_000, &alg);
    }
    assert_eq!(space.active_trace_count(), n_mid, "pausing unfolding must freeze trace count");
    assert_ne!(space.fabric.marks[0].state.q, q_before, "wave must continue evolving while unfolding is paused");
}

#[test]
fn gpu_backend_matches_cpu_step_regime_bit_for_bit() {
    use relog_phi::core::algebra::{AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_EM, AXIS_V4};
    use relog_phi::core::gpu::{GpuBatch, gpu_available, gpu_backend_name, gpu_device_name};

    // Build a realistic closed S³ fabric with active 2/3/4-ary holds, random S³ waves,
    // and non-zero U(1) relational hold values.
    let mut base = PhiSpace::new(GraphConfig::closed_s3(), 42);
    base.grow_to(3_000, 200);
    let n = base.len();
    let mut rng = Rng::new(777);
    for u in 0..n {
        if !base.is_trace(u) {
            continue;
        }
        let q = project_s3(
            [
                (rng.next_u32() as i32 >> 15) as i64,
                (rng.next_u32() as i32 >> 15) as i64,
                (rng.next_u32() as i32 >> 15) as i64,
                (rng.next_u32() as i32 >> 15) as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let prev_q = project_s3(
            [
                q[0] as i64 + (rng.next_u32() as i32 >> 22) as i64,
                q[1] as i64 + (rng.next_u32() as i32 >> 22) as i64,
                q[2] as i64 + (rng.next_u32() as i32 >> 22) as i64,
                q[3] as i64 + (rng.next_u32() as i32 >> 22) as i64,
            ],
            q,
        );
        base.fabric.marks[u].state = PhiState::with_q(q, false);
        base.fabric.marks[u].prev = PhiState::with_q(prev_q, false);
    }

    // 1. S³ + Skyrme E4 + m_pi + V4 + DAMP (`40` ticks):
    let mut cpu1 = base.clone();
    let reg1 = cpu1.fabric.add_regime(
        RegimeSpec {
            tag: 91,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu1.fabric
        .bind_scope(reg1, (0..n).filter(|&u| cpu1.is_trace(u)).collect());
    let mut gpu1 = cpu1.clone();
    let mut gpu1_res = cpu1.clone();
    let alg1_cool = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 32,
        skyrme_q: 1600,
        keep_bulk_q: 3900,
        pion_m_q: 8,
        v4_q: 48,
    });
    let mut alg1_evolve = alg1_cool;
    alg1_evolve.keep_bulk_q = 4096;

    for _ in 0..20 {
        cpu1.fabric.step_regime(reg1, &alg1_cool);
    }
    for _ in 0..20 {
        cpu1.fabric.step_regime(reg1, &alg1_evolve);
    }
    let mut batch1 = GpuBatch::new();
    let u1a = batch1.step_n(&mut gpu1.fabric, reg1, &alg1_cool, 20);
    let u1b = batch1.step_n(&mut gpu1.fabric, reg1, &alg1_evolve, 20);
    assert_eq!(u1a && u1b, gpu_available());
    assert_eq!(gpu1.fabric.ticks, cpu1.fabric.ticks);

    let mut batch1_res = GpuBatch::new();
    let mut used_res1 = true;
    for chunk in 0..4 {
        let alg_ref = if chunk < 2 { &alg1_cool } else { &alg1_evolve };
        used_res1 &= batch1_res.step_n_resident(&mut gpu1_res.fabric, reg1, alg_ref, 10);
    }
    assert_eq!(used_res1, gpu_available());
    assert_eq!(gpu1_res.fabric.ticks, cpu1.fabric.ticks);

    for u in 0..n {
        if !cpu1.is_trace(u) {
            continue;
        }
        assert_eq!(
            gpu1.fabric.marks[u].state.q, cpu1.fabric.marks[u].state.q,
            "E2+E4+V4 state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu1.fabric.marks[u].prev.q, cpu1.fabric.marks[u].prev.q,
            "E2+E4+V4 prev.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu1_res.fabric.marks[u].state.q, cpu1.fabric.marks[u].state.q,
            "E2+E4+V4 resident state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu1_res.fabric.marks[u].prev.q, cpu1.fabric.marks[u].prev.q,
            "E2+E4+V4 resident prev.q mismatch at trace {u}"
        );
    }

    // 2. Coupled S³ + E4 + AXIS_EM Maxwell + Noether current (`30` ticks = `3 × 10` resident):
    let mut cpu2 = base.clone();
    for h in &mut cpu2.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
            h.val = ((rng.next_u32() as i32) >> 18) as i64;
            h.prev_val = h.val - ((rng.next_u32() as i32) >> 21) as i64;
        }
    }
    let reg2 = cpu2.fabric.add_regime(
        RegimeSpec {
            tag: 92,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu2.fabric
        .bind_scope(reg2, (0..n).filter(|&u| cpu2.is_trace(u)).collect());
    let mut gpu2 = cpu2.clone();
    let alg2 = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 256,
        skyrme_q: 1400,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    })
    .with_em(128, 64, 256);

    for _ in 0..30 {
        cpu2.fabric.step_regime(reg2, &alg2);
    }
    let mut batch2 = GpuBatch::new();
    let mut used_gpu2 = true;
    for _ in 0..3 {
        used_gpu2 &= batch2.step_n_resident(&mut gpu2.fabric, reg2, &alg2, 10);
    }
    assert_eq!(used_gpu2, gpu_available());
    assert_eq!(gpu2.fabric.ticks, cpu2.fabric.ticks);
    for u in 0..n {
        if !cpu2.is_trace(u) {
            continue;
        }
        assert_eq!(
            gpu2.fabric.marks[u].state.q, cpu2.fabric.marks[u].state.q,
            "S3+U1 resident state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu2.fabric.marks[u].prev.q, cpu2.fabric.marks[u].prev.q,
            "S3+U1 resident prev.q mismatch at trace {u}"
        );
    }
    for (eid, (gh, ch)) in gpu2
        .fabric
        .holds
        .iter()
        .zip(cpu2.fabric.holds.iter())
        .enumerate()
    {
        if ch.active && ch.kind == relog_dc::HoldKind::Link && ch.members.len() == 2 {
            assert_eq!(gh.val, ch.val, "U1 resident hold.val mismatch at hold {eid}");
            assert_eq!(gh.prev_val, ch.prev_val, "U1 resident hold.prev_val mismatch at hold {eid}");
        }
    }

    // 3. Two-layer S³_p × S³_e + E4 + V4 + U(1) + DAMP (`30` ticks = `3 × 10` resident):
    let mut cpu3 = cpu2.clone();
    for u in 0..n {
        if !cpu3.is_trace(u) {
            continue;
        }
        let qe = project_s3(
            [
                42_000,
                ((rng.next_u32() as i32) >> 17) as i64,
                ((rng.next_u32() as i32) >> 17) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let qep = project_s3(
            [
                qe[0] as i64,
                qe[1] as i64 + (((rng.next_u32() as i32) >> 20) as i64),
                qe[2] as i64 + (((rng.next_u32() as i32) >> 20) as i64),
                qe[3] as i64,
            ],
            qe,
        );
        cpu3.fabric.marks[u].state.qe = qe;
        cpu3.fabric.marks[u].prev.qe = qep;
    }
    let reg3 = cpu3.fabric.add_regime(
        RegimeSpec {
            tag: 93,
            active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu3.fabric
        .bind_scope(reg3, (0..n).filter(|&u| cpu3.is_trace(u)).collect());
    let mut gpu3 = cpu3.clone();
    let alg3 = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 64,
        skyrme_q: 1400,
        keep_bulk_q: 4000,
        pion_m_q: 6,
        v4_q: 120,
    })
    .with_em(128, 64, 512)
    .with_electron(32, 1600, 4050, 4, 80, 256);

    for _ in 0..30 {
        cpu3.fabric.step_regime(reg3, &alg3);
    }
    let mut batch3 = GpuBatch::new();
    let mut used_gpu3 = true;
    for _ in 0..3 {
        used_gpu3 &= batch3.step_n_resident(&mut gpu3.fabric, reg3, &alg3, 10);
    }
    assert_eq!(used_gpu3, gpu_available());
    assert_eq!(gpu3.fabric.ticks, cpu3.fabric.ticks);
    for u in 0..n {
        if !cpu3.is_trace(u) {
            continue;
        }
        assert_eq!(
            gpu3.fabric.marks[u].state.q, cpu3.fabric.marks[u].state.q,
            "S3xS3+U1 resident state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu3.fabric.marks[u].prev.q, cpu3.fabric.marks[u].prev.q,
            "S3xS3+U1 resident prev.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu3.fabric.marks[u].state.qe, cpu3.fabric.marks[u].state.qe,
            "S3xS3+U1 resident state.qe mismatch at trace {u}"
        );
        assert_eq!(
            gpu3.fabric.marks[u].prev.qe, cpu3.fabric.marks[u].prev.qe,
            "S3xS3+U1 resident prev.qe mismatch at trace {u}"
        );
    }
    for (eid, (gh, ch)) in gpu3
        .fabric
        .holds
        .iter()
        .zip(cpu3.fabric.holds.iter())
        .enumerate()
    {
        if ch.active && ch.kind == relog_dc::HoldKind::Link && ch.members.len() == 2 {
            assert_eq!(gh.val, ch.val, "S3xS3+U1 resident hold.val mismatch at hold {eid}");
            assert_eq!(gh.prev_val, ch.prev_val, "S3xS3+U1 resident hold.prev_val mismatch at hold {eid}");
        }
    }

    // 4. Two-layer S³_p × S³_e + E4 + V4 + unified AXIS_EM with topological 4-current (`30` ticks = `3 × 10` resident):
    let mut cpu4 = cpu3.clone();
    for u in 0..n {
        if !cpu4.is_trace(u) {
            continue;
        }
        let phi = (rng.next_u32() as i32) >> 18;
        let phi_prev = phi - ((rng.next_u32() as i32) >> 21);
        cpu4.fabric.marks[u].state.phi = phi;
        cpu4.fabric.marks[u].prev.phi = phi_prev;
    }
    let reg4 = cpu4.fabric.add_regime(
        RegimeSpec {
            tag: 94,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu4.fabric
        .bind_scope(reg4, (0..n).filter(|&u| cpu4.is_trace(u)).collect());
    let mut gpu4 = cpu4.clone();
    let alg4 = alg3.with_em(256, 64, 0).with_em_charge(512, 8, 64, 512);
    for _ in 0..30 {
        cpu4.fabric.step_regime(reg4, &alg4);
    }
    let mut batch4 = GpuBatch::new();
    let mut used_gpu4 = true;
    for _ in 0..3 {
        used_gpu4 &= batch4.step_n_resident(&mut gpu4.fabric, reg4, &alg4, 10);
    }
    assert_eq!(used_gpu4, gpu_available());
    assert_eq!(gpu4.fabric.ticks, cpu4.fabric.ticks);
    for u in 0..n {
        if !cpu4.is_trace(u) {
            continue;
        }
        assert_eq!(
            gpu4.fabric.marks[u].state.q, cpu4.fabric.marks[u].state.q,
            "S3xS3+U1+COULOMB resident state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu4.fabric.marks[u].prev.q, cpu4.fabric.marks[u].prev.q,
            "S3xS3+U1+COULOMB resident prev.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu4.fabric.marks[u].state.qe, cpu4.fabric.marks[u].state.qe,
            "S3xS3+U1+COULOMB resident state.qe mismatch at trace {u}"
        );
        assert_eq!(
            gpu4.fabric.marks[u].prev.qe, cpu4.fabric.marks[u].prev.qe,
            "S3xS3+U1+COULOMB resident prev.qe mismatch at trace {u}"
        );
        assert_eq!(
            gpu4.fabric.marks[u].state.phi, cpu4.fabric.marks[u].state.phi,
            "S3xS3+U1+COULOMB resident state.phi mismatch at trace {u}"
        );
        assert_eq!(
            gpu4.fabric.marks[u].prev.phi, cpu4.fabric.marks[u].prev.phi,
            "S3xS3+U1+COULOMB resident prev.phi mismatch at trace {u}"
        );
    }
    for (eid, (gh, ch)) in gpu4
        .fabric
        .holds
        .iter()
        .zip(cpu4.fabric.holds.iter())
        .enumerate()
    {
        if ch.active && ch.kind == relog_dc::HoldKind::Link && ch.members.len() == 2 {
            assert_eq!(gh.val, ch.val, "S3xS3+U1+COULOMB hold.val mismatch at hold {eid}");
            assert_eq!(gh.prev_val, ch.prev_val, "S3xS3+U1+COULOMB hold.prev_val mismatch at hold {eid}");
        }
    }

    // 5. Full S³_p × S³_e + E4 + V4 + AXIS_EM + ISOSPIN + WEAK (`30` ticks = `3 × 10` resident):
    let mut cpu5 = cpu4.clone();
    for u in 0..n {
        if !cpu5.is_trace(u) {
            continue;
        }
        let iso = ((rng.next_u32() as i32) >> 15).clamp(-Q_R, Q_R);
        let iso_prev = (iso - ((rng.next_u32() as i32) >> 20)).clamp(-Q_R, Q_R);
        cpu5.fabric.marks[u].state.iso = iso;
        cpu5.fabric.marks[u].prev.iso = iso_prev;
    }
    let reg5 = cpu5.fabric.add_regime(
        RegimeSpec {
            tag: 95,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_ISOSPIN,
                AXIS_WEAK,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu5.fabric
        .bind_scope(reg5, (0..n).filter(|&u| cpu5.is_trace(u)).collect());
    let mut gpu5 = cpu5.clone();
    let alg5 = alg4.with_isospin(512, 3600, 120, 64, 512);
    for _ in 0..30 {
        cpu5.fabric.step_regime(reg5, &alg5);
    }
    let mut batch5 = GpuBatch::new();
    let mut used_gpu5 = true;
    for _ in 0..3 {
        used_gpu5 &= batch5.step_n_resident(&mut gpu5.fabric, reg5, &alg5, 10);
    }
    assert_eq!(used_gpu5, gpu_available());
    assert_eq!(gpu5.fabric.ticks, cpu5.fabric.ticks);
    for u in 0..n {
        if !cpu5.is_trace(u) {
            continue;
        }
        assert_eq!(
            gpu5.fabric.marks[u].state.q, cpu5.fabric.marks[u].state.q,
            "ISOSPIN+WEAK resident state.q mismatch at trace {u}"
        );
        assert_eq!(
            gpu5.fabric.marks[u].state.qe, cpu5.fabric.marks[u].state.qe,
            "ISOSPIN+WEAK resident state.qe mismatch at trace {u}"
        );
        assert_eq!(
            gpu5.fabric.marks[u].state.phi, cpu5.fabric.marks[u].state.phi,
            "ISOSPIN+WEAK resident state.phi mismatch at trace {u}"
        );
        assert_eq!(
            gpu5.fabric.marks[u].state.iso, cpu5.fabric.marks[u].state.iso,
            "ISOSPIN+WEAK resident state.iso mismatch at trace {u}"
        );
        assert_eq!(
            gpu5.fabric.marks[u].prev.iso, cpu5.fabric.marks[u].prev.iso,
            "ISOSPIN+WEAK resident prev.iso mismatch at trace {u}"
        );
    }

    if let (Some(be), Some(dev)) = (gpu_backend_name(), gpu_device_name()) {
        println!("[gpu verify] backend={be} device={dev}: bit-exact 0/0 diffs on persistent VRAM sessions (E2+E4+V4, U1, S3xS3+U1, COULOMB & ISOSPIN+WEAK)");
    } else {
        println!("[gpu verify] GPU unavailable in sandbox: verified CPU fallback cleanly");
    }
}

#[test]
fn closed_s3_diff3_exact_baryon_charges_and_clusters() {
    use relog_phi::core::algebra::q_mul_s3;
    use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;

    let alg = PhiAlgebra::default();
    let mut base = PhiSpace::new_closed_s3(42);
    base.grow_to(12_000, 200);
    assert_eq!(base.verify_closed_s3_boundary(), 0);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();

    // Reset unfolded covering states to rest `[Q_R, 0, 0, 0]`.
    for u in 0..base.len() {
        if base.is_trace(u) {
            base.fabric.marks[u].state = PhiState::rest();
            base.fabric.marks[u].prev = PhiState::rest();
        }
    }

    let hedgehog = |dx: f64, dy: f64, dz: f64, rad: f64, sign: f64| -> [i32; 4] {
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let cutoff = rad * 3.5;
        if r >= cutoff {
            return [Q_R, 0, 0, 0];
        }
        if r <= 1e-6 {
            return [-Q_R, 0, 0, 0];
        }
        let th = std::f64::consts::PI * (1.0 - r / (r + rad));
        let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
        let th = th * s * s * (3.0 - 2.0 * s);
        let st = th.sin() * Q_R as f64;
        project_s3(
            [
                (th.cos() * Q_R as f64).round() as i64,
                (st * dx / r * sign).round() as i64,
                (st * dy / r).round() as i64,
                (st * dz / r).round() as i64,
            ],
            [Q_R, 0, 0, 0],
        )
    };

    let seed_centers = |sp: &mut PhiSpace, centers: &[([f64; 3], f64, f64)]| {
        for u in 0..sp.len() {
            if !sp.is_trace(u) {
                continue;
            }
            let [x, y, z] = pos[u];
            let mut acc = [Q_R, 0, 0, 0];
            for &(c, rad, sign) in centers {
                acc = q_mul_s3(acc, hedgehog(x - c[0], y - c[1], z - c[2], rad, sign));
            }
            sp.fabric.marks[u].state.q = acc;
            sp.fabric.marks[u].prev.q = acc;
        }
    };

    // Rest state -> B = 0.
    assert_eq!(base.baryon_charge_diff3(&alg), 0);

    // Single B = +1, B = -1, B = +2, B = +3, B = +4.
    let cases = [
        ("B=+1", vec![([0.0, 0.0, 0.0], 2.8, 1.0)], 1),
        ("B=-1", vec![([0.0, 0.0, 0.0], 2.8, -1.0)], -1),
        ("B=+2", vec![([-2.6, 0.0, 0.0], 2.4, 1.0), ([2.6, 0.0, 0.0], 2.4, 1.0)], 2),
        (
            "B=+3",
            vec![
                ([3.0, 0.0, 0.0], 2.2, 1.0),
                ([-1.5, 2.6, 0.0], 2.2, 1.0),
                ([-1.5, -2.6, 0.0], 2.2, 1.0),
            ],
            3,
        ),
        (
            "B=+4",
            vec![
                ([2.5, 2.5, 2.5], 2.2, 1.0),
                ([2.5, -2.5, -2.5], 2.2, 1.0),
                ([-2.5, 2.5, -2.5], 2.2, 1.0),
                ([-2.5, -2.5, 2.5], 2.2, 1.0),
            ],
            4,
        ),
    ];
    for (label, centers, expected) in cases {
        let mut s = base.clone();
        seed_centers(&mut s, &centers);
        let b = s.baryon_charge_diff3(&alg);
        println!("[diff3 charge {label}] exact B = {b:+}, expected = {expected:+}");
        assert_eq!(b, expected, "diff3 charge mismatch for {label}");
    }

    // Separated (+1, -1) pair -> total B = 0, per-cluster charges = [+1, -1].
    let mut pair = base.clone();
    seed_centers(&mut pair, &[([-3.6, 0.0, 0.0], 2.0, 1.0), ([3.6, 0.0, 0.0], 2.0, -1.0)]);
    assert_eq!(pair.baryon_charge_diff3(&alg), 0);
    let mut cl: Vec<i64> = pair
        .cluster_charges_diff3(&alg, &adj)
        .into_iter()
        .filter(|&(cnt, _, _)| cnt >= 20)
        .map(|(_, b, _)| b)
        .collect();
    cl.sort_unstable();
    println!("[diff3 (+1,-1) clusters] charges = {cl:?}");
    assert_eq!(cl, vec![-1, 1], "expected exact per-cluster charges [-1, +1]");
}

#[test]
fn closed_s3_unfolding_via_step_regime_is_manifold_and_isotropic() {
    use relog_phi::experiments::exp_01_metric::bfs_dist;

    let alg = PhiAlgebra::default();
    for seed in [7u32, 42, 137] {
        let mut s = PhiSpace::new_closed_s3(seed);
        let ticks = s.unfold_s3_to(4_000, 100);
        let n = s.active_trace_count();
        let n_tets = s.fabric.active_hold_count(4);
        let n_tris = s.fabric.active_hold_count(3);
        let bad_b = s.verify_closed_s3_boundary();
        let b_cov = s.baryon_charge_diff3(&alg);
        let max_deg = s.max_degree();
        let deg2 = s.active_deg_le_2_count();

        // Check local Hausdorff dimension `D` across 4 spread-out traces on the closed S³.
        let adj = s.build_adj();
        let mut ds = Vec::new();
        for k in 0..4 {
            let src = k * (n / 4);
            if !s.is_trace(src) {
                continue;
            }
            let d = bfs_dist(&adj, src);
            let max_d = d.iter().copied().filter(|&x| x != usize::MAX).max().unwrap_or(0);
            let mut vol = vec![0usize; max_d + 1];
            for (u, &du) in d.iter().enumerate() {
                if s.is_trace(u) && du <= max_d {
                    vol[du] += 1;
                }
            }
            for r in 1..=max_d {
                vol[r] += vol[r - 1];
            }
            let r_hi = (max_d / 3).max(4).min(max_d - 1);
            let xs: Vec<f64> = (2..=r_hi).map(|r| (r as f64).ln()).collect();
            let ys: Vec<f64> = (2..=r_hi).map(|r| (vol[r] as f64).ln()).collect();
            let mx = xs.iter().sum::<f64>() / xs.len() as f64;
            let my = ys.iter().sum::<f64>() / ys.len() as f64;
            let cov: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
            let vx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
            ds.push(cov / vx.max(1e-9));
        }
        let mean_d = ds.iter().sum::<f64>() / ds.len() as f64;
        println!(
            "[closed S3 seed={seed}] ticks={ticks} N={n} tris={n_tris} tets={n_tets} ∂T={bad_b} B_cov={b_cov:+} deg_max={max_deg} 4-pt_D={mean_d:.3}"
        );
        assert_eq!(n, 4_000);
        assert_eq!(bad_b, 0, "closed S3 must have exact zero boundary ∂T = 0");
        assert_eq!(b_cov.abs(), 1, "unfolded S3 must carry unit topological covering");
        assert_eq!(deg2, 0);
        assert!(max_deg <= 44, "unexpected degree spike: {max_deg}");
        assert!(
            (2.65..=3.25).contains(&mean_d),
            "expected 3D local Hausdorff dimension, got {mean_d:.3}"
        );
    }
}

#[test]
fn dual_s3_u1_gauge_invariance_and_energy_conservation() {
    let mut s = PhiSpace::new_closed_s3(42);
    s.unfold_to(1_200, 100);
    let n = s.len();
    let mut rng = Rng::new(0x5EED_0801);

    // Smooth charged wave packets on S³_p and S³_e coupled through U(1) so Störmer–Verlet
    // stays in the clean small-step regime (`|v| << Q_R`) while exchanging real energy with U(1).
    let adj = s.build_adj();
    let d0 = relog_phi::experiments::exp_01_metric::bfs_dist(&adj, 0);
    for u in 0..n {
        if !s.is_trace(u) {
            continue;
        }
        let du = d0[u];
        let (qp, qe) = if du <= 4 {
            let amp = (5 - du) as i64 * 3_500;
            let qp = project_s3([Q_R as i64, amp, (du as i64) * 1_500, 0], [Q_R, 0, 0, 0]);
            let qe = project_s3([Q_R as i64, (du as i64) * 1_500, amp, 0], [Q_R, 0, 0, 0]);
            (qp, qe)
        } else {
            ([Q_R, 0, 0, 0], [Q_R, 0, 0, 0])
        };
        s.fabric.marks[u].state = PhiState::with_pair(qp, qe, false);
        s.fabric.marks[u].prev = s.fabric.marks[u].state;
    }
    for h in &mut s.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            if d0[u] <= 4 || d0[v] <= 4 {
                let a = (rng.next_u32() % 12_000) as i64 - 6_000;
                let e = (rng.next_u32() % 800) as i64 - 400;
                h.val = a;
                h.prev_val = a - e;
            }
        }
    }

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 80,
            active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let traces: Vec<usize> = (0..n).filter(|&u| s.is_trace(u)).collect();
    s.fabric.bind_scope(reg, traces);

    // Exact Hamiltonian coupling ratio: `em_g_q / k_p == em_ge_q / k_e` (`1024 / 1024 == 512 / 512`),
    // including full Skyrme `E₄` + 3-ary variational `tri_hold_current` (`-∂E₄/∂A`) + Lorenz `H_div`.
    let alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 1024,
        skyrme_q: 1400,
        keep_bulk_q: Q_SCALE,
        ..FieldConfig::default()
    })
    .with_em(96, 0, 1024)
    .with_electron(512, 1200, Q_SCALE, 0, 0, 512);

    // Global `U(1)` rotation invariance (`q -> R_{+α} q`, `qe -> R_{-α} qe`) + local gauge
    // invariance at `em_c2_q = 0` (`A` driven purely by Noether current).
    let mut fab_orig = s.fabric.clone();
    let mut fab_gauge = s.fabric.clone();
    let mut fab_local_orig = s.fabric.clone();
    let mut fab_local_gauge = s.fabric.clone();
    let alpha_glob = (rng.next_u32() as i64 % U1_TWO_PI) - U1_PI;
    let alphas: Vec<i64> = (0..n)
        .map(|_| (rng.next_u32() as i64 % U1_TWO_PI) - U1_PI)
        .collect();
    for u in 0..n {
        if s.is_trace(u) {
            fab_gauge.marks[u].state.q = u1_transport(fab_gauge.marks[u].state.q, alpha_glob);
            fab_gauge.marks[u].prev.q = u1_transport(fab_gauge.marks[u].prev.q, alpha_glob);
            fab_gauge.marks[u].state.qe = u1_transport(fab_gauge.marks[u].state.qe, -alpha_glob);
            fab_gauge.marks[u].prev.qe = u1_transport(fab_gauge.marks[u].prev.qe, -alpha_glob);

            fab_local_gauge.marks[u].state.q =
                u1_transport(fab_local_gauge.marks[u].state.q, alphas[u]);
            fab_local_gauge.marks[u].prev.q =
                u1_transport(fab_local_gauge.marks[u].prev.q, alphas[u]);
            fab_local_gauge.marks[u].state.qe =
                u1_transport(fab_local_gauge.marks[u].state.qe, -alphas[u]);
            fab_local_gauge.marks[u].prev.qe =
                u1_transport(fab_local_gauge.marks[u].prev.qe, -alphas[u]);
        }
    }
    for h in &mut fab_local_gauge.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
            let shift = alphas[h.members[1]] - alphas[h.members[0]];
            h.val += shift;
            h.prev_val += shift;
        }
    }
    let alg_local = alg.with_em(0, 0, 1024);

    // Warm up 2 ticks so shadow Hamiltonian `B(t)·B(t-1)`, `div(t)·div(t-1)`, and `dq(t)·dq(t-1)` settle.
    for _ in 0..2 {
        fab_orig.step_regime(reg, &alg);
        fab_gauge.step_regime(reg, &alg);
        fab_local_orig.step_regime(reg, &alg_local);
        fab_local_gauge.step_regime(reg, &alg_local);
    }
    let total_h = |fab: &relog_dc::Fabric<PhiState>| -> (f64, f64, f64) {
        let (kp, e2p, e4p) =
            layer_energy_components_fabric(fab, alg.stiffness_q, alg.skyrme_q, false, true);
        let (ke, e2e, e4e) =
            layer_energy_components_fabric(fab, alg.e_stiffness_q, alg.e_skyrme_q, true, true);
        let (he, hb) = em_energy_fabric(fab, alg.em_c2_q);
        let hdiv = em_div_energy_fabric(fab, alg.em_c2_q);
        // Exact analytical ratio from `d(E2+E4)/dA + w_em * d(H_EM)/dA = 0`:
        // `w_em = (k_p / em_g_q) / 8`.
        let w_em = (alg.stiffness_q as f64 / alg.em_g_q as f64) / 8.0;
        (
            (kp + e2p + e4p) as f64,
            (ke + e2e + e4e) as f64,
            w_em * (he + hb + hdiv) as f64,
        )
    };
    let (hp0, he0, hem0) = total_h(&fab_orig);
    let h0 = hp0 + he0 + hem0;
    let mut max_drift = 0.0f64;
    let mut max_em_delta = 0.0f64;
    for _ in 0..30 {
        fab_orig.step_regime(reg, &alg);
        fab_gauge.step_regime(reg, &alg);
        fab_local_orig.step_regime(reg, &alg_local);
        fab_local_gauge.step_regime(reg, &alg_local);
        let (hpt, het, hemt) = total_h(&fab_orig);
        let ht = hpt + het + hemt;
        let drift = (ht - h0).abs() / h0.abs().max(1.0);
        if drift > max_drift {
            max_drift = drift;
        }
        let em_d = (hemt - hem0).abs() / h0.abs().max(1.0);
        if em_d > max_em_delta {
            max_em_delta = em_d;
        }
    }

    let (he_o, hb_o) = em_energy_fabric(&fab_local_orig, alg.em_c2_q);
    let (he_g, hb_g) = em_energy_fabric(&fab_local_gauge, alg.em_c2_q);
    let em_diff = ((he_g + hb_g) - (he_o + hb_o)).abs() as f64 / (he_o + hb_o).max(1) as f64;
    let mut max_qe_diff = 0.0f64;
    for u in 0..n {
        if !s.is_trace(u) {
            continue;
        }
        let qo = fab_local_orig.marks[u].state.qe;
        let qg = fab_local_gauge.marks[u].state.qe;
        let d0 = (qo[0] - qg[0]).abs() as f64 / Q_R as f64;
        let d3 = (qo[3] - qg[3]).abs() as f64 / Q_R as f64;
        let ro = (qo[1] as f64).hypot(qo[2] as f64) / Q_R as f64;
        let rg = (qg[1] as f64).hypot(qg[2] as f64) / Q_R as f64;
        max_qe_diff = max_qe_diff.max(d0).max(d3).max((ro - rg).abs());
    }
    println!(
        "[dual S3 x S3 + U(1)] gauge_em_diff={em_diff:.6} max_qe_diff={max_qe_diff:.6} H_tot_drift={:.4}% em_exchange={:.2}%",
        max_drift * 100.0,
        max_em_delta * 100.0
    );
    assert!(em_diff < 1e-3, "dual U(1) EM energy not gauge invariant: {em_diff}");
    assert!(max_qe_diff < 1e-3, "electron fiber not gauge invariant: {max_qe_diff}");
    assert!(
        max_drift < 0.02,
        "coupled S³_p + S³_e + U(1) Hamiltonian drifted too much: {:.3}%",
        max_drift * 100.0
    );
}

#[test]
fn coulomb_4ary_potential_falloff_and_variational_force() {
    use relog_dc::DistinctionAlgebra;
    use relog_phi::experiments::exp_01_metric::bfs_dist;
    use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;

    let mut base = PhiSpace::new_closed_s3(42);
    base.unfold_to(2_500, 100);
    let n = base.len();
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();
    for u in 0..n {
        if base.is_trace(u) {
            base.fabric.marks[u].state = PhiState::rest();
            base.fabric.marks[u].prev = PhiState::rest();
        }
    }
    let center = (0..n)
        .filter(|&u| base.is_trace(u))
        .min_by(|&a, &b| {
            let ra = pos[a][0].hypot(pos[a][1]).hypot(pos[a][2]);
            let rb = pos[b][0].hypot(pos[b][1]).hypot(pos[b][2]);
            ra.total_cmp(&rb)
        })
        .unwrap();
    let dist = bfs_dist(&adj, center);

    let hedgehog = |dx: f64, dy: f64, dz: f64, rad: f64, sign: f64| -> [i32; 4] {
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let cutoff = rad * 3.2;
        if r >= cutoff {
            return [Q_R, 0, 0, 0];
        }
        if r <= 1e-6 {
            return [-Q_R, 0, 0, 0];
        }
        let th = std::f64::consts::PI * (1.0 - r / (r + rad));
        let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
        let th = th * s * s * (3.0 - 2.0 * s);
        let st = th.sin() * Q_R as f64;
        project_s3(
            [
                (th.cos() * Q_R as f64).round() as i64,
                (st * dx / r * sign).round() as i64,
                (st * dy / r).round() as i64,
                (st * dz / r).round() as i64,
            ],
            [Q_R, 0, 0, 0],
        )
    };

    // 1. Solve `φ` strictly through `Fabric::step_regime` (`AXIS_EM` only, frozen matter):
    //    `p+` (`B = +1`) -> `φ > 0`, `p-` (`B = -1`) -> `φ < 0`, `e-` (`L = +1`) -> `φ < 0`.
    let solve_phi = |layer: u8, sign: f64| -> (PhiSpace, Vec<f64>) {
        let mut s = base.clone();
        let c = pos[center];
        for u in 0..n {
            if !s.is_trace(u) {
                continue;
            }
            let q = hedgehog(pos[u][0] - c[0], pos[u][1] - c[1], pos[u][2] - c[2], 2.0, sign);
            if layer == 0 {
                s.fabric.marks[u].state.q = q;
                s.fabric.marks[u].prev.q = q;
            } else {
                s.fabric.marks[u].state.qe = q;
                s.fabric.marks[u].prev.qe = q;
            }
        }
        let reg = s.fabric.add_regime(
            RegimeSpec {
                tag: 95,
                active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_EM],
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric
            .bind_scope(reg, (0..n).filter(|&u| s.is_trace(u)).collect());
        // Keep matter fixed while `φ` relaxes by running with `stiffness = 0, e_stiffness = 0, coul_f = 0`.
        let alg_phi_only = PhiAlgebra::from_config(FieldConfig {
            stiffness_q: 0,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            ..FieldConfig::default()
        })
        .with_electron(0, 0, Q_SCALE, 0, 0, 0)
        .with_em(256, 64, 0)
        .with_em_charge(512, 4, 256, 0);
        for _ in 0..80 {
            s.fabric.step_regime(reg, &alg_phi_only);
        }
        let mut shell_sum = [0.0f64; 10];
        let mut shell_cnt = [0usize; 10];
        for u in 0..n {
            if s.is_trace(u) && dist[u] < shell_sum.len() {
                shell_sum[dist[u]] += s.fabric.marks[u].state.phi as f64;
                shell_cnt[dist[u]] += 1;
            }
        }
        let prof: Vec<f64> = shell_sum
            .iter()
            .zip(&shell_cnt)
            .map(|(&sm, &ct)| if ct > 0 { sm / ct as f64 } else { 0.0 })
            .collect();
        (s, prof)
    };

    let (s_p, prof_p) = solve_phi(0, 1.0);
    let (_, prof_pbar) = solve_phi(0, -1.0);
    let (s_e, prof_e) = solve_phi(1, 1.0);
    assert_eq!(s_p.baryon_charge_diff3(&PhiAlgebra::default()), 1);
    assert_eq!(s_e.lepton_charge_diff3(&PhiAlgebra::default()), 1);

    println!("[coulomb φ(r) B=+1] {:?}", prof_p.iter().map(|v| v.round() as i64).collect::<Vec<_>>());
    println!("[coulomb φ(r) B=-1] {:?}", prof_pbar.iter().map(|v| v.round() as i64).collect::<Vec<_>>());
    println!("[coulomb φ(r) L=+1] {:?}", prof_e.iter().map(|v| v.round() as i64).collect::<Vec<_>>());

    assert!(prof_p[0] > 500.0 && prof_p[1] > prof_p[3] && prof_p[3] > prof_p[6], "B=+1 must generate positive decaying φ(r)");
    assert!(prof_pbar[0] < -500.0 && (prof_p[0] + prof_pbar[0]).abs() < 2.0, "B=-1 must generate exact opposite φ(r)");
    assert!(prof_e[0] < -500.0 && (prof_p[0] + prof_e[0]).abs() < 2.0, "L=+1 electron must generate exact negative φ(r)");

    // 2. Exact variational finite-difference verification of `quad_hold_feedback` force:
    //    impose a non-uniform external `φ` gradient across the proton, displace `q` along a random
    //    tangent direction `dq`, and verify `-ΔH_ext / (∑ M_u · F_coul(u) · dq_u) == 1.000 ± 0.02`.
    let mut s_var = s_p.clone();
    for u in 0..n {
        if s_var.is_trace(u) {
            // Linear external electric field along x (`φ = 10_000 * x`).
            s_var.fabric.marks[u].state.phi = (pos[u][0] * 10_000.0).round() as i32;
        }
    }
    let alg_var = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 64,
        skyrme_q: 0,
        keep_bulk_q: Q_SCALE,
        ..FieldConfig::default()
    })
    .with_electron(64, 0, Q_SCALE, 0, 0, 0)
    .with_em(256, 64, 0)
    .with_em_charge(512, 4, 256, 1024);

    let axes_var = [AXIS_E2, AXIS_ELECTRON, AXIS_EM];
    let mut fc_sum = vec![[0i64; 4]; n];
    for h in &s_var.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 4 {
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let (out, _) = alg_var.quad_hold_feedback(
                [
                    &s_var.fabric.marks[a].state,
                    &s_var.fabric.marks[b].state,
                    &s_var.fabric.marks[c].state,
                    &s_var.fabric.marks[d].state,
                ],
                [
                    &s_var.fabric.marks[a].prev,
                    &s_var.fabric.marks[b].prev,
                    &s_var.fabric.marks[c].prev,
                    &s_var.fabric.marks[d].prev,
                ],
                [0; 6],
                [0; 6],
                &axes_var,
            );
            for (k, &m_id) in [a, b, c, d].iter().enumerate() {
                for comp in 0..4 {
                    fc_sum[m_id][comp] += out[k].fc_p[comp];
                }
            }
        }
    }
    let (_, h_ext_0) = coulomb_energy_fabric(&s_var.fabric, &alg_var);
    let mut work = 0.0f64;
    for u in 0..n {
        if !s_var.is_trace(u) || dist[u] > 4 {
            continue;
        }
        let q0 = s_var.fabric.marks[u].state.q;
        let mut dq = [0i32; 4];
        for c in 0..4 {
            // Small displacement along the sign of the Coulomb force so net work is large and clean.
            dq[c] = (fc_sum[u][c].signum() * 120) as i32;
            s_var.fabric.marks[u].state.q[c] = q0[c] + dq[c];
        }
        // `M_u · F_coul(u) = (2 * deg / Q_R) * (coul_f / (deg * Q_SCALE)) * fc_sum[u]`.
        let scale = 2.0 * (alg_var.coul_f_q as f64) / ((Q_R as f64) * (Q_SCALE as f64));
        for c in 0..4 {
            work += scale * (fc_sum[u][c] as f64) * (dq[c] as f64);
        }
    }
    let (_, h_ext_1) = coulomb_energy_fabric(&s_var.fabric, &alg_var);
    let neg_dh = -(h_ext_1 - h_ext_0) as f64;
    let ratio = neg_dh / work;
    println!(
        "[coulomb variational check] -ΔH_ext={neg_dh:.1} work={work:.1} ratio={ratio:.4}"
    );
    assert!(
        work > 5_000.0 && (ratio - 1.0).abs() < 0.02,
        "4-ary Coulomb force failed exact variational check: work={work:.1} ratio={ratio:.4}"
    );
}

#[test]
fn bell_11d_two_regime_cpu_vs_gpu_bit_exact() {
    let mut cpu = PhiSpace::new_closed_s3(7);
    cpu.grow_to(1_000, 120);
    let n = cpu.len();
    let traces: Vec<usize> = (0..n).filter(|&u| cpu.is_trace(u)).collect();
    let mut rng = Rng::new(1111);
    for &u in &traces {
        let q = project_s3(
            [
                50_000,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let st = PhiState::with_q(q, false);
        cpu.fabric.marks[u].state = st;
        cpu.fabric.marks[u].prev = st;
    }
    let ua = traces[10];
    let ub = traces[200];
    cpu.fabric.marks[ua].state.bell_axis_q = 0;
    cpu.fabric.marks[ua].state.q_debt = -10_000;
    cpu.fabric.marks[ua].prev = cpu.fabric.marks[ua].state;
    cpu.fabric.marks[ub].state.bell_axis_q = 51_472;
    cpu.fabric.marks[ub].state.q_debt = 10_000;
    cpu.fabric.marks[ub].prev = cpu.fabric.marks[ub].state;

    let reg_field = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 211,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu.fabric.bind_scope(reg_field, traces.clone());
    // Empty-scope latent regime: never clobbers `prev.q` on CPU fallback!
    let reg_bell = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 212,
            active_axes: vec![AXIS_BELL],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu.fabric.add_latent_hold(reg_bell, vec![ua, ub], 1);
    cpu.fabric.add_latent_hold(reg_bell, vec![ua], 1);
    cpu.fabric.add_latent_hold(reg_bell, vec![ub], 1);

    let mut gpu = cpu.clone();
    let alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 64,
        skyrme_q: 2_200,
        keep_bulk_q: 4_070,
        pion_m_q: 8,
        v4_q: 0,
    })
    .with_em(192, 0, 256);

    let mut batch = relog_phi::core::gpu::GpuBatch::new();
    for t in 1..=20 {
        cpu.fabric.step_regime(reg_field, &alg);
        cpu.fabric.step_regime(reg_bell, &alg);
        if t == 1 {
            batch.step_n(&mut gpu.fabric, reg_field, &alg, 1);
        } else {
            batch.step_n_resident(&mut gpu.fabric, reg_field, &alg, 1);
        }
        gpu.fabric.step_regime(reg_bell, &alg);
    }

    for &u in &traces {
        assert_eq!(gpu.fabric.marks[u].state.q, cpu.fabric.marks[u].state.q, "q mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].prev.q, cpu.fabric.marks[u].prev.q, "prev.q mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.qe, cpu.fabric.marks[u].state.qe, "qe mismatch at {u}");
        assert_eq!(
            gpu.fabric.marks[u].state.bell_outcome, cpu.fabric.marks[u].state.bell_outcome,
            "bell_outcome mismatch at {u}"
        );
    }
    assert_ne!(cpu.fabric.marks[ua].state.bell_outcome, 0, "ua must resolve");
    assert_ne!(cpu.fabric.marks[ub].state.bell_outcome, 0, "ub must resolve");

    // Also verify `step_n_resident_watch` on `[ua, ub]` matches CPU bit-for-bit at watched detectors.
    let mut gpu_sub = {
        let mut s = PhiSpace::new_closed_s3(7);
        s.grow_to(1_000, 120);
        let mut r = Rng::new(1111);
        for &u in &traces {
            let q = project_s3(
                [
                    50_000,
                    ((r.next_u32() as i32) >> 18) as i64,
                    ((r.next_u32() as i32) >> 18) as i64,
                    ((r.next_u32() as i32) >> 18) as i64,
                ],
                [Q_R, 0, 0, 0],
            );
            let st = PhiState::with_q(q, false);
            s.fabric.marks[u].state = st;
            s.fabric.marks[u].prev = st;
        }
        s.fabric.marks[ua].state.bell_axis_q = 0;
        s.fabric.marks[ua].state.q_debt = -10_000;
        s.fabric.marks[ua].prev = s.fabric.marks[ua].state;
        s.fabric.marks[ub].state.bell_axis_q = 51_472;
        s.fabric.marks[ub].state.q_debt = 10_000;
        s.fabric.marks[ub].prev = s.fabric.marks[ub].state;
        let rf = s.fabric.add_regime(
            RegimeSpec {
                tag: 211,
                active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric.bind_scope(rf, traces.clone());
        let rb = s.fabric.add_regime(
            RegimeSpec {
                tag: 212,
                active_axes: vec![AXIS_BELL],
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric.add_latent_hold(rb, vec![ua, ub], 1);
        s.fabric.add_latent_hold(rb, vec![ua], 1);
        s.fabric.add_latent_hold(rb, vec![ub], 1);
        let mut b = relog_phi::core::gpu::GpuBatch::new();
        for _ in 1..=20 {
            b.step_n_resident_watch(&mut s.fabric, rf, &alg, 1, &[ua, ub]);
            s.fabric.step_regime(rb, &alg);
        }
        s
    };
    for &u in &[ua, ub] {
        assert_eq!(gpu_sub.fabric.marks[u].state.q, cpu.fabric.marks[u].state.q, "watch q mismatch at {u}");
        assert_eq!(gpu_sub.fabric.marks[u].prev.q, cpu.fabric.marks[u].prev.q, "watch prev.q mismatch at {u}");
        assert_eq!(gpu_sub.fabric.marks[u].state.qe, cpu.fabric.marks[u].state.qe, "watch qe mismatch at {u}");
        assert_eq!(
            gpu_sub.fabric.marks[u].state.bell_outcome, cpu.fabric.marks[u].state.bell_outcome,
            "watch bell_outcome mismatch at {u}"
        );
    }
    let _ = &mut gpu_sub;
}

#[test]
fn photoeffect_10c_two_regime_cpu_vs_gpu_bit_exact() {
    use relog_phi::core::algebra::{AXIS_QUANTUM, AXIS_WEAK};

    let mut base = PhiSpace::new_closed_s3(7);
    base.grow_to(800, 120);
    let n = base.len();
    let traces: Vec<usize> = (0..n).filter(|&u| base.is_trace(u)).collect();
    let mut rng = Rng::new(1010);
    for &u in &traces {
        let q = project_s3(
            [
                55_000,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let qe = project_s3(
            [
                52_000,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
                ((rng.next_u32() as i32) >> 18) as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let mut st = PhiState::with_pair(q, qe, false);
        st.phi = ((rng.next_u32() as i32) >> 20).clamp(-2000, 2000);
        st.iso = ((rng.next_u32() as i32) >> 16).clamp(-Q_R, Q_R);
        base.fabric.marks[u].state = st;
        base.fabric.marks[u].prev = st;
    }
    let dets = vec![traces[5], traces[12], traces[25]];
    for &u in &dets {
        base.fabric.marks[u].state.q_debt = 500;
        base.fabric.marks[u].prev.q_debt = 500;
    }
    // Kick a few U(1) links to produce live frequency `ω_q` and `hold_accel`.
    let mut kicked = 0usize;
    for h in &mut base.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
            h.prev_val = -200_000;
            kicked += 1;
            if kicked >= 40 {
                break;
            }
        }
    }

    let alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 32,
        skyrme_q: 1600,
        keep_bulk_q: 4096,
        pion_m_q: 2,
        v4_q: 0,
    })
    .with_electron(128, 1200, 4096, 8, 0, 0)
    .with_em(192, 16, 0)
    .with_em_charge(16, 4, 128, 256)
    .with_isospin(256, 3600, 64, 0, 0)
    .with_quantum(12, 4_000, 100, 10)
    .with_quantum_windows(2, 4);

    // Reference: single-regime CPU `step_regime` with `AXIS_QUANTUM` included.
    let mut cpu = base.clone();
    let reg_cpu = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 301,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_ISOSPIN,
                AXIS_WEAK,
                AXIS_QUANTUM,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu.fabric.bind_scope(reg_cpu, traces.clone());
    cpu.fabric.add_latent_hold(reg_cpu, dets.clone(), 1);

    // Two-regime GPU (`reg_phys`) + empty-scope CPU (`reg_q`), exercising `apply_external_hold_step`.
    let mut gpu = base.clone();
    let reg_phys = gpu.fabric.add_regime(
        RegimeSpec {
            tag: 302,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_ISOSPIN,
                AXIS_WEAK,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    gpu.fabric.bind_scope(reg_phys, traces.clone());
    let reg_q = gpu.fabric.add_regime(
        RegimeSpec {
            tag: 303,
            active_axes: vec![AXIS_ELECTRON, AXIS_QUANTUM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    gpu.fabric.add_latent_hold(reg_q, dets.clone(), 1);

    let mut batch = relog_phi::core::gpu::GpuBatch::new();
    for _ in 0..16 {
        cpu.fabric.step_regime(reg_cpu, &alg);
        batch.step_n(&mut gpu.fabric, reg_phys, &alg, 1);
        gpu.fabric.step_regime(reg_q, &alg);
    }

    for &u in &traces {
        assert_eq!(gpu.fabric.marks[u].state.q, cpu.fabric.marks[u].state.q, "10C q mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.qe, cpu.fabric.marks[u].state.qe, "10C qe mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].prev.qe, cpu.fabric.marks[u].prev.qe, "10C prev.qe mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.phi, cpu.fabric.marks[u].state.phi, "10C phi mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.iso, cpu.fabric.marks[u].state.iso, "10C iso mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.q_sum_f, cpu.fabric.marks[u].state.q_sum_f, "10C q_sum_f mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.q_sum_df, cpu.fabric.marks[u].state.q_sum_df, "10C q_sum_df mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.q_debt, cpu.fabric.marks[u].state.q_debt, "10C q_debt mismatch at {u}");
        assert_eq!(gpu.fabric.marks[u].state.q_clicks, cpu.fabric.marks[u].state.q_clicks, "10C q_clicks mismatch at {u}");
    }
    assert!(
        dets.iter().any(|&u| cpu.fabric.marks[u].state.q_sum_df > 0),
        "test must exercise non-zero hold_accel accumulation"
    );
}

#[test]
fn audit2_kernel_and_gpu_edge_case_regressions() {
    use relog_dc::DistinctionAlgebra;
    use relog_phi::core::algebra::{int_cos_sin_q16, project_tangent};

    // 1. `int_cos_sin_q16` must handle `i64::MIN` without overflow/panic.
    let (c_min, s_min) = int_cos_sin_q16(i64::MIN);
    assert!(c_min.abs() <= Q_R as i64 && s_min.abs() <= Q_R as i64);

    // 2. `project_tangent` must not overflow `i64` for large `|v| > 2^29` (e.g. large Coulomb `phi`).
    let big_v = [2_000_000_000i64, -1_500_000_000, 1_000_000_000, 500_000_000];
    let q_ref = project_s3([40_000, 30_000, -25_000, 35_000], [Q_R, 0, 0, 0]);
    let vt = project_tangent(big_v, q_ref);
    for c in vt {
        assert!(c.abs() <= Q_R / 2);
    }

    // 3. `diff1_on_hold` continuity at `hold_val == 0` vs `hold_val != 0` without `AXIS_E2`.
    let alg_el = PhiAlgebra::default().with_em(128, 0, 0);
    let sa = PhiState::with_pair([Q_R, 0, 0, 0], [Q_R, 0, 0, 0], false);
    let sb = PhiState::with_pair([0, Q_R, 0, 0], [0, Q_R, 0, 0], false);
    let axes_el_u1 = [AXIS_EM, AXIS_ELECTRON];
    let (d0, _, m0) = alg_el.diff1_on_hold(&sa, &sb, 0, 0, &axes_el_u1);
    let (d1, _, m1) = alg_el.diff1_on_hold(&sa, &sb, 1, 0, &axes_el_u1);
    assert_eq!(d0.dp, d1.dp, "dp must not jump discontinuously when hold_val crosses 0");
    assert!((m0 - m1).abs() <= 4, "mag must stay continuous near hold_val=0: {m0} vs {m1}");

    // 4. `GpuBatch` with `!trace_dyn && !use_u1` must never crash (`NULL` memcpy) and must match CPU.
    let mut cpu = PhiSpace::new_closed_s3(7);
    cpu.grow_to(200, 40);
    let traces: Vec<usize> = (0..cpu.len()).filter(|&u| cpu.is_trace(u)).collect();
    let reg_nop = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 401,
            active_axes: vec![AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu.fabric.bind_scope(reg_nop, traces[..100].to_vec());
    let mut gpu = cpu.clone();
    let alg = PhiAlgebra::default();
    cpu.fabric.step_regime(reg_nop, &alg);
    let mut batch = relog_phi::core::gpu::GpuBatch::new();
    batch.step_n(&mut gpu.fabric, reg_nop, &alg, 1);
    assert_eq!(gpu.fabric.ticks, cpu.fabric.ticks);
    for &u in &traces {
        assert_eq!(gpu.fabric.marks[u].state.q, cpu.fabric.marks[u].state.q);
        assert_eq!(gpu.fabric.marks[u].prev.q, cpu.fabric.marks[u].prev.q);
    }

    // 5. `step_n_resident_watch` must ignore out-of-scope traces and duplicates.
    let reg_sub = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 402,
            active_axes: vec![AXIS_E2],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let in_scope = traces[..100].to_vec();
    let out_of_scope = traces[150];
    cpu.fabric.bind_scope(reg_sub, in_scope);
    cpu.fabric.marks[out_of_scope].prev.q = [0, Q_R, 0, 0];
    let mut gpu2 = cpu.clone();
    let mut batch2 = relog_phi::core::gpu::GpuBatch::new();
    batch2.step_n_resident_watch(
        &mut gpu2.fabric,
        reg_sub,
        &alg,
        1,
        &[traces[5], traces[5], out_of_scope],
    );
    assert_eq!(
        gpu2.fabric.marks[out_of_scope].prev.q,
        [0, Q_R, 0, 0],
        "out-of-scope trace must never be touched by step_n_resident_watch"
    );

    // 6. Regression: `enable_trace_dynamics == false` with `enable_tri_diff2 == true` (`[AXIS_E4]`)
    //    must never panic with out-of-bounds `net_d2` indexing in `Fabric::step_regime`.
    let reg_e4_only = cpu.fabric.add_regime(
        RegimeSpec {
            tag: 403,
            active_axes: vec![AXIS_E4],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cpu.fabric.bind_scope(reg_e4_only, traces[..100].to_vec());
    let alg_e4 = PhiAlgebra {
        skyrme_q: 1600,
        ..PhiAlgebra::default()
    };
    cpu.fabric.step_regime(reg_e4_only, &alg_e4);
}

#[test]
fn model_params_presets_roundtrip_and_experiment_parity() {
    use relog_dc::check_algebra_axioms;
    use relog_phi::core::model::{ModelParams, ModelPreset};
    use relog_phi::experiments::exp_08_chemistry::ChemistryParams;
    use relog_phi::experiments::exp_09_coulomb_matter::CoulombMatterParams;
    use relog_phi::experiments::exp_10_isospin_weak::IsospinWeakParams;

    let mut s2 = PhiState::with_q([0, Q_R, 0, 0], false);
    s2.phi = 1234;
    s2.iso = Q_R / 2;
    let mut s3 = PhiState::with_pair([0, 0, Q_R, 0], [0, Q_R, 0, 0], false);
    s3.phi = -777;
    s3.iso = -Q_R / 2;
    let mut s4 = PhiState::with_pair([0, 0, 0, Q_R], [0, 0, Q_R, 0], false);
    s4.phi = 321;
    s4.iso = Q_R;
    let samples = [PhiState::rest(), s2, s3, s4];

    for &preset in ModelPreset::ALL {
        let params = preset.params();
        params
            .validate()
            .unwrap_or_else(|e| panic!("preset {} failed validation: {e}", preset.id()));
        let json = serde_json::to_string_pretty(&params).expect("serialize ModelParams");
        let back: ModelParams = serde_json::from_str(&json).expect("deserialize ModelParams");
        assert_eq!(params, back, "JSON round-trip mismatch for preset {}", preset.id());

        let alg = params.to_algebra();
        let spec = params.regime_spec(99);
        assert!(
            !spec.active_axes.is_empty(),
            "preset {} must activate at least one axis",
            preset.id()
        );
        let ax = check_algebra_axioms(&alg, &samples, &spec.active_axes);
        assert!(
            ax.is_ok(),
            "preset {} violated DistinctionAlgebra axioms: {ax:?}",
            preset.id()
        );
    }

    // Exact bit-for-bit parity with experiment default parameter structs.
    assert_eq!(
        ModelPreset::ChemistryU1.params().to_algebra(),
        ChemistryParams::default().to_algebra()
    );
    assert_eq!(
        ModelPreset::Chemistry4Pot.params().to_algebra(),
        CoulombMatterParams::default().to_algebra()
    );
    assert_eq!(
        ModelPreset::BetaDecay.params().to_algebra(),
        IsospinWeakParams::default().to_algebra()
    );

    // Regression checks for `ModelParams::active_axes()` and EM mode mutual exclusion.
    let mut elec_only = ModelPreset::Chemistry4Pot.params();
    elec_only.baryon.enabled = false;
    elec_only.em.enabled = false;
    elec_only.validate().expect("electron-only config must validate");
    let e_axes = elec_only.active_axes();
    assert!(e_axes.contains(&AXIS_ELECTRON) && e_axes.contains(&AXIS_E4) && e_axes.contains(&AXIS_DAMP) && e_axes.contains(&AXIS_V4));

    let mut hybrid_bad = ModelPreset::Chemistry4Pot.params();
    hybrid_bad.em.em_g_q = 4;
    assert!(
        hybrid_bad.validate().is_err(),
        "mixing em_g_q with coul_g_q/coul_f_q must fail validation"
    );
}
