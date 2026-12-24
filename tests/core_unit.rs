use std::fs;
use std::path::Path;

use relog_phi::core::field::{Field, FieldConfig, Q_R};
use relog_phi::core::graph::{Graph, GraphConfig};
use relog_phi::core::rng::Rng;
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

    // `usize_below` must use full 64-bit modulo so `wasm32` and 64-bit native match bit-for-bit.
    let mut r1 = Rng::new(42);
    let mut r2 = Rng::new(42);
    for bound in [2usize, 3, 7, 13, 100, 1024] {
        let expected = (r1.next_u64() % (bound as u64)) as usize;
        assert_eq!(r2.usize_below(bound), expected);
    }
}

#[test]
fn graph_is_deterministic_undirected_and_causal() {
    let mut g1 = Graph::new(GraphConfig::flat_3d(), 42);
    let mut g2 = Graph::new(GraphConfig::flat_3d(), 42);
    g1.grow_to(1_000, 200);
    g2.grow_to(1_000, 200);

    assert_eq!(g1.len(), 1_000);
    assert_eq!(g1.adj, g2.adj);
    assert_eq!(g1.ph, g2.ph);
    assert_eq!(g1.rank, g2.rank);
    assert!(g1.max_edge_gen_gap() <= 1);

    // Every edge must be undirected, simple (no self-loops, no duplicates).
    for (u, nbrs) in g1.adj.iter().enumerate() {
        for (idx, &v) in nbrs.iter().enumerate() {
            assert_ne!(u, v, "self-loop at vertex {u}");
            assert!(g1.has_edge(v, u), "directed asymmetry {u} -> {v}");
            assert!(
                !nbrs[idx + 1..].contains(&v),
                "duplicate edge ({u}, {v})"
            );
        }
    }
}

#[test]
fn config_validation_rejects_bad_inputs() {
    let ok_json = r#"{
        "experiment": "metric",
        "seed": 42,
        "target_nodes": 1000,
        "graph": {
            "seed_shape": "ball3d",
            "max_rank": 2,
            "top_splits": 3,
            "spread_passes": 4,
            "edge_flips": true,
            "flip_passes": 4,
            "mature_age": 7
        }
    }"#;
    let parsed: ExperimentConfig = serde_json::from_str(ok_json).expect("valid config");
    assert!(parsed.validate().is_ok());

    let typo_json = ok_json.replace("\"edge_flips\": true", "\"edge_flip\": true");
    assert!(serde_json::from_str::<ExperimentConfig>(&typo_json).is_err());

    let bad_rank_json = ok_json.replace("\"max_rank\": 2", "\"max_rank\": 9");
    let bad_rank: ExperimentConfig = serde_json::from_str(&bad_rank_json).expect("parses");
    assert!(bad_rank.validate().is_err());

    let bad_nodes_json = ok_json.replace("\"target_nodes\": 1000", "\"target_nodes\": 9999999");
    let bad_nodes: ExperimentConfig = serde_json::from_str(&bad_nodes_json).expect("parses");
    assert!(bad_nodes.validate().is_err());
}

fn collect_json_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir).expect("read config directory") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_json_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("json") {
            out.push(path);
        }
    }
}

#[test]
fn all_repo_configs_parse_and_validate() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("configs");
    let mut files = Vec::new();
    collect_json_files(&dir, &mut files);
    for path in &files {
        let raw = fs::read_to_string(path).expect("read config");
        let cfg: ExperimentConfig =
            serde_json::from_str(&raw).unwrap_or_else(|e| panic!("bad JSON in {:?}: {e}", path));
        cfg.validate()
            .unwrap_or_else(|e| panic!("validation failed in {:?}: {e}", path));
    }
    assert!(
        files.len() >= 10,
        "expected at least 10 preset configs, found {}",
        files.len()
    );
}

#[test]
fn field_preserves_s3_norm_tangency_and_determinism() {
    let mut g = Graph::new(GraphConfig::flat_2d(), 42);
    g.grow_to(300, 120);

    let mut f1 = Field::new(&g, FieldConfig::default());
    let mut f2 = Field::new(&g, FieldConfig::default());
    f1.kick_velocity(6, 12_000);
    f2.kick_velocity(6, 12_000);

    for _ in 0..20 {
        f1.step(&g);
        f2.step(&g);
    }
    assert_eq!(f1.q, f2.q);
    assert_eq!(f1.v, f2.v);

    // Every state stays on the discrete `S³` sphere `|q| ≈ Q_R` and velocity stays tangent `v · q ≈ 0`.
    for u in 0..g.len() {
        let q = f1.q[u];
        let v = f1.v[u];
        let norm2 = q[0] as i64 * q[0] as i64
            + q[1] as i64 * q[1] as i64
            + q[2] as i64 * q[2] as i64
            + q[3] as i64 * q[3] as i64;
        let target = Q_R as i64 * Q_R as i64;
        let rel_err = (norm2 - target).abs() as f64 / target as f64;
        assert!(rel_err < 1e-3, "S³ norm drifted at vertex {u}: rel_err={rel_err}");

        let dot = (q[0] as i64 * v[0] as i64
            + q[1] as i64 * v[1] as i64
            + q[2] as i64 * v[2] as i64
            + q[3] as i64 * v[3] as i64)
            .abs();
        assert!(dot <= Q_R as i64 * 4, "velocity not tangent at vertex {u}: dot={dot}");
    }
}

#[test]
fn hamiltonian_energy_is_conserved_and_rotation_invariant() {
    let mut g = Graph::new(GraphConfig::flat_3d(), 42);
    g.grow_to(2_000, 200);

    // Closed lossless graph (`keep_bulk_q = keep_rim_q = 4096`, no sponge).
    let fcfg = FieldConfig {
        stiffness_q: 2048,
        keep_bulk_q: 4096,
        keep_rim_q: 4096,
    };
    let mut f = Field::new(&g, fcfg);
    // Smooth localized linear wave packet in channel 1 at center `6` + neighbors.
    f.kick_velocity(6, 4_000);
    for &nb in &g.adj[6] {
        f.kick_velocity(nb, 2_000);
    }

    // Measure after 2 warmup ticks so kinetic + potential energy are balanced on the symplectic leapfrog.
    f.step(&g);
    f.step(&g);
    let e0 = f.total_energy(&g);
    assert!(e0 > 100, "initial wave packet energy too small: {e0}");

    // Global S³ rotation (`swap q0 <-> q2`, i.e. 90° rotation of every node) must keep `total_energy` IDENTICAL!
    let mut f_rot = f.clone();
    for u in 0..g.len() {
        let q = f_rot.q[u];
        let v = f_rot.v[u];
        f_rot.q[u] = [q[2], q[1], -q[0], q[3]];
        f_rot.v[u] = [v[2], v[1], -v[0], v[3]];
    }
    assert_eq!(
        f_rot.total_energy(&g),
        e0,
        "total_energy must be strictly invariant under global S³ rotations"
    );

    // Verify local `node_energy` sums accurately to `total_energy`.
    let sum_local: i64 = (0..g.len()).map(|u| f.node_energy(&g, u)).sum();
    let local_err = (sum_local - e0).abs() as f64 / e0 as f64;
    assert!(
        local_err < 0.01,
        "sum of node_energy ({sum_local}) diverged from total_energy ({e0}): {:.2}%",
        local_err * 100.0
    );

    // Sanity check: enabling bulk damping must genuinely dissipate energy.
    let mut f_damped = f.clone();
    f_damped.config.keep_bulk_q = 3686;
    for _ in 0..20 {
        f_damped.step(&g);
    }
    let e_damped = f_damped.total_energy(&g);
    assert!(
        e_damped < e0 / 2,
        "expected bulk damping to reduce total_energy substantially: e_damped={e_damped} vs e0={e0}"
    );

    // Evolve 80 ticks in closed lossless graph: symplectic Hamiltonian stays tightly conserved.
    let mut max_rel_drift = 0.0f64;
    for _ in 0..80 {
        f.step(&g);
        let et = f.total_energy(&g);
        let rel = (et - e0).abs() as f64 / e0 as f64;
        if rel > max_rel_drift {
            max_rel_drift = rel;
        }
    }
    println!("[hamiltonian conservation] E0={e0}, max_rel_drift={:.2}%", max_rel_drift * 100.0);
    assert!(
        max_rel_drift < 0.01,
        "Hamiltonian drifted too much in closed lossless graph: {:.2}%",
        max_rel_drift * 100.0
    );
}

#[test]
fn split_and_merge_preserve_graph_and_field_integrity() {
    use relog_phi::core::field::TopoConfig;

    let mut g = Graph::new(GraphConfig::flat_3d(), 42);
    g.grow_to(1_500, 200);
    let mut f = Field::new(&g, FieldConfig::default());
    f.set_channel_displacement(6, 2, 24_000);

    let split_cfg = TopoConfig {
        allow_split: true,
        allow_merge: false,
        split_th: 200,
        merge_th: 2,
        split_cap: 32,
        merge_cap: 0,
        max_deg: 26,
        max_nodes: 3_000,
    };
    let mut total_splits = 0usize;
    for _ in 0..10 {
        f.set_channel_displacement(6, 2, 24_000);
        let evs = f.step_coupled(&mut g, &split_cfg, None);
        total_splits += evs.len();
    }
    assert!(total_splits > 10, "expected splits around excited node, got {total_splits}");
    assert_eq!(g.len(), f.len());

    // Now cool down and allow calm edge merges, while pinning center `6` and vertex `0`.
    let merge_cfg = TopoConfig {
        allow_split: false,
        allow_merge: true,
        split_th: 10_000,
        merge_th: 50,
        split_cap: 0,
        merge_cap: 32,
        max_deg: 26,
        max_nodes: 3_000,
    };
    let n_before_merge = g.len();
    let mut pinned = vec![false; n_before_merge];
    pinned[0] = true;
    pinned[6] = true;
    let q0_before = f.q[0];
    for _ in 0..10 {
        let evs = f.step_coupled(&mut g, &merge_cfg, Some(&pinned));
        for ev in evs {
            if let relog_phi::core::graph::TopoEvent::Merge { keep_old, drop, .. } = ev {
                assert!(!pinned[keep_old] && !pinned[drop], "pinned vertex was merged!");
                pinned.swap_remove(drop);
            }
        }
    }
    assert!(g.len() < n_before_merge, "expected calm edges to merge back");
    assert_eq!(g.len(), f.len());
    assert!(pinned[0] && pinned[6], "pinned flags must remain intact");
    assert_ne!(q0_before, [0, 0, 0, 0]);

    // Verify graph remains strictly simple, undirected, connected, with valid parent/child
    // links and intact `S³` norm + velocity tangency on every vertex.
    use relog_phi::core::graph::NONE;
    for (u, nbrs) in g.adj.iter().enumerate() {
        for (idx, &v) in nbrs.iter().enumerate() {
            assert_ne!(u, v, "self-loop at {u}");
            assert!(v < g.len(), "out-of-bounds neighbor {v} at {u}");
            assert!(g.has_edge(v, u), "asymmetric edge {u} -> {v}");
            assert!(!nbrs[idx + 1..].contains(&v), "duplicate edge ({u}, {v})");
        }
        if g.parent[u] != NONE {
            assert!(
                g.parent[u] < g.len() && g.has_edge(u, g.parent[u]),
                "dangling parent link at {u}: {}",
                g.parent[u]
            );
        }
        if g.child[u] != NONE {
            assert!(
                g.child[u] < g.len() && g.has_edge(u, g.child[u]),
                "dangling child link at {u}: {}",
                g.child[u]
            );
        }
        let q = f.q[u];
        let v = f.v[u];
        let norm2 = q[0] as i64 * q[0] as i64
            + q[1] as i64 * q[1] as i64
            + q[2] as i64 * q[2] as i64
            + q[3] as i64 * q[3] as i64;
        let target = Q_R as i64 * Q_R as i64;
        let rel_err = (norm2 - target).abs() as f64 / target as f64;
        assert!(rel_err < 1e-3, "S³ norm drifted after split/merge at {u}: {rel_err}");
        let dot = (q[0] as i64 * v[0] as i64
            + q[1] as i64 * v[1] as i64
            + q[2] as i64 * v[2] as i64
            + q[3] as i64 * v[3] as i64)
            .abs();
        assert!(dot <= Q_R as i64 * 4, "velocity not tangent after split/merge at {u}: {dot}");
    }

    // Verify single connected component after splits + merges.
    let mut visited = vec![false; g.len()];
    let mut queue = std::collections::VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    let mut seen = 0usize;
    while let Some(u) = queue.pop_front() {
        seen += 1;
        for &nb in &g.adj[u] {
            if !visited[nb] {
                visited[nb] = true;
                queue.push_back(nb);
            }
        }
    }
    assert_eq!(seen, g.len(), "graph disconnected after splits/merges: {seen}/{}", g.len());
}

#[test]
fn hamiltonian_energy_balance_across_split_and_merge() {
    use relog_phi::core::field::TopoConfig;

    let mut g = Graph::new(GraphConfig::flat_3d(), 42);
    g.grow_to(1_500, 200);
    let fcfg = FieldConfig {
        stiffness_q: 2048,
        keep_bulk_q: 4096,
        keep_rim_q: 4096,
    };
    let mut f = Field::new(&g, fcfg);
    f.kick_velocity(6, 10_000);
    for &nb in &g.adj[6] {
        f.kick_velocity(nb, 5_000);
    }
    f.step(&g);
    f.step(&g);

    // 1. In a calm region (zero field gradient & zero velocity), splitting and merging back
    //    must preserve the discrete Hamiltonian with strictly zero drift (`ΔH == 0`).
    let d6 = relog_phi::experiments::exp_01_metric::bfs_dist(&g.adj, 6);
    let mut tested_calm = false;
    for u in 0..g.len() {
        if d6[u] >= 5 && d6[u] < usize::MAX {
            if let Some(&v) = g.adj[u]
                .iter()
                .find(|&&x| d6[x] >= 5 && g.common_neighbors(u, x).len() >= 3)
            {
                let h0 = f.total_energy(&g);
                if let Some(ev_s) = g.split_edge(u, v, 26) {
                    f.apply_topo_event(ev_s);
                    let h1 = f.total_energy(&g);
                    let w = g.len() - 1;
                    let ev_m = g.merge_edge(u, w, 26, None).expect("merge back calm split");
                    f.apply_topo_event(ev_m);
                    let h2 = f.total_energy(&g);
                    assert_eq!(h1, h0, "calm split changed Hamiltonian: {h0} -> {h1}");
                    assert_eq!(h2, h1, "calm merge changed Hamiltonian: {h1} -> {h2}");
                    tested_calm = true;
                    break;
                }
            }
        }
    }
    assert!(tested_calm, "failed to find calm edge for exact ΔH = 0 check");

    // 2. Measure and bound ΔH across excited local `split_edge` rewrites (midpoint interpolation
    //    adds `deg(w)` + new edges to shared neighbors, so `ΔH` is explicitly positive and finite;
    //    measuring it keeps topological work transparent rather than hidden).
    let h_before_exc = f.total_energy(&g);
    let nbrs: Vec<usize> = g.adj[6].iter().copied().take(4).collect();
    let mut excited_splits = 0usize;
    for nb in nbrs {
        if let Some(ev) = g.split_edge(6, nb, 26) {
            f.apply_topo_event(ev);
            excited_splits += 1;
        }
    }
    let h_after_exc = f.total_energy(&g);
    let dh_exc = h_after_exc - h_before_exc;
    println!(
        "[topo energy balance] calm dH=0; excited splits={excited_splits}: H {h_before_exc} -> {h_after_exc} (dH={dh_exc:+}, {:+.2}%)",
        dh_exc as f64 / h_before_exc.max(1) as f64 * 100.0
    );
    assert!(excited_splits >= 3);
    assert!(
        h_after_exc > 0 && h_after_exc < h_before_exc * 2,
        "excited splits caused unphysical Hamiltonian blowup: {h_before_exc} -> {h_after_exc}"
    );

    // 3. Calm-graph stability check for dimension-independent `extra <= 1` merge rule:
    //    a completely calm grown graph must remain intact (`>= 99%` nodes preserved).
    let mut g_calm = Graph::new(GraphConfig::flat_3d(), 42);
    g_calm.grow_to(1_500, 200);
    let n0 = g_calm.len();
    let deg2_0 = g_calm.deg_le_2_count();
    let mut f_calm = Field::new(&g_calm, FieldConfig::default());
    let rim = g_calm.rim_mask();
    f_calm.sponge = rim;
    let merge_only = TopoConfig {
        allow_split: false,
        allow_merge: true,
        split_th: 640,
        merge_th: 10,
        split_cap: 0,
        merge_cap: 64,
        max_deg: 26,
        max_nodes: 2_000,
    };
    let mut total_calm_merges = 0usize;
    for _ in 0..40 {
        total_calm_merges += f_calm.step_coupled(&mut g_calm, &merge_only, None).len();
    }
    println!(
        "[calm merge stability] nodes {n0} -> {} (merges={total_calm_merges})",
        g_calm.len()
    );
    assert!(
        g_calm.len() * 100 >= n0 * 99,
        "calm merge rule eroded background graph: {n0} -> {}",
        g_calm.len()
    );
    assert!(
        g_calm.deg_le_2_count() <= deg2_0,
        "calm merge created deg<=2 vertices: {} > {deg2_0}",
        g_calm.deg_le_2_count()
    );
}
