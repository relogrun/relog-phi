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
        files.len() >= 4,
        "expected at least 4 preset configs, found {}",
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
