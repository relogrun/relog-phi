//! Experiment 07: Lightly Bound Skyrme (`m_π + V₄`), live-metric nuclear binding,
//! and box-free spontaneous vortex nucleation in calm and actively unfolding closed `S³`.
//!
//! All field evolution and simultaneous metric unfolding (`Split` with `preserve_diff2`) run
//! strictly inside `relog_dc::Fabric::step_regime` with zero spatial coordinates, zero
//! floating-point arithmetic in the engine, zero boxes, and zero nailed-down walls.

use relog_dc::{MarkKind, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R, TopoConfig,
    energy_components_fabric, potential_energy_fabric, project_s3, q_mul_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::rng::Rng;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_04_solitons::{closed_s3_tangent_coords, inspect_core};

/// Configuration for a light nucleus (`B = 1, 2, 3`) on a closed boundary-free 3-sphere `S³`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NucleusConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub field: FieldConfig,
    #[serde(default)]
    pub topo: TopoConfig,
    /// Target baryon charge `B ∈ {1, 2, 3}` (built from separated attractive nucleons).
    pub baryon_b: usize,
    pub nucleon_radius: f64,
    /// Optional center offset in the read-only placement frame (used for unbiased `B = 1` references).
    #[serde(default)]
    pub center_offset: [f64; 3],
    pub relax_ticks: usize,
    pub relax_keep_q: i32,
}

impl NucleusConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(4_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if !(1..=3).contains(&self.baryon_b) {
            return Err(format!("baryon_b must be 1..=3, got {}", self.baryon_b));
        }
        if !(1.5..=6.0).contains(&self.nucleon_radius) {
            return Err(format!("nucleon_radius out of range: {}", self.nucleon_radius));
        }
        self.graph.validate()?;
        self.field.validate()?;
        self.topo.validate()
    }
}

/// Quantitative report for a single relaxed light nucleus (`B = 1, 2, 3`).
#[derive(Clone, Copy, Debug)]
pub struct NucleusReport {
    pub baryon_target: usize,
    pub b_init: f64,
    pub b_final: f64,
    pub h_final: i64,
    pub ke_final: i64,
    pub e2_final: i64,
    pub e4_final: i64,
    pub e_pi_final: i64,
    pub e_v4_final: i64,
    pub core_nodes: usize,
    pub core_rms: f64,
    pub min_q0: f64,
    pub splits_total: usize,
}

/// Configuration for spontaneous vortex nucleation from random waves inside an actively
/// unfolding closed `S³` (`start_nodes -> grow_target`, zero pre-built box, zero walls).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrowingNucleationConfig {
    pub graph_seed: u32,
    pub wave_seed: u32,
    pub start_nodes: usize,
    pub grow_target: usize,
    pub graph: GraphConfig,
    pub field: FieldConfig,
    pub grow_ticks: usize,
    pub grow_keep_q: i32,
    pub settle_ticks: usize,
    pub smooth_passes: usize,
}

impl GrowingNucleationConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(500..=10_000).contains(&self.start_nodes) {
            return Err(format!("start_nodes out of range: {}", self.start_nodes));
        }
        if self.grow_target <= self.start_nodes || self.grow_target > 60_000 {
            return Err(format!("grow_target out of range: {}", self.grow_target));
        }
        self.graph.validate()?;
        self.field.validate()
    }
}

/// Quantitative report for spontaneous vortex nucleation inside an actively unfolding fabric.
#[derive(Clone, Copy, Debug)]
pub struct GrowingNucleationReport {
    pub nodes_start: usize,
    pub nodes_final: usize,
    pub core_count: usize,
    pub core_nodes: usize,
    pub min_q0: f64,
    pub baryon_b: f64,
    pub max_degree: usize,
}

/// Configuration for multi-vortex wave crystallization on a closed boundary-free 3-sphere `S³`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiVortexConfig {
    pub graph_seed: u32,
    pub wave_seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub field: FieldConfig,
    pub smooth_passes: usize,
    pub cool_ticks: usize,
    pub cool_keep_q: i32,
    pub evolve_ticks: usize,
}

impl MultiVortexConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(4_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.field.validate()
    }
}

/// Quantitative report for spontaneous multi-vortex wave crystallization.
#[derive(Clone, Copy, Debug)]
pub struct MultiVortexReport {
    pub core_count: usize,
    pub core_nodes: usize,
    pub deep_nodes: usize,
    pub min_q0: f64,
    pub h_final: i64,
    pub b_total: i64,
    pub charged_cores: usize,
}

fn hedgehog_iso(dx: f64, dy: f64, dz: f64, rad: f64, iso_axis: u8) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 3.8;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
    let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
    let th = theta * s * s * (3.0 - 2.0 * s);
    let q0 = (th.cos() * Q_R as f64).round() as i64;
    let st = th.sin() * Q_R as f64;
    let (mut nx, mut ny, mut nz) = (dx / r, dy / r, dz / r);
    match iso_axis {
        1 => {
            ny = -ny;
            nz = -nz;
        }
        2 => {
            nx = -nx;
            nz = -nz;
        }
        3 => {
            nx = -nx;
            ny = -ny;
        }
        _ => {}
    }
    project_s3(
        [
            q0,
            (st * nx).round() as i64,
            (st * ny).round() as i64,
            (st * nz).round() as i64,
        ],
        [Q_R, 0, 0, 0],
    )
}

/// Purely graph-intrinsic (coordinate-free) weighted RMS BFS radius of the nuclear core
/// (`q[0] < 0`) measured from the deepest core trace (`argmin q[0]`).
fn core_bfs_spread(space: &PhiSpace) -> f64 {
    let mut deepest: Option<(usize, i32)> = None;
    for m in &space.fabric.marks {
        if m.active
            && matches!(m.kind, MarkKind::Trace)
            && m.state.q[0] < 0
            && deepest.is_none_or(|(_, best)| m.state.q[0] < best)
        {
            deepest = Some((m.id, m.state.q[0]));
        }
    }
    let Some((center, _)) = deepest else {
        return 0.0;
    };
    let adj = space.build_adj();
    let d = crate::experiments::exp_01_metric::bfs_dist(&adj, center);
    let mut r2 = 0.0;
    let mut ws = 0.0;
    for m in &space.fabric.marks {
        if m.active && matches!(m.kind, MarkKind::Trace) && m.state.q[0] < 0 && d[m.id] != usize::MAX {
            let w = (-m.state.q[0] as f64) / Q_R as f64;
            let dist = d[m.id] as f64;
            r2 += dist * dist * w;
            ws += w;
        }
    }
    if ws <= 1e-9 {
        0.0
    } else {
        (r2 / ws).sqrt()
    }
}

/// Relax a light nucleus (`B = 1, 2, 3`) on an already unfolded closed `S³` `PhiSpace`,
/// strictly via `Fabric::step_regime` with optional live metric (`allow_split + preserve_diff2`).
pub fn run_nucleus_on(
    base: &PhiSpace,
    pos_in: &[[f64; 3]],
    cfg: &NucleusConfig,
) -> NucleusReport {
    let mut space = base.clone();
    let n = space.len();
    let rad = cfg.nucleon_radius;
    let [ox, oy, oz] = cfg.center_offset;
    let centers: Vec<([f64; 3], u8)> = match cfg.baryon_b {
        1 => vec![([ox, oy, oz], 0)],
        2 => vec![([ox - 2.4, oy, oz], 0), ([ox + 2.4, oy, oz], 3)],
        3 => {
            let d = (rad * 1.10).max(3.6);
            vec![
                ([ox + d, oy, oz], 0),
                ([ox - 0.5 * d, oy + 0.866 * d, oz], 3),
                ([ox - 0.5 * d, oy - 0.866 * d, oz], 2),
            ]
        }
        _ => vec![([ox, oy, oz], 0)],
    };

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let [x, y, z] = pos_in[u];
        let mut acc = [Q_R, 0, 0, 0];
        for &(c, iso) in &centers {
            acc = q_mul_s3(acc, hedgehog_iso(x - c[0], y - c[1], z - c[2], rad, iso));
        }
        space.fabric.marks[u].state = PhiState::with_q(acc, false);
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }

    let mut pos = pos_in.to_vec();
    let mut axes = vec![AXIS_E2, AXIS_E4, AXIS_DAMP];
    if cfg.field.pion_m_q != 0 || cfg.field.v4_q != 0 {
        axes.push(AXIS_V4);
    }
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 71,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    space
        .fabric
        .bind_scope(reg, (0..n).filter(|&u| space.is_trace(u)).collect());

    let mut relax_alg = PhiAlgebra::from_config(cfg.field);
    relax_alg.keep_bulk_q = cfg.relax_keep_q;
    let b_init = space.baryon_charge_diff3(&relax_alg) as f64;
    let mut splits_total = 0usize;
    if !cfg.topo.is_active() {
        let mut batch = GpuBatch::new();
        batch.step_n(&mut space.fabric, reg, &relax_alg, cfg.relax_ticks);
    } else {
        let settle_first = cfg.relax_ticks / 2;
        if settle_first > 0 {
            let mut batch = GpuBatch::new();
            batch.step_n(&mut space.fabric, reg, &relax_alg, settle_first);
        }
        for _ in settle_first..cfg.relax_ticks {
            let (evs, _) = space.step_coupled_events(reg, &relax_alg, &cfg.topo, None);
            splits_total += evs.len();
            if pos.len() < space.len() {
                pos.resize(space.len(), [0.0, 0.0, 0.0]);
            }
            for (u, v, med) in evs {
                pos[med] = [
                    0.5 * (pos[u][0] + pos[v][0]),
                    0.5 * (pos[u][1] + pos[v][1]),
                    0.5 * (pos[u][2] + pos[v][2]),
                ];
            }
        }
    }

    let (ke_final, e2_final, e4_final) =
        energy_components_fabric(&space.fabric, cfg.field.stiffness_q, cfg.field.skyrme_q);
    let (e_pi_final, e_v4_final) =
        potential_energy_fabric(&space.fabric, cfg.field.pion_m_q, cfg.field.v4_q);
    let (min_q0, core_nodes, _, _, _) = inspect_core(&space, &pos);
    let core_rms = core_bfs_spread(&space);
    let b_final = space.baryon_charge_diff3(&relax_alg) as f64;

    NucleusReport {
        baryon_target: cfg.baryon_b,
        b_init,
        b_final,
        h_final: ke_final + e2_final + e4_final + e_pi_final + e_v4_final,
        ke_final,
        e2_final,
        e4_final,
        e_pi_final,
        e_v4_final,
        core_nodes,
        core_rms,
        min_q0,
        splits_total,
    }
}

/// Prepare a reusable unfolded closed `S³` fabric (`space`, read-only tangent placement `pos`).
pub fn grow_calm_fabric(
    graph: GraphConfig,
    seed: u32,
    target_nodes: usize,
    max_ticks: usize,
) -> (PhiSpace, Vec<[f64; 3]>) {
    let mut base = PhiSpace::new(graph, seed);
    base.grow_to(target_nodes, max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    (base, pos)
}

/// Run a standalone light nucleus (`B = 1, 2, 3`) end-to-end.
pub fn run_nucleus(cfg: &NucleusConfig) -> NucleusReport {
    let (base, pos) = grow_calm_fabric(cfg.graph, cfg.seed, cfg.target_nodes, cfg.max_ticks);
    run_nucleus_on(&base, &pos, cfg)
}

/// Run spontaneous vortex nucleation from random `S³` waves INSIDE an actively unfolding
/// closed `S³` (`start_nodes -> grow_target`), using ONE unified regime (`Split` + field)
/// with zero pre-built box and zero nailed-down walls.
pub fn run_growing_wave_nucleation(cfg: &GrowingNucleationConfig) -> GrowingNucleationReport {
    let mut space = PhiSpace::new(cfg.graph, cfg.graph_seed);
    space.grow_to(cfg.start_nodes, 200);
    let nodes_start = space.active_trace_count();
    let adj0 = space.build_adj();

    let mut rng = Rng::new(cfg.wave_seed);
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let mut v = [0i64; 4];
        for c in &mut v {
            *c = (rng.next_u32() as i32 >> 15) as i64;
        }
        let q = project_s3(v, [Q_R, 0, 0, 0]);
        space.fabric.marks[u].state.q = q;
        space.fabric.marks[u].prev.q = q;
    }
    for _ in 0..cfg.smooth_passes {
        let prev: Vec<[i32; 4]> = (0..space.len())
            .map(|u| space.fabric.marks[u].state.q)
            .collect();
        for u in 0..space.len() {
            if !space.is_trace(u) {
                continue;
            }
            let mut acc = [
                prev[u][0] as i64 * 2,
                prev[u][1] as i64 * 2,
                prev[u][2] as i64 * 2,
                prev[u][3] as i64 * 2,
            ];
            for &nb in &adj0[u] {
                for c in 0..4 {
                    acc[c] += prev[nb][c] as i64;
                }
            }
            space.fabric.marks[u].state.q = project_s3(acc, prev[u]);
            space.fabric.marks[u].prev.q = space.fabric.marks[u].state.q;
        }
    }

    // Phase 1: Simultaneous closed-S³ unfolding (`Split`) + field dynamics inside ONE regime.
    let mut grow_axes = vec![AXIS_E2, AXIS_DAMP];
    if cfg.field.skyrme_q > 0 {
        grow_axes.push(AXIS_E4);
    }
    if cfg.field.pion_m_q != 0 || cfg.field.v4_q != 0 {
        grow_axes.push(AXIS_V4);
    }
    let split_cap_per_tick = ((cfg.grow_target.saturating_sub(nodes_start))
        / cfg.grow_ticks.max(1)
        + 48)
        .max(128);
    if let Some(spec) = space.fabric.regime_spec_mut(space.growth_reg) {
        spec.active_axes = grow_axes;
        spec.allow_split = true;
        spec.allow_merge = false;
        spec.hold_limit = 1;
        spec.preserve_diff2 = true;
        spec.split_min_common = 3;
        spec.max_degree = 44;
        spec.split_cap = split_cap_per_tick;
        spec.max_traces = cfg.grow_target;
    }
    let mut alg_grow = PhiAlgebra::from_config(cfg.field);
    alg_grow.keep_bulk_q = cfg.grow_keep_q;
    for _ in 0..cfg.grow_ticks {
        if let Some(spec) = space.fabric.regime_spec_mut(space.growth_reg) {
            let hi = rng.next_u32() as u64;
            let lo = rng.next_u32() as u64;
            spec.shuffle_seed = ((hi << 32) | lo).max(1);
        }
        space.step_with(cfg.grow_target, &alg_grow);
    }

    // Phase 2: Pause unfolding and run autonomous lossless verification.
    if let Some(spec) = space.fabric.regime_spec_mut(space.growth_reg) {
        spec.allow_split = false;
    }
    let alg_free = PhiAlgebra::from_config(cfg.field);
    let mut batch = GpuBatch::new();
    batch.step_n(&mut space.fabric, space.growth_reg, &alg_free, cfg.settle_ticks);

    let nodes_final = space.active_trace_count();
    let max_degree = space.max_degree();
    let adj_final = space.build_adj();
    let clusters = space.cluster_charges_diff3(&alg_free, &adj_final);
    let core_nodes: usize = clusters.iter().map(|&(cnt, _, _)| cnt).sum();
    let core_count = clusters
        .iter()
        .filter(|&&(cnt, _, mq)| cnt >= 8 && mq < -(Q_R / 2))
        .count();
    let min_q0_raw = space
        .fabric
        .marks
        .iter()
        .filter(|m| m.active && matches!(m.kind, MarkKind::Trace))
        .map(|m| m.state.q[0])
        .min()
        .unwrap_or(Q_R);
    let min_q0 = min_q0_raw as f64 / Q_R as f64;
    let baryon_b = space.baryon_charge_diff3(&alg_free) as f64;

    GrowingNucleationReport {
        nodes_start,
        nodes_final,
        core_count,
        core_nodes,
        min_q0,
        baryon_b,
        max_degree,
    }
}

/// Run spontaneous multi-vortex wave crystallization on a closed boundary-free 3-sphere `S³`.
pub fn run_multi_vortex_waves_on(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    adj: &[Vec<usize>],
    cfg: &MultiVortexConfig,
) -> MultiVortexReport {
    let mut space = base.clone();
    let n = space.len();
    let mut rng = Rng::new(cfg.wave_seed);
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let mut v = [0i64; 4];
        for c in &mut v {
            *c = (rng.next_u32() as i32 >> 15) as i64;
        }
        let q = project_s3(v, [Q_R, 0, 0, 0]);
        space.fabric.marks[u].state = PhiState::with_q(q, false);
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }
    for _ in 0..cfg.smooth_passes {
        let prev: Vec<[i32; 4]> = (0..n).map(|u| space.fabric.marks[u].state.q).collect();
        for u in 0..n {
            if !space.is_trace(u) {
                continue;
            }
            let mut acc = [
                prev[u][0] as i64 * 2,
                prev[u][1] as i64 * 2,
                prev[u][2] as i64 * 2,
                prev[u][3] as i64 * 2,
            ];
            for &nb in &adj[u] {
                for c in 0..4 {
                    acc[c] += prev[nb][c] as i64;
                }
            }
            space.fabric.marks[u].state.q = project_s3(acc, prev[u]);
            space.fabric.marks[u].prev.q = space.fabric.marks[u].state.q;
        }
    }

    let mut axes = vec![AXIS_E2, AXIS_DAMP];
    if cfg.field.skyrme_q > 0 {
        axes.push(AXIS_E4);
    }
    if cfg.field.pion_m_q != 0 || cfg.field.v4_q != 0 {
        axes.push(AXIS_V4);
    }
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 75,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    space
        .fabric
        .bind_scope(reg, (0..n).filter(|&u| space.is_trace(u)).collect());

    let mut cool_alg = PhiAlgebra::from_config(cfg.field);
    cool_alg.keep_bulk_q = cfg.cool_keep_q;
    let evolve_alg = PhiAlgebra::from_config(cfg.field);
    let mut batch = GpuBatch::new();
    batch.step_n(&mut space.fabric, reg, &cool_alg, cfg.cool_ticks);
    batch.step_n(&mut space.fabric, reg, &evolve_alg, cfg.evolve_ticks);

    let (min_q0, core_nodes, deep_nodes, core_count, _) = inspect_core(&space, pos);
    let b_total = space.baryon_charge_diff3(&evolve_alg);
    let cluster_qs = space.cluster_charges_diff3(&evolve_alg, adj);
    let charged_cores = cluster_qs.iter().filter(|&&(_, b, _)| b != 0).count();
    let (ke, e2, e4) =
        energy_components_fabric(&space.fabric, cfg.field.stiffness_q, cfg.field.skyrme_q);
    let (epi, ev4) = potential_energy_fabric(&space.fabric, cfg.field.pion_m_q, cfg.field.v4_q);
    MultiVortexReport {
        core_count,
        core_nodes,
        deep_nodes,
        min_q0,
        h_final: ke + e2 + e4 + epi + ev4,
        b_total,
        charged_cores,
    }
}
