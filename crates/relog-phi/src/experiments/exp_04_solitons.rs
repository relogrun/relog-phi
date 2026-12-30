//! Experiment 04: Autonomous `S³` topological solitons, Derrick control, and Kibble–Zurek quench
//! directly on closed boundary-free `relog_dc::Fabric<PhiState>`.
//!
//! Uses `PhiSpace` (Experiment 01) with native 3-ary and 4-ary holds, `PhiAlgebra` (`diff1` = `E₂`,
//! `diff2` = `E₄` Skyrme stiffness, `diff3` = exact integer baryon charge `B ∈ ℤ`, Verlet inertia
//! from `relog-dc` retention `prev.q`), and optional field-driven `Split` feedback (`living`).

use std::collections::VecDeque;

use relog_dc::{HoldKind, MarkId, MarkKind, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R, TopoConfig,
    det4_i128, energy_components_fabric, potential_energy_fabric, project_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::rng::Rng;
use crate::core::space::{GraphConfig, PhiSpace};

/// Initial-condition and control mode for Experiment 04 (`"experiment": "solitons"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolitonMode {
    #[default]
    Soliton,
    Derrick,
    Trivial,
    Quench,
}

fn default_max_ticks() -> usize {
    200
}
fn default_soliton_radius() -> f64 {
    3.2
}
fn default_relax_ticks() -> usize {
    120
}
fn default_relax_keep_q() -> i32 {
    2400
}
fn default_evolve_ticks() -> usize {
    450
}
fn default_quench_seed() -> u32 {
    207
}
fn default_quench_smooth() -> usize {
    4
}

/// Configuration for Experiment 04 (`"experiment": "solitons"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolitonConfig {
    #[serde(default)]
    pub mode: SolitonMode,
    pub seed: u32,
    pub target_nodes: usize,
    #[serde(default = "default_max_ticks")]
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub field: FieldConfig,
    #[serde(default)]
    pub topo: TopoConfig,
    #[serde(default = "default_soliton_radius")]
    pub soliton_radius: f64,
    #[serde(default = "default_relax_ticks")]
    pub relax_ticks: usize,
    #[serde(default = "default_relax_keep_q")]
    pub relax_keep_q: i32,
    #[serde(default)]
    pub relax_skyrme_q: Option<i32>,
    #[serde(default = "default_evolve_ticks")]
    pub evolve_ticks: usize,
    #[serde(default = "default_quench_seed")]
    pub quench_seed: u32,
    #[serde(default = "default_quench_smooth")]
    pub quench_smooth: usize,
}

impl SolitonConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(500..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes must be 500..=60000, got {}", self.target_nodes));
        }
        if !(1..=10_000).contains(&self.max_ticks) {
            return Err(format!("max_ticks must be 1..=10000, got {}", self.max_ticks));
        }
        if !(1.0..=10.0).contains(&self.soliton_radius) {
            return Err(format!("soliton_radius must be 1.0..=10.0, got {}", self.soliton_radius));
        }
        if self.relax_ticks > 1_000 {
            return Err(format!("relax_ticks must be <= 1000, got {}", self.relax_ticks));
        }
        if !(1024..=4096).contains(&self.relax_keep_q) {
            return Err(format!("relax_keep_q must be 1024..=4096, got {}", self.relax_keep_q));
        }
        if let Some(rk4) = self.relax_skyrme_q
            && !(0..=32_000).contains(&rk4)
        {
            return Err(format!("relax_skyrme_q must be 0..=32000, got {rk4}"));
        }
        if !(10..=5_000).contains(&self.evolve_ticks) {
            return Err(format!("evolve_ticks must be 10..=5000, got {}", self.evolve_ticks));
        }
        if self.quench_smooth > 12 {
            return Err(format!("quench_smooth must be <= 12, got {}", self.quench_smooth));
        }
        self.graph.validate()?;
        self.field.validate()?;
        self.topo.validate()
    }
}

/// Read-only setup for Experiment 04 (keeps tangent placement coordinates strictly outside the engine).
#[derive(Clone, Debug)]
pub struct SolitonSetup {
    pub pos: Vec<[f64; 3]>,
    pub initial_nodes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SolitonSample {
    pub tick: usize,
    pub baryon_b: f64,
    pub min_q0: f64,
    pub core_nodes: usize,
    pub deep_nodes: usize,
    pub ke: i64,
    pub e2: i64,
    pub e4: i64,
    pub e_pot: i64,
    pub nodes: usize,
}

#[derive(Clone, Debug)]
pub struct SolitonReport {
    pub mode: SolitonMode,
    pub initial_nodes: usize,
    pub final_nodes: usize,
    pub splits_total: usize,
    pub merges_total: usize,
    pub b_init: f64,
    pub b_final: f64,
    pub min_q0_init: f64,
    pub min_q0_final: f64,
    pub core_nodes_init: usize,
    pub core_nodes_final: usize,
    pub deep_nodes_final: usize,
    pub core_count_final: usize,
    pub ke_final: i64,
    pub e2_final: i64,
    pub e4_final: i64,
    pub h_final: i64,
    pub virial_ratio: f64,
    pub late_energy_drift_pct: f64,
    pub timeline: Vec<SolitonSample>,
}

/// Update read-only `SolitonSetup::pos` when `step_coupled_events` inserts new traces.
pub fn apply_split_positions(setup: &mut SolitonSetup, splits: &[(MarkId, MarkId, MarkId)]) {
    for &(u, v, w) in splits {
        let p = [
            0.5 * (setup.pos[u][0] + setup.pos[v][0]),
            0.5 * (setup.pos[u][1] + setup.pos[v][1]),
            0.5 * (setup.pos[u][2] + setup.pos[v][2]),
        ];
        if setup.pos.len() <= w {
            setup.pos.resize(w + 1, [0.0, 0.0, 0.0]);
        }
        setup.pos[w] = p;
    }
}

/// Build read-only tangent-space 3D placement coordinates `(dx, dy, dz)` in hop units around
/// `center_q ∈ S³` for a closed `S³` fabric, with exact positive `det4` orientation.
/// Strictly read-only for `t = 0` ansatz placement (NEVER read by `PhiSpace` or `PhiAlgebra`).
pub fn closed_s3_tangent_coords(space: &PhiSpace, center_q: [f64; 4]) -> Vec<[f64; 3]> {
    let n = space.len();
    let qs = space.unfold_q();
    let inv_qr = 1.0 / (Q_R as f64);

    let mut edge_len_sum = 0.0f64;
    let mut edge_cnt = 0usize;
    for h in &space.fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            if u < qs.len() && v < qs.len() {
                let mut d2 = 0.0f64;
                for c in 0..4 {
                    let d = (qs[u][c] - qs[v][c]) as f64 * inv_qr;
                    d2 += d * d;
                }
                edge_len_sum += d2.sqrt();
                edge_cnt += 1;
            }
        }
    }
    let r_scale = 1.0 / (edge_len_sum / edge_cnt.max(1) as f64).max(1e-6);

    let mut basis = [[0.0f64; 4]; 3];
    let mut k_b = 0usize;
    for ax in 0..4 {
        if k_b == 3 {
            break;
        }
        let mut v = [0.0f64; 4];
        v[ax] = 1.0;
        let d0: f64 = (0..4).map(|c| v[c] * center_q[c]).sum();
        for c in 0..4 {
            v[c] -= d0 * center_q[c];
        }
        for prev in basis.iter().take(k_b) {
            let dp: f64 = (0..4).map(|c| v[c] * prev[c]).sum();
            for c in 0..4 {
                v[c] -= dp * prev[c];
            }
        }
        let norm = (0..4).map(|c| v[c] * v[c]).sum::<f64>().sqrt();
        if norm > 0.1 {
            for vc in &mut v {
                *vc /= norm;
            }
            basis[k_b] = v;
            k_b += 1;
        }
    }
    let to_i64 = |a: [f64; 4]| a.map(|x| (x * 1e4) as i64);
    if det4_i128(to_i64(center_q), to_i64(basis[0]), to_i64(basis[1]), to_i64(basis[2])) < 0 {
        for bc in &mut basis[2] {
            *bc = -*bc;
        }
    }

    let mut pos = vec![[0.0f64; 3]; n];
    for (u, pu) in pos.iter_mut().enumerate() {
        if !space.is_trace(u) || u >= qs.len() {
            continue;
        }
        let qu = qs[u].map(|x| x as f64 * inv_qr);
        let dot = (0..4).map(|c| qu[c] * center_q[c]).sum::<f64>().clamp(-1.0, 1.0);
        let r = dot.acos() * r_scale;
        let mut t = [0.0f64; 3];
        for ax in 0..3 {
            t[ax] = (0..4).map(|c| qu[c] * basis[ax][c]).sum();
        }
        let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        if tl > 1e-12 {
            *pu = [t[0] / tl * r, t[1] / tl * r, t[2] / tl * r];
        }
    }
    pos
}

/// Prepare initial `S³` profile and install the `relog-dc` soliton regime inside `space.fabric`.
/// Returns `(regime_id, SolitonSetup)`.
pub fn prepare(space: &mut PhiSpace, cfg: &SolitonConfig) -> (MarkId, SolitonSetup) {
    let n = space.len();
    let adj = space.build_adj();
    let need_e4 = cfg.field.skyrme_q > 0 || cfg.relax_skyrme_q.unwrap_or(0) > 0;

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        space.fabric.marks[u].state = PhiState::rest();
        space.fabric.marks[u].prev = PhiState::rest();
    }

    let pos = closed_s3_tangent_coords(space, [1.0, 0.0, 0.0, 0.0]);

    match cfg.mode {
        SolitonMode::Quench => {
            let mut rng = Rng::new(cfg.quench_seed);
            for m in space.fabric.marks.iter_mut().take(n) {
                let raw = [
                    (rng.next_u32() as i32 >> 16) as i64,
                    (rng.next_u32() as i32 >> 16) as i64,
                    (rng.next_u32() as i32 >> 16) as i64,
                    (rng.next_u32() as i32 >> 16) as i64,
                ];
                m.state.q = project_s3(raw, [Q_R, 0, 0, 0]);
            }
            for _ in 0..cfg.quench_smooth {
                let prev_q: Vec<[i32; 4]> = (0..n).map(|u| space.fabric.marks[u].state.q).collect();
                for u in 0..n {
                    let mut s = [
                        prev_q[u][0] as i64,
                        prev_q[u][1] as i64,
                        prev_q[u][2] as i64,
                        prev_q[u][3] as i64,
                    ];
                    for &nb in &adj[u] {
                        s[0] += prev_q[nb][0] as i64;
                        s[1] += prev_q[nb][1] as i64;
                        s[2] += prev_q[nb][2] as i64;
                        s[3] += prev_q[nb][3] as i64;
                    }
                    space.fabric.marks[u].state.q = project_s3(s, prev_q[u]);
                }
            }
        }
        SolitonMode::Soliton | SolitonMode::Derrick | SolitonMode::Trivial => {
            let trivial_b0 = cfg.mode == SolitonMode::Trivial;
            let rad = cfg.soliton_radius;
            for u in 0..n {
                if !space.is_trace(u) {
                    continue;
                }
                let [x, y, z] = pos[u];
                let r = (x * x + y * y + z * z).sqrt();
                let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
                let s = (1.0 - r / (rad * 2.5)).clamp(0.0, 1.0);
                let th = if r < rad * 2.5 {
                    theta * s * s * (3.0 - 2.0 * s)
                } else {
                    0.0
                };
                let q0 = (th.cos() * Q_R as f64).round() as i64;
                let st = th.sin() * Q_R as f64;
                let q_raw = if trivial_b0 {
                    [q0, st.round() as i64, 0, 0]
                } else if r > 1e-6 {
                    [
                        q0,
                        (st * x / r).round() as i64,
                        (st * y / r).round() as i64,
                        (st * z / r).round() as i64,
                    ]
                } else {
                    [-Q_R as i64, 0, 0, 0]
                };
                space.fabric.marks[u].state.q = project_s3(q_raw, [Q_R, 0, 0, 0]);
            }
        }
    }

    for m in space.fabric.marks.iter_mut().take(n) {
        m.prev = m.state;
    }

    let mut axes = vec![AXIS_E2, AXIS_DAMP];
    if need_e4 {
        axes.push(AXIS_E4);
    }
    if cfg.field.pion_m_q != 0 || cfg.field.v4_q != 0 {
        axes.push(AXIS_V4);
    }
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 4,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());

    let setup = SolitonSetup {
        pos,
        initial_nodes: n,
    };
    (reg, setup)
}

/// Core summary statistics `(min_q0_norm, neg_count, deep_count, core_components, weighted_center)`.
pub fn inspect_core(space: &PhiSpace, pos: &[[f64; 3]]) -> (f64, usize, usize, usize, [f64; 3]) {
    let adj = space.build_adj();
    let n = space.fabric.marks.len();
    let mut min_q0 = Q_R;
    let mut neg_cnt = 0usize;
    let mut deep_cnt = 0usize;
    let (mut sx, mut sy, mut sz, mut wsum) = (0.0, 0.0, 0.0, 0.0);
    for m in &space.fabric.marks {
        if !m.active || !matches!(m.kind, MarkKind::Trace) || m.id >= pos.len() {
            continue;
        }
        let q0 = m.state.q[0];
        if q0 < min_q0 {
            min_q0 = q0;
        }
        if q0 < 0 {
            neg_cnt += 1;
            let w0 = (-q0 as f64) / (Q_R as f64);
            let w = w0 * w0 * w0;
            sx += pos[m.id][0] * w;
            sy += pos[m.id][1] * w;
            sz += pos[m.id][2] * w;
            wsum += w;
        }
        if q0 < -Q_R / 2 {
            deep_cnt += 1;
        }
    }
    let center = if wsum > 1e-6 {
        [sx / wsum, sy / wsum, sz / wsum]
    } else {
        [0.0, 0.0, 0.0]
    };

    let mut vis = vec![false; n];
    let mut cores = 0usize;
    for m in &space.fabric.marks {
        if !m.active || !matches!(m.kind, MarkKind::Trace) || vis[m.id] || m.state.q[0] >= -Q_R / 2
        {
            continue;
        }
        cores += 1;
        let mut dq = VecDeque::new();
        vis[m.id] = true;
        dq.push_back(m.id);
        while let Some(cur) = dq.pop_front() {
            for &nb in &adj[cur] {
                if !vis[nb]
                    && space.fabric.marks[nb].active
                    && space.fabric.marks[nb].state.q[0] < -Q_R / 2
                {
                    vis[nb] = true;
                    dq.push_back(nb);
                }
            }
        }
    }
    (min_q0 as f64 / Q_R as f64, neg_cnt, deep_cnt, cores, center)
}

/// Run Experiment 04 end-to-end directly on `relog_dc::Fabric<PhiState>`.
pub fn run(cfg: &SolitonConfig) -> (PhiSpace, MarkId, SolitonSetup, SolitonReport) {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (reg, mut setup) = prepare(&mut space, cfg);

    // Phase 1: optional pre-evolution relaxation / quench cooling (strictly fixed topology).
    let mut gpu_batch = GpuBatch::new();
    if cfg.relax_ticks > 0 {
        let mut relax_alg = PhiAlgebra::from_config(cfg.field);
        relax_alg.keep_bulk_q = cfg.relax_keep_q;
        if let Some(rk4) = cfg.relax_skyrme_q {
            relax_alg.skyrme_q = rk4;
        }
        gpu_batch.step_n(&mut space.fabric, reg, &relax_alg, cfg.relax_ticks);
        if cfg.mode != SolitonMode::Quench {
            for m in &mut space.fabric.marks {
                m.prev.q = m.state.q;
            }
        }
    }

    if cfg.field.skyrme_q == 0
        && let MarkKind::Regime(spec) = &mut space.fabric.marks[reg].kind
    {
        spec.active_axes.retain(|&ax| ax != AXIS_E4);
    }
    let evolve_alg = PhiAlgebra::from_config(cfg.field);

    let sample_at = |tick: usize, sp: &PhiSpace, s: &SolitonSetup| -> SolitonSample {
        let (min_q0, core_nodes, deep_nodes, _cores, _ctr) = inspect_core(sp, &s.pos);
        let b = sp.baryon_charge_diff3(&evolve_alg) as f64;
        let (ke, e2, e4) =
            energy_components_fabric(&sp.fabric, cfg.field.stiffness_q, cfg.field.skyrme_q);
        let (e_pi, e_v4) =
            potential_energy_fabric(&sp.fabric, cfg.field.pion_m_q, cfg.field.v4_q);
        SolitonSample {
            tick,
            baryon_b: b,
            min_q0,
            core_nodes,
            deep_nodes,
            ke,
            e2,
            e4,
            e_pot: e_pi + e_v4,
            nodes: sp.active_trace_count(),
        }
    };

    let s0 = sample_at(0, &space, &setup);
    let mut timeline = vec![s0];
    let sample_stride = (cfg.evolve_ticks / 10).max(1);
    let mut splits_total = 0usize;
    let mut merges_total = 0usize;

    // Phase 2: autonomous evolution with ZERO external drive (`Fabric::step_regime` + optional `Split`).
    if cfg.topo.is_active() {
        for t in 1..=cfg.evolve_ticks {
            let (splits, merges) = space.step_coupled_events(reg, &evolve_alg, &cfg.topo, None);
            splits_total += splits.len();
            merges_total += merges;
            if !splits.is_empty() {
                apply_split_positions(&mut setup, &splits);
            }
            if t % sample_stride == 0 || t == cfg.evolve_ticks {
                timeline.push(sample_at(t, &space, &setup));
            }
        }
    } else {
        let mut t = 0usize;
        while t < cfg.evolve_ticks {
            let next_sample = (((t / sample_stride) + 1) * sample_stride).min(cfg.evolve_ticks);
            let chunk = next_sample - t;
            gpu_batch.step_n(&mut space.fabric, reg, &evolve_alg, chunk);
            t = next_sample;
            timeline.push(sample_at(t, &space, &setup));
        }
    }

    let s_end = *timeline.last().unwrap();
    let (_min_q0, _neg, _deep, core_count_final, _ctr) = inspect_core(&space, &setup.pos);
    let h_final = s_end.ke + s_end.e2 + s_end.e4 + s_end.e_pot;
    let virial_ratio = if s_end.e4 > 0 {
        s_end.e2 as f64 / s_end.e4 as f64
    } else {
        0.0
    };

    let half_idx = timeline.len() / 2;
    let h_mid = {
        let sm = timeline[half_idx];
        (sm.ke + sm.e2 + sm.e4 + sm.e_pot).max(1) as f64
    };
    let late_energy_drift_pct = ((h_final as f64 - h_mid).abs() / h_mid) * 100.0;

    let report = SolitonReport {
        mode: cfg.mode,
        initial_nodes: setup.initial_nodes,
        final_nodes: space.active_trace_count(),
        splits_total,
        merges_total,
        b_init: s0.baryon_b,
        b_final: s_end.baryon_b,
        min_q0_init: s0.min_q0,
        min_q0_final: s_end.min_q0,
        core_nodes_init: s0.core_nodes,
        core_nodes_final: s_end.core_nodes,
        deep_nodes_final: s_end.deep_nodes,
        core_count_final,
        ke_final: s_end.ke,
        e2_final: s_end.e2,
        e4_final: s_end.e4,
        h_final,
        virial_ratio,
        late_energy_drift_pct,
        timeline,
    };

    (space, reg, setup, report)
}
