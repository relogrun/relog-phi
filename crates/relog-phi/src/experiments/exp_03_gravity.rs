//! Experiment 03: Living metric feedback, Shapiro delay, and wavefront lensing on `relog-dc`.
//!
//! Runs the grown 3D `PhiSpace` from Experiment 01 and `PhiAlgebra` from Experiment 02
//! directly on `relog_dc::Fabric<PhiState>`, now with local field-driven `Split` / `Merge`
//! feedback enabled. Orthogonal `S³` channels keep the measurement clean:
//! - Channel `q2`: localized harmonic energy lump at the center (the test mass).
//! - Channel `q1`: weak planar probe wave launched across the fabric.

use std::collections::{BTreeMap, VecDeque};

use relog_dc::{MarkId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, FieldConfig, PhiAlgebra, PhiState, Q_R, TopoConfig, int_sin_q,
    kick_channel_velocity,
};
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_01_metric::bfs_dist;
use crate::experiments::exp_02_waves::MIN_BIN_NODES;

fn default_max_ticks() -> usize {
    600
}
fn default_mass_radius() -> usize {
    2
}
fn default_mass_amp() -> i32 {
    50_000
}
fn default_mass_period() -> usize {
    20
}
fn default_warmup_ticks() -> usize {
    96
}
fn default_probe_ticks() -> usize {
    56
}
fn default_probe_amp() -> i32 {
    350
}
fn default_source_dist() -> usize {
    5
}
fn default_screen_dist() -> usize {
    5
}
fn default_cool_ticks() -> usize {
    0
}

/// Configuration for Experiment 03 (`"experiment": "gravity"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GravityConfig {
    pub seed: u32,
    pub target_nodes: usize,
    #[serde(default = "default_max_ticks")]
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub field: FieldConfig,
    #[serde(default)]
    pub topo: TopoConfig,
    #[serde(default = "default_mass_radius")]
    pub mass_radius: usize,
    #[serde(default = "default_mass_amp")]
    pub mass_amp: i32,
    #[serde(default = "default_mass_period")]
    pub mass_period: usize,
    #[serde(default = "default_warmup_ticks")]
    pub warmup_ticks: usize,
    #[serde(default = "default_probe_ticks")]
    pub probe_ticks: usize,
    #[serde(default = "default_probe_amp")]
    pub probe_amp: i32,
    #[serde(default = "default_source_dist")]
    pub source_dist: usize,
    #[serde(default = "default_screen_dist")]
    pub screen_dist: usize,
    #[serde(default = "default_cool_ticks")]
    pub cool_ticks: usize,
}

impl GravityConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(500..=80_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes must be 500..=80000, got {}", self.target_nodes));
        }
        if !(1..=10_000).contains(&self.max_ticks) {
            return Err(format!("max_ticks must be 1..=10000, got {}", self.max_ticks));
        }
        if !(1..=6).contains(&self.mass_radius) {
            return Err(format!("mass_radius must be 1..=6, got {}", self.mass_radius));
        }
        if !(0..=60_000).contains(&self.mass_amp) {
            return Err(format!("mass_amp must be 0..=60000, got {}", self.mass_amp));
        }
        if !(4..=120).contains(&self.mass_period) {
            return Err(format!("mass_period must be 4..=120, got {}", self.mass_period));
        }
        if !(8..=500).contains(&self.warmup_ticks) {
            return Err(format!("warmup_ticks must be 8..=500, got {}", self.warmup_ticks));
        }
        if !(16..=400).contains(&self.probe_ticks) {
            return Err(format!("probe_ticks must be 16..=400, got {}", self.probe_ticks));
        }
        if !(100..=32_000).contains(&self.probe_amp) {
            return Err(format!("probe_amp must be 100..=32000, got {}", self.probe_amp));
        }
        if !(2..=30).contains(&self.source_dist) {
            return Err(format!("source_dist must be 2..=30, got {}", self.source_dist));
        }
        if !(2..=30).contains(&self.screen_dist) {
            return Err(format!("screen_dist must be 2..=30, got {}", self.screen_dist));
        }
        if self.cool_ticks > 400 {
            return Err(format!("cool_ticks must be <= 400, got {}", self.cool_ticks));
        }
        self.graph.validate()?;
        self.field.validate()?;
        self.topo.validate()
    }
}

/// Pure-topology geometry for Experiment 03 (trace indices remain stable under `Fabric` merges).
#[derive(Clone, Debug)]
pub struct GravitySetup {
    pub center: usize,
    pub mass_nodes: Vec<usize>,
    pub mass_targets: Vec<i32>,
    pub sources: Vec<usize>,
    pub screen_nodes: Vec<usize>,
    pub screen_b: Vec<i32>,
    /// Protected mask (mass core, sources, screen) shielded from `Merge` collapse.
    pub protected: Vec<bool>,
    pub initial_nodes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ImpactBin {
    pub impact_b: i32,
    pub count: usize,
    pub t_on: f64,
    pub t_off: f64,
    pub delta_t: f64,
    pub delta_t_norm: f64,
    pub amp_ratio: f64,
    pub hop_on: f64,
    pub hop_off: f64,
}

#[derive(Clone, Debug)]
pub struct GravityReport {
    pub initial_nodes: usize,
    pub peak_nodes: usize,
    pub final_nodes: usize,
    pub splits_total: usize,
    pub merges_total: usize,
    pub center_delay_dt: f64,
    pub outer_delay_dt: f64,
    pub lensing_bend_dt: f64,
    pub center_delay_norm_dt: f64,
    pub lensing_bend_norm_dt: f64,
    pub center_hop_stretch: f64,
    pub outer_hop_stretch: f64,
    pub impact_bins: Vec<ImpactBin>,
}

fn multi_bfs_dist(adj: &[Vec<usize>], seeds: &[usize]) -> Vec<usize> {
    let mut dist = vec![usize::MAX; adj.len()];
    let mut q = VecDeque::new();
    for &s in seeds {
        if s < adj.len() && dist[s] == usize::MAX {
            dist[s] = 0;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in &adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = nd;
                q.push_back(v);
            }
        }
    }
    dist
}

/// Prepare mass core, planar emitter, detector screen, and install the `relog-dc`
/// gravity regime inside `space.fabric`. Returns `(regime_id, GravitySetup)`.
pub fn prepare(space: &mut PhiSpace, cfg: &GravityConfig) -> (MarkId, GravitySetup) {
    let n = space.len();
    let adj = space.build_adj();

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        space.fabric.marks[u].state.q = [Q_R, 0, 0, 0];
        space.fabric.marks[u].state.pinned = false;
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }

    let deep = (0..n).find(|&u| space.is_trace(u)).unwrap_or(0);
    let d_deep = bfs_dist(&adj, deep);
    let p0 = (0..n)
        .filter(|&u| d_deep[u] < usize::MAX)
        .max_by_key(|&u| d_deep[u])
        .unwrap_or(0);
    let d0 = bfs_dist(&adj, p0);
    let p1 = (0..n)
        .filter(|&u| d0[u] < usize::MAX)
        .max_by_key(|&u| d0[u])
        .unwrap_or(0);
    let d1 = bfs_dist(&adj, p1);
    let p2 = (0..n)
        .filter(|&u| d1[u] < usize::MAX)
        .max_by_key(|&u| d1[u])
        .unwrap_or(0);
    let d2 = bfs_dist(&adj, p2);

    let center = (0..n)
        .filter(|&u| {
            space.is_trace(u)
                && d1[u] < usize::MAX
                && d2[u] < usize::MAX
                && d1[u].abs_diff(d2[u]) <= 1
        })
        .max_by_key(|&u| adj[u].len())
        .unwrap_or(deep);
    let d_ctr = bfs_dist(&adj, center);

    let offset = d1[center] as isize - d2[center] as isize;
    let is_left: Vec<bool> = (0..n)
        .map(|u| (d1[u] as isize - d2[u] as isize) < offset)
        .collect();
    let mut is_mid = vec![false; n];
    let mut mid_nodes = Vec::new();
    for u in 0..n {
        if !is_left[u] && adj[u].iter().any(|&v| is_left[v]) {
            is_mid[u] = true;
            mid_nodes.push(u);
        }
    }
    let d_mid = multi_bfs_dist(&adj, &mid_nodes);

    let mut mass_nodes = Vec::new();
    let mut mass_targets = Vec::new();
    let denom = (cfg.mass_radius + 1) as i64;
    for (u, &r) in d_ctr.iter().enumerate().take(n) {
        if r <= cfg.mass_radius {
            let num = (cfg.mass_radius + 1 - r) as i64;
            let amp = ((cfg.mass_amp as i64 * num) / denom) as i32;
            mass_nodes.push(u);
            mass_targets.push(amp);
        }
    }

    let sources: Vec<usize> = (0..n)
        .filter(|&u| is_left[u] && d_mid[u] == cfg.source_dist)
        .collect();
    let screen_nodes: Vec<usize> = (0..n)
        .filter(|&u| !is_left[u] && !is_mid[u] && d_mid[u] == cfg.screen_dist)
        .collect();

    let min_dc = screen_nodes.iter().map(|&u| d_ctr[u]).min().unwrap_or(0);
    let screen_b: Vec<i32> = screen_nodes
        .iter()
        .map(|&u| (d_ctr[u].saturating_sub(min_dc)) as i32)
        .collect();

    let mut protected = vec![false; n];
    for &u in &mass_nodes {
        protected[u] = true;
    }
    for &u in &sources {
        protected[u] = true;
    }
    for &u in &screen_nodes {
        protected[u] = true;
    }

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 3,
            active_axes: vec![AXIS_E2, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());

    let setup = GravitySetup {
        center,
        mass_nodes,
        mass_targets,
        sources,
        screen_nodes,
        screen_b,
        protected,
        initial_nodes: n,
    };
    (reg, setup)
}

/// Drive one tick of the soft `q2` potential core on `mass_nodes` purely via retention (`prev.q`).
pub fn drive_mass_core(space: &mut PhiSpace, setup: &GravitySetup, cfg: &GravityConfig, tick: usize) {
    if cfg.mass_amp == 0 {
        return;
    }
    let ramp = cfg.mass_period.max(1);
    for (&u, &base_amp) in setup.mass_nodes.iter().zip(setup.mass_targets.iter()) {
        if u < space.fabric.marks.len() && space.fabric.marks[u].active {
            let target = if tick + 1 < ramp {
                ((base_amp as i64 * (tick + 1) as i64) / ramp as i64) as i32
            } else {
                base_amp
            };
            let q2 = space.fabric.marks[u].state.q[2];
            let v2 = q2 - space.fabric.marks[u].prev.q[2];
            let kick = (target - q2) / 6 - v2 / 4;
            kick_channel_velocity(&mut space.fabric, u, 2, kick);
        }
    }
}

/// Drive one tick of the 8-tick half-sine planar probe pulse in channel `q1` (`pt = 0..8`).
pub fn drive_probe_pulse(space: &mut PhiSpace, setup: &GravitySetup, cfg: &GravityConfig, pt: usize) {
    if pt >= 8 {
        return;
    }
    let kick = int_sin_q(pt + 1, 18, cfg.probe_amp);
    for &u in &setup.sources {
        kick_channel_velocity(&mut space.fabric, u, 1, kick);
    }
}

struct RunTrace {
    space: PhiSpace,
    reg: MarkId,
    setup: GravitySetup,
    traces: Vec<Vec<i32>>,
    peak_a: Vec<i32>,
    hop_dist: Vec<f64>,
    peak_nodes: usize,
    splits_total: usize,
    merges_total: usize,
}

fn leading_edge_time(trace: &[i32], thr: f64) -> f64 {
    if thr <= 0.0 || trace.is_empty() {
        return 0.0;
    }
    for pt in 1..trace.len() {
        let curr = trace[pt] as f64;
        if curr >= thr {
            let prev = trace[pt - 1] as f64;
            let frac = if curr > prev {
                (thr - prev) / (curr - prev)
            } else {
                0.0
            };
            return (pt as f64) + frac;
        }
    }
    0.0
}

fn run_single(
    mut space: PhiSpace,
    reg: MarkId,
    setup: GravitySetup,
    cfg: &GravityConfig,
    alg: &PhiAlgebra,
    topo: &TopoConfig,
) -> RunTrace {
    let mut splits_total = 0usize;
    let mut merges_total = 0usize;
    let mut peak_nodes = space.active_trace_count();

    for t in 0..cfg.warmup_ticks {
        drive_mass_core(&mut space, &setup, cfg, t);
        let (sp, mg) = space.step_coupled(reg, alg, topo, Some(&setup.protected));
        splits_total += sp;
        merges_total += mg;
        peak_nodes = peak_nodes.max(space.active_trace_count());
    }

    let adj_live = space.build_adj();
    let d_src_live = multi_bfs_dist(&adj_live, &setup.sources);
    let hop_dist: Vec<f64> = setup
        .screen_nodes
        .iter()
        .map(|&u| {
            if u < d_src_live.len() && d_src_live[u] < usize::MAX {
                d_src_live[u] as f64
            } else {
                0.0
            }
        })
        .collect();

    let s_len = setup.screen_nodes.len();
    let mut peak_a = vec![0i32; s_len];
    let mut traces = vec![Vec::with_capacity(cfg.probe_ticks); s_len];

    for pt in 0..cfg.probe_ticks {
        drive_probe_pulse(&mut space, &setup, cfg, pt);
        drive_mass_core(&mut space, &setup, cfg, cfg.warmup_ticks + pt);
        let (sp, mg) = space.step_coupled(reg, alg, topo, Some(&setup.protected));
        splits_total += sp;
        merges_total += mg;
        peak_nodes = peak_nodes.max(space.active_trace_count());

        for (idx, &u) in setup.screen_nodes.iter().enumerate() {
            let a = space.fabric.marks[u].state.q[1];
            traces[idx].push(a);
            if a > peak_a[idx] {
                peak_a[idx] = a;
            }
        }
    }

    for _ in 0..cfg.cool_ticks {
        let (sp, mg) = space.step_coupled(reg, alg, topo, Some(&setup.protected));
        splits_total += sp;
        merges_total += mg;
        peak_nodes = peak_nodes.max(space.active_trace_count());
    }

    RunTrace {
        space,
        reg,
        setup,
        traces,
        peak_a,
        hop_dist,
        peak_nodes,
        splits_total,
        merges_total,
    }
}

/// Run Experiment 03 end-to-end directly on `relog_dc::Fabric<PhiState>`.
pub fn run(cfg: &GravityConfig) -> (PhiSpace, MarkId, GravitySetup, GravityReport) {
    let mut s_base = PhiSpace::new(cfg.graph, cfg.seed);
    s_base.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (reg, setup_base) = prepare(&mut s_base, cfg);
    let alg = PhiAlgebra::from_config(cfg.field);

    let ctrl_topo = TopoConfig {
        allow_split: false,
        allow_merge: false,
        ..cfg.topo
    };
    let ctrl = run_single(
        s_base.clone(),
        reg,
        setup_base.clone(),
        cfg,
        &alg,
        &ctrl_topo,
    );

    let active = if cfg.topo.is_active() {
        run_single(s_base, reg, setup_base, cfg, &alg, &cfg.topo)
    } else {
        RunTrace {
            space: ctrl.space.clone(),
            reg: ctrl.reg,
            setup: ctrl.setup.clone(),
            traces: ctrl.traces.clone(),
            peak_a: ctrl.peak_a.clone(),
            hop_dist: ctrl.hop_dist.clone(),
            peak_nodes: ctrl.peak_nodes,
            splits_total: 0,
            merges_total: 0,
        }
    };

    #[derive(Default)]
    struct BinAcc {
        t_on: f64,
        t_off: f64,
        dt_nrm: f64,
        amp_ratio: f64,
        hop_on: f64,
        hop_off: f64,
        count: usize,
    }
    let mut bins: BTreeMap<i32, BinAcc> = BTreeMap::new();
    for idx in 0..active.setup.screen_b.len() {
        let pk_off = ctrl.peak_a[idx] as f64;
        let pk_on = active.peak_a[idx] as f64;
        if pk_off < 10.0 || pk_on < 10.0 {
            continue;
        }
        let thr_ref = 0.25 * pk_off;
        let t_off = leading_edge_time(&ctrl.traces[idx], thr_ref);
        let t_on_ref = leading_edge_time(&active.traces[idx], thr_ref);
        let t_on_norm = leading_edge_time(&active.traces[idx], 0.25 * pk_on);
        if t_off <= 0.0 || t_on_ref <= 0.0 || t_on_norm <= 0.0 {
            continue;
        }
        let b = active.setup.screen_b[idx];
        let e = bins.entry(b).or_default();
        e.t_on += t_on_ref;
        e.t_off += t_off;
        e.dt_nrm += t_on_norm - t_off;
        e.amp_ratio += pk_on / pk_off;
        e.hop_on += active.hop_dist[idx];
        e.hop_off += ctrl.hop_dist[idx];
        e.count += 1;
    }

    let impact_bins: Vec<ImpactBin> = bins
        .into_iter()
        .filter(|(_, a)| a.count >= MIN_BIN_NODES)
        .map(|(b, a)| {
            let cf = a.count as f64;
            let t_on = a.t_on / cf;
            let t_off = a.t_off / cf;
            ImpactBin {
                impact_b: b,
                count: a.count,
                t_on,
                t_off,
                delta_t: t_on - t_off,
                delta_t_norm: a.dt_nrm / cf,
                amp_ratio: a.amp_ratio / cf,
                hop_on: a.hop_on / cf,
                hop_off: a.hop_off / cf,
            }
        })
        .collect();

    let (center_delay_dt, center_delay_norm_dt, center_hop_stretch) =
        if let Some(first) = impact_bins.first() {
            (first.delta_t, first.delta_t_norm, first.hop_on - first.hop_off)
        } else {
            (0.0, 0.0, 0.0)
        };
    let (outer_delay_dt, outer_delay_norm_dt, outer_hop_stretch) =
        if let Some(last) = impact_bins.last() {
            (last.delta_t, last.delta_t_norm, last.hop_on - last.hop_off)
        } else {
            (0.0, 0.0, 0.0)
        };
    let lensing_bend_dt = center_delay_dt - outer_delay_dt;
    let lensing_bend_norm_dt = center_delay_norm_dt - outer_delay_norm_dt;

    let report = GravityReport {
        initial_nodes: active.setup.initial_nodes,
        peak_nodes: active.peak_nodes,
        final_nodes: active.space.active_trace_count(),
        splits_total: active.splits_total,
        merges_total: active.merges_total,
        center_delay_dt,
        outer_delay_dt,
        lensing_bend_dt,
        center_delay_norm_dt,
        lensing_bend_norm_dt,
        center_hop_stretch,
        outer_hop_stretch,
        impact_bins,
    };

    (active.space, active.reg, active.setup, report)
}
