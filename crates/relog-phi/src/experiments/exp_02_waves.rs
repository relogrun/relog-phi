//! Experiment 02: Pure-integer `S³` waves and double-slit interference on `relog-dc`.
//!
//! Grows the 3D fabric via `PhiSpace` (Experiment 01), installs a wave regime directly
//! inside `relog_dc::Fabric<PhiState>`, and steps it with `PhiAlgebra` (inertia from
//! `relog-dc` retention `prev.q`, zero velocity vector, zero coordinates, zero floats).

use std::collections::{BTreeMap, VecDeque};

use relog_dc::{MarkId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, FieldConfig, PhiAlgebra, PhiState, Q_R, int_sin_q, kick_velocity,
    set_displacement, trace_energy_e2,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_01_metric::bfs_dist;

fn default_max_ticks() -> usize {
    600
}

fn default_wave_ticks() -> usize {
    240
}

/// Minimum detector traces per `Δr` bin (prevents single-node edge outliers).
pub const MIN_BIN_NODES: usize = 5;

fn default_source_period() -> usize {
    16
}

fn default_source_amp() -> i32 {
    14_000
}

fn default_slit_sep() -> usize {
    14
}

fn default_slit_half_width() -> usize {
    1
}

fn default_screen_dist() -> usize {
    14
}

fn default_source_dist() -> usize {
    10
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveMode {
    Pulse,
    DoubleSlit,
    SingleSlit,
}

/// Configuration for Experiment 02 (`"experiment": "waves"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveConfig {
    pub mode: WaveMode,
    pub seed: u32,
    pub target_nodes: usize,
    #[serde(default = "default_max_ticks")]
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub field: FieldConfig,
    #[serde(default = "default_wave_ticks")]
    pub wave_ticks: usize,
    #[serde(default = "default_source_period")]
    pub source_period: usize,
    #[serde(default = "default_source_amp")]
    pub source_amp: i32,
    #[serde(default = "default_slit_sep")]
    pub slit_sep: usize,
    #[serde(default = "default_slit_half_width")]
    pub slit_half_width: usize,
    #[serde(default = "default_screen_dist")]
    pub screen_dist: usize,
    #[serde(default = "default_source_dist")]
    pub source_dist: usize,
}

impl WaveConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(64..=100_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes must be 64..=100000, got {}", self.target_nodes));
        }
        if !(1..=10_000).contains(&self.max_ticks) {
            return Err(format!("max_ticks must be 1..=10000, got {}", self.max_ticks));
        }
        if !(4..=2_000).contains(&self.wave_ticks) {
            return Err(format!("wave_ticks must be 4..=2000, got {}", self.wave_ticks));
        }
        if !(4..=120).contains(&self.source_period) {
            return Err(format!("source_period must be 4..=120, got {}", self.source_period));
        }
        if !(100..=32_000).contains(&self.source_amp) {
            return Err(format!("source_amp must be 100..=32000, got {}", self.source_amp));
        }
        if !(2..=40).contains(&self.slit_sep) {
            return Err(format!("slit_sep must be 2..=40, got {}", self.slit_sep));
        }
        if self.slit_half_width > 6 {
            return Err(format!("slit_half_width must be 0..=6, got {}", self.slit_half_width));
        }
        if !(2..=40).contains(&self.screen_dist) {
            return Err(format!("screen_dist must be 2..=40, got {}", self.screen_dist));
        }
        if !(2..=40).contains(&self.source_dist) {
            return Err(format!("source_dist must be 2..=40, got {}", self.source_dist));
        }
        self.graph.validate()?;
        self.field.validate()
    }
}

/// Topological geometry of a wave experiment (strictly trace indices & hop distances, zero coords).
#[derive(Clone, Debug)]
pub struct WaveSetup {
    pub n_traces: usize,
    pub sources: Vec<usize>,
    pub wall_nodes: Vec<usize>,
    pub slit_a_nodes: Vec<usize>,
    pub slit_b_nodes: Vec<usize>,
    pub slit_a_center: usize,
    pub slit_b_center: usize,
    pub screen_nodes: Vec<usize>,
    pub delta_r: Vec<i32>,
    pub dist_src: Vec<usize>,
    pub interior_r: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ScreenBin {
    pub delta_r: i32,
    pub i_both: f64,
    pub i_sum: f64,
    pub ratio: f64,
}

#[derive(Clone, Debug)]
pub struct WaveReport {
    pub mode: WaveMode,
    pub nodes: usize,
    pub edges: usize,
    pub wave_ticks: usize,
    pub max_outside_cone: i32,
    pub wave_speed_c: f64,
    pub speed_r2: f64,
    pub arrival_aniso_pct: f64,
    pub amp_decay_exp: f64,
    pub amp_decay_r2: f64,
    pub pulse_shells: Vec<(usize, f64, f64)>,
    pub screen_bins: Vec<ScreenBin>,
    pub max_constructive_ratio: f64,
    pub min_destructive_ratio: f64,
    pub fringe_visibility: f64,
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

fn unblocked_multi_bfs_dist(adj: &[Vec<usize>], blocked: &[bool], seeds: &[usize]) -> Vec<usize> {
    let mut dist = vec![usize::MAX; adj.len()];
    let mut q = VecDeque::new();
    for &s in seeds {
        if s < adj.len() && !blocked[s] && dist[s] == usize::MAX {
            dist[s] = 0;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in &adj[u] {
            if !blocked[v] && dist[v] == usize::MAX {
                dist[v] = nd;
                q.push_back(v);
            }
        }
    }
    dist
}

/// Pin a slice of barrier/closed-slit traces at rest (`q = [Q_R, 0, 0, 0]`).
pub fn pin_traces_at_rest(space: &mut PhiSpace, traces: &[usize]) {
    for &u in traces {
        space.fabric.marks[u].state.pinned = true;
        space.fabric.marks[u].state.q = [Q_R, 0, 0, 0];
        space.fabric.marks[u].prev.q = [Q_R, 0, 0, 0];
    }
}

/// Prepare barrier/slits, initial kick, and install the `relog-dc` wave regime
/// directly inside `space.fabric`. Returns `(wave_regime_id, WaveSetup)`.
pub fn prepare(space: &mut PhiSpace, cfg: &WaveConfig) -> (MarkId, WaveSetup) {
    let n = space.len();
    let adj = space.build_adj();

    // Reset all trace states to rest `[Q_R, 0, 0, 0]`.
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        space.fabric.marks[u].state.q = [Q_R, 0, 0, 0];
        space.fabric.marks[u].state.pinned = false;
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }

    let setup = match cfg.mode {
        WaveMode::Pulse => {
            let src = (0..n).find(|&u| space.is_trace(u)).unwrap_or(0);
            let dist_src = bfs_dist(&adj, src);
            let max_d = dist_src
                .iter()
                .copied()
                .filter(|&d| d < usize::MAX)
                .max()
                .unwrap_or(8);
            let interior_r = (max_d / 2).max(4);

            // Smooth 1-hop initial velocity kick via retention (`prev.q`).
            let mut sources = vec![src];
            kick_velocity(&mut space.fabric, src, cfg.source_amp / 2);
            let ring_kick = cfg.source_amp / 4;
            for &nb in &adj[src] {
                kick_velocity(&mut space.fabric, nb, ring_kick);
                sources.push(nb);
            }

            WaveSetup {
                n_traces: n,
                sources,
                wall_nodes: Vec::new(),
                slit_a_nodes: Vec::new(),
                slit_b_nodes: Vec::new(),
                slit_a_center: src,
                slit_b_center: src,
                screen_nodes: Vec::new(),
                delta_r: vec![0; n],
                dist_src,
                interior_r,
            }
        }
        WaveMode::DoubleSlit | WaveMode::SingleSlit => {
            let center = (0..n).find(|&u| space.is_trace(u)).unwrap_or(0);
            let d_ctr = bfs_dist(&adj, center);
            let p0 = (0..n)
                .filter(|&u| d_ctr[u] < usize::MAX)
                .max_by_key(|&u| d_ctr[u])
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

            let is_left: Vec<bool> = (0..n).map(|u| d1[u] < d2[u]).collect();
            let mut is_wall = vec![false; n];
            let mut wall_all = Vec::new();
            for u in 0..n {
                if !is_left[u] && adj[u].iter().any(|&v| is_left[v]) {
                    is_wall[u] = true;
                    wall_all.push(u);
                }
            }

            let seed_w = wall_all.first().copied().unwrap_or(0);
            let dw0 = bfs_dist(&adj, seed_w);
            let w_end1 = wall_all
                .iter()
                .copied()
                .filter(|&u| dw0[u] < usize::MAX)
                .max_by_key(|&u| dw0[u])
                .unwrap_or(seed_w);
            let dw1 = bfs_dist(&adj, w_end1);
            let w_end2 = wall_all
                .iter()
                .copied()
                .filter(|&u| dw1[u] < usize::MAX)
                .max_by_key(|&u| dw1[u])
                .unwrap_or(w_end1);
            let dw2 = bfs_dist(&adj, w_end2);
            let d_wall = multi_bfs_dist(&adj, &wall_all);

            let mut screen_nodes: Vec<usize> = (0..n)
                .filter(|&u| !is_left[u] && !is_wall[u] && d_wall[u] == cfg.screen_dist)
                .collect();

            let mut s_scr: Vec<i32> = screen_nodes
                .iter()
                .copied()
                .map(|u| dw1[u] as i32 - dw2[u] as i32)
                .collect();
            s_scr.sort_unstable();
            let s_center = if s_scr.is_empty() {
                dw1[seed_w] as i32 - dw2[seed_w] as i32
            } else {
                s_scr[s_scr.len() / 2]
            };

            let mut s_wall: Vec<i32> = wall_all
                .iter()
                .copied()
                .map(|u| dw1[u] as i32 - dw2[u] as i32)
                .collect();
            s_wall.sort_unstable();
            let half_span = if s_wall.is_empty() {
                4
            } else {
                (s_center - s_wall[0])
                    .min(s_wall[s_wall.len() - 1] - s_center)
                    .max(2)
            };
            let sep_s = (cfg.slit_sep as i32).min((half_span * 2 / 3).max(2));
            let target_a = s_center - sep_s;
            let target_b = s_center + sep_s;
            let half_w = (cfg.slit_half_width as i32).max(1);

            let mut blocked = vec![false; n];
            let mut wall_nodes = Vec::new();
            let mut slit_a_cand = Vec::new();
            let mut slit_b_cand = Vec::new();
            // On closed `S³`, `wall_all` is a closed equatorial 2-sphere `S²` hermetically
            // separating the two hemispheres. Place two localized pinhole slits on `wall_all`
            // separated by `cfg.slit_sep` hops along the equator.
            let w_ctr = wall_all
                .iter()
                .copied()
                .find(|&u| (dw1[u] as i32 - dw2[u] as i32 - s_center).abs() <= 1)
                .unwrap_or(seed_w);
            let half_sep = (cfg.slit_sep / 2).max(2);
            let d_wc = bfs_dist(&adj, w_ctr);
            let c_a = wall_all
                .iter()
                .copied()
                .filter(|&u| d_wc[u] == half_sep)
                .min_by_key(|&u| dw1[u])
                .unwrap_or(w_ctr);
            let d_ca = bfs_dist(&adj, c_a);
            let c_b = wall_all
                .iter()
                .copied()
                .filter(|&u| d_wc[u] == half_sep)
                .max_by_key(|&u| d_ca[u])
                .unwrap_or(w_ctr);
            let d_cb = bfs_dist(&adj, c_b);
            let r_slit = cfg.slit_half_width.max(1);
            for &u in &wall_all {
                if cfg.mode == WaveMode::SingleSlit {
                    if d_wc[u] <= r_slit {
                        slit_a_cand.push(u);
                    } else {
                        blocked[u] = true;
                        wall_nodes.push(u);
                    }
                } else if d_ca[u] <= r_slit {
                    slit_a_cand.push(u);
                } else if d_cb[u] <= r_slit {
                    slit_b_cand.push(u);
                } else {
                    blocked[u] = true;
                    wall_nodes.push(u);
                }
            }

            let mut slit_a_nodes = slit_a_cand;
            let mut slit_b_nodes = slit_b_cand;
            if cfg.mode == WaveMode::DoubleSlit
                && !slit_a_nodes.is_empty()
                && !slit_b_nodes.is_empty()
            {
                slit_a_nodes.sort_by_key(|&u| dw0[u]);
                slit_b_nodes.sort_by_key(|&u| dw0[u]);
                let common = slit_a_nodes.len().min(slit_b_nodes.len());
                for &u in &slit_a_nodes[common..] {
                    blocked[u] = true;
                    wall_nodes.push(u);
                }
                for &u in &slit_b_nodes[common..] {
                    blocked[u] = true;
                    wall_nodes.push(u);
                }
                slit_a_nodes.truncate(common);
                slit_b_nodes.truncate(common);
            }

            pin_traces_at_rest(space, &wall_nodes);

            let slit_a_center = slit_a_nodes
                .iter()
                .copied()
                .min_by_key(|&u| dw0[u])
                .unwrap_or(seed_w);
            let slit_b_center = slit_b_nodes
                .iter()
                .copied()
                .min_by_key(|&u| dw0[u])
                .unwrap_or(seed_w);

            let d_a = unblocked_multi_bfs_dist(&adj, &blocked, &slit_a_nodes);
            let d_b = unblocked_multi_bfs_dist(&adj, &blocked, &slit_b_nodes);
            let delta_r: Vec<i32> = if cfg.mode == WaveMode::SingleSlit {
                let ref_a: Vec<usize> = wall_all
                    .iter()
                    .copied()
                    .filter(|&u| (dw1[u] as i32 - dw2[u] as i32 - target_a).abs() <= half_w)
                    .collect();
                let ref_b: Vec<usize> = wall_all
                    .iter()
                    .copied()
                    .filter(|&u| (dw1[u] as i32 - dw2[u] as i32 - target_b).abs() <= half_w)
                    .collect();
                let ra = multi_bfs_dist(&adj, &ref_a);
                let rb = multi_bfs_dist(&adj, &ref_b);
                (0..n)
                    .map(|u| {
                        if ra[u] < usize::MAX && rb[u] < usize::MAX {
                            ra[u] as i32 - rb[u] as i32
                        } else {
                            0
                        }
                    })
                    .collect()
            } else {
                (0..n)
                    .map(|u| {
                        if d_a[u] < usize::MAX && d_b[u] < usize::MAX {
                            d_a[u] as i32 - d_b[u] as i32
                        } else {
                            0
                        }
                    })
                    .collect()
            };

            let mut sources: Vec<usize> = (0..n)
                .filter(|&u| !blocked[u] && is_left[u] && d_wall[u] == cfg.source_dist)
                .collect();
            if sources.is_empty() {
                sources.push(p1);
            }

            screen_nodes.sort_by_key(|&u| delta_r[u]);

            WaveSetup {
                n_traces: n,
                sources,
                wall_nodes,
                slit_a_nodes,
                slit_b_nodes,
                slit_a_center,
                slit_b_center,
                screen_nodes,
                delta_r,
                dist_src: d_wall,
                interior_r: cfg.screen_dist,
            }
        }
    };

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 2,
            active_axes: vec![AXIS_E2, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());
    (reg, setup)
}

/// Apply one coherent harmonic drive tick (used in `double_slit` / `single_slit`).
pub fn drive_sources(space: &mut PhiSpace, setup: &WaveSetup, cfg: &WaveConfig, tick: usize) {
    if cfg.mode == WaveMode::Pulse {
        return;
    }
    let val = int_sin_q(tick, cfg.source_period, cfg.source_amp);
    for &u in &setup.sources {
        set_displacement(&mut space.fabric, u, val);
    }
}

fn measure_slit_intensity(
    base_space: &PhiSpace,
    reg: MarkId,
    setup: &WaveSetup,
    cfg: &WaveConfig,
    alg: &PhiAlgebra,
    extra_blocked: &[usize],
) -> (PhiSpace, Vec<f64>) {
    let n = setup.n_traces;
    let mut space = base_space.clone();
    pin_traces_at_rest(&mut space, extra_blocked);
    let win_len = (cfg.source_period * 2).max(16).min(cfg.wave_ticks);
    let steady_start = cfg.wave_ticks + 1 - win_len;
    let mut acc = vec![0.0f64; n];
    let mut samples = 0usize;
    let mut batch = GpuBatch::new();
    for t in 1..=cfg.wave_ticks {
        drive_sources(&mut space, setup, cfg, t - 1);
        batch.step_n(&mut space.fabric, reg, alg, 1);
        if t >= steady_start {
            for &u in &setup.screen_nodes {
                let a = space.fabric.marks[u].state.q[1] as f64;
                acc[u] += a * a;
            }
            samples += 1;
        }
    }
    if samples > 0 {
        for &u in &setup.screen_nodes {
            acc[u] /= samples as f64;
        }
    }
    (space, acc)
}

/// Run Experiment 02 end-to-end directly on `relog_dc::Fabric<PhiState>`.
pub fn run(cfg: &WaveConfig) -> (PhiSpace, MarkId, WaveSetup, WaveReport) {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (reg, setup) = prepare(&mut space, cfg);
    let alg = PhiAlgebra::from_config(cfg.field);
    let n = setup.n_traces;

    let mut max_outside_cone = 0i32;
    let mut wave_speed_c = 0.0f64;
    let mut speed_r2 = 0.0f64;
    let mut arrival_aniso_pct = 0.0f64;
    let mut amp_decay_exp = 0.0f64;
    let mut amp_decay_r2 = 0.0f64;
    let mut pulse_shells = Vec::new();
    let mut screen_bins = Vec::new();
    let mut max_constructive_ratio = 1.0f64;
    let mut min_destructive_ratio = 1.0f64;
    let mut fringe_visibility = 0.0f64;

    match cfg.mode {
        WaveMode::Pulse => {
            let mut peak_e = vec![0i64; n];
            let mut peak_t = vec![0usize; n];
            let mut peak_a = vec![0i32; n];

            let mut batch = GpuBatch::new();
            for t in 1..=cfg.wave_ticks {
                batch.step_n_resident(&mut space.fabric, reg, &alg, 1);
                for u in 0..n {
                    let du = setup.dist_src[u];
                    let a = space.fabric.marks[u].state.q[1].abs();
                    if du > t && du < usize::MAX && a > max_outside_cone {
                        max_outside_cone = a;
                    }
                    if a > peak_a[u] {
                        peak_a[u] = a;
                        peak_t[u] = t;
                    }
                    let e = trace_energy_e2(&space.fabric, u, cfg.field.stiffness_q);
                    if e > peak_e[u] {
                        peak_e[u] = e;
                    }
                }
            }

            let max_r = setup.interior_r.min(18);
            let mut t_pts = Vec::new();
            let mut a_xs = Vec::new();
            let mut a_ys = Vec::new();
            let mut aniso_sum = 0.0f64;
            let mut aniso_n = 0usize;
            let mut amp_r2_ref = 1.0f64;

            for r in 2..=max_r {
                let mut ts = Vec::new();
                let mut amps = Vec::new();
                for u in 0..n {
                    if setup.dist_src[u] == r && peak_e[u] > 0 && peak_t[u] < cfg.wave_ticks {
                        ts.push(peak_t[u] as f64);
                        amps.push(peak_a[u] as f64);
                    }
                }
                if ts.len() < 4 {
                    continue;
                }
                let mean_t = ts.iter().sum::<f64>() / ts.len() as f64;
                let var_t = (ts.iter().map(|&x| (x - mean_t).powi(2)).sum::<f64>()
                    / ts.len() as f64)
                    .max(0.0);
                let rel_std_t = if mean_t > 1e-6 {
                    100.0 * var_t.sqrt() / mean_t
                } else {
                    0.0
                };
                let mean_a = amps.iter().sum::<f64>() / amps.len() as f64;
                if r == 2 {
                    amp_r2_ref = mean_a.max(1.0);
                }
                pulse_shells.push((r, mean_t, mean_a / amp_r2_ref));
                if r >= 3 {
                    t_pts.push((mean_t, r as f64));
                    a_xs.push(r as f64);
                    a_ys.push(mean_a);
                    aniso_sum += rel_std_t;
                    aniso_n += 1;
                }
            }
            let (c, r2_c) = fit_linear(&t_pts);
            wave_speed_c = c;
            speed_r2 = r2_c;
            arrival_aniso_pct = if aniso_n > 0 {
                aniso_sum / aniso_n as f64
            } else {
                0.0
            };
            let (slope_a, r2_a) = fit_power_law(&a_xs, &a_ys);
            amp_decay_exp = -slope_a;
            amp_decay_r2 = r2_a;
        }
        WaveMode::DoubleSlit => {
            let (final_space, i_both) =
                measure_slit_intensity(&space, reg, &setup, cfg, &alg, &[]);
            let (_, i_a) =
                measure_slit_intensity(&space, reg, &setup, cfg, &alg, &setup.slit_b_nodes);
            let (_, i_b) =
                measure_slit_intensity(&space, reg, &setup, cfg, &alg, &setup.slit_a_nodes);
            space = final_space;

            let mut bins: BTreeMap<i32, (f64, f64, usize)> = BTreeMap::new();
            for &u in &setup.screen_nodes {
                let dr = setup.delta_r[u];
                if dr.abs() <= 12 {
                    let e = bins.entry(dr).or_insert((0.0, 0.0, 0));
                    e.0 += i_both[u];
                    e.1 += i_a[u] + i_b[u];
                    e.2 += 1;
                }
            }
            let raw: Vec<(i32, f64, f64)> = bins
                .into_iter()
                .filter(|&(_, (_, _, c))| c >= MIN_BIN_NODES)
                .map(|(dr, (sb, ss, c))| (dr, sb / c as f64, ss / c as f64))
                .collect();
            let scale = raw
                .iter()
                .map(|&(_, vb, vs)| vb.max(vs))
                .fold(0.0f64, f64::max)
                .max(1e-12);

            let mut r_max = 0.0f64;
            let mut r_min = f64::INFINITY;
            for (dr, vb, vs) in raw {
                let nb = vb / scale;
                let ns = vs / scale;
                let ratio = if vs > 1e-12 { vb / vs } else { 1.0 };
                if dr.abs() <= 8 && ns >= 0.05 {
                    if ratio > r_max {
                        r_max = ratio;
                    }
                    if ratio < r_min {
                        r_min = ratio;
                    }
                }
                screen_bins.push(ScreenBin {
                    delta_r: dr,
                    i_both: nb,
                    i_sum: ns,
                    ratio,
                });
            }
            if r_min.is_finite() && r_max > r_min {
                max_constructive_ratio = r_max;
                min_destructive_ratio = r_min;
                fringe_visibility = (r_max - r_min) / (r_max + r_min);
            }
        }
        WaveMode::SingleSlit => {
            let (final_space, i_single) =
                measure_slit_intensity(&space, reg, &setup, cfg, &alg, &[]);
            space = final_space;
            let mut bins: BTreeMap<i32, (f64, usize)> = BTreeMap::new();
            for &u in &setup.screen_nodes {
                let dr = setup.delta_r[u];
                if dr.abs() <= 12 {
                    let e = bins.entry(dr).or_insert((0.0, 0));
                    e.0 += i_single[u];
                    e.1 += 1;
                }
            }
            let raw: Vec<(i32, f64)> = bins
                .into_iter()
                .filter(|&(_, (_, c))| c >= MIN_BIN_NODES)
                .map(|(dr, (s, c))| (dr, s / c as f64))
                .collect();
            let scale = raw
                .iter()
                .map(|&(_, v)| v)
                .fold(0.0f64, f64::max)
                .max(1e-12);
            for (dr, v) in raw {
                let nv = v / scale;
                screen_bins.push(ScreenBin {
                    delta_r: dr,
                    i_both: nv,
                    i_sum: nv,
                    ratio: 1.0,
                });
            }
            // Measure actual non-monotonic oscillatory contrast across adjacent screen bins
            // (small for a smooth single-slit diffraction envelope, large for double-slit fringes).
            let mut max_osc = 0.0f64;
            for w in screen_bins.windows(3) {
                let avg_nb = 0.5 * (w[0].i_both + w[2].i_both);
                let cur = w[1].i_both;
                let osc = (cur - avg_nb).abs() / (cur + avg_nb).max(1e-12);
                if osc > max_osc {
                    max_osc = osc;
                }
            }
            fringe_visibility = max_osc;
        }
    }

    let report = WaveReport {
        mode: cfg.mode,
        nodes: n,
        edges: space.edge_count(),
        wave_ticks: cfg.wave_ticks,
        max_outside_cone,
        wave_speed_c,
        speed_r2,
        arrival_aniso_pct,
        amp_decay_exp,
        amp_decay_r2,
        pulse_shells,
        screen_bins,
        max_constructive_ratio,
        min_destructive_ratio,
        fringe_visibility,
    };

    (space, reg, setup, report)
}

fn fit_linear(pts: &[(f64, f64)]) -> (f64, f64) {
    let m = pts.len();
    if m < 3 {
        return (0.0, 0.0);
    }
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / m as f64;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / m as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in pts {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den < 1e-15 {
        return (0.0, 0.0);
    }
    let slope = num / den;
    let intercept = my - slope * mx;
    let mut ss_tot = 0.0;
    let mut ss_res = 0.0;
    for &(x, y) in pts {
        let pred = intercept + slope * x;
        ss_res += (y - pred).powi(2);
        ss_tot += (y - my).powi(2);
    }
    let r2 = if ss_tot > 1e-15 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (slope, r2)
}

fn fit_power_law(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let mut lx = Vec::new();
    let mut ly = Vec::new();
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x > 0.0 && y > 1e-12 {
            lx.push(x.ln());
            ly.push(y.ln());
        }
    }
    let pts: Vec<(f64, f64)> = lx.into_iter().zip(ly).collect();
    fit_linear(&pts)
}
