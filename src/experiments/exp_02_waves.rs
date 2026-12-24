//! Experiment 02: Pure-integer `S³` waves and double-slit interference on the grown graph.
//!
//! Runs the exact `src/core/graph.rs` automaton from Experiment 01 to grow the graph,
//! then evolves `src/core/field.rs` (discrete `S³` field, zero floats, zero coordinates)
//! directly on that grown graph — no Cartesian grid substitution.
//!
//! Supports three modes (all running on the same grown `D ≈ 3` `ball3d` graph):
//! - `pulse`: localized integer impulse in the grown 3D graph; measures exact light-cone
//!   causality (`d > t`), constant wavefront speed `c` (hops/tick), arrival-time isotropy, and `1/r` decay.
//! - `double_slit`: single-layer sealed coordinate-free Voronoi membrane (`d(p1) - d(p2) < offset`)
//!   with two equal-area topological slits; compares `I_AB` (both slits open) directly against
//!   `I_A + I_B` (classical non-interfering sum) binned strictly by open-path graph difference
//!   `Δr = d(u, slit_A) - d(u, slit_B)`.
//! - `single_slit`: single centered slit on the exact same Voronoi membrane (no second path).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::core::field::{Field, FieldConfig, int_sin_q};
use crate::core::graph::{Graph, GraphConfig, NONE};
use crate::experiments::exp_01_metric::bfs_dist;

fn default_max_ticks() -> usize {
    600
}

fn default_wave_ticks() -> usize {
    240
}

/// Minimum detector vertices per `Δr` bin (prevents single-node edge outliers).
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
    /// Number of wave evolution ticks after the graph finishes growing.
    #[serde(default = "default_wave_ticks")]
    pub wave_ticks: usize,
    /// Coherent harmonic drive period in ticks (used in `double_slit` / `single_slit`).
    #[serde(default = "default_source_period")]
    pub source_period: usize,
    /// Integer excitation amplitude (`100..=32000`, relative to `Q_R = 65536`).
    #[serde(default = "default_source_amp")]
    pub source_amp: i32,
    /// Hop separation between the two slit centers along the Voronoi wall.
    #[serde(default = "default_slit_sep")]
    pub slit_sep: usize,
    /// Half-width of each slit opening in wall hops (`0` = 1 hop, `1` = 3 hops).
    #[serde(default = "default_slit_half_width")]
    pub slit_half_width: usize,
    /// Distance in hops from the Voronoi wall to the detector screen.
    #[serde(default = "default_screen_dist")]
    pub screen_dist: usize,
    /// Distance in hops from the Voronoi wall to the emitter on the source side.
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

/// Topological geometry of a wave experiment (strictly graph indices & hop distances, zero coords).
#[derive(Clone, Debug)]
pub struct WaveSetup {
    pub sources: Vec<usize>,
    pub wall_nodes: Vec<usize>,
    pub slit_a_nodes: Vec<usize>,
    pub slit_b_nodes: Vec<usize>,
    pub slit_a_center: usize,
    pub slit_b_center: usize,
    pub screen_nodes: Vec<usize>,
    /// For each vertex `u`, path-length difference `d(u, slit_A) - d(u, slit_B)` (slit modes).
    pub delta_r: Vec<i32>,
    /// Hop distance from the pulse source (pulse mode) or from the wall (slit modes).
    pub dist_src: Vec<usize>,
    /// Maximum interior radius before the absorbing outer sponge.
    pub interior_r: usize,
}

/// One path-length-difference bin on the coordinate-free detector screen.
#[derive(Clone, Copy, Debug)]
pub struct ScreenBin {
    pub delta_r: i32,
    /// Normalized intensity `I_AB` with both slits open (or single slit in `single_slit` mode).
    pub i_both: f64,
    /// Classical non-interfering sum `I_A + I_B` (on the exact same scale as `i_both`).
    pub i_sum: f64,
    /// Interference enhancement/cancellation ratio `I_AB / (I_A + I_B)` (constructive `> 1`, destructive `< 1`).
    pub ratio: f64,
}

/// Measured observables from Experiment 02.
#[derive(Clone, Debug)]
pub struct WaveReport {
    pub mode: WaveMode,
    pub nodes: usize,
    pub edges: usize,
    pub wave_ticks: usize,
    /// Maximum nonzero amplitude observed strictly outside the causal light cone (`d > t`).
    /// Must be identically `0`.
    pub max_outside_cone: i32,
    /// Measured wavefront propagation speed `c` in hops per tick (`pulse` mode).
    pub wave_speed_c: f64,
    /// Linearity `R²` of `r(t) = r0 + c * t` (`pulse` mode).
    pub speed_r2: f64,
    /// Wavefront arrival-time angular anisotropy `std(t_peak) / mean(t_peak)` in `%` (`pulse` mode).
    pub arrival_aniso_pct: f64,
    /// Radial peak-amplitude decay exponent `A_peak(r) ~ 1 / r^alpha` (`pulse` mode; `~1` in 3D).
    pub amp_decay_exp: f64,
    /// Goodness of fit `R²` for `A_peak(r) ~ 1 / r^alpha`.
    pub amp_decay_r2: f64,
    /// Per-shell arrival profile `(r, mean_t_peak, rel_peak_amp)` (`pulse` mode).
    pub pulse_shells: Vec<(usize, f64, f64)>,
    /// Detector screen intensity profile binned by integer path-length difference `Δr = d_A - d_B`.
    pub screen_bins: Vec<ScreenBin>,
    /// Maximum constructive ratio `I_AB / (I_A + I_B)` across interior `|Δr| <= 10` (theory max `2.0`).
    pub max_constructive_ratio: f64,
    /// Minimum destructive ratio `I_AB / (I_A + I_B)` across interior `|Δr| <= 10` (theory min `0.0`).
    pub min_destructive_ratio: f64,
    /// Interference fringe visibility `(R_max - R_min) / (R_max + R_min)` on `I_AB / (I_A + I_B)`.
    pub fringe_visibility: f64,
}

/// Multi-source BFS distance from a slice of seed vertices.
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

/// Multi-source BFS distance restricted to vertices where `blocked[v] == false`.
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

/// Build the pure-topology `Field` and `WaveSetup` on an already-grown `Graph` (zero coordinates).
pub fn prepare(graph: &Graph, cfg: &WaveConfig) -> (Field, WaveSetup) {
    let n = graph.len();
    let adj = &graph.adj;
    let mut field = Field::new(graph, cfg.field);

    // Mark absorbing sponge on the outermost 5 hop layers from the causal frontier (`child == NONE`).
    let frontier: Vec<usize> = (0..n).filter(|&u| graph.child[u] == NONE).collect();
    let d_rim = multi_bfs_dist(adj, &frontier);
    for u in 0..n {
        if d_rim[u] <= 4 {
            field.sponge[u] = true;
        }
    }

    match cfg.mode {
        WaveMode::Pulse => {
            // Pick the deepest interior vertex (maximizing distance to outer rim; center `6` for ball3d).
            let src = (0..n)
                .filter(|&u| d_rim[u] < usize::MAX)
                .max_by_key(|&u| (d_rim[u], adj[u].len()))
                .unwrap_or(0);
            let dist_src = bfs_dist(adj, src);
            let interior_r = d_rim[src].saturating_sub(5).max(4);

            // Smooth 1-hop initial integer velocity impulse centered at `src` (launches a clean outward shell).
            let mut sources = vec![src];
            field.kick_velocity(src, cfg.source_amp / 2);
            let ring_kick = cfg.source_amp / 4;
            for &nb in &adj[src] {
                field.kick_velocity(nb, ring_kick);
                sources.push(nb);
            }

            let setup = WaveSetup {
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
            };
            (field, setup)
        }
        WaveMode::DoubleSlit | WaveMode::SingleSlit => {
            // 1. Coordinate-free topological center + antipodal axis `(p1, p2)`.
            let center = (0..n)
                .filter(|&u| d_rim[u] < usize::MAX)
                .max_by_key(|&u| (d_rim[u], adj[u].len()))
                .unwrap_or(0);
            let d_ctr = bfs_dist(adj, center);
            let p1 = (0..n)
                .filter(|&u| d_ctr[u] < usize::MAX)
                .max_by_key(|&u| d_ctr[u])
                .unwrap_or(0);
            let d1 = bfs_dist(adj, p1);
            let p2 = (0..n)
                .filter(|&u| d1[u] < usize::MAX)
                .max_by_key(|&u| d1[u])
                .unwrap_or(0);
            let d2 = bfs_dist(adj, p2);

            // 2. Airtight 1-node-thick centered Voronoi membrane passing through `center`:
            //    Partition into `L = { d1 - d2 < offset }` and `R = { d1 - d2 >= offset }`
            //    where `offset = d1[center] - d2[center]`. Guarantees two balanced hemispheres
            //    and uniform 1-hop membrane thickness on every seed and every grown metric.
            let offset = d1[center] as isize - d2[center] as isize;
            let is_left: Vec<bool> = (0..n)
                .map(|u| (d1[u] as isize - d2[u] as isize) < offset)
                .collect();
            let mut is_wall = vec![false; n];
            let mut wall_all = Vec::new();
            for u in 0..n {
                if !is_left[u] && adj[u].iter().any(|&v| is_left[v]) {
                    is_wall[u] = true;
                    wall_all.push(u);
                }
            }

            // 3. Build the detector screen first (strictly parallel to the Voronoi membrane on the
            //    far side, inside the lossless bulk) so we center both slits on the exact median
            //    of the detector's transverse axis `s(u) = dw1[u] - dw2[u]` (zero coordinates).
            let seed_w = wall_all
                .iter()
                .copied()
                .max_by_key(|&u| d_rim[u])
                .unwrap_or(0);
            let dw0 = bfs_dist(adj, seed_w);
            let w_end1 = wall_all
                .iter()
                .copied()
                .filter(|&u| dw0[u] < usize::MAX)
                .max_by_key(|&u| dw0[u])
                .unwrap_or(seed_w);
            let dw1 = bfs_dist(adj, w_end1);
            let w_end2 = wall_all
                .iter()
                .copied()
                .filter(|&u| dw1[u] < usize::MAX)
                .max_by_key(|&u| dw1[u])
                .unwrap_or(w_end1);
            let dw2 = bfs_dist(adj, w_end2);
            let d_wall = multi_bfs_dist(adj, &wall_all);

            let mut screen_nodes: Vec<usize> = (0..n)
                .filter(|&u| {
                    !field.sponge[u]
                        && !is_left[u]
                        && !is_wall[u]
                        && d_wall[u] == cfg.screen_dist
                        && d_rim[u] >= 5
                })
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
                .filter(|&u| d_rim[u] >= 6)
                .map(|u| dw1[u] as i32 - dw2[u] as i32)
                .collect();
            s_wall.sort_unstable();
            let half_span = if s_wall.is_empty() {
                4
            } else {
                (s_center - s_wall[0]).min(s_wall[s_wall.len() - 1] - s_center).max(2)
            };
            let sep_s = (cfg.slit_sep as i32).min((half_span * 2 / 3).max(2));
            let target_a = s_center - sep_s;
            let target_b = s_center + sep_s;
            let half_w = (cfg.slit_half_width as i32).max(1);

            let mut wall_nodes = Vec::new();
            let mut slit_a_cand = Vec::new();
            let mut slit_b_cand = Vec::new();
            for &u in &wall_all {
                let su = dw1[u] as i32 - dw2[u] as i32;
                let in_bulk = d_rim[u] >= 6;
                if cfg.mode == WaveMode::SingleSlit {
                    if in_bulk && (su - s_center).abs() <= half_w {
                        slit_a_cand.push(u);
                    } else {
                        field.blocked[u] = true;
                        wall_nodes.push(u);
                    }
                } else if in_bulk && (su - target_a).abs() <= half_w {
                    slit_a_cand.push(u);
                } else if in_bulk && (su - target_b).abs() <= half_w {
                    slit_b_cand.push(u);
                } else {
                    field.blocked[u] = true;
                    wall_nodes.push(u);
                }
            }

            // Equalize the two slit apertures purely by vertex count (keeping vertices closest
            // to the barrier center `dw0`) so neither slit dominates by irregular local density.
            let mut slit_a_nodes = slit_a_cand;
            let mut slit_b_nodes = slit_b_cand;
            if cfg.mode == WaveMode::DoubleSlit && !slit_a_nodes.is_empty() && !slit_b_nodes.is_empty() {
                slit_a_nodes.sort_by_key(|&u| (dw0[u], std::cmp::Reverse(d_rim[u])));
                slit_b_nodes.sort_by_key(|&u| (dw0[u], std::cmp::Reverse(d_rim[u])));
                let common = slit_a_nodes.len().min(slit_b_nodes.len());
                for &u in &slit_a_nodes[common..] {
                    field.blocked[u] = true;
                    wall_nodes.push(u);
                }
                for &u in &slit_b_nodes[common..] {
                    field.blocked[u] = true;
                    wall_nodes.push(u);
                }
                slit_a_nodes.truncate(common);
                slit_b_nodes.truncate(common);
            }

            let slit_a_center = slit_a_nodes
                .iter()
                .copied()
                .min_by_key(|&u| (dw0[u], std::cmp::Reverse(d_rim[u])))
                .unwrap_or(seed_w);
            let slit_b_center = slit_b_nodes
                .iter()
                .copied()
                .min_by_key(|&u| (dw0[u], std::cmp::Reverse(d_rim[u])))
                .unwrap_or(seed_w);

            let d_a = unblocked_multi_bfs_dist(adj, &field.blocked, &slit_a_nodes);
            let d_b = unblocked_multi_bfs_dist(adj, &field.blocked, &slit_b_nodes);
            let delta_r: Vec<i32> = if cfg.mode == WaveMode::SingleSlit {
                // Bin the single-slit control across the exact same transverse `Δr` axis
                // defined by the two double-slit reference positions on the barrier.
                let ref_a: Vec<usize> = wall_all
                    .iter()
                    .copied()
                    .filter(|&u| d_rim[u] >= 6 && (dw1[u] as i32 - dw2[u] as i32 - target_a).abs() <= half_w)
                    .collect();
                let ref_b: Vec<usize> = wall_all
                    .iter()
                    .copied()
                    .filter(|&u| d_rim[u] >= 6 && (dw1[u] as i32 - dw2[u] as i32 - target_b).abs() <= half_w)
                    .collect();
                let ra = multi_bfs_dist(adj, &ref_a);
                let rb = multi_bfs_dist(adj, &ref_b);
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

            // Matte-black absorbing surface on the source-facing side of the wall (away from slits)
            // so the barrier absorbs incident waves instead of creating a mirror-cavity resonance.
            let open_r = cfg.slit_half_width.max(1);
            for u in 0..n {
                if !field.blocked[u]
                    && is_left[u]
                    && d_wall[u] <= 2
                    && d_a[u] >= open_r + 2
                    && d_b[u] >= open_r + 2
                {
                    field.sponge[u] = true;
                }
            }

            // 4. Coherent planar emitter strictly parallel to the Voronoi barrier (`d_wall == source_dist`
            //    on the source side `is_left`): arrives at both slits simultaneously with matched phase
            //    and amplitude — strictly coordinate-free, using only graph hop distance `d_wall`.
            let mut sources: Vec<usize> = (0..n)
                .filter(|&u| {
                    !field.blocked[u]
                        && !field.sponge[u]
                        && is_left[u]
                        && d_wall[u] == cfg.source_dist
                        && d_rim[u] >= 5
                })
                .collect();
            if sources.is_empty() {
                sources.push(p1);
            }

            screen_nodes.sort_by_key(|&u| delta_r[u]);

            let setup = WaveSetup {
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
            };
            (field, setup)
        }
    }
}

/// Apply one coherent harmonic drive tick (used in `double_slit` / `single_slit`).
pub fn drive_sources(field: &mut Field, setup: &WaveSetup, cfg: &WaveConfig) {
    if cfg.mode == WaveMode::Pulse {
        return;
    }
    let val = int_sin_q(field.ticks, cfg.source_period, cfg.source_amp);
    for &u in &setup.sources {
        field.set_displacement(u, val);
    }
}

/// Run a slit configuration on a fresh clone of `base_field` and return time-averaged
/// steady-state intensity `mean_t(amp(u, t)^2)` at every vertex.
fn measure_slit_intensity(
    graph: &Graph,
    base_field: &Field,
    setup: &WaveSetup,
    cfg: &WaveConfig,
    extra_blocked: &[usize],
) -> (Field, Vec<f64>) {
    let n = graph.len();
    let mut field = base_field.clone();
    for &u in extra_blocked {
        field.blocked[u] = true;
    }
    // Exact full-cycle steady-state window (`2 * source_period` ticks at the end of the run),
    // matching the online sliding window in `src/wasm.rs` with zero phase-beating bias.
    let win_len = (cfg.source_period * 2).max(16).min(cfg.wave_ticks);
    let steady_start = cfg.wave_ticks + 1 - win_len;
    let mut acc = vec![0.0f64; n];
    let mut samples = 0usize;
    for t in 1..=cfg.wave_ticks {
        drive_sources(&mut field, setup, cfg);
        field.step(graph);
        if t >= steady_start {
            for &u in &setup.screen_nodes {
                let a = field.amp(u) as f64;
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
    (field, acc)
}

/// Run Experiment 02 end-to-end and return `(Graph, Field, WaveSetup, WaveReport)`.
pub fn run(cfg: &WaveConfig) -> (Graph, Field, WaveSetup, WaveReport) {
    let mut graph = Graph::new(cfg.graph, cfg.seed);
    graph.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (mut field, setup) = prepare(&graph, cfg);
    let n = graph.len();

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
            // Track per-vertex peak wave energy and the tick it first arrives.
            let mut peak_e = vec![0i64; n];
            let mut peak_t = vec![0usize; n];
            let mut peak_a = vec![0i32; n];

            for t in 1..=cfg.wave_ticks {
                field.step(&graph);
                for u in 0..n {
                    let du = setup.dist_src[u];
                    let a = field.amp(u).abs();
                    // Initial velocity kick covers `du <= 1` at `t = 0`, so `q` moves at `du <= 1`
                    // on tick `t = 1` and can reach at most `du <= t` after `t` ticks.
                    if du > t && du < usize::MAX && a > max_outside_cone {
                        max_outside_cone = a;
                    }
                    // Track first arrival of peak displacement magnitude `|q1|` (cleanest wavefront marker).
                    if a > peak_a[u] {
                        peak_a[u] = a;
                        peak_t[u] = t;
                    }
                    let e = field.node_energy(&graph, u);
                    if e > peak_e[u] {
                        peak_e[u] = e;
                    }
                }
            }

            // Aggregate arrival time `t_peak(r)` and peak amplitude `A_peak(r)` across interior shells.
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
                let var_t = (ts.iter().map(|&x| (x - mean_t).powi(2)).sum::<f64>() / ts.len() as f64)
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
            // Feynman interference test on the EXACT SAME grown 3D graph:
            // 1. Both slits open -> `I_AB`
            // 2. Only Slit A open -> `I_A`
            // 3. Only Slit B open -> `I_B`
            let (final_field, i_both) = measure_slit_intensity(&graph, &field, &setup, cfg, &[]);
            let (_, i_a) = measure_slit_intensity(&graph, &field, &setup, cfg, &setup.slit_b_nodes);
            let (_, i_b) = measure_slit_intensity(&graph, &field, &setup, cfg, &setup.slit_a_nodes);
            field = final_field;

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
            let (final_field, i_single) = measure_slit_intensity(&graph, &field, &setup, cfg, &[]);
            field = final_field;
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
        }
    }

    let report = WaveReport {
        mode: cfg.mode,
        nodes: n,
        edges: graph.edge_count(),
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

    (graph, field, setup, report)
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
