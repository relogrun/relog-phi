//! Experiment 03: Living metric feedback, Shapiro delay, and wavefront lensing (`03_gravity`).
//!
//! Runs the exact same coordinate-free grown graph (`ball3d`, `D ≈ 3`) from Experiment 01
//! and the pure-integer `S³` wave field from Experiment 02, now with local field-to-graph
//! feedback enabled: edges whose relational tension `|q_u - q_v|²` exceeds `split_th` divide
//! locally (`split_edge`), densifying the graph around a localized energy core without any
//! gravity formula or metric tensor in the code.
//!
//! Orthogonal `S³` channels keep the measurement strictly clean:
//! - Channel `q2`: localized harmonic energy lump at the graph center (the test mass).
//! - Channel `q1`: planar probe wave launched across the graph from pole `p1` toward `p2`.
//!
//! A/B comparison against the exact same graph and `q2` mass core with `feedback = OFF`
//! isolates the pure metric delay `Δt(b) = t_on(b) - t_off(b)` as a function of coordinate-free
//! impact parameter `b` (bins with `< 5` detector nodes are filtered out).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::core::field::{Field, FieldConfig, TopoConfig, int_sin_q};
use crate::core::graph::{Graph, GraphConfig, NONE, TopoEvent};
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
    /// Radius in graph hops around the center for the localized `q2` energy core.
    #[serde(default = "default_mass_radius")]
    pub mass_radius: usize,
    /// Velocity kick amplitude in orthogonal channel `q2` driving the localized energy core.
    #[serde(default = "default_mass_amp")]
    pub mass_amp: i32,
    /// Oscillation period (in ticks) of the `q2` energy core.
    #[serde(default = "default_mass_period")]
    pub mass_period: usize,
    /// Ticks before launching the probe pulse so the living metric well forms locally.
    #[serde(default = "default_warmup_ticks")]
    pub warmup_ticks: usize,
    /// Ticks to evolve and track the planar `q1` probe wavefront across the detector screen.
    #[serde(default = "default_probe_ticks")]
    pub probe_ticks: usize,
    /// Velocity impulse amplitude for the planar probe wavefront in channel `q1`.
    #[serde(default = "default_probe_amp")]
    pub probe_amp: i32,
    /// Hop distance from the central Voronoi plane to the planar probe source.
    #[serde(default = "default_source_dist")]
    pub source_dist: usize,
    /// Hop distance from the central Voronoi plane to the detector screen.
    #[serde(default = "default_screen_dist")]
    pub screen_dist: usize,
    /// Optional post-probe cooldown ticks with mass drive off (tests calm `merge_edge` relaxation).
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

/// Pure-topology geometry for Experiment 03 (strictly graph indices & hop distances, zero coords).
#[derive(Clone, Debug)]
pub struct GravitySetup {
    pub center: usize,
    pub mass_nodes: Vec<usize>,
    /// Linear radial hop-profile target amplitude in `q2` for each vertex in `mass_nodes`.
    pub mass_targets: Vec<i32>,
    pub sources: Vec<usize>,
    pub screen_nodes: Vec<usize>,
    /// Coordinate-free impact parameter `b` (`0` = directly behind mass center) for each screen node.
    pub screen_b: Vec<i32>,
    /// Pinned mask (sources, screen, mass core) protected from `merge_edge` collapse.
    pub pinned: Vec<bool>,
    /// Initial graph node count before any `split_edge` densification.
    pub initial_nodes: usize,
}

/// Arrival-time profile binned by coordinate-free impact parameter `b`.
#[derive(Clone, Copy, Debug)]
pub struct ImpactBin {
    pub impact_b: i32,
    pub count: usize,
    pub t_on: f64,
    pub t_off: f64,
    /// Leading-edge arrival delay at fixed reference detector threshold (`0.25 * pk_off`).
    pub delta_t: f64,
    /// Self-normalized arrival delay (`0.25 * pk_own`, immune to uniform amplitude scaling).
    pub delta_t_norm: f64,
    /// Mean peak amplitude ratio `pk_on / pk_off` (verifies genuine delay, not attenuation).
    pub amp_ratio: f64,
    pub hop_on: f64,
    pub hop_off: f64,
}

/// Measured observables from Experiment 03.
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

/// Build the coordinate-free `Field` and `GravitySetup` on an already-grown `Graph`.
pub fn prepare(graph: &Graph, cfg: &GravityConfig) -> (Field, GravitySetup) {
    let n = graph.len();
    let adj = &graph.adj;
    let mut field = Field::new(graph, cfg.field);

    // Absorbing outer sponge on the outermost 3 hop layers from the causal frontier.
    let frontier: Vec<usize> = (0..n).filter(|&u| graph.child[u] == NONE).collect();
    let d_rim = multi_bfs_dist(adj, &frontier);
    for u in 0..n {
        if d_rim[u] <= 2 {
            field.sponge[u] = true;
        }
    }

    // Coordinate-free antipodal poles `(p1, p2)` and their exact geodesic midpoint `center`
    // so the mass core sits strictly on the shortest-path axis between `sources` and `screen`
    // with symmetric margin to the outer absorbing sponge on both sides.
    let deep = (0..n)
        .filter(|&u| d_rim[u] < usize::MAX)
        .max_by_key(|&u| (d_rim[u], adj[u].len()))
        .unwrap_or(0);
    let d_deep = bfs_dist(adj, deep);
    let p1 = (0..n)
        .filter(|&u| d_deep[u] < usize::MAX)
        .max_by_key(|&u| d_deep[u])
        .unwrap_or(0);
    let d1 = bfs_dist(adj, p1);
    let p2 = (0..n)
        .filter(|&u| d1[u] < usize::MAX)
        .max_by_key(|&u| d1[u])
        .unwrap_or(0);
    let d2 = bfs_dist(adj, p2);

    let diam = d1[p2];
    let center = (0..n)
        .filter(|&u| {
            d1[u] < usize::MAX
                && d2[u] < usize::MAX
                && d_rim[u] < usize::MAX
                && d1[u].abs_diff(d2[u]) <= 1
                && d1[u] + d2[u] <= diam + 2
        })
        .max_by_key(|&u| (d_rim[u], usize::MAX - (d1[u] + d2[u]), adj[u].len()))
        .unwrap_or(deep);
    let d_ctr = bfs_dist(adj, center);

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
    let d_mid = multi_bfs_dist(adj, &mid_nodes);

    // Localized solid energy core around `center` with a strictly hop-radial linear profile:
    // `target(r) = mass_amp * (R + 1 - r) / (R + 1)` so edge tension peaks cleanly at `r = 0..2`.
    let mut mass_nodes = Vec::new();
    let mut mass_targets = Vec::new();
    let denom = (cfg.mass_radius + 1) as i64;
    for u in 0..n {
        let r = d_ctr[u];
        if r <= cfg.mass_radius && !field.sponge[u] {
            let num = (cfg.mass_radius + 1 - r) as i64;
            let amp = ((cfg.mass_amp as i64 * num) / denom) as i32;
            mass_nodes.push(u);
            mass_targets.push(amp);
        }
    }

    // Planar probe emitter on the `p1` side and planar detector screen on the `p2` side.
    let sources: Vec<usize> = (0..n)
        .filter(|&u| !field.sponge[u] && is_left[u] && d_mid[u] == cfg.source_dist && d_rim[u] >= 3)
        .collect();
    let screen_nodes: Vec<usize> = (0..n)
        .filter(|&u| {
            !field.sponge[u]
                && !is_left[u]
                && !is_mid[u]
                && d_mid[u] == cfg.screen_dist
                && d_rim[u] >= 3
        })
        .collect();

    // Coordinate-free impact parameter `b(u) = d_ctr(u) - min_screen(d_ctr)`.
    let min_dc = screen_nodes
        .iter()
        .map(|&u| d_ctr[u])
        .min()
        .unwrap_or(0);
    let screen_b: Vec<i32> = screen_nodes
        .iter()
        .map(|&u| (d_ctr[u].saturating_sub(min_dc)) as i32)
        .collect();

    let mut pinned = vec![false; n];
    for &u in &mass_nodes {
        pinned[u] = true;
    }
    for &u in &sources {
        pinned[u] = true;
    }
    for &u in &screen_nodes {
        pinned[u] = true;
    }

    let setup = GravitySetup {
        center,
        mass_nodes,
        mass_targets,
        sources,
        screen_nodes,
        screen_b,
        pinned,
        initial_nodes: n,
    };
    (field, setup)
}

/// Drive one tick of the localized soft `q2` potential core on `mass_nodes` (pure-integer
/// damped restoring force ramped linearly over `mass_period` ticks). Strictly orthogonal to the
/// `q1` probe channel — `mass_nodes` remain 100% transparent to `q1`, while outside the core
/// `q2(r) ~ M/r` forms a self-saturating `|∇q2|² ~ M²/r⁴` localized tension well.
pub fn drive_mass_core(field: &mut Field, setup: &GravitySetup, cfg: &GravityConfig, tick: usize) {
    if cfg.mass_amp == 0 {
        return;
    }
    let ramp = cfg.mass_period.max(1);
    for (&u, &base_amp) in setup.mass_nodes.iter().zip(setup.mass_targets.iter()) {
        if u < field.len() {
            let target = if tick + 1 < ramp {
                ((base_amp as i64 * (tick + 1) as i64) / ramp as i64) as i32
            } else {
                base_amp
            };
            let q2 = field.channel_amp(u, 2);
            let v2 = field.v[u][2];
            let kick = (target - q2) / 6 - v2 / 4;
            field.kick_channel_velocity(u, 2, kick);
        }
    }
}

/// Drive one tick of the 8-tick half-sine planar probe pulse in channel `q1` (`pt = 0..8`).
/// Pure-integer, weak linear test ray so the probe never self-splits below `split_th`.
pub fn drive_probe_pulse(field: &mut Field, setup: &GravitySetup, cfg: &GravityConfig, pt: usize) {
    if pt >= 8 {
        return;
    }
    let kick = int_sin_q(pt + 1, 18, cfg.probe_amp);
    for &u in &setup.sources {
        if u < field.len() {
            field.kick_channel_velocity(u, 1, kick);
        }
    }
}

fn remap_indices(list: &mut [usize], drop: usize, moved_last: usize) {
    if drop == moved_last {
        return;
    }
    for idx in list.iter_mut() {
        if *idx == moved_last {
            *idx = drop;
        }
    }
}

/// Update `GravitySetup` vertex indices after `TopoEvent`s (keeps pinned indices exact under merges).
pub fn apply_setup_events(setup: &mut GravitySetup, events: &[TopoEvent]) {
    for &ev in events {
        match ev {
            TopoEvent::Split { .. } => {
                setup.pinned.push(false);
            }
            TopoEvent::Merge { drop, moved_last, .. } => {
                setup.pinned.swap_remove(drop);
                if setup.center == moved_last {
                    setup.center = drop;
                }
                remap_indices(&mut setup.mass_nodes, drop, moved_last);
                remap_indices(&mut setup.sources, drop, moved_last);
                remap_indices(&mut setup.screen_nodes, drop, moved_last);
            }
        }
    }
}

struct RunTrace {
    graph: Graph,
    field: Field,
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
    mut graph: Graph,
    mut field: Field,
    mut setup: GravitySetup,
    cfg: &GravityConfig,
    topo: &TopoConfig,
) -> RunTrace {
    let mut splits_total = 0usize;
    let mut merges_total = 0usize;
    let mut peak_nodes = graph.len();

    // 1. Warmup: localized `q2` mass core forms its self-saturating metric well locally.
    for t in 0..cfg.warmup_ticks {
        drive_mass_core(&mut field, &setup, cfg, t);
        let evs = field.step_coupled(&mut graph, topo, Some(&setup.pinned));
        for &ev in &evs {
            match ev {
                TopoEvent::Split { .. } => splits_total += 1,
                TopoEvent::Merge { .. } => merges_total += 1,
            }
        }
        apply_setup_events(&mut setup, &evs);
        peak_nodes = peak_nodes.max(graph.len());
    }

    // Measure shortest-path hop distance from planar `sources` to every `screen_node` on the live graph.
    let d_src_live = multi_bfs_dist(&graph.adj, &setup.sources);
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

    // 2. Launch weak planar `q1` probe pulse and record `q1(t)` at every screen vertex.
    let s_len = setup.screen_nodes.len();
    let mut peak_a = vec![0i32; s_len];
    let mut traces = vec![vec![0i32; cfg.probe_ticks]; s_len];

    for pt in 0..cfg.probe_ticks {
        drive_probe_pulse(&mut field, &setup, cfg, pt);
        drive_mass_core(&mut field, &setup, cfg, cfg.warmup_ticks + pt);
        let evs = field.step_coupled(&mut graph, topo, Some(&setup.pinned));
        for &ev in &evs {
            match ev {
                TopoEvent::Split { .. } => splits_total += 1,
                TopoEvent::Merge { .. } => merges_total += 1,
            }
        }
        apply_setup_events(&mut setup, &evs);
        peak_nodes = peak_nodes.max(graph.len());

        for (idx, &u) in setup.screen_nodes.iter().enumerate() {
            let a = field.amp(u);
            traces[idx][pt] = a;
            if a > peak_a[idx] {
                peak_a[idx] = a;
            }
        }
    }

    // 3. Optional cooldown phase (mass drive OFF, exact same configured `field.keep_bulk_q`
    //    with zero hidden damping overrides — energy radiates into the outer sponge / gentle
    //    configured dissipation while calm redundant edges collapse back via `merge_edge`).
    for _ in 0..cfg.cool_ticks {
        let evs = field.step_coupled(&mut graph, topo, Some(&setup.pinned));
        for &ev in &evs {
            match ev {
                TopoEvent::Split { .. } => splits_total += 1,
                TopoEvent::Merge { .. } => merges_total += 1,
            }
        }
        apply_setup_events(&mut setup, &evs);
        peak_nodes = peak_nodes.max(graph.len());
    }

    RunTrace {
        graph,
        field,
        setup,
        traces,
        peak_a,
        hop_dist,
        peak_nodes,
        splits_total,
        merges_total,
    }
}

/// Run Experiment 03 end-to-end (living metric vs exact `feedback = OFF` control on the same graph).
pub fn run(cfg: &GravityConfig) -> (Graph, Field, GravitySetup, GravityReport) {
    let mut g_base = Graph::new(cfg.graph, cfg.seed);
    g_base.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (f_base, setup_base) = prepare(&g_base, cfg);

    // Control run: exact same graph, exact same `q2` mass core, topology feedback OFF.
    let ctrl_topo = TopoConfig {
        allow_split: false,
        allow_merge: false,
        ..cfg.topo
    };
    let ctrl = run_single(
        g_base.clone(),
        f_base.clone(),
        setup_base.clone(),
        cfg,
        &ctrl_topo,
    );

    // Active run: configured `cfg.topo` (e.g. `allow_split = true`, optional `allow_merge = true`).
    let active = if cfg.topo.is_active() {
        run_single(g_base, f_base, setup_base, cfg, &cfg.topo)
    } else {
        RunTrace {
            graph: ctrl.graph.clone(),
            field: ctrl.field.clone(),
            setup: ctrl.setup.clone(),
            traces: ctrl.traces.clone(),
            peak_a: ctrl.peak_a.clone(),
            hop_dist: ctrl.hop_dist.clone(),
            peak_nodes: ctrl.peak_nodes,
            splits_total: 0,
            merges_total: 0,
        }
    };

    // Group detector nodes by coordinate-free impact parameter `b` (`c >= MIN_BIN_NODES`).
    let mut bins: BTreeMap<i32, (f64, f64, f64, f64, f64, f64, usize)> = BTreeMap::new();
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
        let e = bins.entry(b).or_insert((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
        e.0 += t_on_ref;
        e.1 += t_off;
        e.2 += t_on_norm - t_off;
        e.3 += pk_on / pk_off;
        e.4 += active.hop_dist[idx];
        e.5 += ctrl.hop_dist[idx];
        e.6 += 1;
    }

    let impact_bins: Vec<ImpactBin> = bins
        .into_iter()
        .filter(|&(_, (_, _, _, _, _, _, c))| c >= MIN_BIN_NODES)
        .map(|(b, (son, soff, dnorm, arat, hon, hoff, c))| {
            let cf = c as f64;
            let t_on = son / cf;
            let t_off = soff / cf;
            ImpactBin {
                impact_b: b,
                count: c,
                t_on,
                t_off,
                delta_t: t_on - t_off,
                delta_t_norm: dnorm / cf,
                amp_ratio: arat / cf,
                hop_on: hon / cf,
                hop_off: hoff / cf,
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
        final_nodes: active.graph.len(),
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

    (active.graph, active.field, active.setup, report)
}
