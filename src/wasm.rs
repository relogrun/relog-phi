//! Minimal zero-dependency `wasm32` FFI bridge for `relog-phi v0.2.1`.
//!
//! IMPORTANT: All 3D coordinates (`pos`) in this module exist STRICTLY for visual
//! projection on screen. They are NEVER read by `src/core/graph.rs` or `src/core/field.rs`,
//! which remain 100% coordinate-free and integer-only.

use std::cell::RefCell;

use std::collections::BTreeMap;

use crate::core::field::{Field, FieldConfig};
use crate::core::graph::{Graph, GraphConfig, SeedShape, NONE};
use crate::experiments::exp_01_metric::{self, MetricReport};
use crate::experiments::exp_02_waves::{self, WaveConfig, WaveMode, WaveSetup};

struct WaveSim {
    cfg: WaveConfig,
    field: Field,
    /// Companion fields for live online Feynman interference (`I_A` and `I_B`) in `DoubleSlit`.
    field_a: Option<Field>,
    field_b: Option<Field>,
    setup: WaveSetup,
    /// Normalized signed wave amplitude in `[-1, 1]` for live rendering.
    vis_amp: Vec<f32>,
    /// Smoothed running intensity envelope in `[0, 1]` (highlights interference beams).
    vis_int: Vec<f32>,
    /// Ring-buffer sliding window over exactly `win_len` ticks (`2 * source_period`) for
    /// phase-unbiased online detector intensities `I_AB`, `I_A`, `I_B`.
    win_len: usize,
    win_pos: usize,
    ring_ab: Vec<f64>,
    ring_a: Vec<f64>,
    ring_b: Vec<f64>,
    sum_ab: Vec<f64>,
    sum_a: Vec<f64>,
    sum_b: Vec<f64>,
    /// Live light-cone check (must remain `0`).
    max_outside_cone: i32,
    /// Local pulse cycle counter (for smooth repeating pulse visualization).
    cycle_tick: usize,
    /// Live summary stats (`c`, `r2_c`, `max_ratio`, `min_ratio`, `visibility`).
    speed_c: f32,
    speed_r2: f32,
    max_ratio: f32,
    min_ratio: f32,
    visibility: f32,
    /// Live detector interference curve `[dr0, ratio0, dr1, ratio1, ...]`.
    screen_profile: Vec<f32>,
    /// Read-only equatorial slice plane `[nx, ny, nz, d]` (`|dot(p, n) - d| <= sliceHalf`)
    /// passing strictly through both slits without rotating `pos` during live growth.
    slice_plane: [f32; 4],
    has_signal: bool,
}

struct SimState {
    graph: Graph,
    /// Read-only visual 3D layout `[x0, y0, z0, x1, y1, z1, ...]` (NEVER fed back to `graph`).
    pos: Vec<f32>,
    /// Visual vertex flags:
    /// - Metric mode: `0 = interior`, `1 = active frontier`, `2 = top-rank anchor`, `3 = center`.
    /// - Wave mode: `0 = normal`, `1 = barrier wall`, `2 = source`, `3 = detector screen`, `4 = open slit`.
    vkind: Vec<u8>,
    /// Flat undirected edge index pairs `[u0, v0, u1, v1, ...]` for fast canvas/WebGL rendering.
    edges: Vec<u32>,
    /// Target node cap for interactive growth.
    target_nodes: usize,
    /// Latest live metrics buffer (`[0..12]`).
    metrics: [f32; 12],
    /// Visual bounding radius (smoothed for camera auto-zoom).
    vis_radius: f32,
    /// Pending wave config while `Grow -> Wave` is still growing from 7 points.
    pending_wave: Option<WaveConfig>,
    /// Active wave simulation state (when running Experiment 02).
    wave: Option<WaveSim>,
}

thread_local! {
    static SIM: RefCell<Option<SimState>> = const { RefCell::new(None) };
}

fn preset_config(preset_id: u32) -> (GraphConfig, usize) {
    match preset_id {
        0 => (GraphConfig::flat_3d(), 3500),
        1 => (GraphConfig::flat_2d(), 1800),
        2 => (GraphConfig::tube_1d(), 450),
        3 => (GraphConfig::hyperbolic(), 3500),
        _ => (GraphConfig::flat_3d(), 3500),
    }
}

fn init_state(cfg: GraphConfig, seed: u32, target_nodes: usize) -> SimState {
    let graph = Graph::new(cfg, seed);
    let pos = match cfg.seed_shape {
        SeedShape::Ball3d => vec![
            0.0,  1.0,  0.0, // 0: +Y pole
            0.0, -1.0,  0.0, // 1: -Y pole
            1.0,  0.0,  0.0, // 2: +X eq
            0.0,  0.0,  1.0, // 3: +Z eq
           -1.0,  0.0,  0.0, // 4: -X eq
            0.0,  0.0, -1.0, // 5: -Z eq
            0.0,  0.0,  0.0, // 6: solid center
        ],
        SeedShape::Disk2d => {
            let mut p = Vec::with_capacity(21);
            for k in 0..6 {
                let ang = (k as f32) * core::f32::consts::TAU / 6.0;
                p.push(ang.cos());
                p.push(ang.sin());
                p.push(0.0);
            }
            p.extend_from_slice(&[0.0, 0.0, 0.0]);
            p
        }
    };
    let mut state = SimState {
        graph,
        pos,
        vkind: Vec::new(),
        edges: Vec::new(),
        target_nodes: target_nodes.clamp(50, 100_000),
        metrics: [0.0; 12],
        vis_radius: 1.2,
        pending_wave: None,
        wave: None,
    };
    state.sync_visual_buffers();
    state.refresh_metrics();
    state
}

impl SimState {
    /// Place any newly born vertices (`old_n..new_n`) into visual 3D space based ONLY
    /// on their existing neighbors' visual positions.
    fn place_new_vertices(&mut self, old_n: usize) {
        let new_n = self.graph.len();
        if new_n <= old_n {
            return;
        }
        self.pos.resize(new_n * 3, 0.0);

        let is_disk = self.graph.config.seed_shape == SeedShape::Disk2d;
        for u in old_n..new_n {
            let par = self.graph.parent[u];
            // Check if `u` is a causal extrusion child (`parent[u]` has `child[parent] == u`).
            let is_extruded = par != NONE && self.graph.child[par] == u;
            if is_extruded && par < old_n {
                let px = self.pos[par * 3];
                let py = self.pos[par * 3 + 1];
                let pz = if is_disk { 0.0 } else { self.pos[par * 3 + 2] };
                let r = (px * px + py * py + pz * pz).sqrt();
                let (dx, dy, dz) = if r > 1e-4 {
                    (px / r, py / r, pz / r)
                } else {
                    (0.0, 1.0, 0.0)
                };
                // Tiny deterministic jitter from vertex index to break exact degeneracy.
                let h = ((u as u32).wrapping_mul(2654435761) >> 24) as f32 / 255.0 - 0.5;
                self.pos[u * 3] = px + dx * 0.95 + h * 0.06;
                self.pos[u * 3 + 1] = py + dy * 0.95 - h * 0.04;
                self.pos[u * 3 + 2] = if is_disk { 0.0 } else { pz + dz * 0.95 + h * 0.05 };
            } else {
                // Split vertex: average already-placed neighbors and nudge slightly outward.
                let (mut sx, mut sy, mut sz, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &v in &self.graph.adj[u] {
                    if v < u {
                        sx += self.pos[v * 3];
                        sy += self.pos[v * 3 + 1];
                        sz += if is_disk { 0.0 } else { self.pos[v * 3 + 2] };
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    sx /= cnt;
                    sy /= cnt;
                    sz /= cnt;
                    let r = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-4);
                    self.pos[u * 3] = sx * (1.0 + 0.08 / r);
                    self.pos[u * 3 + 1] = sy * (1.0 + 0.08 / r);
                    self.pos[u * 3 + 2] = if is_disk { 0.0 } else { sz * (1.0 + 0.08 / r) };
                }
            }
        }
    }

    /// Fast `O(E)` local spring relaxation for clean visual 3D geometry (rest edge length = `1.0`).
    /// For 1D tube (`max_rank == Some(0)`), adds a gentle axial drift so the cylinder unrolls cleanly.
    fn relax_visual_layout(&mut self, iters: usize) {
        let n = self.graph.len();
        if n <= 7 {
            return;
        }
        let is_tube = self.graph.config.max_rank == Some(0);
        let is_disk = self.graph.config.seed_shape == SeedShape::Disk2d;
        let is_hyp = self.graph.config.max_rank.is_none();
        let mut fx = vec![0.0f32; n];
        let mut fy = vec![0.0f32; n];
        let mut fz = vec![0.0f32; n];

        for _ in 0..iters {
            fx.fill(0.0);
            fy.fill(0.0);
            fz.fill(0.0);

            // Edge springs with rest length `1.0` + short-range repulsion when edges compress.
            for u in 0..n {
                let ux = self.pos[u * 3];
                let uy = self.pos[u * 3 + 1];
                let uz = self.pos[u * 3 + 2];
                for &v in &self.graph.adj[u] {
                    if v <= u {
                        continue;
                    }
                    let dx = self.pos[v * 3] - ux;
                    let dy = self.pos[v * 3 + 1] - uy;
                    let dz = self.pos[v * 3 + 2] - uz;
                    let d2 = dx * dx + dy * dy + dz * dz + 1e-5;
                    let d = d2.sqrt();
                    let stretch = (d - 1.0) / d;
                    let k = 0.24;
                    let sx = dx * stretch * k;
                    let sy = dy * stretch * k;
                    let sz = dz * stretch * k;
                    fx[u] += sx;
                    fy[u] += sy;
                    fz[u] += sz;
                    fx[v] -= sx;
                    fy[v] -= sy;
                    fz[v] -= sz;
                }
            }

            // Gentle radial expansion on active frontier keeps closed shells inflated without
            // imposing any coordinate grid; for 1D tube, gentle centered X unroll separates rings visually.
            let dgen = self.graph.diag_gen();
            let mid_gen = if is_tube {
                dgen.iter().copied().max().unwrap_or(0) as f32 * 0.5
            } else {
                0.0
            };
            for u in 0..n {
                if !is_tube && u == 6 {
                    // Pin solid center near origin so closed shells don't drift off-screen.
                    self.pos[u * 3] = 0.0;
                    self.pos[u * 3 + 1] = 0.0;
                    self.pos[u * 3 + 2] = 0.0;
                    continue;
                }
                if is_tube {
                    let target_x = (dgen[u] as f32 - mid_gen) * 0.85;
                    fx[u] += (target_x - self.pos[u * 3]) * 0.08;
                } else if !is_hyp && self.graph.child[u] == NONE {
                    let ux = self.pos[u * 3];
                    let uy = self.pos[u * 3 + 1];
                    let uz = if is_disk { 0.0 } else { self.pos[u * 3 + 2] };
                    let r = (ux * ux + uy * uy + uz * uz).sqrt().max(1e-4);
                    let target_r = (dgen[u] as f32) * 0.92;
                    let push = ((target_r - r) * 0.05).clamp(-0.15, 0.25);
                    fx[u] += (ux / r) * push;
                    fy[u] += (uy / r) * push;
                    if !is_disk {
                        fz[u] += (uz / r) * push;
                    }
                }
                if is_disk {
                    fz[u] = 0.0;
                }

                // Clamp step size for unconditional visual stability.
                let fmag = (fx[u] * fx[u] + fy[u] * fy[u] + fz[u] * fz[u]).sqrt();
                let scale = if fmag > 0.35 { 0.35 / fmag } else { 1.0 };
                self.pos[u * 3] += fx[u] * scale;
                self.pos[u * 3 + 1] += fy[u] * scale;
                self.pos[u * 3 + 2] = if is_disk { 0.0 } else { self.pos[u * 3 + 2] + fz[u] * scale };
            }
        }

        // Re-center bounding box around origin (for clean camera rotation in 1D/cone/3D).
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        for u in 0..n {
            cx += self.pos[u * 3];
            cy += self.pos[u * 3 + 1];
            cz += self.pos[u * 3 + 2];
        }
        let inv_n = 1.0 / n as f32;
        cx *= inv_n;
        cy *= inv_n;
        cz *= inv_n;
        let mut max_r2 = 1.0f32;
        for u in 0..n {
            let x = self.pos[u * 3] - cx;
            let y = self.pos[u * 3 + 1] - cy;
            let z = self.pos[u * 3 + 2] - cz;
            self.pos[u * 3] = x;
            self.pos[u * 3 + 1] = y;
            self.pos[u * 3 + 2] = z;
            let r2 = x * x + y * y + z * z;
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
        let target_rad = max_r2.sqrt().max(1.2);
        self.vis_radius += (target_rad - self.vis_radius) * 0.25;
    }

    fn sync_visual_buffers(&mut self) {
        let n = self.graph.len();
        self.vkind.clear();
        self.vkind.reserve(n);
        let top_r = self.graph.config.max_rank.unwrap_or(255);
        for u in 0..n {
            let k = if u == 6 {
                3u8
            } else if self.graph.child[u] == NONE {
                if self.graph.rank[u] == top_r && top_r > 0 {
                    2u8
                } else {
                    1u8
                }
            } else {
                0u8
            };
            self.vkind.push(k);
        }

        self.edges.clear();
        for u in 0..n {
            for &v in &self.graph.adj[u] {
                if v > u {
                    self.edges.push(u as u32);
                    self.edges.push(v as u32);
                }
            }
        }
    }

    fn refresh_metrics(&mut self) {
        let r: MetricReport = exp_01_metric::measure_metric(&self.graph);
        self.metrics = [
            r.nodes as f32,
            r.edges as f32,
            r.ticks as f32,
            r.dim as f32,
            r.r2_s as f32,
            r.beta_flux as f32,
            r.r2_flux as f32,
            r.shell_gen_exp as f32,
            r.diameter as f32,
            r.max_edge_gen_gap as f32,
            r.deg_max as f32,
            self.vis_radius,
        ];
    }
}

/// Initialize simulator from a built-in preset (`0=Flat 3D, 1=Flat 2D, 2=1D tube, 3=Hyperbolic`).
#[unsafe(no_mangle)]
pub extern "C" fn sim_init_preset(preset_id: u32, seed: u32, target_nodes: u32) {
    let (cfg, def_n) = preset_config(preset_id);
    let n = if target_nodes == 0 { def_n } else { target_nodes as usize };
    SIM.with(|cell| {
        *cell.borrow_mut() = Some(init_state(cfg, seed, n));
    });
}

/// Initialize simulator with explicit `GraphConfig` integer fields
/// (`seed_shape: 0=ball3d, 1=disk2d`; `max_rank < 0` => `None`).
#[unsafe(no_mangle)]
pub extern "C" fn sim_init_custom(
    seed_shape: u32,
    max_rank: i32,
    top_splits: u32,
    spread_passes: u32,
    edge_flips: u32,
    flip_passes: u32,
    mature_age: u32,
    seed: u32,
    target_nodes: u32,
) {
    let cfg = GraphConfig {
        seed_shape: if seed_shape == 1 { SeedShape::Disk2d } else { SeedShape::Ball3d },
        max_rank: if max_rank < 0 { None } else { Some((max_rank as u8).min(4)) },
        top_splits: (top_splits as u8).min(8),
        spread_passes: (spread_passes as u8).min(12),
        edge_flips: edge_flips != 0,
        flip_passes: (flip_passes as u8).min(12),
        mature_age: (mature_age as u8).clamp(2, 20),
    };
    let n = if target_nodes == 0 { 6000 } else { (target_nodes as usize).clamp(50, 100_000) };
    SIM.with(|cell| {
        *cell.borrow_mut() = Some(init_state(cfg, seed, n));
    });
}

/// Advance the automaton by `n_ticks` autonomous steps, update visual layout,
/// and return `1` if still growing (`nodes < target_nodes`), `0` once reached.
#[unsafe(no_mangle)]
pub extern "C" fn sim_step(n_ticks: u32, recompute_metrics: u32) -> u32 {
    SIM.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(state) = borrow.as_mut() else {
            return 0;
        };
        let mut grew = false;
        for _ in 0..n_ticks {
            if state.graph.len() >= state.target_nodes {
                break;
            }
            let old_n = state.graph.len();
            state.graph.step(state.target_nodes);
            state.place_new_vertices(old_n);
            grew = true;
        }
        state.relax_visual_layout(if grew { 3 } else { 1 });
        if grew {
            state.sync_visual_buffers();
        }
        if recompute_metrics != 0 {
            state.refresh_metrics();
        } else {
            state.metrics[0] = state.graph.len() as f32;
            state.metrics[1] = state.graph.edge_count() as f32;
            state.metrics[2] = state.graph.ticks as f32;
            state.metrics[11] = state.vis_radius;
        }
        if state.graph.len() < state.target_nodes { 1 } else { 0 }
    })
}

/// Force an immediate metric recomputation (BFS `D`, discrete Laplace `Flux`, `N_shell`).
#[unsafe(no_mangle)]
pub extern "C" fn sim_measure() {
    SIM.with(|cell| {
        if let Some(state) = cell.borrow_mut().as_mut() {
            state.refresh_metrics();
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_node_count() -> u32 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(0, |s| s.graph.len() as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_edge_count() -> u32 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(0, |s| (s.edges.len() / 2) as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_pos_ptr() -> *const f32 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(core::ptr::null(), |s| s.pos.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_vkind_ptr() -> *const u8 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(core::ptr::null(), |s| s.vkind.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn sim_edges_ptr() -> *const u32 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(core::ptr::null(), |s| s.edges.as_ptr()))
}

/// Pointer to 12 `f32` live metrics:
/// `[0]=nodes, [1]=edges, [2]=ticks, [3]=dim, [4]=r2_s, [5]=beta_flux,
///  [6]=r2_flux, [7]=shell_gen_exp, [8]=diameter, [9]=max_edge_gen_gap,
///  [10]=deg_max, [11]=vis_radius`.
#[unsafe(no_mangle)]
pub extern "C" fn sim_metrics_ptr() -> *const f32 {
    SIM.with(|cell| cell.borrow().as_ref().map_or(core::ptr::null(), |s| s.metrics.as_ptr()))
}

// ---------------------------------------------------------------------------
// Experiment 02 (`v0.2.0`): Pure-integer `S³` waves on the grown metric
// ---------------------------------------------------------------------------

impl SimState {
    /// Compute the read-only equatorial slice plane `[nx, ny, nz, d]` passing strictly
    /// through both slits (for `grow_live`, keeps `self.pos` completely untouched so there
    /// is zero visual jump when growth hands over to waves; for `grow_live == false`, also
    /// rotates `self.pos` into canonical front-facing `(X, Y, Z)` alignment).
    fn setup_slit_projection(&mut self, setup: &WaveSetup, rotate_pos: bool) -> [f32; 4] {
        if setup.sources.is_empty() || setup.screen_nodes.is_empty() {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let n = self.graph.len();
        let mean_pos = |nodes: &[usize], pos: &[f32]| -> [f32; 3] {
            let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
            for &u in nodes {
                x += pos[u * 3];
                y += pos[u * 3 + 1];
                z += pos[u * 3 + 2];
            }
            let inv = 1.0 / (nodes.len().max(1) as f32);
            [x * inv, y * inv, z * inv]
        };
        let norm3 = |v: [f32; 3]| -> [f32; 3] {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if l > 1e-5 { [v[0] / l, v[1] / l, v[2] / l] } else { [1.0, 0.0, 0.0] }
        };
        let dot3 = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
        let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };

        let c_src = mean_pos(&setup.sources, &self.pos);
        let c_scr = mean_pos(&setup.screen_nodes, &self.pos);
        let c_origin = if !setup.slit_a_nodes.is_empty() && !setup.slit_b_nodes.is_empty() {
            let ca = mean_pos(&setup.slit_a_nodes, &self.pos);
            let cb = mean_pos(&setup.slit_b_nodes, &self.pos);
            [0.5 * (ca[0] + cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2])]
        } else if !setup.slit_a_nodes.is_empty() {
            mean_pos(&setup.slit_a_nodes, &self.pos)
        } else if !setup.wall_nodes.is_empty() {
            mean_pos(&setup.wall_nodes, &self.pos)
        } else {
            [0.0, 0.0, 0.0]
        };

        let ux = norm3([c_scr[0] - c_src[0], c_scr[1] - c_src[1], c_scr[2] - c_src[2]]);

        let raw_y = if !setup.slit_a_nodes.is_empty() && !setup.slit_b_nodes.is_empty() {
            let ca = mean_pos(&setup.slit_a_nodes, &self.pos);
            let cb = mean_pos(&setup.slit_b_nodes, &self.pos);
            [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]]
        } else if ux[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let proj = dot3(raw_y, ux);
        let orth_y = [raw_y[0] - proj * ux[0], raw_y[1] - proj * ux[1], raw_y[2] - proj * ux[2]];
        let uy = if dot3(orth_y, orth_y) > 1e-6 {
            norm3(orth_y)
        } else if ux[1].abs() < 0.9 {
            norm3(cross3([0.0, 1.0, 0.0], ux))
        } else {
            norm3(cross3([0.0, 0.0, 1.0], ux))
        };
        let uz = norm3(cross3(ux, uy));

        if !rotate_pos {
            return [uz[0], uz[1], uz[2], dot3(c_origin, uz)];
        }

        let mut max_r2 = 1.0f32;
        for u in 0..n {
            let px = self.pos[u * 3] - c_origin[0];
            let py = self.pos[u * 3 + 1] - c_origin[1];
            let pz = self.pos[u * 3 + 2] - c_origin[2];
            let rx = px * ux[0] + py * ux[1] + pz * ux[2];
            let ry = px * uy[0] + py * uy[1] + pz * uy[2];
            let rz = px * uz[0] + py * uz[1] + pz * uz[2];
            self.pos[u * 3] = rx;
            self.pos[u * 3 + 1] = ry;
            self.pos[u * 3 + 2] = rz;
            let r2 = rx * rx + ry * ry + rz * rz;
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
        self.vis_radius = max_r2.sqrt().max(1.2);
        [0.0, 0.0, 1.0, 0.0]
    }

    fn activate_wave(&mut self, wcfg: WaveConfig, seamless: bool) {
        if !seamless {
            self.relax_visual_layout(16);
        }
        self.sync_visual_buffers();

        let (field, setup) = exp_02_waves::prepare(&self.graph, &wcfg);
        let slice_plane = if wcfg.mode != WaveMode::Pulse {
            self.setup_slit_projection(&setup, !seamless)
        } else {
            [0.0, 0.0, 1.0, 0.0]
        };

        // Tag read-only visual vertex roles (`0=normal, 1=wall, 2=source, 3=screen, 4=open slit`).
        let n = self.graph.len();
        self.vkind.fill(0);
        for &u in &setup.wall_nodes {
            if u < n {
                self.vkind[u] = 1;
            }
        }
        for &u in &setup.screen_nodes {
            if u < n {
                self.vkind[u] = 3;
            }
        }
        for &u in &setup.sources {
            if u < n {
                self.vkind[u] = 2;
            }
        }
        for &u in &setup.slit_a_nodes {
            if u < n {
                self.vkind[u] = 4;
            }
        }
        for &u in &setup.slit_b_nodes {
            if u < n {
                self.vkind[u] = 4;
            }
        }

        let (max_leak, speed_c, speed_r2, field_a, field_b, has_signal) = match wcfg.mode {
            WaveMode::Pulse => {
                let (_, _, _, r) = exp_02_waves::run(&wcfg);
                (r.max_outside_cone, r.wave_speed_c as f32, r.speed_r2 as f32, None, None, true)
            }
            WaveMode::SingleSlit => (0, 0.0, 0.0, None, None, false),
            WaveMode::DoubleSlit => {
                let mut fa = field.clone();
                for &u in &setup.slit_b_nodes {
                    fa.blocked[u] = true;
                }
                let mut fb = field.clone();
                for &u in &setup.slit_a_nodes {
                    fb.blocked[u] = true;
                }
                (0, 0.0, 0.0, Some(fa), Some(fb), false)
            }
        };

        let s_len = setup.screen_nodes.len();
        let win_len = (wcfg.source_period * 2).max(16);
        self.wave = Some(WaveSim {
            cfg: wcfg,
            field,
            field_a,
            field_b,
            setup,
            vis_amp: vec![0.0; n],
            vis_int: vec![0.0; n],
            win_len,
            win_pos: 0,
            ring_ab: vec![0.0; s_len * win_len],
            ring_a: vec![0.0; s_len * win_len],
            ring_b: vec![0.0; s_len * win_len],
            sum_ab: vec![0.0; s_len],
            sum_a: vec![0.0; s_len],
            sum_b: vec![0.0; s_len],
            max_outside_cone: max_leak,
            cycle_tick: 0,
            speed_c,
            speed_r2,
            max_ratio: 1.0,
            min_ratio: 1.0,
            visibility: 0.0,
            screen_profile: Vec::new(),
            slice_plane,
            has_signal,
        });
        self.pending_wave = None;
        self.sync_wave_visuals();
    }

    fn sync_wave_visuals(&mut self) {
        let n = self.graph.len();
        if let Some(ws) = self.wave.as_mut() {
            let inv_amp = 1.0 / (ws.cfg.source_amp.max(100) as f32);
            let is_pulse = ws.cfg.mode == WaveMode::Pulse;
            for u in 0..n {
                // Read-only display exposure for canvas contrast (never feeds back into physics).
                let gain = if is_pulse { 4.5 } else { 6.5 };
                let raw = ws.field.amp(u) as f32 * inv_amp * gain;
                let a = raw.tanh();
                ws.vis_amp[u] = a;
                let inst = (a * a).min(1.0);
                ws.vis_int[u] = ws.vis_int[u] * 0.94 + inst * 0.06;
            }
            self.metrics = [
                n as f32,
                self.graph.edge_count() as f32,
                ws.field.ticks as f32,
                ws.max_outside_cone as f32,
                ws.speed_c,
                ws.speed_r2,
                ws.max_ratio,
                ws.min_ratio,
                ws.visibility,
                1.0, // phase = wave
                if ws.has_signal { 1.0 } else { 0.0 },
                self.vis_radius,
            ];
        } else {
            self.metrics = [
                n as f32,
                self.graph.edge_count() as f32,
                self.graph.ticks as f32,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                0.0,
                0.0, // phase = growing
                0.0,
                self.vis_radius,
            ];
        }
    }
}

/// Initialize Experiment 02 (`waves`) strictly on the grown `D ≈ 3` metric (`ball3d`):
/// - `mode_id`: `0 = Pulse`, `1 = DoubleSlit`, `2 = SingleSlit`.
/// - `grow_live`: `0 = start on already-grown metric`, `1 = visibly grow from 7 points then launch waves`.
#[unsafe(no_mangle)]
pub extern "C" fn wave_init(
    mode_id: u32,
    target_nodes: u32,
    seed: u32,
    stiffness_q: i32,
    keep_bulk_q: i32,
    keep_rim_q: i32,
    source_period: u32,
    source_amp: i32,
    slit_sep: u32,
    slit_half_width: u32,
    screen_dist: u32,
    source_dist: u32,
    grow_live: u32,
) {
    let mode = match mode_id {
        0 => WaveMode::Pulse,
        2 => WaveMode::SingleSlit,
        _ => WaveMode::DoubleSlit,
    };
    let graph_cfg = GraphConfig::flat_3d();
    let n_target = (target_nodes as usize).clamp(200, 60_000);
    let wcfg = WaveConfig {
        mode,
        seed,
        target_nodes: n_target,
        max_ticks: 800,
        graph: graph_cfg,
        field: FieldConfig {
            stiffness_q: stiffness_q.clamp(64, 4096),
            keep_bulk_q: keep_bulk_q.clamp(2048, 4096),
            keep_rim_q: keep_rim_q.clamp(0, 4096),
        },
        wave_ticks: if mode == WaveMode::Pulse { 64 } else { 240 },
        source_period: (source_period as usize).clamp(4, 120),
        source_amp: source_amp.clamp(100, 32_000),
        slit_sep: (slit_sep as usize).clamp(2, 40),
        slit_half_width: (slit_half_width as usize).min(6),
        screen_dist: (screen_dist as usize).clamp(2, 40),
        source_dist: (source_dist as usize).clamp(2, 40),
    };

    let mut state = init_state(graph_cfg, seed, n_target);
    if grow_live != 0 {
        state.pending_wave = Some(wcfg);
        state.sync_wave_visuals();
    } else {
        for _ in 0..wcfg.max_ticks {
            if state.graph.len() >= n_target {
                break;
            }
            let old_n = state.graph.len();
            state.graph.step(n_target);
            state.place_new_vertices(old_n);
            if state.graph.ticks % 6 == 0 {
                state.relax_visual_layout(1);
            }
        }
        state.activate_wave(wcfg, false);
    }

    SIM.with(|cell| {
        *cell.borrow_mut() = Some(state);
    });
}

/// Advance Experiment 02: while `pending_wave` is set, grows the graph from 7 points and
/// automatically transitions to active waves once `target_nodes` is reached.
/// Returns `0` while growing, `1` once in wave phase.
#[unsafe(no_mangle)]
pub extern "C" fn wave_step(n_ticks: u32) -> u32 {
    SIM.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(state) = borrow.as_mut() else {
            return 0;
        };

        // Phase 0: live growth from 7 points before activating waves on that exact graph.
        if state.pending_wave.is_some() {
            let mut grew = false;
            for _ in 0..n_ticks {
                if state.graph.len() >= state.target_nodes {
                    break;
                }
                let old_n = state.graph.len();
                state.graph.step(state.target_nodes);
                state.place_new_vertices(old_n);
                grew = true;
            }
            if grew {
                state.relax_visual_layout(1);
                state.sync_visual_buffers();
            }
            if state.graph.len() >= state.target_nodes {
                if let Some(wcfg) = state.pending_wave.take() {
                    state.activate_wave(wcfg, true);
                    return 1;
                }
            } else {
                state.sync_wave_visuals();
                return 0;
            }
        }

        // Phase 1: pure-integer `S³` wave evolution on the grown metric (plus live online detector).
        if let Some(ws) = state.wave.as_mut() {
            for _ in 0..n_ticks {
                if ws.cfg.mode == WaveMode::Pulse {
                    if ws.cycle_tick >= 46 {
                        ws.cycle_tick = 0;
                        for (idx, &u) in ws.setup.sources.iter().enumerate() {
                            let kick = if idx == 0 {
                                ws.cfg.source_amp / 2
                            } else {
                                ws.cfg.source_amp / 4
                            };
                            ws.field.kick_velocity(u, kick);
                        }
                    }
                    ws.field.step(&state.graph);
                    ws.cycle_tick += 1;
                } else {
                    exp_02_waves::drive_sources(&mut ws.field, &ws.setup, &ws.cfg);
                    ws.field.step(&state.graph);
                    if let Some(fa) = ws.field_a.as_mut() {
                        exp_02_waves::drive_sources(fa, &ws.setup, &ws.cfg);
                        fa.step(&state.graph);
                    }
                    if let Some(fb) = ws.field_b.as_mut() {
                        exp_02_waves::drive_sources(fb, &ws.setup, &ws.cfg);
                        fb.step(&state.graph);
                    }

                    // Exact full-cycle sliding window (`2 * source_period` ticks): updates online
                    // every tick without phase-beating bias and converges to the exact CLI steady state.
                    let s_len = ws.setup.screen_nodes.len();
                    let slot = ws.win_pos * s_len;
                    for (idx, &u) in ws.setup.screen_nodes.iter().enumerate() {
                        let ab = ws.field.amp(u) as f64;
                        let v_ab = ab * ab;
                        ws.sum_ab[idx] += v_ab - ws.ring_ab[slot + idx];
                        ws.ring_ab[slot + idx] = v_ab;
                        if let Some(fa) = ws.field_a.as_ref() {
                            let a = fa.amp(u) as f64;
                            let v_a = a * a;
                            ws.sum_a[idx] += v_a - ws.ring_a[slot + idx];
                            ws.ring_a[slot + idx] = v_a;
                        }
                        if let Some(fb) = ws.field_b.as_ref() {
                            let b = fb.amp(u) as f64;
                            let v_b = b * b;
                            ws.sum_b[idx] += v_b - ws.ring_b[slot + idx];
                            ws.ring_b[slot + idx] = v_b;
                        }
                    }
                    ws.win_pos = (ws.win_pos + 1) % ws.win_len;
                }
            }

            // Recompute live detector profile `I_AB / (I_A + I_B)` vs `Δr` on every step.
            if ws.cfg.mode != WaveMode::Pulse {
                let inv_win = 1.0 / (ws.win_len as f64);
                let mut bins: BTreeMap<i32, (f64, f64, usize)> = BTreeMap::new();
                for (idx, &u) in ws.setup.screen_nodes.iter().enumerate() {
                    let dr = ws.setup.delta_r[u];
                    if dr.abs() <= 8 {
                        let e = bins.entry(dr).or_insert((0.0, 0.0, 0));
                        let i_ab = (ws.sum_ab[idx] * inv_win).max(0.0);
                        e.0 += i_ab;
                        if ws.cfg.mode == WaveMode::DoubleSlit {
                            e.1 += ((ws.sum_a[idx] + ws.sum_b[idx]) * inv_win).max(0.0);
                        } else {
                            e.1 += i_ab;
                        }
                        e.2 += 1;
                    }
                }
                let raw: Vec<(i32, f64, f64)> = bins
                    .into_iter()
                    .filter(|&(_, (_, _, c))| c >= exp_02_waves::MIN_BIN_NODES)
                    .map(|(dr, (sb, ss, c))| (dr, sb / c as f64, ss / c as f64))
                    .collect();
                let peak_sig = raw
                    .iter()
                    .map(|&(_, vb, vs)| vb.max(vs))
                    .fold(0.0f64, f64::max);

                ws.screen_profile.clear();
                if peak_sig > 25.0 {
                    ws.has_signal = true;
                    let mut r_max = 0.0f64;
                    let mut r_min = f64::INFINITY;
                    for (dr, vb, vs) in raw {
                        let ns = vs / peak_sig;
                        if ns >= 0.05 {
                            let ratio = if vs > 1e-12 { vb / vs } else { 1.0 };
                            ws.screen_profile.push(dr as f32);
                            ws.screen_profile.push(ratio as f32);
                            if ratio > r_max {
                                r_max = ratio;
                            }
                            if ratio < r_min {
                                r_min = ratio;
                            }
                        }
                    }
                    if ws.cfg.mode == WaveMode::DoubleSlit && r_min.is_finite() && r_max > r_min {
                        ws.max_ratio = r_max as f32;
                        ws.min_ratio = r_min as f32;
                        ws.visibility = ((r_max - r_min) / (r_max + r_min)) as f32;
                    } else {
                        ws.max_ratio = 1.0;
                        ws.min_ratio = 1.0;
                        ws.visibility = 0.0;
                    }
                } else {
                    ws.has_signal = false;
                }
            }
        }
        state.sync_wave_visuals();
        1
    })
}

/// Kept as a no-op export for FFI compatibility (detector metrics now update live in `wave_step`).
#[unsafe(no_mangle)]
pub extern "C" fn wave_measure_step(_budget_ticks: u32) -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn wave_amp_ptr() -> *const f32 {
    SIM.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|s| s.wave.as_ref())
            .map_or(core::ptr::null(), |w| w.vis_amp.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wave_int_ptr() -> *const f32 {
    SIM.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|s| s.wave.as_ref())
            .map_or(core::ptr::null(), |w| w.vis_int.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wave_profile_ptr() -> *const f32 {
    SIM.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|s| s.wave.as_ref())
            .map_or(core::ptr::null(), |w| w.screen_profile.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wave_profile_len() -> u32 {
    SIM.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|s| s.wave.as_ref())
            .map_or(0, |w| (w.screen_profile.len() / 2) as u32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wave_slice_plane_ptr() -> *const f32 {
    SIM.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|s| s.wave.as_ref())
            .map_or(core::ptr::null(), |w| w.slice_plane.as_ptr())
    })
}
