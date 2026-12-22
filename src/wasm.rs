//! Minimal zero-dependency `wasm32` FFI bridge for `relog-phi v0.1.1`.
//!
//! IMPORTANT: All 3D coordinates (`pos`) in this module exist STRICTLY for visual
//! projection on screen. They are NEVER read by `src/core/graph.rs`, which remains
//! 100% coordinate-free and integer-only.

use std::cell::RefCell;

use crate::core::graph::{Graph, GraphConfig, SeedShape, NONE};
use crate::experiments::exp_01_metric::{self, MetricReport};

struct SimState {
    graph: Graph,
    /// Read-only visual 3D layout `[x0, y0, z0, x1, y1, z1, ...]` (NEVER fed back to `graph`).
    pos: Vec<f32>,
    /// Visual vertex flags: `0 = interior`, `1 = active frontier`, `2 = top-rank seed/anchor`, `3 = center`.
    vkind: Vec<u8>,
    /// Flat undirected edge index pairs `[u0, v0, u1, v1, ...]` for fast canvas/WebGL rendering.
    edges: Vec<u32>,
    /// Target node cap for interactive growth.
    target_nodes: usize,
    /// Latest hop-metric measurement (`measure_metric`), refreshed periodically.
    metrics: [f32; 12],
    /// Visual bounding radius (smoothed for camera auto-zoom).
    vis_radius: f32,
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
