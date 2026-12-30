//! Scene `07_nuclei`: Live 3D triptych of Skyrmion nuclei (`⁴He`, `¹²C`, `³²S`) relaxed on
//! a closed `S³` fabric strictly inside `relog_dc::Fabric::step_regime` / Metal-CUDA `GpuBatch`.
//!
//! - Exact same closed `S³` physics as `phi_ame2020` (`k2=32, k4=1600, mpi=2, v4=0`), zero
//!   spatial coordinates or floating-point arithmetic inside the simulation engine.
//! - Read-only tangent-space coordinates `(tx, ty, tz)` around the seeding pole are used ONLY
//!   at `t = 0` placement and in this read-only visualization layer.
//! - All three panels share one identical physical hop scale so relative nuclear size and
//!   nested multi-shell geometry (`4`, `4+8`, `4+10+18`) read directly at a glance.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::{HoldKind, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R, det4_i128,
    energy_components_fabric, potential_energy_fabric, project_s3, q_mul_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::PhiSpace;

use crate::{CliOpts, blend_px, draw_hud_bar, draw_text, save_ppm_as_png};

/// Compact FCC attractive-channel alpha-cluster sub-blocks matching `phi_ame2020 --ansatz fcc`:
/// `B = 1` single, `B = 4` regular alpha tetrahedron, `B = 12` compact 3-alpha cluster,
/// `B = 32` `2×2×2` FCC supercell.
fn fcc_cluster(b: usize, spacing: f64) -> Vec<([f64; 3], u8)> {
    let mut sites: Vec<(f64, [i32; 3], u8)> = Vec::new();
    let anchor = [0.25f64, 0.25, 0.25];
    for i in -4i32..=4 {
        for j in -4i32..=4 {
            for k in -4i32..=4 {
                if (i + j + k).rem_euclid(2) != 0 {
                    continue;
                }
                let dx = i as f64 - anchor[0];
                let dy = j as f64 - anchor[1];
                let dz = k as f64 - anchor[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let iso = match (i.rem_euclid(2), j.rem_euclid(2), k.rem_euclid(2)) {
                    (0, 0, 0) => 0u8,
                    (0, 1, 1) => 1u8,
                    (1, 0, 1) => 2u8,
                    _ => 3u8,
                };
                sites.push((d2, [i, j, k], iso));
            }
        }
    }
    sites.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let chosen = &sites[..b];
    let scale = spacing / std::f64::consts::SQRT_2;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for &(_, [i, j, k], _) in chosen {
        cx += i as f64 * scale;
        cy += j as f64 * scale;
        cz += k as f64 * scale;
    }
    cx /= b as f64;
    cy /= b as f64;
    cz /= b as f64;
    chosen
        .iter()
        .map(|&(_, [i, j, k], iso)| {
            (
                [
                    i as f64 * scale - cx,
                    j as f64 * scale - cy,
                    k as f64 * scale - cz,
                ],
                iso,
            )
        })
        .collect()
}

fn hedgehog_iso(dx: f64, dy: f64, dz: f64, rad: f64, iso_axis: u8) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 2.0;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let s = (r / cutoff).clamp(0.0, 1.0);
    let u = 1.0 - s;
    let th = std::f64::consts::PI * u * u * (1.0 + 2.0 * s);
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

/// Compact per-trace visual sample for a nucleus snapshot (strictly read-only visualization).
#[derive(Clone, Copy)]
struct TraceSample {
    pos: [f32; 3],
    normal: [f32; 3],
    exc: f32,
    edens: f32,
    pion: [f32; 3],
}

struct NucleusHistory {
    label: &'static str,
    b_target: usize,
    b_final: i64,
    bind_pct: f64,
    core_nodes: usize,
    snapshots: Vec<Vec<TraceSample>>,
    max_r: f32,
}

#[derive(Clone, Copy)]
struct ShadedSphere {
    sx: f32,
    sy: f32,
    rz: f32,
    rad: f32,
    col: [f32; 3],
    normal: [f32; 3],
    depth_fade: f32,
    rim_boost: f32,
}

/// Map local pion-isospin direction `n = (q1, q2, q3) / |q_vec|` to a vivid Skyrmion color wheel
/// (sky-cyan, golden-amber, magenta-rose, bright seafoam) so polyhedral symmetry facets pop cleanly.
#[inline]
fn pion_color(pion: [f32; 3]) -> [f32; 3] {
    let [nx, ny, nz] = pion;
    let phi = ny.atan2(nx);
    // Crisp 3-lobed saturated equatorial wheel (avoiding dull gray mid-blends).
    let w1 = (0.5 + 0.5 * phi.cos()).powf(1.35);
    let w2 = (0.5 + 0.5 * (phi - 2.094_395).cos()).powf(1.35);
    let w3 = (0.5 + 0.5 * (phi + 2.094_395).cos()).powf(1.35);
    let wsum = (w1 + w2 + w3).max(1e-4);
    let (w1, w2, w3) = (w1 / wsum, w2 / wsum, w3 / wsum);

    // Vivid hues matching the article palette: sky-cyan, golden-amber, hot-magenta.
    let mut r = 0.08 * w1 + 1.00 * w2 + 0.96 * w3;
    let mut g = 0.78 * w1 + 0.64 * w2 + 0.18 * w3;
    let mut b = 1.00 * w1 + 0.10 * w2 + 0.74 * w3;

    // Subtle polar shift (+nz -> bright ice-mint, -nz -> deep sapphire-violet) for full S² contrast.
    if nz > 0.0 {
        let t = (nz * 0.42).clamp(0.0, 0.42);
        r = r * (1.0 - t) + 0.42 * t;
        g = g * (1.0 - t) + 0.98 * t;
        b = b * (1.0 - t) + 0.92 * t;
    } else {
        let t = ((-nz) * 0.36).clamp(0.0, 0.36);
        r = r * (1.0 - t) + 0.24 * t;
        g = g * (1.0 - t) + 0.20 * t;
        b = b * (1.0 - t) + 0.76 * t;
    }
    [r.clamp(0.04, 1.0), g.clamp(0.04, 1.0), b.clamp(0.04, 1.0)]
}

fn extract_snapshot(
    space: &PhiSpace,
    tcoords: &[[f64; 3]],
    adj: &[Vec<usize>],
    max_vis_r: f64,
) -> (Vec<TraceSample>, f32) {
    let n = space.len();
    let inv_qr = 1.0 / (Q_R as f64);
    let marks = &space.fabric.marks;
    let mut out = Vec::new();
    let mut max_r = 1.0f32;
    let mut center = [0.0f64; 3];
    let mut wsum = 0.0f64;

    // Find energy-weighted centroid of core nodes so the nucleus stays dead-center in its panel.
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let q = marks[u].state.q;
        let exc = (Q_R - q[0]) as f64 / (2.0 * Q_R as f64);
        if exc < 0.25 {
            continue;
        }
        let p = tcoords[u];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 > max_vis_r * max_vis_r {
            continue;
        }
        let w = exc * exc;
        center[0] += p[0] * w;
        center[1] += p[1] * w;
        center[2] += p[2] * w;
        wsum += w;
    }
    if wsum > 1e-6 {
        center[0] /= wsum;
        center[1] /= wsum;
        center[2] /= wsum;
    }

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let q = marks[u].state.q;
        let exc = ((Q_R - q[0]) as f64 / (2.0 * Q_R as f64)) as f32;
        if exc < 0.28 {
            continue;
        }
        let p = [
            (tcoords[u][0] - center[0]) as f32,
            (tcoords[u][1] - center[1]) as f32,
            (tcoords[u][2] - center[2]) as f32,
        ];
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r as f64 > max_vis_r {
            continue;
        }

        // Local gradient energy density `⟨|Δq|²⟩` AND outward surface normal `-∇(exc)`.
        let mut g2 = 0.0f64;
        let mut gx = 0.0f64;
        let mut gy = 0.0f64;
        let mut gz = 0.0f64;
        let nbs = &adj[u];
        for &v in nbs {
            let qv = marks[v].state.q;
            let dq0 = (qv[0] - q[0]) as f64 * inv_qr;
            let dq1 = (qv[1] - q[1]) as f64 * inv_qr;
            let dq2 = (qv[2] - q[2]) as f64 * inv_qr;
            let dq3 = (qv[3] - q[3]) as f64 * inv_qr;
            g2 += dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dq3 * dq3;
            let exc_v = (Q_R - qv[0]) as f64 / (2.0 * Q_R as f64);
            let de = exc_v - exc as f64;
            gx += de * (tcoords[v][0] - tcoords[u][0]);
            gy += de * (tcoords[v][1] - tcoords[u][1]);
            gz += de * (tcoords[v][2] - tcoords[u][2]);
        }
        let edens = (g2 / nbs.len().max(1) as f64) as f32;
        let gn = (gx * gx + gy * gy + gz * gz).sqrt();
        let normal = if gn > 1e-4 {
            [(-gx / gn) as f32, (-gy / gn) as f32, (-gz / gn) as f32]
        } else if r > 1e-4 {
            [p[0] / r, p[1] / r, p[2] / r]
        } else {
            [0.0, 0.0, 1.0]
        };

        let p1 = q[1] as f32;
        let p2 = q[2] as f32;
        let p3 = q[3] as f32;
        let pn = (p1 * p1 + p2 * p2 + p3 * p3).sqrt().max(1e-6);
        let pion = [p1 / pn, p2 / pn, p3 / pn];

        if exc > 0.42 && r > max_r {
            max_r = r;
        }
        out.push(TraceSample {
            pos: p,
            normal,
            exc,
            edens,
            pion,
        });
    }
    (out, max_r)
}

#[allow(clippy::too_many_arguments)]
fn render_panel(
    samples: &[TraceSample],
    view_r: f64,
    yaw: f64,
    pitch: f64,
    cut_z: Option<f32>,
    x_off: usize,
    panel_w: usize,
    height: usize,
    full_w: usize,
    buf: &mut [f32],
) {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cam_dist = view_r * 2.85;
    let focal = (panel_w as f64 * 1.40).min(height as f64 * 0.88);
    let cx = x_off as f64 + panel_w as f64 * 0.5;
    let cy_scr = height as f64 * 0.50;
    let res_scale = (height as f32 / 720.0).max(0.75);

    let mut spheres: Vec<ShadedSphere> = Vec::with_capacity(samples.len());
    for s in samples {
        // Keep the crisp baryon-density core shell (zero diffuse outer fog).
        if s.exc < 0.38 && s.edens < 0.14 {
            continue;
        }
        let px = s.pos[0] as f64;
        let py = s.pos[1] as f64;
        let pz = s.pos[2] as f64;

        let rx = px * cy + pz * sy;
        let rz0 = -px * sy + pz * cy;
        let ry = py * cp - rz0 * sp;
        let rz = py * sp + rz0 * cp;

        if let Some(cz) = cut_z
            && (rz as f32) > cz
        {
            continue;
        }

        let z_cam = cam_dist - rz;
        if z_cam < 1.5 {
            continue;
        }
        let iz = focal / z_cam;
        let sx = (cx + rx * iz) as f32;
        let sy_p = (cy_scr - ry * iz) as f32;
        if sx < (x_off as f32 + 6.0)
            || sx >= ((x_off + panel_w) as f32 - 6.0)
            || sy_p < 6.0
            || sy_p >= (height as f32 - 6.0)
        {
            continue;
        }

        // Rotate surface normal into camera space.
        let nx0 = s.normal[0] as f64;
        let ny0 = s.normal[1] as f64;
        let nz0 = s.normal[2] as f64;
        let rnx = nx0 * cy + nz0 * sy;
        let rnz0 = -nx0 * sy + nz0 * cy;
        let rny = ny0 * cp - rnz0 * sp;
        let rnz = ny0 * sp + rnz0 * cp;

        let depth_norm = ((rz + view_r) / (2.0 * view_r)).clamp(0.0, 1.0) as f32;
        let depth_fade = 0.42 + 0.58 * depth_norm;

        let rim_boost = if let Some(cz) = cut_z {
            let d_plane = (cz - rz as f32).abs();
            if d_plane < 1.1 {
                1.0 + 0.65 * (1.0 - d_plane / 1.1)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let ed_w = (s.edens / (s.edens + 0.25)).clamp(0.0, 1.0);
        let core_w = ((s.exc - 0.34).max(0.0) / 0.66).clamp(0.0, 1.0);
        // Slightly larger overlapping shaded beads merge into a sculpted 3D crystal surface.
        let rad = ((0.52 + 0.22 * ed_w.max(core_w)) * (iz as f32 * 0.46))
            .clamp(3.2 * res_scale, 10.5 * res_scale);

        spheres.push(ShadedSphere {
            sx,
            sy: sy_p,
            rz: rz as f32,
            rad,
            col: pion_color(s.pion),
            normal: [rnx as f32, rny as f32, rnz as f32],
            depth_fade,
            rim_boost,
        });
    }

    // Painter's algorithm: strict back-to-front depth occlusion (no muddy additive mixing!).
    spheres.sort_by(|a, b| a.rz.total_cmp(&b.rz));

    // Key light (upper-left-front) + soft cool fill light (lower-right-front).
    let l1 = [-0.46f32, 0.58, 0.67];
    let h1 = [-0.24f32, 0.31, 0.92];
    let l2 = [0.58f32, -0.32, 0.75];

    let x_lo_panel = x_off as isize;
    let x_hi_panel = (x_off + panel_w - 1) as isize;
    for sp in &spheres {
        let r = sp.rad;
        let inv_r = 1.0 / r.max(1e-4);
        let ri = r.ceil() as isize;
        let cx_i = sp.sx.round() as isize;
        let cy_i = sp.sy.round() as isize;
        let x0 = (cx_i - ri).max(x_lo_panel);
        let x1 = (cx_i + ri).min(x_hi_panel);
        let y0 = (cy_i - ri).max(0);
        let y1 = (cy_i + ri).min(height as isize - 1);

        for py in y0..=y1 {
            let dy = (py as f32 - sp.sy) * inv_r;
            let dy2 = dy * dy;
            if dy2 >= 1.0 {
                continue;
            }
            let row = py as usize * full_w;
            for px in x0..=x1 {
                let dx = (px as f32 - sp.sx) * inv_r;
                let r2 = dx * dx + dy2;
                if r2 >= 1.0 {
                    continue;
                }
                let nz_cap = (1.0 - r2).sqrt();
                // Blend per-pixel sphere-cap normal with global surface normal for sculpted facets.
                let nx = 0.55 * dx + 0.45 * sp.normal[0];
                let ny = -0.55 * dy + 0.45 * sp.normal[1];
                let nz = 0.55 * nz_cap + 0.45 * sp.normal[2].max(0.15);
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                let (nx, ny, nz) = (nx / nlen, ny / nlen, nz / nlen);

                let diff1 = (nx * l1[0] + ny * l1[1] + nz * l1[2]).max(0.0);
                let diff2 = (nx * l2[0] + ny * l2[1] + nz * l2[2]).max(0.0);
                let spec = (nx * h1[0] + ny * h1[1] + nz * h1[2]).max(0.0).powi(14) * 0.42;
                let fresnel = (1.0 - nz_cap).powi(2) * 0.22;

                let shade = (0.24 + 0.68 * diff1 + 0.16 * diff2) * sp.depth_fade * sp.rim_boost;
                let sr = (sp.col[0] * shade + spec + fresnel * sp.col[0] * 0.7).clamp(0.0, 1.35);
                let sg = (sp.col[1] * shade + spec + fresnel * sp.col[1] * 0.8).clamp(0.0, 1.35);
                let sb = (sp.col[2] * shade + spec + fresnel * (0.4 + 0.6 * sp.col[2])).clamp(0.0, 1.35);

                // Crisp antialiased sphere edge (opaque center, smooth 25% outer feather).
                let dist = r2.sqrt();
                let a = if dist < 0.72 {
                    0.94
                } else {
                    let t = (1.0 - dist) / 0.28;
                    0.94 * t * t * (3.0 - 2.0 * t)
                };

                let idx = (row + px as usize) * 3;
                let inv_a = 1.0 - a;
                buf[idx] = buf[idx] * inv_a + sr * a;
                buf[idx + 1] = buf[idx + 1] * inv_a + sg * a;
                buf[idx + 2] = buf[idx + 2] * inv_a + sb * a;
            }
        }
    }
}

pub fn run_nuclei_scene(opts: &CliOpts) {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).expect("failed to create out_dir");

    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render:nuclei] backend={backend} ({device}) nodes={} seed={} res={}x{}@{}fps",
        opts.nodes, opts.graph_seed, opts.width, opts.height, opts.fps
    );

    // 1. Unfold closed S³ strictly via relog-dc step_regime (exact phi_ame2020 setup).
    let t0 = Instant::now();
    let mut space = PhiSpace::new_closed_s3(opts.graph_seed);
    let u_ticks = space.unfold_s3_to(opts.nodes, 200);
    let n = space.len();
    let active_n = space.active_trace_count();
    let qs = space.unfold_q().to_vec();
    let adj = space.build_adj();

    // Convert S³ geodesic angle to hop units for t=0 placement and read-only visualization.
    let mut edge_len_sum = 0.0f64;
    let mut edge_cnt = 0usize;
    for h in &space.fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            let du = [
                (qs[u][0] - qs[v][0]) as f64 / Q_R as f64,
                (qs[u][1] - qs[v][1]) as f64 / Q_R as f64,
                (qs[u][2] - qs[v][2]) as f64 / Q_R as f64,
                (qs[u][3] - qs[v][3]) as f64 / Q_R as f64,
            ];
            edge_len_sum += (du[0] * du[0] + du[1] * du[1] + du[2] * du[2] + du[3] * du[3]).sqrt();
            edge_cnt += 1;
        }
    }
    let r_scale = 1.0 / (edge_len_sum / edge_cnt.max(1) as f64);

    let center_q = [0.5f64, 0.5, 0.5, 0.5];
    let mut basis = [[0.0f64; 4]; 3];
    let mut k_b = 0;
    for ax in 0..4 {
        if k_b == 3 {
            break;
        }
        let mut v = [0.0f64; 4];
        v[ax] = 1.0;
        let d0 = v[0] * center_q[0]
            + v[1] * center_q[1]
            + v[2] * center_q[2]
            + v[3] * center_q[3];
        for c in 0..4 {
            v[c] -= d0 * center_q[c];
        }
        for prev in basis.iter().take(k_b) {
            let dp = v[0] * prev[0] + v[1] * prev[1] + v[2] * prev[2] + v[3] * prev[3];
            for c in 0..4 {
                v[c] -= dp * prev[c];
            }
        }
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
        if norm > 0.1 {
            for vc in &mut v {
                *vc /= norm;
            }
            basis[k_b] = v;
            k_b += 1;
        }
    }
    let d_sign = det4_i128(
        [
            (center_q[0] * 1e4) as i64,
            (center_q[1] * 1e4) as i64,
            (center_q[2] * 1e4) as i64,
            (center_q[3] * 1e4) as i64,
        ],
        [
            (basis[0][0] * 1e4) as i64,
            (basis[0][1] * 1e4) as i64,
            (basis[0][2] * 1e4) as i64,
            (basis[0][3] * 1e4) as i64,
        ],
        [
            (basis[1][0] * 1e4) as i64,
            (basis[1][1] * 1e4) as i64,
            (basis[1][2] * 1e4) as i64,
            (basis[1][3] * 1e4) as i64,
        ],
        [
            (basis[2][0] * 1e4) as i64,
            (basis[2][1] * 1e4) as i64,
            (basis[2][2] * 1e4) as i64,
            (basis[2][3] * 1e4) as i64,
        ],
    );
    if d_sign < 0 {
        for bc in &mut basis[2] {
            *bc = -*bc;
        }
    }

    let mut tcoords = vec![[0.0f64; 3]; n];
    let mut tradius = vec![0.0f64; n];
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let qu = [
            qs[u][0] as f64 / Q_R as f64,
            qs[u][1] as f64 / Q_R as f64,
            qs[u][2] as f64 / Q_R as f64,
            qs[u][3] as f64 / Q_R as f64,
        ];
        let dot = (qu[0] * center_q[0]
            + qu[1] * center_q[1]
            + qu[2] * center_q[2]
            + qu[3] * center_q[3])
            .clamp(-1.0, 1.0);
        let r = dot.acos() * r_scale;
        let mut t = [0.0f64; 3];
        for ax in 0..3 {
            t[ax] = qu[0] * basis[ax][0]
                + qu[1] * basis[ax][1]
                + qu[2] * basis[ax][2]
                + qu[3] * basis[ax][3];
        }
        let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        if tl > 1e-12 {
            tcoords[u] = [t[0] / tl * r, t[1] / tl * r, t[2] / tl * r];
        }
        tradius[u] = r;
    }

    println!(
        "[phi_render:nuclei] closed S³ unfolded ({u_ticks} ticks): N={active_n} R_univ≈{:.1} in {:.2}s",
        std::f64::consts::PI * r_scale,
        t0.elapsed().as_secs_f64()
    );

    // Canonical ModelPreset::NucleiV4 parameters (compact lightly-bound Skyrme nuclei).
    let field = FieldConfig {
        stiffness_q: 64,
        skyrme_q: 1600,
        keep_bulk_q: 3800,
        pion_m_q: 3,
        v4_q: 120,
    };
    let alg = PhiAlgebra::from_config(field);
    let mut alg_cool = alg;
    alg_cool.keep_bulk_q = 2400;
    let rad = 2.6f64;
    let cool_ticks = 150usize;
    let relax_ticks = 1200usize;
    let relax_frames = 75usize;
    let step_per_snap = (cool_ticks + relax_ticks) / relax_frames; // 18 ticks per snapshot

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 79,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space
        .fabric
        .bind_scope(reg, (0..n).filter(|&u| space.is_trace(u)).collect());
    let mut batch = GpuBatch::new();

    let spacing = 7.6f64;
    let seed_fcc = |space: &mut PhiSpace, b: usize, shift: [f64; 3]| {
        let sites: Vec<([f64; 3], u8)> = fcc_cluster(b, spacing)
            .into_iter()
            .map(|(c, iso)| ([c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]], iso))
            .collect();
        let max_site_r = sites
            .iter()
            .map(|&(c, _)| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
            .fold(0.0f64, f64::max)
            + rad * 2.1;
        for u in 0..n {
            if !space.is_trace(u) {
                continue;
            }
            let r = tradius[u];
            let q = if r > max_site_r {
                [Q_R, 0, 0, 0]
            } else {
                let [tx, ty, tz] = tcoords[u];
                let mut acc = [Q_R, 0, 0, 0];
                for &(c, iso) in &sites {
                    let h = hedgehog_iso(tx - c[0], ty - c[1], tz - c[2], rad, iso);
                    if h[0] != Q_R {
                        acc = q_mul_s3(acc, h);
                    }
                }
                acc
            };
            space.fabric.marks[u].state = PhiState::with_q(q, false);
            space.fabric.marks[u].prev = space.fabric.marks[u].state;
        }
    };

    // 2. Reference B=1 nucleon energy (try 3 interior offsets so an amorphous-graph pin never fails).
    let t_b1 = Instant::now();
    let mut h1_samples = Vec::new();
    for shift in [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 3.5, 0.0]] {
        seed_fcc(&mut space, 1, shift);
        batch.invalidate_state();
        batch.step_n_resident(&mut space.fabric, reg, &alg_cool, cool_ticks);
        batch.step_n_resident(&mut space.fabric, reg, &alg, relax_ticks);
        if space.baryon_charge_diff3(&alg) == 1 {
            let (ke1, e2_1, e4_1) =
                energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
            let (epi1, ev4_1) = potential_energy_fabric(&space.fabric, field.pion_m_q, field.v4_q);
            h1_samples.push((ke1 + e2_1 + e4_1 + epi1 + ev4_1) as f64);
            if h1_samples.len() >= 2 {
                break;
            }
        }
    }
    assert!(!h1_samples.is_empty(), "reference B=1 nucleon did not survive on any probe");
    let h1 = h1_samples.iter().sum::<f64>() / h1_samples.len() as f64;
    println!(
        "[phi_render:nuclei] ref 1H ({} probes): B=+1 H1={h1:.0} in {:.2}s",
        h1_samples.len(),
        t_b1.elapsed().as_secs_f64()
    );

    // 3. Relax 4He, 12C, 32S on Metal/CUDA GPU and capture relaxation snapshots.
    let specs: [(usize, &'static str); 3] = [(4, "4HE"), (12, "12C"), (32, "32S")];
    let mut histories: Vec<NucleusHistory> = Vec::with_capacity(3);
    let max_vis_r = (std::f64::consts::PI * r_scale * 0.72).min(34.0);

    for (b_target, label) in specs {
        let tn = Instant::now();
        seed_fcc(&mut space, b_target, [0.0, 0.0, 0.0]);
        batch.invalidate_state();

        let mut snapshots = Vec::with_capacity(relax_frames + 1);
        let (s0, mut max_r) = extract_snapshot(&space, &tcoords, &adj, max_vis_r);
        snapshots.push(s0);

        let mut done = 0usize;
        while done < cool_ticks + relax_ticks {
            let chunk = step_per_snap.min(cool_ticks + relax_ticks - done);
            if done < cool_ticks {
                let c_part = chunk.min(cool_ticks - done);
                batch.step_n_resident(&mut space.fabric, reg, &alg_cool, c_part);
                if c_part < chunk {
                    batch.step_n_resident(&mut space.fabric, reg, &alg, chunk - c_part);
                }
            } else {
                batch.step_n_resident(&mut space.fabric, reg, &alg, chunk);
            }
            done += chunk;
            let (sn, mr) = extract_snapshot(&space, &tcoords, &adj, max_vis_r);
            if done >= cool_ticks + relax_ticks / 2 {
                max_r = max_r.max(mr);
            }
            snapshots.push(sn);
        }

        let b_final = space.baryon_charge_diff3(&alg);
        let (ke, e2, e4) =
            energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
        let (epi, ev4) = potential_energy_fabric(&space.fabric, field.pion_m_q, field.v4_q);
        let h_tot = (ke + e2 + e4 + epi + ev4) as f64;
        let bind_pct = (1.0 - (h_tot / b_target as f64) / h1) * 100.0;
        let core_nodes = space
            .fabric
            .marks
            .iter()
            .filter(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace) && m.state.q[0] < 0)
            .count();
        println!(
            "[phi_render:nuclei] {label:>3}: B={b_final:+} bind={bind_pct:+.2}% core={core_nodes} r_max={max_r:.1} in {:.2}s",
            tn.elapsed().as_secs_f64()
        );
        histories.push(NucleusHistory {
            label,
            b_target,
            b_final,
            bind_pct,
            core_nodes,
            snapshots,
            max_r,
        });
    }

    // Unified physical scale across all 3 panels (anchored by unclipped 32S radius).
    let view_r = (histories
        .iter()
        .map(|h| h.max_r)
        .fold(12.0f32, f32::max) as f64
        * 1.24)
        .clamp(13.0, 30.0);
    println!("[phi_render:nuclei] unified physical panel view_r={view_r:.2} hops");

    // 4. Render 360-frame (12.0s @ 30fps) triptych movie via ffmpeg pipe.
    let total_frames = 360usize;
    let width = opts.width;
    let height = opts.height;
    let panel_w = width / 3;

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &format!("{}", opts.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            opts.out_mp4.to_str().expect("utf8 path"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to launch ffmpeg");
    let mut ff_in = BufWriter::new(ffmpeg.stdin.take().expect("ffmpeg stdin"));

    let mut hdr = vec![0.0f32; width * height * 3];
    let mut rgb = vec![0u8; width * height * 3];
    let scale_hud = if width >= 1600 { 2usize } else { 1usize };

    let t_rend = Instant::now();
    for frame in 0..total_frames {
        // Initialize deep obsidian-azure backdrop matching 01_unfold & 04_quench.
        for i in 0..(width * height) {
            hdr[i * 3] = 0.0024;
            hdr[i * 3 + 1] = 0.0044;
            hdr[i * 3 + 2] = 0.0096;
        }

        // Phase schedule:
        //   0..75   : live GPU relaxation T=0..1350
        //   75..235 : full equilibrium 3D orbit
        //   235..345: smooth cross-section cutaway revealing nested shells (4, 4+8, 4+10+18)
        //   345..360: smooth return to full 3D view
        let snap_idx = if frame <= relax_frames {
            frame
        } else {
            relax_frames
        };
        let frac = frame as f64 / (total_frames - 1) as f64;
        let yaw = 0.45 + frac * std::f64::consts::TAU * 1.15;
        let pitch = 0.34 + 0.16 * (frac * std::f64::consts::TAU).sin();

        let cut_z: Option<f32> = if (235..345).contains(&frame) {
            let u = (frame - 235) as f32 / 110.0;
            // Smooth in (0..0.22), hold at z=0 (0.22..0.78), smooth out (0.78..1.0).
            let depth = if u < 0.22 {
                let s = u / 0.22;
                s * s * (3.0 - 2.0 * s)
            } else if u > 0.78 {
                let s = (1.0 - u) / 0.22;
                s * s * (3.0 - 2.0 * s)
            } else {
                1.0
            };
            let z_plane = (view_r as f32 * 0.95) * (1.0 - depth);
            Some(z_plane)
        } else {
            None
        };

        for (pi, h) in histories.iter().enumerate() {
            let x_off = pi * panel_w;
            let pw = if pi == 2 { width - x_off } else { panel_w };
            let samples = &h.snapshots[snap_idx.min(h.snapshots.len() - 1)];
            render_panel(
                samples, view_r, yaw, pitch, cut_z, x_off, pw, height, width, &mut hdr,
            );
        }

        // Gentle filmic shoulder + sRGB gamma encode.
        for i in 0..(width * height) {
            let r = hdr[i * 3];
            let g = hdr[i * 3 + 1];
            let b = hdr[i * 3 + 2];
            let tr = r / (1.0 + r * 0.22);
            let tg = g / (1.0 + g * 0.22);
            let tb = b / (1.0 + b * 0.22);
            rgb[i * 3] = (tr.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
            rgb[i * 3 + 1] = (tg.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
            rgb[i * 3 + 2] = (tb.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
        }

        // Subtle panel divider hairlines.
        for div_x in [panel_w, panel_w * 2] {
            for y in 74..(height - 32) {
                blend_px(&mut rgb, width, height, div_x as isize, y as isize, [95, 130, 165], 0.24);
            }
        }

        // Top HUD bar.
        let phase_str = if frame < relax_frames {
            format!("RELAX T={:04}", frame * step_per_snap)
        } else if cut_z.is_some() {
            "CROSS-SECTION".to_string()
        } else {
            "EQUILIBRIUM 3D ORBIT".to_string()
        };
        let line1 = format!(
            "RELOG-PHI 07 | SEED={} | N={}K | {phase_str}",
            opts.graph_seed,
            active_n / 1000
        );
        let line2 = "SKYRME NUCLEI ON CLOSED S3 | SAME PHYSICAL SCALE (HOPS) | B VIA 4-ARY DIFF3";
        draw_hud_bar(&mut rgb, width, height, &line1, line2);

        // Clean per-panel labels near the bottom of each panel.
        for (pi, h) in histories.iter().enumerate() {
            let x_off = pi * panel_w;
            let pw = if pi == 2 { width - x_off } else { panel_w };
            let title = format!(
                "{} | B={:+} | BIND={:+.1}%",
                h.label, h.b_final, h.bind_pct
            );
            let sub = format!("CORE={} TRACES", h.core_nodes);
            let tw1 = title.len() * 6 * scale_hud;
            let tw2 = sub.len() * 6 * scale_hud;
            let lx1 = x_off + pw.saturating_sub(tw1) / 2;
            let lx2 = x_off + pw.saturating_sub(tw2) / 2;
            let ly1 = height - 74;
            let ly2 = height - 46;
            draw_text(&mut rgb, width, height, lx1, ly1, scale_hud, [235, 244, 252], &title);
            draw_text(&mut rgb, width, height, lx2, ly2, scale_hud, [145, 178, 206], &sub);
        }

        ff_in.write_all(&rgb).expect("ffmpeg frame write failed");

        if frame == 30 {
            let p = opts.out_dir.join("frame_relax.png");
            save_ppm_as_png(&rgb, width, height, &p);
        } else if frame == 145 {
            let p = opts.out_dir.join("frame_orbit.png");
            save_ppm_as_png(&rgb, width, height, &p);
        } else if frame == 290 {
            let p = opts.out_dir.join("frame_cutaway.png");
            save_ppm_as_png(&rgb, width, height, &p);
        }
    }

    drop(ff_in);
    let st = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(st.success(), "ffmpeg exited with {st}");
    println!(
        "[phi_render:nuclei] DONE -> {} | render={:.2}s total={:.2}s | B_targets={:?}",
        opts.out_mp4.display(),
        t_rend.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64(),
        histories.iter().map(|h| (h.b_target, h.b_final)).collect::<Vec<_>>()
    );
}
