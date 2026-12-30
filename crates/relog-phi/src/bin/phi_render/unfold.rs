//! Scene `01_unfold`: Closed 3-sphere (`S³`) unfolding from 8 traces via `diff1 + Split`,
//! followed by a real causal `AXIS_E2` spherical wave pulse on the unfolded 3D fabric.
//!
//! All state and topology transitions execute strictly inside `relog_dc::Fabric::step_regime`.
//! The 4D->3D perspective projection (`q -> ℝ³`) is strictly read-only for visualization.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::HoldKind;
use relog_phi::core::algebra::{PhiState, Q_R, project_s3};
use relog_phi::core::model::ModelPreset;
use relog_phi::core::space::PhiSpace;
use relog_phi::experiments::exp_01_metric::{bfs_dist, measure_metric};

use crate::{CliOpts, draw_hud_bar, save_ppm_as_png};

/// Soft circular additive splat in HDR framebuffer (crisp core + smooth halo, zero square clipping).
#[derive(Clone, Copy)]
struct NodeSplat {
    sx: f32,
    sy: f32,
    rad: f32,
    r: f32,
    g: f32,
    b: f32,
}

/// Soft additive line segment in HDR framebuffer.
#[derive(Clone, Copy)]
struct EdgeLine {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    r: f32,
    g: f32,
    b: f32,
}

/// Project a unit `S³` integer vector `q` into 3D via gentle 4D rotation + finite-pole
/// perspective (`w = 2.05 - w4`), returning `(sx, sy, depth, p3y)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn project_s3_to_screen(
    q: [i32; 4],
    yaw: f64,
    pitch: f64,
    w_rot: f64,
    cx: f64,
    cy: f64,
    scale: f64,
) -> Option<(f32, f32, f32, f32)> {
    let inv_qr = 1.0 / (Q_R as f64);
    let q0 = q[0] as f64 * inv_qr;
    let q1 = q[1] as f64 * inv_qr;
    let q2 = q[2] as f64 * inv_qr;
    let q3 = q[3] as f64 * inv_qr;

    // Gentle 4D rotation in the (q0, q3) plane so all 8 vertices of the 16-cell are distinct.
    let cw = w_rot.cos();
    let sw = w_rot.sin();
    let w4 = q0 * cw - q3 * sw;
    let z4 = q0 * sw + q3 * cw;
    let x4 = q1;
    let y4 = q2;

    // Finite-pole 4D -> 3D projection: pole at w = 2.10 keeps all of S³ bounded smoothly.
    let denom4 = 2.10 - w4;
    let p3x = x4 / denom4;
    let p3y = y4 / denom4;
    let p3z = z4 / denom4;

    // 3D camera rotation (yaw around Y, pitch around X).
    let cyaw = yaw.cos();
    let syaw = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let rx = p3x * cyaw + p3z * syaw;
    let rz0 = -p3x * syaw + p3z * cyaw;
    let ry = p3y * cp - rz0 * sp;
    let rz = p3y * sp + rz0 * cp;

    let cam_dist = 2.65;
    let z_cam = cam_dist - rz;
    if z_cam < 0.4 {
        return None;
    }
    let persp = scale * (cam_dist / z_cam);
    let sx = (cx + rx * persp) as f32;
    let sy = (cy - ry * persp) as f32;
    // Strong 3D + 4D depth contrast so front hemisphere reads crisply over the back.
    let d4 = ((1.30 / denom4).clamp(0.35, 1.55)).powf(1.25);
    let d3 = ((cam_dist / z_cam).clamp(0.45, 1.55)).powf(1.65);
    Some((sx, sy, (d4 * d3) as f32, p3z as f32))
}

/// Draw an anti-aliased thin glowing segment into a horizontal HDR tile band `[y0, y1)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_line_band(
    band: &mut [f32],
    width: usize,
    y0: usize,
    y1: usize,
    line: EdgeLine,
) {
    let min_y = line.y0.min(line.y1) - 1.5;
    let max_y = line.y0.max(line.y1) + 1.5;
    if max_y < y0 as f32 || min_y >= y1 as f32 {
        return;
    }
    let min_x = line.x0.min(line.x1) - 1.5;
    let max_x = line.x0.max(line.x1) + 1.5;
    if max_x < 0.0 || min_x >= width as f32 {
        return;
    }

    let dx = line.x1 - line.x0;
    let dy = line.y1 - line.y0;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 0.25 {
        return;
    }
    let steps = (len * 1.35).ceil() as usize;
    let inv_steps = 1.0 / (steps as f32);
    let step_weight = (len * inv_steps).min(1.0);
    let r_w = line.r * step_weight;
    let g_w = line.g * step_weight;
    let b_w = line.b * step_weight;

    for s in 0..=steps {
        let t = s as f32 * inv_steps;
        let px = line.x0 + dx * t;
        let py = line.y0 + dy * t;
        let ix = px.floor() as isize;
        let iy = py.floor() as isize;
        let fx = px - ix as f32;
        let fy = py - iy as f32;

        let weights = [
            (ix, iy, (1.0 - fx) * (1.0 - fy)),
            (ix + 1, iy, fx * (1.0 - fy)),
            (ix, iy + 1, (1.0 - fx) * fy),
            (ix + 1, iy + 1, fx * fy),
        ];
        for (qx, qy, w) in weights {
            if w <= 1e-4 {
                continue;
            }
            if qx >= 0 && (qx as usize) < width && qy >= y0 as isize && (qy as usize) < y1 {
                let idx = ((qy as usize - y0) * width + qx as usize) * 3;
                band[idx] += r_w * w;
                band[idx + 1] += g_w * w;
                band[idx + 2] += b_w * w;
            }
        }
    }
}

/// Render one frame of `01_unfold` into `rgb` using parallel tile-strip HDR splatting.
#[allow(clippy::too_many_arguments)]
fn render_unfold_frame(
    splats: &[NodeSplat],
    lines: &[EdgeLine],
    width: usize,
    height: usize,
    hud_line1: &str,
    hud_line2: &str,
    hdr: &mut [f32],
    rgb: &mut [u8],
) {
    // Deep azure-obsidian background with subtle radial vignette.
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let inv_r2 = 1.0 / (cx * cx + cy * cy).max(1.0);
    for y in 0..height {
        let dy = y as f32 - cy;
        let row = y * width * 3;
        for x in 0..width {
            let dx = x as f32 - cx;
            let v = (1.0 - 0.58 * (dx * dx + dy * dy) * inv_r2).clamp(0.40, 1.0);
            let idx = row + x * 3;
            hdr[idx] = 0.0008 * v;
            hdr[idx + 1] = 0.0016 * v;
            hdr[idx + 2] = 0.0038 * v;
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(8);
    let rows_per_band = height.div_ceil(n_threads);

    std::thread::scope(|scope| {
        for (band_idx, band) in hdr.chunks_mut(rows_per_band * width * 3).enumerate() {
            let y0 = band_idx * rows_per_band;
            let band_h = band.len() / (width * 3);
            let y1 = y0 + band_h;
            scope.spawn(move || {
                for &ln in lines {
                    rasterize_line_band(band, width, y0, y1, ln);
                }
                for sp in splats {
                    // Strictly circular cutoff at 3.8 * sigma with smooth quadratic taper -> zero square boxes.
                    let r_cut = sp.rad * 3.8;
                    let r_cut2 = r_cut * r_cut;
                    let inv_rcut2 = 1.0 / r_cut2.max(1e-6);
                    let r_px = r_cut.ceil() as isize;
                    let cy_i = sp.sy.floor() as isize;
                    if cy_i + r_px < y0 as isize || cy_i - r_px >= y1 as isize {
                        continue;
                    }
                    let cx_i = sp.sx.floor() as isize;
                    let x_beg = (cx_i - r_px).max(0) as usize;
                    let x_end = ((cx_i + r_px) as usize + 1).min(width);
                    let y_beg = (cy_i - r_px).max(y0 as isize) as usize;
                    let y_end = ((cy_i + r_px) as usize + 1).min(y1);
                    let inv_2s_core = 0.5 / ((sp.rad * 0.55) * (sp.rad * 0.55));
                    let inv_2s_halo = 0.5 / ((sp.rad * 1.25) * (sp.rad * 1.25));
                    for y in y_beg..y_end {
                        let dy = y as f32 + 0.5 - sp.sy;
                        let dy2 = dy * dy;
                        let row_off = (y - y0) * width * 3;
                        for x in x_beg..x_end {
                            let dx = x as f32 + 0.5 - sp.sx;
                            let d2 = dx * dx + dy2;
                            if d2 >= r_cut2 {
                                continue;
                            }
                            let edge = 1.0 - d2 * inv_rcut2;
                            let taper = edge * edge;
                            let w = (0.78 * (-d2 * inv_2s_core).exp()
                                + 0.22 * (-d2 * inv_2s_halo).exp())
                                * taper;
                            if w > 1e-4 {
                                let idx = row_off + x * 3;
                                band[idx] += sp.r * w;
                                band[idx + 1] += sp.g * w;
                                band[idx + 2] += sp.b * w;
                            }
                        }
                    }
                }
            });
        }
    });

    // Hue-preserving luminance tone mapping + sRGB gamma.
    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8 };
    for (dst, src) in rgb
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(hdr.as_chunks::<3>().0.iter())
    {
        let peak = src[0].max(src[1]).max(src[2]);
        if peak <= 1e-6 {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
        } else {
            let mapped = peak / (1.0 + 0.75 * peak);
            let sc = mapped / peak;
            let hi = ((peak - 2.2).max(0.0) / (peak + 6.0)).min(0.28);
            dst[0] = to_u8(src[0] * sc + hi * (1.0 - src[0] * sc));
            dst[1] = to_u8(src[1] * sc + hi * (1.0 - src[1] * sc));
            dst[2] = to_u8(src[2] * sc + hi * (1.0 - src[2] * sc));
        }
    }

    draw_hud_bar(rgb, width, height, hud_line1, hud_line2);
}

/// Execute scene `01_unfold`: `8 -> target_nodes` closed `S³` unfolding + live `AXIS_E2` wave.
pub fn run_unfold_scene(opts: &CliOpts) {
    fs::create_dir_all(&opts.out_dir).expect("failed to create output directory");
    if let Some(parent) = opts.out_mp4.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let target_nodes = opts.nodes.max(256);
    let width = opts.width;
    let height = opts.height;
    let fps = opts.fps;

    // 18.0 seconds @ 30fps = 540 frames:
    //   0..20   : 8-trace 16-cell seed rotation (all 8 vertices separated cleanly)
    //   20..205 : smooth logarithmic unfolding 8 -> target_nodes via diff1 + Split
    //   205..220: settle on full unfolded S³ and display measured D and 1/r^beta
    //   220..540: live causal AXIS_E2 spherical wave making two full passes around closed S³
    let seed_hold_frames = 20usize;
    let unfold_end_frame = 205usize;
    let settle_end_frame = 220usize;
    let total_frames = 540usize;

    println!(
        "[phi_render:01_unfold] seed={} target_nodes={} frames={} res={}x{}@{}fps -> {}",
        opts.graph_seed,
        target_nodes,
        total_frames,
        width,
        height,
        fps,
        opts.out_mp4.display()
    );

    let t0 = Instant::now();
    let mut space = PhiSpace::new_closed_s3(opts.graph_seed);
    let mut born_frame: Vec<usize> = vec![0; space.len()];

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
        ])
        .arg(&opts.out_mp4)
        .stdin(Stdio::piped())
        .spawn()
        .expect("failed to launch ffmpeg (is ffmpeg installed?)");
    let mut ff_in = BufWriter::new(ffmpeg.stdin.take().expect("ffmpeg stdin"));

    let mut hdr = vec![0.0f32; width * height * 3];
    let mut rgb = vec![0u8; width * height * 3];
    let mut splats: Vec<NodeSplat> = Vec::with_capacity(target_nodes);
    let mut lines: Vec<EdgeLine> = Vec::with_capacity(32_000);

    let mut unfold_q_saved: Vec<[i32; 4]> = Vec::new();
    let mut metric_dim = 0.0f64;
    let mut metric_beta = 0.0f64;
    let mut boundary_holes = 0usize;
    let mut wave_reg = None;
    let wave_params = ModelPreset::Waves.params();
    let wave_alg = wave_params.to_algebra();
    let mut wave_tick = 0usize;
    let mut wave_step_acc = 0.0f64;

    let keyframes = [
        (0usize, "frame_01_seed8.png"),
        (55usize, "frame_02_early.png"),
        (120usize, "frame_03_mid.png"),
        (212usize, "frame_04_full.png"),
        (268usize, "frame_05_wave.png"),
        (350usize, "frame_06_antipode.png"),
    ];

    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.52;
    let proj_scale = height.min(width) as f64 * 0.56;
    let res_scale = (height as f32 / 720.0).max(0.75);

    for frame in 0..total_frames {
        // Phase 1: Unfolding via pure relog-dc `diff1 + Split`.
        if frame >= seed_hold_frames && frame <= unfold_end_frame {
            let u = (frame - seed_hold_frames) as f64
                / (unfold_end_frame - seed_hold_frames) as f64;
            let eased = u.powf(1.25);
            let desired = if frame == unfold_end_frame {
                target_nodes
            } else {
                (8.0 * (target_nodes as f64 / 8.0).powf(eased)).round() as usize
            };
            let prev_len = space.len();
            if space.active_trace_count() < desired {
                space.unfold_to(desired, 40);
                if space.len() > born_frame.len() {
                    born_frame.resize(space.len(), frame);
                }
                for bf in born_frame.iter_mut().skip(prev_len) {
                    *bf = frame;
                }
            }
        }

        // Transition into settle phase: snapshot unfolded geometry and measure D, 1/r^beta.
        if frame == unfold_end_frame {
            unfold_q_saved = space.unfold_q().to_vec();
            boundary_holes = space.verify_closed_s3_boundary();
            let rep = measure_metric(&space);
            metric_dim = rep.dim;
            metric_beta = rep.beta_flux;
            println!(
                "[phi_render:01_unfold] unfolded N={} E={} T={} holes={} D={:.2} beta={:.2} in {:.2}s",
                rep.nodes,
                rep.edges,
                space.fabric.active_hold_count(4),
                boundary_holes,
                metric_dim,
                metric_beta,
                t0.elapsed().as_secs_f64()
            );
        }

        // Transition into live wave phase: place a clean spherical Gaussian pulse at the top pole
        // (`max q[2]`, which sits at the top of the 3D projection) and evolve strictly via step_regime.
        if frame == settle_end_frame {
            let n = space.len();
            let adj = space.build_adj();
            let top_trace = (0..n)
                .filter(|&u| space.is_trace(u))
                .max_by_key(|&u| unfold_q_saved[u][2])
                .unwrap_or(0);
            let d_top = bfs_dist(&adj, top_trace);
            for u in 0..n {
                if !space.is_trace(u) {
                    continue;
                }
                // Smooth wide spherical wavepacket (r <= 4 hops) -> crisp coherent spherical shell.
                let q = match d_top[u] {
                    0 => project_s3([46_000, 46_000, 0, 0], [Q_R, 0, 0, 0]),
                    1 => project_s3([51_000, 41_000, 0, 0], [Q_R, 0, 0, 0]),
                    2 => project_s3([57_500, 31_000, 0, 0], [Q_R, 0, 0, 0]),
                    3 => project_s3([62_500, 19_000, 0, 0], [Q_R, 0, 0, 0]),
                    4 => project_s3([64_800, 9_500, 0, 0], [Q_R, 0, 0, 0]),
                    _ => [Q_R, 0, 0, 0],
                };
                let st = PhiState::with_q(q, false);
                space.fabric.marks[u].state = st;
                space.fabric.marks[u].prev = st;
            }
            let reg = space
                .fabric
                .add_regime(wave_params.regime_spec(91), PhiState::rest());
            let scope_ids: Vec<usize> = (0..n).filter(|&u| space.is_trace(u)).collect();
            space.fabric.bind_scope(reg, scope_ids);
            wave_reg = Some(reg);
            wave_tick = 0;
            wave_step_acc = 0.0;
        } else if frame > settle_end_frame
            && let Some(reg) = wave_reg
        {
            // ~0.75 ticks/frame -> ~60 pure integer ticks over 80 frames: sweeps top -> equator -> bottom.
            wave_step_acc += 0.75;
            while wave_step_acc >= 1.0 {
                space.fabric.step_regime(reg, &wave_alg);
                wave_tick += 1;
                wave_step_acc -= 1.0;
            }
        }

        // Camera trajectory: non-zero initial 4D tilt so all 8 vertices of the 16-cell are distinct.
        let frac = frame as f64 / (total_frames - 1) as f64;
        let yaw = 0.45 + frac * std::f64::consts::TAU * 1.15;
        let pitch = 0.26 + 0.10 * (frac * std::f64::consts::TAU * 1.2).sin();
        let w_rot = 0.46 + 0.24 * (frac * std::f64::consts::TAU * 0.9).sin();

        let n = space.len();
        let active_n = space.active_trace_count();
        let active_e = space.fabric.active_hold_count(2);
        let active_t = space.fabric.active_hold_count(4);

        let mut projected: Vec<Option<(f32, f32, f32, f32)>> = vec![None; n];
        for (u, slot) in projected.iter_mut().enumerate() {
            if !space.is_trace(u) {
                continue;
            }
            let q = if !unfold_q_saved.is_empty() {
                unfold_q_saved[u]
            } else {
                space.fabric.marks[u].state.q
            };
            *slot = project_s3_to_screen(q, yaw, pitch, w_rot, cx, cy, proj_scale);
        }

        splats.clear();
        lines.clear();

        let in_wave = frame >= settle_end_frame;

        if !in_wave {
            let density_scale = (8.0 / active_n.max(8) as f32).powf(0.42);
            let base_rad = (1.20 + 6.8 * density_scale).clamp(1.20, 8.0) * res_scale;
            // Translucent glowing azure manifold on dense 36k-48k sphere, bright sparks on growth.
            let base_alpha = (0.024 + 1.45 * (8.0 / active_n.max(8) as f32).powf(0.68))
                .clamp(0.022, 1.55);

            let edge_stride = if active_e <= 2_600 {
                1usize
            } else if active_e <= 14_000 {
                (active_e / 2_600).max(2)
            } else {
                (active_e / 4_000).max(6)
            };
            let edge_base_alpha = (0.36 * (24.0 / active_e.max(24) as f32).powf(0.55))
                .clamp(0.010, 0.38);

            for (idx, h) in space.fabric.holds.iter().enumerate() {
                if !h.active || h.kind != HoldKind::Link || h.members.len() != 2 {
                    continue;
                }
                let u = h.members[0];
                let v = h.members[1];
                let bu = born_frame.get(u).copied().unwrap_or(0);
                let bv = born_frame.get(v).copied().unwrap_or(0);
                let youngest = frame.saturating_sub(bu.max(bv));
                let is_fresh = youngest <= 10
                    && frame >= seed_hold_frames
                    && frame < unfold_end_frame
                    && active_e <= 28_000;

                if !is_fresh && (idx % edge_stride != 0) {
                    continue;
                }
                if let (Some((x0, y0, d0, _)), Some((x1, y1, d1, _))) = (projected[u], projected[v])
                {
                    let depth = 0.5 * (d0 + d1);
                    if is_fresh {
                        let flash = (1.0 - youngest as f32 / 11.0).powi(2);
                        let a = (edge_base_alpha * 0.6 + 0.34 * flash * density_scale.max(0.16))
                            * depth;
                        lines.push(EdgeLine {
                            x0,
                            y0,
                            x1,
                            y1,
                            r: 1.00 * a,
                            g: (0.46 + 0.22 * flash) * a,
                            b: (0.08 + 0.42 * (1.0 - flash)) * a,
                        });
                    } else {
                        let a = edge_base_alpha * depth;
                        lines.push(EdgeLine {
                            x0,
                            y0,
                            x1,
                            y1,
                            r: 0.14 * a,
                            g: 0.66 * a,
                            b: 1.00 * a,
                        });
                    }
                }
            }

            // Trace nodes: freshly split mediators spark vivid amber-orange, cooling to luminous sky-blue.
            for (u, proj) in projected.iter().enumerate() {
                let Some((sx, sy, depth, _)) = *proj else {
                    continue;
                };
                let age = frame.saturating_sub(born_frame.get(u).copied().unwrap_or(0));
                let flash = if frame < seed_hold_frames {
                    1.0
                } else if age <= 16 && frame < unfold_end_frame + 4 {
                    let fade_end =
                        ((unfold_end_frame + 4).saturating_sub(frame) as f32 / 8.0).min(1.0);
                    (1.0 - age as f32 / 17.0).powf(1.8) * fade_end
                } else {
                    0.0
                };
                let a = (base_alpha * (1.0 + 4.4 * flash)) * depth;
                let r = (0.12 + 0.88 * flash) * a;
                let g = (0.64 - 0.16 * flash) * a;
                let b = (1.00 - 0.92 * flash) * a;
                let rad = base_rad * (1.0 + 0.42 * flash);
                splats.push(NodeSplat { sx, sy, rad, r, g, b });
            }
        } else {
            // Wave phase: calm sky-blue sphere + vivid glowing amber-orange / azure spherical wave.
            let inv_qr = 1.0 / (Q_R as f32);
            let bg_alpha = (0.013 * (24_000.0 / active_n.max(1000) as f32).powf(0.55))
                .clamp(0.006, 0.024);
            for (u, proj) in projected.iter().enumerate() {
                let Some((sx, sy, depth, _)) = *proj else {
                    continue;
                };
                let mk = &space.fabric.marks[u];
                let q = mk.state.q;
                let pq = mk.prev.q;
                let amp = (q[1] as f32 * inv_qr).abs();
                let vel = ((q[1] - pq[1]) as f32 * inv_qr).abs();
                let energy = amp * 3.8 + vel * 13.5;

                if energy > 0.10 {
                    let w = ((energy - 0.10) / 0.32).clamp(0.0, 2.8);
                    let intensity = (0.058 + 0.56 * w * w) * depth;
                    let hot = (w * 0.62).min(1.0);
                    splats.push(NodeSplat {
                        sx,
                        sy,
                        rad: (1.55 + 1.15 * hot).min(2.8) * res_scale,
                        r: (0.16 + 0.84 * hot) * intensity,
                        g: (0.72 - 0.22 * hot) * intensity,
                        b: (1.00 - 0.92 * hot) * intensity,
                    });
                } else {
                    let a = bg_alpha * depth;
                    splats.push(NodeSplat {
                        sx,
                        sy,
                        rad: 1.12 * res_scale,
                        r: 0.08 * a,
                        g: 0.38 * a,
                        b: 0.78 * a,
                    });
                }
            }
        }

        let seed = opts.graph_seed;
        let (line1, line2) = if !in_wave {
            if frame < unfold_end_frame {
                (
                    format!("RELOG-PHI 01 | SEED={seed} | CLOSED S3 UNFOLD"),
                    format!("TRACES={active_n} | LINKS={active_e} | TETS={active_t} | HOLES=0"),
                )
            } else {
                (
                    format!("RELOG-PHI 01 | SEED={seed} | CLOSED S3 MANIFOLD"),
                    format!(
                        "TRACES={active_n} | D={metric_dim:.2} | FLUX 1/R^{metric_beta:.2} | HOLES={boundary_holes}"
                    ),
                )
            }
        } else {
            (
                format!("RELOG-PHI 01 | SEED={seed} | CAUSAL WAVE T={wave_tick:03}"),
                format!(
                    "TRACES={active_n} | D={metric_dim:.2} | FLUX 1/R^{metric_beta:.2} | HOLES={boundary_holes}"
                ),
            )
        };

        render_unfold_frame(
            &splats, &lines, width, height, &line1, &line2, &mut hdr, &mut rgb,
        );

        ff_in
            .write_all(&rgb)
            .expect("failed writing frame to ffmpeg");

        for &(kf, name) in &keyframes {
            if frame == kf {
                let kf_path = opts.out_dir.join(name);
                save_ppm_as_png(&rgb, width, height, &kf_path);
            }
        }

        if frame % 50 == 0 || frame + 1 == total_frames {
            println!(
                "[01_unfold frame {:3}/{total_frames}] N={active_n:5} E={active_e:6} splats={:5} lines={:5}",
                frame + 1,
                splats.len(),
                lines.len()
            );
        }
    }

    let _ = ff_in.flush();
    drop(ff_in);
    let status = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(status.success(), "ffmpeg exited with {status}");

    println!(
        "[phi_render:01_unfold] DONE -> {} in {:.2}s",
        opts.out_mp4.display(),
        t0.elapsed().as_secs_f64()
    );
}
