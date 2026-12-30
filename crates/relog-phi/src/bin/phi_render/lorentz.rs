//! Scene `06_lorentz`: Live unified `AXIS_EM` Lorentz force `q (v × B)` on closed `S³`.
//!
//! Launches three real 3D Skyrmion particles (`p⁺`, `e⁻`, `n⁰`) from the same origin with identical
//! initial velocity `v_x > 0` into the exact same uniform static magnetic field `B_z > 0`
//! (`A_y = B_z · x`, `E = 0`, `φ = 0`) strictly inside `relog_dc::Fabric::step_regime` / Metal-CUDA
//! `GpuBatch`:
//! - Proton `p⁺` (`S³_p`, `iso = +Q_R`, warm amber) deflects downward (`-y`).
//! - Electron `e⁻` (`S³_e`, vivid cyan) deflects upward (`+y`).
//! - Neutron `n⁰` (`S³_p`, `iso = -Q_R`, cool silver) travels straight (`y ≈ 0`).
//!
//! Hard invariant: tangent-space coordinates are strictly read-only for `t = 0` placement and 3D
//! visualization and are never read by `Fabric` or `GpuBatch`.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::{HoldKind, MarkId, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_V4, FieldConfig, PhiAlgebra,
    PhiState, Q_R, Q_SCALE, project_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;

use crate::{CliOpts, blend_px, draw_hud_bar, draw_text, save_ppm_as_png};

fn seed_moving_skyrmion(
    space: &mut PhiSpace,
    coords: &[[f64; 3]],
    center: [f64; 3],
    vel: [f64; 3],
    radius: f64,
    on_electron: bool,
    iso_val: i32,
) {
    let eval_q = |p: [f64; 3], ctr: [f64; 3]| -> [i32; 4] {
        let dx = p[0] - ctr[0];
        let dy = p[1] - ctr[1];
        let dz = p[2] - ctr[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let f = std::f64::consts::PI * (-r / radius).exp();
        let c = f.cos();
        let s = f.sin();
        let raw = if r < 1e-12 {
            [(c * Q_R as f64).round() as i64, 0, 0, 0]
        } else {
            [
                (c * Q_R as f64).round() as i64,
                (s * dx / r * Q_R as f64).round() as i64,
                (s * dy / r * Q_R as f64).round() as i64,
                (s * dz / r * Q_R as f64).round() as i64,
            ]
        };
        project_s3(raw, [Q_R, 0, 0, 0])
    };
    let prev_center = [center[0] - vel[0], center[1] - vel[1], center[2] - vel[2]];
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q_cur = eval_q(coords[u], center);
        let q_prev = eval_q(coords[u], prev_center);
        let mut st = PhiState::rest();
        let mut pr = PhiState::rest();
        if on_electron {
            st.qe = q_cur;
            pr.qe = q_prev;
        } else {
            st.q = q_cur;
            pr.q = q_prev;
            st.iso = iso_val;
            pr.iso = iso_val;
        }
        space.fabric.marks[u].state = st;
        space.fabric.marks[u].prev = pr;
    }
}

fn core_centroid(space: &PhiSpace, coords: &[[f64; 3]], on_electron: bool) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut wsum = 0.0f64;
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q0 = if on_electron {
            space.fabric.marks[u].state.qe[0]
        } else {
            space.fabric.marks[u].state.q[0]
        };
        let exc = (Q_R - q0).max(0) as f64;
        if exc > (Q_R as f64) * 0.55 {
            let w = exc * exc;
            sum[0] += coords[u][0] * w;
            sum[1] += coords[u][1] * w;
            sum[2] += coords[u][2] * w;
            wsum += w;
        }
    }
    if wsum > 0.0 {
        [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
    } else {
        [0.0; 3]
    }
}

#[derive(Clone, Copy)]
struct CorePt {
    pos: [f32; 3],
    exc: f32,
}

struct ParticleSnap {
    pts: Vec<CorePt>,
    centroid: [f64; 3],
}

fn capture_particle(space: &PhiSpace, coords: &[[f64; 3]], on_electron: bool) -> ParticleSnap {
    let mut pts = Vec::new();
    let inv_2qr = 1.0 / (2.0 * Q_R as f64);
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q0 = if on_electron {
            space.fabric.marks[u].state.qe[0]
        } else {
            space.fabric.marks[u].state.q[0]
        };
        let exc = ((Q_R - q0) as f64 * inv_2qr) as f32;
        if exc > 0.72 {
            let p = coords[u];
            pts.push(CorePt {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                exc,
            });
        }
    }
    ParticleSnap {
        pts,
        centroid: core_centroid(space, coords, on_electron),
    }
}

#[allow(clippy::too_many_arguments)]
fn simulate_particle(
    base: &PhiSpace,
    coords: &[[f64; 3]],
    edges: &[(usize, MarkId, MarkId)],
    traces: &[MarkId],
    start: [f64; 3],
    vel: [f64; 3],
    bz: f64,
    on_electron: bool,
    iso_val: i32,
    ticks: usize,
) -> (Vec<ParticleSnap>, i64) {
    let mut s = base.clone();
    seed_moving_skyrmion(&mut s, coords, start, vel, 2.45, on_electron, iso_val);
    for &(eid, u, v) in edges {
        let xm = 0.5 * (coords[u][0] + coords[v][0]);
        let dy = coords[v][1] - coords[u][1];
        let a = (bz * xm * dy).round() as i64;
        s.fabric.holds[eid].val = a;
        s.fabric.holds[eid].prev_val = a;
    }
    let mut alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 64,
        skyrme_q: 1600,
        keep_bulk_q: Q_SCALE,
        pion_m_q: 3,
        v4_q: 50,
    });
    alg.e_stiffness_q = 64;
    alg.e_skyrme_q = 1600;
    alg.e_keep_bulk_q = Q_SCALE;
    alg.e_pion_m_q = 3;
    alg.e_v4_q = 50;
    alg.em_c2_q = 0; // hold uniform static B_z background constant (`E = 0, φ = 0`)
    alg.coul_g_q = 0;
    alg.coul_f_q = 4096;

    let axes = if on_electron {
        vec![AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM]
    } else if iso_val != Q_R {
        vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_ISOSPIN, AXIS_EM]
    } else {
        vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM]
    };
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 66,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces.to_vec());

    let mut gpu = GpuBatch::new();
    let mut snaps = Vec::with_capacity(ticks + 1);
    snaps.push(capture_particle(&s, coords, on_electron));
    for _ in 0..ticks {
        gpu.step_n_resident(&mut s.fabric, reg, &alg, 1);
        snaps.push(capture_particle(&s, coords, on_electron));
    }
    let charge = if on_electron {
        s.lepton_charge_diff3(&alg)
    } else {
        s.nucleon_charges_diff3(&alg).0
    };
    (snaps, charge)
}

#[derive(Clone, Copy)]
struct Splat {
    sx: f32,
    sy: f32,
    rad: f32,
    r: f32,
    g: f32,
    b: f32,
}

#[allow(clippy::too_many_arguments)]
fn project_pt(
    p: [f64; 3],
    center_x: f64,
    yaw: f64,
    pitch: f64,
    cam_dist: f64,
    focal: f64,
    cx: f64,
    cy_scr: f64,
) -> Option<(f32, f32, f64, f64)> {
    let px = p[0] - center_x;
    let py = p[1];
    let pz = p[2];
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let rx = px * cy + pz * sy;
    let rz0 = -px * sy + pz * cy;
    let ry = py * cp - rz0 * sp;
    let rz = py * sp + rz0 * cp;
    let z_cam = cam_dist - rz;
    if z_cam < 1.5 {
        return None;
    }
    let iz = focal / z_cam;
    let sx = (cx + rx * iz) as f32;
    let sy_p = (cy_scr - ry * iz) as f32;
    Some((sx, sy_p, rz, iz))
}

#[allow(clippy::too_many_arguments)]
fn draw_segment_hdr(
    hdr: &mut [f32],
    width: usize,
    height: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    col: [f32; 3],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = (dist / (radius * 0.45).max(1.0)).ceil().max(1.0) as usize;
    let r_cut = radius * 2.6;
    let r_cut2 = r_cut * r_cut;
    let inv2s2 = 1.0 / (2.0 * radius * radius).max(1e-4);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let px = x0 + dx * t;
        let py = y0 + dy * t;
        let ri = r_cut.ceil() as isize;
        let cx_i = px.round() as isize;
        let cy_i = py.round() as isize;
        let ix0 = (cx_i - ri).max(0);
        let ix1 = (cx_i + ri).min(width as isize - 1);
        let iy0 = (cy_i - ri).max(0);
        let iy1 = (cy_i + ri).min(height as isize - 1);
        for yy in iy0..=iy1 {
            let oy = yy as f32 - py;
            let oy2 = oy * oy;
            let row = yy as usize * width;
            for xx in ix0..=ix1 {
                let ox = xx as f32 - px;
                let d2 = ox * ox + oy2;
                if d2 < r_cut2 {
                    let g = (-d2 * inv2s2).exp();
                    let off = (row + xx as usize) * 3;
                    hdr[off] += col[0] * g;
                    hdr[off + 1] += col[1] * g;
                    hdr[off + 2] += col[2] * g;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_bz_symbol(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    rad: f32,
    col: [u8; 3],
    alpha: f32,
) {
    let ri = (rad + 2.0).ceil() as isize;
    let cx_i = cx.round() as isize;
    let cy_i = cy.round() as isize;
    let x0 = (cx_i - ri).max(0);
    let x1 = (cx_i + ri).min(width as isize - 1);
    let y0 = (cy_i - ri).max(68);
    let y1 = (cy_i + ri).min(height as isize - 58);
    for yy in y0..=y1 {
        let dy = yy as f32 - cy;
        for xx in x0..=x1 {
            let dx = xx as f32 - cx;
            let r = (dx * dx + dy * dy).sqrt();
            // Outer ring `r ≈ rad` + center dot `r < 2.2` representing `⊙ B_z` out of screen.
            if (r - rad).abs() < 1.15 || r < 2.1 {
                let w = if r < 2.1 {
                    alpha * 1.15
                } else {
                    alpha * (1.0 - (r - rad).abs() / 1.15)
                };
                blend_px(rgb, width, height, xx, yy, col, w.clamp(0.0, 0.9));
            }
        }
    }
}

pub fn run_lorentz_scene(opts: &CliOpts) {
    fs::create_dir_all(&opts.out_dir).expect("failed to create output directory");
    if let Some(parent) = opts.out_mp4.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let width = opts.width;
    let height = opts.height;
    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render:lorentz] backend={backend} ({device}) nodes={} seed={} res={}x{}@{}fps",
        opts.nodes, opts.graph_seed, width, height, opts.fps
    );

    let t_total = Instant::now();
    let mut base = PhiSpace::new(GraphConfig::closed_s3(), opts.graph_seed);
    base.unfold_to(opts.nodes, 220);
    let active_n = base.active_trace_count();
    let coords = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let edges: Vec<(usize, MarkId, MarkId)> = base
        .fabric
        .holds
        .iter()
        .filter(|h| h.active && h.kind == HoldKind::Link && h.members.len() == 2)
        .map(|h| (h.id, h.members[0], h.members[1]))
        .collect();
    println!(
        "[phi_render:lorentz] closed S³ unfolded: N={active_n} in {:.2}s",
        t_total.elapsed().as_secs_f64()
    );

    let start = [-3.0, 0.0, 0.0];
    let vel = [0.22, 0.0, 0.0];
    let bz = 14_000.0;
    let sim_ticks = 42usize;

    let t_sim = Instant::now();
    let (snaps_p, b_p) =
        simulate_particle(&base, &coords, &edges, &traces, start, vel, bz, false, Q_R, sim_ticks);
    let (snaps_e, l_e) =
        simulate_particle(&base, &coords, &edges, &traces, start, vel, bz, true, Q_R, sim_ticks);
    let (snaps_n, b_n) =
        simulate_particle(&base, &coords, &edges, &traces, start, vel, bz, false, -Q_R, sim_ticks);

    let p0 = snaps_p[0].centroid;
    let pf = snaps_p[sim_ticks].centroid;
    let ef = snaps_e[sim_ticks].centroid;
    let nf = snaps_n[sim_ticks].centroid;
    println!(
        "[phi_render:lorentz] simulated {sim_ticks} ticks in {:.2}s | B(p+)={b_p} dy={:+.2} | L(e-)={l_e} dy={:+.2} | B(n0)={b_n} dy={:+.2}",
        t_sim.elapsed().as_secs_f64(),
        pf[1] - p0[1],
        ef[1] - p0[1],
        nf[1] - p0[1],
    );
    assert_eq!(
        (b_p, l_e, b_n),
        (1, 1, 1),
        "all three Lorentz particles must conserve exact topological charge"
    );

    let hold_start = 18usize;
    let sub_steps = 3usize;
    let flight_frames = sim_ticks * sub_steps;
    let hold_end = 56usize;
    let total_frames = hold_start + flight_frames + hold_end;

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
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
    let res_scale = (height as f32 / 720.0).max(0.75);

    let center_x = 0.5 * (start[0] + nf[0]);
    let view_r = 5.4f64;
    let cam_dist = view_r * 2.55;
    let focal = (width as f64 * 0.76).min(height as f64 * 1.20);
    let cx = width as f64 * 0.50;
    let cy_scr = height as f64 * 0.51;

    let t_rend = Instant::now();
    for frame in 0..total_frames {
        hdr.fill(0.0);

        let (t_f, yaw, pitch) = if frame < hold_start {
            (0.0f64, 0.0f64, 0.08f64)
        } else if frame < hold_start + flight_frames {
            let f = (frame - hold_start) as f64 / sub_steps as f64;
            let p = f / sim_ticks as f64;
            (f, 0.14 * (p * std::f64::consts::PI).sin(), 0.08 + 0.06 * p)
        } else {
            let u = (frame - hold_start - flight_frames) as f64 / (hold_end.max(1) as f64);
            let orbit = (u * std::f64::consts::TAU).sin();
            (sim_ticks as f64, 0.28 * orbit, 0.14 + 0.10 * (1.0 - (u * std::f64::consts::TAU).cos()) * 0.5)
        };

        let t_idx = (t_f.floor() as usize).min(sim_ticks);
        let t_next = (t_idx + 1).min(sim_ticks);
        let frac_t = (t_f - t_idx as f64).clamp(0.0, 1.0);

        let lerp3 = |a: [f64; 3], b: [f64; 3], f: f64| -> [f64; 3] {
            [
                a[0] + (b[0] - a[0]) * f,
                a[1] + (b[1] - a[1]) * f,
                a[2] + (b[2] - a[2]) * f,
            ]
        };

        let cp_cur = lerp3(snaps_p[t_idx].centroid, snaps_p[t_next].centroid, frac_t);
        let ce_cur = lerp3(snaps_e[t_idx].centroid, snaps_e[t_next].centroid, frac_t);
        let cn_cur = lerp3(snaps_n[t_idx].centroid, snaps_n[t_next].centroid, frac_t);

        // 1. Draw glowing trajectory trails in HDR behind each particle.
        let draw_trail = |hdr: &mut [f32], snaps: &[ParticleSnap], tip: [f64; 3], col: [f32; 3]| {
            let mut prev = project_pt(snaps[0].centroid, center_x, yaw, pitch, cam_dist, focal, cx, cy_scr);
            for (k, snap_k) in snaps.iter().enumerate().take(t_idx + 1).skip(1) {
                let cur = project_pt(snap_k.centroid, center_x, yaw, pitch, cam_dist, focal, cx, cy_scr);
                if let (Some((x0, y0, _, _)), Some((x1, y1, _, _))) = (prev, cur) {
                    let age = 0.35 + 0.65 * (k as f32 / (t_idx.max(1) as f32));
                    let c = [col[0] * age, col[1] * age, col[2] * age];
                    draw_segment_hdr(hdr, width, height, x0, y0, x1, y1, 2.2 * res_scale, c);
                }
                prev = cur;
            }
            if frac_t > 1e-3 {
                let cur = project_pt(tip, center_x, yaw, pitch, cam_dist, focal, cx, cy_scr);
                if let (Some((x0, y0, _, _)), Some((x1, y1, _, _))) = (prev, cur) {
                    draw_segment_hdr(hdr, width, height, x0, y0, x1, y1, 2.2 * res_scale, col);
                }
            }
        };

        draw_trail(&mut hdr, &snaps_n, cn_cur, [0.16, 0.22, 0.30]);
        draw_trail(&mut hdr, &snaps_p, cp_cur, [0.42, 0.20, 0.02]);
        draw_trail(&mut hdr, &snaps_e, ce_cur, [0.02, 0.34, 0.44]);

        // 2. Render volumetric 3D Skyrmion cores (smoothly shifted by sub-tick displacement).
        let mut splats: Vec<Splat> = Vec::with_capacity(2000);
        let push_core = |splats: &mut Vec<Splat>,
                         snap: &ParticleSnap,
                         shift: [f64; 3],
                         col: [f32; 3],
                         gain: f32| {
            for pt in &snap.pts {
                let p = [
                    pt.pos[0] as f64 + shift[0],
                    pt.pos[1] as f64 + shift[1],
                    pt.pos[2] as f64 + shift[2],
                ];
                let Some((sx, sy_p, rz, iz)) =
                    project_pt(p, center_x, yaw, pitch, cam_dist, focal, cx, cy_scr)
                else {
                    continue;
                };
                if sx < 4.0 || sx >= width as f32 - 4.0 || sy_p < 4.0 || sy_p >= height as f32 - 4.0
                {
                    continue;
                }
                let depth_norm = ((rz + view_r) / (2.0 * view_r)).clamp(0.0, 1.0) as f32;
                let depth_fade = 0.35 + 0.65 * depth_norm * depth_norm;
                let pw = ((pt.exc - 0.72) / 0.28).clamp(0.0, 1.0);
                let intensity = (0.20 + gain * pw.powf(1.35)) * depth_fade;
                let rad = ((0.22 + 0.14 * pw) * (iz as f32 * 0.18))
                    .clamp(3.0 * res_scale, 7.6 * res_scale);
                splats.push(Splat {
                    sx,
                    sy: sy_p,
                    rad,
                    r: col[0] * intensity,
                    g: col[1] * intensity,
                    b: col[2] * intensity,
                });
            }
        };

        let shift_p = [
            cp_cur[0] - snaps_p[t_idx].centroid[0],
            cp_cur[1] - snaps_p[t_idx].centroid[1],
            cp_cur[2] - snaps_p[t_idx].centroid[2],
        ];
        let shift_e = [
            ce_cur[0] - snaps_e[t_idx].centroid[0],
            ce_cur[1] - snaps_e[t_idx].centroid[1],
            ce_cur[2] - snaps_e[t_idx].centroid[2],
        ];
        let shift_n = [
            cn_cur[0] - snaps_n[t_idx].centroid[0],
            cn_cur[1] - snaps_n[t_idx].centroid[1],
            cn_cur[2] - snaps_n[t_idx].centroid[2],
        ];

        // Neutron (cool silver), Proton (warm golden-amber), Electron (vivid cyan).
        push_core(&mut splats, &snaps_n[t_idx], shift_n, [0.58, 0.72, 0.96], 1.45);
        push_core(&mut splats, &snaps_p[t_idx], shift_p, [1.00, 0.46, 0.03], 1.75);
        push_core(&mut splats, &snaps_e[t_idx], shift_e, [0.05, 0.84, 1.00], 1.75);

        for sp in &splats {
            let r_cut = sp.rad * 3.0;
            let r_cut2 = r_cut * r_cut;
            let inv2s2 = 1.0 / (2.0 * sp.rad * sp.rad).max(1e-4);
            let ri = r_cut.ceil() as isize;
            let cx_i = sp.sx.round() as isize;
            let cy_i = sp.sy.round() as isize;
            let x0 = (cx_i - ri).max(0);
            let x1 = (cx_i + ri).min(width as isize - 1);
            let y0 = (cy_i - ri).max(0);
            let y1 = (cy_i + ri).min(height as isize - 1);
            for py in y0..=y1 {
                let dy = py as f32 - sp.sy;
                let dy2 = dy * dy;
                let row = py as usize * width;
                for px in x0..=x1 {
                    let dx = px as f32 - sp.sx;
                    let d2 = dx * dx + dy2;
                    if d2 < r_cut2 {
                        let g = (-d2 * inv2s2).exp();
                        let off = (row + px as usize) * 3;
                        hdr[off] += sp.r * g;
                        hdr[off + 1] += sp.g * g;
                        hdr[off + 2] += sp.b * g;
                    }
                }
            }
        }

        // 3. Tone-map HDR -> sRGB.
        for i in 0..(width * height) {
            let r = hdr[i * 3] + 0.0024;
            let g = hdr[i * 3 + 1] + 0.0044;
            let b = hdr[i * 3 + 2] + 0.0096;
            let tr = r / (1.0 + r * 0.72);
            let tg = g / (1.0 + g * 0.72);
            let tb = b / (1.0 + b * 0.72);
            rgb[i * 3] = (tr.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
            rgb[i * 3 + 1] = (tg.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
            rgb[i * 3 + 2] = (tb.clamp(0.0, 1.0).powf(1.0 / 2.1) * 255.0) as u8;
        }

        // 4. Subtle uniform magnetic field `⊙ B_z` lattice indicators + straight `y = 0` reference line.
        for gx in -2..=2 {
            for gy in -2..=2 {
                let bx = center_x + (gx as f64) * 1.8;
                let by = (gy as f64) * 1.35;
                if let Some((sx, sy_p, _, _)) =
                    project_pt([bx, by, 0.0], center_x, yaw, pitch, cam_dist, focal, cx, cy_scr)
                {
                    draw_bz_symbol(&mut rgb, width, height, sx, sy_p, 8.0 * res_scale, [74, 118, 162], 0.26);
                }
            }
        }
        // Dashed horizontal reference axis along y = 0.
        for k in 0..80 {
            if k % 3 == 2 {
                continue;
            }
            let x = start[0] - 0.8 + (k as f64 / 79.0) * (nf[0] - start[0] + 2.4);
            if let Some((sx, sy_p, _, _)) =
                project_pt([x, 0.0, 0.0], center_x, yaw, pitch, cam_dist, focal, cx, cy_scr)
            {
                let ix = sx.round() as isize;
                let iy = sy_p.round() as isize;
                blend_px(&mut rgb, width, height, ix, iy, [115, 145, 175], 0.26);
                blend_px(&mut rgb, width, height, ix, iy + 1, [115, 145, 175], 0.16);
            }
        }

        // Floating particle labels once tracks separate cleanly.
        if t_f >= 10.0 {
            let draw_tag = |rgb: &mut [u8], pos3: [f64; 3], dy_off: f32, col: [u8; 3], txt: &str| {
                if let Some((sx, sy_p, _, _)) =
                    project_pt(pos3, center_x, yaw, pitch, cam_dist, focal, cx, cy_scr)
                {
                    let lx = (sx + 26.0 * res_scale).clamp(16.0, width as f32 - 140.0) as usize;
                    let ly = (sy_p + dy_off * res_scale).clamp(76.0, height as f32 - 70.0) as usize;
                    draw_text(rgb, width, height, lx, ly, scale_hud, col, txt);
                }
            };
            draw_tag(&mut rgb, ce_cur, -26.0, [110, 232, 255], "E- (+Y)");
            draw_tag(&mut rgb, cn_cur, -8.0, [186, 208, 232], "N0 (0)");
            draw_tag(&mut rgb, cp_cur, 18.0, [255, 186, 108], "P+ (-Y)");
        }

        // 5. Top HUD bar + bottom live deflection readout.
        let phase_str = if frame < hold_start {
            "LAUNCH T=00".to_string()
        } else if frame < hold_start + flight_frames {
            format!("LORENTZ FLIGHT T={:02}", t_idx)
        } else {
            "FINAL DEFLECTION (3D VIEW)".to_string()
        };
        let line1 = format!(
            "RELOG-PHI 06 | SEED={} | N={}K | LORENTZ Q(V X B) | {phase_str}",
            opts.graph_seed,
            active_n / 1000
        );
        let line2 = "P+ AMBER (-Y) | E- CYAN (+Y) | N0 SILVER (0) | BZ OUT";
        draw_hud_bar(&mut rgb, width, height, &line1, line2);

        let footer = format!(
            "BZ > 0 (E = 0, PHI = 0)  |  DY(E-) = {:+.2}   DY(N0) = {:+.2}   DY(P+) = {:+.2} HOPS",
            ce_cur[1] - p0[1],
            cn_cur[1] - p0[1],
            cp_cur[1] - p0[1],
        );
        let tw = footer.len() * 6 * scale_hud;
        let lx = width.saturating_sub(tw) / 2;
        draw_text(&mut rgb, width, height, lx, height - 46, scale_hud, [178, 212, 236], &footer);

        ff_in.write_all(&rgb).expect("ffmpeg frame write failed");

        if frame == 6 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_start.png"));
        } else if frame == hold_start + flight_frames / 2 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_mid.png"));
        } else if frame == hold_start + flight_frames + 8 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_final.png"));
        }
    }

    drop(ff_in);
    let st = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(st.success(), "ffmpeg exited with {st}");
    println!(
        "[phi_render:lorentz] DONE -> {} | render={:.2}s total={:.2}s",
        opts.out_mp4.display(),
        t_rend.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
}
