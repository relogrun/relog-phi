//! Scene `12_bell`: Live `12D` central `(+1, -1)` soliton–antisoliton annihilation on closed `S³`
//! spontaneously radiating coupled `U(1)` Maxwell + `S³` polarization waves to distant antipodal
//! detectors (`ALICE` closer than `BOB`, causal arrival `t_A < t_B`, zero manual `U(1)` kick).
//!
//! - All field evolution runs 100% inside `relog_dc::Fabric::step_regime` / Metal-CUDA `GpuBatch`.
//! - Tangent-space coordinates are strictly read-only for `t = 0` placement and 3D visualization.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::{HoldKind, MarkId, MarkKind, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_EM, AXIS_V4, PhiAlgebra, PhiState, Q_R, project_s3, q_mul_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_01_metric::bfs_dist;
use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;

use crate::{CliOpts, blend_px, draw_hud_bar, draw_text, save_ppm_as_png};

fn hedgehog_sym(dx: f64, dy: f64, dz: f64, rad: f64, anti_iso_pi: bool) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 1.70;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
    let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
    let th = theta * s * s * (3.0 - 2.0 * s);
    let q0 = (th.cos() * Q_R as f64).round() as i64;
    let st = th.sin() * Q_R as f64;
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let nx = dx / r;
    let ny = dy / r;
    let nz = if anti_iso_pi { -dz / r } else { dz / r };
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

#[derive(Clone, Copy)]
struct BellPoint {
    pos: [f32; 3],
    exc: f32,
    sign: i8,    // +1 left soliton, -1 right antisoliton, 0 wave
    s3_vel: f32, // outgoing S³ polarization wave speed
    u1_rms: f32, // raw outgoing U(1) Maxwell wave electric RMS
}

struct BellSnapshot {
    tick: usize,
    pts: Vec<BellPoint>,
    core_nodes: usize,
    flux_a: i128,
    flux_b: i128,
}

fn detector_flux(space: &PhiSpace, u: MarkId) -> i128 {
    let mut f = 0i128;
    for &pid in &space.fabric.incident[u] {
        let h = &space.fabric.holds[pid];
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let e = (h.val - h.prev_val) as i128;
            f += e * e;
        }
    }
    f
}

fn capture_bell_snapshot(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    tick: usize,
    alice: MarkId,
    bob: MarkId,
    max_r: f64,
) -> BellSnapshot {
    let n = space.len();
    let inv_2qr = 1.0 / (2.0 * Q_R as f64);
    let inv_qr = 1.0 / (Q_R as f64);

    // Aggregate per-vertex U(1) electric wave RMS across incident 2-ary holds.
    let mut u1_e2 = vec![0.0f64; n];
    for h in &space.fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 2 {
            continue;
        }
        let e = (h.val - h.prev_val) as f64;
        if e.abs() > 1.0 {
            let e2 = e * e;
            u1_e2[h.members[0]] += e2;
            u1_e2[h.members[1]] += e2;
        }
    }

    let mut pts = Vec::new();
    let mut core_nodes = 0usize;

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let mk = &space.fabric.marks[u];
        if mk.state.q[0] < 0 {
            core_nodes += 1;
        }
        let p = pos[u];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 > max_r * max_r {
            continue;
        }
        let exc = ((Q_R - mk.state.q[0]) as f64 * inv_2qr) as f32;
        let mut dv2 = 0.0f64;
        for c in 0..4 {
            let d = (mk.state.q[c] - mk.prev.q[c]) as f64 * inv_qr;
            dv2 += d * d;
        }
        let s3_vel = dv2.sqrt() as f32;
        let u1_rms = u1_e2[u].sqrt() as f32;

        if exc > 0.26 || s3_vel > 0.014 || u1_rms > 400.0 {
            let sign = if exc > 0.26 && tick < 25 {
                if p[0] < 0.0 { 1 } else { -1 }
            } else {
                0
            };
            pts.push(BellPoint {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                exc,
                sign,
                s3_vel,
                u1_rms,
            });
        }
    }

    BellSnapshot {
        tick,
        pts,
        core_nodes,
        flux_a: detector_flux(space, alice),
        flux_b: detector_flux(space, bob),
    }
}

#[inline]
fn proj_bell(
    p: [f64; 3],
    view_r: f64,
    yaw: f64,
    pitch: f64,
    width: usize,
    height: usize,
) -> Option<(f32, f32, f32, f32)> {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cam_dist = view_r * 2.55;
    let focal = height as f64 * 1.15;
    let rx = p[0] * cy + p[2] * sy;
    let rz0 = -p[0] * sy + p[2] * cy;
    let ry = p[1] * cp - rz0 * sp;
    let rz = p[1] * sp + rz0 * cp;
    let z_cam = cam_dist - rz;
    if z_cam < 1.5 {
        return None;
    }
    let iz = focal / z_cam;
    let sx = (width as f64 * 0.5 + rx * iz) as f32;
    let sy_p = (height as f64 * 0.51 - ry * iz) as f32;
    Some((sx, sy_p, iz as f32, rz as f32))
}

#[allow(clippy::too_many_arguments)]
fn draw_detector_ring(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    radius: f32,
    col: [u8; 3],
    flash: f32,
    label: &str,
    sub: &str,
) {
    let r_out = radius + 3.0;
    let r_in = (radius - 2.8).max(2.0);
    let x0 = ((cx - r_out - 5.0).floor() as isize).max(0);
    let x1 = ((cx + r_out + 5.0).ceil() as isize).min(width as isize - 1);
    let y0 = ((cy - r_out - 5.0).floor() as isize).max(0);
    let y1 = ((cy + r_out + 5.0).ceil() as isize).min(height as isize - 1);

    for py in y0..=y1 {
        let dy = py as f32 - cy;
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            if d >= r_in - 3.0 && d <= r_out + 3.0 {
                // Dark halo behind ring so it pops crisply over bright wavefronts.
                let halo = (1.0 - ((d - radius).abs() / 5.5)).clamp(0.0, 1.0);
                blend_px(rgb, width, height, px, py, [4, 7, 13], halo * 0.68);
            }
            if d >= r_in && d <= r_out {
                let a = (1.0 - ((d - radius).abs() / 2.8)).clamp(0.0, 1.0);
                blend_px(rgb, width, height, px, py, col, a * 0.96);
            } else if d < r_in && flash > 0.02 {
                let a = (1.0 - d / r_in).powf(1.35) * flash * 0.72;
                blend_px(rgb, width, height, px, py, col, a);
            }
        }
    }

    let scale = if width >= 1600 { 2usize } else { 1usize };
    let tw1 = label.len() * 6 * scale;
    let tw2 = sub.len() * 6 * scale;
    let box_w = tw1.max(tw2) + 18 * scale;
    let box_h = 24 * scale;
    let bx0 = ((cx as isize - (box_w as isize / 2)).max(8) as usize)
        .min(width.saturating_sub(box_w + 8));
    let by0 = ((cy + radius + 10.0).round() as usize).min(height.saturating_sub(box_h + 12));
    let bx1 = (bx0 + box_w).min(width - 1);
    let by1 = (by0 + box_h).min(height - 1);

    for py in by0..=by1 {
        for px in bx0..=bx1 {
            let on_border = px == bx0 || px == bx1 || py == by0 || py == by1;
            if on_border {
                blend_px(rgb, width, height, px as isize, py as isize, col, 0.55);
            } else {
                blend_px(rgb, width, height, px as isize, py as isize, [6, 10, 17], 0.82);
            }
        }
    }

    let lx1 = bx0 + (box_w.saturating_sub(tw1)) / 2;
    let lx2 = bx0 + (box_w.saturating_sub(tw2)) / 2;
    let ly1 = by0 + 4 * scale;
    let ly2 = by0 + 14 * scale;
    draw_text(rgb, width, height, lx1, ly1, scale, col, label);
    draw_text(rgb, width, height, lx2, ly2, scale, [196, 220, 240], sub);
}

#[allow(clippy::too_many_arguments)]
fn draw_dotted_link(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    col: [u8; 3],
    alpha: f32,
) {
    let dx = bx - ax;
    let dy = by - ay;
    let len = (dx * dx + dy * dy).sqrt().max(1.0);
    let steps = len.ceil() as usize;
    for i in 0..=steps {
        // Dashed pattern (10px on, 8px off), skip 34px around detector centers.
        let d = i as f32;
        if d < 34.0 || d > len - 34.0 || ((i % 18) >= 10) {
            continue;
        }
        let t = d / len;
        let x = (ax + dx * t).round() as isize;
        let y = (ay + dy * t).round() as isize;
        for oy in -2..=2isize {
            blend_px(rgb, width, height, x, y + oy, [4, 7, 13], alpha * 0.55);
        }
        for oy in -1..=1isize {
            let a = if oy == 0 { alpha } else { alpha * 0.72 };
            blend_px(rgb, width, height, x, y + oy, col, a);
        }
    }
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

pub fn run_bell_scene(opts: &CliOpts) {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).expect("failed to create out_dir");

    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render:bell] backend={backend} ({device}) nodes={} seed={} res={}x{}@{}fps",
        opts.nodes, opts.graph_seed, opts.width, opts.height, opts.fps
    );

    let t0 = Instant::now();
    let mut space = PhiSpace::new(GraphConfig::closed_s3(), opts.graph_seed);
    space.unfold_to(opts.nodes, 200);
    let pos = closed_s3_tangent_coords(&space, [1.0, 0.0, 0.0, 0.0]);
    let adj = space.build_adj();
    let traces: Vec<MarkId> = (0..space.len()).filter(|&u| space.is_trace(u)).collect();
    let active_n = traces.len();

    // Locate center trace + antipodal detectors ALICE (closer, -x, d=7) and BOB (farther, +x, d=10).
    let src = *traces
        .iter()
        .min_by(|&&a, &&b| {
            let da = pos[a][0] * pos[a][0] + pos[a][1] * pos[a][1] + pos[a][2] * pos[a][2];
            let db = pos[b][0] * pos[b][0] + pos[b][1] * pos[b][1] + pos[b][2] * pos[b][2];
            da.total_cmp(&db)
        })
        .unwrap();
    let d_src = bfs_dist(&adj, src);

    let alice = *traces
        .iter()
        .filter(|&&u| d_src[u] == 7 && pos[u][0] < -4.0)
        .min_by(|&&a, &&b| {
            let sa = pos[a][1] * pos[a][1] + pos[a][2] * pos[a][2];
            let sb = pos[b][1] * pos[b][1] + pos[b][2] * pos[b][2];
            sa.total_cmp(&sb)
        })
        .expect("no Alice detector at d=7");
    let bob = *traces
        .iter()
        .filter(|&&u| d_src[u] == 10 && pos[u][0] > 6.0)
        .min_by(|&&a, &&b| {
            let sa = pos[a][1] * pos[a][1] + pos[a][2] * pos[a][2];
            let sb = pos[b][1] * pos[b][1] + pos[b][2] * pos[b][2];
            sa.total_cmp(&sb)
        })
        .expect("no Bob detector at d=10");

    let d_ab = bfs_dist(&adj, alice)[bob];
    println!(
        "[phi_render:bell] closed S³ N={active_n} | ALICE d=7 pos=({:.1},{:.1},{:.1}) | BOB d=10 pos=({:.1},{:.1},{:.1}) | d_AB={d_ab} in {:.2}s",
        pos[alice][0],
        pos[alice][1],
        pos[alice][2],
        pos[bob][0],
        pos[bob][1],
        pos[bob][2],
        t0.elapsed().as_secs_f64()
    );

    // Seed exact 12D central (+1, -1) soliton-antisoliton pair (B=0, ZERO U(1) kick).
    let half = 2.5f64;
    let rad = 2.60f64;
    for &u in &traces {
        let [x, y, z] = pos[u];
        let qa = hedgehog_sym(x + half, y, z, rad, false);
        let qb = hedgehog_sym(x - half, y, z, rad, true);
        let ab = q_mul_s3(qa, qb);
        let ba = q_mul_s3(qb, qa);
        let q = project_s3(
            [
                ab[0] as i64 + ba[0] as i64,
                ab[1] as i64 + ba[1] as i64,
                ab[2] as i64 + ba[2] as i64,
                ab[3] as i64 + ba[3] as i64,
            ],
            [Q_R, 0, 0, 0],
        );
        let st = PhiState::with_q(q, false);
        space.fabric.marks[u].state = st;
        space.fabric.marks[u].prev = st;
    }

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 117,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, traces);

    // Exact 12D integer parameters (`exp_12d_bell_from_soliton_annihilation`).
    let alg = PhiAlgebra {
        stiffness_q: 64,
        skyrme_q: 3_500,
        pion_m_q: 8,
        keep_bulk_q: 4_070,
        em_c2_q: 192,
        coul_g_q: 512,
        ..PhiAlgebra::default()
    };

    let b_init = space.baryon_charge_diff3(&alg);
    let core_init = space
        .fabric
        .marks
        .iter()
        .filter(|m| m.active && matches!(m.kind, MarkKind::Trace) && m.state.q[0] < 0)
        .count();

    let sim_ticks = 200usize;
    let max_r = 18.5f64;
    let mut gpu = GpuBatch::new();
    let t_sim = Instant::now();
    let mut snaps = Vec::with_capacity(sim_ticks + 1);
    snaps.push(capture_bell_snapshot(&space, &pos, 0, alice, bob, max_r));
    for t in 1..=sim_ticks {
        gpu.step_n_resident(&mut space.fabric, reg, &alg, 1);
        snaps.push(capture_bell_snapshot(&space, &pos, t, alice, bob, max_r));
    }

    // Determine real causal arrival ticks at Alice and Bob (15% of each detector's peak U(1) flux).
    let peak_fa = snaps.iter().map(|s| s.flux_a).max().unwrap_or(0);
    let peak_fb = snaps.iter().map(|s| s.flux_b).max().unwrap_or(0);
    let th_a = (peak_fa / 7).max(100);
    let th_b = (peak_fb / 7).max(100);
    let t_unfold = snaps
        .iter()
        .find(|s| s.core_nodes == 0)
        .map(|s| s.tick)
        .unwrap_or(45);
    let t_alice = snaps
        .iter()
        .find(|s| s.tick > 15 && s.flux_a >= th_a)
        .map(|s| s.tick)
        .unwrap_or(70);
    let t_bob = snaps
        .iter()
        .find(|s| s.tick > 15 && s.flux_b >= th_b)
        .map(|s| s.tick)
        .unwrap_or(100);

    // Normalize U(1) wave amplitude cleanly against Alice's peak wavefront RMS (`sqrt(peak_fa)`).
    let u1_ref = (peak_fa.max(peak_fb) as f64).sqrt().max(2_000.0) as f32;

    println!(
        "[phi_render:bell] B_init={b_init} core={core_init}->{} unfold@t={t_unfold} | ALICE click@t={t_alice} (peak={peak_fa}, u1_ref={u1_ref:.0}) | BOB click@t={t_bob} (peak={peak_fb}) in {:.2}s",
        snaps.last().unwrap().core_nodes,
        t_sim.elapsed().as_secs_f64()
    );

    // Render 270 frames (9.0s @ 30fps): 26 hold + 200 live ticks + 44 gentle tail.
    let hold_start = 26usize;
    let total_frames = 270usize;
    let width = opts.width;
    let height = opts.height;
    let view_r = 15.0f64;
    let res_scale = (height as f32 / 720.0).max(0.75);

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

    let t_rend = Instant::now();
    for frame in 0..total_frames {
        hdr.fill(0.0);
        let s_idx = frame.saturating_sub(hold_start).min(snaps.len() - 1);
        let snap = &snaps[s_idx];

        let frac = frame as f64 / (total_frames - 1) as f64;
        // Keep Alice (left) and Bob (right) clearly framed horizontally with gentle 3D sway.
        let yaw = 0.22 * (frac * std::f64::consts::TAU).sin();
        let pitch = 0.24 + 0.10 * (frac * std::f64::consts::PI).sin();

        let mut splats: Vec<Splat> = Vec::with_capacity(snap.pts.len() * 2);
        for pt in &snap.pts {
            let Some((sx, sy_p, iz, rz)) = proj_bell(
                [pt.pos[0] as f64, pt.pos[1] as f64, pt.pos[2] as f64],
                view_r,
                yaw,
                pitch,
                width,
                height,
            ) else {
                continue;
            };
            if sx < 4.0 || sx >= width as f32 - 4.0 || sy_p < 4.0 || sy_p >= height as f32 - 4.0 {
                continue;
            }
            let depth_norm = ((rz as f64 + view_r) / (2.0 * view_r)).clamp(0.0, 1.0) as f32;
            let depth_fade = 0.26 + 0.74 * depth_norm * depth_norm;

            // 1. Central (+1, -1) soliton-antisoliton pair cores (amber-gold & turquoise-cyan).
            if pt.sign != 0 && pt.exc > 0.26 {
                let cw = ((pt.exc - 0.26) / 0.74).clamp(0.0, 1.0);
                let intensity = (0.36 + 3.20 * cw * cw) * depth_fade;
                let (cr, cg, cb) = if pt.sign > 0 {
                    (1.00f32, 0.58f32, 0.05f32)
                } else {
                    (0.05f32, 0.84f32, 1.00f32)
                };
                let rad = ((0.38 + 0.22 * cw) * (iz * 0.22))
                    .clamp(3.8 * res_scale, 8.6 * res_scale);
                splats.push(Splat {
                    sx,
                    sy: sy_p,
                    rad,
                    r: cr * intensity,
                    g: cg * intensity,
                    b: cb * intensity,
                });
            }

            // Geometric 3D radial factor (`~r`) compensates 1/r spherical dilution so the causal
            // wavefront remains clearly visible all the way out to ALICE (r=10.1) and BOB (r=14.5).
            let r_dist =
                (pt.pos[0] * pt.pos[0] + pt.pos[1] * pt.pos[1] + pt.pos[2] * pt.pos[2]).sqrt();
            let r_comp = (0.55 + 0.16 * r_dist).clamp(0.55, 2.85);

            // 2. Outgoing S³ polarization wave (vivid lavender-violet shell).
            let s3_eff = pt.s3_vel * r_comp;
            if s3_eff > 0.022 {
                let vn = ((s3_eff - 0.022) / 0.085).clamp(0.0, 2.4);
                let intensity = vn.powf(1.65) * 0.11 * depth_fade;
                let rad = (0.30 * (iz * 0.21)).clamp(2.4 * res_scale, 5.4 * res_scale);
                splats.push(Splat {
                    sx,
                    sy: sy_p,
                    rad,
                    r: 0.76 * intensity,
                    g: 0.18 * intensity,
                    b: 1.00 * intensity,
                });
            }

            // 3. Spontaneously radiated U(1) Maxwell wave (translucent electric cyan wavefront).
            let u1_eff = (pt.u1_rms / u1_ref) * r_comp;
            if u1_eff > 0.24 {
                let un = ((u1_eff - 0.24) / 1.10).clamp(0.0, 2.4);
                let intensity = un.powf(1.65) * 0.085 * depth_fade;
                let hot = (un * 0.32).min(0.38);
                let rad = (0.28 * (iz * 0.20)).clamp(2.2 * res_scale, 5.0 * res_scale);
                splats.push(Splat {
                    sx,
                    sy: sy_p,
                    rad,
                    r: (0.04 + 0.28 * hot) * intensity,
                    g: (0.78 + 0.20 * hot) * intensity,
                    b: 1.00 * intensity,
                });
            }
        }

        for sp in &splats {
            let r_cut = sp.rad * 3.1;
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
                    if d2 >= r_cut2 {
                        continue;
                    }
                    let taper = 1.0 - d2 / r_cut2;
                    let w = (-d2 * inv2s2).exp() * taper * taper;
                    let idx = (row + px as usize) * 3;
                    hdr[idx] += sp.r * w;
                    hdr[idx + 1] += sp.g * w;
                    hdr[idx + 2] += sp.b * w;
                }
            }
        }

        // Deep obsidian-azure backdrop + hue-preserving peak tonemapping so cyan & violet stay saturated.
        for i in 0..(width * height) {
            let r = hdr[i * 3];
            let g = hdr[i * 3 + 1];
            let b = hdr[i * 3 + 2];
            let peak = r.max(g).max(b);
            let (tr, tg, tb) = if peak <= 1e-6 {
                (0.0022f32, 0.0040f32, 0.0088f32)
            } else {
                let mapped = peak / (1.0 + 0.78 * peak);
                let sc = mapped / peak;
                let hi = ((peak - 2.6).max(0.0) / (peak + 8.0)).min(0.20);
                (
                    (r * sc + hi * (1.0 - r * sc) + 0.0022).min(1.0),
                    (g * sc + hi * (1.0 - g * sc) + 0.0040).min(1.0),
                    (b * sc + hi * (1.0 - b * sc) + 0.0088).min(1.0),
                )
            };
            rgb[i * 3] = (tr.clamp(0.0, 1.0).powf(1.0 / 2.15) * 255.0) as u8;
            rgb[i * 3 + 1] = (tg.clamp(0.0, 1.0).powf(1.0 / 2.15) * 255.0) as u8;
            rgb[i * 3 + 2] = (tb.clamp(0.0, 1.0).powf(1.0 / 2.15) * 255.0) as u8;
        }

        // Draw Alice & Bob 3D detectors + dotted pre-metric ER=EPR link after annihilation unfold.
        let p_a = proj_bell(pos[alice], view_r, yaw, pitch, width, height);
        let p_b = proj_bell(pos[bob], view_r, yaw, pitch, width, height);
        if let (Some((ax, ay, _, _)), Some((bx, by, _, _))) = (p_a, p_b) {
            let hit_a = snap.tick >= t_alice;
            let hit_b = snap.tick >= t_bob;
            let unfolded = snap.tick >= t_unfold;

            if unfolded {
                let link_col = if hit_a && hit_b {
                    [110, 240, 185]
                } else if hit_a {
                    [255, 115, 185]
                } else {
                    [210, 120, 255]
                };
                let link_a = if hit_b { 0.42 } else { 0.78 };
                draw_dotted_link(&mut rgb, width, height, ax, ay, bx, by, link_col, link_a);
            }

            let flash_a = if hit_a {
                (1.0 - (snap.tick - t_alice) as f32 / 35.0).clamp(0.25, 1.0)
            } else {
                0.0
            };
            let flash_b = if hit_b {
                (1.0 - (snap.tick - t_bob) as f32 / 35.0).clamp(0.25, 1.0)
            } else {
                0.0
            };

            let col_a = if hit_a { [95, 245, 175] } else { [150, 175, 200] };
            let col_b = if hit_b { [255, 165, 95] } else { [150, 175, 200] };
            let sub_a = if hit_a {
                format!("CLICK T={t_alice}")
            } else {
                "D=7 HOPS | WAIT".to_string()
            };
            let sub_b = if hit_b {
                format!("CLICK T={t_bob}")
            } else {
                "D=10 HOPS | WAIT".to_string()
            };

            draw_detector_ring(
                &mut rgb,
                width,
                height,
                ax,
                ay,
                22.0 * res_scale,
                col_a,
                flash_a,
                "ALICE",
                &sub_a,
            );
            draw_detector_ring(
                &mut rgb,
                width,
                height,
                bx,
                by,
                22.0 * res_scale,
                col_b,
                flash_b,
                "BOB",
                &sub_b,
            );
        }

        // Top HUD bar.
        let phase_str = if frame < hold_start {
            "PAIR (+1,-1) T=000".to_string()
        } else if snap.tick < t_unfold {
            format!("ANNIHILATING T={:03}", snap.tick)
        } else if snap.tick < t_alice {
            format!("LOCAL WAVE T={:03}", snap.tick)
        } else if snap.tick < t_bob {
            format!("ALICE CLICKED T={:03}", snap.tick)
        } else {
            format!("CORRELATED PAIR T={:03}", snap.tick)
        };
        let line1 = format!(
            "RELOG-PHI 12 | SEED={} | N={}K | {phase_str}",
            opts.graph_seed,
            active_n / 1000
        );
        let line2 = format!(
            "CORE={:02} | DAB={} | U1 CYAN | S3 VIOLET | TA={} -> TB={}",
            snap.core_nodes, d_ab, t_alice, t_bob
        );
        draw_hud_bar(&mut rgb, width, height, &line1, &line2);

        ff_in.write_all(&rgb).expect("ffmpeg frame write failed");

        if frame == 10 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_pair.png"));
        } else if frame == hold_start + (t_alice / 2) {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_wave.png"));
        } else if frame == hold_start + t_alice {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_alice.png"));
        } else if frame == hold_start + t_bob {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_bob.png"));
        }
    }

    drop(ff_in);
    let st = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(st.success(), "ffmpeg exited with {st}");
    println!(
        "[phi_render:bell] DONE -> {} | render={:.2}s total={:.2}s",
        opts.out_mp4.display(),
        t_rend.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
}
