//! Scene `10_beta`: Side-by-side free neutron beta decay (`n⁰ → p⁺ + e⁻ + wave`) vs stable
//! bound neutron inside deuteron (`²H = p⁺ + n⁰`) under ONE identical `ModelPreset::BetaDecay`.
//!
//! - All physics runs 100% inside `relog_dc::Fabric::step_regime` / Metal-CUDA `GpuBatch`
//!   (`AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_ISOSPIN, AXIS_WEAK, AXIS_DAMP`).
//! - Tangent-space coordinates are strictly read-only for `t = 0` placement and 3D visualization.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::{MarkId, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_V4, AXIS_WEAK,
    FieldConfig, PhiAlgebra, PhiState, Q_R, Q_SCALE, project_s3, q_mul_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;
use relog_phi::experiments::exp_10_isospin_weak::IsospinWeakParams;

use crate::{CliOpts, blend_px, draw_hud_bar, draw_text, save_ppm_as_png};

type NucleonSeed = ([f64; 3], f64, u8, i8);

fn hedgehog_iso(p: [f64; 3], c: [f64; 3], rad: f64, flip_axis: u8) -> [i32; 4] {
    let dx = p[0] - c[0];
    let dy = p[1] - c[1];
    let dz = p[2] - c[2];
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 3.8;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
    let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
    let th = theta * s * s * (3.0 - 2.0 * s);
    let cf = th.cos();
    let sf = th.sin();
    let (mut nx, mut ny, mut nz) = (dx / r, dy / r, dz / r);
    match flip_axis {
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
            (cf * Q_R as f64).round() as i64,
            (sf * nx * Q_R as f64).round() as i64,
            (sf * ny * Q_R as f64).round() as i64,
            (sf * nz * Q_R as f64).round() as i64,
        ],
        [Q_R, 0, 0, 0],
    )
}

fn seed_nucleons(space: &mut PhiSpace, pos: &[[f64; 3]], nucleons: &[NucleonSeed]) {
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let mut qp = [Q_R, 0, 0, 0];
        let mut w_iso_num = 0.0f64;
        let mut w_iso_den = 0.0f64;
        for &(c, rad, flip, iso_s) in nucleons {
            let h = hedgehog_iso(pos[u], c, rad, flip);
            qp = q_mul_s3(qp, h);
            let w = ((Q_R - h[0]) as f64 / (2.0 * Q_R as f64)).max(0.0);
            if w > 0.002 {
                w_iso_num += w * (iso_s as f64);
                w_iso_den += w;
            }
        }
        let iso_val = if w_iso_den > 1e-6 {
            ((w_iso_num / w_iso_den).clamp(-1.0, 1.0) * Q_R as f64).round() as i32
        } else {
            0
        };
        let mut st = PhiState::with_pair(qp, [Q_R, 0, 0, 0], false);
        st.iso = iso_val;
        space.fabric.marks[u].state = st;
        space.fabric.marks[u].prev = st;
    }
}

#[derive(Clone, Copy)]
struct BetaPoint {
    pos: [f32; 3],
    p_exc: f32,
    e_exc: f32,
    iso_norm: f32, // +1 = proton p+, -1 = neutron n0
    wave_v: f32,   // outgoing recoil wave velocity
}

struct BetaSnapshot {
    pts: Vec<BetaPoint>,
    bznl: (i64, i64, i64, i64),
}

fn capture_beta_snapshot(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    alg: &PhiAlgebra,
    max_r: f64,
) -> BetaSnapshot {
    let mut pts = Vec::new();
    let inv_2qr = 1.0 / (2.0 * Q_R as f64);
    let inv_qr = 1.0 / (Q_R as f64);

    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let p = pos[u];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 > max_r * max_r {
            continue;
        }
        let mk = &space.fabric.marks[u];
        let st = &mk.state;
        let pr = &mk.prev;
        let p_exc = ((Q_R - st.q[0]) as f64 * inv_2qr) as f32;
        let e_exc = ((Q_R - st.qe[0]) as f64 * inv_2qr) as f32;
        let iso_norm = (st.iso as f64 * inv_qr).clamp(-1.0, 1.0) as f32;

        let mut dv2 = 0.0f64;
        for c in 0..4 {
            let d = (st.qe[c] - pr.qe[c]) as f64 * inv_qr;
            dv2 += d * d;
        }
        let di = (st.iso - pr.iso) as f64 * inv_qr;
        let wave_v = (dv2 + di * di).sqrt() as f32;

        if p_exc > 0.24 || e_exc > 0.14 || wave_v > 0.025 {
            pts.push(BetaPoint {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                p_exc,
                e_exc,
                iso_norm,
                wave_v,
            });
        }
    }
    let (b, z, n) = space.nucleon_charges_diff3(alg);
    let l = space.lepton_charge_diff3(alg);
    BetaSnapshot {
        pts,
        bznl: (b, z, n, l),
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

#[allow(clippy::too_many_arguments)]
fn render_beta_panel(
    snap: &BetaSnapshot,
    view_r: f64,
    yaw: f64,
    pitch: f64,
    x_off: usize,
    panel_w: usize,
    height: usize,
    full_w: usize,
    hdr: &mut [f32],
) {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cam_dist = view_r * 2.55;
    let focal = (panel_w as f64 * 1.18).min(height as f64 * 1.05);
    let cx = x_off as f64 + panel_w as f64 * 0.5;
    let cy_scr = height as f64 * 0.51;
    let res_scale = (height as f32 / 720.0).max(0.75);

    let mut splats: Vec<Splat> = Vec::with_capacity(snap.pts.len() * 2);
    for pt in &snap.pts {
        let px = pt.pos[0] as f64;
        let py = pt.pos[1] as f64;
        let pz = pt.pos[2] as f64;

        let rx = px * cy + pz * sy;
        let rz0 = -px * sy + pz * cy;
        let ry = py * cp - rz0 * sp;
        let rz = py * sp + rz0 * cp;

        let z_cam = cam_dist - rz;
        if z_cam < 1.5 {
            continue;
        }
        let iz = focal / z_cam;
        let sx = (cx + rx * iz) as f32;
        let sy_p = (cy_scr - ry * iz) as f32;
        if sx < (x_off as f32 + 4.0)
            || sx >= ((x_off + panel_w) as f32 - 4.0)
            || sy_p < 4.0
            || sy_p >= (height as f32 - 4.0)
        {
            continue;
        }

        let depth_norm = ((rz + view_r) / (2.0 * view_r)).clamp(0.0, 1.0) as f32;
        let depth_fade = 0.30 + 0.70 * depth_norm * depth_norm;

        // 1. Outgoing recoil / neutrino wave (vivid lavender-violet ripples).
        if pt.wave_v > 0.020 {
            let vn = ((pt.wave_v - 0.020) / 0.09).clamp(0.0, 2.8);
            let intensity = vn.powf(1.65) * 0.34 * depth_fade;
            let rad = (0.46 * (iz as f32 * 0.22)).clamp(3.0 * res_scale, 9.0 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: 0.72 * intensity,
                g: 0.28 * intensity,
                b: 1.00 * intensity,
            });
        }

        // 2. Real nucleated electron cloud `S³_e` (only when topological L > 0).
        //    Attenuate cyan directly over the deep proton core (`p_exc > 0.50`) so additive
        //    cyan + amber doesn't wash the transformed golden-amber proton out to pale gray!
        if snap.bznl.3 > 0 && pt.e_exc > 0.20 {
            let core_mask = (1.0 - ((pt.p_exc - 0.42) / 0.24).clamp(0.0, 1.0)).powf(1.5);
            let ew = ((pt.e_exc - 0.20) / 0.80).clamp(0.0, 1.0);
            let w = ew.powf(1.70);
            let intensity = (0.020 + 0.56 * w) * depth_fade * (0.12 + 0.88 * core_mask);
            let hot = (ew * 0.55).min(0.45);
            let rad = ((0.46 + 0.28 * ew) * (iz as f32 * 0.24))
                .clamp(3.8 * res_scale, 11.5 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: (0.02 + 0.18 * hot) * intensity,
                g: (0.76 + 0.20 * hot) * intensity,
                b: 1.00 * intensity,
            });
        }

        // 3. Heavy nucleon core `S³_p`: color smoothly tracks live weak isospin!
        //    iso = -1 (neutron n0): cool silver-ice steel-blue
        //    iso = +1 (proton  p+): rich warm golden-amber
        if pt.p_exc > 0.44 {
            let pw = ((pt.p_exc - 0.44) / 0.56).clamp(0.0, 1.0);
            let w = pw.powf(1.60);
            let intensity = (0.18 + 2.35 * w) * depth_fade;
            let t_p = (pt.iso_norm * 0.5 + 0.5).clamp(0.0, 1.0);
            let cr = 0.56 * (1.0 - t_p) + 1.00 * t_p;
            let cg = 0.70 * (1.0 - t_p) + 0.44 * t_p;
            let cb = 0.94 * (1.0 - t_p) + 0.02 * t_p;
            let rad = ((0.30 + 0.14 * pw) * (iz as f32 * 0.20))
                .clamp(3.0 * res_scale, 6.8 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: cr * intensity,
                g: cg * intensity,
                b: cb * intensity,
            });
        }
    }

    let x_lo_panel = x_off as isize;
    let x_hi_panel = (x_off + panel_w - 1) as isize;
    for sp in &splats {
        let r_cut = sp.rad * 3.1;
        let r_cut2 = r_cut * r_cut;
        let inv2s2 = 1.0 / (2.0 * sp.rad * sp.rad).max(1e-4);
        let ri = r_cut.ceil() as isize;
        let cx_i = sp.sx.round() as isize;
        let cy_i = sp.sy.round() as isize;
        let x0 = (cx_i - ri).max(x_lo_panel);
        let x1 = (cx_i + ri).min(x_hi_panel);
        let y0 = (cy_i - ri).max(0);
        let y1 = (cy_i + ri).min(height as isize - 1);
        for py in y0..=y1 {
            let dy = py as f32 - sp.sy;
            let dy2 = dy * dy;
            let row = py as usize * full_w;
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
}

#[allow(clippy::too_many_arguments)]
fn simulate_beta_channel(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    traces: &[MarkId],
    params: &IsospinWeakParams,
    nucleons: &[NucleonSeed],
    decay_ticks: usize,
    stride: usize,
    max_r: f64,
) -> Vec<BetaSnapshot> {
    let mut s = base.clone();
    seed_nucleons(&mut s, pos, nucleons);

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 97,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_ISOSPIN,
                AXIS_DAMP,
                AXIS_WEAK,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces.to_vec());

    let mut batch = GpuBatch::new();
    // Phase 1: relax nucleon profile (`30` ticks, weak off).
    let mut p_rel = *params;
    p_rel.matter.nuclear.keep_bulk_q = params.matter.relax_keep_q;
    p_rel.matter.e_keep_bulk_q = params.matter.relax_keep_q;
    p_rel.matter.coul_f_q = 0;
    p_rel.iso_bias_q = 0;
    p_rel.weak_g_q = 0;
    batch.step_n_resident(&mut s.fabric, reg, &p_rel.to_algebra(), 30);

    // Phase 2: dress quasistatic scalar 4-potential `φ` (`40` ticks).
    let alg_dress = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 0,
        skyrme_q: 0,
        keep_bulk_q: Q_SCALE,
        ..FieldConfig::default()
    })
    .with_electron(0, 0, Q_SCALE, 0, 0, 0)
    .with_em(params.matter.em_c2_q, params.matter.em_damp_q, 0)
    .with_em_charge(
        params.matter.coul_damp_q,
        params.matter.coul_m2_q,
        params.matter.coul_g_q,
        0,
    )
    .with_isospin(0, Q_SCALE, 0, 0, 0);
    for &u in traces {
        s.fabric.marks[u].prev.q = s.fabric.marks[u].state.q;
        s.fabric.marks[u].prev.qe = s.fabric.marks[u].state.qe;
        s.fabric.marks[u].prev.iso = s.fabric.marks[u].state.iso;
    }
    batch.invalidate_state();
    batch.step_n_resident(&mut s.fabric, reg, &alg_dress, 40);

    // Phase 3: live evolution with FULL shared `AXIS_WEAK + AXIS_ISOSPIN + AXIS_EM`.
    let alg_ev = params.to_algebra();
    let n_snaps = decay_ticks / stride;
    let mut snaps = Vec::with_capacity(n_snaps + 1);
    snaps.push(capture_beta_snapshot(&s, pos, &alg_ev, max_r));
    for _ in 0..n_snaps {
        batch.step_n_resident(&mut s.fabric, reg, &alg_ev, stride);
        snaps.push(capture_beta_snapshot(&s, pos, &alg_ev, max_r));
    }
    snaps
}

pub fn run_beta_scene(opts: &CliOpts) {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).expect("failed to create out_dir");

    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render:beta] backend={backend} ({device}) nodes={} seed={} res={}x{}@{}fps",
        opts.nodes, opts.graph_seed, opts.width, opts.height, opts.fps
    );

    let t0 = Instant::now();
    let mut base = PhiSpace::new(GraphConfig::closed_s3(), opts.graph_seed);
    base.unfold_to(opts.nodes, 200);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let active_n = traces.len();
    println!(
        "[phi_render:beta] closed S³ unfolded: N={active_n} in {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    let params = IsospinWeakParams::default();
    let decay_ticks = 240usize;
    let stride = 2usize;
    let max_r = 14.0f64;

    let tf = Instant::now();
    let snaps_free = simulate_beta_channel(
        &base,
        &pos,
        &traces,
        &params,
        &[([0.0, 0.0, 0.0], 3.0, 0, -1)],
        decay_ticks,
        stride,
        max_r,
    );
    println!(
        "[phi_render:beta] FREE n0: {:?} -> {:?} in {:.2}s",
        snaps_free.first().unwrap().bznl,
        snaps_free.last().unwrap().bznl,
        tf.elapsed().as_secs_f64()
    );

    let tb = Instant::now();
    let snaps_bound = simulate_beta_channel(
        &base,
        &pos,
        &traces,
        &params,
        &[([-2.4, 0.0, 0.0], 3.0, 0, 1), ([2.4, 0.0, 0.0], 3.0, 2, -1)],
        decay_ticks,
        stride,
        max_r,
    );
    println!(
        "[phi_render:beta] BOUND 2H (p+n): {:?} -> {:?} in {:.2}s",
        snaps_bound.first().unwrap().bznl,
        snaps_bound.last().unwrap().bznl,
        tb.elapsed().as_secs_f64()
    );

    let evolve_frames = snaps_free.len(); // 121 frames (~4.0s)
    let hold_start = 24usize; // 0.8s pause on initial state so viewer sees n0 before it flips!
    let total_frames = 300usize; // 10.0s @ 30fps
    let width = opts.width;
    let height = opts.height;
    let half_w = width / 2;
    let view_r = 11.5f64;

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
        hdr.fill(0.0);
        let s_idx = frame.saturating_sub(hold_start).min(evolve_frames - 1);
        let snap_l = &snaps_free[s_idx];
        let snap_r = &snaps_bound[s_idx];

        let frac = frame as f64 / (total_frames - 1) as f64;
        let yaw = 0.25 + frac * std::f64::consts::TAU * 0.85;
        let pitch = 0.26 + 0.14 * (frac * std::f64::consts::TAU).sin();

        render_beta_panel(snap_l, view_r, yaw, pitch, 0, half_w, height, width, &mut hdr);
        render_beta_panel(
            snap_r,
            view_r,
            yaw,
            pitch,
            half_w,
            width - half_w,
            height,
            width,
            &mut hdr,
        );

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

        for y in 74..(height - 32) {
            blend_px(&mut rgb, width, height, half_w as isize, y as isize, [95, 130, 165], 0.28);
        }

        let phase_str = if frame < hold_start {
            "INITIAL T=000".to_string()
        } else if s_idx < evolve_frames - 1 {
            format!("WEAK EVOLVE T={:03}", s_idx * stride)
        } else {
            "FINAL STATE (3D ORBIT)".to_string()
        };
        let line1 = format!(
            "RELOG-PHI 10 | SEED={} | N={}K | BETA DECAY | {phase_str}",
            opts.graph_seed,
            active_n / 1000
        );
        let line2 = "NEUTRON SILVER | PROTON AMBER | ELECTRON CYAN | WAVE VIOLET";
        draw_hud_bar(&mut rgb, width, height, &line1, line2);

        let (fb, fz, fn_, fl) = snap_l.bznl;
        let (bb, bz, bn_, bl) = snap_r.bznl;
        let l_title = if fl > 0 {
            "FREE NEUTRON -> P+ + E- + WAVE"
        } else {
            "FREE NEUTRON (N0) | UNSTABLE"
        };
        let l_sub = format!("B={fb}  Z={fz}  N={fn_}  L={fl}  (Q=Z-L={})", fz - fl);
        let r_title = "BOUND DEUTERON (2H = P+ + N0) | STABLE";
        let r_sub = format!("B={bb}  Z={bz}  N={bn_}  L={bl}  (NO DECAY)");

        let draw_centered = |rgb: &mut [u8], x0: usize, pw: usize, y: usize, col: [u8; 3], txt: &str| {
            let tw = txt.len() * 6 * scale_hud;
            let lx = x0 + pw.saturating_sub(tw) / 2;
            draw_text(rgb, width, height, lx, y, scale_hud, col, txt);
        };
        let l_col = if fl > 0 { [130, 232, 255] } else { [186, 208, 232] };
        draw_centered(&mut rgb, 0, half_w, height - 74, l_col, l_title);
        draw_centered(&mut rgb, 0, half_w, height - 46, [155, 192, 218], &l_sub);
        draw_centered(&mut rgb, half_w, width - half_w, height - 74, [255, 186, 112], r_title);
        draw_centered(&mut rgb, half_w, width - half_w, height - 46, [155, 192, 218], &r_sub);

        ff_in.write_all(&rgb).expect("ffmpeg frame write failed");

        if frame == 10 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_start.png"));
        } else if frame == 65 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_mid.png"));
        } else if frame == 180 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_final.png"));
        }
    }

    drop(ff_in);
    let st = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(st.success(), "ffmpeg exited with {st}");
    println!(
        "[phi_render:beta] DONE -> {} | render={:.2}s total={:.2}s",
        opts.out_mp4.display(),
        t_rend.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
}
