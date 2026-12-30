//! Scene `09_h2`: Live side-by-side `H + H → H₂` chemistry on closed `S³` (`AXIS_EM`),
//! comparing opposite-spin `↑↓` covalent bonding against same-spin `↑↑` Pauli repulsion.
//!
//! - Physics runs 100% inside `relog_dc::Fabric::step_regime` / persistent Metal-CUDA `GpuBatch`
//!   with exact `ModelPreset::Chemistry4Pot` integer dynamics (`S³_p × S³_e + φ = A₀`).
//! - Tangent-space coordinates around the seeding pole are strictly read-only for `t = 0`
//!   placement and 3D visualization.

use std::fs;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::{MarkId, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_V4, FieldConfig, PhiAlgebra,
    PhiState, Q_R, Q_SCALE, project_s3, q_mul_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;
use relog_phi::experiments::exp_09_coulomb_matter::CoulombMatterParams;

use crate::{CliOpts, blend_px, draw_hud_bar, draw_text, save_ppm_as_png};

fn hedgehog_iso(p: [f64; 3], center: [f64; 3], rad: f64, flip_axis: u8) -> [i32; 4] {
    let dx = p[0] - center[0];
    let dy = p[1] - center[1];
    let dz = p[2] - center[2];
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

type SolitonSeed = ([f64; 3], f64, u8);

fn seed_layer(
    space: &mut PhiSpace,
    pos: &[[f64; 3]],
    solitons: &[SolitonSeed],
    is_electron: bool,
) {
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let mut q = [Q_R, 0, 0, 0];
        for &(c, rad, flip) in solitons {
            q = q_mul_s3(q, hedgehog_iso(pos[u], c, rad, flip));
        }
        if is_electron {
            space.fabric.marks[u].state.qe = q;
            space.fabric.marks[u].prev.qe = q;
        } else {
            space.fabric.marks[u].state.q = q;
            space.fabric.marks[u].prev.q = q;
        }
    }
}

#[derive(Clone, Copy)]
struct SamplePoint {
    pos: [f32; 3],
    p_exc: f32,
    e_exc: f32,
    phi_norm: f32,
}

struct FrameSnapshot {
    pts: Vec<SamplePoint>,
    mid_weight: f64,
    sym_ratio: f64,
    e_sep: f64,
}

fn capture_snapshot(space: &PhiSpace, pos: &[[f64; 3]], max_r: f64) -> FrameSnapshot {
    let mut pts = Vec::new();
    let mut w_left = 0.0f64;
    let mut w_right = 0.0f64;
    let mut w_mid = 0.0f64;
    let mut xl = 0.0f64;
    let mut xr = 0.0f64;
    let mut wl_all = 0.0f64;
    let mut wr_all = 0.0f64;
    let inv_2qr = 1.0 / (2.0 * Q_R as f64);

    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let p = pos[u];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 > max_r * max_r {
            continue;
        }
        let st = &space.fabric.marks[u].state;
        let p_exc = ((Q_R - st.q[0]) as f64 * inv_2qr) as f32;
        let e_exc = ((Q_R - st.qe[0]) as f64 * inv_2qr) as f32;
        let phi_norm = (st.phi as f32 / 12_000.0).clamp(-1.0, 1.0);

        let w = (e_exc as f64).powi(2);
        if w > 0.01 {
            let dl = ((p[0] + 4.2).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt();
            let dr = ((p[0] - 4.2).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt();
            let dm = r2.sqrt();
            if dl <= 4.0 {
                w_left += w;
            }
            if dr <= 4.0 {
                w_right += w;
            }
            if dm <= 2.4 {
                w_mid += w;
            }
            if p[0] < 0.0 {
                xl += w * p[0];
                wl_all += w;
            } else {
                xr += w * p[0];
                wr_all += w;
            }
        }

        if p_exc > 0.22 || e_exc > 0.14 || phi_norm.abs() > 0.18 {
            pts.push(SamplePoint {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                p_exc,
                e_exc,
                phi_norm,
            });
        }
    }
    let sym_ratio = w_left.min(w_right) / w_left.max(w_right).max(1e-9);
    let e_sep = if wl_all > 1e-6 && wr_all > 1e-6 {
        (xr / wr_all) - (xl / wl_all)
    } else {
        0.0
    };
    FrameSnapshot {
        pts,
        mid_weight: w_mid,
        sym_ratio,
        e_sep,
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
fn render_h2_panel(
    snap: &FrameSnapshot,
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
    let focal = (panel_w as f64 * 1.15).min(height as f64 * 1.05);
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
        let depth_fade = 0.28 + 0.72 * depth_norm * depth_norm;

        // 1. Subtle Coulomb 4-potential `φ` field glow (deep soft violet-indigo).
        if pt.phi_norm > 0.24 {
            let pw = ((pt.phi_norm - 0.24) / 0.76).powf(2.0);
            let intensity = pw * 0.008 * depth_fade;
            let rad = (0.55 * (iz as f32 * 0.22)).clamp(3.0 * res_scale, 9.0 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: 0.52 * intensity,
                g: 0.20 * intensity,
                b: 0.96 * intensity,
            });
        }

        // 2. Light electronic cloud `S³_e` (vivid luminous sky-cyan covalent cloud).
        if pt.e_exc > 0.16 {
            let ew = ((pt.e_exc - 0.16) / 0.84).clamp(0.0, 1.0);
            let w = ew.powf(1.85);
            let intensity = (0.016 + 0.36 * w) * depth_fade;
            let hot = (ew * 0.60).min(0.50);
            let rad = ((0.46 + 0.28 * ew) * (iz as f32 * 0.24))
                .clamp(3.8 * res_scale, 11.5 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: (0.04 + 0.24 * hot) * intensity,
                g: (0.78 + 0.20 * hot) * intensity,
                b: 1.00 * intensity,
            });
        }

        // 3. Heavy proton nuclei `S³_p` (bright vivid golden-amber inner cores).
        if pt.p_exc > 0.56 {
            let pw = ((pt.p_exc - 0.56) / 0.44).clamp(0.0, 1.0);
            let w = pw.powf(1.7);
            let intensity = (0.12 + 1.85 * w) * depth_fade;
            let hot = (pw * 0.50).min(0.42);
            let rad = ((0.26 + 0.14 * pw) * (iz as f32 * 0.20))
                .clamp(2.8 * res_scale, 6.2 * res_scale);
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r: 1.00 * intensity,
                g: (0.42 + 0.34 * hot) * intensity,
                b: (0.02 + 0.10 * hot) * intensity,
            });
        }
    }

    let x_lo_panel = x_off as isize;
    let x_hi_panel = (x_off + panel_w - 1) as isize;
    for sp in &splats {
        let r_cut = sp.rad * 3.2;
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
fn simulate_channel(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    traces: &[MarkId],
    params: &CoulombMatterParams,
    el_seeds: &[SolitonSeed],
    evolve_ticks: usize,
    stride: usize,
    max_r: f64,
) -> (Vec<FrameSnapshot>, i64, i64) {
    let nuc = [([-4.2, 0.0, 0.0], 3.1, 0), ([4.2, 0.0, 0.0], 3.1, 0)];
    let mut s = base.clone();
    for &u in traces {
        s.fabric.marks[u].state = PhiState::rest();
        s.fabric.marks[u].prev = PhiState::rest();
    }
    seed_layer(&mut s, pos, &nuc, false);
    seed_layer(&mut s, pos, el_seeds, true);

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 90,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces.to_vec());

    let mut batch = GpuBatch::new();
    let mut snaps = Vec::with_capacity(30 + evolve_ticks / stride + 2);

    // Dress quasistatic scalar 4-potential `φ` at t = 0 with matter frozen so both panels
    // start from two visually identical separated H atoms before motion begins!
    let alg_dress = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 0,
        skyrme_q: 0,
        keep_bulk_q: Q_SCALE,
        ..FieldConfig::default()
    })
    .with_electron(0, 0, Q_SCALE, 0, 0, 0)
    .with_em(params.em_c2_q, params.em_damp_q, 0)
    .with_em_charge(
        params.coul_damp_q,
        params.coul_m2_q,
        params.coul_g_q,
        0,
    );
    batch.step_n_resident(&mut s.fabric, reg, &alg_dress, 40);
    snaps.push(capture_snapshot(&s, pos, max_r));

    // Coupled live evolution RIGHT FROM t = 0 (first 40 ticks at stride 1 to show the live
    // bridge formation vs Pauli splitting clearly, then stride 2 through equilibrium).
    let alg_ev = params.to_algebra();
    let fine_ticks = 40usize.min(evolve_ticks);
    for _ in 0..fine_ticks {
        batch.step_n_resident(&mut s.fabric, reg, &alg_ev, 1);
        snaps.push(capture_snapshot(&s, pos, max_r));
    }
    let rem_snaps = (evolve_ticks.saturating_sub(fine_ticks)) / stride;
    for _ in 0..rem_snaps {
        batch.step_n_resident(&mut s.fabric, reg, &alg_ev, stride);
        snaps.push(capture_snapshot(&s, pos, max_r));
    }

    let b_final = s.baryon_charge_diff3(&alg_ev);
    let l_final = s.lepton_charge_diff3(&alg_ev);
    (snaps, b_final, l_final)
}

pub fn run_h2_scene(opts: &CliOpts) {
    let t_total = Instant::now();
    fs::create_dir_all(&opts.out_dir).expect("failed to create out_dir");

    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render:h2] backend={backend} ({device}) nodes={} seed={} res={}x{}@{}fps",
        opts.nodes, opts.graph_seed, opts.width, opts.height, opts.fps
    );

    let t0 = Instant::now();
    let mut base = PhiSpace::new(GraphConfig::closed_s3(), opts.graph_seed);
    base.unfold_to(opts.nodes, 200);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let active_n = traces.len();
    println!(
        "[phi_render:h2] closed S³ unfolded: N={active_n} in {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    let mut params = CoulombMatterParams::default();
    params.nuclear.keep_bulk_q = 3980;
    params.e_keep_bulk_q = 3990;

    let evolve_ticks = 280usize;
    let stride = 2usize;
    let max_r = 15.0f64;

    let ts = Instant::now();
    let (snaps_s, sb, sl) = simulate_channel(
        &base,
        &pos,
        &traces,
        &params,
        &[([-4.2, 0.0, 0.0], 3.5, 1), ([4.2, 0.0, 0.0], 3.5, 2)],
        evolve_ticks,
        stride,
        max_r,
    );
    let s_first = snaps_s.first().unwrap();
    let s_last = snaps_s.last().unwrap();
    println!(
        "[phi_render:h2] SINGLET ↑↓: B={sb:+} L={sl:+} mid={:.1}->{:.1} sep={:.2}->{:.2} sym={:.2} in {:.2}s",
        s_first.mid_weight,
        s_last.mid_weight,
        s_first.e_sep,
        s_last.e_sep,
        s_last.sym_ratio,
        ts.elapsed().as_secs_f64()
    );

    let tt = Instant::now();
    let (snaps_t, tb, tl) = simulate_channel(
        &base,
        &pos,
        &traces,
        &params,
        &[([-4.2, 0.0, 0.0], 3.5, 1), ([4.2, 0.0, 0.0], 3.5, 1)],
        evolve_ticks,
        stride,
        max_r,
    );
    let t_first = snaps_t.first().unwrap();
    let t_last = snaps_t.last().unwrap();
    println!(
        "[phi_render:h2] TRIPLET ↑↑: B={tb:+} L={tl:+} mid={:.1}->{:.1} sep={:.2}->{:.2} sym={:.2} in {:.2}s",
        t_first.mid_weight,
        t_last.mid_weight,
        t_first.e_sep,
        t_last.e_sep,
        t_last.sym_ratio,
        tt.elapsed().as_secs_f64()
    );

    let hold_start = 18usize; // 0.6s freeze on identical initial H + H before reaction starts
    let evolve_frames = snaps_s.len(); // 161 frames (~5.4s)
    let total_frames = 330usize; // 11.0s @ 30fps
    let width = opts.width;
    let height = opts.height;
    let half_w = width / 2;
    let view_r = 12.2f64;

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
        let snap_l = &snaps_s[s_idx];
        let snap_r = &snaps_t[s_idx];

        let ev_end = hold_start + evolve_frames;
        let (yaw, pitch) = if frame < ev_end {
            let u = frame.saturating_sub(hold_start) as f64 / (evolve_frames - 1) as f64;
            (0.16 * (u * std::f64::consts::PI).sin(), 0.22 + 0.08 * u)
        } else {
            let u = (frame - ev_end) as f64 / (total_frames - ev_end).max(1) as f64;
            (u * std::f64::consts::TAU, 0.30 + 0.14 * (u * std::f64::consts::TAU).sin())
        };

        render_h2_panel(snap_l, view_r, yaw, pitch, 0, half_w, height, width, &mut hdr);
        render_h2_panel(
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

        // Deep azure-obsidian backdrop + Reinhard tonemapping.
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

        // Center divider hairline.
        for y in 74..(height - 32) {
            blend_px(&mut rgb, width, height, half_w as isize, y as isize, [95, 130, 165], 0.28);
        }

        // Top HUD bar.
        let sim_tick = if s_idx <= 40 {
            s_idx
        } else {
            40 + (s_idx - 40) * stride
        };
        let phase_str = if frame < hold_start {
            "INITIAL H + H  T=000".to_string()
        } else if frame < ev_end {
            format!("EVOLVE T={sim_tick:03}")
        } else {
            "EQUILIBRIUM 3D ORBIT".to_string()
        };
        let line1 = format!(
            "RELOG-PHI 09 | SEED={} | N={}K | H + H -> H2 | {phase_str}",
            opts.graph_seed,
            active_n / 1000
        );
        let line2 = "TWO-LAYER S3_P x S3_E + 4-POTENTIAL PHI | PROTONS AMBER | ELECTRONS CYAN";
        draw_hud_bar(&mut rgb, width, height, &line1, line2);

        // Bottom labels for left (covalent bond) & right (Pauli repulsion) panels.
        let l_title = "OPPOSITE SPIN (UP-DOWN) | COVALENT BOND";
        let l_sub = format!(
            "B={sb:+} L={sl:+} | BRIDGE={:.1} | CLOUD SEP={:.2}",
            snap_l.mid_weight, snap_l.e_sep
        );
        let r_title = "SAME SPIN (UP-UP) | PAULI REPULSION";
        let r_sub = format!(
            "B={tb:+} L={tl:+} | MID GAP={:.1} | CLOUD SEP={:.2}",
            snap_r.mid_weight, snap_r.e_sep
        );

        let draw_centered = |rgb: &mut [u8], x0: usize, pw: usize, y: usize, col: [u8; 3], txt: &str| {
            let tw = txt.len() * 6 * scale_hud;
            let lx = x0 + pw.saturating_sub(tw) / 2;
            draw_text(rgb, width, height, lx, y, scale_hud, col, txt);
        };
        draw_centered(&mut rgb, 0, half_w, height - 74, [130, 232, 255], l_title);
        draw_centered(&mut rgb, 0, half_w, height - 46, [155, 192, 218], &l_sub);
        draw_centered(&mut rgb, half_w, width - half_w, height - 74, [255, 182, 110], r_title);
        draw_centered(&mut rgb, half_w, width - half_w, height - 46, [155, 192, 218], &r_sub);

        ff_in.write_all(&rgb).expect("ffmpeg frame write failed");

        if frame == 10 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_start.png"));
        } else if frame == 125 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_bond.png"));
        } else if frame == 210 {
            save_ppm_as_png(&rgb, width, height, &opts.out_dir.join("frame_orbit.png"));
        }
    }

    drop(ff_in);
    let st = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(st.success(), "ffmpeg exited with {st}");
    println!(
        "[phi_render:h2] DONE -> {} | render={:.2}s total={:.2}s",
        opts.out_mp4.display(),
        t_rend.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
}
