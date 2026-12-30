//! Headless GPU world renderer (`phi_render`) for `relog-phi`.
//!
//! Runs a large open rest-fabric 3D `relog-dc` + `PhiAlgebra` simulation directly on Apple Metal
//! (macOS) or NVIDIA CUDA (Linux H100/A100/L4) with zero nailed-down walls (`pinned = false`),
//! and renders a smooth 3D volumetric MP4 movie + keyframe PNGs showing spontaneous vortex
//! emergence from random `S³` waves, pair attraction, collisions, annihilation wave bursts,
//! and multi-charge ring/toroid formation.
//!
//! Hard invariant: 3D visual positions `pos` and colors exist strictly in this read-only
//! visualization layer and are NEVER read by `PhiSpace`, `Fabric`, or `GpuBatch`.

use std::collections::VecDeque;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use relog_dc::RegimeSpec;
use relog_phi::core::algebra::{
    AXIS_CHARGE_B, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R,
    energy_components_fabric, potential_energy_fabric, project_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::rng::Rng;
use relog_phi::core::space::PhiSpace;

mod bell;
mod beta;
mod h2;
mod lorentz;
mod nuclei;
mod unfold;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    Quench,
    Unfold,
    Lorentz,
    Nuclei,
    H2,
    Beta,
    Bell,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Palette {
    Signed,
    Mono,
    Lab,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Vol3d,
    Slice2d,
    Split,
}

pub struct CliOpts {
    scene: Scene,
    pub nodes: usize,
    pub graph_seed: u32,
    wave_seed: u32,
    cool_ticks: usize,
    evolve_ticks: usize,
    stride: usize,
    pub fps: usize,
    pub width: usize,
    pub height: usize,
    palette: Palette,
    view: ViewMode,
    s3_mode: bool,
    slice_half: f64,
    pub out_dir: PathBuf,
    pub out_mp4: PathBuf,
    stiffness_q: i32,
    skyrme_q: i32,
    pion_m_q: i32,
    v4_q: i32,
    smooth_passes: usize,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            scene: Scene::Quench,
            nodes: 100_000,
            graph_seed: 42,
            wave_seed: 7,
            cool_ticks: 180,
            evolve_ticks: 420,
            stride: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            palette: Palette::Signed,
            view: ViewMode::Vol3d,
            s3_mode: false,
            slice_half: 5.0,
            out_dir: PathBuf::from("renders/04_quench"),
            out_mp4: PathBuf::from("renders/04_quench/04_quench.mp4"),
            stiffness_q: 64,
            skyrme_q: 1600,
            pion_m_q: 8,
            v4_q: 120,
            smooth_passes: 2,
        }
    }
}

fn parse_args() -> CliOpts {
    let mut o = CliOpts::default();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    let mut custom_mp4 = false;
    let mut custom_nodes = false;
    let mut custom_out_dir = false;
    let mut custom_width = false;
    let mut custom_height = false;
    while i < args.len() {
        let next = |idx: &mut usize, flag: &str| -> String {
            *idx += 1;
            args.get(*idx)
                .unwrap_or_else(|| panic!("missing value after {flag}"))
                .clone()
        };
        match args[i].as_str() {
            "--scene" => {
                o.scene = match next(&mut i, "--scene").as_str() {
                    "quench" | "04_quench" => Scene::Quench,
                    "unfold" | "01_unfold" => Scene::Unfold,
                    "lorentz" | "06_lorentz" => Scene::Lorentz,
                    "nuclei" | "07_nuclei" => Scene::Nuclei,
                    "h2" | "09_h2" => Scene::H2,
                    "beta" | "10_beta" => Scene::Beta,
                    "bell" | "12_bell" => Scene::Bell,
                    other => panic!("unknown --scene {other} (expected unfold|quench|lorentz|nuclei|h2|beta|bell)"),
                };
            }
            "--nodes" => {
                o.nodes = next(&mut i, "--nodes").parse().expect("invalid --nodes");
                custom_nodes = true;
            }
            "--graph-seed" => {
                o.graph_seed = next(&mut i, "--graph-seed")
                    .parse()
                    .expect("invalid --graph-seed")
            }
            "--wave-seed" => {
                o.wave_seed = next(&mut i, "--wave-seed")
                    .parse()
                    .expect("invalid --wave-seed")
            }
            "--cool" => o.cool_ticks = next(&mut i, "--cool").parse().expect("invalid --cool"),
            "--evolve" => {
                o.evolve_ticks = next(&mut i, "--evolve").parse().expect("invalid --evolve")
            }
            "--stride" => o.stride = next(&mut i, "--stride").parse().expect("invalid --stride"),
            "--fps" => o.fps = next(&mut i, "--fps").parse().expect("invalid --fps"),
            "--width" => {
                o.width = next(&mut i, "--width").parse().expect("invalid --width");
                custom_width = true;
            }
            "--height" => {
                o.height = next(&mut i, "--height").parse().expect("invalid --height");
                custom_height = true;
            }
            "--k2" => o.stiffness_q = next(&mut i, "--k2").parse().expect("invalid --k2"),
            "--k4" => o.skyrme_q = next(&mut i, "--k4").parse().expect("invalid --k4"),
            "--mpi" => o.pion_m_q = next(&mut i, "--mpi").parse().expect("invalid --mpi"),
            "--v4" => o.v4_q = next(&mut i, "--v4").parse().expect("invalid --v4"),
            "--smooth" => {
                o.smooth_passes = next(&mut i, "--smooth").parse().expect("invalid --smooth")
            }
            "--s3" => o.s3_mode = true,
            "--slice-half" => {
                o.slice_half = next(&mut i, "--slice-half")
                    .parse()
                    .expect("invalid --slice-half")
            }
            "--view" => {
                o.view = match next(&mut i, "--view").as_str() {
                    "3d" => ViewMode::Vol3d,
                    "slice" => ViewMode::Slice2d,
                    "split" => ViewMode::Split,
                    other => panic!("unknown --view {other} (expected 3d|slice|split)"),
                };
            }
            "--palette" => {
                o.palette = match next(&mut i, "--palette").as_str() {
                    "signed" => Palette::Signed,
                    "mono" => Palette::Mono,
                    "lab" => Palette::Lab,
                    other => panic!("unknown --palette {other} (expected signed|mono|lab)"),
                };
            }
            "--out-dir" => {
                o.out_dir = PathBuf::from(next(&mut i, "--out-dir"));
                custom_out_dir = true;
            }
            "--out" => {
                o.out_mp4 = PathBuf::from(next(&mut i, "--out"));
                custom_mp4 = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: phi_render [--scene unfold|quench|lorentz|nuclei|h2|beta|bell] [--nodes 24000] [--graph-seed 42] \
                     [--wave-seed 7] [--cool 160] [--evolve 640] [--stride 2] [--fps 30] \
                     [--width 1280] [--height 720] [--palette signed|mono|lab] \
                     [--out-dir renders/01_unfold] [--out path.mp4]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    match o.scene {
        Scene::Unfold => {
            if !custom_nodes {
                o.nodes = 48_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/01_unfold");
            }
        }
        Scene::Lorentz => {
            if !custom_nodes {
                o.nodes = 24_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/06_lorentz");
            }
        }
        Scene::Nuclei => {
            if !custom_nodes {
                o.nodes = 100_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/07_nuclei");
            }
        }
        Scene::H2 => {
            if !custom_nodes {
                o.nodes = 32_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/09_h2");
            }
        }
        Scene::Beta => {
            if !custom_nodes {
                o.nodes = 16_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/10_beta");
            }
        }
        Scene::Bell => {
            if !custom_nodes {
                o.nodes = 16_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/12_bell");
            }
        }
        Scene::Quench => {
            if !custom_nodes {
                o.nodes = 160_000;
            }
            if !custom_width {
                o.width = 1920;
            }
            if !custom_height {
                o.height = 1080;
            }
            if !custom_out_dir {
                o.out_dir = PathBuf::from("renders/04_quench");
            }
        }
    }
    if !custom_mp4 {
        let default_name = match o.scene {
            Scene::Quench => "04_quench.mp4",
            Scene::Unfold => "01_unfold.mp4",
            Scene::Lorentz => "06_lorentz.mp4",
            Scene::Nuclei => "07_nuclei.mp4",
            Scene::H2 => "09_h2.mp4",
            Scene::Beta => "10_beta.mp4",
            Scene::Bell => "12_bell.mp4",
        };
        o.out_mp4 = o.out_dir.join(default_name);
    }
    o.stride = o.stride.max(1);
    o
}

/// 4×4 determinant for local signed Skyrmion baryon density `det([q, ∂_x q, ∂_y q, ∂_z q])`.
#[inline]
fn det4(m: [[f64; 4]; 4]) -> f64 {
    let s0 = m[0][0] * m[1][1] - m[1][0] * m[0][1];
    let s1 = m[0][0] * m[1][2] - m[1][0] * m[0][2];
    let s2 = m[0][0] * m[1][3] - m[1][0] * m[0][3];
    let s3 = m[0][1] * m[1][2] - m[1][1] * m[0][2];
    let s4 = m[0][1] * m[1][3] - m[1][1] * m[0][3];
    let s5 = m[0][2] * m[1][3] - m[1][2] * m[0][3];
    let c5 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
    let c4 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
    let c3 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
    let c2 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
    let c1 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
    let c0 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
    s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
}

/// Precomputed read-only local least-squares gradient weights `(wx, wy, wz)` per neighbor
/// for fast signed topological charge density `ρ_B(u)` visualization.
fn build_local_grad_weights(pos: &[[f64; 3]], adj: &[Vec<usize>]) -> Vec<Vec<[f64; 3]>> {
    let n = pos.len();
    let mut out = vec![Vec::new(); n];
    for u in 0..n {
        let nbs = &adj[u];
        if nbs.len() < 4 {
            out[u] = vec![[0.0; 3]; nbs.len()];
            continue;
        }
        let pu = pos[u];
        let mut ata = [[0.0f64; 3]; 3];
        for &v in nbs {
            let d = [pos[v][0] - pu[0], pos[v][1] - pu[1], pos[v][2] - pu[2]];
            for r in 0..3 {
                for c in 0..3 {
                    ata[r][c] += d[r] * d[c];
                }
            }
        }
        // Small Tikhonov regularization for degenerate frontier stencils.
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += 1e-4;
        }
        let inv = invert_3x3(ata);
        let mut ws = Vec::with_capacity(nbs.len());
        for &v in nbs {
            let d = [pos[v][0] - pu[0], pos[v][1] - pu[1], pos[v][2] - pu[2]];
            ws.push([
                inv[0][0] * d[0] + inv[0][1] * d[1] + inv[0][2] * d[2],
                inv[1][0] * d[0] + inv[1][1] * d[1] + inv[1][2] * d[2],
                inv[2][0] * d[0] + inv[2][1] * d[1] + inv[2][2] * d[2],
            ]);
        }
        out[u] = ws;
    }
    out
}

#[inline]
fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 {
        return [[0.0; 3]; 3];
    }
    let id = 1.0 / det;
    [
        [c00 * id, c10 * id, c20 * id],
        [c01 * id, c11 * id, c21 * id],
        [c02 * id, c12 * id, c22 * id],
    ]
}

/// Build conformal stereographic 3D read-only visualization positions for a closed `S³` fabric.
///
/// Maps the northern hemisphere (`unfold_q[u][0] >= -0.15 * Q_R`) into Euclidean `ℝ³` in hop
/// units (`x_i = r_scale * 2 * q_i / (1 + q_0)`). Returns `(pos, visible_mask, world_r, v_node)`.
fn embed_closed_s3_stereographic(space: &PhiSpace) -> (Vec<[f64; 3]>, Vec<bool>, f64, f64) {
    let n = space.len();
    let qs = space.unfold_q();
    let inv_qr = 1.0 / (Q_R as f64);

    // Measure average chord length of 2-ary edges strictly to scale visual hop units.
    let mut edge_sum = 0.0f64;
    let mut edge_cnt = 0usize;
    for h in &space.fabric.holds {
        if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            let mut d2 = 0.0f64;
            for c in 0..4 {
                let d = (qs[u][c] - qs[v][c]) as f64 * inv_qr;
                d2 += d * d;
            }
            edge_sum += d2.sqrt();
            edge_cnt += 1;
        }
    }
    let avg_edge = (edge_sum / edge_cnt.max(1) as f64).max(1e-6);
    let r_scale = 1.0 / avg_edge;

    let mut pos = vec![[0.0f64; 3]; n];
    let mut vis = vec![false; n];
    let mut vis_cnt = 0usize;
    for u in 0..n {
        if !space.is_trace(u) || u >= qs.len() {
            continue;
        }
        let q0 = qs[u][0] as f64 * inv_qr;
        // Stereographic chart on northern hemisphere (`vis: q0 >= 0.0`) with a smooth collar
        // (`q0 >= -0.35`) so gradient stencils near the equator have exact neighbors.
        if q0 >= -0.35 {
            let denom = 1.0 + q0;
            let sc = 2.0 * r_scale / denom;
            pos[u] = [
                qs[u][1] as f64 * inv_qr * sc,
                qs[u][2] as f64 * inv_qr * sc,
                qs[u][3] as f64 * inv_qr * sc,
            ];
            if q0 >= 0.0 {
                vis[u] = true;
                vis_cnt += 1;
            }
        }
    }
    // Conformal hemisphere ball radius is `2 * r_scale`.
    let world_r = 2.0 * r_scale;
    let v_node = (4.0 / 3.0 * std::f64::consts::PI * r_scale.powi(3)) / (vis_cnt.max(1) as f64);
    (pos, vis, world_r, v_node)
}

struct FrameStats {
    total_cores: usize,
    pos_cores: usize,
    neg_cores: usize,
    ring_cores: usize,
    core_traces: usize,
    core_charges: Vec<(usize, f64)>,
    /// Visible `|B| == 1` cluster centroids `(pos3d, sign ∈ {+1, -1})` for annihilation callout.
    singles: Vec<([f64; 3], i8)>,
}

/// Analyze connected vortex cores (`q0 < -0.35 * Q_R`), signed baryon density `rho[u]`, and
/// local Skyrme energy density `edens[u] = sqrt(e2 + 1.5 * e4)` (reveals hollow `B >= 2` rings).
/// When `s3_alg` is `Some`, uses exact 4-ary `diff3` integer baryon charges per cluster.
#[allow(clippy::too_many_arguments)]
fn analyze_frame(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    adj: &[Vec<usize>],
    grad_w: &[Vec<[f64; 3]>],
    vis_mask: &[bool],
    s3_alg: Option<&PhiAlgebra>,
    v_node: f64,
    rho_out: &mut [f32],
    edens_out: &mut [f32],
    core_kind_out: &mut [u8],
) -> FrameStats {
    use relog_dc::{DistinctionAlgebra, HoldKind};
    let n = space.len();
    let inv_qr = 1.0 / (Q_R as f64);
    let inv_2pi2 = 1.0 / (2.0 * std::f64::consts::PI * std::f64::consts::PI);
    rho_out.fill(0.0);
    edens_out.fill(0.0);
    core_kind_out.fill(0);

    // Compute local signed topological density `ρ_B(u)` and Skyrme gradient density `e2 + 1.5*e4`.
    let q_cut = (Q_R as f64 * 0.65) as i32;
    for u in 0..n {
        if !space.is_trace(u) || !vis_mask[u] {
            continue;
        }
        let qu_i = space.fabric.marks[u].state.q;
        if qu_i[0] > q_cut {
            continue;
        }
        let qu = [
            qu_i[0] as f64 * inv_qr,
            qu_i[1] as f64 * inv_qr,
            qu_i[2] as f64 * inv_qr,
            qu_i[3] as f64 * inv_qr,
        ];
        let mut gx = [0.0f64; 4];
        let mut gy = [0.0f64; 4];
        let mut gz = [0.0f64; 4];
        for (&v, w) in adj[u].iter().zip(grad_w[u].iter()) {
            let qv = space.fabric.marks[v].state.q;
            for c in 0..4 {
                let dq = (qv[c] - qu_i[c]) as f64 * inv_qr;
                gx[c] += w[0] * dq;
                gy[c] += w[1] * dq;
                gz[c] += w[2] * dq;
            }
        }
        let d = det4([qu, gx, gy, gz]);
        rho_out[u] = d as f32;
        let dot4 = |a: [f64; 4], b: [f64; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        let gxx = dot4(gx, gx);
        let gyy = dot4(gy, gy);
        let gzz = dot4(gz, gz);
        let gxy = dot4(gx, gy);
        let gyz = dot4(gy, gz);
        let gzx = dot4(gz, gx);
        let e2 = gxx + gyy + gzz;
        let e4 = (gxx * gyy - gxy * gxy).max(0.0)
            + (gyy * gzz - gyz * gyz).max(0.0)
            + (gzz * gxx - gzx * gzx).max(0.0);
        edens_out[u] = (e2 + 1.5 * e4).sqrt() as f32;
    }

    // Group connected vortex cores (`q0 < -0.25 * Q_R` for S³, `-0.35 * Q_R` for ball).
    let core_th = if s3_alg.is_some() {
        -(Q_R * 20 / 100)
    } else {
        -(Q_R * 35 / 100)
    };
    let mut comp_of = vec![usize::MAX; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut dq = VecDeque::new();

    for u in 0..n {
        if comp_of[u] != usize::MAX || !space.is_trace(u) {
            continue;
        }
        if space.fabric.marks[u].state.q[0] >= core_th {
            continue;
        }
        let cid = comps.len();
        let mut comp = Vec::new();
        comp_of[u] = cid;
        dq.push_back(u);
        while let Some(cur) = dq.pop_front() {
            comp.push(cur);
            for &nb in &adj[cur] {
                if comp_of[nb] == usize::MAX
                    && space.is_trace(nb)
                    && space.fabric.marks[nb].state.q[0] < core_th
                {
                    comp_of[nb] = cid;
                    dq.push_back(nb);
                }
            }
        }
        comps.push(comp);
    }

    // Exact 4-ary `diff3` integer baryon charge per cluster on `ClosedS3`.
    let mut exact_b = vec![0i64; comps.len()];
    if let Some(alg) = s3_alg {
        const AXES: [u32; 1] = [AXIS_CHARGE_B];
        let marks = &space.fabric.marks;
        for h in &space.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.q[0] >= 0 && sb.q[0] >= 0 && sc.q[0] >= 0 && sd.q[0] >= 0 {
                continue;
            }
            let d1 = alg.diff1_vec(sa, sb, &AXES);
            let d2 = alg.diff1_vec(sa, sc, &AXES);
            let d3 = alg.diff1_vec(sa, sd, &AXES);
            let w = alg.diff3(sa, &d1, &d2, &d3, &AXES);
            if w != 0 {
                let deepest = [a, b, c, d]
                    .into_iter()
                    .min_by_key(|&m| marks[m].state.q[0])
                    .unwrap();
                let cid = comp_of[deepest];
                if cid != usize::MAX {
                    exact_b[cid] += w;
                }
            }
        }
    }

    let mut halo_mark = vec![0u32; n];
    let mut halo_gen = 0u32;
    let mut stats = FrameStats {
        total_cores: 0,
        pos_cores: 0,
        neg_cores: 0,
        ring_cores: 0,
        core_traces: 0,
        core_charges: Vec::new(),
        singles: Vec::new(),
    };

    for (cid, comp) in comps.iter().enumerate() {
        if comp.len() < 12 {
            continue;
        }
        let b_est = if s3_alg.is_some() {
            exact_b[cid] as f64
        } else {
            halo_gen += 1;
            let mut sum_rho = 0.0f64;
            for &c in comp {
                if halo_mark[c] != halo_gen {
                    halo_mark[c] = halo_gen;
                    sum_rho += rho_out[c] as f64;
                }
                for &nb in &adj[c] {
                    if halo_mark[nb] != halo_gen {
                        halo_mark[nb] = halo_gen;
                        sum_rho += rho_out[nb] as f64;
                    }
                }
            }
            sum_rho * v_node * inv_2pi2
        };
        if s3_alg.is_some() && exact_b[cid] == 0 {
            continue;
        }
        stats.total_cores += 1;
        stats.core_traces += comp.len();
        stats.core_charges.push((comp.len(), b_est));

        let kind: u8 = if s3_alg.is_some() {
            if exact_b[cid].abs() >= 3 {
                stats.ring_cores += 1;
                4
            } else if exact_b[cid].abs() == 2 {
                stats.ring_cores += 1;
                3
            } else if exact_b[cid] > 0 {
                stats.pos_cores += 1;
                1
            } else {
                stats.neg_cores += 1;
                2
            }
        } else if b_est.abs() >= 1.55 || comp.len() >= 340 {
            stats.ring_cores += 1;
            3
        } else if b_est >= 0.0 {
            stats.pos_cores += 1;
            1
        } else {
            stats.neg_cores += 1;
            2
        };
        if s3_alg.is_some() && exact_b[cid].abs() == 1 {
            let mut sum = [0.0f64; 3];
            let mut vcnt = 0usize;
            for &c in comp {
                if vis_mask[c] {
                    sum[0] += pos[c][0];
                    sum[1] += pos[c][1];
                    sum[2] += pos[c][2];
                    vcnt += 1;
                }
            }
            if vcnt * 2 >= comp.len() && vcnt > 0 {
                let inv = 1.0 / vcnt as f64;
                stats.singles.push((
                    [sum[0] * inv, sum[1] * inv, sum[2] * inv],
                    if exact_b[cid] > 0 { 1 } else { -1 },
                ));
            }
        }
        for &c in comp {
            core_kind_out[c] = kind;
            for &nb in &adj[c] {
                if core_kind_out[nb] == 0 {
                    core_kind_out[nb] = kind;
                }
            }
        }
    }
    stats
}

struct Splat {
    sx: f32,
    sy: f32,
    rad: f32,
    r: f32,
    g: f32,
    b: f32,
}

#[allow(clippy::too_many_arguments)]
fn collect_splats_panel(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    vis_mask: &[bool],
    _rho: &[f32],
    edens: &[f32],
    core_kind: &[u8],
    world_r: f64,
    yaw: f64,
    pitch: f64,
    palette: Palette,
    slice_half: Option<f64>,
    x_off: f64,
    panel_w: f64,
    panel_h: f64,
    splats: &mut Vec<Splat>,
) {
    let n = space.len();
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cam_dist = world_r * 2.55;
    let focal = panel_h * 1.15;
    let res_scale = (panel_h as f32 / 720.0).max(0.75);
    let cx_panel = x_off + panel_w * 0.5;
    let cy_panel = panel_h * 0.5;
    let inv_qr = 1.0 / (Q_R as f64);
    // For 2D orthographic slice, show the full conformal disk cleanly (`0.96 * world_r`).
    let ortho_scale = (panel_w.min(panel_h) * 0.48) / (world_r * 0.96).max(1.0);

    for u in 0..n {
        if !space.is_trace(u) || !vis_mask[u] {
            continue;
        }
        let mk = &space.fabric.marks[u];
        let q = mk.state.q;
        let pq = mk.prev.q;
        let exc = (1.0 - (q[0] as f64) * inv_qr).clamp(0.0, 2.0) * 0.5;
        let dv0 = (q[0] - pq[0]) as f64 * inv_qr;
        let dv1 = (q[1] - pq[1]) as f64 * inv_qr;
        let dv2 = (q[2] - pq[2]) as f64 * inv_qr;
        let dv3 = (q[3] - pq[3]) as f64 * inv_qr;
        let vel = (dv0 * dv0 + dv1 * dv1 + dv2 * dv2 + dv3 * dv3).sqrt();
        let ck = core_kind[u];

        if ck == 0 && exc < 0.05 && vel < 0.012 {
            continue;
        }

        let [px, py, pz] = pos[u];
        let (sx, sy_p, inv_z, depth_fade) = if let Some(sh) = slice_half {
            // Flat 2D equatorial cross-section (`|pz| <= sh`) with Gaussian slab weight!
            if pz.abs() > sh {
                continue;
            }
            let slab_w = (-(pz / (sh * 0.55)).powi(2)).exp() as f32;
            let sx = (cx_panel + px * ortho_scale) as f32;
            let sy_p = (cy_panel - py * ortho_scale) as f32;
            if sx < x_off as f32 + 2.0
                || sx > (x_off + panel_w) as f32 - 2.0
                || sy_p < 2.0
                || sy_p > panel_h as f32 - 2.0
            {
                continue;
            }
            (sx, sy_p, ortho_scale * 1.15, 1.45 * slab_w)
        } else {
            let rx = px * cy + pz * sy;
            let rz0 = -px * sy + pz * cy;
            let ry = py * cp - rz0 * sp;
            let rz = py * sp + rz0 * cp;
            let z_cam = cam_dist - rz;
            if z_cam < 1.5 {
                continue;
            }
            let iz = focal / z_cam;
            let sx = (cx_panel + rx * iz) as f32;
            let sy_p = (cy_panel - ry * iz) as f32;
            if sx < x_off as f32 + 2.0
                || sx > (x_off + panel_w) as f32 - 2.0
                || sy_p < 2.0
                || sy_p > panel_h as f32 - 2.0
            {
                continue;
            }
            (sx, sy_p, iz, ((cam_dist / z_cam).clamp(0.45, 1.55)) as f32)
        };

        let (r, g, b, rad) = match palette {
            Palette::Signed => {
                if ck != 0 {
                    let core_w = ((exc - 0.30).max(0.0) / 0.70) as f32;
                    let ed = edens[u];
                    let ed_w = ed / (ed + 0.50);
                    let w = if ck >= 3 {
                        ed_w * ed_w
                    } else {
                        let b = 0.45 * ed_w + 0.55 * core_w;
                        b * b
                    };
                    let intensity = (0.014 + 0.24 * w) * depth_fade;
                    let (cr, cg, cb) = match ck {
                        1 => (1.00f32, 0.52f32, 0.06f32), // B=+1 vivid amber-orange
                        2 => (0.10f32, 0.74f32, 1.00f32), // B=-1 vivid sky-blue
                        3 => (1.00f32, 0.24f32, 0.72f32), // |B|=2 hot magenta ring
                        _ => (0.16f32, 0.94f32, 0.56f32), // |B|>=3 emerald cluster
                    };
                    let sz = ((0.34 + 0.16 * ed_w.max(core_w)) * inv_z as f32)
                        .clamp(1.6 * res_scale, 4.6 * res_scale);
                    (cr * intensity, cg * intensity, cb * intensity, sz)
                } else {
                    // Clean wave ripples & B=0 annihilation flashes: faint noise stays dark,
                    // real annihilation bursts and outgoing waves glow vivid lavender-violet.
                    let v_norm = ((vel as f32 - 0.015).max(0.0) / 0.064).min(5.0);
                    let e_flash = ((exc as f32 - 0.48).max(0.0) / 0.52).min(1.0);
                    let wave_i = v_norm.powf(1.95) * 0.095 + e_flash.powf(2.1) * 0.045;
                    let intensity = wave_i * depth_fade;
                    let hot = (v_norm * 0.34 + e_flash * 0.55).min(0.68);
                    let sz = ((0.36 + 0.12 * e_flash) * inv_z as f32)
                        .clamp(1.3 * res_scale, 4.2 * res_scale);
                    (
                        (0.60 + 0.34 * hot) * intensity,
                        (0.24 + 0.38 * hot) * intensity,
                        1.00 * intensity,
                        sz,
                    )
                }
            }
            Palette::Mono => {
                let core_w = ((exc - 0.20).max(0.0) / 0.80) as f32;
                let intensity = (0.006 * vel as f32 + 0.14 * core_w * core_w) * depth_fade;
                let sz = ((0.18 + 0.15 * core_w) * inv_z as f32).clamp(1.2, 4.8);
                (0.68 * intensity, 0.88 * intensity, 1.00 * intensity, sz)
            }
            Palette::Lab => {
                let e = (exc as f32).clamp(0.0, 1.0);
                let intensity = (0.01 + 0.14 * e * e + 0.04 * vel as f32) * depth_fade;
                let sz = ((0.18 + 0.14 * e) * inv_z as f32).clamp(1.2, 4.8);
                (
                    (0.2 + 0.8 * e) * intensity,
                    (0.3 + 0.7 * (1.0 - (e - 0.5).abs() * 2.0).max(0.0)) * intensity,
                    (1.0 - 0.7 * e) * intensity,
                    sz,
                )
            }
        };
        if r + g + b > 1e-4 {
            splats.push(Splat {
                sx,
                sy: sy_p,
                rad,
                r,
                g,
                b,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_frame(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    vis_mask: &[bool],
    rho: &[f32],
    edens: &[f32],
    core_kind: &[u8],
    world_r: f64,
    yaw: f64,
    pitch: f64,
    palette: Palette,
    view: ViewMode,
    slice_half: f64,
    width: usize,
    height: usize,
    hud_line1: &str,
    hud_line2: &str,
    hdr: &mut [f32],
    rgb: &mut [u8],
) {
    let n = space.len();
    let mut splats: Vec<Splat> = Vec::with_capacity(n / 4);
    match view {
        ViewMode::Vol3d => {
            collect_splats_panel(
                space, pos, vis_mask, rho, edens, core_kind, world_r, yaw, pitch, palette, None,
                0.0, width as f64, height as f64, &mut splats,
            );
        }
        ViewMode::Slice2d => {
            collect_splats_panel(
                space, pos, vis_mask, rho, edens, core_kind, world_r, yaw, pitch, palette,
                Some(slice_half), 0.0, width as f64, height as f64, &mut splats,
            );
        }
        ViewMode::Split => {
            let hw = (width / 2) as f64;
            collect_splats_panel(
                space, pos, vis_mask, rho, edens, core_kind, world_r, yaw, pitch, palette, None,
                0.0, hw, height as f64, &mut splats,
            );
            collect_splats_panel(
                space, pos, vis_mask, rho, edens, core_kind, world_r, yaw, pitch, palette,
                Some(slice_half), hw, width as f64 - hw, height as f64, &mut splats,
            );
        }
    }

    // Clear HDR framebuffer to deep azure-obsidian rest background with subtle vignette.
    let vcx = width as f32 * 0.5;
    let vcy = height as f32 * 0.5;
    let inv_vr2 = 1.0 / (vcx * vcx + vcy * vcy).max(1.0);
    for y in 0..height {
        let dy = y as f32 - vcy;
        let row = y * width * 3;
        for x in 0..width {
            let dx = x as f32 - vcx;
            let v = (1.0 - 0.58 * (dx * dx + dy * dy) * inv_vr2).clamp(0.40, 1.0);
            let idx = row + x * 3;
            hdr[idx] = 0.0008 * v;
            hdr[idx + 1] = 0.0016 * v;
            hdr[idx + 2] = 0.0036 * v;
        }
    }

    // Parallel tile-strip circular Gaussian splatting across CPU cores (zero locks, zero box clipping).
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(8);
    let rows_per_band = height.div_ceil(n_threads);
    let splats_ref = &splats;

    std::thread::scope(|s| {
        for (band_idx, band) in hdr.chunks_mut(rows_per_band * width * 3).enumerate() {
            let y0 = band_idx * rows_per_band;
            let band_h = band.len() / (width * 3);
            let y1 = y0 + band_h;
            s.spawn(move || {
                for sp in splats_ref {
                    let r_cut = sp.rad * 3.0;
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
                    let inv_2s2 = 0.5 / (sp.rad * sp.rad);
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
                            let w = (-d2 * inv_2s2).exp() * edge * edge;
                            if w > 0.002 {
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

    // Hue-preserving luminance tone-mapping + sRGB gamma -> RGB24 (vivid solid cores without
    // washing out saturated gold/cyan/magenta into white).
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
            let mapped = peak / (1.0 + 0.72 * peak);
            let sc = mapped / peak;
            // Subtle incandescent core highlight only at extreme density (`peak > 2.2`).
            let hi = ((peak - 2.2).max(0.0) / (peak + 6.0)).min(0.24);
            dst[0] = to_u8(src[0] * sc + hi * (1.0 - src[0] * sc));
            dst[1] = to_u8(src[1] * sc + hi * (1.0 - src[1] * sc));
            dst[2] = to_u8(src[2] * sc + hi * (1.0 - src[2] * sc));
        }
    }

    // Subtle divider line in Split mode + minimal 5×7 HUD overlay.
    if view == ViewMode::Split {
        let mid_x = width / 2;
        for y in 0..height {
            let idx = (y * width + mid_x) * 3;
            rgb[idx] = 48;
            rgb[idx + 1] = 58;
            rgb[idx + 2] = 76;
        }
        draw_text(rgb, width, height, mid_x + 18, 20, 2, [205, 220, 240], "2D EQUATORIAL SLICE");
    }
    draw_hud_bar(rgb, width, height, hud_line1, hud_line2);
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        ':' => [0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        _ => [0x00; 7],
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    scale: usize,
    color: [u8; 3],
    text: &str,
) {
    let mut cx = x0;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (ry, &bits) in g.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for dy in 0..scale {
                        let py = y0 + ry * scale + dy;
                        if py >= height {
                            continue;
                        }
                        for dx in 0..scale {
                            let px = cx + rx * scale + dx;
                            if px >= width {
                                continue;
                            }
                            let idx = (py * width + px) * 3;
                            rgb[idx] = color[0];
                            rgb[idx + 1] = color[1];
                            rgb[idx + 2] = color[2];
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

#[inline]
fn project_3d_to_screen(
    p: [f64; 3],
    world_r: f64,
    yaw: f64,
    pitch: f64,
    width: usize,
    height: usize,
) -> Option<(f32, f32, f32)> {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cam_dist = world_r * 2.55;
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
    let sy_p = (height as f64 * 0.5 - ry * iz) as f32;
    Some((sx, sy_p, iz as f32))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_px(rgb: &mut [u8], width: usize, height: usize, x: isize, y: isize, col: [u8; 3], a: f32) {
    if x < 0 || y < 0 || (x as usize) >= width || (y as usize) >= height || a <= 0.0 {
        return;
    }
    let a = a.clamp(0.0, 1.0);
    let idx = (y as usize * width + x as usize) * 3;
    for c in 0..3 {
        rgb[idx + c] = (rgb[idx + c] as f32 * (1.0 - a) + col[c] as f32 * a).round() as u8;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_red_callout(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    half_sz: f32,
    alpha: f32,
    label: &str,
) {
    let x0 = (cx - half_sz).round() as isize;
    let x1 = (cx + half_sz).round() as isize;
    let y0 = (cy - half_sz).round() as isize;
    let y1 = (cy + half_sz).round() as isize;
    let border_col = [235u8, 62u8, 62u8];
    let corner_col = [255u8, 92u8, 82u8];
    let border_a = 0.72 * alpha;
    let corner_a = 0.96 * alpha;
    let corner_len = ((half_sz * 0.28).round() as isize).clamp(12, 28);

    // Thin red square border (2 px).
    for t in 0..2isize {
        for x in x0..=x1 {
            blend_px(rgb, width, height, x, y0 + t, border_col, border_a);
            blend_px(rgb, width, height, x, y1 - t, border_col, border_a);
        }
        for y in y0..=y1 {
            blend_px(rgb, width, height, x0 + t, y, border_col, border_a);
            blend_px(rgb, width, height, x1 - t, y, border_col, border_a);
        }
    }

    // Crisp brighter corner brackets (3 px).
    for t in 0..3isize {
        for k in 0..=corner_len {
            blend_px(rgb, width, height, x0 + k, y0 + t, corner_col, corner_a);
            blend_px(rgb, width, height, x1 - k, y0 + t, corner_col, corner_a);
            blend_px(rgb, width, height, x0 + k, y1 - t, corner_col, corner_a);
            blend_px(rgb, width, height, x1 - k, y1 - t, corner_col, corner_a);
            blend_px(rgb, width, height, x0 + t, y0 + k, corner_col, corner_a);
            blend_px(rgb, width, height, x1 - t, y0 + k, corner_col, corner_a);
            blend_px(rgb, width, height, x0 + t, y1 - k, corner_col, corner_a);
            blend_px(rgb, width, height, x1 - t, y1 - k, corner_col, corner_a);
        }
    }

    // Label directly above the top-left corner of the red box.
    let scale = if width >= 1600 { 2usize } else { 1usize };
    let lx = x0.max(12) as usize;
    let ly = (y0 - (scale * 9 + 6) as isize).max(12) as usize;
    let tw = label.len() * 6 * scale + 10;
    let th = scale * 7 + 8;
    for y in ly.saturating_sub(3)..(ly + th).min(height) {
        for x in lx.saturating_sub(4)..(lx + tw).min(width) {
            blend_px(rgb, width, height, x as isize, y as isize, [24, 10, 12], 0.65 * alpha);
        }
    }
    let tc = [
        (255.0 * alpha) as u8,
        (115.0 * alpha) as u8,
        (105.0 * alpha) as u8,
    ];
    draw_text(rgb, width, height, lx, ly, scale, tc, label);
}

/// Pre-detected real `(+1, -1)` annihilation event found in a fast GPU scout pass.
struct AnnihilationEvent {
    frame: usize,
    tick: usize,
    pos: [f64; 3],
}

#[derive(Clone, Copy)]
struct CoreSnapshot {
    pos: [f64; 3],
    charge: i32,
}

/// Fast lightweight extraction of visible core clusters via 4-ary `diff3` (used by scout pass).
fn find_visible_cores(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    adj: &[Vec<usize>],
    vis_mask: &[bool],
    alg: &PhiAlgebra,
) -> Vec<CoreSnapshot> {
    use relog_dc::{DistinctionAlgebra, HoldKind};
    let n = space.len();
    let core_th = -(Q_R * 20 / 100);
    let mut comp_of = vec![usize::MAX; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut dq = VecDeque::new();
    for u in 0..n {
        if comp_of[u] != usize::MAX || !space.is_trace(u) {
            continue;
        }
        if space.fabric.marks[u].state.q[0] >= core_th {
            continue;
        }
        let cid = comps.len();
        let mut comp = Vec::new();
        comp_of[u] = cid;
        dq.push_back(u);
        while let Some(cur) = dq.pop_front() {
            comp.push(cur);
            for &nb in &adj[cur] {
                if comp_of[nb] == usize::MAX
                    && space.is_trace(nb)
                    && space.fabric.marks[nb].state.q[0] < core_th
                {
                    comp_of[nb] = cid;
                    dq.push_back(nb);
                }
            }
        }
        comps.push(comp);
    }
    let mut exact_b = vec![0i64; comps.len()];
    const AXES: [u32; 1] = [AXIS_CHARGE_B];
    let marks = &space.fabric.marks;
    for h in &space.fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
            continue;
        }
        let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
        let (sa, sb, sc, sd) = (&marks[a].state, &marks[b].state, &marks[c].state, &marks[d].state);
        if sa.q[0] >= 0 && sb.q[0] >= 0 && sc.q[0] >= 0 && sd.q[0] >= 0 {
            continue;
        }
        let d1 = alg.diff1_vec(sa, sb, &AXES);
        let d2 = alg.diff1_vec(sa, sc, &AXES);
        let d3 = alg.diff1_vec(sa, sd, &AXES);
        let w = alg.diff3(sa, &d1, &d2, &d3, &AXES);
        if w != 0 {
            let deepest = [a, b, c, d]
                .into_iter()
                .min_by_key(|&m| marks[m].state.q[0])
                .unwrap();
            let cid = comp_of[deepest];
            if cid != usize::MAX {
                exact_b[cid] += w;
            }
        }
    }
    let mut out = Vec::new();
    for (cid, comp) in comps.iter().enumerate() {
        if comp.len() < 12 {
            continue;
        }
        let mut sum = [0.0f64; 3];
        let mut vcnt = 0usize;
        for &c in comp {
            if vis_mask[c] {
                sum[0] += pos[c][0];
                sum[1] += pos[c][1];
                sum[2] += pos[c][2];
                vcnt += 1;
            }
        }
        if vcnt * 2 >= comp.len() && vcnt > 0 {
            let inv = 1.0 / vcnt as f64;
            out.push(CoreSnapshot {
                pos: [sum[0] * inv, sum[1] * inv, sum[2] * inv],
                charge: exact_b[cid] as i32,
            });
        }
    }
    out
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

pub fn draw_hud_bar(rgb: &mut [u8], width: usize, height: usize, line1: &str, line2: &str) {
    let scale = if width >= 1200 { 2 } else { 1 };
    let max_box = width / 2 - 18;
    let use_scale = if line1.len().max(line2.len()) * 6 * scale + 24 > max_box {
        1
    } else {
        scale
    };
    let box_w = (line1.len().max(line2.len()) * 6 * use_scale + 22).min(width.saturating_sub(16));
    let box_h = (use_scale * 22 + 12).min(height);
    for y in 12..(12 + box_h).min(height) {
        for x in 12..(12 + box_w).min(width) {
            let idx = (y * width + x) * 3;
            rgb[idx] = (rgb[idx] as u16 * 3 / 10) as u8;
            rgb[idx + 1] = (rgb[idx + 1] as u16 * 3 / 10) as u8;
            rgb[idx + 2] = (rgb[idx + 2] as u16 * 3 / 10) as u8;
        }
    }
    draw_text(rgb, width, height, 22, 18, use_scale, [215, 228, 245], line1);
    draw_text(
        rgb,
        width,
        height,
        22,
        18 + use_scale * 11,
        use_scale,
        [160, 195, 230],
        line2,
    );
}

pub fn save_ppm_as_png(rgb: &[u8], width: usize, height: usize, png_path: &PathBuf) {
    let ppm_path = png_path.with_extension("ppm");
    if let Ok(f) = File::create(&ppm_path) {
        let mut w = BufWriter::new(f);
        let _ = write!(w, "P6\n{width} {height}\n255\n");
        let _ = w.write_all(rgb);
        let _ = w.flush();
    }
    let ok = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(&ppm_path)
        .arg(png_path)
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        let _ = fs::remove_file(&ppm_path);
    }
}

fn main() {
    let opts = parse_args();
    if opts.scene == Scene::Unfold {
        unfold::run_unfold_scene(&opts);
        return;
    }
    if opts.scene == Scene::Lorentz {
        lorentz::run_lorentz_scene(&opts);
        return;
    }
    if opts.scene == Scene::Nuclei {
        nuclei::run_nuclei_scene(&opts);
        return;
    }
    if opts.scene == Scene::H2 {
        h2::run_h2_scene(&opts);
        return;
    }
    if opts.scene == Scene::Beta {
        beta::run_beta_scene(&opts);
        return;
    }
    if opts.scene == Scene::Bell {
        bell::run_bell_scene(&opts);
        return;
    }
    fs::create_dir_all(&opts.out_dir).expect("failed to create output directory");
    if let Some(parent) = opts.out_mp4.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let backend = gpu_backend_name().unwrap_or_else(|| "CPU".to_string());
    let device = gpu_device_name().unwrap_or_else(|| "fallback".to_string());
    println!(
        "[phi_render] backend={backend} ({device}) nodes={} cool={} evolve={} stride={} res={}x{}@{}fps",
        opts.nodes, opts.cool_ticks, opts.evolve_ticks, opts.stride, opts.width, opts.height, opts.fps
    );

    let t0 = Instant::now();
    let mut space = PhiSpace::new_closed_s3(opts.graph_seed);
    space.unfold_s3_to(opts.nodes, 200);
    let n = space.len();
    let active_n = space.active_trace_count();
    let t_grow = t0.elapsed();
    println!(
        "[phi_render] closed_s3 active_traces={} holds_2={} holds_3={} holds_4={} in {:.2}s",
        active_n,
        space.fabric.active_hold_count(2),
        space.fabric.active_hold_count(3),
        space.fabric.active_hold_count(4),
        t_grow.as_secs_f64()
    );

    let t_emb0 = Instant::now();
    let adj = space.build_adj();
    let (pos, vis_mask, world_r, v_node) = embed_closed_s3_stereographic(&space);
    println!(
        "[phi_render] read-only conformal stereographic S³ chart ready (R={:.2}, vis={}, v_node={:.3}) in {:.2}s",
        world_r,
        vis_mask.iter().filter(|&&b| b).count(),
        v_node,
        t_emb0.elapsed().as_secs_f64()
    );
    let grad_w = build_local_grad_weights(&pos, &adj);

    // Initialize pure random smooth S³ waves on the closed 3-sphere (zero walls, zero sponge).
    let mut rng = Rng::new(opts.wave_seed);
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let mut v = [0i64; 4];
        for c in &mut v {
            *c = (rng.next_u32() as i32 >> 15) as i64;
        }
        let q = project_s3(v, [Q_R, 0, 0, 0]);
        space.fabric.marks[u].state = PhiState::with_q(q, false);
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }
    for _ in 0..opts.smooth_passes {
        let prev: Vec<[i32; 4]> = (0..n).map(|u| space.fabric.marks[u].state.q).collect();
        for u in 0..n {
            if !space.is_trace(u) {
                continue;
            }
            let mut acc = [
                prev[u][0] as i64 * 2,
                prev[u][1] as i64 * 2,
                prev[u][2] as i64 * 2,
                prev[u][3] as i64 * 2,
            ];
            for &nb in &adj[u] {
                for c in 0..4 {
                    acc[c] += prev[nb][c] as i64;
                }
            }
            space.fabric.marks[u].state.q = project_s3(acc, prev[u]);
            space.fabric.marks[u].prev.q = space.fabric.marks[u].state.q;
        }
    }

    let field = FieldConfig {
        stiffness_q: opts.stiffness_q,
        skyrme_q: opts.skyrme_q,
        keep_bulk_q: 4096,
        pion_m_q: opts.pion_m_q,
        v4_q: opts.v4_q,
    };
    let mut cool_alg = PhiAlgebra::from_config(field);
    cool_alg.keep_bulk_q = 3650;
    let evolve_alg = PhiAlgebra::from_config(field);

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 90,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space
        .fabric
        .bind_scope(reg, (0..n).filter(|&u| space.is_trace(u)).collect());

    let total_ticks = opts.cool_ticks + opts.evolve_ticks;
    let total_frames = total_ticks / opts.stride + 1;
    let keyframe_indices = [
        0usize,
        (opts.cool_ticks / opts.stride).min(total_frames - 1),
        (total_frames * 2 / 5).min(total_frames - 1),
        (total_frames * 7 / 10).min(total_frames - 1),
        total_frames - 1,
    ];

    // Fast GPU scout pass (~7s) to locate the cleanest central `(+1, -1)` annihilation in EVOLVE
    // so the red callout box can appear 22 frames *before* impact and hold 55 frames for the wave.
    let ann_event: Option<AnnihilationEvent> = if opts.view == ViewMode::Vol3d {
        let t_scout = Instant::now();
        let init_marks = space.fabric.marks.clone();
        let mut scout_gpu = GpuBatch::new();
        // Fast-forward through QUENCH in one resident GPU call.
        scout_gpu.step_n_resident(&mut space.fabric, reg, &cool_alg, opts.cool_ticks);
        let scout_step = (opts.stride * 2).max(4);
        let mut s_tick = opts.cool_ticks;
        let mut history: Vec<(usize, Vec<CoreSnapshot>)> = Vec::new();
        history.push((s_tick, find_visible_cores(&space, &pos, &adj, &vis_mask, &evolve_alg)));

        while s_tick + scout_step <= total_ticks {
            scout_gpu.step_n_resident(&mut space.fabric, reg, &evolve_alg, scout_step);
            s_tick += scout_step;
            history.push((s_tick, find_visible_cores(&space, &pos, &adj, &vis_mask, &evolve_alg)));
        }

        let mut best_ev: Option<(f64, AnnihilationEvent)> = None;
        for idx in 1..history.len() {
            let (cur_t, ref cur_cores) = history[idx];
            let (_, ref prev_cores) = history[idx - 1];
            let post_idx = (idx + 2).min(history.len() - 1);
            let (_, ref post_cores) = history[post_idx];
            // Check future snapshot ~24 ticks later to guarantee the square clears completely.
            let fut_idx = (idx + 6).min(history.len() - 1);
            let (_, ref fut_cores) = history[fut_idx];

            for &ca in prev_cores {
                if ca.charge != 1 {
                    continue;
                }
                let pa = ca.pos;
                let ra = (pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2]).sqrt();
                if ra > world_r * 0.90 {
                    continue;
                }
                let still_alive = cur_cores
                    .iter()
                    .any(|c| c.charge == 1 && dist3(pa, c.pos) < 8.0);
                if still_alive {
                    continue;
                }
                let nearest_neg = prev_cores
                    .iter()
                    .filter(|c| c.charge == -1)
                    .map(|c| (c.pos, dist3(pa, c.pos)))
                    .min_by(|x, y| x.1.total_cmp(&y.1));
                if let Some((pb, d_pair)) = nearest_neg
                    && d_pair < 22.0
                {
                    let neg_vanished = !post_cores
                        .iter()
                        .any(|c| c.charge == -1 && dist3(pb, c.pos) < 8.5);
                    let mid = [
                        0.5 * (pa[0] + pb[0]),
                        0.5 * (pa[1] + pb[1]),
                        0.5 * (pa[2] + pb[2]),
                    ];
                    let r_mid = (mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]).sqrt();
                    let ev_frame = cur_t / opts.stride;
                    // Require zero surviving topological cores (B != 0) near `mid` in 3D AND
                    // zero topological cores overlapping the 2D red callout box on screen!
                    let clear_3d = post_cores
                        .iter()
                        .chain(fut_cores.iter())
                        .filter(|c| c.charge != 0)
                        .all(|c| dist3(mid, c.pos) > 9.5);
                    let clear_2d = [(history[post_idx].0, post_cores), (history[fut_idx].0, fut_cores)]
                        .into_iter()
                        .all(|(chk_t, cores)| {
                            let chk_f = chk_t / opts.stride;
                            let frac = chk_f as f64 / (total_frames.max(2) - 1) as f64;
                            let yaw = 0.4 + frac * std::f64::consts::TAU * 0.85;
                            let pitch = 0.28 + 0.14 * (frac * std::f64::consts::TAU).sin();
                            let Some((mx, my, iz)) = project_3d_to_screen(
                                mid, world_r, yaw, pitch, opts.width, opts.height,
                            ) else {
                                return false;
                            };
                            let res_scale = (opts.height as f32 / 720.0).max(0.75);
                            let half_px = (68.0 * res_scale * (iz * 0.82).clamp(0.72, 1.28))
                                .clamp(44.0 * res_scale, 92.0 * res_scale);
                            cores.iter().filter(|c| c.charge != 0).all(|c| {
                                match project_3d_to_screen(
                                    c.pos, world_r, yaw, pitch, opts.width, opts.height,
                                ) {
                                    Some((cx, cy, _)) => {
                                        (cx - mx).abs() > half_px * 1.25
                                            || (cy - my).abs() > half_px * 1.25
                                    }
                                    None => true,
                                }
                            })
                        });
                    let in_window = cur_t >= opts.cool_ticks + 24 && cur_t + 65 <= total_ticks;
                    println!(
                        "[phi_render:scout] candidate t={cur_t} frame={ev_frame} d={d_pair:.1} r={r_mid:.1} mutual={neg_vanished} clear3d={clear_3d} clear2d={clear_2d}"
                    );
                    if d_pair < 16.0 && neg_vanished && clear_3d && clear_2d {
                        let score = (if in_window { 50.0 } else { 0.0 })
                            + (cur_t as f64 * 0.05)
                            - r_mid
                            - d_pair * 1.5;
                        if best_ev.as_ref().is_none_or(|(bs, _)| score > *bs) {
                            best_ev = Some((
                                score,
                                AnnihilationEvent {
                                    frame: ev_frame,
                                    tick: cur_t,
                                    pos: mid,
                                },
                            ));
                        }
                    }
                }
            }
        }
        // Restore initial state for the exact full render pass.
        space.fabric.marks = init_marks;
        space.fabric.ticks = 0;
        let chosen = best_ev.map(|(_, e)| e);
        if let Some(ref e) = chosen {
            println!(
                "[phi_render:scout] selected annihilation at t={} (frame {}) pos=({:.1},{:.1},{:.1}) in {:.2}s",
                e.tick,
                e.frame,
                e.pos[0],
                e.pos[1],
                e.pos[2],
                t_scout.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "[phi_render:scout] no isolated EVOLVE annihilation found in {:.2}s",
                t_scout.elapsed().as_secs_f64()
            );
        }
        chosen
    } else {
        None
    };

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
            &format!("{}x{}", opts.width, opts.height),
            "-r",
            &opts.fps.to_string(),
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

    let mut gpu_batch = GpuBatch::new();
    let mut rho = vec![0.0f32; n];
    let mut edens = vec![0.0f32; n];
    let mut core_kind = vec![0u8; n];
    let mut hdr = vec![0.0f32; opts.width * opts.height * 3];
    let mut rgb = vec![0u8; opts.width * opts.height * 3];

    let mut tick = 0usize;
    let mut gpu_time_ms = 0.0f64;
    let mut render_time_ms = 0.0f64;
    let mut peak_cores = 0usize;

    for frame in 0..total_frames {
        let tr0 = Instant::now();
        let st = analyze_frame(
            &space,
            &pos,
            &adj,
            &grad_w,
            &vis_mask,
            Some(&evolve_alg),
            v_node,
            &mut rho,
            &mut edens,
            &mut core_kind,
        );
        if st.total_cores > peak_cores {
            peak_cores = st.total_cores;
        }
        let phase = if tick < opts.cool_ticks {
            "QUENCH"
        } else {
            "EVOLVE"
        };
        let line1 = format!(
            "RELOG-PHI 04 | SEED={}/{} | N={}K | {phase} T={tick:04}",
            opts.graph_seed,
            opts.wave_seed,
            active_n / 1000
        );
        let line2 = format!(
            "SOLITONS={} (+{} -{} RING={}) | PEAK={} | CORE NODES={}",
            st.total_cores, st.pos_cores, st.neg_cores, st.ring_cores, peak_cores, st.core_traces
        );

        let frac = frame as f64 / (total_frames.max(2) - 1) as f64;
        let yaw = 0.4 + frac * std::f64::consts::TAU * 0.85;
        let pitch = 0.28 + 0.14 * (frac * std::f64::consts::TAU).sin();
        render_frame(
            &space,
            &pos,
            &vis_mask,
            &rho,
            &edens,
            &core_kind,
            world_r,
            yaw,
            pitch,
            opts.palette,
            opts.view,
            opts.slice_half,
            opts.width,
            opts.height,
            &line1,
            &line2,
            &mut hdr,
            &mut rgb,
        );

        // Overlay red square callout around the scouted (+1, -1) annihilation event.
        if let Some(ref ev) = ann_event {
            let lead = 24usize;
            let trail = 56usize;
            let f_start = ev.frame.saturating_sub(lead);
            let f_end = ev.frame + trail;
            if frame >= f_start && frame <= f_end
                && let Some((sx, sy, iz)) =
                    project_3d_to_screen(ev.pos, world_r, yaw, pitch, opts.width, opts.height)
            {
                let res_scale = (opts.height as f32 / 720.0).max(0.75);
                let after = frame >= ev.frame;
                let alpha = if frame < f_start + 8 {
                    (frame - f_start + 1) as f32 / 8.0
                } else if frame > f_end.saturating_sub(18) {
                    (f_end - frame) as f32 / 18.0
                } else {
                    1.0
                };
                let expand = if after {
                    1.0 + ((frame - ev.frame) as f32 / trail as f32) * 0.42
                } else {
                    1.0
                };
                let half_sz = (7.2 * iz * expand).clamp(74.0 * res_scale, 195.0 * res_scale);
                let label = if after {
                    "ANNIHILATION -> WAVE"
                } else {
                    "(+1,-1) COLLISION"
                };
                draw_red_callout(
                    &mut rgb,
                    opts.width,
                    opts.height,
                    sx,
                    sy,
                    half_sz,
                    alpha.clamp(0.0, 1.0),
                    label,
                );
                if frame == ev.frame.saturating_sub(10) {
                    let p = opts.out_dir.join("frame_ann_pair.png");
                    save_ppm_as_png(&rgb, opts.width, opts.height, &p);
                }
                if frame == ev.frame + 12 {
                    let p = opts.out_dir.join("frame_ann_burst.png");
                    save_ppm_as_png(&rgb, opts.width, opts.height, &p);
                }
            }
        }

        render_time_ms += tr0.elapsed().as_secs_f64() * 1000.0;

        ff_in.write_all(&rgb).expect("failed writing frame to ffmpeg");

        if keyframe_indices.contains(&frame) {
            let kf_path = opts.out_dir.join(format!("frame_t{tick:04}.png"));
            save_ppm_as_png(&rgb, opts.width, opts.height, &kf_path);
        }

        if frame % 40 == 0 || frame + 1 == total_frames {
            let (ke, e2, e4) =
                energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
            let (epi, ev4) = potential_energy_fabric(&space.fabric, field.pion_m_q, field.v4_q);
            println!(
                "[frame {:3}/{} t={:4} {phase}] cores={:2} (+{:2} -{:2} ring={:2}) core_nodes={:5} H={}",
                frame + 1,
                total_frames,
                tick,
                st.total_cores,
                st.pos_cores,
                st.neg_cores,
                st.ring_cores,
                st.core_traces,
                ke + e2 + e4 + epi + ev4
            );
            if frame + 1 == total_frames && !st.core_charges.is_empty() {
                let summary: Vec<String> = st
                    .core_charges
                    .iter()
                    .map(|(sz, b)| format!("(n={sz}, B={b:+.2})"))
                    .collect();
                println!("[phi_render] surviving cores: {}", summary.join(", "));
            }
        }

        if frame + 1 < total_frames {
            let tg0 = Instant::now();
            let step_end = (tick + opts.stride).min(total_ticks);
            if tick < opts.cool_ticks && step_end > opts.cool_ticks {
                let c1 = opts.cool_ticks - tick;
                let c2 = step_end - opts.cool_ticks;
                gpu_batch.step_n_resident(&mut space.fabric, reg, &cool_alg, c1);
                gpu_batch.step_n_resident(&mut space.fabric, reg, &evolve_alg, c2);
            } else if tick < opts.cool_ticks {
                gpu_batch.step_n_resident(&mut space.fabric, reg, &cool_alg, step_end - tick);
            } else {
                gpu_batch.step_n_resident(&mut space.fabric, reg, &evolve_alg, step_end - tick);
            }
            gpu_time_ms += tg0.elapsed().as_secs_f64() * 1000.0;
            tick = step_end;
        }
    }

    let _ = ff_in.flush();
    drop(ff_in);
    let status = ffmpeg.wait().expect("ffmpeg wait failed");
    assert!(status.success(), "ffmpeg exited with {status}");

    println!(
        "[phi_render] DONE -> {} | total={:.2}s (gpu={:.2}s, render={:.2}s) | peak_cores={peak_cores}",
        opts.out_mp4.display(),
        t0.elapsed().as_secs_f64(),
        gpu_time_ms / 1000.0,
        render_time_ms / 1000.0,
    );
}
