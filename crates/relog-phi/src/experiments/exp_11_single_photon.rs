//! Experiment 11: Single Indivisible Photon (`g²(0) = 0`), Single-Click Interference,
//! and Atomic Photoelectric Threshold (`K = ħω - W`) strictly inside `relog-dc`.
//!
//! Uses the domain-neutral pre-manifested `HoldKind::Latent` primitive (`StepEvent::LatentResolved`)
//! and `AXIS_QUANTUM` on top of exact Gauss-conserving `AXIS_EM` Maxwell waves (`div_err == 0`) on
//! closed `S³`:
//!
//! - **10A (`BeamSplitterG2`):** `50/50` beam splitter comparing 1 `HoldKind::Latent` photon
//!   (`g²(0) = 0.000`, `A/B` matching the real `U(1)` wave energy balance), 2 `HoldKind::Latent`
//!   photons (`g²_count(0) ≈ 0.500`, Fock `n = 2`), and the classical independent-detector control
//!   (`g²(0) ≈ 1.000`), all via `Fabric::step_regime`.
//! - **10B (`SingleClickInterference`):** Two-path `U(1)` interferometer (`Δφ = 0` constructive vs
//!   `Δφ = π` destructive) showing single indivisible `LatentResolved` clicks build up interference
//!   fringes (`V > 0.15`) on 3 independent seeds.
//! - **10C (`AtomPhotoelectric`):** Real Hydrogen atom (`p⁺ + e⁻`, `B = 1, Z = 1, N = 0, L = 1`)
//!   absorbing a single `HoldKind::Latent` `U(1)` quantum (`T = 110, 44, 30, 22`, unit `hold_val = 1`):
//!   exact zero clicks below work function `ω_q < W` even at `4×` wave amplitude (`16×` intensity),
//!   and above threshold (`ω_q > W`) a single indivisible `S³_e` excitation with `ΔKE_e ∝ (ω_q - W)`
//!   (`R² > 0.85`) conserving `(B, Z, N, L)`.

use relog_dc::{HoldKind, MarkId, RegimeSpec, StepEvent};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_QUANTUM, AXIS_V4,
    PhiAlgebra, PhiState, Q_R, Q_SCALE, inject_triangle_loop_j, kick_triangle_loop,
    layer_kinetic_energy_fabric, project_s3, vertex_div_e,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;
use crate::experiments::exp_10_isospin_weak::IsospinWeakParams;

/// Deterministic splitmix64 hash for pre-existing detector readiness margins `q_debt` at rest.
#[inline]
fn sm64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Configuration for Experiment 10A (`50/50` beam splitter antibunching `g²(0)`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeamSplitterG2Config {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub em_c2_q: i32,
    pub kick_e: i64,
    pub evolve_ticks: usize,
    pub trials: usize,
}

impl BeamSplitterG2Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(4_000..=32_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if self.trials < 20 || self.evolve_ticks < 20 {
            return Err("trials and evolve_ticks must be >= 20".into());
        }
        self.graph.validate()
    }
}

/// Quantitative report for Experiment 10A (`1` photon vs `2` photons vs classical continuous wave).
#[derive(Clone, Debug)]
pub struct BeamSplitterG2Report {
    pub max_div_err: i64,
    pub wave_frac_a: f64,
    pub one_hits_a: usize,
    pub one_hits_b: usize,
    pub one_hits_both: usize,
    pub g2_one_photon: f64,
    pub two_hits_both: usize,
    pub g2_two_photons_count: f64,
    pub cls_hits_a: usize,
    pub cls_hits_b: usize,
    pub cls_hits_both: usize,
    pub g2_classical: f64,
}

/// Configuration for Experiment 10B (two-path `U(1)` single-click interferometer).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SingleClickInterferenceConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub em_c2_q: i32,
    pub kick_e: i64,
    pub evolve_ticks: usize,
    pub trials: usize,
}

impl SingleClickInterferenceConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(4_000..=32_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if self.trials < 20 || self.evolve_ticks < 20 {
            return Err("trials and evolve_ticks must be >= 20".into());
        }
        self.graph.validate()
    }
}

/// Quantitative report for Experiment 10B (single-click constructive `Δφ = 0` vs destructive `Δφ = π`).
#[derive(Clone, Debug)]
pub struct SingleClickInterferenceReport {
    pub max_div_err: i64,
    pub wave_visibility: f64,
    pub clicks_mid_0: usize,
    pub clicks_side_0: usize,
    pub clicks_mid_pi: usize,
    pub clicks_side_pi: usize,
    pub max_clicks_per_trial: usize,
    pub click_visibility: f64,
}

/// Configuration for Experiment 10C (real Hydrogen atom photoelectric threshold `K = ħω - W`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtomPhotoelectricConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub matter: IsospinWeakParams,
    pub em_c2_q: i32,
    pub kick_e: i64,
    pub work_fn: i64,
    pub kick_scale: i64,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl AtomPhotoelectricConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(6_000..=32_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.matter.validate()
    }
}

/// Quantitative report for Experiment 10C (real `H` atom frequency-driven photoelectric threshold).
#[derive(Clone, Debug)]
pub struct AtomPhotoelectricReport {
    pub red_measured_omega_q: i64,
    pub sub_threshold_clicks_4x_wave: usize,
    pub sub_threshold_dke: i64,
    pub drive_omegas: [f64; 3],
    pub measured_omega_q: [i64; 3],
    pub delta_ke_e: [i64; 3],
    pub linear_r2: f64,
    pub clicks_per_color: [usize; 3],
    pub final_bznl: (i64, i64, i64, i64),
    pub max_div_err: i64,
}

fn nearest_trace(space: &PhiSpace, pos: &[[f64; 3]], target: [f64; 3]) -> MarkId {
    (0..space.len())
        .filter(|&u| space.is_trace(u))
        .min_by(|&a, &b| {
            let da = (pos[a][0] - target[0]).powi(2)
                + (pos[a][1] - target[1]).powi(2)
                + (pos[a][2] - target[2]).powi(2);
            let db = (pos[b][0] - target[0]).powi(2)
                + (pos[b][1] - target[1]).powi(2)
                + (pos[b][2] - target[2]).powi(2);
            da.total_cmp(&db)
        })
        .unwrap_or(0)
}

fn vertex_flux_shifted(space: &PhiSpace, u: MarkId, shift: u32) -> i64 {
    let mut f = 0i128;
    for &hid in &space.fabric.incident[u] {
        let h = &space.fabric.holds[hid];
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let e = (h.val - h.prev_val) as i128;
            f += e * e;
        }
    }
    ((f >> shift).min(i64::MAX as i128)) as i64
}

type WeightedTri = ([MarkId; 3], f64);
type CoilDrive<'a> = (&'a [WeightedTri], i64);

/// Build a symmetric 1-hop divergence-free magnetic dipole coil centered on `u` aligned with
/// `normal_dir`: all incident triangles `(u, a, b)` well-aligned with `±normal_dir`, oriented with
/// `dot(n, normal_dir) > 0` and weighted by `|cos θ|` so two coils on different amorphous mesh
/// vertices have matched magnetic dipole moment along `normal_dir` with minimal transverse leakage.
/// Every triangle loop has `div A == 0` to `0` bits, so any linear combination preserves `div E == 0`.
fn centered_dipole_coil(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    u: MarkId,
    normal_dir: [f64; 3],
) -> Vec<WeightedTri> {
    let collect = |min_cos: f64| -> Vec<WeightedTri> {
        let mut tris = Vec::new();
        for &hid in &space.fabric.incident[u] {
            let h = &space.fabric.holds[hid];
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 3 {
                continue;
            }
            let others: Vec<MarkId> = h.members.iter().copied().filter(|&m| m != u).collect();
            if others.len() != 2 {
                continue;
            }
            let (a, b) = (others[0], others[1]);
            let (pu, pa, pb) = (pos[u], pos[a], pos[b]);
            let e1 = [pa[0] - pu[0], pa[1] - pu[1], pa[2] - pu[2]];
            let e2 = [pb[0] - pu[0], pb[1] - pu[1], pb[2] - pu[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
            let cos_a = (n[0] * normal_dir[0] + n[1] * normal_dir[1] + n[2] * normal_dir[2]) / norm;
            if cos_a.abs() > min_cos {
                let tri = if cos_a >= 0.0 { [u, a, b] } else { [u, b, a] };
                tris.push((tri, cos_a.abs()));
            }
        }
        tris
    };
    let mut tris = collect(0.55);
    if tris.is_empty() {
        tris = collect(0.25);
    }
    assert!(!tris.is_empty(), "source trace must have incident triangles for dipole coil");
    let w_sum: f64 = tris.iter().map(|&(_, w)| w).sum::<f64>().max(1e-9);
    for (_, w) in &mut tris {
        *w /= w_sum;
    }
    tris
}

/// Build a smooth divergence-free transverse magnetic dipole wave packet centered at `center`
/// with radius `rad` and magnetic moment along `normal_dir`: every active 3-ary triangle whose
/// centroid lies within `rad` of `center` is oriented with `dot(n, normal_dir) > 0` and weighted by
/// smooth envelope `(1 - r / rad) * |cos θ|`, normalized to unit total weight.
/// Because every triangle loop has `div A == 0` to `0` bits, the wave packet has `λ ~ 2 * rad`
/// (cleanly above amorphous mesh spacing) and conserves `div E == 0` to `0` bits everywhere.
fn smooth_dipole_coil(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    center: [f64; 3],
    rad: f64,
    normal_dir: [f64; 3],
) -> Vec<WeightedTri> {
    let mut tris = Vec::new();
    for h in &space.fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 3 {
            continue;
        }
        let [a, b, c] = [h.members[0], h.members[1], h.members[2]];
        let (pa, pb, pc) = (pos[a], pos[b], pos[c]);
        let cx = (pa[0] + pb[0] + pc[0]) / 3.0 - center[0];
        let cy = (pa[1] + pb[1] + pc[1]) / 3.0 - center[1];
        let cz = (pa[2] + pb[2] + pc[2]) / 3.0 - center[2];
        let r = (cx * cx + cy * cy + cz * cz).sqrt();
        if r >= rad {
            continue;
        }
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let cos_a = (n[0] * normal_dir[0] + n[1] * normal_dir[1] + n[2] * normal_dir[2]) / norm;
        if cos_a.abs() > 0.35 {
            let env = 1.0 - r / rad;
            let tri = if cos_a >= 0.0 { [a, b, c] } else { [a, c, b] };
            tris.push((tri, env * cos_a.abs()));
        }
    }
    assert!(!tris.is_empty(), "smooth dipole coil must cover at least one triangle");
    let w_sum: f64 = tris.iter().map(|&(_, w)| w).sum::<f64>().max(1e-9);
    for (_, w) in &mut tris {
        *w /= w_sum;
    }
    tris
}

fn kick_coil(fabric: &mut relog_dc::Fabric<PhiState>, coil: &[WeightedTri], kick: i64) {
    if kick == 0 {
        return;
    }
    for &(tri, w) in coil {
        let val = ((kick as f64) * w).round() as i64;
        if val != 0 {
            kick_triangle_loop(fabric, tri, val);
        }
    }
}

fn inject_coil_j(fabric: &mut relog_dc::Fabric<PhiState>, coil: &[WeightedTri], j: i64) {
    if j == 0 {
        return;
    }
    let scale = coil.len() as f64;
    for &(tri, w) in coil {
        let val = ((j as f64) * w * scale).round() as i64;
        if val != 0 {
            inject_triangle_loop_j(fabric, tri, val);
        }
    }
}

fn measure_wave_flux_totals(
    base: &PhiSpace,
    drives: &[CoilDrive<'_>],
    em_c2_q: i32,
    ticks: usize,
    det_nodes: &[MarkId],
    flux_shift: u32,
) -> (Vec<i64>, i64) {
    let mut s = base.clone();
    let traces: Vec<MarkId> = (0..s.len()).filter(|&u| s.is_trace(u)).collect();
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 100,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces);
    for &(coil, kick) in drives {
        kick_coil(&mut s.fabric, coil, kick);
    }
    let div0 = vertex_div_e(&s.fabric);
    let alg = PhiAlgebra::default().with_em(em_c2_q, 0, 0);
    let mut totals = vec![0i64; det_nodes.len()];
    let mut max_div_err = 0i64;
    let mut gpu = GpuBatch::new();
    for _ in 0..ticks {
        gpu.step_n_resident(&mut s.fabric, reg, &alg, 1);
        for (i, &u) in det_nodes.iter().enumerate() {
            totals[i] = totals[i].saturating_add(vertex_flux_shifted(&s, u, flux_shift));
        }
    }
    let div1 = vertex_div_e(&s.fabric);
    for (&a, &b) in div0.iter().zip(div1.iter()) {
        max_div_err = max_div_err.max((a - b).abs());
    }
    (totals, max_div_err)
}

/// Run Experiment 10A: `50/50` beam splitter antibunching `g²(0)` strictly via `Fabric::step_regime`
/// + `HoldKind::Latent` (`1` photon vs `2` photons vs classical continuous wave).
pub fn run_beam_splitter_g2(cfg: &BeamSplitterG2Config) -> BeamSplitterG2Report {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let src = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let src_coil = centered_dipole_coil(&base, &pos, src, [0.0, 0.0, 1.0]);
    let sp = pos[src];

    // Two opposite detector hemispheres centered on `src` (`dx >= +2.8` vs `dx <= -2.8`)
    let mut det_a = Vec::new();
    let mut det_b = Vec::new();
    for &u in &traces {
        let dx = pos[u][0] - sp[0];
        let dy = pos[u][1] - sp[1];
        let dz = pos[u][2] - sp[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if (3.0..=5.8).contains(&r) && dy.abs() <= 4.0 && dz.abs() <= 4.0 {
            if dx >= 2.8 {
                det_a.push(u);
            } else if dx <= -2.8 {
                det_b.push(u);
            }
        }
    }
    let mut det_all = det_a.clone();
    det_all.extend_from_slice(&det_b);
    let mut det_side = vec![0i8; base.len()];
    for &u in &det_a {
        det_side[u] = 1;
    }
    for &u in &det_b {
        det_side[u] = -1;
    }

    let flux_shift = 16u32;
    let (wave_totals, max_div_err) = measure_wave_flux_totals(
        &base,
        &[(&src_coil, cfg.kick_e)],
        cfg.em_c2_q,
        cfg.evolve_ticks,
        &det_all,
        flux_shift,
    );
    let na = det_a.len();
    let sum_a: i128 = wave_totals[..na].iter().map(|&x| x as i128).sum();
    let sum_b: i128 = wave_totals[na..].iter().map(|&x| x as i128).sum();
    let total_flux = (sum_a + sum_b).max(1);
    let wave_frac_a = sum_a as f64 / total_flux as f64;

    // Born-rule single-quantum readiness scale `Θ` calibrated to total wave flux crossing detectors
    let th_quantum = ((total_flux / 4).max(10)) as i64;
    let th_classical = ((total_flux / 2).max(10)) as i64;

    // Reuse a single `PhiSpace` + GPU session across trials: `reg_phys` runs bit-exact `U(1)`
    // on GPU with `O(|det|)` subset readback while `reg` evaluates `HoldKind::Latent` natively.
    let mut sim = base.clone();
    let reg_phys = sim.fabric.add_regime(
        RegimeSpec {
            tag: 101,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    sim.fabric.bind_scope(reg_phys, traces.clone());
    let reg = sim.fabric.add_regime(
        RegimeSpec {
            tag: 106,
            active_axes: vec![AXIS_QUANTUM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let mut gpu = GpuBatch::new();

    let mut run_trial = |mode: u8, tr: usize| -> (usize, usize) {
        // Deactivate any leftover latent holds from the previous trial (via `incident[reg]`, O(k)).
        let stale: Vec<usize> = sim.fabric.incident[reg]
            .iter()
            .copied()
            .filter(|&eid| sim.fabric.holds[eid].active && sim.fabric.holds[eid].kind == HoldKind::Latent)
            .collect();
        for hid in stale {
            sim.fabric.deactivate_hold(hid);
        }
        // Reset U(1) hold state on cached 2-ary links only (zero scan of dead latent holds!).
        for h in &mut sim.fabric.holds {
            if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                h.val = 0;
                h.prev_val = 0;
            }
        }
        let th = if mode == 0 { th_classical } else { th_quantum };
        let salt = (mode as u64 + 1) * 1_000_003;
        for &u in &det_all {
            let h = sm64((cfg.seed as u64) * salt + (tr as u64) * 9_973 + u as u64);
            let debt = 1 + ((h as i64).abs() % th);
            sim.fabric.marks[u].state.q_debt = debt;
            sim.fabric.marks[u].prev.q_debt = debt;
            sim.fabric.marks[u].state.q_clicks = 0;
            sim.fabric.marks[u].prev.q_clicks = 0;
        }
        match mode {
            1 => {
                sim.fabric.add_latent_hold(reg, det_all.clone(), 1_000);
            }
            2 => {
                sim.fabric.add_latent_hold(reg, det_all.clone(), 1_000);
                sim.fabric.add_latent_hold(reg, det_all.clone(), 1_000);
            }
            _ => {
                for &u in &det_all {
                    sim.fabric.add_latent_hold(reg, vec![u], 1_000);
                }
            }
        }
        kick_coil(&mut sim.fabric, &src_coil, cfg.kick_e);
        gpu.invalidate_state();
        let alg = PhiAlgebra::default()
            .with_em(cfg.em_c2_q, 0, 0)
            .with_quantum(flux_shift, th, 0, 0);

        let mut ca = 0usize;
        let mut cb = 0usize;
        for _ in 0..cfg.evolve_ticks {
            gpu.step_n_resident_watch(&mut sim.fabric, reg_phys, &alg, 1, &det_all);
            let rep = sim.fabric.step_regime(reg, &alg);
            for ev in rep.events {
                if let StepEvent::LatentResolved { winner, .. } = ev {
                    match det_side[winner] {
                        1 => ca += 1,
                        -1 => cb += 1,
                        _ => {}
                    }
                }
            }
            if mode > 0 && sim.fabric.active_latent_hold_count(reg) == 0 {
                break;
            }
        }
        (ca, cb)
    };

    // 1. Single photon (`1` shared `HoldKind::Latent`)
    let (mut one_a, mut one_b, mut one_ab) = (0usize, 0usize, 0usize);
    for tr in 0..cfg.trials {
        let (a, b) = run_trial(1, tr);
        if a > 0 {
            one_a += 1;
        }
        if b > 0 {
            one_b += 1;
        }
        if a > 0 && b > 0 {
            one_ab += 1;
        }
    }
    let g2_one_photon = if one_a > 0 && one_b > 0 {
        (one_ab as f64 * cfg.trials as f64) / (one_a as f64 * one_b as f64)
    } else {
        0.0
    };

    // 2. Two independent photons (`2` shared `HoldKind::Latent` holds -> exact Fock `n = 2`)
    let (mut two_ab, mut sum_na, mut sum_nb, mut sum_nanb) = (0usize, 0usize, 0usize, 0usize);
    for tr in 0..cfg.trials {
        // Two independent single-photon waves / readiness channels OR two shared holds on the same
        // `2`-photon wave: use two independent readiness runs? No, directly 2 latent holds in one
        // `step_regime` run!
        let (a, b) = run_trial(2, tr);
        sum_na += a;
        sum_nb += b;
        sum_nanb += a * b;
        if a > 0 && b > 0 {
            two_ab += 1;
        }
    }
    let g2_two_photons_count = if sum_na > 0 && sum_nb > 0 {
        (sum_nanb as f64 * cfg.trials as f64) / (sum_na as f64 * sum_nb as f64)
    } else {
        0.0
    };

    // 3. Classical continuous control (independent local detectors, no shared indivisibility)
    let (mut cls_a, mut cls_b, mut cls_ab) = (0usize, 0usize, 0usize);
    for tr in 0..cfg.trials {
        let (a, b) = run_trial(0, tr);
        if a > 0 {
            cls_a += 1;
        }
        if b > 0 {
            cls_b += 1;
        }
        if a > 0 && b > 0 {
            cls_ab += 1;
        }
    }
    let g2_classical = if cls_a > 0 && cls_b > 0 {
        (cls_ab as f64 * cfg.trials as f64) / (cls_a as f64 * cls_b as f64)
    } else {
        0.0
    };

    BeamSplitterG2Report {
        max_div_err,
        wave_frac_a,
        one_hits_a: one_a,
        one_hits_b: one_b,
        one_hits_both: one_ab,
        g2_one_photon,
        two_hits_both: two_ab,
        g2_two_photons_count,
        cls_hits_a: cls_a,
        cls_hits_b: cls_b,
        cls_hits_both: cls_ab,
        g2_classical,
    }
}

/// Run Experiment 10B: Two-path `U(1)` interferometer single-click interference (`Δφ = 0` vs `Δφ = π`)
/// strictly via `Fabric::step_regime` + `HoldKind::Latent`.
pub fn run_single_click_interference(
    cfg: &SingleClickInterferenceConfig,
) -> SingleClickInterferenceReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let s1 = nearest_trace(&base, &pos, [0.0, 1.8, 0.0]);
    let s2 = nearest_trace(&base, &pos, [0.0, -1.8, 0.0]);
    // Smooth divergence-free transverse dipole wave packets (`rad = 1.5` hops -> `λ ~ 3–4` hops,
    // cleanly above amorphous mesh spacing) at `s1` and `s2` with magnetic moment `+y` so `E ∝ m × r`
    // points identically along `-z` at the `y = 0` midplane (constructive at `Δφ = 0`, destructive at `Δφ = π`).
    let s1_coil = smooth_dipole_coil(&base, &pos, [0.0, 1.8, 0.0], 1.5, [0.0, 1.0, 0.0]);
    let s2_coil = smooth_dipole_coil(&base, &pos, [0.0, -1.8, 0.0], 1.5, [0.0, 1.0, 0.0]);
    let _ = (s1, s2);

    let mut d_mid = Vec::new();
    let mut d_side = Vec::new();
    for &u in &traces {
        let p = pos[u];
        if (3.0..=5.0).contains(&p[0]) && p[2].abs() <= 2.0 {
            if p[1].abs() <= 0.9 {
                d_mid.push(u);
            } else if (1.8..=3.8).contains(&p[1].abs()) {
                d_side.push(u);
            }
        }
    }
    let mut det_all = d_mid.clone();
    det_all.extend_from_slice(&d_side);
    let n_mid = d_mid.len();
    let mut det_zone = vec![0i8; base.len()];
    for &u in &d_mid {
        det_zone[u] = 1;
    }
    for &u in &d_side {
        det_zone[u] = 2;
    }

    let flux_shift = 16u32;
    let drives_0 = [(&s1_coil[..], cfg.kick_e), (&s2_coil[..], cfg.kick_e)];
    let drives_pi = [(&s1_coil[..], cfg.kick_e), (&s2_coil[..], -cfg.kick_e)];
    let (tot_0, div_err_0) = measure_wave_flux_totals(
        &base,
        &drives_0,
        cfg.em_c2_q,
        cfg.evolve_ticks,
        &det_all,
        flux_shift,
    );
    let (tot_pi, div_err_pi) = measure_wave_flux_totals(
        &base,
        &drives_pi,
        cfg.em_c2_q,
        cfg.evolve_ticks,
        &det_all,
        flux_shift,
    );
    let wm0: i128 = tot_0[..n_mid].iter().map(|&x| x as i128).sum();
    let ws0: i128 = tot_0[n_mid..].iter().map(|&x| x as i128).sum();
    let wmp: i128 = tot_pi[..n_mid].iter().map(|&x| x as i128).sum();
    let wsp: i128 = tot_pi[n_mid..].iter().map(|&x| x as i128).sum();
    let fw0 = wm0 as f64 / (wm0 + ws0).max(1) as f64;
    let fwp = wmp as f64 / (wmp + wsp).max(1) as f64;
    let wave_visibility = (fw0 - fwp) / (fw0 + fwp).max(1e-9);

    let th = (((wm0 + ws0) / 3).max(10)) as i64;
    let alg = PhiAlgebra::default()
        .with_em(cfg.em_c2_q, 0, 0)
        .with_quantum(flux_shift, th, 0, 0);

    let mut sim = base.clone();
    let reg_phys = sim.fabric.add_regime(
        RegimeSpec {
            tag: 102,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    sim.fabric.bind_scope(reg_phys, traces.clone());
    let reg = sim.fabric.add_regime(
        RegimeSpec {
            tag: 107,
            active_axes: vec![AXIS_QUANTUM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let mut gpu = GpuBatch::new();

    let mut max_clicks_per_trial = 0usize;
    let mut run_phase = |drives: &[CoilDrive<'_>]| -> (usize, usize) {
        let (mut mid, mut side) = (0usize, 0usize);
        for tr in 0..cfg.trials {
            let stale: Vec<usize> = sim.fabric.incident[reg]
                .iter()
                .copied()
                .filter(|&eid| sim.fabric.holds[eid].active && sim.fabric.holds[eid].kind == HoldKind::Latent)
                .collect();
            for hid in stale {
                sim.fabric.deactivate_hold(hid);
            }
            for h in &mut sim.fabric.holds {
                if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                    h.val = 0;
                    h.prev_val = 0;
                }
            }
            for &u in &det_all {
                let h = sm64((cfg.seed as u64) * 2_000_003 + (tr as u64) * 7_919 + u as u64);
                let debt = 1 + ((h as i64).abs() % th);
                sim.fabric.marks[u].state.q_debt = debt;
                sim.fabric.marks[u].prev.q_debt = debt;
                sim.fabric.marks[u].state.q_clicks = 0;
                sim.fabric.marks[u].prev.q_clicks = 0;
            }
            sim.fabric.add_latent_hold(reg, det_all.clone(), 1_000);
            for &(coil, kick) in drives {
                kick_coil(&mut sim.fabric, coil, kick);
            }
            gpu.invalidate_state();
            let mut clicks = 0usize;
            for _ in 0..cfg.evolve_ticks {
                gpu.step_n_resident_watch(&mut sim.fabric, reg_phys, &alg, 1, &det_all);
                let rep = sim.fabric.step_regime(reg, &alg);
                for ev in rep.events {
                    if let StepEvent::LatentResolved { winner, .. } = ev {
                        clicks += 1;
                        if det_zone[winner] == 1 {
                            mid += 1;
                        } else if det_zone[winner] == 2 {
                            side += 1;
                        }
                    }
                }
                if sim.fabric.active_latent_hold_count(reg) == 0 {
                    break;
                }
            }
            max_clicks_per_trial = max_clicks_per_trial.max(clicks);
        }
        (mid, side)
    };

    let (clicks_mid_0, clicks_side_0) = run_phase(&drives_0);
    let (clicks_mid_pi, clicks_side_pi) = run_phase(&drives_pi);
    let fc0 = clicks_mid_0 as f64 / (clicks_mid_0 + clicks_side_0).max(1) as f64;
    let fcp = clicks_mid_pi as f64 / (clicks_mid_pi + clicks_side_pi).max(1) as f64;
    let click_visibility = (fc0 - fcp) / (fc0 + fcp).max(1e-9);

    SingleClickInterferenceReport {
        max_div_err: div_err_0.max(div_err_pi),
        wave_visibility,
        clicks_mid_0,
        clicks_side_0,
        clicks_mid_pi,
        clicks_side_pi,
        max_clicks_per_trial,
        click_visibility,
    }
}

fn hedgehog_atom(p: [f64; 3], c: [f64; 3], rad: f64, flip_axis: u8) -> [i32; 4] {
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
    let (nx, mut ny, mut nz) = (dx / r, dy / r, dz / r);
    if flip_axis == 1 {
        ny = -ny;
        nz = -nz;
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

fn linear_r2(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx <= 1e-12 || syy <= 1e-12 {
        0.0
    } else {
        (sxy * sxy) / (sxx * syy)
    }
}

/// Run Experiment 10C: real Hydrogen atom (`p⁺ + e⁻`, `B=1, Z=1, N=0, L=1`) driven by live
/// monochromatic `U(1)` Maxwell waves at 4 real drive frequencies (`T = 44` red at `4×` amplitude
/// vs `T = 22, 14, 10` green/blue/violet at `1×` amplitude) with IDENTICAL unit `hold_val = 1`
/// (zero manual `ħω` passed into `HoldKind::Latent`!). Local frequency `ω_q = 4096 · ⟨|ΔF|⟩ / ⟨F⟩`
/// is extracted purely from `relog-dc` hold retention at the atom.
pub fn run_atom_photoelectric(cfg: &AtomPhotoelectricConfig) -> AtomPhotoelectricReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    // Seed a real Hydrogen atom `¹H = p⁺ + e⁻` centered at the origin and relax cleanly via GPU/CPU.
    for &u in &traces {
        let qp = hedgehog_atom(pos[u], [0.0, 0.0, 0.0], 2.9, 0);
        let qe = hedgehog_atom(pos[u], [0.0, 0.0, 0.0], 3.3, 1);
        let wp = ((Q_R - qp[0]) as f64 / (2.0 * Q_R as f64)).max(0.0);
        let mut st = PhiState::with_pair(qp, qe, false);
        st.iso = if wp > 0.002 { Q_R } else { 0 };
        base.fabric.marks[u].state = st;
        base.fabric.marks[u].prev = st;
    }

    // Relax `¹H` atom into its genuine electrostatically bound ground state using the exact same
    // `em_c2_q` and `em_damp_q` as `run_color`, so switching from relaxation to evolution creates
    // zero electrostatic shockwave inside the atom.
    let flux_shift = 4u32;
    let em_damp_q = 96i32;
    let mut mp = cfg.matter;
    mp.iso_bias_q = 0;
    mp.weak_g_q = 0;
    mp.matter.nuclear.keep_bulk_q = 3650;
    mp.matter.e_keep_bulk_q = 3650;
    let rel_alg = mp.to_algebra().with_em(cfg.em_c2_q, em_damp_q, 0);
    let reg_rel = base.fabric.add_regime(
        RegimeSpec {
            tag: 103,
            active_axes: vec![
                AXIS_E2,
                AXIS_ELECTRON,
                AXIS_E4,
                AXIS_V4,
                AXIS_EM,
                AXIS_ISOSPIN,
                AXIS_DAMP,
            ],
            ..Default::default()
        },
        PhiState::rest(),
    );
    base.fabric.bind_scope(reg_rel, traces.clone());
    let mut batch = GpuBatch::new();
    batch.step_n_resident(&mut base.fabric, reg_rel, &rel_alg, cfg.relax_ticks * 6);

    // Zero initial velocities AND any transient `A_e` radiation from ground-state relaxation
    // so the relaxed `¹H` atom starts with a clean electrostatic `φ` and `A_e = 0`.
    for &u in &traces {
        base.fabric.marks[u].prev = base.fabric.marks[u].state;
    }
    for h in &mut base.fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            h.val = 0;
            h.prev_val = 0;
        }
    }

    // Electron core traces (`q0_e < 0`, `r <= 3` hops around origin) act as the real atomic
    // absorption candidates, cleanly separated from the `AXIS_EM` loop emitter at `x = -7.0`.
    let atom_e_traces: Vec<MarkId> = traces
        .iter()
        .copied()
        .filter(|&u| base.fabric.marks[u].state.qe[0] < 0)
        .collect();
    let src = nearest_trace(&base, &pos, [-7.0, 0.0, 0.0]);
    let src_coil = centered_dipole_coil(&base, &pos, src, [0.0, 1.0, 0.0]);

    // Smoothly ramped divergence-free closed-loop Maxwell dipole coil source
    // `J_src(t) = ramp(t) * amp * sin(2π t / T)` (`div J == 0`, exact discrete Gauss `div E == 0`
    // EVERYWHERE including at the emitter!).
    let dipole_j = |t: usize, period: f64, amp: i64| -> i64 {
        let ramp = if t < 24 {
            0.5 * (1.0 - (std::f64::consts::PI * (t as f64) / 24.0).cos())
        } else {
            1.0
        };
        (ramp * (amp as f64) * (2.0 * std::f64::consts::PI * (t as f64) / period).sin()).round()
            as i64
    };
    let inject_j = |sp: &mut PhiSpace, j: i64| {
        inject_coil_j(&mut sp.fabric, &src_coil, j);
    };

    // Calibrate detector readiness scale once on a weak green reference wave (`T = 44`).
    let mut ref_s = base.clone();
    let ref_reg = ref_s.fabric.add_regime(
        RegimeSpec {
            tag: 105,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    ref_s.fabric.bind_scope(ref_reg, traces.clone());
    let ref_alg = PhiAlgebra::default().with_em(cfg.em_c2_q, em_damp_q, 0);
    let mut ref_totals = vec![0i64; atom_e_traces.len()];
    let div0 = vertex_div_e(&ref_s.fabric);
    let mut ref_gpu = GpuBatch::new();
    for t in 0..cfg.evolve_ticks {
        inject_j(&mut ref_s, dipole_j(t, 44.0, cfg.kick_e));
        ref_gpu.step_n(&mut ref_s.fabric, ref_reg, &ref_alg, 1);
        if t >= 85 {
            for (i, &u) in atom_e_traces.iter().enumerate() {
                ref_totals[i] = ref_totals[i].saturating_add(vertex_flux_shifted(&ref_s, u, flux_shift));
            }
        }
    }
    // Verify 0-bit discrete Gauss conservation `div E == 0` on the source-free incoming reference wave.
    let div1 = vertex_div_e(&ref_s.fabric);
    let mut max_div_err = 0i64;
    for (&a, &b) in div0.iter().zip(div1.iter()) {
        max_div_err = max_div_err.max((a - b).abs());
    }
    let max_node_flux = ref_totals.iter().copied().max().unwrap_or(100).max(100);
    let debt_th = (max_node_flux / 4).max(10);

    struct PhotoCaseOut {
        clicks: usize,
        omega_q: i64,
        ke_trace: Vec<i64>,
        click_tick: Option<usize>,
        bznl: (i64, i64, i64, i64),
    }

    // Drive a REAL monochromatic `U(1)` wave at period `period_ticks` and amplitude `kick_e * amp_mult`.
    // When `attach_quantum == true`, attach ONE unit `HoldKind::Latent` with IDENTICAL `hold_val = 1`
    // for EVERY color (zero manual `ħω`!).
    let run_color = |period_ticks: f64, amp_mult: i64, attach_quantum: bool| -> PhotoCaseOut {
        let mut s = base.clone();
        for &u in &atom_e_traces {
            let h = sm64((cfg.seed as u64) * 5_000_011 + u as u64);
            let debt = 1 + ((h as i64).abs() % debt_th);
            s.fabric.marks[u].state.q_debt = debt;
            s.fabric.marks[u].prev.q_debt = debt;
        }
        let reg_phys = s.fabric.add_regime(
            RegimeSpec {
                tag: 104,
                active_axes: vec![
                    AXIS_E2,
                    AXIS_ELECTRON,
                    AXIS_E4,
                    AXIS_V4,
                    AXIS_EM,
                    AXIS_ISOSPIN,
                    AXIS_DAMP,
                ],
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric.bind_scope(reg_phys, traces.clone());
        let reg = s.fabric.add_regime(
            RegimeSpec {
                tag: 108,
                active_axes: vec![AXIS_ELECTRON, AXIS_QUANTUM],
                ..Default::default()
            },
            PhiState::rest(),
        );
        if attach_quantum {
            // Identical unit quantum payload `1` regardless of wave frequency!
            s.fabric.add_latent_hold(reg, atom_e_traces.clone(), 1);
        }
        let mut alg = cfg.matter.to_algebra();
        alg.iso_bias_q = 0;
        alg.weak_g_q = 0;
        alg.keep_bulk_q = Q_SCALE;
        alg.e_keep_bulk_q = Q_SCALE;
        alg = alg
            .with_em(cfg.em_c2_q, em_damp_q, 0)
            .with_quantum(flux_shift, debt_th * 8, cfg.work_fn, cfg.kick_scale)
            .with_quantum_windows(85, 125);

        let mut clicks = 0usize;
        let mut click_tick = None;
        let mut resolved_omega_q = 0i64;
        let mut ke_trace = Vec::with_capacity(cfg.evolve_ticks);
        let mut color_gpu = GpuBatch::new();
        for t in 0..cfg.evolve_ticks {
            inject_j(&mut s, dipole_j(t, period_ticks, cfg.kick_e * amp_mult));
            color_gpu.step_n(&mut s.fabric, reg_phys, &alg, 1);
            if attach_quantum {
                let rep = s.fabric.step_regime(reg, &alg);
                for ev in rep.events {
                    if let StepEvent::LatentResolved { value, .. } = ev {
                        clicks += 1;
                        click_tick = Some(t);
                        resolved_omega_q = value;
                    }
                }
            }
            let ke_e = layer_kinetic_energy_fabric(&s.fabric, true);
            ke_trace.push(ke_e);
        }
        if clicks == 0 {
            // Report mean measured `ω_q = isqrt(4096² · ∑(ΔE)² / ∑E²)` on the atom traces.
            let mut sum_w = 0u128;
            let mut cnt = 0u128;
            for &u in &atom_e_traces {
                let st = &s.fabric.marks[u].state;
                if st.q_sum_f > 0 {
                    let ratio_q24 = ((st.q_sum_df as u128) << 24) / (st.q_sum_f as u128);
                    sum_w += ratio_q24.isqrt();
                    cnt += 1;
                }
            }
            if let Some(avg) = sum_w.checked_div(cnt) {
                resolved_omega_q = avg as i64;
            }
        }
        // Evolve 20 more ticks after absorption (drive off) to verify `(B=1, Z=1, N=0, L=1)`.
        color_gpu.step_n(&mut s.fabric, reg_phys, &alg, 20);
        let (b, z, n) = s.nucleon_charges_diff3(&alg);
        let l = s.lepton_charge_diff3(&alg);
        PhotoCaseOut {
            clicks,
            omega_q: resolved_omega_q,
            ke_trace,
            click_tick,
            bznl: (b, z, n, l),
        }
    };

    // 1. Sub-threshold RED wave (`T = 110`, `ω = 0.057`) at `4×` amplitude (`16×` intensity!):
    let red_base = run_color(110.0, 4, false);
    let red_q = run_color(110.0, 4, true);
    let sub_threshold_dke = red_q
        .ke_trace
        .iter()
        .zip(red_base.ke_trace.iter())
        .map(|(&a, &b)| (a - b).abs())
        .max()
        .unwrap_or(0);

    // 2. Three above-threshold real frequencies (`T = 44, 30, 22`, all at `1×` amplitude & `hold_val = 1`):
    let periods = [44.0f64, 30.0, 22.0];
    let drive_omegas = [
        2.0 * std::f64::consts::PI / periods[0],
        2.0 * std::f64::consts::PI / periods[1],
        2.0 * std::f64::consts::PI / periods[2],
    ];
    let mut measured_omega_q = [0i64; 3];
    let mut delta_ke_e = [0i64; 3];
    let mut clicks_per_color = [0usize; 3];
    let mut final_bznl = (0, 0, 0, 0);
    for (idx, &per) in periods.iter().enumerate() {
        let base_c = run_color(per, 1, false);
        let q_c = run_color(per, 1, true);
        clicks_per_color[idx] = q_c.clicks;
        measured_omega_q[idx] = q_c.omega_q;
        let t_eval = q_c.click_tick.unwrap_or(cfg.evolve_ticks - 1);
        delta_ke_e[idx] = q_c.ke_trace[t_eval] - base_c.ke_trace[t_eval];
        final_bznl = q_c.bznl;
    }

    let xs: Vec<f64> = drive_omegas.to_vec();
    let ys: Vec<f64> = delta_ke_e.iter().map(|&y| y as f64).collect();
    let r2 = linear_r2(&xs, &ys);

    AtomPhotoelectricReport {
        red_measured_omega_q: red_q.omega_q,
        sub_threshold_clicks_4x_wave: red_q.clicks,
        sub_threshold_dke,
        drive_omegas,
        measured_omega_q,
        delta_ke_e,
        linear_r2: r2,
        clicks_per_color,
        final_bznl,
        max_div_err,
    }
}
