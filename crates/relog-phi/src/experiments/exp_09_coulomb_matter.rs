//! Experiment 09A: Unified 4-Potential Coulomb (`AXIS_EM`) and Multi-Electron Matter.
//!
//! Couples heavy nuclear (`S³_p`) and light electronic (`S³_e`) Skyrmions through the unified
//! coordinate-free integer electromagnetic 4-potential `(φ, A_e)` (`AXIS_EM`) sourced by exact 4-ary
//! topological charge density `ρ_Q = (det4_p - det4_e) / 2^48` and acting back through the exact
//! variational Lorentz/Coulomb force inside `relog_dc::Fabric::step_regime`:
//!
//! - **09A-1 (`IsotropicCoulomb`):** Unified `AXIS_EM` (`em_g = 0`, `flip = 0`): isotropic
//!   3D attraction (`p⁺ + e⁻`) and repulsion (`p⁺ + p⁺`, `e⁻ + e⁻`) along both `x` and `z`,
//!   plus null control (`coul_g = 0`).
//! - **09A-2 (`CoulombH2Symmetry`):** Symmetric covalent `H₂` (`↑↓` vs `↑↑`) where `e⁻–e⁻`
//!   Coulomb repulsion prevents the singlet cloud from sliding asymmetrically onto a single proton.
//! - **09A-3 (`CoulombShellScreening`):** `He` (`1s²`), `Li` (`1s² + 2s¹` core screening), and
//!   `Li + H → Li⁺ H⁻` (`2 + 2` closed shells without `L = 4` collapse onto `Li`).

use relog_dc::{MarkId, MarkKind, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_CHARGE_L, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_V4, AXIS_VALENCE,
    FieldConfig, PhiAlgebra, PhiState, Q_R, Q_SCALE, coulomb_energy_fabric,
    electron_potential_energy_fabric, em_energy_fabric, layer_energy_components_fabric,
    potential_energy_fabric, project_s3, q_mul_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;

/// Evaluate native `relog-dc` shell closure `Fold(AXIS_VALENCE, AXIS_CHARGE_L)` around `anchor`.
pub fn inspect_valence_fold(
    space: &PhiSpace,
    anchor: MarkId,
    radius: u32,
    alg: &PhiAlgebra,
) -> (bool, i64) {
    let mut fab = space.fabric.clone();
    let reg = fab.add_regime(
        RegimeSpec {
            tag: 89,
            active_axes: vec![AXIS_VALENCE, AXIS_CHARGE_L],
            hold_limit: 1000,
            closure_window: 2,
            ..Default::default()
        },
        PhiState::rest(),
    );
    let traces: Vec<MarkId> = (0..space.len()).filter(|&u| space.is_trace(u)).collect();
    fab.bind_scope(reg, traces);
    let fold_id = fab.watch_fold(reg, anchor, Some(radius), PhiState::rest());
    for _ in 0..3 {
        fab.step_regime(reg, alg);
    }
    match &fab.marks[fold_id].kind {
        MarkKind::Folded(fv) => (fv.closed, fv.invariant),
        _ => (false, 0),
    }
}

fn default_coul_relax_keep_q() -> i32 {
    3650
}

/// Shared integer parameters for two-layer `S³_p × S³_e + AXIS_EM` matter.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoulombMatterParams {
    pub nuclear: FieldConfig,
    pub e_stiffness_q: i32,
    pub e_skyrme_q: i32,
    pub e_keep_bulk_q: i32,
    pub e_pion_m_q: i32,
    pub e_v4_q: i32,
    pub em_c2_q: i32,
    pub em_damp_q: i32,
    pub coul_damp_q: i32,
    pub coul_m2_q: i32,
    pub coul_g_q: i32,
    pub coul_f_q: i32,
    #[serde(default = "default_coul_relax_keep_q")]
    pub relax_keep_q: i32,
}

impl Default for CoulombMatterParams {
    fn default() -> Self {
        let p = crate::core::model::ModelPreset::Chemistry4Pot.params();
        Self {
            nuclear: p.baryon.to_field_config(),
            e_stiffness_q: p.electron.e_stiffness_q,
            e_skyrme_q: p.electron.e_skyrme_q,
            e_keep_bulk_q: p.electron.e_keep_bulk_q,
            e_pion_m_q: p.electron.e_pion_m_q,
            e_v4_q: p.electron.e_v4_q,
            em_c2_q: p.em.em_c2_q,
            em_damp_q: p.em.em_damp_q,
            coul_damp_q: p.em.coul_damp_q,
            coul_m2_q: p.em.coul_m2_q,
            coul_g_q: p.em.coul_g_q,
            coul_f_q: p.em.coul_f_q,
            relax_keep_q: default_coul_relax_keep_q(),
        }
    }
}

impl CoulombMatterParams {
    pub fn validate(&self) -> Result<(), String> {
        self.nuclear.validate()?;
        if self.e_stiffness_q <= 0 || self.e_skyrme_q <= 0 {
            return Err("electronic stiffness and skyrme must be > 0".into());
        }
        if !(1..=Q_SCALE).contains(&self.e_keep_bulk_q) {
            return Err(format!("e_keep_bulk_q out of range: {}", self.e_keep_bulk_q));
        }
        if self.em_c2_q < 0
            || self.em_damp_q < 0
            || self.coul_damp_q < 0
            || self.coul_m2_q < 0
            || self.coul_g_q < 0
            || self.coul_f_q < 0
        {
            return Err("EM parameters must be >= 0".into());
        }
        Ok(())
    }

    pub fn to_algebra(&self) -> PhiAlgebra {
        PhiAlgebra::from_config(self.nuclear)
            .with_electron(
                self.e_stiffness_q,
                self.e_skyrme_q,
                self.e_keep_bulk_q,
                self.e_pion_m_q,
                self.e_v4_q,
            )
            .with_em(self.em_c2_q, self.em_damp_q)
            .with_em_charge(
                self.coul_damp_q,
                self.coul_m2_q,
                self.coul_g_q,
                self.coul_f_q,
            )
    }
}

/// Configuration for Experiment 09A-1 (isotropic 3D Coulomb along `x` and `z`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicCoulombConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: CoulombMatterParams,
    pub relax_ticks: usize,
    pub dress_ticks: usize,
    pub evolve_ticks: usize,
}

impl IsotropicCoulombConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(8_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09A-1 (3D isotropic `p⁺–e⁻`, `p⁺–p⁺`, `e⁻–e⁻` + null control).
#[derive(Clone, Debug)]
pub struct IsotropicCoulombReport {
    pub d_pe_x_init: f64,
    pub d_pe_x_final: f64,
    pub d_pe_z_init: f64,
    pub d_pe_z_final: f64,
    pub d_pe_ctl_final: f64,
    pub b_pe_x: i64,
    pub l_pe_x: i64,
    pub b_pe_z: i64,
    pub l_pe_z: i64,

    pub d_pp_x_init: f64,
    pub d_pp_x_final: f64,
    pub d_pp_z_init: f64,
    pub d_pp_z_final: f64,
    pub d_pp_ctl_final: f64,
    pub b_pp_x: i64,
    pub b_pp_z: i64,

    pub d_ee_x_init: f64,
    pub d_ee_x_final: f64,
    pub d_ee_z_init: f64,
    pub d_ee_z_final: f64,
    pub d_ee_ctl_final: f64,
    pub l_ee_x: i64,
    pub l_ee_z: i64,
}

/// Configuration for Experiment 09A-2 (symmetric covalent `H₂` with `e⁻–e⁻` Coulomb repulsion).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoulombH2Config {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: CoulombMatterParams,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl CoulombH2Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(12_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09A-2 (`H₂ ↑↓` vs `H₂ ↑↑` with `AXIS_EM`).
#[derive(Clone, Debug)]
pub struct CoulombH2Report {
    pub s_b: i64,
    pub s_l: i64,
    pub s_w_left: f64,
    pub s_w_right: f64,
    pub s_sym_ratio: f64,
    pub s_w_mid: f64,
    pub s_mid_core: usize,
    pub s_h_coul: i64,

    pub t_b: i64,
    pub t_l: i64,
    pub t_w_left: f64,
    pub t_w_right: f64,
    pub t_w_mid: f64,
    pub t_mid_core: usize,
    pub t_h_coul: i64,
}

/// Configuration for Experiment 09A-3 (`He`, `Li` screening, and `Li + H → Li⁺ H⁻` with `AXIS_EM`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoulombShellsConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: CoulombMatterParams,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl CoulombShellsConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(16_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09A-3 (`He`, `Li` `1s² + 2s¹` screening, and `LiH`).
#[derive(Clone, Debug)]
pub struct CoulombShellsReport {
    pub he_s_b: i64,
    pub he_s_l: i64,
    pub he_s_re: f64,
    pub he_s_he: i64,
    pub he_s_fold: (bool, i64),

    pub he_t_b: i64,
    pub he_t_l: i64,
    pub he_t_re: f64,
    pub he_t_he: i64,
    pub he_t_fold: (bool, i64),

    pub li_b: i64,
    pub li_l: i64,
    pub li_re: f64,
    pub li_outer_w: f64,
    pub li_fold: (bool, i64),

    pub lih_s_b: i64,
    pub lih_s_l: i64,
    pub lih_s_w_h: f64,
    pub lih_s_fold_li: (bool, i64),
    pub lih_s_fold_h: (bool, i64),

    pub lih_t_b: i64,
    pub lih_t_l: i64,
    pub lih_t_w_h: f64,
    pub lih_t_fold_li: (bool, i64),
    pub lih_t_fold_h: (bool, i64),
}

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

fn layer_com_rms(space: &PhiSpace, pos: &[[f64; 3]], is_electron: bool) -> ([f64; 3], f64) {
    let mut w_sum = 0.0f64;
    let mut com = [0.0f64; 3];
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q0 = if is_electron {
            space.fabric.marks[u].state.qe[0]
        } else {
            space.fabric.marks[u].state.q[0]
        };
        let w = ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
        if w > 0.02 {
            w_sum += w;
            for k in 0..3 {
                com[k] += w * pos[u][k];
            }
        }
    }
    if w_sum <= 1e-9 {
        return ([0.0; 3], 0.0);
    }
    for c in &mut com {
        *c /= w_sum;
    }
    let mut r2 = 0.0f64;
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q0 = if is_electron {
            space.fabric.marks[u].state.qe[0]
        } else {
            space.fabric.marks[u].state.q[0]
        };
        let w = ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
        if w > 0.02 {
            let d2 = (pos[u][0] - com[0]).powi(2)
                + (pos[u][1] - com[1]).powi(2)
                + (pos[u][2] - com[2]).powi(2);
            r2 += w * d2;
        }
    }
    (com, (r2 / w_sum).sqrt())
}

fn halfspace_separation(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    is_electron: bool,
    axis: usize,
) -> f64 {
    let mut wl = 0.0f64;
    let mut wr = 0.0f64;
    let mut cl = [0.0f64; 3];
    let mut cr = [0.0f64; 3];
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let q0 = if is_electron {
            space.fabric.marks[u].state.qe[0]
        } else {
            space.fabric.marks[u].state.q[0]
        };
        let w = ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
        if w <= 0.02 {
            continue;
        }
        if pos[u][axis] < 0.0 {
            wl += w;
            for k in 0..3 {
                cl[k] += w * pos[u][k];
            }
        } else {
            wr += w;
            for k in 0..3 {
                cr[k] += w * pos[u][k];
            }
        }
    }
    if wl <= 1e-9 || wr <= 1e-9 {
        return 0.0;
    }
    for k in 0..3 {
        cl[k] /= wl;
        cr[k] /= wr;
    }
    dist3(cl, cr)
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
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

fn region_lepton_weight(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    center: [f64; 3],
    rad: f64,
) -> (usize, f64) {
    let mut core = 0usize;
    let mut wsum = 0.0f64;
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let d2 = (pos[u][0] - center[0]).powi(2)
            + (pos[u][1] - center[1]).powi(2)
            + (pos[u][2] - center[2]).powi(2);
        if d2 <= rad * rad {
            let q0 = space.fabric.marks[u].state.qe[0];
            if q0 < 0 {
                core += 1;
            }
            let w = ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
            if w > 0.01 {
                wsum += w;
            }
        }
    }
    (core, wsum)
}

fn shell_lepton_weight(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    center: [f64; 3],
    r_min: f64,
    r_max: f64,
) -> f64 {
    let mut wsum = 0.0f64;
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let r = dist3(pos[u], center);
        if r >= r_min && r <= r_max {
            let q0 = space.fabric.marks[u].state.qe[0];
            let w = ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
            if w > 0.01 {
                wsum += w;
            }
        }
    }
    wsum
}

fn electron_energy(space: &PhiSpace, alg: &PhiAlgebra) -> i64 {
    let (ke, e2e, e4e) =
        layer_energy_components_fabric(&space.fabric, alg.e_stiffness_q, alg.e_skyrme_q, true);
    let (epie, ev4e) = electron_potential_energy_fabric(&space.fabric, alg.e_pion_m_q, alg.e_v4_q);
    let _ = potential_energy_fabric(&space.fabric, alg.pion_m_q, alg.v4_q);
    ke + e2e + e4e + epie + ev4e
}

fn relax_coulomb(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    traces: &[MarkId],
    params: &CoulombMatterParams,
    nuc: &[SolitonSeed],
    el: &[SolitonSeed],
    ticks: (usize, usize, usize),
) -> PhiSpace {
    let (relax_ticks, dress_ticks, evolve_ticks) = ticks;
    let mut s = base.clone();
    for &u in traces {
        s.fabric.marks[u].state = PhiState::rest();
        s.fabric.marks[u].prev = PhiState::rest();
    }
    if !nuc.is_empty() {
        seed_layer(&mut s, pos, nuc, false);
    }
    if !el.is_empty() {
        seed_layer(&mut s, pos, el, true);
    }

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

    // Phase 1: relax Skyrme profiles cleanly with Coulomb force off (`coul_f = 0`) while `φ` warms up.
    if relax_ticks > 0 {
        let mut p_rel = *params;
        p_rel.nuclear.keep_bulk_q = params.relax_keep_q;
        p_rel.e_keep_bulk_q = params.relax_keep_q;
        p_rel.coul_f_q = 0;
        let alg_rel = p_rel.to_algebra();
        batch.step_n_resident(&mut s.fabric, reg, &alg_rel, relax_ticks);
    }

    // Phase 2: dress quasistatic `φ` to equilibrium with matter frozen (`k = 0, coul_f = 0`) so
    // `φ` starts at exact Gauss equilibrium before matter moves.
    if dress_ticks > 0 {
        let alg_dress = PhiAlgebra::from_config(FieldConfig {
            stiffness_q: 0,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            ..FieldConfig::default()
        })
        .with_electron(0, 0, Q_SCALE, 0, 0)
        .with_em(params.em_c2_q, params.em_damp_q)
        .with_em_charge(
            params.coul_damp_q,
            params.coul_m2_q,
            params.coul_g_q,
            0,
        );
        // Zero matter retention velocities before dressing.
        for &u in traces {
            s.fabric.marks[u].prev.q = s.fabric.marks[u].state.q;
            s.fabric.marks[u].prev.qe = s.fabric.marks[u].state.qe;
        }
        batch.invalidate_state();
        batch.step_n_resident(&mut s.fabric, reg, &alg_dress, dress_ticks);
    }

    // Phase 3: coupled evolution with full 4-ary variational Coulomb force ON.
    if evolve_ticks > 0 {
        let alg_ev = params.to_algebra();
        batch.step_n_resident(&mut s.fabric, reg, &alg_ev, evolve_ticks);
    }
    s
}

/// Run Experiment 09A-1: isotropic 3D Coulomb (`AXIS_EM`, `flip = 0`) along `x` and `z`.
pub fn run_isotropic_coulomb(cfg: &IsotropicCoulombConfig) -> IsotropicCoulombReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    let ev_params = cfg.params;

    let mut ctl_params = ev_params;
    ctl_params.coul_g_q = 0;
    ctl_params.coul_f_q = 0;

    // 1. p⁺ + e⁻ attraction along x and z (`flip = 0` for both -> zero magnetic dipole bias!).
    let run_pe = |axis: usize, params: &CoulombMatterParams| -> (f64, f64, i64, i64) {
        let mut cp = [0.0; 3];
        let mut ce = [0.0; 3];
        cp[axis] = -2.8;
        ce[axis] = 2.8;
        let s0 = relax_coulomb(
            &base,
            &pos,
            &traces,
            params,
            &[(cp, 3.0, 0)],
            &[(ce, 3.2, 0)],
            (cfg.relax_ticks, cfg.dress_ticks, 0),
        );
        let (p0, _) = layer_com_rms(&s0, &pos, false);
        let (e0, _) = layer_com_rms(&s0, &pos, true);
        let d_init = dist3(p0, e0);

        let sf = relax_coulomb(
            &base,
            &pos,
            &traces,
            params,
            &[(cp, 3.0, 0)],
            &[(ce, 3.2, 0)],
            (cfg.relax_ticks, cfg.dress_ticks, cfg.evolve_ticks),
        );
        let (pf, _) = layer_com_rms(&sf, &pos, false);
        let (ef, _) = layer_com_rms(&sf, &pos, true);
        let d_final = dist3(pf, ef);
        (
            d_init,
            d_final,
            sf.baryon_charge_diff3(&alg),
            sf.lepton_charge_diff3(&alg),
        )
    };

    let (d_pe_x_init, d_pe_x_final, b_pe_x, l_pe_x) = run_pe(0, &ev_params);
    let (d_pe_z_init, d_pe_z_final, b_pe_z, l_pe_z) = run_pe(2, &ev_params);
    let (_, d_pe_ctl_final, _, _) = run_pe(0, &ctl_params);

    // 2. Like-charge p⁺↑ + p⁺↓ and e⁻↑ + e⁻↓ repulsion along x and z vs `coul = 0` null control.
    //    Choose the matching opposite-spin orientation along the separation axis (`flip = 0, 2`
    //    along x and `flip = 0, 1` along z) so both axes share the identical attractive/neutral
    //    short-range Skyrme channel, proving cleanly that net repulsion is strictly `AXIS_EM`.
    let run_like = |axis: usize, is_electron: bool, params: &CoulombMatterParams| -> (f64, f64, i64) {
        let mut c1 = [0.0; 3];
        let mut c2 = [0.0; 3];
        c1[axis] = -3.4;
        c2[axis] = 3.4;
        let rad = if is_electron { 3.1 } else { 2.9 };
        let flip2 = if axis == 0 { 2u8 } else { 1u8 };
        let sols = [(c1, rad, 0u8), (c2, rad, flip2)];
        let (nuc, el): (&[SolitonSeed], &[SolitonSeed]) = if is_electron {
            (&[], &sols)
        } else {
            (&sols, &[])
        };
        let s0 = relax_coulomb(
            &base,
            &pos,
            &traces,
            params,
            nuc,
            el,
            (cfg.relax_ticks, cfg.dress_ticks, 0),
        );
        let d_init = halfspace_separation(&s0, &pos, is_electron, axis);
        let sf = relax_coulomb(
            &base,
            &pos,
            &traces,
            params,
            nuc,
            el,
            (cfg.relax_ticks, cfg.dress_ticks, cfg.evolve_ticks),
        );
        let d_final = halfspace_separation(&sf, &pos, is_electron, axis);
        let q = if is_electron {
            sf.lepton_charge_diff3(&alg)
        } else {
            sf.baryon_charge_diff3(&alg)
        };
        (d_init, d_final, q)
    };

    let (d_pp_x_init, d_pp_x_final, b_pp_x) = run_like(0, false, &ev_params);
    let (d_pp_z_init, d_pp_z_final, b_pp_z) = run_like(2, false, &ev_params);
    let (_, d_pp_ctl_final, _) = run_like(0, false, &ctl_params);
    let (d_ee_x_init, d_ee_x_final, l_ee_x) = run_like(0, true, &ev_params);
    let (d_ee_z_init, d_ee_z_final, l_ee_z) = run_like(2, true, &ev_params);
    let (_, d_ee_ctl_final, _) = run_like(0, true, &ctl_params);

    IsotropicCoulombReport {
        d_pe_x_init,
        d_pe_x_final,
        d_pe_z_init,
        d_pe_z_final,
        d_pe_ctl_final,
        b_pe_x,
        l_pe_x,
        b_pe_z,
        l_pe_z,
        d_pp_x_init,
        d_pp_x_final,
        d_pp_z_init,
        d_pp_z_final,
        d_pp_ctl_final,
        b_pp_x,
        b_pp_z,
        d_ee_x_init,
        d_ee_x_final,
        d_ee_z_init,
        d_ee_z_final,
        d_ee_ctl_final,
        l_ee_x,
        l_ee_z,
    }
}

/// Run Experiment 09A-2: symmetric covalent `H₂` (`↑↓` vs `↑↑`) with `e⁻–e⁻` Coulomb repulsion.
pub fn run_coulomb_h2(cfg: &CoulombH2Config) -> CoulombH2Report {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    let h2_params = cfg.params;
    let nuc = [([-3.8, 0.0, 0.0], 3.1, 0), ([3.8, 0.0, 0.0], 3.1, 0)];
    let s_s = relax_coulomb(
        &base,
        &pos,
        &traces,
        &h2_params,
        &nuc,
        &[([-3.8, 0.0, 0.0], 3.5, 1), ([3.8, 0.0, 0.0], 3.5, 2)],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );
    let s_t = relax_coulomb(
        &base,
        &pos,
        &traces,
        &h2_params,
        &nuc,
        &[([-3.8, 0.0, 0.0], 3.5, 1), ([3.8, 0.0, 0.0], 3.5, 1)],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    let (_, s_w_left) = region_lepton_weight(&s_s, &pos, [-3.8, 0.0, 0.0], 3.8);
    let (_, s_w_right) = region_lepton_weight(&s_s, &pos, [3.8, 0.0, 0.0], 3.8);
    let s_sym_ratio = s_w_left.min(s_w_right) / s_w_left.max(s_w_right).max(1e-9);
    let (s_mid_core, s_w_mid) = region_lepton_weight(&s_s, &pos, [0.0, 0.0, 0.0], 2.5);
    let (s_h_coul, _) = coulomb_energy_fabric(&s_s.fabric, &alg);

    let (_, t_w_left) = region_lepton_weight(&s_t, &pos, [-3.8, 0.0, 0.0], 3.8);
    let (_, t_w_right) = region_lepton_weight(&s_t, &pos, [3.8, 0.0, 0.0], 3.8);
    let (t_mid_core, t_w_mid) = region_lepton_weight(&s_t, &pos, [0.0, 0.0, 0.0], 2.5);
    let (t_h_coul, _) = coulomb_energy_fabric(&s_t.fabric, &alg);

    CoulombH2Report {
        s_b: s_s.baryon_charge_diff3(&alg),
        s_l: s_s.lepton_charge_diff3(&alg),
        s_w_left,
        s_w_right,
        s_sym_ratio,
        s_w_mid,
        s_mid_core,
        s_h_coul,
        t_b: s_t.baryon_charge_diff3(&alg),
        t_l: s_t.lepton_charge_diff3(&alg),
        t_w_left,
        t_w_right,
        t_w_mid,
        t_mid_core,
        t_h_coul,
    }
}

/// Run Experiment 09A-3: `He` (`1s²`), `Li` (`1s² + 2s¹` core screening), and `Li + H → Li⁺ H⁻` with `AXIS_EM`.
pub fn run_coulomb_shells(cfg: &CoulombShellsConfig) -> CoulombShellsReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    let he_nuc = [([-1.8, 0.0, 0.0], 3.1, 0), ([1.8, 0.0, 0.0], 3.1, 2)];
    let s_he_s = relax_coulomb(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &he_nuc,
        &[([-2.6, 0.0, 0.0], 3.5, 1), ([2.6, 0.0, 0.0], 3.5, 2)],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );
    let s_he_t = relax_coulomb(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &he_nuc,
        &[([-2.6, 0.0, 0.0], 3.5, 1), ([2.6, 0.0, 0.0], 3.5, 1)],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    let d_tri = 3.4;
    let s_li = relax_coulomb(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[
            ([d_tri, 0.0, 0.0], 3.1, 0),
            ([-0.5 * d_tri, 0.866 * d_tri, 0.0], 3.1, 3),
            ([-0.5 * d_tri, -0.866 * d_tri, 0.0], 3.1, 2),
        ],
        &[
            ([-2.4, 0.0, 0.0], 3.5, 1),
            ([2.4, 0.0, 0.0], 3.5, 2),
            ([7.4, 0.0, 0.0], 3.5, 1),
        ],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    let dt = 3.4;
    let cx = -6.0;
    let lih_nuc = [
        ([cx + dt, 0.0, 0.0], 3.1, 0),
        ([cx - 0.5 * dt, 0.866 * dt, 0.0], 3.1, 3),
        ([cx - 0.5 * dt, -0.866 * dt, 0.0], 3.1, 2),
        ([6.0, 0.0, 0.0], 3.1, 0),
    ];
    let s_lih_s = relax_coulomb(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &lih_nuc,
        &[
            ([-7.5, 0.0, 0.0], 3.5, 1),
            ([-4.5, 0.0, 0.0], 3.5, 2),
            // Honestly planted on the `Li` side (`x = -1.0`: `5.0` from `Li` vs `7.0` from `H`)!
            ([-1.0, 0.0, 0.0], 3.5, 1),
            ([6.0, 0.0, 0.0], 3.5, 2),
        ],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );
    let s_lih_t = relax_coulomb(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &lih_nuc,
        &[
            ([-7.5, 0.0, 0.0], 3.5, 1),
            ([-4.5, 0.0, 0.0], 3.5, 2),
            ([-1.0, 0.0, 0.0], 3.5, 1),
            ([6.0, 0.0, 0.0], 3.5, 1),
        ],
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    let center = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let (_, he_s_re) = layer_com_rms(&s_he_s, &pos, true);
    let (_, he_t_re) = layer_com_rms(&s_he_t, &pos, true);
    let (_, li_re) = layer_com_rms(&s_li, &pos, true);
    let li_outer_w = shell_lepton_weight(&s_li, &pos, [0.0, 0.0, 0.0], 4.5, 11.0);
    let (_, lih_s_w_h) = region_lepton_weight(&s_lih_s, &pos, [6.0, 0.0, 0.0], 4.5);
    let (_, lih_t_w_h) = region_lepton_weight(&s_lih_t, &pos, [6.0, 0.0, 0.0], 4.5);
    let anchor_li = nearest_trace(&base, &pos, [-6.0, 0.0, 0.0]);
    let anchor_h = nearest_trace(&base, &pos, [6.0, 0.0, 0.0]);

    CoulombShellsReport {
        he_s_b: s_he_s.baryon_charge_diff3(&alg),
        he_s_l: s_he_s.lepton_charge_diff3(&alg),
        he_s_re,
        he_s_he: electron_energy(&s_he_s, &alg),
        he_s_fold: inspect_valence_fold(&s_he_s, center, 5, &alg),

        he_t_b: s_he_t.baryon_charge_diff3(&alg),
        he_t_l: s_he_t.lepton_charge_diff3(&alg),
        he_t_re,
        he_t_he: electron_energy(&s_he_t, &alg),
        he_t_fold: inspect_valence_fold(&s_he_t, center, 5, &alg),

        li_b: s_li.baryon_charge_diff3(&alg),
        li_l: s_li.lepton_charge_diff3(&alg),
        li_re,
        li_outer_w,
        li_fold: inspect_valence_fold(&s_li, center, 9, &alg),

        lih_s_b: s_lih_s.baryon_charge_diff3(&alg),
        lih_s_l: s_lih_s.lepton_charge_diff3(&alg),
        lih_s_w_h,
        lih_s_fold_li: inspect_valence_fold(&s_lih_s, anchor_li, 5, &alg),
        lih_s_fold_h: inspect_valence_fold(&s_lih_s, anchor_h, 5, &alg),

        lih_t_b: s_lih_t.baryon_charge_diff3(&alg),
        lih_t_l: s_lih_t.lepton_charge_diff3(&alg),
        lih_t_w_h,
        lih_t_fold_li: inspect_valence_fold(&s_lih_t, anchor_li, 5, &alg),
        lih_t_fold_h: inspect_valence_fold(&s_lih_t, anchor_h, 5, &alg),
    }
}

/// Configuration for Experiment 09A-4: live unified `AXIS_EM` (`φ` + `A_e` wave) coupled to
/// two-layer `S³_p × S³_e` matter (`p⁺ + e⁻` capture + real Maxwell `E, B` radiation + scalar `φ`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointU1CoulombConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: CoulombMatterParams,
    pub em_c2_q: i32,
    pub em_damp_q: i32,
    pub relax_ticks: usize,
    pub dress_ticks: usize,
    pub evolve_ticks: usize,
}

/// Quantitative report for Experiment 09A-4 (unified `AXIS_EM` with live matter).
#[derive(Clone, Debug)]
pub struct JointU1CoulombReport {
    pub d_init: f64,
    pub d_final: f64,
    pub b_final: i64,
    pub l_final: i64,
    pub phi_max: i32,
    pub em_he: i64,
    pub em_hb: i64,
}

/// Run Experiment 09A-4: coupled `S³_p × S³_e + AXIS_EM` dynamics in one regime.
pub fn run_joint_u1_coulomb(cfg: &JointU1CoulombConfig) -> JointU1CoulombReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let mut s = base.clone();
    for &u in &traces {
        s.fabric.marks[u].state = PhiState::rest();
        s.fabric.marks[u].prev = PhiState::rest();
    }
    seed_layer(&mut s, &pos, &[([-2.8, 0.0, 0.0], 3.0, 0)], false);
    seed_layer(&mut s, &pos, &[([2.8, 0.0, 0.0], 3.2, 1)], true);

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 94,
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
    s.fabric.bind_scope(reg, traces.clone());
    let mut batch = GpuBatch::new();

    if cfg.relax_ticks > 0 {
        let mut p_rel = cfg.params;
        p_rel.nuclear.keep_bulk_q = cfg.params.relax_keep_q;
        p_rel.e_keep_bulk_q = cfg.params.relax_keep_q;
        p_rel.coul_f_q = 0;
        let alg_rel = p_rel.to_algebra().with_em(cfg.em_c2_q, cfg.em_damp_q);
        batch.step_n_resident(&mut s.fabric, reg, &alg_rel, cfg.relax_ticks);
    }
    if cfg.dress_ticks > 0 {
        let alg_dress = PhiAlgebra::from_config(FieldConfig {
            stiffness_q: 0,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            ..FieldConfig::default()
        })
        .with_electron(0, 0, Q_SCALE, 0, 0)
        .with_em(cfg.em_c2_q, cfg.em_damp_q)
        .with_em_charge(
            cfg.params.coul_damp_q,
            cfg.params.coul_m2_q,
            cfg.params.coul_g_q,
            0,
        );
        for &u in &traces {
            s.fabric.marks[u].prev.q = s.fabric.marks[u].state.q;
            s.fabric.marks[u].prev.qe = s.fabric.marks[u].state.qe;
        }
        batch.invalidate_state();
        batch.step_n_resident(&mut s.fabric, reg, &alg_dress, cfg.dress_ticks);
    }

    let d_init = dist3(
        layer_com_rms(&s, &pos, false).0,
        layer_com_rms(&s, &pos, true).0,
    );
    let alg_ev = cfg
        .params
        .to_algebra()
        .with_em(cfg.em_c2_q, cfg.em_damp_q);
    batch.step_n_resident(&mut s.fabric, reg, &alg_ev, cfg.evolve_ticks);

    let d_final = dist3(
        layer_com_rms(&s, &pos, false).0,
        layer_com_rms(&s, &pos, true).0,
    );
    let (em_he, em_hb) = em_energy_fabric(&s.fabric, cfg.em_c2_q);
    let phi_max = traces
        .iter()
        .map(|&u| s.fabric.marks[u].state.phi)
        .max()
        .unwrap_or(0);

    JointU1CoulombReport {
        d_init,
        d_final,
        b_final: s.baryon_charge_diff3(&alg_ev),
        l_final: s.lepton_charge_diff3(&alg_ev),
        phi_max,
        em_he,
        em_hb,
    }
}
