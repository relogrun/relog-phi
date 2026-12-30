//! Experiment 08: Proto-Chemistry (`S³_p × S³_e + U(1)`) on closed `S³`.
//!
//! Two relational `S³` fiber layers (heavy nuclear `q` and light electronic `qe`) coupled
//! strictly through shared oriented `U(1)` 2-ary holds `(A_e, E_e)` and exact 3-ary Skyrme
//! backreaction `tri_hold_current` inside `relog_dc::Fabric::step_regime`:
//!
//! - **08A (`HydrogenCapture`):** Dynamic `p⁺ + e⁻` capture (`U(1)` ON vs `U(1) = 0` control vs
//!   opposite-polarity repulsion), `r_e > r_p` atomic cloud hierarchy, and open `1s¹` valence `Fold`.
//! - **08B (`ShellPauli`):** `He` Pauli exclusion (`↑↓` fused closed `1s²` shell vs `↑↑` separated
//!   repulsive clusters) and `Li` (`B = 3, L = 3`) open valence shell (`Fold(AXIS_VALENCE, AXIS_CHARGE_L)`).
//! - **08C (`Molecules`):** Matched-locus covalent `H₂` (`↑↓` exothermic shared cloud vs `↑↑`
//!   antibonding Pauli node), noble-gas `He + He` non-bonding at identical separation (`2` unmerged
//!   closed `1s²` shells), and ionic valence transfer `Li + H → Li⁺ H⁻` (`↑↓` closes both shells vs
//!   `↑↑` Pauli block).

use relog_dc::{MarkId, MarkKind, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_CHARGE_L, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_U1, AXIS_V4, AXIS_VALENCE,
    FieldConfig, PhiAlgebra, PhiState, Q_R, Q_SCALE, electron_potential_energy_fabric,
    em_energy_fabric, layer_energy_components_fabric, potential_energy_fabric, project_s3,
    q_mul_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;

/// Shared integer parameters for the two-layer `S³_p × S³_e + U(1)` proto-chemistry model.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChemistryParams {
    pub nuclear: FieldConfig,
    pub e_stiffness_q: i32,
    pub e_skyrme_q: i32,
    pub e_keep_bulk_q: i32,
    pub e_pion_m_q: i32,
    pub e_v4_q: i32,
    pub em_c2_q: i32,
    pub em_damp_q: i32,
    pub em_g_q: i32,
    pub em_ge_q: i32,
}

impl Default for ChemistryParams {
    fn default() -> Self {
        let p = crate::core::model::ModelPreset::ChemistryU1.params();
        Self {
            nuclear: p.baryon.to_field_config(),
            e_stiffness_q: p.electron.e_stiffness_q,
            e_skyrme_q: p.electron.e_skyrme_q,
            e_keep_bulk_q: p.electron.e_keep_bulk_q,
            e_pion_m_q: p.electron.e_pion_m_q,
            e_v4_q: p.electron.e_v4_q,
            em_c2_q: p.em_u1.em_c2_q,
            em_damp_q: p.em_u1.em_damp_q,
            em_g_q: p.em_u1.em_g_q,
            em_ge_q: p.electron.em_ge_q,
        }
    }
}

impl ChemistryParams {
    pub fn validate(&self) -> Result<(), String> {
        self.nuclear.validate()?;
        if self.e_stiffness_q <= 0 || self.e_skyrme_q <= 0 {
            return Err("electronic stiffness and skyrme must be > 0".into());
        }
        if !(1..=Q_SCALE).contains(&self.e_keep_bulk_q) {
            return Err(format!("e_keep_bulk_q out of range: {}", self.e_keep_bulk_q));
        }
        if self.em_c2_q < 0 || self.em_damp_q < 0 || self.em_g_q < 0 || self.em_ge_q < 0 {
            return Err("U(1) parameters must be >= 0".into());
        }
        Ok(())
    }

    pub fn to_algebra(&self) -> PhiAlgebra {
        PhiAlgebra::from_config(self.nuclear)
            .with_u1(self.em_c2_q, self.em_damp_q, self.em_g_q)
            .with_electron(
                self.e_stiffness_q,
                self.e_skyrme_q,
                self.e_keep_bulk_q,
                self.e_pion_m_q,
                self.e_v4_q,
                self.em_ge_q,
            )
    }
}

fn default_h_relax_keep_q() -> i32 {
    3750
}
fn default_h_dress_keep_q() -> i32 {
    3600
}
fn default_h_dress_em_damp_q() -> i32 {
    240
}
fn default_h_live_em_damp_q() -> i32 {
    64
}

/// Configuration for Experiment 08A (`H` atom dynamic `U(1)` capture, `U(1) = 0` control,
/// opposite-polarity repulsion, and open `1s¹` valence `Fold`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HydrogenCaptureConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: ChemistryParams,
    /// Separate proton and electron along `z` instead of `x` (3D isotropy check).
    #[serde(default)]
    pub along_z: bool,
    pub relax_ticks: usize,
    pub dress_ticks: usize,
    pub evolve_ticks: usize,
    #[serde(default = "default_h_relax_keep_q")]
    pub relax_keep_q: i32,
    #[serde(default = "default_h_dress_keep_q")]
    pub dress_keep_q: i32,
    #[serde(default = "default_h_dress_em_damp_q")]
    pub dress_em_damp_q: i32,
    #[serde(default = "default_h_live_em_damp_q")]
    pub live_em_damp_q: i32,
}

impl HydrogenCaptureConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(8_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 08A (`p⁺ + e⁻` dynamic capture & controls).
#[derive(Clone, Debug)]
pub struct HydrogenCaptureReport {
    pub b_att: i64,
    pub l_att: i64,
    pub d_init: f64,
    pub d_att_min: f64,
    pub d_att_final: f64,
    pub d_ctl_final: f64,
    pub d_rep_final: f64,
    pub r_p_final: f64,
    pub r_e_final: f64,
    pub h_fold_closed: bool,
    pub h_fold_invariant: i64,
}

/// Configuration for Experiment 08B (`He` Pauli exclusion `↑↓` vs `↑↑` and `Li` open shell).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellPauliConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: ChemistryParams,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl ShellPauliConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(12_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 08B (`He ↑↓`, `He ↑↑`, and `Li`).
#[derive(Clone, Debug)]
pub struct ShellPauliReport {
    pub he_s_b: i64,
    pub he_s_l: i64,
    pub he_s_re: f64,
    pub he_s_he: i64,
    pub he_s_htot: i64,
    pub he_s_clusters: Vec<(usize, i64, i32)>,
    pub he_s_fold_closed: bool,
    pub he_s_fold_inv: i64,

    pub he_t_b: i64,
    pub he_t_l: i64,
    pub he_t_re: f64,
    pub he_t_he: i64,
    pub he_t_htot: i64,
    pub he_t_clusters: Vec<(usize, i64, i32)>,
    pub he_t_fold_closed: bool,
    pub he_t_fold_inv: i64,

    pub li_b: i64,
    pub li_l: i64,
    pub li_re: f64,
    pub li_fold_closed: bool,
    pub li_fold_inv: i64,
}

/// Configuration for Experiment 08C (`H₂` covalent bond, `He + He` closed-shell non-bonding,
/// and `Li + H → Li⁺ H⁻` ionic valence transfer vs Pauli block).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoleculeConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: ChemistryParams,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl MoleculeConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(16_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 08C (`H₂`, `He₂`, and `LiH`).
#[derive(Clone, Debug)]
pub struct MoleculeReport {
    pub h2_s_b: i64,
    pub h2_s_l: i64,
    pub h2_s_mid_core: usize,
    pub h2_s_mid_weight: f64,
    pub h2_s_bind_he_pct: f64,
    pub h2_s_clusters: Vec<(usize, i64, i32)>,

    pub h2_t_b: i64,
    pub h2_t_l: i64,
    pub h2_t_mid_core: usize,
    pub h2_t_mid_weight: f64,
    pub h2_t_bind_he_pct: f64,
    pub h2_t_clusters: Vec<(usize, i64, i32)>,

    pub he2_b: i64,
    pub he2_l: i64,
    pub he2_mid_core: usize,
    pub he2_mid_weight: f64,
    pub he2_dhe_vs_2he_pct: f64,
    pub he2_clusters: Vec<(usize, i64, i32)>,
    pub he2_fold_l: (bool, i64),
    pub he2_fold_r: (bool, i64),

    pub lih_s_b: i64,
    pub lih_s_l: i64,
    pub lih_s_he: i64,
    pub lih_s_w_h: f64,
    pub lih_s_fold_li: (bool, i64),
    pub lih_s_fold_h: (bool, i64),

    pub lih_t_b: i64,
    pub lih_t_l: i64,
    pub lih_t_he: i64,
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

fn hedgehog_exp(p: [f64; 3], c: [f64; 3], rad: f64, flip_axis: u8) -> [i32; 4] {
    let dx = p[0] - c[0];
    let dy = p[1] - c[1];
    let dz = p[2] - c[2];
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let th = std::f64::consts::PI * (-r / rad).exp();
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

fn seed_layer(
    space: &mut PhiSpace,
    pos: &[[f64; 3]],
    solitons: &[([f64; 3], f64, u8)],
    is_electron: bool,
    use_exp: bool,
) {
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let mut q = [Q_R, 0, 0, 0];
        for &(c, rad, flip) in solitons {
            let h = if use_exp {
                hedgehog_exp(pos[u], c, rad, flip)
            } else {
                hedgehog_iso(pos[u], c, rad, flip)
            };
            q = q_mul_s3(q, h);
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
            wsum += ((Q_R - q0) as f64 / (2.0 * Q_R as f64)).powi(2);
        }
    }
    (core, wsum)
}

fn total_energy(sp: &PhiSpace, alg: &PhiAlgebra, use_u1: bool) -> (i64, i64, i64, i64) {
    let (kp, e2p, e4p) =
        layer_energy_components_fabric(&sp.fabric, alg.stiffness_q, alg.skyrme_q, false, use_u1);
    let (pp1, pp4) = potential_energy_fabric(&sp.fabric, alg.pion_m_q, alg.v4_q);
    let (ke, e2e, e4e) = layer_energy_components_fabric(
        &sp.fabric,
        alg.e_stiffness_q,
        alg.e_skyrme_q,
        true,
        use_u1,
    );
    let (pe1, pe4) = electron_potential_energy_fabric(&sp.fabric, alg.e_pion_m_q, alg.e_v4_q);
    let (he, hb) = em_energy_fabric(&sp.fabric, alg.em_c2_q);
    let hp = kp + e2p + e4p + pp1 + pp4;
    let hel = ke + e2e + e4e + pe1 + pe4;
    let w_em = if use_u1 && alg.em_g_q > 0 {
        (alg.stiffness_q as f64 / alg.em_g_q as f64) / 8.0
    } else {
        0.0
    };
    let hem = (w_em * (he + hb) as f64).round() as i64;
    (hp, hel, hem, hp + hel + hem)
}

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

fn relax_coupled_damped(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    traces: &[MarkId],
    params: &ChemistryParams,
    nuc_seeds: &[([f64; 3], f64, u8)],
    el_seeds: &[([f64; 3], f64, u8)],
    ticks: (usize, usize),
) -> PhiSpace {
    let (relax_ticks, evolve_ticks) = ticks;
    let mut s = base.clone();
    seed_layer(&mut s, pos, nuc_seeds, false, false);
    seed_layer(&mut s, pos, el_seeds, true, true);

    let alg_damp = params.to_algebra();
    let alg_init = alg_damp.with_u1(0, 0, 0).with_electron(
        params.e_stiffness_q,
        params.e_skyrme_q,
        params.e_keep_bulk_q,
        params.e_pion_m_q,
        params.e_v4_q,
        0,
    );
    let reg_init = s.fabric.add_regime(
        RegimeSpec {
            tag: 80,
            active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg_init, traces.to_vec());
    GpuBatch::new().step_n(&mut s.fabric, reg_init, &alg_init, relax_ticks);

    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 81,
            active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP, AXIS_U1],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces.to_vec());
    GpuBatch::new().step_n(&mut s.fabric, reg, &alg_damp, evolve_ticks);
    s
}

/// Run Experiment 08A: dynamic `p⁺ + e⁻` capture (`U(1)` ON) vs `U(1) = 0` control vs
/// opposite-polarity repulsion, plus native `Fold(AXIS_VALENCE, AXIS_CHARGE_L)` on `H 1s¹`.
pub fn run_hydrogen_capture(cfg: &HydrogenCaptureConfig) -> HydrogenCaptureReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let (cp_seed, ce_seed) = if cfg.along_z {
        ([0.0, 0.0, -2.5], [0.0, 0.0, 2.5])
    } else {
        ([-2.5, 0.0, 0.0], [2.5, 0.0, 0.0])
    };

    let run_case = |use_u1: bool, flip_e: u8| -> (PhiSpace, f64, f64, f64) {
        let mut s = base.clone();
        seed_layer(&mut s, &pos, &[(cp_seed, 2.8, 0)], false, true);
        seed_layer(&mut s, &pos, &[(ce_seed, 3.5, flip_e)], true, true);

        let alg_relax = PhiAlgebra::from_config(FieldConfig {
            keep_bulk_q: cfg.relax_keep_q,
            ..cfg.params.nuclear
        })
        .with_electron(
            cfg.params.e_stiffness_q,
            cfg.params.e_skyrme_q,
            cfg.relax_keep_q,
            cfg.params.e_pion_m_q,
            cfg.params.e_v4_q,
            0,
        );
        let reg_relax = s.fabric.add_regime(
            RegimeSpec {
                tag: 80,
                active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP],
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric.bind_scope(reg_relax, traces.clone());
        GpuBatch::new().step_n(&mut s.fabric, reg_relax, &alg_relax, cfg.relax_ticks);

        if cfg.dress_ticks > 0 {
            let mut alg_dress = cfg.params.to_algebra();
            alg_dress.keep_bulk_q = cfg.dress_keep_q;
            alg_dress.e_keep_bulk_q = cfg.dress_keep_q;
            let mut dress_axes = vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP];
            if use_u1 {
                alg_dress = alg_dress.with_u1(
                    cfg.params.em_c2_q,
                    cfg.dress_em_damp_q,
                    cfg.params.em_g_q,
                );
                dress_axes.push(AXIS_U1);
            } else {
                alg_dress.em_ge_q = 0;
            }
            let reg_dress = s.fabric.add_regime(
                RegimeSpec {
                    tag: 81,
                    active_axes: dress_axes,
                    ..Default::default()
                },
                PhiState::rest(),
            );
            s.fabric.bind_scope(reg_dress, traces.clone());
            GpuBatch::new().step_n(&mut s.fabric, reg_dress, &alg_dress, cfg.dress_ticks);
        }

        let d0 = dist3(
            layer_com_rms(&s, &pos, false).0,
            layer_com_rms(&s, &pos, true).0,
        );
        let mut axes = vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4];
        if use_u1 {
            axes.push(AXIS_U1);
        }
        let reg_live = s.fabric.add_regime(
            RegimeSpec {
                tag: 82,
                active_axes: axes,
                ..Default::default()
            },
            PhiState::rest(),
        );
        s.fabric.bind_scope(reg_live, traces.clone());
        let mut alg_live = PhiAlgebra::from_config(FieldConfig {
            keep_bulk_q: Q_SCALE,
            ..cfg.params.nuclear
        })
        .with_electron(
            cfg.params.e_stiffness_q,
            cfg.params.e_skyrme_q,
            Q_SCALE,
            cfg.params.e_pion_m_q,
            cfg.params.e_v4_q,
            if use_u1 { cfg.params.em_ge_q } else { 0 },
        );
        if use_u1 {
            alg_live = alg_live.with_u1(cfg.params.em_c2_q, cfg.live_em_damp_q, cfg.params.em_g_q);
        }

        let mut batch = GpuBatch::new();
        let mut d_min = d0;
        let chunk = 50usize;
        let mut done = 0usize;
        while done < cfg.evolve_ticks {
            let step = (cfg.evolve_ticks - done).min(chunk);
            batch.step_n_resident(&mut s.fabric, reg_live, &alg_live, step);
            done += step;
            let d_now = dist3(
                layer_com_rms(&s, &pos, false).0,
                layer_com_rms(&s, &pos, true).0,
            );
            if d_now < d_min {
                d_min = d_now;
            }
        }
        let d_final = dist3(
            layer_com_rms(&s, &pos, false).0,
            layer_com_rms(&s, &pos, true).0,
        );
        (s, d0, d_min, d_final)
    };

    let (s_att, d_init, d_att_min, d_att_final) = run_case(true, 1);
    let (_, _, _, d_ctl_final) = run_case(false, 1);
    let (_, _, _, d_rep_final) = run_case(true, 0);

    let alg = cfg.params.to_algebra();
    let (cp_att, r_p_final) = layer_com_rms(&s_att, &pos, false);
    let (_, r_e_final) = layer_com_rms(&s_att, &pos, true);
    let anchor = nearest_trace(&s_att, &pos, cp_att);
    let (h_fold_closed, h_fold_invariant) = inspect_valence_fold(&s_att, anchor, 5, &alg);

    HydrogenCaptureReport {
        b_att: s_att.baryon_charge_diff3(&alg),
        l_att: s_att.lepton_charge_diff3(&alg),
        d_init,
        d_att_min,
        d_att_final,
        d_ctl_final,
        d_rep_final,
        r_p_final,
        r_e_final,
        h_fold_closed,
        h_fold_invariant,
    }
}

/// Run Experiment 08B: `He` Pauli exclusion (`↑↓` closed `1s²` vs `↑↑` repulsive separated pair)
/// and `Li` (`B = 3, L = 3`) open valence shell via native `Fold(AXIS_VALENCE, AXIS_CHARGE_L)`.
pub fn run_pauli_shells(cfg: &ShellPauliConfig) -> ShellPauliReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let adj = base.build_adj();
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    let s_he_s = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-1.8, 0.0, 0.0], 3.1, 0), ([1.8, 0.0, 0.0], 3.1, 2)],
        &[([-2.6, 0.0, 0.0], 3.6, 1), ([2.6, 0.0, 0.0], 3.6, 2)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_he_t = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-1.8, 0.0, 0.0], 3.1, 0), ([1.8, 0.0, 0.0], 3.1, 2)],
        &[([-2.6, 0.0, 0.0], 3.6, 1), ([2.6, 0.0, 0.0], 3.6, 1)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );

    let d_tri = 3.6;
    let s_li = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[
            ([d_tri, 0.0, 0.0], 3.2, 0),
            ([-0.5 * d_tri, 0.866 * d_tri, 0.0], 3.2, 3),
            ([-0.5 * d_tri, -0.866 * d_tri, 0.0], 3.2, 2),
        ],
        &[
            ([-2.4, 0.0, 0.0], 3.5, 1),
            ([2.4, 0.0, 0.0], 3.5, 2),
            ([7.2, 0.0, 0.0], 3.6, 1),
        ],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );

    let center = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let (_, he_s_re) = layer_com_rms(&s_he_s, &pos, true);
    let (_, he_s_he, _, he_s_htot) = total_energy(&s_he_s, &alg, true);
    let he_s_clusters = s_he_s.electron_cluster_charges_diff3(&alg, &adj);
    let (he_s_fold_closed, he_s_fold_inv) = inspect_valence_fold(&s_he_s, center, 4, &alg);

    let (_, he_t_re) = layer_com_rms(&s_he_t, &pos, true);
    let (_, he_t_he, _, he_t_htot) = total_energy(&s_he_t, &alg, true);
    let he_t_clusters = s_he_t.electron_cluster_charges_diff3(&alg, &adj);
    let (he_t_fold_closed, he_t_fold_inv) = inspect_valence_fold(&s_he_t, center, 4, &alg);

    let (_, li_re) = layer_com_rms(&s_li, &pos, true);
    let (li_fold_closed, li_fold_inv) = inspect_valence_fold(&s_li, center, 9, &alg);

    ShellPauliReport {
        he_s_b: s_he_s.baryon_charge_diff3(&alg),
        he_s_l: s_he_s.lepton_charge_diff3(&alg),
        he_s_re,
        he_s_he,
        he_s_htot,
        he_s_clusters,
        he_s_fold_closed,
        he_s_fold_inv,

        he_t_b: s_he_t.baryon_charge_diff3(&alg),
        he_t_l: s_he_t.lepton_charge_diff3(&alg),
        he_t_re,
        he_t_he,
        he_t_htot,
        he_t_clusters,
        he_t_fold_closed,
        he_t_fold_inv,

        li_b: s_li.baryon_charge_diff3(&alg),
        li_l: s_li.lepton_charge_diff3(&alg),
        li_re,
        li_fold_closed,
        li_fold_inv,
    }
}

/// Run Experiment 08C: matched-locus covalent `H₂` (`↑↓` vs `↑↑`), closed-shell `He + He`
/// non-bonding at identical `d = 8.0`, and ionic `Li + H → Li⁺ H⁻` valence transfer (`↑↓` vs `↑↑`).
pub fn run_molecules(cfg: &MoleculeConfig) -> MoleculeReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let adj = base.build_adj();
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    // 1. Matched-locus H2 (↑↓ covalent singlet vs ↑↑ antibonding triplet vs H_L + H_R).
    let s_hl = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-4.0, 0.0, 0.0], 3.2, 0)],
        &[([-4.0, 0.0, 0.0], 3.6, 1)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_hr = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([4.0, 0.0, 0.0], 3.2, 0)],
        &[([4.0, 0.0, 0.0], 3.6, 2)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_h2_s = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-4.0, 0.0, 0.0], 3.2, 0), ([4.0, 0.0, 0.0], 3.2, 0)],
        &[([-4.0, 0.0, 0.0], 3.6, 1), ([4.0, 0.0, 0.0], 3.6, 2)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_h2_t = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-4.0, 0.0, 0.0], 3.2, 0), ([4.0, 0.0, 0.0], 3.2, 0)],
        &[([-4.0, 0.0, 0.0], 3.6, 1), ([4.0, 0.0, 0.0], 3.6, 1)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let (_, he_hl, _, _) = total_energy(&s_hl, &alg, true);
    let (_, he_hr, _, _) = total_energy(&s_hr, &alg, true);
    let (_, he_h2s, _, _) = total_energy(&s_h2_s, &alg, true);
    let (_, he_h2t, _, _) = total_energy(&s_h2_t, &alg, true);
    let (h2_s_mid_core, h2_s_mid_weight) = region_lepton_weight(&s_h2_s, &pos, [0.0, 0.0, 0.0], 2.5);
    let (h2_t_mid_core, h2_t_mid_weight) = region_lepton_weight(&s_h2_t, &pos, [0.0, 0.0, 0.0], 2.5);
    let h2_s_bind_he_pct = (he_hl + he_hr - he_h2s) as f64 / (he_hl + he_hr).max(1) as f64 * 100.0;
    let h2_t_bind_he_pct = (he_hl + he_hr - he_h2t) as f64 / (he_hl + he_hr).max(1) as f64 * 100.0;

    // 2. Matched-locus He + He at identical inter-atomic d = 8.0 (±4.0).
    let s_hel = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([-5.6, 0.0, 0.0], 3.1, 0), ([-2.4, 0.0, 0.0], 3.1, 3)],
        &[([-5.6, 0.0, 0.0], 3.5, 1), ([-2.4, 0.0, 0.0], 3.5, 2)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_her = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[([2.4, 0.0, 0.0], 3.1, 0), ([5.6, 0.0, 0.0], 3.1, 3)],
        &[([2.4, 0.0, 0.0], 3.5, 2), ([5.6, 0.0, 0.0], 3.5, 1)],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let s_he2 = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &[
            ([-5.6, 0.0, 0.0], 3.1, 0),
            ([-2.4, 0.0, 0.0], 3.1, 3),
            ([2.4, 0.0, 0.0], 3.1, 0),
            ([5.6, 0.0, 0.0], 3.1, 3),
        ],
        &[
            ([-5.6, 0.0, 0.0], 3.5, 1),
            ([-2.4, 0.0, 0.0], 3.5, 2),
            ([2.4, 0.0, 0.0], 3.5, 2),
            ([5.6, 0.0, 0.0], 3.5, 1),
        ],
        (cfg.relax_ticks, cfg.evolve_ticks),
    );
    let (_, he_hel, _, _) = total_energy(&s_hel, &alg, true);
    let (_, he_her, _, _) = total_energy(&s_her, &alg, true);
    let (_, he_he2, _, _) = total_energy(&s_he2, &alg, true);
    let (he2_mid_core, he2_mid_weight) = region_lepton_weight(&s_he2, &pos, [0.0, 0.0, 0.0], 2.5);
    let he2_dhe_vs_2he_pct =
        (he_he2 - (he_hel + he_her)) as f64 / (he_hel + he_her).max(1) as f64 * 100.0;
    let he2_fold_l = inspect_valence_fold(&s_he2, nearest_trace(&s_he2, &pos, [-4.0, 0.0, 0.0]), 4, &alg);
    let he2_fold_r = inspect_valence_fold(&s_he2, nearest_trace(&s_he2, &pos, [4.0, 0.0, 0.0]), 4, &alg);

    // 3. Ionic valence transfer Li + H -> Li⁺ H⁻ (`↑↓` vs Pauli-blocked `↑↑`).
    let dt = 3.5;
    let cx = -6.0;
    let lih_nuc = [
        ([cx + dt, 0.0, 0.0], 3.1, 0),
        ([cx - 0.5 * dt, 0.866 * dt, 0.0], 3.1, 3),
        ([cx - 0.5 * dt, -0.866 * dt, 0.0], 3.1, 2),
        ([6.0, 0.0, 0.0], 3.2, 0),
    ];
    let s_lih_s = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &lih_nuc,
        &[
            ([-7.5, 0.0, 0.0], 3.5, 1),
            ([-4.5, 0.0, 0.0], 3.5, 2),
            ([-0.5, 0.0, 0.0], 3.6, 1),
            ([6.0, 0.0, 0.0], 3.6, 2),
        ],
        (cfg.relax_ticks, cfg.evolve_ticks + 60),
    );
    let s_lih_t = relax_coupled_damped(
        &base,
        &pos,
        &traces,
        &cfg.params,
        &lih_nuc,
        &[
            ([-7.5, 0.0, 0.0], 3.5, 1),
            ([-4.5, 0.0, 0.0], 3.5, 2),
            ([-0.5, 0.0, 0.0], 3.6, 1),
            ([6.0, 0.0, 0.0], 3.6, 1),
        ],
        (cfg.relax_ticks, cfg.evolve_ticks + 60),
    );
    let (_, lih_s_he, _, _) = total_energy(&s_lih_s, &alg, true);
    let (_, lih_t_he, _, _) = total_energy(&s_lih_t, &alg, true);
    let (_, lih_s_w_h) = region_lepton_weight(&s_lih_s, &pos, [6.0, 0.0, 0.0], 4.5);
    let (_, lih_t_w_h) = region_lepton_weight(&s_lih_t, &pos, [6.0, 0.0, 0.0], 4.5);
    let anchor_li = nearest_trace(&base, &pos, [-6.0, 0.0, 0.0]);
    let anchor_h = nearest_trace(&base, &pos, [6.0, 0.0, 0.0]);

    MoleculeReport {
        h2_s_b: s_h2_s.baryon_charge_diff3(&alg),
        h2_s_l: s_h2_s.lepton_charge_diff3(&alg),
        h2_s_mid_core,
        h2_s_mid_weight,
        h2_s_bind_he_pct,
        h2_s_clusters: s_h2_s.electron_cluster_charges_diff3(&alg, &adj),

        h2_t_b: s_h2_t.baryon_charge_diff3(&alg),
        h2_t_l: s_h2_t.lepton_charge_diff3(&alg),
        h2_t_mid_core,
        h2_t_mid_weight,
        h2_t_bind_he_pct,
        h2_t_clusters: s_h2_t.electron_cluster_charges_diff3(&alg, &adj),

        he2_b: s_he2.baryon_charge_diff3(&alg),
        he2_l: s_he2.lepton_charge_diff3(&alg),
        he2_mid_core,
        he2_mid_weight,
        he2_dhe_vs_2he_pct,
        he2_clusters: s_he2.electron_cluster_charges_diff3(&alg, &adj),
        he2_fold_l,
        he2_fold_r,

        lih_s_b: s_lih_s.baryon_charge_diff3(&alg),
        lih_s_l: s_lih_s.lepton_charge_diff3(&alg),
        lih_s_he,
        lih_s_w_h,
        lih_s_fold_li: inspect_valence_fold(&s_lih_s, anchor_li, 5, &alg),
        lih_s_fold_h: inspect_valence_fold(&s_lih_s, anchor_h, 5, &alg),

        lih_t_b: s_lih_t.baryon_charge_diff3(&alg),
        lih_t_l: s_lih_t.lepton_charge_diff3(&alg),
        lih_t_he,
        lih_t_w_h,
        lih_t_fold_li: inspect_valence_fold(&s_lih_t, anchor_li, 5, &alg),
        lih_t_fold_h: inspect_valence_fold(&s_lih_t, anchor_h, 5, &alg),
    }
}
