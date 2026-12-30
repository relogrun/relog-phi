//! Experiment 10: Weak Isospin Doublet `(p⁺, n⁰)` (`Z ≠ B`), Real Isotopes (`²H`, `⁴He`),
//! and Spontaneous Free-Neutron Beta Decay (`n⁰ → p⁺ + e⁻ + ν̄`) inside `relog-dc`.
//!
//! Adds one integer weak-isospin field `PhiState::iso ∈ [-Q_R, +Q_R]` (`+Q_R = p⁺`, `-Q_R = n⁰`)
//! coupling strictly through the 4-ary variational Coulomb term `q_frac = (4*Q_R + ∑ iso) / 8`:
//!
//! - **09B-1 (`NeutronNeutrality`):** `n⁰` (`B = +1, Z = 0, N = 1`) has exact `φ = 0` and zero
//!   Coulomb attraction to `e⁻`, whereas `p⁺` (`B = +1, Z = 1, N = 0`) has `φ > 0` and captures `e⁻`.
//! - **09B-2 (`RealIsotopes`):** Deuteron `²H = p⁺ + n⁰` (`B = 2, Z = 1`) binds tighter than
//!   diproton `²He = p⁺ + p⁺` (`B = 2, Z = 2`), deuterium `²H + e⁻` has open `1s¹` valence, and
//!   true helium-4 `⁴He = 2p⁺ + 2n⁰ + 2e⁻` (`B = 4, Z = 2, L = 2`, removing `Z = B`) closes `1s²`.
//! - **09B-3 (`BetaDecay`):** Under one shared parameter set (`AXIS_ISOSPIN + AXIS_WEAK + AXIS_EM`),
//!   an isolated free neutron (`φ = 0`) flips `n⁰ → p⁺` and nucleates a real topological `L = +1`
//!   electron (`B: 1→1, Z: 0→1, L: 0→1, Q = Z - L = 0`), while a bound neutron in `²H` (`φ > 0`)
//!   is automatically stabilized by `-∂H_coul / ∂iso < 0` (`B = 2, Z = 1, N = 1, L = 0`).

use relog_dc::{MarkId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_V4, AXIS_WEAK,
    FieldConfig, PhiAlgebra, PhiState, Q_R, Q_SCALE, coulomb_energy_isospin_fabric, project_s3,
    q_mul_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;
use crate::experiments::exp_08_chemistry::inspect_valence_fold;
use crate::experiments::exp_09_coulomb_matter::CoulombMatterParams;

/// Shared integer parameters for `AXIS_ISOSPIN + AXIS_WEAK + AXIS_EM`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IsospinWeakParams {
    pub matter: CoulombMatterParams,
    pub iso_k_q: i32,
    pub iso_keep_q: i32,
    pub iso_well_q: i32,
    pub iso_bias_q: i32,
    pub weak_g_q: i32,
}

impl Default for IsospinWeakParams {
    fn default() -> Self {
        let p = crate::core::model::ModelPreset::BetaDecay.params();
        Self {
            matter: CoulombMatterParams::default(),
            iso_k_q: p.weak.iso_k_q,
            iso_keep_q: p.weak.iso_keep_q,
            iso_well_q: p.weak.iso_well_q,
            iso_bias_q: p.weak.iso_bias_q,
            weak_g_q: p.weak.weak_g_q,
        }
    }
}

impl IsospinWeakParams {
    pub fn validate(&self) -> Result<(), String> {
        self.matter.validate()?;
        if self.iso_k_q < 0 || self.iso_well_q < 0 || self.iso_bias_q < 0 || self.weak_g_q < 0 {
            return Err("isospin/weak parameters must be >= 0".into());
        }
        if !(1..=Q_SCALE).contains(&self.iso_keep_q) {
            return Err(format!("iso_keep_q out of range: {}", self.iso_keep_q));
        }
        Ok(())
    }

    pub fn to_algebra(&self) -> PhiAlgebra {
        self.matter.to_algebra().with_isospin(
            self.iso_k_q,
            self.iso_keep_q,
            self.iso_well_q,
            self.iso_bias_q,
            self.weak_g_q,
        )
    }
}

/// Configuration for Experiment 09B-1 (neutron neutrality `φ = 0` vs proton `φ > 0` capture).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeutronNeutralityConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: IsospinWeakParams,
    pub relax_ticks: usize,
    pub dress_ticks: usize,
    pub evolve_ticks: usize,
}

impl NeutronNeutralityConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(8_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09B-1 (`n⁰` neutrality vs `p⁺` capture).
#[derive(Clone, Debug)]
pub struct NeutronNeutralityReport {
    pub n_phi_max: i32,
    pub p_phi_max: i32,
    pub d_ne_init: f64,
    pub d_ne_final: f64,
    pub d_pe_init: f64,
    pub d_pe_final: f64,
    pub ne_bznl: (i64, i64, i64, i64),
    pub pe_bznl: (i64, i64, i64, i64),
}

/// Configuration for Experiment 09B-2 (real isotopes `²H` vs `²He`, `²H + e⁻`, and `⁴He = 2p + 2n + 2e`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RealIsotopesConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: IsospinWeakParams,
    pub relax_ticks: usize,
    pub evolve_ticks: usize,
}

impl RealIsotopesConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(12_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09B-2 (`²H`, `²He`, `²H + e⁻`, and `⁴He`).
#[derive(Clone, Debug)]
pub struct RealIsotopesReport {
    pub d_2h_final: f64,
    pub d_2he_final: f64,
    pub hc_2h: i64,
    pub hc_2he: i64,
    pub h2_iso_bznl: (i64, i64, i64, i64),
    pub he2_iso_bznl: (i64, i64, i64, i64),

    pub d_atom_bznl: (i64, i64, i64, i64),
    pub d_atom_fold: (bool, i64),

    pub he4_bznl: (i64, i64, i64, i64),
    pub he4_fold: (bool, i64),
}

/// Configuration for Experiment 09B-3 (free neutron beta decay `n⁰ → p⁺ + e⁻ + ν̄` vs bound `²H` stability).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BetaDecayConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    #[serde(default)]
    pub params: IsospinWeakParams,
    pub relax_ticks: usize,
    pub decay_ticks: usize,
}

impl BetaDecayConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(10_000..=60_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()?;
        self.params.validate()
    }
}

/// Quantitative report for Experiment 09B-3 (free `n⁰` beta decay vs bound `²H` neutron stability).
#[derive(Clone, Debug)]
pub struct BetaDecayReport {
    pub free_init_bznl: (i64, i64, i64, i64),
    pub free_final_bznl: (i64, i64, i64, i64),
    pub free_recoil_wave: f64,
    pub free_phi_final_max: i32,

    pub bound_init_bznl: (i64, i64, i64, i64),
    pub bound_final_bznl: (i64, i64, i64, i64),

    pub he4_init_bznl: (i64, i64, i64, i64),
    pub he4_final_bznl: (i64, i64, i64, i64),
}

/// `(center, rad, flip_axis, isospin_sign: +1 for p+, -1 for n0)`.
type NucleonSeed = ([f64; 3], f64, u8, i8);
type ElectronSeed = ([f64; 3], f64, u8);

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

fn seed_nucleons_and_electrons(
    space: &mut PhiSpace,
    pos: &[[f64; 3]],
    nucleons: &[NucleonSeed],
    electrons: &[ElectronSeed],
) {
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
        let mut qe = [Q_R, 0, 0, 0];
        for &(c, rad, flip) in electrons {
            qe = q_mul_s3(qe, hedgehog_iso(pos[u], c, rad, flip));
        }
        let mut st = PhiState::with_pair(qp, qe, false);
        st.iso = iso_val;
        space.fabric.marks[u].state = st;
        space.fabric.marks[u].prev = st;
    }
}

fn layer_com(space: &PhiSpace, pos: &[[f64; 3]], is_electron: bool) -> [f64; 3] {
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
    if w_sum > 1e-9 {
        for c in &mut com {
            *c /= w_sum;
        }
    }
    com
}

fn halfspace_sep_x(space: &PhiSpace, pos: &[[f64; 3]]) -> f64 {
    let (mut wl, mut wr, mut cl, mut cr) = (0.0, 0.0, [0.0; 3], [0.0; 3]);
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let w = ((Q_R - space.fabric.marks[u].state.q[0]) as f64 / (2.0 * Q_R as f64)).powi(2);
        if w <= 0.02 {
            continue;
        }
        if pos[u][0] < 0.0 {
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
            let da = dist3(pos[a], target);
            let db = dist3(pos[b], target);
            da.total_cmp(&db)
        })
        .unwrap_or(0)
}

fn bznl(space: &PhiSpace, alg: &PhiAlgebra) -> (i64, i64, i64, i64) {
    let (b, z, n) = space.nucleon_charges_diff3(alg);
    let l = space.lepton_charge_diff3(alg);
    (b, z, n, l)
}

fn run_isospin_sim(
    base: &PhiSpace,
    pos: &[[f64; 3]],
    traces: &[MarkId],
    params: &IsospinWeakParams,
    seeds: (&[NucleonSeed], &[ElectronSeed]),
    use_weak: bool,
    ticks: (usize, usize, usize),
) -> PhiSpace {
    let (nucleons, electrons) = seeds;
    let (relax_ticks, dress_ticks, evolve_ticks) = ticks;
    let mut s = base.clone();
    seed_nucleons_and_electrons(&mut s, pos, nucleons, electrons);

    let mut axes = vec![
        AXIS_E2,
        AXIS_ELECTRON,
        AXIS_E4,
        AXIS_V4,
        AXIS_EM,
        AXIS_ISOSPIN,
        AXIS_DAMP,
    ];
    if use_weak {
        axes.push(AXIS_WEAK);
    }
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 97,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces.to_vec());

    let mut batch = GpuBatch::new();
    if relax_ticks > 0 {
        let mut p_rel = *params;
        p_rel.matter.nuclear.keep_bulk_q = params.matter.relax_keep_q;
        p_rel.matter.e_keep_bulk_q = params.matter.relax_keep_q;
        p_rel.matter.coul_f_q = 0;
        p_rel.iso_bias_q = 0;
        p_rel.weak_g_q = 0;
        batch.step_n_resident(&mut s.fabric, reg, &p_rel.to_algebra(), relax_ticks);
    }
    if dress_ticks > 0 {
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
        batch.step_n_resident(&mut s.fabric, reg, &alg_dress, dress_ticks);
    }
    if evolve_ticks > 0 {
        batch.step_n_resident(&mut s.fabric, reg, &params.to_algebra(), evolve_ticks);
    }
    s
}

/// Run Experiment 09B-1: neutron neutrality (`φ == 0`, zero pull on `e⁻`) vs proton (`φ > 0`, capture).
pub fn run_neutron_neutrality(cfg: &NeutronNeutralityConfig) -> NeutronNeutralityReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let p = cfg.params;
    let alg = p.to_algebra();

    // Isolated n⁰ vs isolated p⁺ potential check
    let sn_iso = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&[([0.0, 0.0, 0.0], 3.0, 0, -1)], &[]),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, 0),
    );
    let sp_iso = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&[([0.0, 0.0, 0.0], 3.0, 0, 1)], &[]),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, 0),
    );
    let n_phi_max = traces
        .iter()
        .map(|&u| sn_iso.fabric.marks[u].state.phi.abs())
        .max()
        .unwrap_or(0);
    let p_phi_max = traces
        .iter()
        .map(|&u| sp_iso.fabric.marks[u].state.phi)
        .max()
        .unwrap_or(0);

    // n⁰ + e⁻ vs p⁺ + e⁻ dynamic test
    let n_seed = [([-2.8, 0.0, 0.0], 3.0, 0, -1i8)];
    let p_seed = [([-2.8, 0.0, 0.0], 3.0, 0, 1i8)];
    let e_seed = [([2.8, 0.0, 0.0], 3.2, 0u8)];

    let sne0 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&n_seed, &e_seed),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, 0),
    );
    let d_ne_init = dist3(layer_com(&sne0, &pos, false), layer_com(&sne0, &pos, true));
    let snef = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&n_seed, &e_seed),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, cfg.evolve_ticks),
    );
    let d_ne_final = dist3(layer_com(&snef, &pos, false), layer_com(&snef, &pos, true));

    let spe0 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&p_seed, &e_seed),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, 0),
    );
    let d_pe_init = dist3(layer_com(&spe0, &pos, false), layer_com(&spe0, &pos, true));
    let spef = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&p_seed, &e_seed),
        false,
        (cfg.relax_ticks, cfg.dress_ticks, cfg.evolve_ticks),
    );
    let d_pe_final = dist3(layer_com(&spef, &pos, false), layer_com(&spef, &pos, true));

    NeutronNeutralityReport {
        n_phi_max,
        p_phi_max,
        d_ne_init,
        d_ne_final,
        d_pe_init,
        d_pe_final,
        ne_bznl: bznl(&snef, &alg),
        pe_bznl: bznl(&spef, &alg),
    }
}

/// Run Experiment 09B-2: true isotopes `²H (p+n)` vs `²He (p+p)`, `²H + e⁻`, and `⁴He (2p+2n+2e)`.
pub fn run_real_isotopes(cfg: &RealIsotopesConfig) -> RealIsotopesReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();

    let p = cfg.params;
    let alg = p.to_algebra();

    // 1. Bare deuteron ²H (p + n) vs diproton ²He (p + p) at identical separation ±3.2
    let s_2h = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&[([-3.2, 0.0, 0.0], 3.0, 0, 1), ([3.2, 0.0, 0.0], 3.0, 2, -1)], &[]),
        false,
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );
    let s_2he = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (&[([-3.2, 0.0, 0.0], 3.0, 0, 1), ([3.2, 0.0, 0.0], 3.0, 2, 1)], &[]),
        false,
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );
    let (hc_2h, _) = coulomb_energy_isospin_fabric(&s_2h.fabric, &alg);
    let (hc_2he, _) = coulomb_energy_isospin_fabric(&s_2he.fabric, &alg);

    // 2. Deuterium atom ²H + e⁻ (`B = 2, Z = 1, N = 1, L = 1`, open `1s¹` shell)
    let s_datom = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (
            &[([-2.6, 0.0, 0.0], 3.0, 0, 1), ([2.6, 0.0, 0.0], 3.0, 2, -1)],
            &[([-1.2, 0.0, 0.0], 3.5, 1)],
        ),
        false,
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    // 3. True Helium-4 atom ⁴He = 2p⁺ + 2n⁰ + 2e⁻ (`B = 4, Z = 2, N = 2, L = 2`, closed `1s²` shell)
    let r4 = 2.6;
    let s_he4 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &p,
        (
            &[
                ([r4, r4, r4], 2.9, 0, 1),
                ([r4, -r4, -r4], 2.9, 1, 1),
                ([-r4, r4, -r4], 2.9, 2, -1),
                ([-r4, -r4, r4], 2.9, 3, -1),
            ],
            &[([-2.4, 0.0, 0.0], 3.5, 1), ([2.4, 0.0, 0.0], 3.5, 2)],
        ),
        false,
        (cfg.relax_ticks, 40, cfg.evolve_ticks),
    );

    let center = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    RealIsotopesReport {
        d_2h_final: halfspace_sep_x(&s_2h, &pos),
        d_2he_final: halfspace_sep_x(&s_2he, &pos),
        hc_2h,
        hc_2he,
        h2_iso_bznl: bznl(&s_2h, &alg),
        he2_iso_bznl: bznl(&s_2he, &alg),
        d_atom_bznl: bznl(&s_datom, &alg),
        d_atom_fold: inspect_valence_fold(&s_datom, center, 6, &alg),
        he4_bznl: bznl(&s_he4, &alg),
        he4_fold: inspect_valence_fold(&s_he4, center, 6, &alg),
    }
}

/// Run Experiment 09B-3: free neutron beta decay `n⁰ → p⁺ + e⁻ + ν̄` vs bound neutron stabilization
/// in `²H = p⁺ + n⁰` under ONE identical parameter set.
pub fn run_beta_decay(cfg: &BetaDecayConfig) -> BetaDecayReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = cfg.params.to_algebra();

    // 1. Free isolated neutron `n⁰` (`φ = 0` initially -> spontaneously decays `n⁰ → p⁺ + e⁻ + ν̄`)
    let s_free0 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&[([0.0, 0.0, 0.0], 3.0, 0, -1)], &[]),
        true,
        (cfg.relax_ticks, 40, 0),
    );
    let free_init_bznl = bznl(&s_free0, &alg);
    let s_freef = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&[([0.0, 0.0, 0.0], 3.0, 0, -1)], &[]),
        true,
        (cfg.relax_ticks, 40, cfg.decay_ticks),
    );
    let free_final_bznl = bznl(&s_freef, &alg);
    // Measure outgoing neutral recoil wave energy (`|cur.qe - prev.qe|` + `|cur.iso - prev.iso|`) outside core `r > 5`
    let mut wave_sum = 0.0f64;
    let mut free_phi_final_max = 0i32;
    for &u in &traces {
        let mk = &s_freef.fabric.marks[u];
        if mk.state.phi > free_phi_final_max {
            free_phi_final_max = mk.state.phi;
        }
        let r = dist3(pos[u], [0.0, 0.0, 0.0]);
        if r > 5.0 {
            let mut dv2 = 0.0f64;
            for c in 0..4 {
                let d = (mk.state.qe[c] - mk.prev.qe[c]) as f64;
                dv2 += d * d;
            }
            let di = (mk.state.iso - mk.prev.iso) as f64;
            wave_sum += (dv2 + di * di).sqrt() / Q_R as f64;
        }
    }

    // 2. Bound neutron inside `²H = p⁺ + n⁰` (`φ > 0` from neighbor proton -> `-∂H_coul/∂iso < 0` blocks decay!)
    let bound_nuc = [([-2.4, 0.0, 0.0], 3.0, 0, 1i8), ([2.4, 0.0, 0.0], 3.0, 2, -1i8)];
    let s_bound0 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&bound_nuc, &[]),
        true,
        (cfg.relax_ticks, 40, 0),
    );
    let bound_init_bznl = bznl(&s_bound0, &alg);
    let s_boundf = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&bound_nuc, &[]),
        true,
        (cfg.relax_ticks, 40, cfg.decay_ticks),
    );
    let bound_final_bznl = bznl(&s_boundf, &alg);

    // 3. Bare alpha nucleus `⁴He²⁺ = 2p⁺ + 2n⁰` under the EXACT same `AXIS_WEAK` (`iso_bias_q, weak_g_q`).
    //    (Note: in full atomic `⁴He` at finite `r_e/r_p ≈ 1.2`, overlapping `1s²` electrons screen
    //    `φ_p` at the core; bare `⁴He²⁺` directly tests nuclear Coulomb stabilization of 2 neutrons.)
    let r4 = 2.4;
    let he4_nuc = [
        ([r4, r4, r4], 2.9, 0, 1i8),
        ([r4, -r4, -r4], 2.9, 1, 1i8),
        ([-r4, r4, -r4], 2.9, 2, -1i8),
        ([-r4, -r4, r4], 2.9, 3, -1i8),
    ];
    let s_he4_0 = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&he4_nuc, &[]),
        true,
        (cfg.relax_ticks, 40, 0),
    );
    let he4_init_bznl = bznl(&s_he4_0, &alg);
    let s_he4_f = run_isospin_sim(
        &base,
        &pos,
        &traces,
        &cfg.params,
        (&he4_nuc, &[]),
        true,
        (cfg.relax_ticks, 40, cfg.decay_ticks),
    );
    let he4_final_bznl = bznl(&s_he4_f, &alg);

    BetaDecayReport {
        free_init_bznl,
        free_final_bznl,
        free_recoil_wave: wave_sum,
        free_phi_final_max,
        bound_init_bznl,
        bound_final_bznl,
        he4_init_bznl,
        he4_final_bznl,
    }
}
