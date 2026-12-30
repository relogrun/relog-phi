//! Axis identifiers, trace state (`PhiState`), difference bundle (`S3Diff`),
//! configuration structs (`FieldConfig`, `TopoConfig`), and `PhiAlgebra` parameter layout.
//!
//! Hard invariant: ZERO floating-point types (`f32`/`f64`) and ZERO spatial coordinates.

use relog_dc::{AxisId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::math::{Q_R, Q_SCALE, isqrt_u128};

/// `E₂` 2-ary neighbor coupling (waves, tension).
pub const AXIS_E2: AxisId = 1;
/// `E₄` 3-ary alternating stiffness on triples (Skyrme term).
pub const AXIS_E4: AxisId = 2;
/// `diff3` 4-ary signed Brouwer topological charge `B ∈ ℤ`.
pub const AXIS_CHARGE_B: AxisId = 3;
/// Local bulk damping via retention (`cur.q - prev.q`).
pub const AXIS_DAMP: AxisId = 4;
/// Fold invariant axis checking core integrity (`B` + stability).
pub const AXIS_CORE_INTEGRITY: AxisId = 5;
/// Coarse `SO(3)` rotation observer (`R(q) = R(-q)`, blind to the `±1` spinor sign).
pub const AXIS_SO3: AxisId = 7;
/// Fine `SU(2)` spinor observer (`720°` double cover distinguishing `+I` from `-I`).
pub const AXIS_SPINOR: AxisId = 8;
/// Optional `S¹` / `SO(2)` planar fiber restriction (`q2 = q3 = 0`) for 2D spin controls.
pub const AXIS_S1_PLANAR: AxisId = 9;
/// Oriented `U(1)` gauge connection & Maxwell channel on 2-ary holds (`A_e`, retention `E_e`, 3-ary flux `B_t`).
pub const AXIS_U1: AxisId = 10;
/// On-site nuclear potential axis (`m_π` pion mass tail + Lightly Bound Skyrme `V₄ = μ(1 - q₀/R)⁴`).
pub const AXIS_V4: AxisId = 11;
/// Second light electronic/leptonic `S³_e` layer (`qe`), coupled with opposite sign `-A_e` to `AXIS_U1`.
pub const AXIS_ELECTRON: AxisId = 12;
/// `diff3` 4-ary signed Brouwer topological lepton charge `L ∈ ℤ` on the electronic layer `S³_e`.
pub const AXIS_CHARGE_L: AxisId = 13;
/// Native `Fold` observer for atomic/molecular shell closure (even paired `L > 0` vs open valence remainder).
pub const AXIS_VALENCE: AxisId = 14;
/// Scalar 4-potential `φ = A₀` (`PhiState::phi`) coupled via 4-ary `diff3_feedback` (`±φ · det4`).
pub const AXIS_COULOMB: AxisId = 15;
/// Weak isospin `I₃` (`PhiState::iso ∈ [-Q_R, +Q_R]`, `+Q_R = p⁺`, `-Q_R = n⁰`, `Q = (1 + iso/Q_R)/2 · B`).
pub const AXIS_ISOSPIN: AxisId = 16;
/// Local chiral weak hinge (`n⁰ → p⁺ + e⁻ + ν̄`), coupling `Δiso > 0` directly from `S³_p` into `S³_e`.
pub const AXIS_WEAK: AxisId = 17;
/// Pre-manifested indivisible quantum differentiation on `HoldKind::Latent` (`g²(0) = 0`, photoeffect).
pub const AXIS_QUANTUM: AxisId = 18;
/// Spin-1/2 `S³` Hopf projection & 2-partner `HoldKind::Latent` entanglement (`ER = EPR` / Bell CHSH).
pub const AXIS_BELL: AxisId = 19;


/// Trace state stored inside `relog_dc::Fabric<PhiState>`.
///
/// Notice there is NO velocity vector `v` and NO coordinate/growth metadata:
/// wave and soliton inertia is computed directly from `relog-dc` retention (`cur.q - prev.q`,
/// `cur.qe - prev.qe`, `cur.phi - prev.phi`). In two-layer proto-chemistry (`AXIS_ELECTRON`),
/// `q` carries the heavy nuclear/baryonic `S³_p` fiber, `qe` carries the light electronic/leptonic
/// `S³_e` fiber, and `phi` carries the scalar 4-potential `A₀` (`AXIS_COULOMB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiState {
    pub q: [i32; 4],
    pub qe: [i32; 4],
    /// Scalar 4-potential `φ = A₀` (active on `AXIS_COULOMB`, `0` at rest).
    pub phi: i32,
    /// Weak isospin `I₃` (`+Q_R` = proton `p⁺`, `-Q_R` = neutron `n⁰`, `0` at rest, active on `AXIS_ISOSPIN`).
    pub iso: i32,
    /// Pre-existing local readiness margin for `HoldKind::Latent` differentiation (`0` = inactive trace).
    pub q_debt: i64,
    /// Count of indivisible quanta differentiated/absorbed on this trace (`AXIS_QUANTUM`).
    pub q_clicks: i32,
    /// Local steady-state accumulators for `∑ E²` (`q_sum_f`) and `∑ (ΔE)²` (`q_sum_df`) on
    /// incident 2-ary holds: exact gauge- and amplitude-independent wave frequency
    /// `ω_q = isqrt(4096² · ∑(ΔE)² / ∑E²) = 4096 · |2 sin(ω/2)|`.
    pub q_sum_f: i64,
    pub q_sum_df: i64,
    pub q_flux_ticks: u32,
    /// Analyzer angle `θ` in Q16 radians for spin-1/2 `S³` measurement (`AXIS_BELL`).
    pub bell_axis_q: i32,
    /// Manifested spin-1/2 measurement outcome (`0` = unmeasured, `+1` or `-1` = resolved, `AXIS_BELL`).
    pub bell_outcome: i8,
    pub pinned: bool,
    /// Protected from `Merge` collapse (e.g. wave source or detector traces).
    pub protected: bool,
}

impl Default for PhiState {
    fn default() -> Self {
        Self::rest()
    }
}

impl PhiState {
    #[inline]
    pub const fn rest() -> Self {
        Self {
            q: [Q_R, 0, 0, 0],
            qe: [Q_R, 0, 0, 0],
            phi: 0,
            iso: 0,
            q_debt: 0,
            q_clicks: 0,
            q_sum_f: 0,
            q_sum_df: 0,
            q_flux_ticks: 0,
            bell_axis_q: 0,
            bell_outcome: 0,
            pinned: false,
            protected: false,
        }
    }

    #[inline]
    pub const fn with_q(q: [i32; 4], pinned: bool) -> Self {
        Self {
            q,
            qe: [Q_R, 0, 0, 0],
            phi: 0,
            iso: 0,
            q_debt: 0,
            q_clicks: 0,
            q_sum_f: 0,
            q_sum_df: 0,
            q_flux_ticks: 0,
            bell_axis_q: 0,
            bell_outcome: 0,
            pinned,
            protected: false,
        }
    }

    #[inline]
    pub const fn with_pair(q: [i32; 4], qe: [i32; 4], pinned: bool) -> Self {
        Self {
            q,
            qe,
            phi: 0,
            iso: 0,
            q_debt: 0,
            q_clicks: 0,
            q_sum_f: 0,
            q_sum_df: 0,
            q_flux_ticks: 0,
            bell_axis_q: 0,
            bell_outcome: 0,
            pinned,
            protected: false,
        }
    }
}

/// Difference carrier in `Δ` for `PhiAlgebra` (`dp` for `S³_p`, `de` for `S³_e`,
/// `dphi` for `φ`, `diso` for `iso`, `fc_p`/`fc_e`/`f_iso` for 4-ary variational Coulomb forces).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct S3Diff {
    pub dp: [i64; 4],
    pub de: [i64; 4],
    pub dphi: i64,
    pub diso: i64,
    pub fc_p: [i64; 4],
    pub fc_e: [i64; 4],
    pub f_iso: i64,
}

fn default_stiffness_q() -> i32 {
    1536
}

fn default_keep_bulk_q() -> i32 {
    Q_SCALE
}

/// Integer parameters for the `S³` field (`E₂` wave term + optional `E₄` Skyrme stabilizer
/// + optional local rest mass `m_π` & `V₄` nuclear potential).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldConfig {
    #[serde(default = "default_stiffness_q")]
    pub stiffness_q: i32,
    #[serde(default)]
    pub skyrme_q: i32,
    #[serde(default = "default_keep_bulk_q")]
    pub keep_bulk_q: i32,
    /// Local rest attraction `m_π²` (`f_π[0] = pion_m_q` on `AXIS_V4`).
    #[serde(default)]
    pub pion_m_q: i32,
    /// Lightly Bound Skyrme potential `V₄` gain `μ₄` in Q16 units (`AXIS_V4`).
    #[serde(default)]
    pub v4_q: i32,
}

impl Default for FieldConfig {
    fn default() -> Self {
        Self {
            stiffness_q: default_stiffness_q(),
            skyrme_q: 0,
            keep_bulk_q: default_keep_bulk_q(),
            pion_m_q: 0,
            v4_q: 0,
        }
    }
}

impl FieldConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(16..=4096).contains(&self.stiffness_q) {
            return Err(format!("stiffness_q must be 16..=4096, got {}", self.stiffness_q));
        }
        if !(0..=32_000).contains(&self.skyrme_q) {
            return Err(format!("skyrme_q must be 0..=32000, got {}", self.skyrme_q));
        }
        if !(2048..=4096).contains(&self.keep_bulk_q) {
            return Err(format!("keep_bulk_q must be 2048..=4096, got {}", self.keep_bulk_q));
        }
        if !(0..=4096).contains(&self.pion_m_q) {
            return Err(format!("pion_m_q must be 0..=4096, got {}", self.pion_m_q));
        }
        if !(0..=4096).contains(&self.v4_q) {
            return Err(format!("v4_q must be 0..=4096, got {}", self.v4_q));
        }
        Ok(())
    }
}

/// Unified `DistinctionAlgebra<PhiState>` driving the entire automaton inside `relog-dc`:
/// closed-sphere unfolding (`diff1 + Split`), `S³` waves and Skyrme `E₄` (`AXIS_E2`, `AXIS_E4`),
/// `U(1)` gauge channel (`AXIS_U1`), live metric `Split`/`Merge`, and vertical `Fold / Lift / Unfold / Revise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiAlgebra {
    /// Pairwise `E₂` stiffness in units of `1 / Q_SCALE`.
    pub stiffness_q: i32,
    /// 3-ary `E₄` Skyrme coupling in units of `1 / Q_SCALE`.
    pub skyrme_q: i32,
    /// Bulk retention keep factor (`Q_SCALE` = lossless, `< Q_SCALE` = damped).
    pub keep_bulk_q: i32,
    /// Retention kinetic-energy threshold (`ke_pair >> 16 <= merge_ke_th`) for `Merge` eligibility.
    pub merge_ke_th: i64,
    /// `U(1)` magnetic curl stiffness `c²_em` in units of `1 / Q_SCALE` (active on `AXIS_U1`).
    pub em_c2_q: i32,
    /// `U(1)` 3-ary holonomy retention damping `γ / Q_SCALE` (preserves `div E = ρ` bit-for-bit).
    pub em_damp_q: i32,
    /// `S³ -> U(1)` gauge-invariant Noether current coupling `g² / Q_SCALE`.
    pub em_g_q: i32,
    /// Pion mass coupling `m_π²` in Q16 acceleration units (`f_π[0] = pion_m_q` on `AXIS_V4`).
    pub pion_m_q: i32,
    /// Lightly Bound Skyrme potential `V₄` gain `μ₄` in Q16 units on `((1 - q₀/R)/2)⁴` (`AXIS_V4`).
    pub v4_q: i32,
    /// Electronic `S³_e` pairwise `E₂` stiffness in units of `1 / Q_SCALE` (`AXIS_ELECTRON`).
    pub e_stiffness_q: i32,
    /// Electronic `S³_e` 3-ary `E₄` Skyrme coupling in units of `1 / Q_SCALE` (`AXIS_ELECTRON`).
    pub e_skyrme_q: i32,
    /// Electronic `S³_e` retention keep factor (`Q_SCALE` = lossless, `< Q_SCALE` = damped).
    pub e_keep_bulk_q: i32,
    /// Electronic `S³_e` rest attraction `m_e²` in Q16 acceleration units (`AXIS_V4`).
    pub e_pion_m_q: i32,
    /// Electronic `S³_e` potential `V₄` gain in Q16 units (`AXIS_V4`).
    pub e_v4_q: i32,
    /// `S³_e -> U(1)` gauge-invariant Noether current coupling `g_e² / Q_SCALE` (enters with `-J_L`).
    pub em_ge_q: i32,
    /// Scalar 4-potential `φ = A₀` wave stiffness `c²_φ / Q_SCALE` (`AXIS_COULOMB`).
    pub coul_c2_q: i32,
    /// Scalar 4-potential `φ` radiative damping `γ_φ / Q_SCALE` (`AXIS_COULOMB`).
    pub coul_damp_q: i32,
    /// Optional infrared Yukawa mass `m²_φ / Q_SCALE` (bounds `φ` for net-charged isolated systems on closed `S³`).
    pub coul_m2_q: i32,
    /// 4-ary topological charge `det4 -> φ` source gain `g_φ / Q_SCALE` (`AXIS_COULOMB`).
    pub coul_g_q: i32,
    /// 4-ary variational Coulomb force `±φ · cof(det4) -> S³` gain `f_φ / Q_SCALE` (`AXIS_COULOMB`).
    pub coul_f_q: i32,
    /// Weak isospin 2-ary alignment stiffness `k_iso / Q_SCALE` (`AXIS_ISOSPIN`).
    pub iso_k_q: i32,
    /// Weak isospin retention keep factor (`Q_SCALE` = lossless, `< Q_SCALE` = damped).
    pub iso_keep_q: i32,
    /// Local bistable proton/neutron double-well gain inside nuclear cores (`AXIS_ISOSPIN`).
    pub iso_well_q: i32,
    /// Bare neutron–proton mass-gap bias (`m_n > m_p`) favoring `+Q_R` proton when free (`AXIS_ISOSPIN`).
    pub iso_bias_q: i32,
    /// Local chiral weak hinge gain (`n⁰ → p⁺ + e⁻ + ν̄`, `AXIS_WEAK`).
    pub weak_g_q: i32,
    /// Right bit-shift scaling local incident `U(1)` flux into `PhiState::q_debt` (`AXIS_QUANTUM`).
    pub q_flux_shift: u32,
    /// Re-arm readiness margin added to `winner.q_debt` after consuming a latent hold (`AXIS_QUANTUM`).
    pub q_rearm: i64,
    /// Photoelectric work-function threshold `W`: latent holds with `val < q_work_fn` cannot resolve.
    pub q_work_fn: i64,
    /// Electronic `S³_e` recoil kick gain (`dv = isqrt((val - W) * q_kick_scale)`, `ΔKE ∝ ħω - W`).
    pub q_kick_scale: i64,
    /// Optional warmup ticks of incident `U(1)` flux skipped before accumulating steady `ω_q` (`AXIS_QUANTUM`).
    pub q_warmup_ticks: u32,
    /// Minimum incident flux ticks required before frequency-thresholded `AXIS_QUANTUM` can fire.
    pub q_ready_ticks: u32,
}

impl PhiAlgebra {
    #[inline]
    pub const fn from_config(cfg: FieldConfig) -> Self {
        Self {
            stiffness_q: cfg.stiffness_q,
            skyrme_q: cfg.skyrme_q,
            keep_bulk_q: cfg.keep_bulk_q,
            merge_ke_th: 0,
            em_c2_q: 0,
            em_damp_q: 0,
            em_g_q: 0,
            pion_m_q: cfg.pion_m_q,
            v4_q: cfg.v4_q,
            e_stiffness_q: 0,
            e_skyrme_q: 0,
            e_keep_bulk_q: Q_SCALE,
            e_pion_m_q: 0,
            e_v4_q: 0,
            em_ge_q: 0,
            coul_c2_q: 0,
            coul_damp_q: 0,
            coul_m2_q: 0,
            coul_g_q: 0,
            coul_f_q: 0,
            iso_k_q: 0,
            iso_keep_q: Q_SCALE,
            iso_well_q: 0,
            iso_bias_q: 0,
            weak_g_q: 0,
            q_flux_shift: 16,
            q_rearm: 0,
            q_work_fn: 0,
            q_kick_scale: 0,
            q_warmup_ticks: 0,
            q_ready_ticks: 0,
        }
    }

    #[inline]
    pub const fn with_quantum(
        mut self,
        q_flux_shift: u32,
        q_rearm: i64,
        q_work_fn: i64,
        q_kick_scale: i64,
    ) -> Self {
        self.q_flux_shift = q_flux_shift;
        self.q_rearm = q_rearm;
        self.q_work_fn = q_work_fn;
        self.q_kick_scale = q_kick_scale;
        self
    }

    #[inline]
    pub const fn with_quantum_windows(
        mut self,
        q_warmup_ticks: u32,
        q_ready_ticks: u32,
    ) -> Self {
        self.q_warmup_ticks = q_warmup_ticks;
        self.q_ready_ticks = q_ready_ticks;
        self
    }

    #[inline]
    pub const fn with_isospin(
        mut self,
        iso_k_q: i32,
        iso_keep_q: i32,
        iso_well_q: i32,
        iso_bias_q: i32,
        weak_g_q: i32,
    ) -> Self {
        self.iso_k_q = iso_k_q;
        self.iso_keep_q = iso_keep_q;
        self.iso_well_q = iso_well_q;
        self.iso_bias_q = iso_bias_q;
        self.weak_g_q = weak_g_q;
        self
    }

    #[inline]
    pub const fn with_coulomb(
        mut self,
        coul_c2_q: i32,
        coul_damp_q: i32,
        coul_m2_q: i32,
        coul_g_q: i32,
        coul_f_q: i32,
    ) -> Self {
        self.coul_c2_q = coul_c2_q;
        self.coul_damp_q = coul_damp_q;
        self.coul_m2_q = coul_m2_q;
        self.coul_g_q = coul_g_q;
        self.coul_f_q = coul_f_q;
        self
    }

    #[inline]
    pub const fn with_u1(mut self, em_c2_q: i32, em_damp_q: i32, em_g_q: i32) -> Self {
        self.em_c2_q = em_c2_q;
        self.em_damp_q = em_damp_q;
        self.em_g_q = em_g_q;
        self
    }

    #[inline]
    pub const fn with_potential(mut self, pion_m_q: i32, v4_q: i32) -> Self {
        self.pion_m_q = pion_m_q;
        self.v4_q = v4_q;
        self
    }

    #[inline]
    pub const fn with_electron(
        mut self,
        e_stiffness_q: i32,
        e_skyrme_q: i32,
        e_keep_bulk_q: i32,
        e_pion_m_q: i32,
        e_v4_q: i32,
        em_ge_q: i32,
    ) -> Self {
        self.e_stiffness_q = e_stiffness_q;
        self.e_skyrme_q = e_skyrme_q;
        self.e_keep_bulk_q = e_keep_bulk_q;
        self.e_pion_m_q = e_pion_m_q;
        self.e_v4_q = e_v4_q;
        self.em_ge_q = em_ge_q;
        self
    }

    #[inline]
    pub const fn with_merge_ke_th(mut self, merge_ke_th: i64) -> Self {
        self.merge_ke_th = merge_ke_th;
        self
    }
}

fn default_split_th() -> i64 {
    600
}
fn default_merge_th() -> i64 {
    2
}
fn default_split_cap() -> usize {
    48
}
fn default_merge_cap() -> usize {
    24
}
fn default_max_deg() -> usize {
    26
}
fn default_topo_max_nodes() -> usize {
    40_000
}

/// Integer parameters for field-driven `Split` / `Merge` feedback on `Fabric<PhiState>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TopoConfig {
    #[serde(default)]
    pub allow_split: bool,
    #[serde(default)]
    pub allow_merge: bool,
    #[serde(default = "default_split_th")]
    pub split_th: i64,
    #[serde(default = "default_merge_th")]
    pub merge_th: i64,
    #[serde(default = "default_split_cap")]
    pub split_cap: usize,
    #[serde(default = "default_merge_cap")]
    pub merge_cap: usize,
    #[serde(default = "default_max_deg")]
    pub max_deg: usize,
    #[serde(default = "default_topo_max_nodes")]
    pub max_nodes: usize,
    /// Optional lower trace-count floor (`0` = unbounded) preserving baseline volume under `Merge`.
    #[serde(default)]
    pub min_nodes: usize,
    /// Block any `Split` that would destroy `>10%` of local `diff2` area (`relog-dc` `9/10` guard).
    #[serde(default)]
    pub preserve_diff2: bool,
}

impl TopoConfig {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.allow_split || self.allow_merge
    }

    /// Map `TopoConfig` thresholds and caps directly onto a `relog_dc::RegimeSpec`
    /// so `Split` and `Merge` execute natively inside `Fabric::step_regime`.
    pub fn apply_to_regime(&self, spec: &mut RegimeSpec, shuffle_seed: u64) {
        spec.allow_split = self.allow_split;
        spec.allow_merge = self.allow_merge;
        spec.preserve_diff2 = self.preserve_diff2;
        spec.split_cap = self.split_cap;
        spec.merge_cap = self.merge_cap;
        spec.max_traces = self.max_nodes;
        spec.min_traces = self.min_nodes;
        spec.max_degree = self.max_deg;
        // 3D simplicial interior edge requires a >=3-vertex link ring (`S¹`), preventing
        // degenerate `deg = 4` 2D hinge ladders during coupled `Split`.
        spec.split_min_common = 3;
        spec.merge_max_extra = if self.allow_merge { Some(1) } else { None };
        // Exact equivalence: `(|dq|² >> 16) >= split_th`  <=>  `|dq| > isqrt(split_th << 16) - 1`.
        let split_mag = isqrt_u128((self.split_th.max(1) as u128) << 16) as i64;
        spec.hold_limit = split_mag.saturating_sub(1);
        // Exact equivalence: `(|dq|² >> 16) <= merge_th`  <=>  `|dq| < isqrt((merge_th + 1) << 16)`.
        spec.merge_floor = if self.allow_merge {
            isqrt_u128(((self.merge_th.max(0) as u128) + 1) << 16) as i64
        } else {
            0
        };
        if spec.shuffle_seed == 0 && shuffle_seed != 0 {
            spec.shuffle_seed = shuffle_seed;
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.split_th < 1 {
            return Err(format!("topo.split_th must be >= 1, got {}", self.split_th));
        }
        if self.merge_th < 0 {
            return Err(format!("topo.merge_th must be >= 0, got {}", self.merge_th));
        }
        if self.split_cap > 2000 {
            return Err(format!("topo.split_cap must be <= 2000, got {}", self.split_cap));
        }
        if self.merge_cap > 2000 {
            return Err(format!("topo.merge_cap must be <= 2000, got {}", self.merge_cap));
        }
        if !(8..=48).contains(&self.max_deg) {
            return Err(format!("topo.max_deg must be 8..=48, got {}", self.max_deg));
        }
        if self.max_nodes > 150_000 {
            return Err(format!("topo.max_nodes must be <= 150000, got {}", self.max_nodes));
        }
        Ok(())
    }
}

impl Default for PhiAlgebra {
    fn default() -> Self {
        Self {
            stiffness_q: 2048,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            merge_ke_th: 0,
            em_c2_q: 0,
            em_damp_q: 0,
            em_g_q: 0,
            pion_m_q: 0,
            v4_q: 0,
            e_stiffness_q: 0,
            e_skyrme_q: 0,
            e_keep_bulk_q: Q_SCALE,
            e_pion_m_q: 0,
            e_v4_q: 0,
            em_ge_q: 0,
            coul_c2_q: 0,
            coul_damp_q: 0,
            coul_m2_q: 0,
            coul_g_q: 0,
            coul_f_q: 0,
            iso_k_q: 0,
            iso_keep_q: Q_SCALE,
            iso_well_q: 0,
            iso_bias_q: 0,
            weak_g_q: 0,
            q_flux_shift: 16,
            q_rearm: 0,
            q_work_fn: 0,
            q_kick_scale: 0,
            q_warmup_ticks: 0,
            q_ready_ticks: 0,
        }
    }
}
