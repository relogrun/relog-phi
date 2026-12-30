//! Unified integer parameter passport (`ModelParams`) and canonical presets (`ModelPreset`)
//! for all verified `relog-phi` physical regimes (`01`–`12`).
//!
//! Hard invariant: ZERO floating-point types (`f32`/`f64`) and ZERO spatial coordinates.
//! Every preset compiles directly into the single engine algebra [`PhiAlgebra`] and a
//! `relog-dc` [`RegimeSpec`] with zero runtime overhead.

use relog_dc::{AxisId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::math::Q_SCALE;
use crate::core::state::{
    AXIS_BELL, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_QUANTUM,
    AXIS_V4, AXIS_WEAK, FieldConfig, PhiAlgebra, TopoConfig,
};

/// Heavy baryonic `S³_p` field parameters (`AXIS_E2`, optional `AXIS_E4`, `AXIS_DAMP`, `AXIS_V4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaryonParams {
    /// Enable `S³_p` trace evolution (`AXIS_E2`).
    pub enabled: bool,
    /// Pairwise `E₂` stiffness in units of `1 / 4096`.
    pub stiffness_q: i32,
    /// 3-ary `E₄` Skyrme coupling in units of `1 / 4096` (`0` = pure waves without Skyrme core).
    pub skyrme_q: i32,
    /// Bulk retention keep factor (`4096` = lossless, `< 4096` = damped).
    pub keep_bulk_q: i32,
    /// Pion mass coupling `m_π²` in Q16 acceleration units (`AXIS_V4`).
    pub pion_m_q: i32,
    /// Lightly Bound Skyrme potential `V₄` gain `μ₄` in Q16 units (`AXIS_V4`).
    pub v4_q: i32,
}

impl Default for BaryonParams {
    fn default() -> Self {
        Self {
            enabled: true,
            stiffness_q: 2048,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            pion_m_q: 0,
            v4_q: 0,
        }
    }
}

impl BaryonParams {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            stiffness_q: 0,
            skyrme_q: 0,
            keep_bulk_q: Q_SCALE,
            pion_m_q: 0,
            v4_q: 0,
        }
    }

    pub const fn to_field_config(&self) -> FieldConfig {
        FieldConfig {
            stiffness_q: self.stiffness_q,
            skyrme_q: self.skyrme_q,
            keep_bulk_q: self.keep_bulk_q,
            pion_m_q: self.pion_m_q,
            v4_q: self.v4_q,
        }
    }
}

/// Unified covariant electromagnetic 4-potential `(φ, A_e)` (`AXIS_EM`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmParams {
    /// Enable unified electromagnetic field `(φ, A_e)` (`E = -ΔA - ∇φ`, `B = curl A`).
    pub enabled: bool,
    /// Unified wave stiffness `c²_em / 4096` (3-ary curl uses `em_c2_q`; 0-ary `φ` and `div A`
    /// use the calibrated simplicial Hodge ratio `em_c2_q / 4` so all modes share one light speed `c`).
    pub em_c2_q: i32,
    /// Gauge curvature/divergence retention damping `γ_em / 4096` (`0` bias on static fields).
    pub em_damp_q: i32,
    /// Optional minimal `U(1)` phase-transport current coupling `g² / 4096` (Aharonov–Bohm / `08`).
    pub em_g_q: i32,
    /// Scalar potential `φ` radiative damping `γ_φ / 4096`.
    pub coul_damp_q: i32,
    /// Optional infrared Yukawa screening mass `m²_φ / 4096`.
    pub coul_m2_q: i32,
    /// 4-ary topological 4-current `(ρ_Q, J_Q)` source gain `g_Q / 4096`.
    pub coul_g_q: i32,
    /// 4-ary unified variational Lorentz force `q(E + v × B)` gain `f_Q / 4096`.
    pub coul_f_q: i32,
}

/// Light electronic/leptonic `S³_e` layer (`AXIS_ELECTRON`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectronParams {
    /// Enable second `S³_e` layer (`PhiState::qe`).
    pub enabled: bool,
    /// Electronic `E₂` stiffness in units of `1 / 4096`.
    pub e_stiffness_q: i32,
    /// Electronic `E₄` Skyrme coupling in units of `1 / 4096`.
    pub e_skyrme_q: i32,
    /// Electronic retention keep factor (`4096` = lossless, `< 4096` = damped).
    pub e_keep_bulk_q: i32,
    /// Electronic rest attraction `m_e²` in Q16 units (`AXIS_V4`).
    pub e_pion_m_q: i32,
    /// Electronic `V₄` potential gain in Q16 units (`AXIS_V4`).
    pub e_v4_q: i32,
    /// `S³_e -> U(1)` Noether current coupling `g_e² / 4096` (opposite sign `-J_L`).
    pub em_ge_q: i32,
}

impl Default for ElectronParams {
    fn default() -> Self {
        Self {
            enabled: false,
            e_stiffness_q: 0,
            e_skyrme_q: 0,
            e_keep_bulk_q: Q_SCALE,
            e_pion_m_q: 0,
            e_v4_q: 0,
            em_ge_q: 0,
        }
    }
}

/// Weak isospin doublet `(p⁺, n⁰)` and chiral weak hinge (`AXIS_ISOSPIN`, `AXIS_WEAK`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeakIsospinParams {
    /// Enable weak isospin field `PhiState::iso ∈ [-Q_R, +Q_R]` (`AXIS_ISOSPIN`).
    pub enabled: bool,
    /// Enable chiral weak hinge `n⁰ -> p⁺ + e⁻ + ν̄` (`AXIS_WEAK`).
    pub weak_enabled: bool,
    /// 2-ary alignment stiffness `k_iso / 4096`.
    pub iso_k_q: i32,
    /// Retention keep factor (`4096` = lossless, `< 4096` = damped).
    pub iso_keep_q: i32,
    /// Local bistable proton/neutron double-well gain inside nuclear cores.
    pub iso_well_q: i32,
    /// Bare neutron–proton mass-gap bias (`m_n > m_p`) favoring `+Q_R` proton when free.
    pub iso_bias_q: i32,
    /// Local chiral weak hinge gain (`Δiso > 0 -> S³_e`).
    pub weak_g_q: i32,
}

impl Default for WeakIsospinParams {
    fn default() -> Self {
        Self {
            enabled: false,
            weak_enabled: false,
            iso_k_q: 0,
            iso_keep_q: Q_SCALE,
            iso_well_q: 0,
            iso_bias_q: 0,
            weak_g_q: 0,
        }
    }
}

/// Pre-metric differentiation on `HoldKind::Latent` (`AXIS_QUANTUM`, `AXIS_BELL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantumParams {
    /// Enable single-quantum differentiation (`g²(0) = 0`, photoelectric threshold, `AXIS_QUANTUM`).
    pub quantum_enabled: bool,
    /// Enable 2-partner spin-1/2 Hopf entanglement (`ER = EPR` / CHSH, `AXIS_BELL`).
    pub bell_enabled: bool,
    /// Right bit-shift scaling local incident `U(1)` flux into `PhiState::q_debt`.
    pub q_flux_shift: u32,
    /// Re-arm readiness margin added after resolving a latent hold.
    pub q_rearm: i64,
    /// Photoelectric work-function threshold `W` (in `ω_q` units).
    pub q_work_fn: i64,
    /// Electronic recoil kick gain (`dv = isqrt((ω_q - W) * q_kick_scale)`).
    pub q_kick_scale: i64,
    /// Warmup ticks skipped before accumulating steady `ω_q`.
    pub q_warmup_ticks: u32,
    /// Minimum incident flux ticks required before frequency-thresholded resolution.
    pub q_ready_ticks: u32,
}

impl Default for QuantumParams {
    fn default() -> Self {
        Self {
            quantum_enabled: false,
            bell_enabled: false,
            q_flux_shift: 16,
            q_rearm: 0,
            q_work_fn: 0,
            q_kick_scale: 0,
            q_warmup_ticks: 0,
            q_ready_ticks: 0,
        }
    }
}

/// Complete grouped parameter passport for one `relog-phi` physical regime.
///
/// Maps 1-to-1 onto [`PhiAlgebra`], [`TopoConfig`], and `relog_dc::RegimeSpec` without adding
/// any floating-point numbers, coordinates, or runtime indirection to the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelParams {
    pub baryon: BaryonParams,
    pub em: EmParams,
    pub electron: ElectronParams,
    pub weak: WeakIsospinParams,
    pub quantum: QuantumParams,
    pub topo: TopoConfig,
    /// Retention kinetic-energy threshold (`ke_pair >> 16 <= merge_ke_th`) for `Merge` eligibility.
    pub merge_ke_th: i64,
}

impl ModelParams {
    /// Validate integer bounds across all enabled physical blocks.
    pub fn validate(&self) -> Result<(), String> {
        if self.topo.is_active() {
            self.topo.validate()?;
        }
        if self.baryon.enabled {
            self.baryon.to_field_config().validate()?;
        }
        if self.em.enabled {
            if self.em.em_c2_q < 0
                || self.em.em_damp_q < 0
                || self.em.em_g_q < 0
                || self.em.coul_damp_q < 0
                || self.em.coul_m2_q < 0
                || self.em.coul_g_q < 0
                || self.em.coul_f_q < 0
            {
                return Err("EM parameters must be >= 0".into());
            }
            let has_phase_j = self.em.em_g_q != 0 || (self.electron.enabled && self.electron.em_ge_q != 0);
            let has_quad_em = self.em.coul_g_q != 0 || self.em.coul_f_q != 0;
            if has_phase_j && has_quad_em {
                return Err(
                    "cannot mix minimal U(1) phase current (em_g_q/em_ge_q) with 4-ary topological 4-current (coul_g_q/coul_f_q)"
                        .into(),
                );
            }
        }
        if self.electron.enabled {
            if self.electron.e_stiffness_q <= 0 || self.electron.e_skyrme_q < 0 {
                return Err("electronic stiffness must be > 0 and skyrme >= 0".into());
            }
            if !(1..=Q_SCALE).contains(&self.electron.e_keep_bulk_q) {
                return Err(format!(
                    "e_keep_bulk_q out of range: {}",
                    self.electron.e_keep_bulk_q
                ));
            }
            if self.electron.e_pion_m_q < 0
                || self.electron.e_v4_q < 0
                || self.electron.em_ge_q < 0
            {
                return Err("electronic potential and EM coupling must be >= 0".into());
            }
        }
        if self.weak.enabled {
            if self.weak.iso_k_q < 0
                || self.weak.iso_well_q < 0
                || self.weak.iso_bias_q < 0
                || self.weak.weak_g_q < 0
            {
                return Err("isospin/weak parameters must be >= 0".into());
            }
            if !(1..=Q_SCALE).contains(&self.weak.iso_keep_q) {
                return Err(format!("iso_keep_q out of range: {}", self.weak.iso_keep_q));
            }
        }
        if self.weak.weak_enabled && !self.weak.enabled {
            return Err("weak_enabled requires weak.enabled (AXIS_ISOSPIN)".into());
        }
        if self.weak.weak_enabled && !self.electron.enabled {
            return Err("weak_enabled requires electron.enabled (AXIS_ELECTRON)".into());
        }
        if self.quantum.quantum_enabled && self.quantum.bell_enabled {
            return Err("quantum_enabled and bell_enabled cannot be combined in one regime".into());
        }
        if self.quantum.q_flux_shift > 30
            || self.quantum.q_rearm < 0
            || self.quantum.q_work_fn < 0
            || self.quantum.q_kick_scale < 0
        {
            return Err("quantum latent parameters out of range".into());
        }
        if self.merge_ke_th < 0 {
            return Err("merge_ke_th must be >= 0".into());
        }
        if self.active_axes().is_empty() {
            return Err("at least one physical channel must be enabled".into());
        }
        Ok(())
    }

    /// Compile this parameter passport into the flat engine [`PhiAlgebra`].
    pub const fn to_algebra(&self) -> PhiAlgebra {
        let mut alg = if self.baryon.enabled {
            PhiAlgebra::from_config(self.baryon.to_field_config())
        } else {
            PhiAlgebra::from_config(FieldConfig {
                stiffness_q: 0,
                skyrme_q: 0,
                keep_bulk_q: Q_SCALE,
                pion_m_q: 0,
                v4_q: 0,
            })
        };
        alg.merge_ke_th = self.merge_ke_th;
        if self.em.enabled {
            alg = alg
                .with_em(self.em.em_c2_q, self.em.em_damp_q, self.em.em_g_q)
                .with_em_charge(
                    self.em.coul_damp_q,
                    self.em.coul_m2_q,
                    self.em.coul_g_q,
                    self.em.coul_f_q,
                );
        }
        if self.electron.enabled {
            alg = alg.with_electron(
                self.electron.e_stiffness_q,
                self.electron.e_skyrme_q,
                self.electron.e_keep_bulk_q,
                self.electron.e_pion_m_q,
                self.electron.e_v4_q,
                self.electron.em_ge_q,
            );
        }
        if self.weak.enabled {
            alg = alg.with_isospin(
                self.weak.iso_k_q,
                self.weak.iso_keep_q,
                self.weak.iso_well_q,
                self.weak.iso_bias_q,
                if self.weak.weak_enabled {
                    self.weak.weak_g_q
                } else {
                    0
                },
            );
        }
        if self.quantum.quantum_enabled || self.quantum.bell_enabled {
            alg = alg
                .with_quantum(
                    self.quantum.q_flux_shift,
                    self.quantum.q_rearm,
                    self.quantum.q_work_fn,
                    self.quantum.q_kick_scale,
                )
                .with_quantum_windows(self.quantum.q_warmup_ticks, self.quantum.q_ready_ticks);
        }
        alg
    }

    /// Derive the exact list of active `relog-dc` axes implied by this passport.
    pub fn active_axes(&self) -> Vec<AxisId> {
        let mut axes = Vec::new();
        if self.baryon.enabled {
            axes.push(AXIS_E2);
        }
        if (self.baryon.enabled && self.baryon.skyrme_q > 0)
            || (self.electron.enabled && self.electron.e_skyrme_q > 0)
        {
            axes.push(AXIS_E4);
        }
        if (self.baryon.enabled && self.baryon.keep_bulk_q < Q_SCALE)
            || (self.electron.enabled && self.electron.e_keep_bulk_q < Q_SCALE)
            || (self.weak.enabled && self.weak.iso_keep_q < Q_SCALE)
        {
            axes.push(AXIS_DAMP);
        }
        if (self.baryon.enabled && (self.baryon.pion_m_q != 0 || self.baryon.v4_q != 0))
            || (self.electron.enabled
                && (self.electron.e_pion_m_q != 0 || self.electron.e_v4_q != 0))
        {
            axes.push(AXIS_V4);
        }
        if self.em.enabled {
            axes.push(AXIS_EM);
        }
        if self.electron.enabled {
            axes.push(AXIS_ELECTRON);
        }
        if self.weak.enabled {
            axes.push(AXIS_ISOSPIN);
            if self.weak.weak_enabled {
                axes.push(AXIS_WEAK);
            }
        }
        if self.quantum.quantum_enabled {
            axes.push(AXIS_QUANTUM);
        }
        if self.quantum.bell_enabled {
            axes.push(AXIS_BELL);
        }
        axes
    }

    /// Build a ready-to-install `relog-dc` [`RegimeSpec`] carrying both active axes and topology flags.
    pub fn regime_spec(&self, tag: u32) -> RegimeSpec {
        let mut spec = RegimeSpec {
            tag,
            active_axes: self.active_axes(),
            ..Default::default()
        };
        if self.topo.is_active() {
            self.topo.apply_to_regime(&mut spec, 0);
        }
        spec
    }
}

/// Named reference presets corresponding to the verified physical levels `02`–`12`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPreset {
    /// Level 02: Pure lossless `S³` waves, light cone, and double-slit interference.
    Waves,
    /// Level 03: Waves coupled to live `Split` metric densification (Shapiro delay / lensing).
    GravityMetric,
    /// Levels 04–05: Autonomous Skyrme `S³` solitons (`B ∈ ℤ`, spin `720°`, Kibble–Zurek quench).
    Solitons,
    /// Level 06: Unified covariant `AXIS_EM` 4-potential `(φ, A_e)` waves, `1/r²` Coulomb, and Lorentz force.
    MaxwellU1,
    /// Level 07 / `AME2020`: Lightly bound Skyrme nuclei (`m_π + V₄`) with positive `bindH`.
    NucleiV4,
    /// Level 08: Two-layer `S³_p × S³_e + U(1)` proto-chemistry (`H`, `He`, `Li`, `H₂`, `LiH`).
    ChemistryU1,
    /// Level 09: Two-layer matter coupled via unified 4-potential `(φ, A_e)` 4-current and Lorentz force.
    Chemistry4Pot,
    /// Level 10: Weak isospin `(p⁺, n⁰)`, real isotopes (`²H`, `⁴He`), and free neutron beta decay.
    BetaDecay,
    /// Level 11: Pre-metric indivisible `U(1)` photon (`g²(0) = 0`, photoelectric threshold).
    QuantumPhoton,
    /// Level 12: 2-partner `ER = EPR` entanglement (`S > 2`, `no-signaling = 0`, decoherence curve).
    BellEntanglement,
}

impl ModelPreset {
    /// All canonical reference presets in level order (`02`–`12`).
    pub const ALL: &'static [ModelPreset] = &[
        ModelPreset::Waves,
        ModelPreset::GravityMetric,
        ModelPreset::Solitons,
        ModelPreset::MaxwellU1,
        ModelPreset::NucleiV4,
        ModelPreset::ChemistryU1,
        ModelPreset::Chemistry4Pot,
        ModelPreset::BetaDecay,
        ModelPreset::QuantumPhoton,
        ModelPreset::BellEntanglement,
    ];

    pub const fn id(&self) -> &'static str {
        match self {
            Self::Waves => "waves",
            Self::GravityMetric => "gravity_metric",
            Self::Solitons => "solitons",
            Self::MaxwellU1 => "maxwell_u1",
            Self::NucleiV4 => "nuclei_v4",
            Self::ChemistryU1 => "chemistry_u1",
            Self::Chemistry4Pot => "chemistry_4pot",
            Self::BetaDecay => "beta_decay",
            Self::QuantumPhoton => "quantum_photon",
            Self::BellEntanglement => "bell_entanglement",
        }
    }

    pub const fn levels(&self) -> &'static str {
        match self {
            Self::Waves => "02",
            Self::GravityMetric => "03",
            Self::Solitons => "04-05",
            Self::MaxwellU1 => "06",
            Self::NucleiV4 => "07 / AME2020",
            Self::ChemistryU1 => "08",
            Self::Chemistry4Pot => "09",
            Self::BetaDecay => "10",
            Self::QuantumPhoton => "11",
            Self::BellEntanglement => "12",
        }
    }

    pub const fn summary(&self) -> &'static str {
        match self {
            Self::Waves => "Lossless S³ E₂ wave propagation, light cone, and double-slit interference",
            Self::GravityMetric => "S³ E₂ waves with live Split topological metric densification",
            Self::Solitons => "Autonomous S³ Skyrme solitons (E₂ + E₄), B ∈ ℤ, spin 720°",
            Self::MaxwellU1 => "Unified covariant AXIS_EM 4-potential (φ, A_e) with 0-bit div E = 0 free waves",
            Self::NucleiV4 => "Virial-balanced Lightly Bound Skyrme nuclei (m_π + V₄, bindH > 0)",
            Self::ChemistryU1 => "Two-layer S³_p × S³_e coupled via U(1) parallel phase transport on AXIS_EM",
            Self::Chemistry4Pot => "Two-layer matter coupled via unified AXIS_EM 4-current (ρ_Q, J_Q) and Lorentz force",
            Self::BetaDecay => "Weak isospin doublet (p⁺, n⁰), real isotopes, and n⁰ -> p⁺ + e⁻ + ν̄",
            Self::QuantumPhoton => "U(1) Maxwell waves + HoldKind::Latent single-click photoeffect",
            Self::BellEntanglement => "U(1) causal wave + 2-partner HoldKind::Latent Hopf spin-1/2",
        }
    }

    /// Return the exact verified [`ModelParams`] for this preset.
    pub const fn params(&self) -> ModelParams {
        match self {
            Self::Waves => ModelParams {
                baryon: BaryonParams {
                    enabled: true,
                    stiffness_q: 2048,
                    skyrme_q: 0,
                    keep_bulk_q: Q_SCALE,
                    pion_m_q: 0,
                    v4_q: 0,
                },
                em: EmParams {
                    enabled: false,
                    em_c2_q: 0,
                    em_damp_q: 0,
                    em_g_q: 0,
                    coul_damp_q: 0,
                    coul_m2_q: 0,
                    coul_g_q: 0,
                    coul_f_q: 0,
                },
                electron: ElectronParams {
                    enabled: false,
                    e_stiffness_q: 0,
                    e_skyrme_q: 0,
                    e_keep_bulk_q: Q_SCALE,
                    e_pion_m_q: 0,
                    e_v4_q: 0,
                    em_ge_q: 0,
                },
                weak: WeakIsospinParams {
                    enabled: false,
                    weak_enabled: false,
                    iso_k_q: 0,
                    iso_keep_q: Q_SCALE,
                    iso_well_q: 0,
                    iso_bias_q: 0,
                    weak_g_q: 0,
                },
                quantum: QuantumParams {
                    quantum_enabled: false,
                    bell_enabled: false,
                    q_flux_shift: 16,
                    q_rearm: 0,
                    q_work_fn: 0,
                    q_kick_scale: 0,
                    q_warmup_ticks: 0,
                    q_ready_ticks: 0,
                },
                topo: TopoConfig {
                    allow_split: false,
                    allow_merge: false,
                    split_th: 0,
                    merge_th: 0,
                    split_cap: 0,
                    merge_cap: 0,
                    max_deg: 0,
                    max_nodes: 0,
                    min_nodes: 0,
                    preserve_diff2: false,
                },
                merge_ke_th: 0,
            },
            Self::GravityMetric => {
                let mut p = Self::Waves.params();
                p.topo = TopoConfig {
                    allow_split: true,
                    allow_merge: false,
                    split_th: 640,
                    merge_th: 2,
                    split_cap: 48,
                    merge_cap: 0,
                    max_deg: 40,
                    max_nodes: 28_000,
                    min_nodes: 0,
                    preserve_diff2: false,
                };
                p
            }
            Self::Solitons => {
                let mut p = Self::Waves.params();
                p.baryon = BaryonParams {
                    enabled: true,
                    stiffness_q: 32,
                    skyrme_q: 1600,
                    keep_bulk_q: Q_SCALE,
                    pion_m_q: 0,
                    v4_q: 0,
                };
                p
            }
            Self::MaxwellU1 => {
                let mut p = Self::Waves.params();
                p.baryon = BaryonParams::disabled();
                p.em = EmParams {
                    enabled: true,
                    em_c2_q: 128,
                    em_damp_q: 0,
                    em_g_q: 0,
                    coul_damp_q: 0,
                    coul_m2_q: 0,
                    coul_g_q: 0,
                    coul_f_q: 0,
                };
                p
            }
            Self::NucleiV4 => {
                let mut p = Self::Waves.params();
                p.baryon = BaryonParams {
                    enabled: true,
                    stiffness_q: 64,
                    skyrme_q: 1600,
                    keep_bulk_q: 3800,
                    pion_m_q: 3,
                    v4_q: 120,
                };
                p
            }
            Self::ChemistryU1 => {
                let mut p = Self::Waves.params();
                p.baryon = BaryonParams {
                    enabled: true,
                    stiffness_q: 64,
                    skyrme_q: 2600,
                    keep_bulk_q: 3820,
                    pion_m_q: 16,
                    v4_q: 100,
                };
                p.em = EmParams {
                    enabled: true,
                    em_c2_q: 320,
                    em_damp_q: 160,
                    em_g_q: 4,
                    coul_damp_q: 0,
                    coul_m2_q: 0,
                    coul_g_q: 0,
                    coul_f_q: 0,
                };
                p.electron = ElectronParams {
                    enabled: true,
                    e_stiffness_q: 32,
                    e_skyrme_q: 3600,
                    e_keep_bulk_q: 3860,
                    e_pion_m_q: 8,
                    e_v4_q: 40,
                    em_ge_q: 2,
                };
                p
            }
            Self::Chemistry4Pot => {
                let mut p = Self::Waves.params();
                p.baryon = BaryonParams {
                    enabled: true,
                    stiffness_q: 64,
                    skyrme_q: 2600,
                    keep_bulk_q: 3860,
                    pion_m_q: 16,
                    v4_q: 100,
                };
                p.electron = ElectronParams {
                    enabled: true,
                    e_stiffness_q: 32,
                    e_skyrme_q: 3600,
                    e_keep_bulk_q: 3900,
                    e_pion_m_q: 8,
                    e_v4_q: 40,
                    em_ge_q: 0,
                };
                p.em = EmParams {
                    enabled: true,
                    em_c2_q: 512,
                    em_damp_q: 64,
                    em_g_q: 0,
                    coul_damp_q: 512,
                    coul_m2_q: 6,
                    coul_g_q: 256,
                    coul_f_q: 1024,
                };
                p
            }
            Self::BetaDecay => {
                let mut p = Self::Chemistry4Pot.params();
                p.weak = WeakIsospinParams {
                    enabled: true,
                    weak_enabled: true,
                    iso_k_q: 28,
                    iso_keep_q: 3650,
                    iso_well_q: 800,
                    iso_bias_q: 495,
                    weak_g_q: 48_000,
                };
                p
            }
            Self::QuantumPhoton => {
                let mut p = Self::MaxwellU1.params();
                p.em = EmParams {
                    enabled: true,
                    em_c2_q: 256,
                    em_damp_q: 96,
                    em_g_q: 0,
                    coul_damp_q: 0,
                    coul_m2_q: 0,
                    coul_g_q: 0,
                    coul_f_q: 0,
                };
                p.quantum = QuantumParams {
                    quantum_enabled: true,
                    bell_enabled: false,
                    q_flux_shift: 16,
                    q_rearm: 0,
                    q_work_fn: 580,
                    q_kick_scale: 80_000,
                    q_warmup_ticks: 85,
                    q_ready_ticks: 125,
                };
                p
            }
            Self::BellEntanglement => {
                let mut p = Self::MaxwellU1.params();
                p.em = EmParams {
                    enabled: true,
                    em_c2_q: 256,
                    em_damp_q: 0,
                    em_g_q: 0,
                    coul_damp_q: 0,
                    coul_m2_q: 0,
                    coul_g_q: 0,
                    coul_f_q: 0,
                };
                p.quantum = QuantumParams {
                    quantum_enabled: false,
                    bell_enabled: true,
                    q_flux_shift: 16,
                    q_rearm: 0,
                    q_work_fn: 0,
                    q_kick_scale: 0,
                    q_warmup_ticks: 0,
                    q_ready_ticks: 0,
                };
                p
            }
        }
    }
}
