//! Experiment plugins (`v0.4.0`).
//!
//! Each experiment prepares initial conditions for the shared core engine,
//! runs it, and measures observables strictly from the relational graph.

use serde::{Deserialize, Serialize};

pub mod exp_01_metric;
pub mod exp_02_waves;
pub mod exp_03_gravity;
pub mod exp_04_solitons;
pub mod exp_05_spin_pairs;
pub mod exp_06_electromagnetism;
pub mod exp_07_nuclei;
pub mod exp_08_chemistry;
pub mod exp_09_coulomb_matter;
pub mod exp_10_isospin_weak;
pub mod exp_11_single_photon;
pub mod exp_12_bell_entanglement;

/// Top-level JSON configuration format shared across CLI, tests, and future layers.
///
/// Old experiment configs remain valid as new layers (`v0.2+`) add new variants.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "experiment", rename_all = "snake_case")]
pub enum ExperimentConfig {
    Metric(exp_01_metric::MetricConfig),
    Waves(exp_02_waves::WaveConfig),
    Gravity(exp_03_gravity::GravityConfig),
    Solitons(exp_04_solitons::SolitonConfig),
    SpinBelt(exp_05_spin_pairs::SpinBeltConfig),
    SolitonPairs(exp_05_spin_pairs::PairConfig),
    Gauss(exp_06_electromagnetism::GaussConfig),
    MaxwellWave(exp_06_electromagnetism::MaxwellWaveConfig),
    Nucleus(exp_07_nuclei::NucleusConfig),
    GrowingNucleation(exp_07_nuclei::GrowingNucleationConfig),
    MultiVortex(exp_07_nuclei::MultiVortexConfig),
    HydrogenCapture(exp_08_chemistry::HydrogenCaptureConfig),
    ShellPauli(exp_08_chemistry::ShellPauliConfig),
    Molecules(exp_08_chemistry::MoleculeConfig),
    IsotropicCoulomb(exp_09_coulomb_matter::IsotropicCoulombConfig),
    CoulombH2(exp_09_coulomb_matter::CoulombH2Config),
    CoulombShells(exp_09_coulomb_matter::CoulombShellsConfig),
    NeutronNeutrality(exp_10_isospin_weak::NeutronNeutralityConfig),
    RealIsotopes(exp_10_isospin_weak::RealIsotopesConfig),
    BetaDecay(exp_10_isospin_weak::BetaDecayConfig),
    BeamSplitterG2(exp_11_single_photon::BeamSplitterG2Config),
    SingleClickInterference(exp_11_single_photon::SingleClickInterferenceConfig),
    AtomPhotoelectric(exp_11_single_photon::AtomPhotoelectricConfig),
    BellEntanglement(exp_12_bell_entanglement::BellEntanglementConfig),
}

impl ExperimentConfig {
    /// Validate any experiment configuration before running it.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            ExperimentConfig::Metric(cfg) => cfg.validate(),
            ExperimentConfig::Waves(cfg) => cfg.validate(),
            ExperimentConfig::Gravity(cfg) => cfg.validate(),
            ExperimentConfig::Solitons(cfg) => cfg.validate(),
            ExperimentConfig::SpinBelt(cfg) => cfg.validate(),
            ExperimentConfig::SolitonPairs(cfg) => cfg.validate(),
            ExperimentConfig::Gauss(cfg) => cfg.validate(),
            ExperimentConfig::MaxwellWave(cfg) => cfg.validate(),
            ExperimentConfig::Nucleus(cfg) => cfg.validate(),
            ExperimentConfig::GrowingNucleation(cfg) => cfg.validate(),
            ExperimentConfig::MultiVortex(cfg) => cfg.validate(),
            ExperimentConfig::HydrogenCapture(cfg) => cfg.validate(),
            ExperimentConfig::ShellPauli(cfg) => cfg.validate(),
            ExperimentConfig::Molecules(cfg) => cfg.validate(),
            ExperimentConfig::IsotropicCoulomb(cfg) => cfg.validate(),
            ExperimentConfig::CoulombH2(cfg) => cfg.validate(),
            ExperimentConfig::CoulombShells(cfg) => cfg.validate(),
            ExperimentConfig::NeutronNeutrality(cfg) => cfg.validate(),
            ExperimentConfig::RealIsotopes(cfg) => cfg.validate(),
            ExperimentConfig::BetaDecay(cfg) => cfg.validate(),
            ExperimentConfig::BeamSplitterG2(cfg) => cfg.validate(),
            ExperimentConfig::SingleClickInterference(cfg) => cfg.validate(),
            ExperimentConfig::AtomPhotoelectric(cfg) => cfg.validate(),
            ExperimentConfig::BellEntanglement(cfg) => cfg.validate(),
        }
    }
}
