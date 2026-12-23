//! Experiment plugins (`v0.2.0`).
//!
//! Each experiment prepares initial conditions for the shared core engine,
//! runs it, and measures observables strictly from the relational graph.

use serde::{Deserialize, Serialize};

pub mod exp_01_metric;
pub mod exp_02_waves;

/// Top-level JSON configuration format shared across CLI, tests, and future layers.
///
/// Old experiment configs remain valid as new layers (`v0.2+`) add new variants.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "experiment", rename_all = "snake_case")]
pub enum ExperimentConfig {
    Metric(exp_01_metric::MetricConfig),
    Waves(exp_02_waves::WaveConfig),
}

impl ExperimentConfig {
    /// Validate any experiment configuration before running it.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            ExperimentConfig::Metric(cfg) => cfg.validate(),
            ExperimentConfig::Waves(cfg) => cfg.validate(),
        }
    }
}
