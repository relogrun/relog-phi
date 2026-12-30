//! External read-only measurement rulers and initial-condition excitation helpers.
//!
//! Strictly separated from `core/` so measurement formulas never mix into the
//! `DistinctionAlgebra` engine or `Fabric::step_regime`.

pub mod energy;
pub use energy::*;
