//! `relog-dc v0.2.0` — minimal, integer-only Discrete Calculus of Distinctions kernel.
//!
//! Two-layer architecture:
//! - [`algebra`]: local distinction algebra (`DistinctionAlgebra<S>`), `FoldSummary`, and `check_algebra_axioms`.
//! - [`fabric`]: unified fabric and local transition engine (`Step`, `Split`, `Merge`, `Fold`/`Unfold`, `Revise`, `Latent`).
//!
//! Domain projections (Spohn ranking, `SO(3)` frame belts, `S³` fields) live outside `src/`
//! in `examples/` and downstream packages.

pub mod algebra;
pub mod fabric;

pub use algebra::{
    AxisId, DIFF2_KEEP_DEN, DIFF2_KEEP_NUM, DistinctionAlgebra, FoldSummary, FoldView, Hold,
    HoldCoupling, HoldId, HoldKind, Mark, MarkId, MarkKind, Projection, RegimeSpec, Remainder,
    StepEvent, StepReport, check_algebra_axioms,
};
pub use fabric::{Fabric, RegimeFlatCache};
