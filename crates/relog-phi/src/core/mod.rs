//! Core integer-only physics modules built on `relog-dc`.
//!
//! Hard invariant: ZERO floating-point types (`f32`/`f64`) and ZERO spatial
//! coordinates `(x, y, z)` are allowed anywhere inside `src/core/`.

pub mod algebra;
pub mod math;
pub mod model;
pub mod rng;
pub mod space;
pub mod state;

// Compatibility re-export: native GPU compute adapter lives in `crate::backends::gpu`.
pub use crate::backends::gpu;
