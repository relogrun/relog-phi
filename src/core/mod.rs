//! Core pure-integer engine modules.
//!
//! Hard invariant: ZERO floating-point types (`f32`/`f64`) and ZERO spatial
//! coordinates `(x, y, z)` are allowed anywhere inside `src/core/`.

pub mod field;
pub mod graph;
pub mod rng;
