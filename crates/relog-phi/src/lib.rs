//! `relog-phi` — integer-only physical models built strictly on `relog-dc`.
//!
//! Layered workspace layout:
//! - [`core`]: pure integer, coordinate-free physics (`math`, `state`, `algebra`, `rng`, `space`).
//! - [`backends`]: isolated compute acceleration adapters (`cpu` fallback, Apple `Metal`, NVIDIA `CUDA`).
//! - [`measure`]: external read-only measurement rulers and excitation helpers.
//! - [`experiments`]: verified physical scenarios `01`–`12`.

pub mod backends;
pub mod core;
pub mod experiments;
pub mod measure;
