//! `relog-phi` — pure-integer, coordinate-free relational graph automaton.
//!
//! Layer `v0.1.0`: bare 1-graph autonomous metric growth (`src/core/graph.rs`),
//! hop-metric measurement (`src/experiments/exp_01_metric.rs`), and the
//! browser `wasm32` bridge (`src/wasm.rs`).

pub mod core;
pub mod experiments;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

