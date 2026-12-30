//! Compute acceleration adapters for fixed-topology `relog-dc` regimes.
//!
//! Supported backends (auto-selected at build time with zero external Rust crates):
//! - **CPU fallback (default on all OS/arches):** flat `Fabric::step_regime` (`0/0` reference).
//! - **Apple Metal (macOS Apple Silicon):** `metal_bridge.m` (disable via `PHI_DISABLE_METAL=1`).
//! - **NVIDIA CUDA (Linux & Windows):** `cuda_bridge.cu` targeting H100/A100/L4/T4 (disable via `PHI_DISABLE_CUDA=1`).

pub mod gpu;
