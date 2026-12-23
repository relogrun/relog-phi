//! Pure-integer `S³` wave field living directly on the relational `Graph`.
//!
//! Hard invariants (matching `src/core/graph.rs`):
//! - ZERO floating-point types (`f32`/`f64`).
//! - ZERO spatial coordinates `(x, y, z)`.
//! - Strictly local 1-hop neighbor updates (`adj[u]` only).
//!
//! Each vertex holds a 4-integer unit state `q = [q0, q1, q2, q3]` on the discrete
//! 3-sphere `S³` (`q0² + q1² + q2² + q3² ≈ Q_R²`, vacuum `[Q_R, 0, 0, 0]`) and a
//! 4-integer tangent velocity `v = [v0, v1, v2, v3]` (`v · q ≈ 0`).
//!
//! Mathematically, `q` is a quantized point on `S³` (unit quaternion / 4-vector of fixed
//! integer radius `Q_R`). For small excitations (`|q1, q2, q3| << Q_R`), the tangent components
//! obey the discrete wave equation on the grown graph with an exact causal light cone
//! (`1` hop per tick maximum propagation).

use serde::{Deserialize, Serialize};

use crate::core::graph::Graph;

/// Discrete `S³` hypersphere radius (`2^16 = 65 536`).
pub const Q_R: i32 = 65_536;
/// Fixed-point denominator for stiffness and damping (`2^12 = 4096`).
pub const Q_SCALE: i32 = 4096;

/// Pure-integer rounded division (`a / b`, `b > 0`).
#[inline]
pub fn div_round_i64(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a + b / 2) / b
    } else {
        (a - b / 2) / b
    }
}

/// Exact integer square root `floor(sqrt(n))` for `u128` (zero floats).
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Pure-integer sine `sin(2π * tick / period)` scaled by `amp` (via 5th-order Taylor, zero floats).
#[inline]
pub fn int_sin_q(tick: usize, period: usize, amp: i32) -> i32 {
    if period == 0 || amp == 0 {
        return 0;
    }
    // Map `tick % period` to fixed-point angle in `[-π, π]` scaled by `2^16`.
    const PI_16: i64 = 205_887; // round(π * 65536)
    const HALF_PI_16: i64 = 102_944;
    let t = (tick % period) as i64;
    let p = period as i64;
    let mut x = (2 * PI_16 * t) / p;
    if x > PI_16 {
        x -= 2 * PI_16;
    }
    // Fold into `[-π/2, π/2]` using `sin(π - x) = sin(x)`.
    if x > HALF_PI_16 {
        x = PI_16 - x;
    } else if x < -HALF_PI_16 {
        x = -PI_16 - x;
    }
    // `sin(x) ≈ x - x³/6 + x⁵/120` in Q16 fixed-point.
    let x2 = (x * x) >> 16;
    let x3 = (x2 * x) >> 16;
    let x5 = (x3 * x2) >> 16;
    let s16 = x - x3 / 6 + x5 / 120;
    ((s16 * amp as i64) >> 16) as i32
}

/// Project a 4-integer vector onto the discrete `S³` sphere of radius `Q_R`.
#[inline]
pub fn project_s3(q: [i64; 4], fallback: [i32; 4]) -> [i32; 4] {
    let n2 = (q[0] as i128 * q[0] as i128
        + q[1] as i128 * q[1] as i128
        + q[2] as i128 * q[2] as i128
        + q[3] as i128 * q[3] as i128) as u128;
    if n2 == 0 {
        return fallback;
    }
    let len = isqrt_u128(n2) as i64;
    if len <= 0 {
        return fallback;
    }
    let out = [
        div_round_i64(q[0] * Q_R as i64, len).clamp(-Q_R as i64, Q_R as i64) as i32,
        div_round_i64(q[1] * Q_R as i64, len).clamp(-Q_R as i64, Q_R as i64) as i32,
        div_round_i64(q[2] * Q_R as i64, len).clamp(-Q_R as i64, Q_R as i64) as i32,
        div_round_i64(q[3] * Q_R as i64, len).clamp(-Q_R as i64, Q_R as i64) as i32,
    ];
    if out == [0, 0, 0, 0] {
        fallback
    } else {
        out
    }
}

/// Remove the radial component of `v` along `q` so `v` stays tangent to `S³`.
#[inline]
pub fn project_tangent(v: [i64; 4], q: [i32; 4]) -> [i32; 4] {
    let q0 = q[0] as i64;
    let q1 = q[1] as i64;
    let q2 = q[2] as i64;
    let q3 = q[3] as i64;
    let q2_norm = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    if q2_norm == 0 {
        return [0, 0, 0, 0];
    }
    let dot = v[0] * q0 + v[1] * q1 + v[2] * q2 + v[3] * q3;
    // Clamp velocity magnitude to `Q_R / 2` per tick for unconditional safety.
    let lim = (Q_R / 2) as i64;
    [
        (v[0] - div_round_i64(dot * q0, q2_norm)).clamp(-lim, lim) as i32,
        (v[1] - div_round_i64(dot * q1, q2_norm)).clamp(-lim, lim) as i32,
        (v[2] - div_round_i64(dot * q2, q2_norm)).clamp(-lim, lim) as i32,
        (v[3] - div_round_i64(dot * q3, q2_norm)).clamp(-lim, lim) as i32,
    ]
}

fn default_stiffness_q() -> i32 {
    1536 // 0.375 of Q_SCALE = 4096 (cleanly inside CFL stability bound `<= 1.0`)
}

fn default_keep_bulk_q() -> i32 {
    4096 // 100% momentum retention (zero bulk damping)
}

fn default_keep_rim_q() -> i32 {
    3584 // 87.5% retention on absorbing outer sponge layer
}

/// Pure-integer parameters for the `S³` wave field (`E₂` term).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldConfig {
    /// Normalized graph-Laplacian coupling `c² * Q_SCALE` (`1..=4096`, default `1536`).
    #[serde(default = "default_stiffness_q")]
    pub stiffness_q: i32,
    /// Interior velocity retention per tick in units of `Q_SCALE = 4096` (`4096` = lossless).
    #[serde(default = "default_keep_bulk_q")]
    pub keep_bulk_q: i32,
    /// Absorbing outer-rim velocity retention per tick in units of `Q_SCALE = 4096`.
    #[serde(default = "default_keep_rim_q")]
    pub keep_rim_q: i32,
}

impl Default for FieldConfig {
    fn default() -> Self {
        Self {
            stiffness_q: default_stiffness_q(),
            keep_bulk_q: default_keep_bulk_q(),
            keep_rim_q: default_keep_rim_q(),
        }
    }
}

impl FieldConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(64..=4096).contains(&self.stiffness_q) {
            return Err(format!("stiffness_q must be 64..=4096, got {}", self.stiffness_q));
        }
        if !(2048..=4096).contains(&self.keep_bulk_q) {
            return Err(format!("keep_bulk_q must be 2048..=4096, got {}", self.keep_bulk_q));
        }
        if !(0..=4096).contains(&self.keep_rim_q) {
            return Err(format!("keep_rim_q must be 0..=4096, got {}", self.keep_rim_q));
        }
        Ok(())
    }
}

/// Pure-integer `S³` wave state living on the vertices of `Graph`.
#[derive(Clone, Debug)]
pub struct Field {
    pub config: FieldConfig,
    /// Discrete state vector `q[u] = [q0, q1, q2, q3]` on `S³` (`|q| ≈ Q_R`).
    pub q: Vec<[i32; 4]>,
    /// Tangent velocity `v[u] = [v0, v1, v2, v3]` (`v · q ≈ 0`).
    pub v: Vec<[i32; 4]>,
    /// Optional per-node Dirichlet barrier mask (`true` = pinned to vacuum `[Q_R, 0, 0, 0]`).
    pub blocked: Vec<bool>,
    /// Optional per-node absorbing sponge mask (`true` = uses `keep_rim_q` damping).
    pub sponge: Vec<bool>,
    /// Wave ticks elapsed.
    pub ticks: usize,
    // Reusable scratch buffer so `step()` performs zero heap allocations.
    v_next: Vec<[i32; 4]>,
    q_next: Vec<[i32; 4]>,
}

impl Field {
    /// Initialize a calm vacuum field `[Q_R, 0, 0, 0]` on all vertices of `graph`.
    pub fn new(graph: &Graph, config: FieldConfig) -> Self {
        let n = graph.len();
        Self {
            config,
            q: vec![[Q_R, 0, 0, 0]; n],
            v: vec![[0, 0, 0, 0]; n],
            blocked: vec![false; n],
            sponge: vec![false; n],
            ticks: 0,
            v_next: vec![[0, 0, 0, 0]; n],
            q_next: vec![[Q_R, 0, 0, 0]; n],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.q.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }

    /// Set a pure-integer tangent displacement `(q1 = amp)` on vertex `u` and re-project onto `S³`.
    pub fn set_displacement(&mut self, u: usize, amp: i32) {
        if u >= self.q.len() || self.blocked[u] {
            return;
        }
        let a = amp.clamp(-(Q_R / 2), Q_R / 2) as i64;
        let q0 = isqrt_u128((Q_R as i64 * Q_R as i64 - a * a).max(0) as u128) as i32;
        self.q[u] = [q0, a as i32, 0, 0];
        self.v[u] = [0, 0, 0, 0];
    }

    /// Impart a pure-integer tangent velocity kick (`v1 = kick`) at vertex `u`.
    pub fn kick_velocity(&mut self, u: usize, kick: i32) {
        if u >= self.q.len() || self.blocked[u] {
            return;
        }
        let q = self.q[u];
        let v = [self.v[u][0] as i64, self.v[u][1] as i64 + kick as i64, self.v[u][2] as i64, self.v[u][3] as i64];
        self.v[u] = project_tangent(v, q);
    }

    /// Signed wave amplitude `q1` (tangent channel 1) at vertex `u`.
    #[inline]
    pub fn amp(&self, u: usize) -> i32 {
        self.q[u][1]
    }

    /// Integer wave energy proxy at vertex `u`: `|q - vac|² + |v|²` (scaled down by `2^16`).
    #[inline]
    pub fn node_energy(&self, u: usize) -> i64 {
        let q = self.q[u];
        let v = self.v[u];
        let dq0 = (q[0] - Q_R) as i64;
        let dq1 = q[1] as i64;
        let dq2 = q[2] as i64;
        let dq3 = q[3] as i64;
        let pe = dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dq3 * dq3;
        let ke = v[0] as i64 * v[0] as i64
            + v[1] as i64 * v[1] as i64
            + v[2] as i64 * v[2] as i64
            + v[3] as i64 * v[3] as i64;
        (pe + ke) >> 16
    }

    /// Execute one synchronous symplectic Störmer–Verlet wave tick on `graph`.
    ///
    /// Reads ONLY 1-hop neighbors `graph.adj[u]`, uses ZERO floats and ZERO coordinates.
    pub fn step(&mut self, graph: &Graph) {
        let n = graph.len().min(self.q.len());
        let k_q = self.config.stiffness_q as i64;
        let keep_bulk = self.config.keep_bulk_q as i64;
        let keep_rim = self.config.keep_rim_q as i64;
        let scale = Q_SCALE as i64;

        for u in 0..n {
            if self.blocked[u] {
                self.q_next[u] = [Q_R, 0, 0, 0];
                self.v_next[u] = [0, 0, 0, 0];
                continue;
            }
            let nbrs = &graph.adj[u];
            let deg = nbrs.len() as i64;
            let qu = self.q[u];
            let mut vu = [
                self.v[u][0] as i64,
                self.v[u][1] as i64,
                self.v[u][2] as i64,
                self.v[u][3] as i64,
            ];

            if deg > 0 {
                // Sum neighbor states `∑_{j ∈ N(u)} q[j]` (1-hop local).
                let mut s0 = 0i64;
                let mut s1 = 0i64;
                let mut s2 = 0i64;
                let mut s3 = 0i64;
                for &nb in nbrs {
                    if nb < n {
                        let qj = self.q[nb];
                        s0 += qj[0] as i64;
                        s1 += qj[1] as i64;
                        s2 += qj[2] as i64;
                        s3 += qj[3] as i64;
                    }
                }
                // Normalized graph Laplacian `lap = avg(q_nbr) - q_u`.
                let l0 = div_round_i64(s0, deg) - qu[0] as i64;
                let l1 = div_round_i64(s1, deg) - qu[1] as i64;
                let l2 = div_round_i64(s2, deg) - qu[2] as i64;
                let l3 = div_round_i64(s3, deg) - qu[3] as i64;

                // Symplectic velocity kick `v += (k_q / Q_SCALE) * lap`.
                vu[0] += div_round_i64(k_q * l0, scale);
                vu[1] += div_round_i64(k_q * l1, scale);
                vu[2] += div_round_i64(k_q * l2, scale);
                vu[3] += div_round_i64(k_q * l3, scale);
            }

            // Optional sponge/bulk velocity retention.
            let keep = if self.sponge[u] { keep_rim } else { keep_bulk };
            if keep < scale {
                vu[0] = div_round_i64(vu[0] * keep, scale);
                vu[1] = div_round_i64(vu[1] * keep, scale);
                vu[2] = div_round_i64(vu[2] * keep, scale);
                vu[3] = div_round_i64(vu[3] * keep, scale);
            }

            // Project velocity tangent to `S³` at current `q_u`, advance `q`, re-project onto `S³`.
            let vt = project_tangent(vu, qu);
            let q_trial = [
                qu[0] as i64 + vt[0] as i64,
                qu[1] as i64 + vt[1] as i64,
                qu[2] as i64 + vt[2] as i64,
                qu[3] as i64 + vt[3] as i64,
            ];
            let q_new = project_s3(q_trial, qu);
            // Parallel-transport velocity into the new tangent plane at `q_new`.
            let v_new = project_tangent(
                [vt[0] as i64, vt[1] as i64, vt[2] as i64, vt[3] as i64],
                q_new,
            );
            self.q_next[u] = q_new;
            self.v_next[u] = v_new;
        }

        std::mem::swap(&mut self.q, &mut self.q_next);
        std::mem::swap(&mut self.v, &mut self.v_next);
        self.ticks += 1;
    }
}
