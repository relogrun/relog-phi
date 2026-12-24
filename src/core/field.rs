//! Pure-integer `S³` wave field living directly on the relational `Graph`.
//!
//! Hard invariants (matching `src/core/graph.rs`):
//! - ZERO floating-point types (`f32`/`f64`).
//! - ZERO spatial coordinates `(x, y, z)`.
//! - Strictly local 1-hop neighbor updates (`adj[u]` only).
//!
//! Each vertex holds a 4-integer unit state `q = [q0, q1, q2, q3]` on the discrete
//! 3-sphere `S³` (`q0² + q1² + q2² + q3² ≈ Q_R²`, rest state `[Q_R, 0, 0, 0]`) and a
//! 4-integer tangent velocity `v = [v0, v1, v2, v3]` (`v · q ≈ 0`).
//!
//! Mathematically, `q` is a quantized point on `S³` (unit quaternion / 4-vector of fixed
//! integer radius `Q_R`). For small excitations (`|q1, q2, q3| << Q_R`), the tangent components
//! obey the discrete wave equation on the grown graph with an exact causal light cone
//! (`1` hop per tick maximum propagation).

use serde::{Deserialize, Serialize};

use crate::core::graph::{Graph, TopoEvent};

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

/// Pure-integer parameters for local field-driven graph topology feedback (`split` / `merge`).
///
/// When both `allow_split` and `allow_merge` are `false`, the graph stays frozen (Experiments 01–02).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TopoConfig {
    /// Allow high-tension edges (`edge_tension(u, v) >= split_th`) to divide locally.
    #[serde(default)]
    pub allow_split: bool,
    /// Allow calm edges (`edge_tension(u, v) <= merge_th`) to collapse back locally.
    #[serde(default)]
    pub allow_merge: bool,
    /// Minimum relational edge tension `|q_u - q_v|² >> 16` required to split edge `(u, v)`.
    #[serde(default = "default_split_th")]
    pub split_th: i64,
    /// Maximum relational edge tension `|q_u - q_v|² >> 16` eligible for calm edge merge.
    #[serde(default = "default_merge_th")]
    pub merge_th: i64,
    /// Maximum number of local splits applied per tick (smooth pacing).
    #[serde(default = "default_split_cap")]
    pub split_cap: usize,
    /// Maximum number of local merges applied per tick.
    #[serde(default = "default_merge_cap")]
    pub merge_cap: usize,
    /// Hard per-vertex degree guard during `split_edge` / `merge_edge`.
    #[serde(default = "default_max_deg")]
    pub max_deg: usize,
    /// Safety cap on total graph nodes during live metric densification.
    #[serde(default = "default_topo_max_nodes")]
    pub max_nodes: usize,
}

fn default_split_th() -> i64 {
    600
}

fn default_merge_th() -> i64 {
    2
}

fn default_split_cap() -> usize {
    48
}

fn default_merge_cap() -> usize {
    24
}

fn default_max_deg() -> usize {
    26
}

fn default_topo_max_nodes() -> usize {
    40_000
}

impl TopoConfig {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.allow_split || self.allow_merge
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.split_th < 1 {
            return Err(format!("topo.split_th must be >= 1, got {}", self.split_th));
        }
        if self.merge_th < 0 {
            return Err(format!("topo.merge_th must be >= 0, got {}", self.merge_th));
        }
        if self.split_cap > 2000 {
            return Err(format!("topo.split_cap must be <= 2000, got {}", self.split_cap));
        }
        if self.merge_cap > 2000 {
            return Err(format!("topo.merge_cap must be <= 2000, got {}", self.merge_cap));
        }
        if !(8..=48).contains(&self.max_deg) {
            return Err(format!("topo.max_deg must be 8..=48, got {}", self.max_deg));
        }
        if self.max_nodes > 150_000 {
            return Err(format!("topo.max_nodes must be <= 150000, got {}", self.max_nodes));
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
    /// Optional per-node Dirichlet barrier mask (`true` = pinned to rest state `[Q_R, 0, 0, 0]`).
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
    /// Initialize a calm rest-state field `[Q_R, 0, 0, 0]` on all vertices of `graph`.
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

    /// Set a pure-integer tangent displacement on vertex `u` in channel `ch` (`1` = `q1`, `2` = `q2`)
    /// and re-project onto `S³`.
    pub fn set_channel_displacement(&mut self, u: usize, ch: usize, amp: i32) {
        if u >= self.q.len() || self.blocked[u] || !(1..=3).contains(&ch) {
            return;
        }
        let a = amp.clamp(-(Q_R / 2), Q_R / 2) as i64;
        let q0 = isqrt_u128((Q_R as i64 * Q_R as i64 - a * a).max(0) as u128) as i32;
        let mut q = [q0, 0, 0, 0];
        q[ch] = a as i32;
        self.q[u] = q;
        self.v[u] = [0, 0, 0, 0];
    }

    /// Set a pure-integer tangent displacement `(q1 = amp)` on vertex `u` and re-project onto `S³`.
    pub fn set_displacement(&mut self, u: usize, amp: i32) {
        self.set_channel_displacement(u, 1, amp);
    }

    /// Impart a pure-integer tangent velocity kick in channel `ch` (`1..=3`) at vertex `u`.
    pub fn kick_channel_velocity(&mut self, u: usize, ch: usize, kick: i32) {
        if u >= self.q.len() || self.blocked[u] || !(1..=3).contains(&ch) {
            return;
        }
        let q = self.q[u];
        let mut v = [
            self.v[u][0] as i64,
            self.v[u][1] as i64,
            self.v[u][2] as i64,
            self.v[u][3] as i64,
        ];
        v[ch] += kick as i64;
        self.v[u] = project_tangent(v, q);
    }

    /// Impart a pure-integer tangent velocity kick (`v1 = kick`) at vertex `u`.
    pub fn kick_velocity(&mut self, u: usize, kick: i32) {
        self.kick_channel_velocity(u, 1, kick);
    }

    /// Signed wave amplitude `q1` (tangent channel 1) at vertex `u`.
    #[inline]
    pub fn amp(&self, u: usize) -> i32 {
        self.q[u][1]
    }

    /// Signed wave amplitude in channel `ch` (`1..=3`) at vertex `u`.
    #[inline]
    pub fn channel_amp(&self, u: usize, ch: usize) -> i32 {
        self.q[u][ch]
    }

    /// Purely relational integer edge tension `|q_u - q_v|² >> 16` (zero dependence on a fixed baseline).
    #[inline]
    pub fn edge_tension(&self, u: usize, v: usize) -> i64 {
        let qu = self.q[u];
        let qv = self.q[v];
        let d0 = (qu[0] - qv[0]) as i64;
        let d1 = (qu[1] - qv[1]) as i64;
        let d2 = (qu[2] - qv[2]) as i64;
        let d3 = (qu[3] - qv[3]) as i64;
        (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) >> 16
    }

    /// Exact discrete symplectic Hamiltonian density at vertex `u` (`2 * H_u`, scaled by `>> 16`):
    ///   `H_u = deg(u) * |v_u|² + (k / 2) * ∑_{j ∈ N(u)} (q_u - q_j) · ((q_u - v_u) - (q_j - v_j))`.
    /// Because symplectic Euler stores `v` at half-integer ticks (`t - 1/2`) and `q` at integer ticks (`t`),
    /// the cross term `-(q_u - q_j)·(v_u - v_j)` centers `V` exactly with `T`, making `∑_u H_u` an
    /// exact discrete invariant of the linear wave step (`H(t+1) == H(t)`) on ANY irregular graph,
    /// and strictly invariant under global `S³` rotations (zero dependence on a fixed baseline).
    #[inline]
    pub fn node_energy(&self, graph: &Graph, u: usize) -> i64 {
        let n = graph.len().min(self.q.len());
        if u >= n {
            return 0;
        }
        let nbrs = &graph.adj[u];
        let deg = nbrs.len() as i64;
        let vu = self.v[u];
        let v2 = vu[0] as i64 * vu[0] as i64
            + vu[1] as i64 * vu[1] as i64
            + vu[2] as i64 * vu[2] as i64
            + vu[3] as i64 * vu[3] as i64;
        let ke = (deg * v2) >> 16;

        let mut pot_sum = 0i64;
        let qu = self.q[u];
        for &j in nbrs {
            if j < n {
                let qj = self.q[j];
                let vj = self.v[j];
                let dq0 = (qu[0] - qj[0]) as i64;
                let dq1 = (qu[1] - qj[1]) as i64;
                let dq2 = (qu[2] - qj[2]) as i64;
                let dq3 = (qu[3] - qj[3]) as i64;
                let dv0 = (vu[0] - vj[0]) as i64;
                let dv1 = (vu[1] - vj[1]) as i64;
                let dv2 = (vu[2] - vj[2]) as i64;
                let dv3 = (vu[3] - vj[3]) as i64;
                let term = dq0 * (dq0 - dv0)
                    + dq1 * (dq1 - dv1)
                    + dq2 * (dq2 - dv2)
                    + dq3 * (dq3 - dv3);
                pot_sum += term;
            }
        }
        // Each undirected edge is counted twice across its two endpoints -> divide by 2.
        let pe = div_round_i64(
            self.config.stiffness_q as i64 * div_round_i64(pot_sum, 1 << 16),
            2 * Q_SCALE as i64,
        );
        ke + pe
    }

    /// Total conserved symplectic Hamiltonian `∑_u H_u` across the whole graph
    /// (accumulated in `i128` before scaling so per-vertex rounding does not bias the global sum).
    pub fn total_energy(&self, graph: &Graph) -> i64 {
        let n = graph.len().min(self.q.len());
        let k_q = self.config.stiffness_q as i128;
        let scale = Q_SCALE as i128;
        let mut ke_sum = 0i128;
        let mut pe_sum = 0i128;
        for u in 0..n {
            let nbrs = &graph.adj[u];
            let deg = nbrs.len() as i128;
            let vu = self.v[u];
            let v2 = vu[0] as i128 * vu[0] as i128
                + vu[1] as i128 * vu[1] as i128
                + vu[2] as i128 * vu[2] as i128
                + vu[3] as i128 * vu[3] as i128;
            ke_sum += deg * v2;

            let qu = self.q[u];
            for &j in nbrs {
                if j < n {
                    let qj = self.q[j];
                    let vj = self.v[j];
                    let dq0 = (qu[0] - qj[0]) as i128;
                    let dq1 = (qu[1] - qj[1]) as i128;
                    let dq2 = (qu[2] - qj[2]) as i128;
                    let dq3 = (qu[3] - qj[3]) as i128;
                    let dv0 = (vu[0] - vj[0]) as i128;
                    let dv1 = (vu[1] - vj[1]) as i128;
                    let dv2 = (vu[2] - vj[2]) as i128;
                    let dv3 = (vu[3] - vj[3]) as i128;
                    pe_sum += dq0 * (dq0 - dv0)
                        + dq1 * (dq1 - dv1)
                        + dq2 * (dq2 - dv2)
                        + dq3 * (dq3 - dv3);
                }
            }
        }
        let total_scaled = ke_sum + (k_q * pe_sum) / (2 * scale);
        (total_scaled >> 16) as i64
    }

    /// Synchronize `Field` buffers with a local `Graph` topology rewrite (`Split` or `Merge`).
    pub fn apply_topo_event(&mut self, ev: TopoEvent) {
        match ev {
            TopoEvent::Split { u, v, w } => {
                debug_assert_eq!(w, self.q.len());
                let qu = self.q[u];
                let qv = self.q[v];
                let q_mid = project_s3(
                    [
                        qu[0] as i64 + qv[0] as i64,
                        qu[1] as i64 + qv[1] as i64,
                        qu[2] as i64 + qv[2] as i64,
                        qu[3] as i64 + qv[3] as i64,
                    ],
                    qu,
                );
                let vu = self.v[u];
                let vv = self.v[v];
                let v_mid = project_tangent(
                    [
                        (vu[0] as i64 + vv[0] as i64) / 2,
                        (vu[1] as i64 + vv[1] as i64) / 2,
                        (vu[2] as i64 + vv[2] as i64) / 2,
                        (vu[3] as i64 + vv[3] as i64) / 2,
                    ],
                    q_mid,
                );
                self.q.push(q_mid);
                self.v.push(v_mid);
                self.blocked.push(false);
                self.sponge.push(self.sponge[u] && self.sponge[v]);
                self.q_next.push(q_mid);
                self.v_next.push(v_mid);
            }
            TopoEvent::Merge { keep_old, drop, .. } => {
                let qk = self.q[keep_old];
                let qd = self.q[drop];
                let q_avg = project_s3(
                    [
                        qk[0] as i64 + qd[0] as i64,
                        qk[1] as i64 + qd[1] as i64,
                        qk[2] as i64 + qd[2] as i64,
                        qk[3] as i64 + qd[3] as i64,
                    ],
                    qk,
                );
                let vk = self.v[keep_old];
                let vd = self.v[drop];
                let v_avg = project_tangent(
                    [
                        (vk[0] as i64 + vd[0] as i64) / 2,
                        (vk[1] as i64 + vd[1] as i64) / 2,
                        (vk[2] as i64 + vd[2] as i64) / 2,
                        (vk[3] as i64 + vd[3] as i64) / 2,
                    ],
                    q_avg,
                );
                self.q[keep_old] = q_avg;
                self.v[keep_old] = v_avg;
                self.q.swap_remove(drop);
                self.v.swap_remove(drop);
                self.blocked.swap_remove(drop);
                self.sponge.swap_remove(drop);
                self.q_next.swap_remove(drop);
                self.v_next.swap_remove(drop);
            }
        }
    }

    /// Local check whether edge `(u, v)` is calm and topologically redundant for `merge_edge`.
    ///
    /// Dimension-independent topological criterion (zero hardcoded degree constants):
    /// folding the lower-degree endpoint `drop` into `keep` brings at most `1` external neighbor
    /// not already adjacent to `keep` (`extra <= 1`, i.e. `merged_deg <= deg(keep)` — the exact
    /// local topological inverse of `split_edge`).
    #[inline]
    fn is_merge_eligible(&self, graph: &Graph, u: usize, v: usize, topo: &TopoConfig) -> bool {
        let n = graph.len().min(self.q.len());
        if u == v || u >= n || v >= n {
            return false;
        }
        if self.blocked[u] || self.sponge[u] || self.blocked[v] || self.sponge[v] {
            return false;
        }
        if !graph.has_edge(u, v) || self.edge_tension(u, v) > topo.merge_th {
            return false;
        }
        let (keep, drop) = if graph.adj[u].len() >= graph.adj[v].len() {
            (u, v)
        } else {
            (v, u)
        };
        let extra = graph.adj[drop]
            .iter()
            .filter(|&&x| x != keep && !graph.adj[keep].contains(&x))
            .count();
        if extra > 1 {
            return false;
        }
        let vu = self.v[u];
        let vv = self.v[v];
        let ke_pair = (vu[0] as i64 * vu[0] as i64
            + vu[1] as i64 * vu[1] as i64
            + vu[2] as i64 * vu[2] as i64
            + vu[3] as i64 * vu[3] as i64
            + vv[0] as i64 * vv[0] as i64
            + vv[1] as i64 * vv[1] as i64
            + vv[2] as i64 * vv[2] as i64
            + vv[3] as i64 * vv[3] as i64)
            >> 16;
        ke_pair <= topo.merge_th
    }

    /// Unified coupled step: advance the `S³` wave field by 1 tick, then apply local
    /// field-driven edge splits/merges (`TopoConfig`) strictly from neighbor edge tensions.
    pub fn step_coupled(
        &mut self,
        graph: &mut Graph,
        topo: &TopoConfig,
        pinned: Option<&[bool]>,
    ) -> Vec<TopoEvent> {
        self.step(graph);
        if !topo.is_active() {
            return Vec::new();
        }
        let n = graph.len().min(self.q.len());
        let mut split_cands = Vec::new();
        let mut merge_cands = Vec::new();

        for u in 0..n {
            if self.blocked[u] || self.sponge[u] {
                continue;
            }
            for &v in &graph.adj[u] {
                if v <= u || v >= n || self.blocked[v] || self.sponge[v] {
                    continue;
                }
                let tens = self.edge_tension(u, v);
                if topo.allow_split && tens >= topo.split_th {
                    split_cands.push((u, v));
                } else if topo.allow_merge && self.is_merge_eligible(graph, u, v, topo) {
                    merge_cands.push((u, v));
                }
            }
        }

        // Isotropic deterministic shuffle via `graph`'s pure-integer PRNG.
        let rng = graph.rng_mut();
        for k in 0..split_cands.len() {
            let r = k + rng.usize_below(split_cands.len() - k);
            split_cands.swap(k, r);
        }
        for k in 0..merge_cands.len() {
            let r = k + rng.usize_below(merge_cands.len() - k);
            merge_cands.swap(k, r);
        }

        let mut events = Vec::new();
        let mut splits_done = 0usize;
        for (u, v) in split_cands {
            if splits_done >= topo.split_cap
                || (topo.max_nodes > 0 && graph.len() >= topo.max_nodes)
            {
                break;
            }
            if let Some(ev) = graph.split_edge(u, v, topo.max_deg) {
                self.apply_topo_event(ev);
                events.push(ev);
                splits_done += 1;
            }
        }

        if topo.allow_merge && !merge_cands.is_empty() {
            let mut pin_dyn: Vec<bool> = match pinned {
                Some(p) => {
                    let mut v = p.to_vec();
                    v.resize(graph.len(), false);
                    v
                }
                None => vec![false; graph.len()],
            };
            for u in 0..graph.len() {
                if self.sponge[u] || self.blocked[u] {
                    pin_dyn[u] = true;
                }
            }
            let mut merges_done = 0usize;
            for (u, v) in merge_cands {
                if merges_done >= topo.merge_cap {
                    break;
                }
                // Re-verify eligibility right before merging so earlier `swap_remove` index
                // compaction in this tick can never collapse a stale or excited pair.
                if !self.is_merge_eligible(graph, u, v, topo) {
                    continue;
                }
                let (keep_cand, drop_cand) = if graph.adj[u].len() >= graph.adj[v].len() {
                    (u, v)
                } else {
                    (v, u)
                };
                if let Some(ev) = graph.merge_edge(keep_cand, drop_cand, topo.max_deg, Some(&pin_dyn)) {
                    self.apply_topo_event(ev);
                    if let TopoEvent::Merge { drop, .. } = ev {
                        pin_dyn.swap_remove(drop);
                    }
                    events.push(ev);
                    merges_done += 1;
                }
            }
        }

        events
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
