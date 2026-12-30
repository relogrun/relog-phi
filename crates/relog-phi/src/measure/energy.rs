//! External read-only energy/charge measurement rulers and initial-condition excitation helpers.
//!
//! Separated cleanly from `core/` so measurement rulers never mix with the `DistinctionAlgebra` engine.

use relog_dc::{Fabric, HoldKind, MarkId};

use crate::core::math::{
    Q_R, Q_SCALE, det4_i128, div_round_i64, div_round_i128, div_round_q16, isqrt_u128,
    project_s3, project_tangent, u1_transport,
};
use crate::core::state::{PhiAlgebra, PhiState};


/// Relational edge tension `|q_u - q_v|² >> 16`.
#[inline]
pub fn edge_tension(fabric: &Fabric<PhiState>, u: MarkId, v: MarkId) -> i64 {
    let qu = fabric.marks[u].state.q;
    let qv = fabric.marks[v].state.q;
    let d0 = (qu[0] - qv[0]) as i64;
    let d1 = (qu[1] - qv[1]) as i64;
    let d2 = (qu[2] - qv[2]) as i64;
    let d3 = (qu[3] - qv[3]) as i64;
    (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) >> 16
}

/// Apply an initial tangent velocity kick in channel `ch` (`1..=3`) purely via retention (`prev.q`).
#[inline]
pub fn kick_channel_velocity(fabric: &mut Fabric<PhiState>, u: MarkId, ch: usize, kick: i32) {
    if u >= fabric.marks.len()
        || !fabric.marks[u].active
        || fabric.marks[u].state.pinned
        || !(1..=3).contains(&ch)
    {
        return;
    }
    let cur = fabric.marks[u].state.q;
    let prev = fabric.marks[u].prev.q;
    let mut v = [
        (cur[0] - prev[0]) as i64,
        (cur[1] - prev[1]) as i64,
        (cur[2] - prev[2]) as i64,
        (cur[3] - prev[3]) as i64,
    ];
    v[ch] += kick as i64;
    let vt = project_tangent(v, cur);
    let prev_raw = [
        cur[0] as i64 - vt[0] as i64,
        cur[1] as i64 - vt[1] as i64,
        cur[2] as i64 - vt[2] as i64,
        cur[3] as i64 - vt[3] as i64,
    ];
    fabric.marks[u].prev.q = project_s3(prev_raw, cur);
}

/// Apply an initial tangent velocity kick along `q1` purely via retention (`prev.q`).
#[inline]
pub fn kick_velocity(fabric: &mut Fabric<PhiState>, u: MarkId, dv1: i32) {
    kick_channel_velocity(fabric, u, 1, dv1);
}

/// Drive a trace to a clean `q1` wave displacement on `S³` (zero initial velocity via `prev = state`).
#[inline]
pub fn set_displacement(fabric: &mut Fabric<PhiState>, u: MarkId, disp1: i32) {
    let d1 = disp1.clamp(-(Q_R - 1), Q_R - 1) as i64;
    let q0_sq = (Q_R as i128) * (Q_R as i128) - (d1 as i128) * (d1 as i128);
    let q0 = isqrt_u128(q0_sq.max(0) as u128) as i32;
    let q = [q0, d1 as i32, 0, 0];
    fabric.marks[u].state.q = q;
    fabric.marks[u].prev.q = q;
}

/// Separate Hamiltonian energy components `(KE, E₂, E₄)` across active traces and 2/3-ary holds.
pub fn energy_components_fabric(
    fabric: &Fabric<PhiState>,
    stiffness_q: i32,
    skyrme_q: i32,
) -> (i64, i64, i64) {
    let k_q = stiffness_q as i128;
    let k4_q = skyrme_q as i128;
    let scale = Q_SCALE as i128;
    let qr = Q_R as i64;

    let mut ke_sum = 0i128;
    let mut pe_sum = 0i128;
    let mut e4_sum = 0i128;

    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        if deg == 0 {
            continue;
        }
        let mut v2 = 0i128;
        for c in 0..4 {
            let vc = (m.state.q[c] - m.prev.q[c]) as i128;
            v2 += vc * vc;
        }
        ke_sum += deg * v2;
    }

    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link {
            continue;
        }
        match h.members.len() {
            2 => {
                let (u, v) = (h.members[0], h.members[1]);
                let mu = &fabric.marks[u];
                let mv = &fabric.marks[v];
                if !mu.active || !mv.active {
                    continue;
                }
                let mut term = 0i128;
                for c in 0..4 {
                    let dq = (mu.state.q[c] - mv.state.q[c]) as i128;
                    let dv = ((mu.state.q[c] - mu.prev.q[c]) - (mv.state.q[c] - mv.prev.q[c])) as i128;
                    term += dq * (dq - dv);
                }
                // Counted once per undirected edge (`2 * term` matches summing both endpoints / 2).
                pe_sum += 2 * term;
            }
            3 if k4_q > 0 => {
                let (a, b, c_id) = (h.members[0], h.members[1], h.members[2]);
                if !fabric.marks[a].active || !fabric.marks[b].active || !fabric.marks[c_id].active {
                    continue;
                }
                let qa = fabric.marks[a].state.q;
                let qb = fabric.marks[b].state.q;
                let qc = fabric.marks[c_id].state.q;
                // Sum across the 3 corners and divide by 3 (matching legacy per-vertex sum / 3).
                for &(o, i, j) in &[(qa, qb, qc), (qb, qa, qc), (qc, qa, qb)] {
                    let d1 = [
                        (i[0] - o[0]) as i64,
                        (i[1] - o[1]) as i64,
                        (i[2] - o[2]) as i64,
                        (i[3] - o[3]) as i64,
                    ];
                    let d2 = [
                        (j[0] - o[0]) as i64,
                        (j[1] - o[1]) as i64,
                        (j[2] - o[2]) as i64,
                        (j[3] - o[3]) as i64,
                    ];
                    let s11 = div_round_i64(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2] + d1[3] * d1[3], qr);
                    let s22 = div_round_i64(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2] + d2[3] * d2[3], qr);
                    let s12 = div_round_i64(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2] + d1[3] * d2[3], qr);
                    e4_sum += ((s11 as i128) * (s22 as i128) - (s12 as i128) * (s12 as i128)).max(0);
                }
            }
            _ => {}
        }
    }

    let ke = (ke_sum >> 16) as i64;
    let e2 = (((k_q * pe_sum) / (2 * scale)) >> 16) as i64;
    let e4 = if k4_q > 0 {
        ((k4_q * e4_sum) / (3 * scale * Q_R as i128)) as i64
    } else {
        0
    };
    (ke, e2, e4)
}

/// Compute local discrete wave energy at trace `u` from retention `cur.q - prev.q` and active 2-ary holds.
#[inline]
pub fn trace_energy_e2(fabric: &Fabric<PhiState>, u: MarkId, stiffness_q: i32) -> i64 {
    let cur = fabric.marks[u].state.q;
    let prev = fabric.marks[u].prev.q;
    let vu = [
        (cur[0] - prev[0]) as i64,
        (cur[1] - prev[1]) as i64,
        (cur[2] - prev[2]) as i64,
        (cur[3] - prev[3]) as i64,
    ];
    let mut deg = 0i64;
    let mut pot_sum = 0i64;
    for &hid in &fabric.incident[u] {
        let h = &fabric.holds[hid];
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let j = if h.members[0] == u { h.members[1] } else { h.members[0] };
            deg += 1;
            let qj = fabric.marks[j].state.q;
            let pj = fabric.marks[j].prev.q;
            for c in 0..4 {
                let dq = (cur[c] - qj[c]) as i64;
                let dv = vu[c] - (qj[c] - pj[c]) as i64;
                pot_sum += dq * (dq - dv);
            }
        }
    }
    let v2 = vu[0] * vu[0] + vu[1] * vu[1] + vu[2] * vu[2] + vu[3] * vu[3];
    let ke = (deg * v2) >> 16;
    let pe = div_round_i64(
        stiffness_q as i64 * div_round_i64(pot_sum, 1 << 16),
        2 * Q_SCALE as i64,
    );
    ke + pe
}

/// Compute exact integer electric divergence `div E(u) = ∑_{v ~ u} E_{u->v}` at every mark.
pub fn vertex_div_e(fabric: &Fabric<PhiState>) -> Vec<i64> {
    let mut div = vec![0i64; fabric.marks.len()];
    for h in &fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            let e = h.val - h.prev_val;
            div[u] += e;
            div[v] -= e;
        }
    }
    div
}

/// Symplectic Maxwell energy components `(H_E, H_B)` across active 2-ary and 3-ary holds.
///
/// Uses `B(t) · B(t - 1)` for `H_B` (matching the exact Störmer–Verlet shadow Hamiltonian).
pub fn em_energy_fabric(fabric: &Fabric<PhiState>, em_c2_q: i32) -> (i64, i64) {
    let mut he_sum = 0i128;
    let mut hb_sum = 0i128;
    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link {
            continue;
        }
        if h.members.len() == 2 {
            let e = (h.val - h.prev_val) as i128;
            he_sum += e * e;
        } else if h.members.len() == 3 && em_c2_q > 0 {
            let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
            let f_cur = (fabric.directed_hold_val(a, b)
                + fabric.directed_hold_val(b, c)
                + fabric.directed_hold_val(c, a)) as i128;
            let f_prev = ((fabric.directed_hold_val(a, b) - fabric.directed_hold_rate(a, b))
                + (fabric.directed_hold_val(b, c) - fabric.directed_hold_rate(b, c))
                + (fabric.directed_hold_val(c, a) - fabric.directed_hold_rate(c, a)))
                as i128;
            hb_sum += f_cur * f_prev;
        }
    }
    let he = ((he_sum / 2) >> 12) as i64;
    let hb = if em_c2_q > 0 {
        (((em_c2_q as i128 * hb_sum) / (2 * Q_SCALE as i128)) >> 12) as i64
    } else {
        0
    };
    (he, hb)
}

/// Symplectic longitudinal Lorenz-gauge energy `H_div = (c_φ² / 2 Q_SCALE) ∑_u (div A)(t)·(div A)(t-1)`.
///
/// Identically `0` for pure transverse (`div A == 0`) electromagnetic waves, and completes the
/// exact Störmer–Verlet shadow Hamiltonian `H_E + H_B + H_div` for general coupled `AXIS_EM` waves.
pub fn em_div_energy_fabric(fabric: &Fabric<PhiState>, em_c2_q: i32) -> i64 {
    if em_c2_q <= 0 {
        return 0;
    }
    let c2_div = div_round_i64(em_c2_q as i64, 4) as i128;
    let n = fabric.marks.len();
    let mut div_cur = vec![0i128; n];
    let mut div_prev = vec![0i128; n];
    for h in &fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            div_cur[u] += h.val as i128;
            div_cur[v] -= h.val as i128;
            div_prev[u] += h.prev_val as i128;
            div_prev[v] -= h.prev_val as i128;
        }
    }
    let mut sum = 0i128;
    for u in 0..n {
        sum += div_cur[u] * div_prev[u];
    }
    (((c2_div * sum) / (2 * Q_SCALE as i128)) >> 12) as i64
}

/// Find an active 3-ary triangle hold `(u, v, w)` containing edge `(u, v)`.
pub fn find_triangle_on_edge(
    fabric: &Fabric<PhiState>,
    u: MarkId,
    v: MarkId,
) -> Option<[MarkId; 3]> {
    for &hid in &fabric.incident[u] {
        let h = &fabric.holds[hid];
        if h.active && h.kind == HoldKind::Link && h.members.len() == 3 && h.members.contains(&v) {
            let w = h
                .members
                .iter()
                .copied()
                .find(|&m| m != u && m != v)?;
            return Some([u, v, w]);
        }
    }
    None
}

/// Excite an exact divergence-free (`div A == 0`, `div E == 0` to `0` bits) closed 3-edge
/// transverse electromagnetic loop around triangle `[a, b, c]` via initial retention kick `kick`.
pub fn kick_triangle_loop(fabric: &mut Fabric<PhiState>, tri: [MarkId; 3], kick: i64) {
    let [a, b, c] = tri;
    for &(x, y) in &[(a, b), (b, c), (c, a)] {
        if let Some((eid, sgn)) = fabric.find_oriented_pair_hold(x, y) {
            fabric.holds[eid].prev_val -= sgn * kick;
        }
    }
}

/// Inject an exact divergence-free (`div J == 0`) closed-loop current increment `j` into `A_e`
/// around triangle `[a, b, c]` (used by monochromatic transverse wave emitters).
pub fn inject_triangle_loop_j(fabric: &mut Fabric<PhiState>, tri: [MarkId; 3], j: i64) {
    let [a, b, c] = tri;
    for &(x, y) in &[(a, b), (b, c), (c, a)] {
        if let Some((eid, sgn)) = fabric.find_oriented_pair_hold(x, y) {
            fabric.holds[eid].val += sgn * j;
        }
    }
}

/// Symplectic on-site potential energies `(E_π, E_V4)` matching `PhiAlgebra::apply_step`
/// on `AXIS_V4` (using the exact `M_u = 2 * deg(u) / Q_R` Hamiltonian mass matrix and
/// half-step midpoint averaging `(V(cur) + V(prev)) / 2` for Störmer–Verlet consistency).
pub fn potential_energy_fabric(fabric: &Fabric<PhiState>, pion_m_q: i32, v4_q: i32) -> (i64, i64) {
    if pion_m_q == 0 && v4_q == 0 {
        return (0, 0);
    }
    let mut epi_sum = 0i128;
    let mut ev4_sum = 0i128;
    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        if deg == 0 {
            continue;
        }
        let du_c = (Q_R - m.state.q[0]) as i128;
        let du_p = (Q_R - m.prev.q[0]) as i128;
        if pion_m_q != 0 {
            epi_sum += deg * (pion_m_q as i128) * (du_c + du_p);
        }
        if v4_q != 0 {
            let s1_c = du_c >> 1;
            let s2_c = (s1_c * s1_c) >> 16;
            let s4_c = (s2_c * s2_c) >> 16;
            let s1_p = du_p >> 1;
            let s2_p = (s1_p * s1_p) >> 16;
            let s4_p = (s2_p * s2_p) >> 16;
            ev4_sum += deg * (v4_q as i128) * (s4_c + s4_p);
        }
    }
    let e_pi = (epi_sum >> 16) as i64;
    let e_v4 = (ev4_sum >> 16) as i64;
    (e_pi, e_v4)
}

/// Set an exact pure `U(1)` internal phase rotation rate `omega_q` (Q16 rad/tick) on trace `u`
/// for either the baryon layer (`is_electron = false`) or electron layer (`is_electron = true`),
/// purely via retention (`prev = R_{-omega_q}(cur)`).
#[inline]
pub fn set_u1_isorotation(fabric: &mut Fabric<PhiState>, u: MarkId, omega_q: i64, is_electron: bool) {
    if u >= fabric.marks.len() || !fabric.marks[u].active || fabric.marks[u].state.pinned {
        return;
    }
    if is_electron {
        let cur = fabric.marks[u].state.qe;
        fabric.marks[u].prev.qe = u1_transport(cur, -omega_q);
    } else {
        let cur = fabric.marks[u].state.q;
        fabric.marks[u].prev.q = u1_transport(cur, -omega_q);
    }
}

/// Exact integer local `U(1)` Noether charge density `ρ_N(u) = deg(u) · (q1·v2 - q2·v1) / Q_R`
/// for either the baryon (`is_electron = false`) or electron (`is_electron = true`) layer.
pub fn noether_charge_fabric(fabric: &Fabric<PhiState>, is_electron: bool) -> Vec<i64> {
    let mut rho = vec![0i64; fabric.marks.len()];
    let qr = Q_R as i128;
    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        if deg == 0 {
            continue;
        }
        let (cur, prev) = if is_electron {
            (m.state.qe, m.prev.qe)
        } else {
            (m.state.q, m.prev.q)
        };
        let v1 = (cur[1] - prev[1]) as i128;
        let v2 = (cur[2] - prev[2]) as i128;
        let num = deg * (cur[1] as i128 * v2 - cur[2] as i128 * v1);
        rho[m.id] = div_round_i128(num, qr) as i64;
    }
    rho
}

/// Separate gauge-covariant Hamiltonian energy components `(KE, E₂, E₄)` for either
/// the baryon layer (`is_electron = false`, transport `-A`) or electron layer (`is_electron = true`,
/// transport `+A`) when `use_u1` is enabled.
pub fn layer_energy_components_fabric(
    fabric: &Fabric<PhiState>,
    stiffness_q: i32,
    skyrme_q: i32,
    is_electron: bool,
    use_u1: bool,
) -> (i64, i64, i64) {
    let k_q = stiffness_q as i128;
    let k4_q = skyrme_q as i128;
    let scale = Q_SCALE as i128;
    let qr = Q_R as i64;
    let q_sign = if is_electron { 1i64 } else { -1i64 };

    let mut ke_sum = 0i128;
    let mut pe_sum = 0i128;
    let mut e4_sum = 0i128;

    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        if deg == 0 {
            continue;
        }
        let (cur, prev) = if is_electron {
            (m.state.qe, m.prev.qe)
        } else {
            (m.state.q, m.prev.q)
        };
        let mut v2 = 0i128;
        for c in 0..4 {
            let vc = (cur[c] - prev[c]) as i128;
            v2 += vc * vc;
        }
        ke_sum += deg * v2;
    }

    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link {
            continue;
        }
        match h.members.len() {
            2 => {
                let (u, v) = (h.members[0], h.members[1]);
                let mu = &fabric.marks[u];
                let mv = &fabric.marks[v];
                if !mu.active || !mv.active {
                    continue;
                }
                let (qu, pu, qv_raw, pv_raw) = if is_electron {
                    (mu.state.qe, mu.prev.qe, mv.state.qe, mv.prev.qe)
                } else {
                    (mu.state.q, mu.prev.q, mv.state.q, mv.prev.q)
                };
                let (qv, pv) = if use_u1 {
                    (
                        u1_transport(qv_raw, q_sign * h.val),
                        u1_transport(pv_raw, q_sign * h.prev_val),
                    )
                } else {
                    (qv_raw, pv_raw)
                };
                let mut term = 0i128;
                for c in 0..4 {
                    let dq_cur = (qu[c] - qv[c]) as i128;
                    let dq_prev = (pu[c] - pv[c]) as i128;
                    term += dq_cur * dq_prev;
                }
                pe_sum += 2 * term;
            }
            3 if k4_q > 0 => {
                let (a, b, c_id) = (h.members[0], h.members[1], h.members[2]);
                if !fabric.marks[a].active || !fabric.marks[b].active || !fabric.marks[c_id].active {
                    continue;
                }
                let get_q = |id: MarkId| {
                    if is_electron {
                        fabric.marks[id].state.qe
                    } else {
                        fabric.marks[id].state.q
                    }
                };
                let qa = get_q(a);
                let qb = get_q(b);
                let qc = get_q(c_id);
                let get_a = |u: MarkId, v: MarkId| -> i64 {
                    if use_u1 {
                        q_sign * fabric.directed_hold_val(u, v)
                    } else {
                        0
                    }
                };
                let corners = [
                    (qa, u1_transport(qb, get_a(a, b)), u1_transport(qc, get_a(a, c_id))),
                    (qb, u1_transport(qa, get_a(b, a)), u1_transport(qc, get_a(b, c_id))),
                    (qc, u1_transport(qa, get_a(c_id, a)), u1_transport(qb, get_a(c_id, b))),
                ];
                for &(o, i, j) in &corners {
                    let d1 = [
                        (i[0] - o[0]) as i64,
                        (i[1] - o[1]) as i64,
                        (i[2] - o[2]) as i64,
                        (i[3] - o[3]) as i64,
                    ];
                    let d2 = [
                        (j[0] - o[0]) as i64,
                        (j[1] - o[1]) as i64,
                        (j[2] - o[2]) as i64,
                        (j[3] - o[3]) as i64,
                    ];
                    let s11 = div_round_i64(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2] + d1[3] * d1[3], qr);
                    let s22 = div_round_i64(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2] + d2[3] * d2[3], qr);
                    let s12 = div_round_i64(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2] + d1[3] * d2[3], qr);
                    e4_sum += ((s11 as i128) * (s22 as i128) - (s12 as i128) * (s12 as i128)).max(0);
                }
            }
            _ => {}
        }
    }

    let ke = (ke_sum >> 16) as i64;
    let e2 = (((k_q * pe_sum) / (2 * scale)) >> 16) as i64;
    let e4 = if k4_q > 0 {
        ((k4_q * e4_sum) / (3 * scale * Q_R as i128)) as i64
    } else {
        0
    };
    (ke, e2, e4)
}

/// Fast `O(N)` symplectic kinetic energy `KE` for either the baryon (`is_electron = false`) or
/// electron (`is_electron = true`) layer, bit-exact with `layer_energy_components_fabric(...).0`.
pub fn layer_kinetic_energy_fabric(fabric: &Fabric<PhiState>, is_electron: bool) -> i64 {
    let mut ke_sum = 0i128;
    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        let (cur, prev) = if is_electron {
            (m.state.qe, m.prev.qe)
        } else {
            (m.state.q, m.prev.q)
        };
        let mut v2 = 0i128;
        for c in 0..4 {
            let vc = (cur[c] - prev[c]) as i128;
            v2 += vc * vc;
        }
        ke_sum += deg * v2;
    }
    (ke_sum >> 16) as i64
}

/// Symplectic on-site potential energies `(E_π, E_V4)` for the electronic layer `S³_e`.
pub fn electron_potential_energy_fabric(
    fabric: &Fabric<PhiState>,
    e_pion_m_q: i32,
    e_v4_q: i32,
) -> (i64, i64) {
    if e_pion_m_q == 0 && e_v4_q == 0 {
        return (0, 0);
    }
    let mut epi_sum = 0i128;
    let mut ev4_sum = 0i128;
    for m in &fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        let deg = fabric.pair_degree(m.id) as i128;
        if deg == 0 {
            continue;
        }
        let du_c = (Q_R - m.state.qe[0]) as i128;
        let du_p = (Q_R - m.prev.qe[0]) as i128;
        if e_pion_m_q != 0 {
            epi_sum += deg * (e_pion_m_q as i128) * (du_c + du_p);
        }
        if e_v4_q != 0 {
            let s1_c = du_c >> 1;
            let s2_c = (s1_c * s1_c) >> 16;
            let s4_c = (s2_c * s2_c) >> 16;
            let s1_p = du_p >> 1;
            let s2_p = (s1_p * s1_p) >> 16;
            let s4_p = (s2_p * s2_p) >> 16;
            ev4_sum += deg * (e_v4_q as i128) * (s4_c + s4_p);
        }
    }
    let e_pi = (epi_sum >> 16) as i64;
    let e_v4 = (ev4_sum >> 16) as i64;
    (e_pi, e_v4)
}


/// Compute electrostatic 4-potential interaction energy `H_self = (f_q / (Q_SCALE * Q_R)) * ∑ φ_sum · (ρ_p - ρ_e)`
/// and fixed-`φ` external potential `H_ext = 2 * H_self` over all active 4-ary tetrahedra.
///
/// With the Hamiltonian mass matrix `M_u = 2 * deg(u) / Q_R`, the exact variational force in
/// `step_s3_fiber` satisfies `M_u · F_coul(u) == -∂H_ext / ∂q_u` (and `-∂H_self / ∂q_u` when
/// `φ` tracks `ρ_p - ρ_e` quasistatically).
pub fn coulomb_energy_fabric(fabric: &Fabric<PhiState>, alg: &PhiAlgebra) -> (i64, i64) {
    if alg.coul_f_q == 0 {
        return (0, 0);
    }
    let mut sum_ext = 0i128;
    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
            continue;
        }
        let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
        let (sa, sb, sc, sd) = (
            &fabric.marks[a].state,
            &fabric.marks[b].state,
            &fabric.marks[c].state,
            &fabric.marks[d].state,
        );
        let phi_sum = sa.phi as i128 + sb.phi as i128 + sc.phi as i128 + sd.phi as i128;
        if phi_sum == 0 {
            continue;
        }
        let mut rho_q = 0i128;
        if alg.stiffness_q != 0 {
            let det_p = det4_i128(
                sa.q.map(|x| x as i64),
                sb.q.map(|x| x as i64),
                sc.q.map(|x| x as i64),
                sd.q.map(|x| x as i64),
            );
            rho_q += div_round_i128(det_p, 1i128 << 48);
        }
        if alg.e_stiffness_q != 0 {
            let det_e = det4_i128(
                sa.qe.map(|x| x as i64),
                sb.qe.map(|x| x as i64),
                sc.qe.map(|x| x as i64),
                sd.qe.map(|x| x as i64),
            );
            rho_q -= div_round_i128(det_e, 1i128 << 48);
        }
        sum_ext += phi_sum * rho_q;
    }
    let den = (Q_SCALE as i128) * (Q_R as i128);
    let h_self = div_round_i128((alg.coul_f_q as i128) * sum_ext, den) as i64;
    let h_ext = div_round_i128(2 * (alg.coul_f_q as i128) * sum_ext, den) as i64;
    (h_self, h_ext)
}

/// Isospin-aware electrostatic 4-potential energy `(H_self, H_ext)` using `q_frac = (4*Q_R + ∑ iso) / 8`.
pub fn coulomb_energy_isospin_fabric(fabric: &Fabric<PhiState>, alg: &PhiAlgebra) -> (i64, i64) {
    if alg.coul_f_q == 0 {
        return (0, 0);
    }
    let mut sum_ext = 0i128;
    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
            continue;
        }
        let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
        let (sa, sb, sc, sd) = (
            &fabric.marks[a].state,
            &fabric.marks[b].state,
            &fabric.marks[c].state,
            &fabric.marks[d].state,
        );
        let phi_sum = sa.phi as i128 + sb.phi as i128 + sc.phi as i128 + sd.phi as i128;
        if phi_sum == 0 {
            continue;
        }
        let mut rho_q = 0i128;
        if alg.stiffness_q != 0 {
            let iso_sum = sa.iso as i64 + sb.iso as i64 + sc.iso as i64 + sd.iso as i64;
            let q_frac = div_round_i64(4 * (Q_R as i64) + iso_sum, 8).clamp(0, Q_R as i64);
            if q_frac != 0 {
                let det_p = det4_i128(
                    sa.q.map(|x| x as i64),
                    sb.q.map(|x| x as i64),
                    sc.q.map(|x| x as i64),
                    sd.q.map(|x| x as i64),
                );
                let rho_raw = div_round_i128(det_p, 1i128 << 48) as i64;
                rho_q += div_round_q16(rho_raw * q_frac) as i128;
            }
        }
        if alg.e_stiffness_q != 0 {
            let det_e = det4_i128(
                sa.qe.map(|x| x as i64),
                sb.qe.map(|x| x as i64),
                sc.qe.map(|x| x as i64),
                sd.qe.map(|x| x as i64),
            );
            rho_q -= div_round_i128(det_e, 1i128 << 48);
        }
        sum_ext += phi_sum * rho_q;
    }
    let den = (Q_SCALE as i128) * (Q_R as i128);
    let h_self = div_round_i128((alg.coul_f_q as i128) * sum_ext, den) as i64;
    let h_ext = div_round_i128(2 * (alg.coul_f_q as i128) * sum_ext, den) as i64;
    (h_self, h_ext)
}

