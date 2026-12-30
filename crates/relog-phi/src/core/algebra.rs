//! Shared `S³` distinction algebra (`PhiAlgebra`) implementation on top of `relog-dc`.
//!
//! Hard invariants:
//! - Integer-only arithmetic (no `f32`/`f64`).
//! - Coordinate-free (`q = [q0, q1, q2, q3]` on discrete `S³`, `|q| ≈ Q_R`).
//! - Wave / soliton inertia comes directly from `relog-dc` retention (`cur.q - prev.q`),
//!   with no separate velocity vector in `PhiState`.

use relog_dc::{AxisId, DistinctionAlgebra, FoldSummary, HoldCoupling, Projection, Remainder};

pub use crate::core::math::*;
pub use crate::core::state::*;
pub use crate::measure::energy::*;

/// Reference anti-rest target pole on `S³` for exact integer Brouwer degree `diff3`.
const P_STAR: [i64; 4] = [-Q_R as i64, 13, 17, 23];


#[inline]
fn axes_bits(axes: &[AxisId]) -> u32 {
    let mut m = 0u32;
    for &ax in axes {
        if ax < 32 {
            m |= 1u32 << ax;
        }
    }
    m
}

#[inline]
fn has_bit(mask: u32, ax: AxisId) -> bool {
    (mask & (1u32 << ax)) != 0
}

#[inline]
fn u1_pair_norm(o: [i32; 4], p: [i32; 4], angle_q: i64) -> i64 {
    if angle_q == 0 {
        let d0 = p[0] as i64 - o[0] as i64;
        let d1 = p[1] as i64 - o[1] as i64;
        let d2 = p[2] as i64 - o[2] as i64;
        let d3 = p[3] as i64 - o[3] as i64;
        return ((d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) as u64).isqrt() as i64;
    }
    let (c, s) = int_cos_sin_q16(angle_q);
    let (o0, o1, o2, o3) = (o[0] as i128, o[1] as i128, o[2] as i128, o[3] as i128);
    let (p0, p1, p2, p3) = (p[0] as i128, p[1] as i128, p[2] as i128, p[3] as i128);
    let n_o = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
    let n_p = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
    let dot_rot = div_round_i128(
        (o1 * p1 + o2 * p2) * (c as i128) + (o1 * p2 - o2 * p1) * (s as i128),
        Q_R as i128,
    );
    let n2 = (n_o + n_p - 2 * (o0 * p0 + o3 * p3 + dot_rot)).max(0) as u128;
    isqrt_u128(n2) as i64
}

#[inline]
fn e4_corner_dg(qo: [i32; 4], qi: [i32; 4], qj: [i32; 4], a_oi: i64, a_oj: i64, q_sign: i64) -> i128 {
    let pi = u1_transport(qi, q_sign * a_oi);
    let pj = u1_transport(qj, q_sign * a_oj);
    let d1 = [
        (pi[0] - qo[0]) as i64,
        (pi[1] - qo[1]) as i64,
        (pi[2] - qo[2]) as i64,
        (pi[3] - qo[3]) as i64,
    ];
    let d2 = [
        (pj[0] - qo[0]) as i64,
        (pj[1] - qo[1]) as i64,
        (pj[2] - qo[2]) as i64,
        (pj[3] - qo[3]) as i64,
    ];
    let s22 = div_round_q16(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2] + d2[3] * d2[3]) as i128;
    let s12 = div_round_q16(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2] + d1[3] * d2[3]) as i128;
    let w1 = s22 * d1[1] as i128 - s12 * d2[1] as i128;
    let w2 = s22 * d1[2] as i128 - s12 * d2[2] as i128;
    (q_sign as i128) * (w2 * pi[1] as i128 - w1 * pi[2] as i128)
}

#[inline]
fn e4_edge_current(
    qs: [[i32; 4]; 3],
    a: [i64; 3],
    q_sign: i64,
    couplings: (i32, i32, i32),
) -> i64 {
    let (em_g, k2, k4) = couplings;
    if em_g == 0 || k2 == 0 || k4 == 0 {
        return 0;
    }
    let [qu, qv, qc] = qs;
    let [a_uv, a_uc, a_vc] = a;
    let dg_u = e4_corner_dg(qu, qv, qc, a_uv, a_uc, q_sign);
    let dg_v = e4_corner_dg(qv, qu, qc, -a_uv, a_vc, q_sign);
    let diff = dg_u - dg_v;
    if diff == 0 {
        return 0;
    }
    let num = -(em_g as i128) * (k4 as i128) * diff;
    let den = 3i128 * (k2 as i128) * (Q_SCALE as i128) * (Q_R as i128) * (Q_R as i128);
    div_round_i128(num, den) as i64
}

#[inline]
fn diff2_fiber(a: [i64; 4], b: [i64; 4]) -> ([i64; 4], i64) {
    if a == [0; 4] || b == [0; 4] || a == b {
        return ([0; 4], 0);
    }
    let s11 = div_round_q16(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
    let s22 = div_round_q16(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3]);
    let s12 = div_round_q16(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
    let area2 = ((s11 as i128) * (s22 as i128) - (s12 as i128) * (s12 as i128)).max(0);
    let area = isqrt_u128(area2 as u128) as i64;
    let c1 = s22 - s12;
    let c2 = s11 - s12;
    (
        [
            c1 * a[0] + c2 * b[0],
            c1 * a[1] + c2 * b[1],
            c1 * a[2] + c2 * b[2],
            c1 * a[3] + c2 * b[3],
        ],
        area,
    )
}

#[inline]
fn diff2_fiber_vec(a: [i64; 4], b: [i64; 4]) -> [i64; 4] {
    if a == [0; 4] || b == [0; 4] || a == b {
        return [0; 4];
    }
    let s11 = div_round_q16(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
    let s22 = div_round_q16(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3]);
    let s12 = div_round_q16(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
    let c1 = s22 - s12;
    let c2 = s11 - s12;
    [
        c1 * a[0] + c2 * b[0],
        c1 * a[1] + c2 * b[1],
        c1 * a[2] + c2 * b[2],
        c1 * a[3] + c2 * b[3],
    ]
}

#[inline]
fn diff3_fiber(origin_q: [i32; 4], d1: [i64; 4], d2: [i64; 4], d3: [i64; 4]) -> i64 {
    let q0 = [
        origin_q[0] as i64,
        origin_q[1] as i64,
        origin_q[2] as i64,
        origin_q[3] as i64,
    ];
    let qa = [q0[0] + d1[0], q0[1] + d1[1], q0[2] + d1[2], q0[3] + d1[3]];
    let qb = [q0[0] + d2[0], q0[1] + d2[1], q0[2] + d2[2], q0[3] + d2[3]];
    let qc = [q0[0] + d3[0], q0[1] + d3[1], q0[2] + d3[2], q0[3] + d3[3]];
    let d = det4_i128(q0, qa, qb, qc);
    if d == 0 {
        return 0;
    }
    let c0 = det4_i128(P_STAR, qa, qb, qc);
    let c1 = det4_i128(q0, P_STAR, qb, qc);
    let c2 = det4_i128(q0, qa, P_STAR, qc);
    let c3 = det4_i128(q0, qa, qb, P_STAR);
    if d > 0 && c0 > 0 && c1 > 0 && c2 > 0 && c3 > 0 {
        1
    } else if d < 0 && c0 < 0 && c1 < 0 && c2 < 0 && c3 < 0 {
        -1
    } else {
        0
    }
}


#[derive(Clone, Copy)]
struct FiberStepParams {
    k2: i64,
    k4: i64,
    coul_f: i64,
    pion_m: i32,
    v4: i32,
    keep: i64,
    extra_force: [i64; 4],
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_s3_fiber(
    cur_q: [i32; 4],
    prev_q: [i32; 4],
    d1: [i64; 4],
    d2: [i64; 4],
    fc: [i64; 4],
    degree: usize,
    p: FiberStepParams,
    axes: &[AxisId],
) -> [i32; 4] {
    let deg = degree as i64;
    let q = [
        cur_q[0] as i64,
        cur_q[1] as i64,
        cur_q[2] as i64,
        cur_q[3] as i64,
    ];
    let mut force = [0i64; 4];
    let denom4 = (deg as i128) * (Q_R as i128) * (Q_SCALE as i128);
    let denom_c = (deg as i128) * (Q_SCALE as i128);
    for c in 0..4 {
        let lap = div_round_i64(d1[c], deg);
        let f2 = div_round_q12(lap * p.k2);
        let f4 = if p.k4 != 0 {
            div_round_i128((p.k4 as i128) * (d2[c] as i128), denom4) as i64
        } else {
            0
        };
        let fc_c = if p.coul_f != 0 && fc[c] != 0 {
            div_round_i128((p.coul_f as i128) * (fc[c] as i128), denom_c) as i64
        } else {
            0
        };
        force[c] = f2 + f4 + fc_c + p.extra_force[c];
    }
    if axes.contains(&AXIS_V4) {
        if p.pion_m != 0 {
            force[0] += p.pion_m as i64;
        }
        if p.v4 != 0 {
            let s1 = ((Q_R - cur_q[0]) as i128) >> 1;
            let s2 = (s1 * s1) >> 16;
            let s3 = (s2 * s1) >> 16;
            force[0] += div_round_i128(2 * (p.v4 as i128) * s3, Q_R as i128) as i64;
        }
    }
    let mut vu = [0i64; 4];
    for c in 0..4 {
        let v_raw = (cur_q[c] as i64 - prev_q[c] as i64) + force[c];
        vu[c] = if p.keep < Q_SCALE as i64 {
            div_round_q12(v_raw * p.keep)
        } else {
            v_raw
        };
    }
    let vt = project_tangent(vu, cur_q);
    if vt == [0, 0, 0, 0] && axes.contains(&AXIS_EM) && !axes.contains(&AXIS_S1_PLANAR) {
        return cur_q;
    }
    let mut raw = [
        q[0] + vt[0] as i64,
        q[1] + vt[1] as i64,
        q[2] + vt[2] as i64,
        q[3] + vt[3] as i64,
    ];
    if axes.contains(&AXIS_S1_PLANAR) {
        raw[2] = 0;
        raw[3] = 0;
    }
    project_s3(raw, cur_q)
}



#[inline]
fn signed_cof3_quad(q: [[i64; 4]; 4]) -> [[i128; 4]; 4] {
    let mut c = [[0i128; 4]; 4];
    if !(q[1] == q[2] || q[1] == q[3] || q[2] == q[3]) {
        c[0] = cof3_i128(q[1], q[2], q[3]);
    }
    if !(q[0] == q[2] || q[0] == q[3] || q[2] == q[3]) {
        let r = cof3_i128(q[0], q[2], q[3]);
        c[1] = [-r[0], -r[1], -r[2], -r[3]];
    }
    if !(q[0] == q[1] || q[0] == q[3] || q[1] == q[3]) {
        c[2] = cof3_i128(q[0], q[1], q[3]);
    }
    if !(q[0] == q[1] || q[0] == q[2] || q[1] == q[2]) {
        let r = cof3_i128(q[0], q[1], q[2]);
        c[3] = [-r[0], -r[1], -r[2], -r[3]];
    }
    c
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn quad_em_layer(
    cur_q: [[i32; 4]; 4],
    prev_q: [[i32; 4]; 4],
    phi_sum: i128,
    ac_sum: [i128; 4],
    adot_sum: [i128; 4],
    q_sign: i128,
    q_frac: i128,
    coul_g_q: i32,
    coul_f_q: i32,
    compute_f_iso: bool,
) -> (i64, [i64; 6], [[i64; 4]; 4], i64) {
    let all_same_cur = cur_q[0] == cur_q[1] && cur_q[1] == cur_q[2] && cur_q[2] == cur_q[3];
    let all_same_prev = prev_q[0] == prev_q[1] && prev_q[1] == prev_q[2] && prev_q[2] == prev_q[3];
    if all_same_cur && all_same_prev && cur_q[0] == prev_q[0] {
        return (0, [0; 6], [[0; 4]; 4], 0);
    }

    let q: [[i64; 4]; 4] = cur_q.map(|s| s.map(|x| x as i64));
    let p: [[i64; 4]; 4] = prev_q.map(|s| s.map(|x| x as i64));
    let mut m = [[0i64; 4]; 4];
    let mut v = [[0i64; 4]; 4];
    let mut any_vel = false;
    for i in 0..4 {
        for c in 0..4 {
            m[i][c] = q[i][c] + p[i][c];
            v[i][c] = q[i][c] - p[i][c];
            if v[i][c] != 0 {
                any_vel = true;
            }
        }
    }

    let cofs_cur = signed_cof3_quad(q);
    let det_cur: i128 = if cur_q[0] == cur_q[1]
        || cur_q[0] == cur_q[2]
        || cur_q[0] == cur_q[3]
        || cofs_cur[0] == [0i128; 4]
    {
        0
    } else {
        (q[0][0] as i128) * cofs_cur[0][0]
            + (q[0][1] as i128) * cofs_cur[0][1]
            + (q[0][2] as i128) * cofs_cur[0][2]
            + (q[0][3] as i128) * cofs_cur[0][3]
    };
    let rho_raw = div_round_i128(det_cur, 1i128 << 48);
    let rho = div_round_i128(q_sign * rho_raw * q_frac, Q_R as i128) as i64;

    let any_a = ac_sum != [0; 4] || adot_sum != [0; 4];
    let need_m = any_vel || (coul_f_q != 0 && any_a);
    let cofs_m = if need_m {
        signed_cof3_quad(m)
    } else {
        [[0i128; 4]; 4]
    };

    // Outward topological flux across each face `k` (`F_k = s_k · (v_a + v_b + v_c) · cof3(m_a, m_b, m_c)`).
    // Note `cofs_m[k]` already includes `s_k = (-1)^k` and factor `8` from `m = q + p = 2 * mid`.
    const FACE_VERTS: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    let mut f_flux = [0i128; 4];
    if any_vel {
        for k in 0..4 {
            let [a, b, cc] = FACE_VERTS[k];
            let mut wk = [0i128; 4];
            for c in 0..4 {
                wk[c] = (v[a][c] + v[b][c] + v[cc][c]) as i128;
            }
            f_flux[k] = wk[0] * cofs_m[k][0]
                + wk[1] * cofs_m[k][1]
                + wk[2] * cofs_m[k][2]
                + wk[3] * cofs_m[k][3];
        }
    }

    // Exact primal edge current `J_{i->j} = (F_i - F_j) / 3` satisfying `div(J)_u = -Δ_t ρ_u`.
    const EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut j_edges = [0i64; 6];
    if any_vel && coul_g_q != 0 && q_frac != 0 {
        let den_j = 3i128 * (Q_SCALE as i128) * (Q_R as i128) * (1i128 << 51);
        for (ei, &(i, j)) in EDGE_PAIRS.iter().enumerate() {
            let df = f_flux[i] - f_flux[j];
            if df != 0 {
                let num = q_sign * q_frac * (coul_g_q as i128) * df;
                j_edges[ei] = div_round_i128(num, den_j) as i64;
            }
        }
    }

    let mut fc = [[0i64; 4]; 4];
    let mut f_iso = 0i64;
    if coul_f_q != 0 {
        if compute_f_iso {
            let mut fi_acc = 0i128;
            if phi_sum != 0 && rho_raw != 0 {
                fi_acc -= div_round_i128(phi_sum * rho_raw, 4 * (Q_R as i128));
            }
            if any_vel && ac_sum != [0; 4] {
                let mut af = 0i128;
                for k in 0..4 {
                    af += ac_sum[k] * f_flux[k];
                }
                if af != 0 {
                    fi_acc += div_round_i128(af, 12i128 * (Q_R as i128) * (1i128 << 51));
                }
            }
            f_iso = fi_acc as i64;
        }

        if q_frac != 0 {
            let mut fc_num = [[0i128; 4]; 4];
            // 1. Static scalar potential force `-q * phi_sum * cof_cur[m]`.
            // Scaled by `3 * 8 = 24` to share the exact `3 * 2^51` denominator with `A`-forces.
            let phi_w = q_sign * div_round_i128(phi_sum * q_frac, Q_R as i128);
            if phi_w != 0 {
                for m_idx in 0..4 {
                    if cofs_cur[m_idx] != [0i128; 4] {
                        for c in 0..4 {
                            fc_num[m_idx][c] -= 24i128 * phi_w * cofs_cur[m_idx][c];
                        }
                    }
                }
            }

            // 2. Inductive electric force (`-q * ∂_t A`) and magnetic Lorentz force (`q * v × B`).
            if any_a {
                for k in 0..4 {
                    let [a, b, cc] = FACE_VERTS[k];
                    let sgn: i128 = if k % 2 == 0 { 1 } else { -1 };
                    let adot_w = q_sign * div_round_i128(adot_sum[k] * q_frac, Q_R as i128);
                    if adot_w != 0 && cofs_m[k] != [0i128; 4] {
                        for &mv in &[a, b, cc] {
                            for c in 0..4 {
                                fc_num[mv][c] -= adot_w * cofs_m[k][c];
                            }
                        }
                    }
                    let ac_w = q_sign * div_round_i128(ac_sum[k] * q_frac, Q_R as i128);
                    if any_vel && ac_w != 0 {
                        let wk = [
                            v[a][0] + v[b][0] + v[cc][0],
                            v[a][1] + v[b][1] + v[cc][1],
                            v[a][2] + v[b][2] + v[cc][2],
                            v[a][3] + v[b][3] + v[cc][3],
                        ];
                        let d1 = cof3_i128(v[a], m[b], m[cc]);
                        let d2 = cof3_i128(m[a], v[b], m[cc]);
                        let d3 = cof3_i128(m[a], m[b], v[cc]);
                        let dck = [
                            sgn * (d1[0] + d2[0] + d3[0]),
                            sgn * (d1[1] + d2[1] + d3[1]),
                            sgn * (d1[2] + d2[2] + d3[2]),
                            sgn * (d1[3] + d2[3] + d3[3]),
                        ];
                        for &mv in &[a, b, cc] {
                            for c in 0..4 {
                                fc_num[mv][c] -= 2i128 * ac_w * dck[c];
                            }
                        }
                        let fa = cof3_i128(wk, m[b], m[cc]);
                        let fb = cof3_i128(wk, m[a], m[cc]);
                        let fcc = cof3_i128(wk, m[a], m[b]);
                        for c in 0..4 {
                            fc_num[a][c] -= 2i128 * sgn * ac_w * fa[c];
                            fc_num[b][c] += 2i128 * sgn * ac_w * fb[c];
                            fc_num[cc][c] -= 2i128 * sgn * ac_w * fcc[c];
                        }
                    }
                }
            }

            let den_f = 3i128 * (1i128 << 51);
            for m_idx in 0..4 {
                for c in 0..4 {
                    if fc_num[m_idx][c] != 0 {
                        fc[m_idx][c] = div_round_i128(fc_num[m_idx][c], den_f) as i64;
                    }
                }
            }
        }
    }

    (rho, j_edges, fc, f_iso)
}

impl DistinctionAlgebra<PhiState> for PhiAlgebra {
    type Diff = S3Diff;

    fn zero_diff(&self) -> S3Diff {
        S3Diff::default()
    }

    #[inline]
    fn diff1(&self, origin: &PhiState, peer: &PhiState, axes: &[AxisId]) -> (S3Diff, AxisId, i64) {
        let mask = axes_bits(axes);
        let dp = [
            peer.q[0] as i64 - origin.q[0] as i64,
            peer.q[1] as i64 - origin.q[1] as i64,
            peer.q[2] as i64 - origin.q[2] as i64,
            peer.q[3] as i64 - origin.q[3] as i64,
        ];
        let np2 = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] + dp[3] * dp[3]) as u64;
        let mag_p = np2.isqrt() as i64;
        let use_em = has_bit(mask, AXIS_EM);
        let use_iso = has_bit(mask, AXIS_ISOSPIN);
        let dphi = if use_em {
            peer.phi as i64 - origin.phi as i64
        } else {
            0
        };
        let diso = if use_iso {
            peer.iso as i64 - origin.iso as i64
        } else {
            0
        };
        let use_e = has_bit(mask, AXIS_ELECTRON) || has_bit(mask, AXIS_CHARGE_L);
        if !use_e {
            let mut mag = mag_p;
            if use_em {
                mag = mag.max(dphi.abs());
            }
            if use_iso {
                mag = mag.max(diso.abs());
            }
            return (
                S3Diff {
                    dp,
                    dphi,
                    diso,
                    ..S3Diff::default()
                },
                AXIS_E2,
                mag,
            );
        }
        let de = [
            peer.qe[0] as i64 - origin.qe[0] as i64,
            peer.qe[1] as i64 - origin.qe[1] as i64,
            peer.qe[2] as i64 - origin.qe[2] as i64,
            peer.qe[3] as i64 - origin.qe[3] as i64,
        ];
        let ne2 = (de[0] * de[0] + de[1] * de[1] + de[2] * de[2] + de[3] * de[3]) as u64;
        let mag_e = ne2.isqrt() as i64;
        let mut mag = if has_bit(mask, AXIS_E2) {
            mag_p.max(mag_e)
        } else {
            mag_e
        };
        if use_em {
            mag = mag.max(dphi.abs());
        }
        if use_iso {
            mag = mag.max(diso.abs());
        }
        (
            S3Diff {
                dp,
                de,
                dphi,
                diso,
                ..S3Diff::default()
            },
            AXIS_E2,
            mag,
        )
    }

    #[inline]
    fn diff1_vec(&self, origin: &PhiState, peer: &PhiState, axes: &[AxisId]) -> S3Diff {
        let mask = axes_bits(axes);
        let dp = [
            peer.q[0] as i64 - origin.q[0] as i64,
            peer.q[1] as i64 - origin.q[1] as i64,
            peer.q[2] as i64 - origin.q[2] as i64,
            peer.q[3] as i64 - origin.q[3] as i64,
        ];
        let de = if has_bit(mask, AXIS_ELECTRON) || has_bit(mask, AXIS_CHARGE_L) {
            [
                peer.qe[0] as i64 - origin.qe[0] as i64,
                peer.qe[1] as i64 - origin.qe[1] as i64,
                peer.qe[2] as i64 - origin.qe[2] as i64,
                peer.qe[3] as i64 - origin.qe[3] as i64,
            ]
        } else {
            [0; 4]
        };
        let dphi = if has_bit(mask, AXIS_EM) {
            peer.phi as i64 - origin.phi as i64
        } else {
            0
        };
        let diso = if has_bit(mask, AXIS_ISOSPIN) {
            peer.iso as i64 - origin.iso as i64
        } else {
            0
        };
        S3Diff {
            dp,
            de,
            dphi,
            diso,
            ..S3Diff::default()
        }
    }

    #[inline]
    fn diff1_on_hold(
        &self,
        origin: &PhiState,
        peer: &PhiState,
        hold_val: i64,
        _hold_prev: i64,
        axes: &[AxisId],
    ) -> (S3Diff, AxisId, i64) {
        let mask = axes_bits(axes);
        let use_u1_transport =
            has_bit(mask, AXIS_EM) && hold_val != 0 && self.coul_g_q == 0 && self.coul_f_q == 0;
        let use_p = has_bit(mask, AXIS_E2);
        let use_el = has_bit(mask, AXIS_ELECTRON);
        if !use_u1_transport || (!use_p && !use_el) {
            return self.diff1(origin, peer, axes);
        }
        let (dp, mag_p) = if use_p {
            let pt = u1_transport(peer.q, -hold_val);
            let d = [
                pt[0] as i64 - origin.q[0] as i64,
                pt[1] as i64 - origin.q[1] as i64,
                pt[2] as i64 - origin.q[2] as i64,
                pt[3] as i64 - origin.q[3] as i64,
            ];
            (d, u1_pair_norm(origin.q, peer.q, hold_val))
        } else {
            let d = [
                peer.q[0] as i64 - origin.q[0] as i64,
                peer.q[1] as i64 - origin.q[1] as i64,
                peer.q[2] as i64 - origin.q[2] as i64,
                peer.q[3] as i64 - origin.q[3] as i64,
            ];
            let np2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]) as u64;
            (d, np2.isqrt() as i64)
        };
        let use_e_any = use_el || has_bit(mask, AXIS_CHARGE_L);
        let (de, mag_e) = if use_el {
            // Electronic layer carries opposite `U(1)` charge `-1`: transport peer by `+A`.
            let pt = u1_transport(peer.qe, hold_val);
            let d = [
                pt[0] as i64 - origin.qe[0] as i64,
                pt[1] as i64 - origin.qe[1] as i64,
                pt[2] as i64 - origin.qe[2] as i64,
                pt[3] as i64 - origin.qe[3] as i64,
            ];
            (d, u1_pair_norm(origin.qe, peer.qe, -hold_val))
        } else if use_e_any {
            let d = [
                peer.qe[0] as i64 - origin.qe[0] as i64,
                peer.qe[1] as i64 - origin.qe[1] as i64,
                peer.qe[2] as i64 - origin.qe[2] as i64,
                peer.qe[3] as i64 - origin.qe[3] as i64,
            ];
            let ne2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]) as u64;
            (d, ne2.isqrt() as i64)
        } else {
            ([0; 4], 0)
        };
        let use_em = has_bit(mask, AXIS_EM);
        let use_iso = has_bit(mask, AXIS_ISOSPIN);
        let dphi = if use_em {
            peer.phi as i64 - origin.phi as i64
        } else {
            0
        };
        let diso = if use_iso {
            peer.iso as i64 - origin.iso as i64
        } else {
            0
        };
        let mut mag = if use_e_any {
            if use_p { mag_p.max(mag_e) } else { mag_e }
        } else {
            mag_p
        };
        if use_em {
            mag = mag.max(dphi.abs());
        }
        if use_iso {
            mag = mag.max(diso.abs());
        }
        (
            S3Diff {
                dp,
                de,
                dphi,
                diso,
                ..S3Diff::default()
            },
            AXIS_E2,
            mag,
        )
    }

    #[inline]
    fn diff1_on_hold_vec(
        &self,
        origin: &PhiState,
        peer: &PhiState,
        hold_val: i64,
        _hold_prev: i64,
        axes: &[AxisId],
    ) -> S3Diff {
        let mask = axes_bits(axes);
        let use_u1_transport =
            has_bit(mask, AXIS_EM) && hold_val != 0 && self.coul_g_q == 0 && self.coul_f_q == 0;
        let use_p = has_bit(mask, AXIS_E2);
        let use_el = has_bit(mask, AXIS_ELECTRON);
        if !use_u1_transport || (!use_p && !use_el) {
            return self.diff1_vec(origin, peer, axes);
        }
        let dp = if use_p {
            let pt = u1_transport(peer.q, -hold_val);
            [
                pt[0] as i64 - origin.q[0] as i64,
                pt[1] as i64 - origin.q[1] as i64,
                pt[2] as i64 - origin.q[2] as i64,
                pt[3] as i64 - origin.q[3] as i64,
            ]
        } else {
            [
                peer.q[0] as i64 - origin.q[0] as i64,
                peer.q[1] as i64 - origin.q[1] as i64,
                peer.q[2] as i64 - origin.q[2] as i64,
                peer.q[3] as i64 - origin.q[3] as i64,
            ]
        };
        let de = if use_el {
            let pt = u1_transport(peer.qe, hold_val);
            [
                pt[0] as i64 - origin.qe[0] as i64,
                pt[1] as i64 - origin.qe[1] as i64,
                pt[2] as i64 - origin.qe[2] as i64,
                pt[3] as i64 - origin.qe[3] as i64,
            ]
        } else if has_bit(mask, AXIS_CHARGE_L) {
            [
                peer.qe[0] as i64 - origin.qe[0] as i64,
                peer.qe[1] as i64 - origin.qe[1] as i64,
                peer.qe[2] as i64 - origin.qe[2] as i64,
                peer.qe[3] as i64 - origin.qe[3] as i64,
            ]
        } else {
            [0; 4]
        };
        let dphi = if has_bit(mask, AXIS_EM) {
            peer.phi as i64 - origin.phi as i64
        } else {
            0
        };
        let diso = if has_bit(mask, AXIS_ISOSPIN) {
            peer.iso as i64 - origin.iso as i64
        } else {
            0
        };
        S3Diff {
            dp,
            de,
            dphi,
            diso,
            ..S3Diff::default()
        }
    }

    fn enable_hold_dynamics(&self, axes: &[AxisId]) -> bool {
        axes.contains(&AXIS_EM)
    }

    #[inline]
    fn hold_curvature(&self, flux: i64, flux_prev: i64, axes: &[AxisId]) -> i64 {
        if (flux == 0 && flux_prev == 0) || !axes.contains(&AXIS_EM) {
            return 0;
        }
        let mut num = (flux as i128) * (self.em_c2_q as i128);
        if self.em_damp_q != 0 {
            num += ((flux - flux_prev) as i128) * (self.em_damp_q as i128);
        }
        div_round_i128(num, Q_SCALE as i128) as i64
    }

    #[inline]
    fn hold_divergence(&self, div: i64, div_prev: i64, axes: &[AxisId]) -> i64 {
        if (div == 0 && div_prev == 0) || !axes.contains(&AXIS_EM) {
            return 0;
        }
        // Simplicial 3D Hodge star ratio `1/4` matches longitudinal `d₀ δ₁` and scalar `Δ₀`
        // wave speed `1:1` with transverse `δ₂ d₁` curl-curl waves on closed `S³`.
        let c2_div = div_round_i64(self.em_c2_q as i64, 4);
        let d_div = div_round_i64(self.em_damp_q as i64, 4);
        let mut num = (div as i128) * (c2_div as i128);
        if d_div != 0 {
            num += ((div - div_prev) as i128) * (d_div as i128);
        }
        div_round_i128(num, Q_SCALE as i128) as i64
    }

    fn tri_hold_current(
        &self,
        states: [&PhiState; 3],
        hold_vals: [i64; 3],
        axes: &[AxisId],
    ) -> [i64; 3] {
        if !axes.contains(&AXIS_EM)
            || !axes.contains(&AXIS_E4)
            || self.coul_g_q != 0
            || self.coul_f_q != 0
        {
            return [0, 0, 0];
        }
        let need_p =
            axes.contains(&AXIS_E2) && self.em_g_q != 0 && self.stiffness_q != 0 && self.skyrme_q != 0;
        let need_e = axes.contains(&AXIS_ELECTRON)
            && self.em_ge_q != 0
            && self.e_stiffness_q != 0
            && self.e_skyrme_q != 0;
        if !need_p && !need_e {
            return [0, 0, 0];
        }
        let [sa, sb, sc] = states;
        let [v_ab, v_bc, v_ca] = hold_vals;
        let mut out = [0i64; 3];
        if need_p {
            let (qa, qb, qc) = (sa.q, sb.q, sc.q);
            let c_p = (self.em_g_q, self.stiffness_q, self.skyrme_q);
            out[0] += e4_edge_current([qa, qb, qc], [v_ab, -v_ca, v_bc], -1, c_p);
            out[1] += e4_edge_current([qb, qc, qa], [v_bc, -v_ab, v_ca], -1, c_p);
            out[2] += e4_edge_current([qc, qa, qb], [v_ca, -v_bc, v_ab], -1, c_p);
        }
        if need_e {
            let (qa, qb, qc) = (sa.qe, sb.qe, sc.qe);
            let c_e = (self.em_ge_q, self.e_stiffness_q, self.e_skyrme_q);
            out[0] += e4_edge_current([qa, qb, qc], [v_ab, -v_ca, v_bc], 1, c_e);
            out[1] += e4_edge_current([qb, qc, qa], [v_bc, -v_ab, v_ca], 1, c_e);
            out[2] += e4_edge_current([qc, qa, qb], [v_ca, -v_bc, v_ab], 1, c_e);
        }
        out
    }

    fn hold_step(
        &self,
        u: &PhiState,
        _u_prev: &PhiState,
        v: &PhiState,
        _v_prev: &PhiState,
        val: i64,
        prev_val: i64,
        coupling: HoldCoupling,
        axes: &[AxisId],
    ) -> i64 {
        if !axes.contains(&AXIS_EM) || (u.pinned && v.pinned) {
            return val;
        }
        let e_old = val - prev_val;
        let use_phase_mode = self.coul_g_q == 0 && self.coul_f_q == 0;
        let need_p = use_phase_mode && self.em_g_q != 0 && axes.contains(&AXIS_E2);
        let need_e = use_phase_mode && self.em_ge_q != 0 && axes.contains(&AXIS_ELECTRON);
        let mut j_net = 0i64;
        if need_p || need_e {
            let (c, s) = int_cos_sin_q16(val);
            let den = (Q_R as i128) * (Q_R as i128) * (Q_SCALE as i128);
            if need_p {
                let (u1, u2) = (u.q[1] as i128, u.q[2] as i128);
                let (v1, v2) = (v.q[1] as i128, v.q[2] as i128);
                let raw_p = (u1 * v2 - u2 * v1) * (c as i128) - (u1 * v1 + u2 * v2) * (s as i128);
                j_net += div_round_i128(raw_p * (self.em_g_q as i128), den) as i64;
            }
            if need_e {
                let (u1, u2) = (u.qe[1] as i128, u.qe[2] as i128);
                let (v1, v2) = (v.qe[1] as i128, v.qe[2] as i128);
                let raw_e = (u1 * v2 - u2 * v1) * (c as i128) + (u1 * v1 + u2 * v2) * (s as i128);
                j_net -= div_round_i128(raw_e * (self.em_ge_q as i128), den) as i64;
            }
        }
        let e_new = e_old - coupling.curl - coupling.div_grad + j_net;
        val + e_new
    }

    #[inline]
    fn diff2(&self, d1: &S3Diff, d2: &S3Diff, axes: &[AxisId]) -> (S3Diff, i64) {
        let mask = axes_bits(axes);
        if !has_bit(mask, AXIS_E4) {
            return (S3Diff::default(), 0);
        }
        let do_p = has_bit(mask, AXIS_E2) && self.skyrme_q != 0;
        let do_e = has_bit(mask, AXIS_ELECTRON) && self.e_skyrme_q != 0;
        if !do_p && !do_e {
            return (S3Diff::default(), 0);
        }
        let (dp, area_p) = if do_p {
            diff2_fiber(d1.dp, d2.dp)
        } else {
            ([0; 4], 0)
        };
        let (de, area_e) = if do_e {
            diff2_fiber(d1.de, d2.de)
        } else {
            ([0; 4], 0)
        };
        (
            S3Diff {
                dp,
                de,
                ..S3Diff::default()
            },
            area_p.max(area_e),
        )
    }

    #[inline]
    fn diff2_vec(&self, d1: &S3Diff, d2: &S3Diff, axes: &[AxisId]) -> S3Diff {
        let mask = axes_bits(axes);
        if !has_bit(mask, AXIS_E4) {
            return S3Diff::default();
        }
        let do_p = has_bit(mask, AXIS_E2) && self.skyrme_q != 0;
        let do_e = has_bit(mask, AXIS_ELECTRON) && self.e_skyrme_q != 0;
        if !do_p && !do_e {
            return S3Diff::default();
        }
        let dp = if do_p {
            diff2_fiber_vec(d1.dp, d2.dp)
        } else {
            [0; 4]
        };
        let de = if do_e {
            diff2_fiber_vec(d1.de, d2.de)
        } else {
            [0; 4]
        };
        S3Diff {
            dp,
            de,
            ..S3Diff::default()
        }
    }

    fn diff3(
        &self,
        origin: &PhiState,
        d1: &S3Diff,
        d2: &S3Diff,
        d3: &S3Diff,
        axes: &[AxisId],
    ) -> i64 {
        let has_b = axes.contains(&AXIS_CHARGE_B);
        let has_l = axes.contains(&AXIS_CHARGE_L);
        match (has_b, has_l) {
            (true, true) => {
                diff3_fiber(origin.q, d1.dp, d2.dp, d3.dp)
                    - diff3_fiber(origin.qe, d1.de, d2.de, d3.de)
            }
            (false, true) => diff3_fiber(origin.qe, d1.de, d2.de, d3.de),
            (true, false) => diff3_fiber(origin.q, d1.dp, d2.dp, d3.dp),
            (false, false) => 0,
        }
    }

    fn enable_quad_hold_feedback(&self, axes: &[AxisId]) -> bool {
        let mask = axes_bits(axes);
        has_bit(mask, AXIS_EM) && (self.coul_g_q != 0 || self.coul_f_q != 0)
    }

    fn quad_hold_feedback(
        &self,
        states: [&PhiState; 4],
        prev_states: [&PhiState; 4],
        edge_vals: [i64; 6],
        edge_prev: [i64; 6],
        axes: &[AxisId],
    ) -> ([S3Diff; 4], [i64; 6]) {
        let mask = axes_bits(axes);
        if !has_bit(mask, AXIS_EM) || (self.coul_g_q == 0 && self.coul_f_q == 0) {
            return ([S3Diff::default(); 4], [0; 6]);
        }
        let [sa, sb, sc, sd] = states;
        let [pa, pb, pc, pd] = prev_states;
        let phi_sum = sa.phi as i128 + sb.phi as i128 + sc.phi as i128 + sd.phi as i128;
        let ev = edge_vals.map(|x| x as i128);
        let ep = edge_prev.map(|x| x as i128);
        let ac_sum = [
            ev[0] + ev[1] + ev[2],
            -ev[0] + ev[3] + ev[4],
            -ev[1] - ev[3] + ev[5],
            -ev[2] - ev[4] - ev[5],
        ];
        let ap_sum = [
            ep[0] + ep[1] + ep[2],
            -ep[0] + ep[3] + ep[4],
            -ep[1] - ep[3] + ep[5],
            -ep[2] - ep[4] - ep[5],
        ];
        let adot_sum = [
            ac_sum[0] - ap_sum[0],
            ac_sum[1] - ap_sum[1],
            ac_sum[2] - ap_sum[2],
            ac_sum[3] - ap_sum[3],
        ];

        let mut out = [S3Diff::default(); 4];
        let mut j_tot = [0i64; 6];
        let need_p = has_bit(mask, AXIS_E2);
        let need_e = has_bit(mask, AXIS_ELECTRON);
        let use_iso = has_bit(mask, AXIS_ISOSPIN);

        if need_p {
            let (q_frac, iso_in_range) = if use_iso {
                let iso_sum = sa.iso as i64 + sb.iso as i64 + sc.iso as i64 + sd.iso as i64;
                let raw_q = 4 * (Q_R as i64) + iso_sum;
                let in_rng = raw_q >= 0 && raw_q <= 8 * (Q_R as i64);
                (div_round_i64(raw_q, 8).clamp(0, Q_R as i64) as i128, in_rng)
            } else {
                (Q_R as i128, false)
            };
            let (rho_p, j_p, fc_p, f_iso) = quad_em_layer(
                [sa.q, sb.q, sc.q, sd.q],
                [pa.q, pb.q, pc.q, pd.q],
                phi_sum,
                ac_sum,
                adot_sum,
                1,
                q_frac,
                self.coul_g_q,
                self.coul_f_q,
                use_iso && iso_in_range,
            );
            if rho_p != 0 {
                for slot in &mut out {
                    slot.dphi += rho_p;
                }
            }
            if f_iso != 0 {
                for slot in &mut out {
                    slot.f_iso += f_iso;
                }
            }
            for i in 0..4 {
                out[i].fc_p = fc_p[i];
            }
            for k in 0..6 {
                j_tot[k] += j_p[k];
            }
        }
        if need_e {
            let (rho_e, j_e, fc_e, _) = quad_em_layer(
                [sa.qe, sb.qe, sc.qe, sd.qe],
                [pa.qe, pb.qe, pc.qe, pd.qe],
                phi_sum,
                ac_sum,
                adot_sum,
                -1,
                Q_R as i128,
                self.coul_g_q,
                self.coul_f_q,
                false,
            );
            if rho_e != 0 {
                for slot in &mut out {
                    slot.dphi += rho_e;
                }
            }
            for i in 0..4 {
                out[i].fc_e = fc_e[i];
            }
            for k in 0..6 {
                j_tot[k] += j_e[k];
            }
        }
        (out, j_tot)
    }

    fn max_active_arity(&self, axes: &[AxisId]) -> usize {
        if axes.contains(&AXIS_CHARGE_B)
            || axes.contains(&AXIS_CHARGE_L)
            || (axes.contains(&AXIS_EM) && (self.coul_g_q != 0 || self.coul_f_q != 0))
        {
            4
        } else if axes.contains(&AXIS_E4) || axes.contains(&AXIS_EM) {
            3
        } else {
            2
        }
    }

    fn enable_trace_dynamics(&self, axes: &[AxisId]) -> bool {
        let mask = axes_bits(axes);
        has_bit(mask, AXIS_E2)
            || has_bit(mask, AXIS_ELECTRON)
            || has_bit(mask, AXIS_EM)
            || has_bit(mask, AXIS_ISOSPIN)
            || has_bit(mask, AXIS_WEAK)
            || has_bit(mask, AXIS_V4)
    }

    fn enable_tri_diff2(&self, axes: &[AxisId]) -> bool {
        let mask = axes_bits(axes);
        if !has_bit(mask, AXIS_E4) {
            return false;
        }
        let do_p = has_bit(mask, AXIS_E2) && self.skyrme_q != 0;
        let do_e = has_bit(mask, AXIS_ELECTRON) && self.e_skyrme_q != 0;
        do_p || do_e
    }

    fn enable_tri_hold_current(&self, axes: &[AxisId]) -> bool {
        let mask = axes_bits(axes);
        if !has_bit(mask, AXIS_EM)
            || !has_bit(mask, AXIS_E4)
            || self.coul_g_q != 0
            || self.coul_f_q != 0
        {
            return false;
        }
        let need_p = has_bit(mask, AXIS_E2)
            && self.em_g_q != 0
            && self.stiffness_q != 0
            && self.skyrme_q != 0;
        let need_e = has_bit(mask, AXIS_ELECTRON)
            && self.em_ge_q != 0
            && self.e_stiffness_q != 0
            && self.e_skyrme_q != 0;
        need_p || need_e
    }

    fn enable_quad_diff3(&self, axes: &[AxisId]) -> bool {
        let mask = axes_bits(axes);
        has_bit(mask, AXIS_CHARGE_B) || has_bit(mask, AXIS_CHARGE_L)
    }

    fn accum_diff(&self, acc: &mut S3Diff, delta: &S3Diff) {
        for c in 0..4 {
            acc.dp[c] += delta.dp[c];
            acc.de[c] += delta.de[c];
            acc.fc_p[c] += delta.fc_p[c];
            acc.fc_e[c] += delta.fc_e[c];
        }
        acc.dphi += delta.dphi;
        acc.diso += delta.diso;
        acc.f_iso += delta.f_iso;
    }

    fn apply_step(
        &self,
        cur: &PhiState,
        prev: &PhiState,
        net_d1: &S3Diff,
        net_d2: &S3Diff,
        degree: usize,
        axes: &[AxisId],
    ) -> PhiState {
        let mut next = *cur;
        if cur.pinned || degree == 0 {
            return next;
        }
        let mask = axes_bits(axes);
        let use_e4 = has_bit(mask, AXIS_E4);
        let use_damp = has_bit(mask, AXIS_DAMP);
        let use_em = has_bit(mask, AXIS_EM);
        let use_iso = has_bit(mask, AXIS_ISOSPIN);
        let use_weak = has_bit(mask, AXIS_WEAK);
        let coul_f = if use_em { self.coul_f_q as i64 } else { 0 };
        if has_bit(mask, AXIS_E2) {
            let p = FiberStepParams {
                k2: self.stiffness_q as i64,
                k4: if use_e4 { self.skyrme_q as i64 } else { 0 },
                coul_f,
                pion_m: self.pion_m_q,
                v4: self.v4_q,
                keep: if use_damp {
                    self.keep_bulk_q as i64
                } else {
                    Q_SCALE as i64
                },
                extra_force: [0; 4],
            };
            next.q = step_s3_fiber(
                cur.q,
                prev.q,
                net_d1.dp,
                net_d2.dp,
                net_d2.fc_p,
                degree,
                p,
                axes,
            );
        }
        if has_bit(mask, AXIS_ELECTRON) {
            let mut weak_f = [0i64; 4];
            if use_weak && use_iso && self.weak_g_q != 0 {
                let iso_i = cur.iso as i64;
                let diso_rate = iso_i - prev.iso as i64;
                let qr2 = (Q_R as i64) * (Q_R as i64);
                let sin2 = qr2 - iso_i * iso_i;
                if diso_rate != 0 && sin2 > 0 {
                    let eff_rate = div_round_i64(diso_rate * sin2, qr2);
                    if eff_rate != 0 {
                        let tgt = [cur.q[0], cur.q[1], -cur.q[2], -cur.q[3]];
                        let w_rate = (self.weak_g_q as i64) * eff_rate;
                        let den = (Q_SCALE as i64) * (Q_R as i64);
                        for c in 0..4 {
                            weak_f[c] = div_round_i64(w_rate * ((tgt[c] - cur.qe[c]) as i64), den);
                        }
                    }
                }
            }
            let p = FiberStepParams {
                k2: self.e_stiffness_q as i64,
                k4: if use_e4 { self.e_skyrme_q as i64 } else { 0 },
                coul_f,
                pion_m: self.e_pion_m_q,
                v4: self.e_v4_q,
                keep: if use_damp {
                    self.e_keep_bulk_q as i64
                } else {
                    Q_SCALE as i64
                },
                extra_force: weak_f,
            };
            next.qe = step_s3_fiber(
                cur.qe,
                prev.qe,
                net_d1.de,
                net_d2.de,
                net_d2.fc_e,
                degree,
                p,
                axes,
            );
        }
        if use_em {
            // Unified 0-form wave equation sharing `em_c2_q` with simplicial Hodge ratio `1/4`
            // (balancing mean 3D vertex degree `~13.5` against mean edge triangle count `~5.2`).
            let c2_phi = div_round_i64(self.em_c2_q as i64, 4);
            let vel = cur.phi as i64 - prev.phi as i64;
            let keep_phi = (Q_SCALE - self.coul_damp_q).clamp(0, Q_SCALE) as i64;
            let damp_vel = div_round_q12(vel * keep_phi);
            let lap = div_round_i128(
                (net_d1.dphi as i128) * (c2_phi as i128),
                Q_SCALE as i128,
            ) as i64;
            let mass_term = div_round_q12((cur.phi as i64) * self.coul_m2_q as i64);
            let src = div_round_i128(
                (net_d2.dphi as i128) * (c2_phi as i128) * (self.coul_g_q as i128),
                (Q_SCALE as i128) * (Q_SCALE as i128),
            ) as i64;
            next.phi = (cur.phi as i64 + damp_vel + lap - mass_term + src)
                .clamp(-1_000_000_000, 1_000_000_000) as i32;
        }
        if use_iso {
            let deg = degree as i64;
            let qr = Q_R as i64;
            let iso_i = cur.iso as i64;
            let lap_iso = div_round_i64(net_d1.diso * (self.iso_k_q as i64), deg * (Q_SCALE as i64));
            let w_core = (qr - cur.q[0] as i64).max(0);
            let (f_well, f_bias) = if w_core > (qr >> 5) {
                let t2 = div_round_q16(qr * qr - iso_i * iso_i);
                let cubic = div_round_q16(iso_i * t2);
                let fw = div_round_i128(
                    (self.iso_well_q as i128) * (w_core as i128) * (cubic as i128),
                    2 * (qr as i128) * (qr as i128),
                ) as i64;
                let fb = if self.iso_bias_q != 0 && w_core > qr {
                    div_round_i64((self.iso_bias_q as i64) * w_core, 2 * qr)
                } else {
                    0
                };
                (fw, fb)
            } else {
                let fw = -div_round_i64((self.iso_well_q as i64) * iso_i, 2 * qr);
                (fw, 0)
            };
            let f_coul_iso = if use_em && self.coul_f_q != 0 && net_d2.f_iso != 0 {
                div_round_i128(
                    (self.coul_f_q as i128) * (net_d2.f_iso as i128),
                    (deg as i128) * (Q_SCALE as i128),
                ) as i64
            } else {
                0
            };
            let v_raw = (cur.iso as i64 - prev.iso as i64) + lap_iso + f_well + f_bias + f_coul_iso;
            let keep_iso = if use_damp {
                self.iso_keep_q as i64
            } else {
                Q_SCALE as i64
            };
            let v_iso = if keep_iso < Q_SCALE as i64 {
                div_round_q12(v_raw * keep_iso)
            } else {
                v_raw
            };
            let lim = (qr * 3) / 2;
            next.iso = (iso_i + v_iso).clamp(-lim, lim) as i32;
        }
        next
    }

    fn mediate_split(&self, locus: &[&PhiState], _rem: &Remainder, _axes: &[AxisId]) -> PhiState {
        let a = locus[0];
        let b = locus.get(1).copied().unwrap_or(a);
        let sum_p = [
            a.q[0] as i64 + b.q[0] as i64,
            a.q[1] as i64 + b.q[1] as i64,
            a.q[2] as i64 + b.q[2] as i64,
            a.q[3] as i64 + b.q[3] as i64,
        ];
        let sum_e = [
            a.qe[0] as i64 + b.qe[0] as i64,
            a.qe[1] as i64 + b.qe[1] as i64,
            a.qe[2] as i64 + b.qe[2] as i64,
            a.qe[3] as i64 + b.qe[3] as i64,
        ];
        PhiState {
            q: project_s3(sum_p, a.q),
            qe: project_s3(sum_e, a.qe),
            phi: div_round_i64(a.phi as i64 + b.phi as i64, 2) as i32,
            iso: div_round_i64(a.iso as i64 + b.iso as i64, 2) as i32,
            q_debt: 0,
            q_clicks: 0,
            q_sum_f: 0,
            q_sum_df: 0,
            q_flux_ticks: 0,
            bell_axis_q: 0,
            bell_outcome: 0,
            pinned: false,
            protected: false,
        }
    }

    fn mediate_split_prev(
        &self,
        prev_locus: &[&PhiState],
        med_state: &PhiState,
        _rem: &Remainder,
        _axes: &[AxisId],
    ) -> PhiState {
        let a = prev_locus[0];
        let b = prev_locus.get(1).copied().unwrap_or(a);
        let sum_p = [
            a.q[0] as i64 + b.q[0] as i64,
            a.q[1] as i64 + b.q[1] as i64,
            a.q[2] as i64 + b.q[2] as i64,
            a.q[3] as i64 + b.q[3] as i64,
        ];
        let sum_e = [
            a.qe[0] as i64 + b.qe[0] as i64,
            a.qe[1] as i64 + b.qe[1] as i64,
            a.qe[2] as i64 + b.qe[2] as i64,
            a.qe[3] as i64 + b.qe[3] as i64,
        ];
        PhiState {
            q: project_s3(sum_p, med_state.q),
            qe: project_s3(sum_e, med_state.qe),
            phi: div_round_i64(a.phi as i64 + b.phi as i64, 2) as i32,
            iso: div_round_i64(a.iso as i64 + b.iso as i64, 2) as i32,
            ..*med_state
        }
    }

    fn allow_split_pair(
        &self,
        u_cur: &PhiState,
        _u_prev: &PhiState,
        v_cur: &PhiState,
        _v_prev: &PhiState,
        _axes: &[AxisId],
    ) -> bool {
        !u_cur.pinned && !v_cur.pinned
    }

    fn merge_traces(&self, kept: &PhiState, dropped: &PhiState) -> PhiState {
        let sum_p = [
            kept.q[0] as i64 + dropped.q[0] as i64,
            kept.q[1] as i64 + dropped.q[1] as i64,
            kept.q[2] as i64 + dropped.q[2] as i64,
            kept.q[3] as i64 + dropped.q[3] as i64,
        ];
        let sum_e = [
            kept.qe[0] as i64 + dropped.qe[0] as i64,
            kept.qe[1] as i64 + dropped.qe[1] as i64,
            kept.qe[2] as i64 + dropped.qe[2] as i64,
            kept.qe[3] as i64 + dropped.qe[3] as i64,
        ];
        PhiState {
            q: project_s3(sum_p, kept.q),
            qe: project_s3(sum_e, kept.qe),
            phi: div_round_i64(kept.phi as i64 + dropped.phi as i64, 2) as i32,
            iso: div_round_i64(kept.iso as i64 + dropped.iso as i64, 2) as i32,
            ..*kept
        }
    }

    fn allow_merge_pair(
        &self,
        kept_cur: &PhiState,
        kept_prev: &PhiState,
        drop_cur: &PhiState,
        drop_prev: &PhiState,
        _axes: &[AxisId],
    ) -> bool {
        if kept_cur.pinned
            || drop_cur.pinned
            || kept_cur.protected
            || drop_cur.protected
        {
            return false;
        }
        let mut ke_pair = 0i64;
        for c in 0..4 {
            let dk = (kept_cur.q[c] - kept_prev.q[c]) as i64;
            let dd = (drop_cur.q[c] - drop_prev.q[c]) as i64;
            ke_pair += dk * dk + dd * dd;
        }
        (ke_pair >> 16) <= self.merge_ke_th
    }

    fn merge_traces_prev(
        &self,
        _kept_cur: &PhiState,
        kept_prev: &PhiState,
        _drop_cur: &PhiState,
        drop_prev: &PhiState,
        merged: &PhiState,
    ) -> PhiState {
        let sum_p = [
            kept_prev.q[0] as i64 + drop_prev.q[0] as i64,
            kept_prev.q[1] as i64 + drop_prev.q[1] as i64,
            kept_prev.q[2] as i64 + drop_prev.q[2] as i64,
            kept_prev.q[3] as i64 + drop_prev.q[3] as i64,
        ];
        let sum_e = [
            kept_prev.qe[0] as i64 + drop_prev.qe[0] as i64,
            kept_prev.qe[1] as i64 + drop_prev.qe[1] as i64,
            kept_prev.qe[2] as i64 + drop_prev.qe[2] as i64,
            kept_prev.qe[3] as i64 + drop_prev.qe[3] as i64,
        ];
        PhiState {
            q: project_s3(sum_p, merged.q),
            qe: project_s3(sum_e, merged.qe),
            phi: div_round_i64(kept_prev.phi as i64 + drop_prev.phi as i64, 2) as i32,
            iso: div_round_i64(kept_prev.iso as i64 + drop_prev.iso as i64, 2) as i32,
            ..*merged
        }
    }

    fn project_invariant(
        &self,
        members: &[&PhiState],
        summary: &FoldSummary,
        axes: &[AxisId],
    ) -> Projection {
        if axes.contains(&AXIS_VALENCE) {
            let l_charge = summary.diff3_total;
            let closed_shell = l_charge > 0 && (l_charge % 2 == 0);
            let mag = if closed_shell {
                0
            } else if l_charge == 0 {
                (Q_R / 2) as i64
            } else {
                Q_R as i64
            };
            return Projection {
                invariant: l_charge,
                axis: AXIS_VALENCE,
                magnitude: mag,
            };
        }
        if axes.contains(&AXIS_SPINOR) {
            let sign = if members.first().is_some_and(|m| m.q[0] < 0) {
                -1
            } else {
                1
            };
            return Projection {
                invariant: sign,
                axis: AXIS_SPINOR,
                magnitude: 0,
            };
        }
        if axes.contains(&AXIS_SO3) {
            // Coarse `SO(3)` cannot distinguish `-I` from `+I` (`R(-q) == R(q)`), so it always
            // projects `+1`, while reporting live belt tension as a remainder on `AXIS_SPINOR`.
            return Projection {
                invariant: 1,
                axis: AXIS_SPINOR,
                magnitude: summary.max_diff1,
            };
        }
        if axes.contains(&AXIS_CORE_INTEGRITY) {
            let has_core = members.iter().any(|m| m.q[0] < -(Q_R / 2));
            let inv = if summary.diff3_total != 0 {
                summary.diff3_total
            } else if has_core {
                1
            } else {
                0
            };
            return Projection {
                invariant: inv,
                axis: AXIS_CORE_INTEGRITY,
                magnitude: if inv == 0 {
                    summary.max_diff1.max(100)
                } else {
                    0
                },
            };
        }
        Projection {
            invariant: summary.diff3_total,
            axis: AXIS_E2,
            magnitude: summary.max_retention_diff,
        }
    }

    fn lift_state(
        &self,
        members: &[&PhiState],
        proj: &Projection,
        axes: &[AxisId],
    ) -> Option<PhiState> {
        if axes.contains(&AXIS_VALENCE) {
            let deepest_nuc = members.iter().min_by_key(|m| m.q[0])?;
            let qe_lift = if proj.magnitude == 0 {
                [Q_R, 0, 0, 0]
            } else {
                members.iter().min_by_key(|m| m.qe[0]).map_or([Q_R, 0, 0, 0], |m| m.qe)
            };
            return Some(PhiState::with_pair(deepest_nuc.q, qe_lift, false));
        }
        if axes.contains(&AXIS_SPINOR) {
            let q0 = if proj.invariant < 0 { -Q_R } else { Q_R };
            return Some(PhiState::with_q([q0, 0, 0, 0], false));
        }
        if axes.contains(&AXIS_CORE_INTEGRITY) {
            let deepest = members.iter().min_by_key(|m| m.q[0])?;
            return Some(**deepest);
        }
        None
    }

    fn latent_accumulate(
        &self,
        state: &mut PhiState,
        prev: &PhiState,
        local_flux: i128,
        local_accel: i128,
        axes: &[AxisId],
    ) {
        if !axes.contains(&AXIS_QUANTUM) || local_flux <= 0 {
            return;
        }
        // Re-arm a detector that crossed `<= 0` on an earlier tick when it lost a global race
        // or was below `q_work_fn`, preventing permanent deadlock.
        if state.q_debt <= 0 {
            if prev.q_debt <= 0 && self.q_rearm > 0 {
                state.q_debt = state.q_debt.saturating_add(self.q_rearm);
            }
            return;
        }
        let step = (local_flux >> self.q_flux_shift).min(i64::MAX as i128) as i64;
        if step > 0 {
            state.q_flux_ticks = state.q_flux_ticks.saturating_add(1);
            if state.q_flux_ticks > self.q_warmup_ticks {
                let a_step = (local_accel >> self.q_flux_shift).min(i64::MAX as i128) as i64;
                state.q_sum_f = state.q_sum_f.saturating_add(step);
                state.q_sum_df = state.q_sum_df.saturating_add(a_step);
            }
            if self.q_work_fn == 0 || state.q_flux_ticks > self.q_ready_ticks {
                state.q_debt = state.q_debt.saturating_sub(step);
            }
        }
    }

    fn latent_ready(
        &self,
        state: &PhiState,
        prev: &PhiState,
        hold_val: i64,
        local_flux: i128,
        axes: &[AxisId],
    ) -> Option<i64> {
        if axes.contains(&AXIS_BELL) {
            if hold_val <= 0 || state.bell_outcome != 0 {
                return None;
            }
            if local_flux >= (hold_val as i128) {
                let live_wave = axes.contains(&AXIS_E2) || self.em_g_q != 0;
                if live_wave
                    && state.qe == [Q_R, 0, 0, 0]
                    && state.q[1] == 0
                    && state.q[2] == 0
                {
                    return None;
                }
                return Some(0);
            }
            return None;
        }
        if !axes.contains(&AXIS_QUANTUM) || hold_val <= 0 || local_flux <= 0 {
            return None;
        }
        if self.q_work_fn > 0 {
            if state.q_flux_ticks <= self.q_ready_ticks || state.q_sum_f <= 0 {
                return None;
            }
            // Exact gauge-, phase-, and amplitude-independent frequency `ω_q = 4096 · |2 sin(ω/2)|`.
            let ratio_q24 = ((state.q_sum_df as u128) << 24) / (state.q_sum_f as u128);
            let omega_q = isqrt_u128(ratio_q24) as i64;
            if omega_q < self.q_work_fn {
                return None;
            }
        }
        if prev.q_debt > 0 && state.q_debt <= 0 {
            let step = (local_flux >> self.q_flux_shift).max(1);
            let prio = (((prev.q_debt as i128) * 1024) / step).min(i64::MAX as i128) as i64;
            Some(prio)
        } else {
            None
        }
    }

    fn resolve_latent(
        &self,
        winner_state: &mut PhiState,
        winner_prev: &mut PhiState,
        partner: Option<(&mut PhiState, &mut PhiState)>,
        hold_val: i64,
        axes: &[AxisId],
    ) -> i64 {
        if axes.contains(&AXIS_BELL) {
            let live_wave = axes.contains(&AXIS_E2) || self.em_g_q != 0;
            let (sx, sy) = if live_wave {
                if winner_state.qe != [Q_R, 0, 0, 0] {
                    let sv = s3_spin_vec(winner_state.qe);
                    (sv[0], sv[1])
                } else {
                    let q1 = winner_state.q[1] as i128;
                    let q2 = winner_state.q[2] as i128;
                    let norm = isqrt_u128((q1 * q1 + q2 * q2) as u128) as i128;
                    if norm > 0 {
                        (
                            div_round_i128(q1 * (Q_R as i128), norm) as i64,
                            div_round_i128(q2 * (Q_R as i128), norm) as i64,
                        )
                    } else {
                        (Q_R as i64, 0)
                    }
                }
            } else {
                let sv = s3_spin_vec(winner_state.q);
                (sv[0], sv[1])
            };
            let (nx, ny) = int_cos_sin_q16(winner_state.bell_axis_q as i64);
            let proj = div_round_i128(
                (sx as i128) * (nx as i128) + (sy as i128) * (ny as i128),
                Q_R as i128,
            ) as i64;
            let outcome: i8 = if proj >= winner_state.q_debt { 1 } else { -1 };
            winner_state.bell_outcome = outcome;
            winner_state.q_clicks += 1;
            let q_self = s3_equator_spinor(winner_state.bell_axis_q as i64, outcome);
            if live_wave {
                winner_state.qe = q_self;
                winner_prev.qe = q_self;
            } else {
                winner_state.q = q_self;
                winner_prev.q = q_self;
            }
            if let Some((ps, pp)) = partner
                && ps.bell_outcome == 0
            {
                let mut q_opp = s3_equator_spinor(winner_state.bell_axis_q as i64, -outcome);
                if live_wave {
                    // Use the antipodal Hopf spinor `[-Q_R, 0, 0, 0]` (exact same Bloch vector
                    // `+x` since `π(-q) = π(q)`) so resolved `qe` never collides with rest `[+Q_R, 0, 0, 0]`.
                    if q_opp == [Q_R, 0, 0, 0] {
                        q_opp = [-Q_R, 0, 0, 0];
                    }
                    ps.qe = q_opp;
                    pp.qe = q_opp;
                } else {
                    ps.q = q_opp;
                    pp.q = q_opp;
                }
            }
            return outcome as i64;
        }
        if !axes.contains(&AXIS_QUANTUM) {
            return 0;
        }
        winner_state.q_clicks += 1;
        winner_state.q_debt = winner_state.q_debt.saturating_add(self.q_rearm.max(1));
        let omega_q = if self.q_work_fn > 0 && winner_state.q_sum_f > 0 {
            let ratio_q24 = ((winner_state.q_sum_df as u128) << 24) / (winner_state.q_sum_f as u128);
            isqrt_u128(ratio_q24) as i64
        } else {
            hold_val
        };
        let excess = (omega_q - self.q_work_fn).max(0);
        if axes.contains(&AXIS_ELECTRON) && self.q_kick_scale > 0 && excess > 0 {
            let dv_sq = (excess as u128).saturating_mul(self.q_kick_scale as u128);
            let dv = (isqrt_u128(dv_sq) as i64).min((Q_R / 4) as i64);
            if dv > 0 {
                let cur = winner_state.qe;
                let prv = winner_prev.qe;
                let v = [
                    (cur[0] - prv[0]) as i64,
                    (cur[1] - prv[1]) as i64,
                    (cur[2] - prv[2]) as i64,
                    (cur[3] - prv[3]) as i64,
                ];
                // Construct a tangent vector `w` orthogonal to both `cur` (on S³_e) and `v`
                // so `|v + w|² = |v|² + dv²` cleanly deposits exact kinetic energy `∝ (ω - W)`.
                let mut best_w = [0i64; 4];
                let mut best_n2 = 0i128;
                let v2 = (v[0] as i128).pow(2)
                    + (v[1] as i128).pow(2)
                    + (v[2] as i128).pow(2)
                    + (v[3] as i128).pow(2);
                for ch in 0..4 {
                    let mut cand = [0i64; 4];
                    cand[ch] = Q_R as i64;
                    let t = project_tangent(cand, cur);
                    let mut w = [t[0] as i64, t[1] as i64, t[2] as i64, t[3] as i64];
                    if v2 > 0 {
                        let dot_v = (w[0] as i128) * (v[0] as i128)
                            + (w[1] as i128) * (v[1] as i128)
                            + (w[2] as i128) * (v[2] as i128)
                            + (w[3] as i128) * (v[3] as i128);
                        for c in 0..4 {
                            w[c] -= div_round_i128(dot_v * (v[c] as i128), v2) as i64;
                        }
                    }
                    let n2 = (w[0] as i128).pow(2)
                        + (w[1] as i128).pow(2)
                        + (w[2] as i128).pow(2)
                        + (w[3] as i128).pow(2);
                    if n2 > best_n2 {
                        best_n2 = n2;
                        best_w = w;
                    }
                }
                if best_n2 > 0 {
                    let norm = isqrt_u128(best_n2 as u128).max(1) as i128;
                    let mut v_new = v;
                    for c in 0..4 {
                        v_new[c] += div_round_i128((best_w[c] as i128) * (dv as i128), norm) as i64;
                    }
                    let vt = project_tangent(v_new, cur);
                    let prev_raw = [
                        cur[0] as i64 - vt[0] as i64,
                        cur[1] as i64 - vt[1] as i64,
                        cur[2] as i64 - vt[2] as i64,
                        cur[3] as i64 - vt[3] as i64,
                    ];
                    winner_prev.qe = project_s3(prev_raw, cur);
                }
            }
        }
        omega_q
    }
}
