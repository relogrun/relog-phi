// Zero-dependency NVIDIA CUDA compute bridge for `relog-phi` (H100 / A100 / L4 / Ada / Hopper).
//
// Executes pure-integer, coordinate-free `PhiAlgebra` synchronous steps (`E2 + E4 + V4 + DAMP + U1`)
// directly on flat CSR buffers derived from `relog_dc::Fabric::prepare_regime_flat`.
// Bit-for-bit identical to CPU `Fabric::step_regime` and Apple Metal `metal_bridge.m`.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static constexpr int64_t Q_R = 65536;
static constexpr int64_t Q_SCALE = 4096;
static constexpr int64_t U1_HALF_PI = 102944;
static constexpr int64_t U1_TWO_PI = 411775;

static constexpr uint32_t AX_E2        = 1u << 0;
static constexpr uint32_t AX_E4        = 1u << 1;
static constexpr uint32_t AX_DAMP      = 1u << 2;
static constexpr uint32_t AX_V4        = 1u << 3;
static constexpr uint32_t AX_S1_PLANAR = 1u << 4;
static constexpr uint32_t AX_U1        = 1u << 5;
static constexpr uint32_t AX_ELECTRON  = 1u << 6;
static constexpr uint32_t AX_COULOMB   = 1u << 7;
static constexpr uint32_t AX_ISOSPIN   = 1u << 8;
static constexpr uint32_t AX_WEAK      = 1u << 9;

static constexpr uint32_t FLAG_PINNED   = 1u << 0;
static constexpr uint32_t FLAG_IN_SCOPE = 1u << 2;

struct PhiGpuParams {
    uint32_t n_traces;
    uint32_t n_pairs;
    int32_t stiffness_q;
    int32_t skyrme_q;
    int32_t keep_bulk_q;
    int32_t _pad;
    int32_t pion_m_q;
    int32_t v4_q;
    int32_t em_c2_q;
    int32_t em_damp_q;
    int32_t em_g_q;
    uint32_t axis_mask;
    int32_t e_stiffness_q;
    int32_t e_skyrme_q;
    int32_t e_keep_bulk_q;
    int32_t e_pion_m_q;
    int32_t e_v4_q;
    int32_t em_ge_q;
    int32_t coul_c2_q;
    int32_t coul_damp_q;
    int32_t coul_m2_q;
    int32_t coul_g_q;
    int32_t coul_f_q;
    int32_t iso_k_q;
    int32_t iso_keep_q;
    int32_t iso_well_q;
    int32_t iso_bias_q;
    int32_t weak_g_q;
};

struct GpuPairEntry {
    uint32_t peer;
    uint32_t hold_idx;
    int32_t sign;
    uint32_t _pad;
};

struct GpuTriEntry {
    uint32_t b;
    uint32_t c;
    uint32_t h_ab;
    uint32_t h_ac;
    int32_t s_ab;
    int32_t s_ac;
};

struct GpuEdgeTriEntry {
    uint32_t h_uc;
    uint32_t h_vc;
    uint32_t c;
    int32_t s_uc;
    int32_t s_vc;
    int32_t _pad;
};

struct GpuPairEndpoints {
    uint32_t u;
    uint32_t v;
};

struct GpuQuadEntry {
    uint32_t b;
    uint32_t c;
    uint32_t d;
    uint32_t _pad;
};

__device__ __forceinline__ int64_t clamp_i64(int64_t x, int64_t lo, int64_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ int64_t div_round_i64(int64_t a, int64_t b) {
    return (a >= 0) ? ((a + b / 2) / b) : ((a - b / 2) / b);
}

__device__ __forceinline__ int64_t div_round_q16(int64_t a) {
    return (a >= 0) ? ((a + 32768) >> 16) : -(((-a) + 32768) >> 16);
}

__device__ __forceinline__ int64_t div_round_q12(int64_t a) {
    return (a >= 0) ? ((a + 2048) >> 12) : -(((-a) + 2048) >> 12);
}

__device__ __forceinline__ uint64_t isqrt_u64(uint64_t n) {
    if (n < 2ULL) return n;
    uint32_t lz = (uint32_t)__clzll((long long)n);
    uint32_t shift = (65u - lz) >> 1;
    uint64_t x = 1ULL << shift;
    while (true) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

// Exact signed rounded `(a * b) / den` (half away from zero, matching Rust `div_round_i128`).
__device__ __forceinline__ int64_t mul_div_round_i128(int64_t a, int64_t b, uint64_t den) {
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t hi = __umul64hi(ua, ub);
    uint64_t lo = ua * ub;
    uint64_t half_den = den >> 1;
    uint64_t lo2 = lo + half_den;
    if (lo2 < lo) hi += 1ULL;
    lo = lo2;
    uint64_t q;
    if (hi == 0ULL) {
        q = lo / den;
    } else {
        uint64_t rem = hi % den;
        q = 0ULL;
        for (int bit = 63; bit >= 0; --bit) {
            uint64_t carry = rem >> 63;
            rem = (rem << 1) | ((lo >> bit) & 1ULL);
            q <<= 1;
            if (carry != 0ULL || rem >= den) {
                rem -= den;
                q |= 1ULL;
            }
        }
    }
    return neg ? -(int64_t)q : (int64_t)q;
}

__device__ __forceinline__ int64_t det3_i64(
    int64_t a0, int64_t a1, int64_t a2,
    int64_t b0, int64_t b1, int64_t b2,
    int64_t c0, int64_t c1, int64_t c2
) {
    return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
}

__device__ __forceinline__ bool int4_eq(int4 a, int4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

__device__ __forceinline__ void cof3_i64(
    int4 x, int4 y, int4 z,
    int64_t &c0, int64_t &c1, int64_t &c2, int64_t &c3
) {
    int64_t x0 = (int64_t)x.x, x1 = (int64_t)x.y, x2 = (int64_t)x.z, x3 = (int64_t)x.w;
    int64_t y0 = (int64_t)y.x, y1 = (int64_t)y.y, y2 = (int64_t)y.z, y3 = (int64_t)y.w;
    int64_t z0 = (int64_t)z.x, z1 = (int64_t)z.y, z2 = (int64_t)z.z, z3 = (int64_t)z.w;
    c0 =  det3_i64(x1, x2, x3, y1, y2, y3, z1, z2, z3);
    c1 = -det3_i64(x0, x2, x3, y0, y2, y3, z0, z2, z3);
    c2 =  det3_i64(x0, x1, x3, y0, y1, y3, z0, z1, z3);
    c3 = -det3_i64(x0, x1, x2, y0, y1, y2, z0, z1, z2);
}

__device__ __forceinline__ void i128_mul_add(uint64_t &sum_hi, uint64_t &sum_lo, int64_t a, int64_t b) {
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t p_hi = __umul64hi(ua, ub);
    uint64_t p_lo = ua * ub;
    if (neg && (p_hi != 0ULL || p_lo != 0ULL)) {
        p_lo = ~p_lo + 1ULL;
        p_hi = ~p_hi + (p_lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t nl = sum_lo + p_lo;
    sum_hi += p_hi + (nl < sum_lo ? 1ULL : 0ULL);
    sum_lo = nl;
}

__device__ __forceinline__ int64_t det4_div_round_48(int4 w, int64_t c0, int64_t c1, int64_t c2, int64_t c3) {
    uint64_t hi = 0ULL, lo = 0ULL;
    i128_mul_add(hi, lo, (int64_t)w.x, c0);
    i128_mul_add(hi, lo, (int64_t)w.y, c1);
    i128_mul_add(hi, lo, (int64_t)w.z, c2);
    i128_mul_add(hi, lo, (int64_t)w.w, c3);
    bool neg = ((int64_t)hi) < 0;
    if (neg) {
        lo = ~lo + 1ULL;
        hi = ~hi + (lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t nl = lo + (1ULL << 47);
    if (nl < lo) hi += 1ULL;
    uint64_t q = (hi << 16) | (nl >> 48);
    return neg ? -(int64_t)q : (int64_t)q;
}

__device__ __forceinline__ int64_t mul_div_round_pow48(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t hi = __umul64hi(ua, ub);
    uint64_t lo = ua * ub;
    uint64_t nl = lo + (1ULL << 47);
    if (nl < lo) hi += 1ULL;
    uint64_t q = (hi << 16) | (nl >> 48);
    return neg ? -(int64_t)q : (int64_t)q;
}

__device__ __forceinline__ void eval_octant_q16(int64_t x, int64_t &c, int64_t &s) {
    int64_t x2 = (x * x) >> 16;
    int64_t x3 = (x2 * x) >> 16;
    int64_t x4 = (x2 * x2) >> 16;
    int64_t x5 = (x4 * x) >> 16;
    int64_t x6 = (x4 * x2) >> 16;
    c = Q_R - x2 / 2 + x4 / 24 - x6 / 720;
    s = x - x3 / 6 + x5 / 120;
}

__device__ __forceinline__ void int_cos_sin_q16(int64_t angle_q, int64_t &out_c, int64_t &out_s) {
    if (angle_q == 0) {
        out_c = Q_R;
        out_s = 0;
        return;
    }
    bool neg = angle_q < 0;
    uint64_t mag = neg ? (uint64_t)(-(angle_q + 1)) + 1ULL : (uint64_t)angle_q;
    int64_t a = (int64_t)(mag % (uint64_t)U1_TWO_PI);
    int64_t quad = a / U1_HALF_PI;
    int64_t rem = a - quad * U1_HALF_PI;
    int64_t c0, s0;
    if (rem <= U1_HALF_PI / 2) {
        eval_octant_q16(rem, c0, s0);
    } else {
        int64_t cx, sx;
        eval_octant_q16(U1_HALF_PI - rem, cx, sx);
        c0 = sx;
        s0 = cx;
    }
    int64_t c, s;
    if (quad == 0) { c = c0; s = s0; }
    else if (quad == 1) { c = -s0; s = c0; }
    else if (quad == 2) { c = -c0; s = -s0; }
    else { c = s0; s = -c0; }
    out_c = c;
    out_s = neg ? -s : s;
}

__device__ __forceinline__ int4 u1_transport(int4 q, int64_t angle_q) {
    if (angle_q == 0) return q;
    int64_t c, s;
    int_cos_sin_q16(angle_q, c, s);
    int64_t q1 = clamp_i64(div_round_q16((int64_t)q.y * c - (int64_t)q.z * s), -Q_R, Q_R);
    int64_t q2 = clamp_i64(div_round_q16((int64_t)q.y * s + (int64_t)q.z * c), -Q_R, Q_R);
    return make_int4(q.x, (int32_t)q1, (int32_t)q2, q.w);
}

__device__ __forceinline__ int4 project_s3(int64_t r0, int64_t r1, int64_t r2, int64_t r3, int4 fallback) {
    uint64_t n2 = (uint64_t)(r0 * r0) + (uint64_t)(r1 * r1)
                + (uint64_t)(r2 * r2) + (uint64_t)(r3 * r3);
    if (n2 == 0ULL) return fallback;
    int64_t r = (int64_t)isqrt_u64(n2);
    if (r == 0) return fallback;
    int64_t o0 = clamp_i64(div_round_i64(r0 * Q_R, r), -Q_R, Q_R);
    int64_t o1 = clamp_i64(div_round_i64(r1 * Q_R, r), -Q_R, Q_R);
    int64_t o2 = clamp_i64(div_round_i64(r2 * Q_R, r), -Q_R, Q_R);
    int64_t o3 = clamp_i64(div_round_i64(r3 * Q_R, r), -Q_R, Q_R);
    return make_int4((int32_t)o0, (int32_t)o1, (int32_t)o2, (int32_t)o3);
}

__device__ __forceinline__ int4 step_s3_fiber(
    uint32_t u,
    uint32_t deg_u,
    uint32_t axis_mask,
    int32_t stiffness_q,
    int32_t skyrme_q,
    int32_t keep_bulk_q,
    int32_t pion_m_q,
    int32_t v4_q,
    int32_t coul_f_q,
    int64_t q_sign,
    int64_t fc0, int64_t fc1, int64_t fc2, int64_t fc3,
    int64_t ex0, int64_t ex1, int64_t ex2, int64_t ex3,
    const int4 *__restrict__ q_cur,
    const int4 *__restrict__ q_prev,
    const uint32_t *__restrict__ pair_off,
    const GpuPairEntry *__restrict__ pairs,
    const uint32_t *__restrict__ tri_off,
    const GpuTriEntry *__restrict__ tris,
    const int64_t *__restrict__ h_cur
) {
    int4 cur = q_cur[u];
    bool use_u1 = (axis_mask & AX_U1) != 0u;
    bool use_e4 = (axis_mask & AX_E4) != 0u && skyrme_q != 0;

    int64_t d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
    uint32_t p_beg = pair_off[u];
    uint32_t p_end = pair_off[u + 1u];
    for (uint32_t idx = p_beg; idx < p_end; ++idx) {
        GpuPairEntry pe = pairs[idx];
        int4 peer = q_cur[pe.peer];
        if (use_u1) {
            int64_t hv = (int64_t)pe.sign * h_cur[pe.hold_idx];
            if (hv != 0) {
                peer = u1_transport(peer, q_sign * hv);
            }
        }
        d1_0 += (int64_t)peer.x - (int64_t)cur.x;
        d1_1 += (int64_t)peer.y - (int64_t)cur.y;
        d1_2 += (int64_t)peer.z - (int64_t)cur.z;
        d1_3 += (int64_t)peer.w - (int64_t)cur.w;
    }

    int64_t d2_0 = 0, d2_1 = 0, d2_2 = 0, d2_3 = 0;
    if (use_e4) {
        uint32_t t_beg = tri_off[u];
        uint32_t t_end = tri_off[u + 1u];
        for (uint32_t idx = t_beg; idx < t_end; ++idx) {
            GpuTriEntry te = tris[idx];
            int4 qb = q_cur[te.b];
            int4 qc = q_cur[te.c];
            if (use_u1) {
                if (te.s_ab != 0) {
                    int64_t hv = (int64_t)te.s_ab * h_cur[te.h_ab];
                    if (hv != 0) qb = u1_transport(qb, q_sign * hv);
                }
                if (te.s_ac != 0) {
                    int64_t hv = (int64_t)te.s_ac * h_cur[te.h_ac];
                    if (hv != 0) qc = u1_transport(qc, q_sign * hv);
                }
            }
            if (int4_eq(qb, cur) || int4_eq(qc, cur) || int4_eq(qb, qc)) {
                continue;
            }
            int64_t a0 = (int64_t)qb.x - (int64_t)cur.x;
            int64_t a1 = (int64_t)qb.y - (int64_t)cur.y;
            int64_t a2 = (int64_t)qb.z - (int64_t)cur.z;
            int64_t a3 = (int64_t)qb.w - (int64_t)cur.w;
            int64_t b0 = (int64_t)qc.x - (int64_t)cur.x;
            int64_t b1 = (int64_t)qc.y - (int64_t)cur.y;
            int64_t b2 = (int64_t)qc.z - (int64_t)cur.z;
            int64_t b3 = (int64_t)qc.w - (int64_t)cur.w;

            int64_t s11 = div_round_q16(a0*a0 + a1*a1 + a2*a2 + a3*a3);
            int64_t s22 = div_round_q16(b0*b0 + b1*b1 + b2*b2 + b3*b3);
            int64_t s12 = div_round_q16(a0*b0 + a1*b1 + a2*b2 + a3*b3);
            int64_t c1 = s22 - s12;
            int64_t c2 = s11 - s12;
            d2_0 += c1 * a0 + c2 * b0;
            d2_1 += c1 * a1 + c2 * b1;
            d2_2 += c1 * a2 + c2 * b2;
            d2_3 += c1 * a3 + c2 * b3;
        }
    }

    int64_t deg = (int64_t)deg_u;
    int64_t k2 = (int64_t)stiffness_q;
    int64_t k4 = use_e4 ? (int64_t)skyrme_q : 0;
    int64_t cf = ((axis_mask & AX_COULOMB) != 0u) ? (int64_t)coul_f_q : 0;
    uint64_t denom4 = (uint64_t)deg_u * (uint64_t)Q_R * (uint64_t)Q_SCALE;
    uint64_t denom_c = (uint64_t)deg_u * (uint64_t)Q_SCALE;

    int64_t f0 = div_round_q12(div_round_i64(d1_0, deg) * k2)
        + (k4 != 0 ? mul_div_round_i128(k4, d2_0, denom4) : 0)
        + ((cf != 0 && fc0 != 0) ? mul_div_round_i128(cf, fc0, denom_c) : 0)
        + ex0;
    int64_t f1 = div_round_q12(div_round_i64(d1_1, deg) * k2)
        + (k4 != 0 ? mul_div_round_i128(k4, d2_1, denom4) : 0)
        + ((cf != 0 && fc1 != 0) ? mul_div_round_i128(cf, fc1, denom_c) : 0)
        + ex1;
    int64_t f2 = div_round_q12(div_round_i64(d1_2, deg) * k2)
        + (k4 != 0 ? mul_div_round_i128(k4, d2_2, denom4) : 0)
        + ((cf != 0 && fc2 != 0) ? mul_div_round_i128(cf, fc2, denom_c) : 0)
        + ex2;
    int64_t f3 = div_round_q12(div_round_i64(d1_3, deg) * k2)
        + (k4 != 0 ? mul_div_round_i128(k4, d2_3, denom4) : 0)
        + ((cf != 0 && fc3 != 0) ? mul_div_round_i128(cf, fc3, denom_c) : 0)
        + ex3;

    if ((axis_mask & AX_V4) != 0u) {
        if (pion_m_q != 0) {
            f0 += (int64_t)pion_m_q;
        }
        if (v4_q != 0) {
            int64_t s1 = (Q_R - (int64_t)cur.x) >> 1;
            int64_t s2 = (s1 * s1) >> 16;
            int64_t s3 = (s2 * s1) >> 16;
            f0 += div_round_q16(2 * (int64_t)v4_q * s3);
        }
    }

    int64_t keep = ((axis_mask & AX_DAMP) != 0u) ? (int64_t)keep_bulk_q : Q_SCALE;

    int4 prv = q_prev[u];
    int64_t v0 = ((int64_t)cur.x - (int64_t)prv.x) + f0;
    int64_t v1 = ((int64_t)cur.y - (int64_t)prv.y) + f1;
    int64_t v2 = ((int64_t)cur.z - (int64_t)prv.z) + f2;
    int64_t v3 = ((int64_t)cur.w - (int64_t)prv.w) + f3;
    if (keep < Q_SCALE) {
        v0 = div_round_q12(v0 * keep);
        v1 = div_round_q12(v1 * keep);
        v2 = div_round_q12(v2 * keep);
        v3 = div_round_q12(v3 * keep);
    }

    int64_t q0 = (int64_t)cur.x;
    int64_t q1 = (int64_t)cur.y;
    int64_t q2 = (int64_t)cur.z;
    int64_t q3 = (int64_t)cur.w;
    int64_t q2_norm = q0*q0 + q1*q1 + q2*q2 + q3*q3;
    int64_t vt0 = 0, vt1 = 0, vt2 = 0, vt3 = 0;
    if (q2_norm != 0) {
        int64_t dot = v0*q0 + v1*q1 + v2*q2 + v3*q3;
        int64_t lim = Q_R / 2;
        uint64_t den_q2 = (uint64_t)q2_norm;
        vt0 = clamp_i64(v0 - mul_div_round_i128(dot, q0, den_q2), -lim, lim);
        vt1 = clamp_i64(v1 - mul_div_round_i128(dot, q1, den_q2), -lim, lim);
        vt2 = clamp_i64(v2 - mul_div_round_i128(dot, q2, den_q2), -lim, lim);
        vt3 = clamp_i64(v3 - mul_div_round_i128(dot, q3, den_q2), -lim, lim);
    }

    int64_t r0 = q0 + vt0;
    int64_t r1 = q1 + vt1;
    int64_t r2 = q2 + vt2;
    int64_t r3 = q3 + vt3;
    if ((axis_mask & AX_S1_PLANAR) != 0u) {
        r2 = 0;
        r3 = 0;
    }
    return project_s3(r0, r1, r2, r3, cur);
}

__global__ void phi_step_traces_kernel(
    PhiGpuParams p,
    const int4 *__restrict__ q_cur,
    const int4 *__restrict__ q_prev,
    int4 *__restrict__ q_next,
    const uint32_t *__restrict__ flags,
    const uint32_t *__restrict__ deg_of,
    const uint32_t *__restrict__ pair_off,
    const GpuPairEntry *__restrict__ pairs,
    const uint32_t *__restrict__ tri_off,
    const GpuTriEntry *__restrict__ tris,
    const int64_t *__restrict__ h_cur,
    const int4 *__restrict__ qe_cur,
    const int4 *__restrict__ qe_prev,
    int4 *__restrict__ qe_next,
    const int32_t *__restrict__ phi_cur,
    const int32_t *__restrict__ phi_prev,
    int32_t *__restrict__ phi_next,
    const uint32_t *__restrict__ quad_off,
    const GpuQuadEntry *__restrict__ quads,
    const int32_t *__restrict__ iso_cur,
    const int32_t *__restrict__ iso_prev,
    int32_t *__restrict__ iso_next
) {
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= p.n_traces) return;

    uint32_t fl = flags[u];
    uint32_t deg_u = deg_of[u];
    bool movable = ((fl & FLAG_IN_SCOPE) != 0u) && ((fl & FLAG_PINNED) == 0u) && (deg_u != 0u);
    bool use_p = (p.axis_mask & AX_E2) != 0u;
    bool use_e = (p.axis_mask & AX_ELECTRON) != 0u;
    bool use_coul = (p.axis_mask & AX_COULOMB) != 0u;
    bool use_iso = (p.axis_mask & AX_ISOSPIN) != 0u;
    bool use_weak = (p.axis_mask & AX_WEAK) != 0u;

    int64_t fcp0 = 0, fcp1 = 0, fcp2 = 0, fcp3 = 0;
    int64_t fce0 = 0, fce1 = 0, fce2 = 0, fce3 = 0;
    int64_t dphi_src = 0;
    int64_t f_iso_acc = 0;
    if (movable && use_coul && (p.coul_g_q != 0 || p.coul_f_q != 0)) {
        int4 qu_p = use_p ? q_cur[u] : make_int4(0, 0, 0, 0);
        int4 qu_e = use_e ? qe_cur[u] : make_int4(0, 0, 0, 0);
        int64_t phi_u = (int64_t)phi_cur[u];
        int64_t iso_u = use_iso ? (int64_t)iso_cur[u] : 0;
        uint32_t q_beg = quad_off[u];
        uint32_t q_end = quad_off[u + 1u];
        for (uint32_t idx = q_beg; idx < q_end; ++idx) {
            GpuQuadEntry qe = quads[idx];
            int64_t phi_sum = phi_u + (int64_t)phi_cur[qe.b] + (int64_t)phi_cur[qe.c] + (int64_t)phi_cur[qe.d];
            if (use_p) {
                int4 qb = q_cur[qe.b];
                int4 qc = q_cur[qe.c];
                int4 qd = q_cur[qe.d];
                if (!int4_eq(qb, qc) && !int4_eq(qb, qd) && !int4_eq(qc, qd)) {
                    int64_t c0, c1, c2, c3;
                    cof3_i64(qb, qc, qd, c0, c1, c2, c3);
                    int64_t rho_raw = (int4_eq(qu_p, qb) || int4_eq(qu_p, qc) || int4_eq(qu_p, qd))
                        ? 0
                        : det4_div_round_48(qu_p, c0, c1, c2, c3);
                    int64_t q_frac = Q_R;
                    bool iso_in_range = false;
                    if (use_iso) {
                        int64_t iso_sum = iso_u + (int64_t)iso_cur[qe.b] + (int64_t)iso_cur[qe.c] + (int64_t)iso_cur[qe.d];
                        int64_t raw_q = 4 * Q_R + iso_sum;
                        iso_in_range = (raw_q >= 0 && raw_q <= 8 * Q_R);
                        q_frac = clamp_i64(div_round_i64(raw_q, 8), 0, Q_R);
                    }
                    dphi_src += use_iso ? div_round_q16(rho_raw * q_frac) : rho_raw;
                    if (p.coul_f_q != 0 && phi_sum != 0) {
                        if (use_iso && iso_in_range && rho_raw != 0) {
                            f_iso_acc -= mul_div_round_i128(phi_sum, rho_raw, 4ULL * (uint64_t)Q_R);
                        }
                        int64_t phi_q = use_iso
                            ? mul_div_round_i128(phi_sum, q_frac, (uint64_t)Q_R)
                            : phi_sum;
                        if (phi_q != 0) {
                            fcp0 -= mul_div_round_pow48(phi_q, c0);
                            fcp1 -= mul_div_round_pow48(phi_q, c1);
                            fcp2 -= mul_div_round_pow48(phi_q, c2);
                            fcp3 -= mul_div_round_pow48(phi_q, c3);
                        }
                    }
                }
            }
            if (use_e) {
                int4 qb = qe_cur[qe.b];
                int4 qc = qe_cur[qe.c];
                int4 qd = qe_cur[qe.d];
                if (!int4_eq(qb, qc) && !int4_eq(qb, qd) && !int4_eq(qc, qd)) {
                    int64_t c0, c1, c2, c3;
                    cof3_i64(qb, qc, qd, c0, c1, c2, c3);
                    if (!int4_eq(qu_e, qb) && !int4_eq(qu_e, qc) && !int4_eq(qu_e, qd)) {
                        dphi_src -= det4_div_round_48(qu_e, c0, c1, c2, c3);
                    }
                    if (p.coul_f_q != 0 && phi_sum != 0) {
                        fce0 += mul_div_round_pow48(phi_sum, c0);
                        fce1 += mul_div_round_pow48(phi_sum, c1);
                        fce2 += mul_div_round_pow48(phi_sum, c2);
                        fce3 += mul_div_round_pow48(phi_sum, c3);
                    }
                }
            }
        }
    }

    if (movable && use_p) {
        q_next[u] = step_s3_fiber(
            u, deg_u, p.axis_mask, p.stiffness_q, p.skyrme_q, p.keep_bulk_q,
            p.pion_m_q, p.v4_q, p.coul_f_q, -1,
            fcp0, fcp1, fcp2, fcp3,
            0, 0, 0, 0,
            q_cur, q_prev, pair_off, pairs, tri_off, tris, h_cur
        );
    } else {
        q_next[u] = q_cur[u];
    }
    if (use_e) {
        if (movable) {
            int64_t wf0 = 0, wf1 = 0, wf2 = 0, wf3 = 0;
            if (use_weak && use_iso && p.weak_g_q != 0) {
                int64_t iso_i = (int64_t)iso_cur[u];
                int64_t diso_rate = iso_i - (int64_t)iso_prev[u];
                int64_t qr2 = Q_R * Q_R;
                int64_t sin2 = qr2 - iso_i * iso_i;
                if (diso_rate != 0 && sin2 > 0) {
                    int64_t eff_rate = div_round_i64(diso_rate * sin2, qr2);
                    if (eff_rate != 0) {
                        int4 qp = q_cur[u];
                        int4 qe = qe_cur[u];
                        int64_t w_rate = (int64_t)p.weak_g_q * eff_rate;
                        int64_t den = Q_SCALE * Q_R;
                        wf0 = div_round_i64(w_rate * ((int64_t)qp.x - (int64_t)qe.x), den);
                        wf1 = div_round_i64(w_rate * ((int64_t)qp.y - (int64_t)qe.y), den);
                        wf2 = div_round_i64(w_rate * (-(int64_t)qp.z - (int64_t)qe.z), den);
                        wf3 = div_round_i64(w_rate * (-(int64_t)qp.w - (int64_t)qe.w), den);
                    }
                }
            }
            qe_next[u] = step_s3_fiber(
                u, deg_u, p.axis_mask, p.e_stiffness_q, p.e_skyrme_q, p.e_keep_bulk_q,
                p.e_pion_m_q, p.e_v4_q, p.coul_f_q, 1,
                fce0, fce1, fce2, fce3,
                wf0, wf1, wf2, wf3,
                qe_cur, qe_prev, pair_off, pairs, tri_off, tris, h_cur
            );
        } else {
            qe_next[u] = qe_cur[u];
        }
    }
    if (use_coul) {
        if (movable) {
            int64_t cur_phi = (int64_t)phi_cur[u];
            int64_t dphi_lap = 0;
            uint32_t p_beg = pair_off[u];
            uint32_t p_end = pair_off[u + 1u];
            for (uint32_t idx = p_beg; idx < p_end; ++idx) {
                dphi_lap += (int64_t)phi_cur[pairs[idx].peer] - cur_phi;
            }
            int64_t deg = (int64_t)deg_u;
            int64_t vel = cur_phi - (int64_t)phi_prev[u];
            int64_t keep_phi = clamp_i64(Q_SCALE - (int64_t)p.coul_damp_q, 0, Q_SCALE);
            int64_t damp_vel = div_round_q12(vel * keep_phi);
            int64_t lap = div_round_i64(dphi_lap * (int64_t)p.coul_c2_q, deg * Q_SCALE);
            int64_t mass_term = div_round_q12(cur_phi * (int64_t)p.coul_m2_q);
            int64_t src = div_round_i64(dphi_src * (int64_t)p.coul_g_q, deg * Q_SCALE);
            int64_t next_phi = clamp_i64(cur_phi + damp_vel + lap - mass_term + src, -1000000000LL, 1000000000LL);
            phi_next[u] = (int32_t)next_phi;
        } else {
            phi_next[u] = phi_cur[u];
        }
    }
    if (use_iso) {
        if (movable) {
            int64_t iso_i = (int64_t)iso_cur[u];
            int64_t diso_lap = 0;
            uint32_t p_beg = pair_off[u];
            uint32_t p_end = pair_off[u + 1u];
            for (uint32_t idx = p_beg; idx < p_end; ++idx) {
                diso_lap += (int64_t)iso_cur[pairs[idx].peer] - iso_i;
            }
            int64_t deg = (int64_t)deg_u;
            int64_t lap_iso = div_round_i64(diso_lap * (int64_t)p.iso_k_q, deg * Q_SCALE);
            int64_t w_core = Q_R - (int64_t)q_cur[u].x;
            if (w_core < 0) w_core = 0;
            int64_t f_well = 0;
            int64_t f_bias = 0;
            if (w_core > (Q_R >> 5)) {
                int64_t t2 = div_round_q16(Q_R * Q_R - iso_i * iso_i);
                int64_t cubic = div_round_q16(iso_i * t2);
                f_well = mul_div_round_i128(
                    (int64_t)p.iso_well_q * w_core,
                    cubic,
                    2ULL * (uint64_t)Q_R * (uint64_t)Q_R
                );
                if (p.iso_bias_q != 0 && w_core > Q_R) {
                    f_bias = div_round_i64((int64_t)p.iso_bias_q * w_core, 2 * Q_R);
                }
            } else {
                f_well = -div_round_i64((int64_t)p.iso_well_q * iso_i, 2 * Q_R);
            }
            int64_t f_coul_iso = (use_coul && p.coul_f_q != 0 && f_iso_acc != 0)
                ? mul_div_round_i128((int64_t)p.coul_f_q, f_iso_acc, (uint64_t)deg_u * (uint64_t)Q_SCALE)
                : 0;
            int64_t v_raw = (iso_i - (int64_t)iso_prev[u]) + lap_iso + f_well + f_bias + f_coul_iso;
            int64_t keep_iso = ((p.axis_mask & AX_DAMP) != 0u) ? (int64_t)p.iso_keep_q : Q_SCALE;
            int64_t v_iso = (keep_iso < Q_SCALE) ? div_round_q12(v_raw * keep_iso) : v_raw;
            int64_t lim = (Q_R * 3) / 2;
            iso_next[u] = (int32_t)clamp_i64(iso_i + v_iso, -lim, lim);
        } else {
            iso_next[u] = iso_cur[u];
        }
    }
}

// Provably fits in signed `int64_t` for all `|q| <= Q_R = 2^16`: `|s22|, |s12| <= 2^20`,
// `|w1|, |w2| <= 2^38`, and `|w2 * pi.y - w1 * pi.z| <= 2^55 < 2^63 - 1`.
__device__ __forceinline__ int64_t e4_corner_dg(int4 qo, int4 qi, int4 qj, int64_t a_oi, int64_t a_oj, int64_t q_sign) {
    int4 pi = u1_transport(qi, q_sign * a_oi);
    int4 pj = u1_transport(qj, q_sign * a_oj);
    int64_t d1_0 = (int64_t)pi.x - (int64_t)qo.x;
    int64_t d1_1 = (int64_t)pi.y - (int64_t)qo.y;
    int64_t d1_2 = (int64_t)pi.z - (int64_t)qo.z;
    int64_t d1_3 = (int64_t)pi.w - (int64_t)qo.w;
    int64_t d2_0 = (int64_t)pj.x - (int64_t)qo.x;
    int64_t d2_1 = (int64_t)pj.y - (int64_t)qo.y;
    int64_t d2_2 = (int64_t)pj.z - (int64_t)qo.z;
    int64_t d2_3 = (int64_t)pj.w - (int64_t)qo.w;
    int64_t s22 = div_round_q16(d2_0*d2_0 + d2_1*d2_1 + d2_2*d2_2 + d2_3*d2_3);
    int64_t s12 = div_round_q16(d1_0*d2_0 + d1_1*d2_1 + d1_2*d2_2 + d1_3*d2_3);
    int64_t w1 = s22 * d1_1 - s12 * d2_1;
    int64_t w2 = s22 * d1_2 - s12 * d2_2;
    return q_sign * (w2 * (int64_t)pi.y - w1 * (int64_t)pi.z);
}

__device__ __forceinline__ int64_t e4_edge_current(
    int4 qu, int4 qv, int4 qc,
    int64_t a_uv, int64_t a_uc, int64_t a_vc,
    int64_t q_sign, int32_t em_g, int32_t k2, int32_t k4
) {
    if (em_g == 0 || k2 == 0 || k4 == 0) return 0;
    int64_t dg_u = e4_corner_dg(qu, qv, qc, a_uv, a_uc, q_sign);
    int64_t dg_v = e4_corner_dg(qv, qu, qc, -a_uv, a_vc, q_sign);
    int64_t diff = dg_u - dg_v;
    if (diff == 0) return 0;
    int64_t coeff = -(int64_t)em_g * (int64_t)k4;
    uint64_t den = 3ULL * (uint64_t)k2 * (uint64_t)Q_SCALE * (uint64_t)Q_R * (uint64_t)Q_R;
    return mul_div_round_i128(diff, coeff, den);
}

__global__ void phi_step_holds_kernel(
    PhiGpuParams p,
    const int4 *__restrict__ q_cur,
    const uint32_t *__restrict__ flags,
    const GpuPairEndpoints *__restrict__ pair_uv,
    const uint32_t *__restrict__ edge_tri_off,
    const GpuEdgeTriEntry *__restrict__ edge_tris,
    const int64_t *__restrict__ h_cur,
    const int64_t *__restrict__ h_prev,
    int64_t *__restrict__ h_next,
    const int4 *__restrict__ qe_cur
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= p.n_pairs) return;

    int64_t val = h_cur[h];
    int64_t prev_val = h_prev[h];
    GpuPairEndpoints uv = pair_uv[h];
    uint32_t fu = flags[uv.u];
    uint32_t fv = flags[uv.v];
    if ((p.axis_mask & AX_U1) == 0u || (((fu & FLAG_PINNED) != 0u) && ((fv & FLAG_PINNED) != 0u))) {
        h_next[h] = val;
        return;
    }

    bool need_p = (p.em_g_q != 0) && ((p.axis_mask & AX_E2) != 0u);
    bool need_e = (p.em_ge_q != 0) && ((p.axis_mask & AX_ELECTRON) != 0u);
    bool need_e4_p = ((p.axis_mask & AX_E4) != 0u) && ((p.axis_mask & AX_E2) != 0u)
        && p.em_g_q != 0 && p.stiffness_q != 0 && p.skyrme_q != 0;
    bool need_e4_e = ((p.axis_mask & AX_E4) != 0u) && ((p.axis_mask & AX_ELECTRON) != 0u)
        && p.em_ge_q != 0 && p.e_stiffness_q != 0 && p.e_skyrme_q != 0;
    int4 qu_p = (need_p || need_e4_p) ? q_cur[uv.u] : make_int4(0, 0, 0, 0);
    int4 qv_p = (need_p || need_e4_p) ? q_cur[uv.v] : make_int4(0, 0, 0, 0);
    int4 qu_e = (need_e || need_e4_e) ? qe_cur[uv.u] : make_int4(0, 0, 0, 0);
    int4 qv_e = (need_e || need_e4_e) ? qe_cur[uv.v] : make_int4(0, 0, 0, 0);

    int64_t net_curl = 0;
    uint32_t beg = edge_tri_off[h];
    uint32_t end = edge_tri_off[h + 1u];
    for (uint32_t i = beg; i < end; ++i) {
        GpuEdgeTriEntry et = edge_tris[i];
        int64_t a_uc = (int64_t)et.s_uc * h_cur[et.h_uc];
        int64_t a_vc = (int64_t)et.s_vc * h_cur[et.h_vc];
        int64_t p_uc = (int64_t)et.s_uc * h_prev[et.h_uc];
        int64_t p_vc = (int64_t)et.s_vc * h_prev[et.h_vc];
        int64_t flux = val + a_vc - a_uc;
        int64_t flux_prev = prev_val + p_vc - p_uc;
        if (flux != 0 || flux_prev != 0) {
            uint64_t c_hi = 0ULL, c_lo = 0ULL;
            i128_mul_add(c_hi, c_lo, flux, (int64_t)p.em_c2_q);
            if (p.em_damp_q != 0) {
                i128_mul_add(c_hi, c_lo, flux - flux_prev, (int64_t)p.em_damp_q);
            }
            bool c_neg = ((int64_t)c_hi) < 0;
            if (c_neg) {
                c_lo = ~c_lo + 1ULL;
                c_hi = ~c_hi + (c_lo == 0ULL ? 1ULL : 0ULL);
            }
            uint64_t c_nl = c_lo + 2048ULL;
            if (c_nl < c_lo) c_hi += 1ULL;
            uint64_t c_q = (c_hi << 52) | (c_nl >> 12);
            int64_t scaled = c_neg ? -(int64_t)c_q : (int64_t)c_q;
            net_curl += scaled;
        }

        if (need_e4_p) {
            net_curl -= e4_edge_current(
                qu_p, qv_p, q_cur[et.c], val, a_uc, a_vc, -1, p.em_g_q, p.stiffness_q, p.skyrme_q
            );
        }
        if (need_e4_e) {
            net_curl -= e4_edge_current(
                qu_e, qv_e, qe_cur[et.c], val, a_uc, a_vc, 1, p.em_ge_q, p.e_stiffness_q, p.e_skyrme_q
            );
        }
    }

    int64_t e_old = val - prev_val;
    int64_t j_net = 0;
    if (need_p || need_e) {
        int64_t c, s;
        int_cos_sin_q16(val, c, s);
        uint64_t den = (uint64_t)Q_R * (uint64_t)Q_R * (uint64_t)Q_SCALE;
        if (need_p) {
            int64_t u1 = (int64_t)qu_p.y, u2 = (int64_t)qu_p.z;
            int64_t v1 = (int64_t)qv_p.y, v2 = (int64_t)qv_p.z;
            int64_t raw_p = (u1 * v2 - u2 * v1) * c - (u1 * v1 + u2 * v2) * s;
            j_net += mul_div_round_i128(raw_p, (int64_t)p.em_g_q, den);
        }
        if (need_e) {
            int64_t u1 = (int64_t)qu_e.y, u2 = (int64_t)qu_e.z;
            int64_t v1 = (int64_t)qv_e.y, v2 = (int64_t)qv_e.z;
            int64_t raw_e = (u1 * v2 - u2 * v1) * c + (u1 * v1 + u2 * v2) * s;
            j_net -= mul_div_round_i128(raw_e, (int64_t)p.em_ge_q, den);
        }
    }

    int64_t e_new = e_old - net_curl + j_net;
    h_next[h] = val + e_new;
}

template <typename T>
static cudaError_t alloc_and_copy(T **d_ptr, const T *h_src, size_t count, cudaStream_t stream) {
    size_t bytes = count > 0 ? count * sizeof(T) : 16;
    cudaError_t err = cudaMalloc((void **)d_ptr, bytes);
    if (err != cudaSuccess) return err;
    if (h_src && count > 0) {
        err = cudaMemcpyAsync(*d_ptr, h_src, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    }
    return err;
}

extern "C" {

int32_t phi_gpu_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    return 1;
}

size_t phi_gpu_backend_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    if (!phi_gpu_available()) {
        buf[0] = '\0';
        return 0;
    }
    const char *name = "CUDA";
    size_t len = strlen(name);
    if (len >= cap) len = cap - 1;
    memcpy(buf, name, len);
    buf[len] = '\0';
    return len;
}

size_t phi_gpu_device_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    if (!phi_gpu_available()) {
        buf[0] = '\0';
        return 0;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        buf[0] = '\0';
        return 0;
    }
    size_t len = strlen(prop.name);
    if (len >= cap) len = cap - 1;
    memcpy(buf, prop.name, len);
    buf[len] = '\0';
    return len;
}

struct PhiCudaSession {
    uint32_t n_traces = 0;
    uint32_t n_pairs = 0;
    bool has_u1 = false;
    bool has_electron = false;
    bool has_coulomb = false;
    bool has_isospin = false;
    uint32_t ring_prev = 0;
    uint32_t ring_cur = 1;
    cudaStream_t stream = nullptr;

    int4 *q_ring[3] = {nullptr, nullptr, nullptr};
    int4 *qe_ring[3] = {nullptr, nullptr, nullptr};
    int32_t *phi_ring[3] = {nullptr, nullptr, nullptr};
    int32_t *iso_ring[3] = {nullptr, nullptr, nullptr};
    int64_t *h_ring[3] = {nullptr, nullptr, nullptr};
    uint32_t *d_flags = nullptr;
    uint32_t *d_deg = nullptr;
    uint32_t *d_poff = nullptr;
    GpuPairEntry *d_pairs = nullptr;
    uint32_t *d_toff = nullptr;
    GpuTriEntry *d_tris = nullptr;
    GpuPairEndpoints *d_puv = nullptr;
    uint32_t *d_etoff = nullptr;
    GpuEdgeTriEntry *d_etris = nullptr;
    uint32_t *d_qoff = nullptr;
    GpuQuadEntry *d_quads = nullptr;
    uint32_t *d_wt_ids = nullptr;
    int4 *d_wt_qcur = nullptr;
    int4 *d_wt_qprev = nullptr;
    uint32_t wt_cap = 0;
    uint32_t *d_wp_ids = nullptr;
    int64_t *d_wp_hcur = nullptr;
    int64_t *d_wp_hprev = nullptr;
    uint32_t wp_cap = 0;

    ~PhiCudaSession() {
        if (d_wp_hprev) cudaFree(d_wp_hprev);
        if (d_wp_hcur) cudaFree(d_wp_hcur);
        if (d_wp_ids) cudaFree(d_wp_ids);
        if (d_wt_qprev) cudaFree(d_wt_qprev);
        if (d_wt_qcur) cudaFree(d_wt_qcur);
        if (d_wt_ids) cudaFree(d_wt_ids);
        if (d_quads) cudaFree(d_quads);
        if (d_qoff) cudaFree(d_qoff);
        if (d_etris) cudaFree(d_etris);
        if (d_etoff) cudaFree(d_etoff);
        if (d_puv) cudaFree(d_puv);
        for (int i = 0; i < 3; ++i) {
            if (h_ring[i]) cudaFree(h_ring[i]);
            if (iso_ring[i]) cudaFree(iso_ring[i]);
            if (phi_ring[i]) cudaFree(phi_ring[i]);
        }
        if (d_tris) cudaFree(d_tris);
        if (d_toff) cudaFree(d_toff);
        if (d_pairs) cudaFree(d_pairs);
        if (d_poff) cudaFree(d_poff);
        if (d_deg) cudaFree(d_deg);
        if (d_flags) cudaFree(d_flags);
        for (int i = 0; i < 3; ++i) {
            if (qe_ring[i]) cudaFree(qe_ring[i]);
            if (q_ring[i]) cudaFree(q_ring[i]);
        }
        if (stream) cudaStreamDestroy(stream);
    }
};

// Create a persistent CUDA session holding static CSR topology + 3-buffer ping-pong rings in HBM3.
// Static topology (`d_pairs`, `d_tris`, `d_etris`, `d_quads`) uploads ONCE over PCIe and stays resident in VRAM.
void *phi_gpu_session_create(
    uint32_t n_traces,
    uint32_t n_pairs,
    int32_t has_u1,
    int32_t has_electron,
    int32_t has_coulomb,
    int32_t has_isospin,
    const uint32_t *deg_in,
    const uint32_t *pair_off_in,
    const GpuPairEntry *pairs_in,
    uint32_t pairs_len,
    const uint32_t *tri_off_in,
    const GpuTriEntry *tris_in,
    uint32_t tris_len,
    const GpuPairEndpoints *pair_uv_in,
    const uint32_t *edge_tri_off_in,
    const GpuEdgeTriEntry *edge_tris_in,
    uint32_t edge_tris_len,
    const uint32_t *quad_off_in,
    const GpuQuadEntry *quads_in,
    uint32_t quads_len
) {
    if (n_traces == 0 || !phi_gpu_available()) return nullptr;
    PhiCudaSession *s = new PhiCudaSession();
    s->n_traces = n_traces;
    s->n_pairs = n_pairs;
    s->has_u1 = has_u1 != 0;
    s->has_electron = has_electron != 0;
    s->has_coulomb = has_coulomb != 0;
    s->has_isospin = has_isospin != 0;

    if (cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete s;
        return nullptr;
    }

    cudaError_t err = cudaSuccess;
    do {
        for (int i = 0; i < 3; ++i) {
            err = alloc_and_copy(&s->q_ring[i], (const int4 *)nullptr, n_traces, s->stream);
            if (err != cudaSuccess) break;
        }
        if (err != cudaSuccess) break;

        size_t qe_cnt = s->has_electron ? n_traces : 0;
        for (int i = 0; i < 3; ++i) {
            err = alloc_and_copy(&s->qe_ring[i], (const int4 *)nullptr, qe_cnt, s->stream);
            if (err != cudaSuccess) break;
        }
        if (err != cudaSuccess) break;

        size_t phi_cnt = s->has_coulomb ? n_traces : 0;
        for (int i = 0; i < 3; ++i) {
            err = alloc_and_copy(&s->phi_ring[i], (const int32_t *)nullptr, phi_cnt, s->stream);
            if (err != cudaSuccess) break;
        }
        if (err != cudaSuccess) break;

        size_t iso_cnt = s->has_isospin ? n_traces : 0;
        for (int i = 0; i < 3; ++i) {
            err = alloc_and_copy(&s->iso_ring[i], (const int32_t *)nullptr, iso_cnt, s->stream);
            if (err != cudaSuccess) break;
        }
        if (err != cudaSuccess) break;

        err = alloc_and_copy(&s->d_flags, (const uint32_t *)nullptr, n_traces, s->stream);
        if (err != cudaSuccess) break;
        err = alloc_and_copy(&s->d_deg, deg_in, n_traces, s->stream);
        if (err != cudaSuccess) break;
        err = alloc_and_copy(&s->d_poff, pair_off_in, n_traces + 1, s->stream);
        if (err != cudaSuccess) break;
        err = alloc_and_copy(&s->d_pairs, pairs_in, pairs_len, s->stream);
        if (err != cudaSuccess) break;
        err = alloc_and_copy(&s->d_toff, tri_off_in, n_traces + 1, s->stream);
        if (err != cudaSuccess) break;
        err = alloc_and_copy(&s->d_tris, tris_in, tris_len, s->stream);
        if (err != cudaSuccess) break;

        size_t h_cnt = s->has_u1 ? n_pairs : 0;
        for (int i = 0; i < 3; ++i) {
            err = alloc_and_copy(&s->h_ring[i], (const int64_t *)nullptr, h_cnt, s->stream);
            if (err != cudaSuccess) break;
        }
        if (err != cudaSuccess) break;

        if (s->has_u1) {
            err = alloc_and_copy(&s->d_puv, pair_uv_in, n_pairs, s->stream);
            if (err != cudaSuccess) break;
            err = alloc_and_copy(&s->d_etoff, edge_tri_off_in, n_pairs + 1, s->stream);
            if (err != cudaSuccess) break;
            err = alloc_and_copy(&s->d_etris, edge_tris_in, edge_tris_len, s->stream);
            if (err != cudaSuccess) break;
        }
        if (s->has_coulomb) {
            err = alloc_and_copy(&s->d_qoff, quad_off_in, n_traces + 1, s->stream);
            if (err != cudaSuccess) break;
            err = alloc_and_copy(&s->d_quads, quads_in, quads_len, s->stream);
            if (err != cudaSuccess) break;
        }
        err = cudaStreamSynchronize(s->stream);
    } while (false);

    if (err != cudaSuccess) {
        fprintf(stderr, "[relog-phi cuda] session create error: %s\n", cudaGetErrorString(err));
        delete s;
        return nullptr;
    }
    return (void *)s;
}

void phi_gpu_session_destroy(void *handle) {
    if (!handle) return;
    PhiCudaSession *s = (PhiCudaSession *)handle;
    delete s;
}

// Execute `n_ticks` directly on the persistent CUDA session in HBM3 (zero topology upload).
// When `upload_state == 0`, continues from the state already resident in VRAM (`0` PCIe H2D bytes).
int32_t phi_gpu_session_step(
    void *handle,
    const PhiGpuParams *params,
    uint32_t n_ticks,
    int32_t upload_state,
    int32_t download_state,
    int32_t *q_cur_io,
    int32_t *q_prev_io,
    int32_t *qe_cur_io,
    int32_t *qe_prev_io,
    int32_t *phi_cur_io,
    int32_t *phi_prev_io,
    int32_t *iso_cur_io,
    int32_t *iso_prev_io,
    const uint32_t *flags_in,
    int64_t *h_cur_io,
    int64_t *h_prev_io
) {
    if (!handle || !params || n_ticks == 0 || params->n_traces == 0) return 0;
    PhiCudaSession *s = (PhiCudaSession *)handle;
    PhiGpuParams p = *params;
    uint32_t n = s->n_traces;
    uint32_t np = s->n_pairs;
    bool use_u1 = s->has_u1 && ((p.axis_mask & AX_U1) != 0u);
    bool use_el = s->has_electron && ((p.axis_mask & AX_ELECTRON) != 0u);
    bool use_coul = s->has_coulomb && ((p.axis_mask & AX_COULOMB) != 0u);
    bool use_iso = s->has_isospin && ((p.axis_mask & AX_ISOSPIN) != 0u);
    cudaError_t err = cudaSuccess;

    bool trace_dyn = ((p.axis_mask & (AX_E2 | AX_V4 | AX_ELECTRON | AX_COULOMB | AX_ISOSPIN | AX_WEAK)) != 0u);
    if (upload_state != 0) {
        s->ring_prev = 0;
        s->ring_cur = 1;
        if (trace_dyn && q_cur_io && q_prev_io) {
            err = cudaMemcpyAsync(s->q_ring[0], q_prev_io, (size_t)n * sizeof(int4), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
            err = cudaMemcpyAsync(s->q_ring[1], q_cur_io, (size_t)n * sizeof(int4), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
        }
        if (use_el && qe_cur_io && qe_prev_io) {
            err = cudaMemcpyAsync(s->qe_ring[0], qe_prev_io, (size_t)n * sizeof(int4), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
            err = cudaMemcpyAsync(s->qe_ring[1], qe_cur_io, (size_t)n * sizeof(int4), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
        }
        if (use_coul && phi_cur_io && phi_prev_io) {
            err = cudaMemcpyAsync(s->phi_ring[0], phi_prev_io, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
            err = cudaMemcpyAsync(s->phi_ring[1], phi_cur_io, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
        }
        if (use_iso && iso_cur_io && iso_prev_io) {
            err = cudaMemcpyAsync(s->iso_ring[0], iso_prev_io, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
            err = cudaMemcpyAsync(s->iso_ring[1], iso_cur_io, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
        }
        err = cudaMemcpyAsync(s->d_flags, flags_in, (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
        if (err != cudaSuccess) return -3;
        if (use_u1 && np > 0) {
            err = cudaMemcpyAsync(s->h_ring[0], h_prev_io, (size_t)np * sizeof(int64_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
            err = cudaMemcpyAsync(s->h_ring[1], h_cur_io, (size_t)np * sizeof(int64_t), cudaMemcpyHostToDevice, s->stream);
            if (err != cudaSuccess) return -3;
        }
    }

    const uint32_t block = 256;
    const uint32_t grid_t = (n + block - 1) / block;
    const uint32_t grid_h = (np + block - 1) / block;

    uint32_t i_prev = s->ring_prev;
    uint32_t i_cur = s->ring_cur;
    if (!trace_dyn && (!use_u1 || np == 0)) {
        return 0;
    }
    if (!trace_dyn && use_u1 && np > 0) {
        for (uint32_t t = 0; t < n_ticks; ++t) {
            uint32_t i_next = 3u - i_prev - i_cur;
            phi_step_holds_kernel<<<grid_h, block, 0, s->stream>>>(
                p, s->q_ring[0], s->d_flags, s->d_puv, s->d_etoff, s->d_etris,
                s->h_ring[i_cur], s->h_ring[i_prev], s->h_ring[i_next], s->qe_ring[0]
            );
            i_prev = i_cur;
            i_cur = i_next;
        }
    } else {
        for (uint32_t t = 0; t < n_ticks; ++t) {
            uint32_t i_next = 3u - i_prev - i_cur;

            phi_step_traces_kernel<<<grid_t, block, 0, s->stream>>>(
                p, s->q_ring[i_cur], s->q_ring[i_prev], s->q_ring[i_next],
                s->d_flags, s->d_deg, s->d_poff, s->d_pairs, s->d_toff, s->d_tris, s->h_ring[i_cur],
                s->qe_ring[i_cur], s->qe_ring[i_prev], s->qe_ring[i_next],
                s->phi_ring[i_cur], s->phi_ring[i_prev], s->phi_ring[i_next],
                s->d_qoff, s->d_quads,
                s->iso_ring[i_cur], s->iso_ring[i_prev], s->iso_ring[i_next]
            );
            if (use_u1 && np > 0) {
                phi_step_holds_kernel<<<grid_h, block, 0, s->stream>>>(
                    p, s->q_ring[i_cur], s->d_flags, s->d_puv, s->d_etoff, s->d_etris,
                    s->h_ring[i_cur], s->h_ring[i_prev], s->h_ring[i_next], s->qe_ring[i_cur]
                );
            }
            i_prev = i_cur;
            i_cur = i_next;
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[relog-phi cuda] kernel launch error: %s\n", cudaGetErrorString(err));
        return -5;
    }
    s->ring_prev = i_prev;
    s->ring_cur = i_cur;

    if (download_state != 0) {
        if (trace_dyn && q_cur_io && q_prev_io) {
            err = cudaMemcpyAsync(q_prev_io, s->q_ring[i_prev], (size_t)n * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
            err = cudaMemcpyAsync(q_cur_io, s->q_ring[i_cur], (size_t)n * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
        }
        if (use_el && qe_cur_io && qe_prev_io) {
            err = cudaMemcpyAsync(qe_prev_io, s->qe_ring[i_prev], (size_t)n * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
            err = cudaMemcpyAsync(qe_cur_io, s->qe_ring[i_cur], (size_t)n * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
        }
        if (use_coul && phi_cur_io && phi_prev_io) {
            err = cudaMemcpyAsync(phi_prev_io, s->phi_ring[i_prev], (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
            err = cudaMemcpyAsync(phi_cur_io, s->phi_ring[i_cur], (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
        }
        if (use_iso && iso_cur_io && iso_prev_io) {
            err = cudaMemcpyAsync(iso_prev_io, s->iso_ring[i_prev], (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
            err = cudaMemcpyAsync(iso_cur_io, s->iso_ring[i_cur], (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
        }
        if (use_u1 && np > 0) {
            err = cudaMemcpyAsync(h_prev_io, s->h_ring[i_prev], (size_t)np * sizeof(int64_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
            err = cudaMemcpyAsync(h_cur_io, s->h_ring[i_cur], (size_t)np * sizeof(int64_t), cudaMemcpyDeviceToHost, s->stream);
            if (err != cudaSuccess) return -4;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "[relog-phi cuda] kernel/sync error: %s\n", cudaGetErrorString(err));
            return -5;
        }
    }
    return 0;
}

__global__ void phi_gather_q_subset_kernel(
    uint32_t count,
    uint32_t n_traces,
    const uint32_t *__restrict__ ids,
    const int4 *__restrict__ q_cur,
    const int4 *__restrict__ q_prev,
    int4 *__restrict__ out_cur,
    int4 *__restrict__ out_prev
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t u = ids[i];
    if (u < n_traces) {
        out_cur[i] = q_cur[u];
        out_prev[i] = q_prev[u];
    }
}

__global__ void phi_gather_h_subset_kernel(
    uint32_t count,
    uint32_t n_pairs,
    const uint32_t *__restrict__ ids,
    const int64_t *__restrict__ h_cur,
    const int64_t *__restrict__ h_prev,
    int64_t *__restrict__ out_cur,
    int64_t *__restrict__ out_prev
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t idx = ids[i];
    if (idx < n_pairs) {
        out_cur[i] = h_cur[idx];
        out_prev[i] = h_prev[idx];
    }
}

int32_t phi_gpu_session_read_subset(
    void *handle,
    int32_t read_q,
    const uint32_t *trace_ids,
    uint32_t n_watch_traces,
    int32_t *q_cur_out,
    int32_t *q_prev_out,
    int32_t read_h,
    const uint32_t *pair_ids,
    uint32_t n_watch_pairs,
    int64_t *h_cur_out,
    int64_t *h_prev_out
) {
    if (!handle) return -1;
    PhiCudaSession *s = (PhiCudaSession *)handle;
    cudaError_t err = cudaSuccess;
    const uint32_t block = 128;

    if (read_q != 0 && n_watch_traces > 0 && trace_ids && q_cur_out && q_prev_out) {
        if (n_watch_traces > s->wt_cap) {
            if (s->d_wt_ids) cudaFree(s->d_wt_ids);
            if (s->d_wt_qcur) cudaFree(s->d_wt_qcur);
            if (s->d_wt_qprev) cudaFree(s->d_wt_qprev);
            s->d_wt_ids = nullptr; s->d_wt_qcur = nullptr; s->d_wt_qprev = nullptr;
            s->wt_cap = 0;
            err = cudaMalloc((void **)&s->d_wt_ids, (size_t)n_watch_traces * sizeof(uint32_t));
            if (err != cudaSuccess) return -6;
            err = cudaMalloc((void **)&s->d_wt_qcur, (size_t)n_watch_traces * sizeof(int4));
            if (err != cudaSuccess) return -6;
            err = cudaMalloc((void **)&s->d_wt_qprev, (size_t)n_watch_traces * sizeof(int4));
            if (err != cudaSuccess) return -6;
            s->wt_cap = n_watch_traces;
        }
        err = cudaMemcpyAsync(s->d_wt_ids, trace_ids, (size_t)n_watch_traces * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
        if (err != cudaSuccess) return -6;
        uint32_t grid = (n_watch_traces + block - 1) / block;
        phi_gather_q_subset_kernel<<<grid, block, 0, s->stream>>>(
            n_watch_traces, s->n_traces, s->d_wt_ids,
            s->q_ring[s->ring_cur], s->q_ring[s->ring_prev],
            s->d_wt_qcur, s->d_wt_qprev
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return -6;
        err = cudaMemcpyAsync(q_cur_out, s->d_wt_qcur, (size_t)n_watch_traces * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
        if (err != cudaSuccess) return -6;
        err = cudaMemcpyAsync(q_prev_out, s->d_wt_qprev, (size_t)n_watch_traces * sizeof(int4), cudaMemcpyDeviceToHost, s->stream);
        if (err != cudaSuccess) return -6;
    }

    if (read_h != 0 && s->has_u1 && n_watch_pairs > 0 && pair_ids && h_cur_out && h_prev_out) {
        if (n_watch_pairs > s->wp_cap) {
            if (s->d_wp_ids) cudaFree(s->d_wp_ids);
            if (s->d_wp_hcur) cudaFree(s->d_wp_hcur);
            if (s->d_wp_hprev) cudaFree(s->d_wp_hprev);
            s->d_wp_ids = nullptr; s->d_wp_hcur = nullptr; s->d_wp_hprev = nullptr;
            s->wp_cap = 0;
            err = cudaMalloc((void **)&s->d_wp_ids, (size_t)n_watch_pairs * sizeof(uint32_t));
            if (err != cudaSuccess) return -6;
            err = cudaMalloc((void **)&s->d_wp_hcur, (size_t)n_watch_pairs * sizeof(int64_t));
            if (err != cudaSuccess) return -6;
            err = cudaMalloc((void **)&s->d_wp_hprev, (size_t)n_watch_pairs * sizeof(int64_t));
            if (err != cudaSuccess) return -6;
            s->wp_cap = n_watch_pairs;
        }
        err = cudaMemcpyAsync(s->d_wp_ids, pair_ids, (size_t)n_watch_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
        if (err != cudaSuccess) return -6;
        uint32_t grid = (n_watch_pairs + block - 1) / block;
        phi_gather_h_subset_kernel<<<grid, block, 0, s->stream>>>(
            n_watch_pairs, s->n_pairs, s->d_wp_ids,
            s->h_ring[s->ring_cur], s->h_ring[s->ring_prev],
            s->d_wp_hcur, s->d_wp_hprev
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return -6;
        err = cudaMemcpyAsync(h_cur_out, s->d_wp_hcur, (size_t)n_watch_pairs * sizeof(int64_t), cudaMemcpyDeviceToHost, s->stream);
        if (err != cudaSuccess) return -6;
        err = cudaMemcpyAsync(h_prev_out, s->d_wp_hprev, (size_t)n_watch_pairs * sizeof(int64_t), cudaMemcpyDeviceToHost, s->stream);
        if (err != cudaSuccess) return -6;
    }

    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[relog-phi cuda] read_subset error: %s\n", cudaGetErrorString(err));
        return -6;
    }
    return 0;
}

} // extern "C"
