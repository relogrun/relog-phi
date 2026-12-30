// Zero-dependency Apple Metal compute bridge for `relog-phi`.
//
// Executes pure-integer, coordinate-free `PhiAlgebra` synchronous steps (`E2 + E4 + V4 + DAMP + U1`)
// directly on flat CSR buffers derived from `relog_dc::Fabric::prepare_regime_flat`.
// Bit-for-bit identical to CPU `Fabric::step_regime`.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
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
} PhiGpuParams;

typedef struct {
    uint32_t peer;
    uint32_t hold_idx;
    int32_t sign;
    uint32_t _pad;
} GpuPairEntry;

typedef struct {
    uint32_t b;
    uint32_t c;
    uint32_t h_ab;
    uint32_t h_ac;
    int32_t s_ab;
    int32_t s_ac;
} GpuTriEntry;

typedef struct {
    uint32_t h_uc;
    uint32_t h_vc;
    uint32_t c;
    int32_t s_uc;
    int32_t s_vc;
    int32_t _pad;
} GpuEdgeTriEntry;

typedef struct {
    uint32_t u;
    uint32_t v;
} GpuPairEndpoints;

typedef struct {
    uint32_t b;
    uint32_t c;
    uint32_t d;
    uint32_t _pad;
} GpuQuadEntry;

static NSString *const kPhiMetalSource = @R"METAL(
#include <metal_stdlib>
using namespace metal;

constant int64_t Q_R = 65536;
constant int64_t Q_SCALE = 4096;
constant int64_t U1_HALF_PI = 102944;
constant int64_t U1_TWO_PI = 411775;

constant uint32_t AX_E2        = 1u << 0;
constant uint32_t AX_E4        = 1u << 1;
constant uint32_t AX_DAMP      = 1u << 2;
constant uint32_t AX_V4        = 1u << 3;
constant uint32_t AX_S1_PLANAR = 1u << 4;
constant uint32_t AX_U1        = 1u << 5;
constant uint32_t AX_ELECTRON  = 1u << 6;
constant uint32_t AX_COULOMB   = 1u << 7;
constant uint32_t AX_ISOSPIN   = 1u << 8;
constant uint32_t AX_WEAK      = 1u << 9;

constant uint32_t FLAG_PINNED  = 1u << 0;
constant uint32_t FLAG_IN_SCOPE = 1u << 2;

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

inline int64_t div_round_i64(int64_t a, int64_t b) {
    return (a >= 0) ? ((a + b / 2) / b) : ((a - b / 2) / b);
}

inline int64_t div_round_q16(int64_t a) {
    return (a >= 0) ? ((a + 32768) >> 16) : -(((-a) + 32768) >> 16);
}

inline int64_t div_round_q12(int64_t a) {
    return (a >= 0) ? ((a + 2048) >> 12) : -(((-a) + 2048) >> 12);
}

inline uint64_t isqrt_u64(uint64_t n) {
    if (n < 2ULL) return n;
    uint32_t lz = clz(n);
    uint32_t shift = (65u - lz) >> 1;
    uint64_t x = 1ULL << shift;
    while (true) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

// Exact signed rounded `(a * b) / den` (half away from zero, matching Rust `div_round_i128(a * b, den)`).
inline int64_t mul_div_round_i128(int64_t a, int64_t b, uint64_t den) {
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t hi = mulhi(ua, ub);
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

inline int64_t det3_i64(
    int64_t a0, int64_t a1, int64_t a2,
    int64_t b0, int64_t b1, int64_t b2,
    int64_t c0, int64_t c1, int64_t c2
) {
    return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
}

inline bool int4_eq(int4 a, int4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

inline void cof3_i64(
    int4 x, int4 y, int4 z,
    thread int64_t &c0, thread int64_t &c1, thread int64_t &c2, thread int64_t &c3
) {
    int64_t x0 = (int64_t)x.x, x1 = (int64_t)x.y, x2 = (int64_t)x.z, x3 = (int64_t)x.w;
    int64_t y0 = (int64_t)y.x, y1 = (int64_t)y.y, y2 = (int64_t)y.z, y3 = (int64_t)y.w;
    int64_t z0 = (int64_t)z.x, z1 = (int64_t)z.y, z2 = (int64_t)z.z, z3 = (int64_t)z.w;
    c0 =  det3_i64(x1, x2, x3, y1, y2, y3, z1, z2, z3);
    c1 = -det3_i64(x0, x2, x3, y0, y2, y3, z0, z2, z3);
    c2 =  det3_i64(x0, x1, x3, y0, y1, y3, z0, z1, z3);
    c3 = -det3_i64(x0, x1, x2, y0, y1, y2, z0, z1, z2);
}

inline void i128_mul_add(thread uint64_t &sum_hi, thread uint64_t &sum_lo, int64_t a, int64_t b) {
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t p_hi = mulhi(ua, ub);
    uint64_t p_lo = ua * ub;
    if (neg && (p_hi != 0ULL || p_lo != 0ULL)) {
        p_lo = ~p_lo + 1ULL;
        p_hi = ~p_hi + (p_lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t nl = sum_lo + p_lo;
    sum_hi += p_hi + (nl < sum_lo ? 1ULL : 0ULL);
    sum_lo = nl;
}

inline int64_t det4_div_round_48(int4 w, int64_t c0, int64_t c1, int64_t c2, int64_t c3) {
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

inline int64_t mul_div_round_pow48(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    bool neg = (a < 0) ^ (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-b) : (uint64_t)b;
    uint64_t hi = mulhi(ua, ub);
    uint64_t lo = ua * ub;
    uint64_t nl = lo + (1ULL << 47);
    if (nl < lo) hi += 1ULL;
    uint64_t q = (hi << 16) | (nl >> 48);
    return neg ? -(int64_t)q : (int64_t)q;
}

inline void eval_octant_q16(int64_t x, thread int64_t &c, thread int64_t &s) {
    int64_t x2 = (x * x) >> 16;
    int64_t x3 = (x2 * x) >> 16;
    int64_t x4 = (x2 * x2) >> 16;
    int64_t x5 = (x4 * x) >> 16;
    int64_t x6 = (x4 * x2) >> 16;
    c = Q_R - x2 / 2 + x4 / 24 - x6 / 720;
    s = x - x3 / 6 + x5 / 120;
}

inline void int_cos_sin_q16(int64_t angle_q, thread int64_t &out_c, thread int64_t &out_s) {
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

inline int4 u1_transport(int4 q, int64_t angle_q) {
    if (angle_q == 0) return q;
    int64_t c, s;
    int_cos_sin_q16(angle_q, c, s);
    int64_t q1 = div_round_q16((int64_t)q.y * c - (int64_t)q.z * s);
    int64_t q2 = div_round_q16((int64_t)q.y * s + (int64_t)q.z * c);
    q1 = clamp(q1, -Q_R, Q_R);
    q2 = clamp(q2, -Q_R, Q_R);
    return int4(q.x, (int32_t)q1, (int32_t)q2, q.w);
}

inline int4 project_s3(int64_t r0, int64_t r1, int64_t r2, int64_t r3, int4 fallback) {
    uint64_t n2 = (uint64_t)(r0 * r0) + (uint64_t)(r1 * r1)
                + (uint64_t)(r2 * r2) + (uint64_t)(r3 * r3);
    if (n2 == 0ULL) return fallback;
    int64_t r = (int64_t)isqrt_u64(n2);
    if (r == 0) return fallback;
    int64_t o0 = clamp(div_round_i64(r0 * Q_R, r), -Q_R, Q_R);
    int64_t o1 = clamp(div_round_i64(r1 * Q_R, r), -Q_R, Q_R);
    int64_t o2 = clamp(div_round_i64(r2 * Q_R, r), -Q_R, Q_R);
    int64_t o3 = clamp(div_round_i64(r3 * Q_R, r), -Q_R, Q_R);
    return int4((int32_t)o0, (int32_t)o1, (int32_t)o2, (int32_t)o3);
}

inline int4 step_s3_fiber(
    uint u,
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
    device const int4 *q_cur,
    device const int4 *q_prev,
    device const uint32_t *pair_off,
    device const GpuPairEntry *pairs,
    device const uint32_t *tri_off,
    device const GpuTriEntry *tris,
    device const int64_t *h_cur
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
        vt0 = clamp(v0 - mul_div_round_i128(dot, q0, den_q2), -lim, lim);
        vt1 = clamp(v1 - mul_div_round_i128(dot, q1, den_q2), -lim, lim);
        vt2 = clamp(v2 - mul_div_round_i128(dot, q2, den_q2), -lim, lim);
        vt3 = clamp(v3 - mul_div_round_i128(dot, q3, den_q2), -lim, lim);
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

kernel void phi_step_traces(
    constant PhiGpuParams &p          [[buffer(0)]],
    device const int4 *q_cur          [[buffer(1)]],
    device const int4 *q_prev         [[buffer(2)]],
    device int4 *q_next               [[buffer(3)]],
    device const uint32_t *flags      [[buffer(4)]],
    device const uint32_t *deg_of     [[buffer(5)]],
    device const uint32_t *pair_off   [[buffer(6)]],
    device const GpuPairEntry *pairs  [[buffer(7)]],
    device const uint32_t *tri_off    [[buffer(8)]],
    device const GpuTriEntry *tris    [[buffer(9)]],
    device const int64_t *h_cur       [[buffer(10)]],
    device const int4 *qe_cur         [[buffer(11)]],
    device const int4 *qe_prev        [[buffer(12)]],
    device int4 *qe_next              [[buffer(13)]],
    device const int32_t *phi_cur     [[buffer(14)]],
    device const int32_t *phi_prev    [[buffer(15)]],
    device int32_t *phi_next          [[buffer(16)]],
    device const uint32_t *quad_off   [[buffer(17)]],
    device const GpuQuadEntry *quads  [[buffer(18)]],
    device const int32_t *iso_cur     [[buffer(19)]],
    device const int32_t *iso_prev    [[buffer(20)]],
    device int32_t *iso_next          [[buffer(21)]],
    uint u                            [[thread_position_in_grid]]
) {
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
        int4 qu_p = use_p ? q_cur[u] : int4(0);
        int4 qu_e = use_e ? qe_cur[u] : int4(0);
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
                        q_frac = clamp(div_round_i64(raw_q, 8), (int64_t)0, Q_R);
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
            int64_t keep_phi = clamp(Q_SCALE - (int64_t)p.coul_damp_q, (int64_t)0, Q_SCALE);
            int64_t damp_vel = div_round_q12(vel * keep_phi);
            int64_t lap = div_round_i64(dphi_lap * (int64_t)p.coul_c2_q, deg * Q_SCALE);
            int64_t mass_term = div_round_q12(cur_phi * (int64_t)p.coul_m2_q);
            int64_t src = div_round_i64(dphi_src * (int64_t)p.coul_g_q, deg * Q_SCALE);
            int64_t next_phi = clamp(cur_phi + damp_vel + lap - mass_term + src, (int64_t)-1000000000, (int64_t)1000000000);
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
            int64_t w_core = max(Q_R - (int64_t)q_cur[u].x, (int64_t)0);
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
            iso_next[u] = (int32_t)clamp(iso_i + v_iso, -lim, lim);
        } else {
            iso_next[u] = iso_cur[u];
        }
    }
}

// Provably fits in signed `int64_t` for all `|q| <= Q_R = 2^16`: `|s22|, |s12| <= 2^20`,
// `|w1|, |w2| <= 2^38`, and `|w2 * pi.y - w1 * pi.z| <= 2^55 < 2^63 - 1`.
inline int64_t e4_corner_dg(int4 qo, int4 qi, int4 qj, int64_t a_oi, int64_t a_oj, int64_t q_sign) {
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

inline int64_t e4_edge_current(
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

kernel void phi_step_holds(
    constant PhiGpuParams &p                [[buffer(0)]],
    device const int4 *q_cur                [[buffer(1)]],
    device const uint32_t *flags            [[buffer(2)]],
    device const GpuPairEndpoints *pair_uv  [[buffer(3)]],
    device const uint32_t *edge_tri_off     [[buffer(4)]],
    device const GpuEdgeTriEntry *edge_tris [[buffer(5)]],
    device const int64_t *h_cur             [[buffer(6)]],
    device const int64_t *h_prev            [[buffer(7)]],
    device int64_t *h_next                  [[buffer(8)]],
    device const int4 *qe_cur               [[buffer(9)]],
    uint h                                  [[thread_position_in_grid]]
) {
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
    int4 qu_p = (need_p || need_e4_p) ? q_cur[uv.u] : int4(0);
    int4 qv_p = (need_p || need_e4_p) ? q_cur[uv.v] : int4(0);
    int4 qu_e = (need_e || need_e4_e) ? qe_cur[uv.u] : int4(0);
    int4 qv_e = (need_e || need_e4_e) ? qe_cur[uv.v] : int4(0);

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
)METAL";

@interface PhiMetalContext : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> psoTraces;
@property(nonatomic, strong) id<MTLComputePipelineState> psoHolds;
@end

@implementation PhiMetalContext
@end

static PhiMetalContext *get_shared_ctx(void) {
    static PhiMetalContext *ctx = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) return;
            NSError *err = nil;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            id<MTLLibrary> lib = [dev newLibraryWithSource:kPhiMetalSource options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "[relog-phi metal] MSL compile error: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "unknown");
                return;
            }
            id<MTLFunction> fnT = [lib newFunctionWithName:@"phi_step_traces"];
            id<MTLFunction> fnH = [lib newFunctionWithName:@"phi_step_holds"];
            if (!fnT || !fnH) {
                fprintf(stderr, "[relog-phi metal] missing kernel function\n");
                return;
            }
            id<MTLComputePipelineState> psoT = [dev newComputePipelineStateWithFunction:fnT error:&err];
            id<MTLComputePipelineState> psoH = [dev newComputePipelineStateWithFunction:fnH error:&err];
            if (!psoT || !psoH) {
                fprintf(stderr, "[relog-phi metal] PSO error: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "unknown");
                return;
            }
            PhiMetalContext *c = [PhiMetalContext new];
            c.device = dev;
            c.queue = [dev newCommandQueue];
            c.psoTraces = psoT;
            c.psoHolds = psoH;
            ctx = c;
        }
    });
    return ctx;
}

int32_t phi_gpu_available(void) {
    return get_shared_ctx() != nil ? 1 : 0;
}

size_t phi_gpu_backend_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    if (!get_shared_ctx()) {
        buf[0] = '\0';
        return 0;
    }
    const char *name = "Metal";
    size_t len = strlen(name);
    if (len >= cap) len = cap - 1;
    memcpy(buf, name, len);
    buf[len] = '\0';
    return len;
}

size_t phi_gpu_device_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    PhiMetalContext *ctx = get_shared_ctx();
    if (!ctx) {
        buf[0] = '\0';
        return 0;
    }
    const char *name = [[ctx.device name] UTF8String];
    size_t len = strlen(name);
    if (len >= cap) len = cap - 1;
    memcpy(buf, name, len);
    buf[len] = '\0';
    return len;
}

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src, size_t bytes) {
    size_t len = bytes > 0 ? bytes : 16;
    id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (buf && src && bytes > 0) {
        memcpy([buf contents], src, bytes);
    }
    return buf;
}

@interface PhiMetalSession : NSObject
@property(nonatomic, assign) uint32_t nTraces;
@property(nonatomic, assign) uint32_t nPairs;
@property(nonatomic, assign) bool hasU1;
@property(nonatomic, assign) bool hasElectron;
@property(nonatomic, assign) bool hasCoulomb;
@property(nonatomic, assign) bool hasIsospin;
@property(nonatomic, assign) uint32_t ringPrev;
@property(nonatomic, assign) uint32_t ringCur;
@property(nonatomic, strong) id<MTLBuffer> q0;
@property(nonatomic, strong) id<MTLBuffer> q1;
@property(nonatomic, strong) id<MTLBuffer> q2;
@property(nonatomic, strong) id<MTLBuffer> qe0;
@property(nonatomic, strong) id<MTLBuffer> qe1;
@property(nonatomic, strong) id<MTLBuffer> qe2;
@property(nonatomic, strong) id<MTLBuffer> phi0;
@property(nonatomic, strong) id<MTLBuffer> phi1;
@property(nonatomic, strong) id<MTLBuffer> phi2;
@property(nonatomic, strong) id<MTLBuffer> iso0;
@property(nonatomic, strong) id<MTLBuffer> iso1;
@property(nonatomic, strong) id<MTLBuffer> iso2;
@property(nonatomic, strong) id<MTLBuffer> h0;
@property(nonatomic, strong) id<MTLBuffer> h1;
@property(nonatomic, strong) id<MTLBuffer> h2;
@property(nonatomic, strong) id<MTLBuffer> bFlags;
@property(nonatomic, strong) id<MTLBuffer> bDeg;
@property(nonatomic, strong) id<MTLBuffer> bPoff;
@property(nonatomic, strong) id<MTLBuffer> bPairs;
@property(nonatomic, strong) id<MTLBuffer> bToff;
@property(nonatomic, strong) id<MTLBuffer> bTris;
@property(nonatomic, strong) id<MTLBuffer> bPuv;
@property(nonatomic, strong) id<MTLBuffer> bEtoff;
@property(nonatomic, strong) id<MTLBuffer> bEtris;
@property(nonatomic, strong) id<MTLBuffer> bQoff;
@property(nonatomic, strong) id<MTLBuffer> bQuads;
@end

@implementation PhiMetalSession
@end

// Create a persistent Metal GPU session holding static CSR topology + 3-buffer ping-pong rings.
// Static topology (`pairs`, `tris`, `edge_tris`, `quads`) is uploaded ONCE and reused across all steps.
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
    if (n_traces == 0) return NULL;
    PhiMetalContext *ctx = get_shared_ctx();
    if (!ctx) return NULL;

    @autoreleasepool {
        id<MTLDevice> dev = ctx.device;
        bool use_u1 = has_u1 != 0;
        bool use_el = has_electron != 0;
        bool use_coul = has_coulomb != 0;
        bool use_iso = has_isospin != 0;
        size_t q_bytes = (size_t)n_traces * 4 * sizeof(int32_t);
        size_t qe_bytes = use_el ? q_bytes : 16;
        size_t phi_bytes = use_coul ? (size_t)n_traces * sizeof(int32_t) : 16;
        size_t iso_bytes = use_iso ? (size_t)n_traces * sizeof(int32_t) : 16;
        size_t h_bytes = use_u1 ? (size_t)n_pairs * sizeof(int64_t) : 16;

        PhiMetalSession *s = [PhiMetalSession new];
        s.nTraces = n_traces;
        s.nPairs = n_pairs;
        s.hasU1 = use_u1;
        s.hasElectron = use_el;
        s.hasCoulomb = use_coul;
        s.hasIsospin = use_iso;
        s.ringPrev = 0;
        s.ringCur = 1;
        s.q0 = make_shared_buf(dev, NULL, q_bytes);
        s.q1 = make_shared_buf(dev, NULL, q_bytes);
        s.q2 = make_shared_buf(dev, NULL, q_bytes);
        s.qe0 = make_shared_buf(dev, NULL, qe_bytes);
        s.qe1 = make_shared_buf(dev, NULL, qe_bytes);
        s.qe2 = make_shared_buf(dev, NULL, qe_bytes);
        s.phi0 = make_shared_buf(dev, NULL, phi_bytes);
        s.phi1 = make_shared_buf(dev, NULL, phi_bytes);
        s.phi2 = make_shared_buf(dev, NULL, phi_bytes);
        s.iso0 = make_shared_buf(dev, NULL, iso_bytes);
        s.iso1 = make_shared_buf(dev, NULL, iso_bytes);
        s.iso2 = make_shared_buf(dev, NULL, iso_bytes);
        s.h0 = make_shared_buf(dev, NULL, h_bytes);
        s.h1 = make_shared_buf(dev, NULL, h_bytes);
        s.h2 = make_shared_buf(dev, NULL, h_bytes);
        s.bFlags = make_shared_buf(dev, NULL, (size_t)n_traces * sizeof(uint32_t));
        s.bDeg = make_shared_buf(dev, deg_in, (size_t)n_traces * sizeof(uint32_t));
        s.bPoff = make_shared_buf(dev, pair_off_in, (size_t)(n_traces + 1) * sizeof(uint32_t));
        s.bPairs = make_shared_buf(dev, pairs_in, (size_t)pairs_len * sizeof(GpuPairEntry));
        s.bToff = make_shared_buf(dev, tri_off_in, (size_t)(n_traces + 1) * sizeof(uint32_t));
        s.bTris = make_shared_buf(dev, tris_in, (size_t)tris_len * sizeof(GpuTriEntry));
        s.bPuv = use_u1
            ? make_shared_buf(dev, pair_uv_in, (size_t)n_pairs * sizeof(GpuPairEndpoints))
            : make_shared_buf(dev, NULL, 16);
        s.bEtoff = use_u1
            ? make_shared_buf(dev, edge_tri_off_in, (size_t)(n_pairs + 1) * sizeof(uint32_t))
            : make_shared_buf(dev, NULL, 16);
        s.bEtris = use_u1
            ? make_shared_buf(dev, edge_tris_in, (size_t)edge_tris_len * sizeof(GpuEdgeTriEntry))
            : make_shared_buf(dev, NULL, 16);
        s.bQoff = use_coul
            ? make_shared_buf(dev, quad_off_in, (size_t)(n_traces + 1) * sizeof(uint32_t))
            : make_shared_buf(dev, NULL, 16);
        s.bQuads = use_coul
            ? make_shared_buf(dev, quads_in, (size_t)quads_len * sizeof(GpuQuadEntry))
            : make_shared_buf(dev, NULL, 16);
        if (!s.q0 || !s.q1 || !s.q2 || !s.qe0 || !s.qe1 || !s.qe2
            || !s.phi0 || !s.phi1 || !s.phi2 || !s.iso0 || !s.iso1 || !s.iso2
            || !s.h0 || !s.h1 || !s.h2 || !s.bFlags || !s.bDeg
            || !s.bPoff || !s.bPairs || !s.bToff || !s.bTris
            || !s.bPuv || !s.bEtoff || !s.bEtris || !s.bQoff || !s.bQuads) {
            return NULL;
        }
        return (__bridge_retained void *)s;
    }
}

void phi_gpu_session_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        PhiMetalSession *s = (__bridge_transfer PhiMetalSession *)handle;
        (void)s;
    }
}

// Execute `n_ticks` directly on the persistent GPU session (zero topology reallocation/copy).
// When `upload_state == 0`, continues from the ping-pong ring already resident in GPU memory.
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
    PhiMetalContext *ctx = get_shared_ctx();
    if (!ctx) return -1;

    @autoreleasepool {
        PhiMetalSession *s = (__bridge PhiMetalSession *)handle;
        uint32_t n = s.nTraces;
        uint32_t np = s.nPairs;
        bool use_u1 = s.hasU1 && ((params->axis_mask & (1u << 5)) != 0u);
        bool use_el = s.hasElectron && ((params->axis_mask & (1u << 6)) != 0u);
        bool use_coul = s.hasCoulomb && ((params->axis_mask & (1u << 7)) != 0u);
        bool use_iso = s.hasIsospin && ((params->axis_mask & (1u << 8)) != 0u);
        size_t q_bytes = (size_t)n * 4 * sizeof(int32_t);
        size_t phi_bytes = (size_t)n * sizeof(int32_t);
        size_t h_bytes = (size_t)np * sizeof(int64_t);

        id<MTLBuffer> q_ring[3] = {s.q0, s.q1, s.q2};
        id<MTLBuffer> qe_ring[3] = {s.qe0, s.qe1, s.qe2};
        id<MTLBuffer> phi_ring[3] = {s.phi0, s.phi1, s.phi2};
        id<MTLBuffer> iso_ring[3] = {s.iso0, s.iso1, s.iso2};
        id<MTLBuffer> h_ring[3] = {s.h0, s.h1, s.h2};

        bool trace_dyn = ((params->axis_mask & ((1u << 0) | (1u << 3) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9))) != 0u);
        if (upload_state != 0) {
            s.ringPrev = 0;
            s.ringCur = 1;
            if (trace_dyn && q_cur_io && q_prev_io) {
                memcpy([q_ring[0] contents], q_prev_io, q_bytes);
                memcpy([q_ring[1] contents], q_cur_io, q_bytes);
            }
            if (use_el && qe_cur_io && qe_prev_io) {
                memcpy([qe_ring[0] contents], qe_prev_io, q_bytes);
                memcpy([qe_ring[1] contents], qe_cur_io, q_bytes);
            }
            if (use_coul && phi_cur_io && phi_prev_io) {
                memcpy([phi_ring[0] contents], phi_prev_io, phi_bytes);
                memcpy([phi_ring[1] contents], phi_cur_io, phi_bytes);
            }
            if (use_iso && iso_cur_io && iso_prev_io) {
                memcpy([iso_ring[0] contents], iso_prev_io, phi_bytes);
                memcpy([iso_ring[1] contents], iso_cur_io, phi_bytes);
            }
            memcpy([s.bFlags contents], flags_in, (size_t)n * sizeof(uint32_t));
            if (use_u1 && np > 0) {
                memcpy([h_ring[0] contents], h_prev_io, h_bytes);
                memcpy([h_ring[1] contents], h_cur_io, h_bytes);
            }
        }

        NSUInteger tg_t = ctx.psoTraces.maxTotalThreadsPerThreadgroup;
        if (tg_t > 256) tg_t = 256;
        if (tg_t > n) tg_t = n;
        NSUInteger tg_h = ctx.psoHolds.maxTotalThreadsPerThreadgroup;
        if (tg_h > 256) tg_h = 256;
        if (np > 0 && tg_h > np) tg_h = np;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t i_prev = s.ringPrev;
        uint32_t i_cur = s.ringCur;

        if (!trace_dyn && (!use_u1 || np == 0)) {
            [enc endEncoding];
            return 0;
        } else if (!use_u1) {
            // Static pipeline + topology buffers bound once for all `n_ticks`.
            [enc setComputePipelineState:ctx.psoTraces];
            [enc setBytes:params length:sizeof(PhiGpuParams) atIndex:0];
            [enc setBuffer:s.bFlags offset:0 atIndex:4];
            [enc setBuffer:s.bDeg offset:0 atIndex:5];
            [enc setBuffer:s.bPoff offset:0 atIndex:6];
            [enc setBuffer:s.bPairs offset:0 atIndex:7];
            [enc setBuffer:s.bToff offset:0 atIndex:8];
            [enc setBuffer:s.bTris offset:0 atIndex:9];
            [enc setBuffer:h_ring[0] offset:0 atIndex:10];
            [enc setBuffer:s.bQoff offset:0 atIndex:17];
            [enc setBuffer:s.bQuads offset:0 atIndex:18];
            for (uint32_t t = 0; t < n_ticks; ++t) {
                uint32_t i_next = 3u - i_prev - i_cur;
                [enc setBuffer:q_ring[i_cur] offset:0 atIndex:1];
                [enc setBuffer:q_ring[i_prev] offset:0 atIndex:2];
                [enc setBuffer:q_ring[i_next] offset:0 atIndex:3];
                [enc setBuffer:qe_ring[i_cur] offset:0 atIndex:11];
                [enc setBuffer:qe_ring[i_prev] offset:0 atIndex:12];
                [enc setBuffer:qe_ring[i_next] offset:0 atIndex:13];
                [enc setBuffer:phi_ring[i_cur] offset:0 atIndex:14];
                [enc setBuffer:phi_ring[i_prev] offset:0 atIndex:15];
                [enc setBuffer:phi_ring[i_next] offset:0 atIndex:16];
                [enc setBuffer:iso_ring[i_cur] offset:0 atIndex:19];
                [enc setBuffer:iso_ring[i_prev] offset:0 atIndex:20];
                [enc setBuffer:iso_ring[i_next] offset:0 atIndex:21];
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];
                if (t + 1 < n_ticks) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                i_prev = i_cur;
                i_cur = i_next;
            }
        } else if (!trace_dyn && np > 0) {
            // Pure `AXIS_U1` hold wave: traces stay frozen (`prev = cur`), run only `phi_step_holds`.
            [enc setComputePipelineState:ctx.psoHolds];
            [enc setBytes:params length:sizeof(PhiGpuParams) atIndex:0];
            [enc setBuffer:q_ring[0] offset:0 atIndex:1];
            [enc setBuffer:s.bFlags offset:0 atIndex:2];
            [enc setBuffer:s.bPuv offset:0 atIndex:3];
            [enc setBuffer:s.bEtoff offset:0 atIndex:4];
            [enc setBuffer:s.bEtris offset:0 atIndex:5];
            [enc setBuffer:qe_ring[0] offset:0 atIndex:9];
            for (uint32_t t = 0; t < n_ticks; ++t) {
                uint32_t i_next = 3u - i_prev - i_cur;
                [enc setBuffer:h_ring[i_cur] offset:0 atIndex:6];
                [enc setBuffer:h_ring[i_prev] offset:0 atIndex:7];
                [enc setBuffer:h_ring[i_next] offset:0 atIndex:8];
                [enc dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_h, 1, 1)];
                if (t + 1 < n_ticks) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                i_prev = i_cur;
                i_cur = i_next;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                return -2;
            }
            s.ringPrev = i_prev;
            s.ringCur = i_cur;
            if (download_state != 0) {
                memcpy(h_prev_io, [h_ring[i_prev] contents], h_bytes);
                memcpy(h_cur_io, [h_ring[i_cur] contents], h_bytes);
            }
            return 0;
        } else {
            for (uint32_t t = 0; t < n_ticks; ++t) {
                uint32_t i_next = 3u - i_prev - i_cur;

                [enc setComputePipelineState:ctx.psoTraces];
                [enc setBytes:params length:sizeof(PhiGpuParams) atIndex:0];
                [enc setBuffer:q_ring[i_cur] offset:0 atIndex:1];
                [enc setBuffer:q_ring[i_prev] offset:0 atIndex:2];
                [enc setBuffer:q_ring[i_next] offset:0 atIndex:3];
                [enc setBuffer:s.bFlags offset:0 atIndex:4];
                [enc setBuffer:s.bDeg offset:0 atIndex:5];
                [enc setBuffer:s.bPoff offset:0 atIndex:6];
                [enc setBuffer:s.bPairs offset:0 atIndex:7];
                [enc setBuffer:s.bToff offset:0 atIndex:8];
                [enc setBuffer:s.bTris offset:0 atIndex:9];
                [enc setBuffer:h_ring[i_cur] offset:0 atIndex:10];
                [enc setBuffer:qe_ring[i_cur] offset:0 atIndex:11];
                [enc setBuffer:qe_ring[i_prev] offset:0 atIndex:12];
                [enc setBuffer:qe_ring[i_next] offset:0 atIndex:13];
                [enc setBuffer:phi_ring[i_cur] offset:0 atIndex:14];
                [enc setBuffer:phi_ring[i_prev] offset:0 atIndex:15];
                [enc setBuffer:phi_ring[i_next] offset:0 atIndex:16];
                [enc setBuffer:s.bQoff offset:0 atIndex:17];
                [enc setBuffer:s.bQuads offset:0 atIndex:18];
                [enc setBuffer:iso_ring[i_cur] offset:0 atIndex:19];
                [enc setBuffer:iso_ring[i_prev] offset:0 atIndex:20];
                [enc setBuffer:iso_ring[i_next] offset:0 atIndex:21];
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];

                if (np > 0) {
                    [enc setComputePipelineState:ctx.psoHolds];
                    [enc setBytes:params length:sizeof(PhiGpuParams) atIndex:0];
                    [enc setBuffer:q_ring[i_cur] offset:0 atIndex:1];
                    [enc setBuffer:s.bFlags offset:0 atIndex:2];
                    [enc setBuffer:s.bPuv offset:0 atIndex:3];
                    [enc setBuffer:s.bEtoff offset:0 atIndex:4];
                    [enc setBuffer:s.bEtris offset:0 atIndex:5];
                    [enc setBuffer:h_ring[i_cur] offset:0 atIndex:6];
                    [enc setBuffer:h_ring[i_prev] offset:0 atIndex:7];
                    [enc setBuffer:h_ring[i_next] offset:0 atIndex:8];
                    [enc setBuffer:qe_ring[i_cur] offset:0 atIndex:9];
                    [enc dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_h, 1, 1)];
                }

                if (t + 1 < n_ticks) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                i_prev = i_cur;
                i_cur = i_next;
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -2;
        }

        s.ringPrev = i_prev;
        s.ringCur = i_cur;
        if (download_state != 0) {
            if (trace_dyn && q_cur_io && q_prev_io) {
                memcpy(q_prev_io, [q_ring[i_prev] contents], q_bytes);
                memcpy(q_cur_io, [q_ring[i_cur] contents], q_bytes);
            }
            if (use_el && qe_cur_io && qe_prev_io) {
                memcpy(qe_prev_io, [qe_ring[i_prev] contents], q_bytes);
                memcpy(qe_cur_io, [qe_ring[i_cur] contents], q_bytes);
            }
            if (use_coul && phi_cur_io && phi_prev_io) {
                memcpy(phi_prev_io, [phi_ring[i_prev] contents], phi_bytes);
                memcpy(phi_cur_io, [phi_ring[i_cur] contents], phi_bytes);
            }
            if (use_iso && iso_cur_io && iso_prev_io) {
                memcpy(iso_prev_io, [iso_ring[i_prev] contents], phi_bytes);
                memcpy(iso_cur_io, [iso_ring[i_cur] contents], phi_bytes);
            }
            if (use_u1 && np > 0) {
                memcpy(h_prev_io, [h_ring[i_prev] contents], h_bytes);
                memcpy(h_cur_io, [h_ring[i_cur] contents], h_bytes);
            }
        }
    }
    return 0;
}

// Read only a small subset of trace `q` and dense pair `h` entries directly from unified Metal memory.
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
    @autoreleasepool {
        PhiMetalSession *s = (__bridge PhiMetalSession *)handle;
        id<MTLBuffer> q_ring[3] = {s.q0, s.q1, s.q2};
        id<MTLBuffer> h_ring[3] = {s.h0, s.h1, s.h2};
        uint32_t i_prev = s.ringPrev;
        uint32_t i_cur = s.ringCur;

        if (read_q != 0 && n_watch_traces > 0 && trace_ids && q_cur_out && q_prev_out) {
            const int32_t *qc = (const int32_t *)[q_ring[i_cur] contents];
            const int32_t *qp = (const int32_t *)[q_ring[i_prev] contents];
            uint32_t n = s.nTraces;
            for (uint32_t i = 0; i < n_watch_traces; ++i) {
                uint32_t u = trace_ids[i];
                if (u < n) {
                    const int32_t *sc = qc + (size_t)u * 4;
                    const int32_t *sp = qp + (size_t)u * 4;
                    int32_t *dc = q_cur_out + (size_t)i * 4;
                    int32_t *dp = q_prev_out + (size_t)i * 4;
                    dc[0] = sc[0]; dc[1] = sc[1]; dc[2] = sc[2]; dc[3] = sc[3];
                    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = sp[3];
                }
            }
        }
        if (read_h != 0 && s.hasU1 && n_watch_pairs > 0 && pair_ids && h_cur_out && h_prev_out) {
            const int64_t *hc = (const int64_t *)[h_ring[i_cur] contents];
            const int64_t *hp = (const int64_t *)[h_ring[i_prev] contents];
            uint32_t np = s.nPairs;
            for (uint32_t i = 0; i < n_watch_pairs; ++i) {
                uint32_t idx = pair_ids[i];
                if (idx < np) {
                    h_cur_out[i] = hc[idx];
                    h_prev_out[i] = hp[idx];
                }
            }
        }
    }
    return 0;
}
