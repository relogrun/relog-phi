//! Pure integer `S³`, `U(1)`, Hopf spinor, and 4D determinant math.
//!
//! Hard invariant: ZERO floating-point types (`f32`/`f64`) and ZERO spatial coordinates.

/// Discrete `S³` hypersphere radius (`2^16 = 65 536`).
pub const Q_R: i32 = 65_536;
/// Fixed-point denominator for stiffness and damping (`2^12 = 4096`).
pub const Q_SCALE: i32 = 4096;


/// Discrete `U(1)` phase constants in Q16 radians (`1 rad = Q_R = 65 536`).
pub const U1_HALF_PI: i64 = 102_944;
pub const U1_PI: i64 = 205_887;
pub const U1_TWO_PI: i64 = 411_775;

/// Integer rounded division (`a / b`, `b > 0`).
#[inline]
pub fn div_round_i64(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a + b / 2) / b
    } else {
        (a - b / 2) / b
    }
}

/// Integer rounded division (`a / b`, `b > 0`) in `i128` (exact odd symmetry under `-a`).
#[inline]
pub fn div_round_i128(a: i128, b: i128) -> i128 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a + b / 2) / b
    } else {
        (a - b / 2) / b
    }
}

/// Exact integer `(cos(θ), sin(θ))` in Q16 (`±65 536`) with exact symmetry `cos(-θ) == cos(θ)`
/// and `sin(-θ) == -sin(θ)`.
#[inline]
pub fn int_cos_sin_q16(angle_q: i64) -> (i64, i64) {
    if angle_q == 0 {
        return (Q_R as i64, 0);
    }
    let neg = angle_q < 0;
    let a = (angle_q.unsigned_abs() % (U1_TWO_PI as u64)) as i64;
    let quad = a / U1_HALF_PI;
    let rem = a - quad * U1_HALF_PI;
    let eval_octant = |x: i64| -> (i64, i64) {
        let x2 = (x * x) >> 16;
        let x3 = (x2 * x) >> 16;
        let x4 = (x2 * x2) >> 16;
        let x5 = (x4 * x) >> 16;
        let x6 = (x4 * x2) >> 16;
        let c = (Q_R as i64) - x2 / 2 + x4 / 24 - x6 / 720;
        let s = x - x3 / 6 + x5 / 120;
        (c, s)
    };
    let (c0, s0) = if rem <= U1_HALF_PI / 2 {
        eval_octant(rem)
    } else {
        let (cx, sx) = eval_octant(U1_HALF_PI - rem);
        (sx, cx)
    };
    let (c, s) = match quad {
        0 => (c0, s0),
        1 => (-s0, c0),
        2 => (-c0, -s0),
        _ => (s0, -c0),
    };
    if neg { (c, -s) } else { (c, s) }
}

/// Exact integer Hopf fibration `π: S³ → S²` mapping unit spinor `q` (`|q| ≈ Q_R`) to its
/// Bloch spin vector `s = q · i · q⁻¹` (`|s| ≈ Q_R`, zero floats).
#[inline]
pub fn s3_spin_vec(q: [i32; 4]) -> [i64; 3] {
    let (q0, q1, q2, q3) = (q[0] as i128, q[1] as i128, q[2] as i128, q[3] as i128);
    let qr = Q_R as i128;
    let sx = div_round_i128(q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, qr) as i64;
    let sy = div_round_i128(2 * (q1 * q2 + q0 * q3), qr) as i64;
    let sz = div_round_i128(2 * (q1 * q3 - q0 * q2), qr) as i64;
    [sx, sy, sz]
}

/// Exact integer equatorial `S³` spinor whose Hopf Bloch vector points along `sign · (cos θ, sin θ, 0)`
/// (`angle_q` in Q16 radians, `sign ∈ {+1, -1}`).
#[inline]
pub fn s3_equator_spinor(angle_q: i64, sign: i8) -> [i32; 4] {
    let half = angle_q / 2;
    let (c, s) = int_cos_sin_q16(half);
    if sign >= 0 {
        project_s3([c, 0, 0, s], [Q_R, 0, 0, 0])
    } else {
        project_s3([-s, 0, 0, c], [-Q_R, 0, 0, 0])
    }
}

/// Parallel-transport an `S³` state `q` by `U(1)` angle `angle_q` (rotates charged `(q1, q2)` doublet,
/// leaves neutral `(q0, q3)` invariant).
#[inline]
pub fn u1_transport(q: [i32; 4], angle_q: i64) -> [i32; 4] {
    if angle_q == 0 {
        return q;
    }
    let (c, s) = int_cos_sin_q16(angle_q);
    let qr = Q_R as i64;
    let q1 = div_round_i64(q[1] as i64 * c - q[2] as i64 * s, qr)
        .clamp(-qr, qr) as i32;
    let q2 = div_round_i64(q[1] as i64 * s + q[2] as i64 * c, qr)
        .clamp(-qr, qr) as i32;
    [q[0], q1, q2, q[3]]
}

/// Exact bit-identical rounded division by `Q_R = 2^16 = 65 536`.
#[inline]
pub fn div_round_q16(a: i64) -> i64 {
    if a >= 0 {
        (a + 32_768) >> 16
    } else {
        -((-a + 32_768) >> 16)
    }
}

/// Exact bit-identical rounded division by `Q_SCALE = 2^12 = 4096`.
#[inline]
pub fn div_round_q12(a: i64) -> i64 {
    if a >= 0 {
        (a + 2048) >> 12
    } else {
        -((-a + 2048) >> 12)
    }
}

/// Exact integer square root `floor(sqrt(n))` for `u128` (fast native `u64::isqrt` path when `n <= u64::MAX`).
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n <= u64::MAX as u128 {
        (n as u64).isqrt() as u128
    } else {
        n.isqrt()
    }
}

/// Exact integer Hamilton product `a * b` on discrete `S³` (projected to `|q| ≈ Q_R`).
#[inline]
pub fn q_mul_s3(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    let (a0, a1, a2, a3) = (a[0] as i128, a[1] as i128, a[2] as i128, a[3] as i128);
    let (b0, b1, b2, b3) = (b[0] as i128, b[1] as i128, b[2] as i128, b[3] as i128);
    let qr = Q_R as i128;
    let raw = [
        ((a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3) / qr) as i64,
        ((a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2) / qr) as i64,
        ((a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1) / qr) as i64,
        ((a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0) / qr) as i64,
    ];
    project_s3(raw, a)
}

/// Integer projection of a 4-vector onto the discrete `S³` sphere (`|q| ≈ Q_R`).
#[inline]
pub fn project_s3(raw: [i64; 4], fallback: [i32; 4]) -> [i32; 4] {
    let n2 = (raw[0] as i128).pow(2)
        + (raw[1] as i128).pow(2)
        + (raw[2] as i128).pow(2)
        + (raw[3] as i128).pow(2);
    if n2 == 0 {
        return fallback;
    }
    let r = isqrt_u128(n2 as u128) as i128;
    if r == 0 {
        return fallback;
    }
    let qr = Q_R as i128;
    let mut out = [0i32; 4];
    for c in 0..4 {
        let num = raw[c] as i128 * qr;
        let v = if num >= 0 {
            (num + r / 2) / r
        } else {
            (num - r / 2) / r
        };
        out[c] = v.clamp(-Q_R as i128, Q_R as i128) as i32;
    }
    out
}

/// Project a 4-vector tangent to `S³` at `q` (`v · q ≈ 0`), clamped within `Q_R / 2`.
#[inline]
pub fn project_tangent(v: [i64; 4], q: [i32; 4]) -> [i32; 4] {
    let q0 = q[0] as i128;
    let q1 = q[1] as i128;
    let q2 = q[2] as i128;
    let q3 = q[3] as i128;
    let q2_norm = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    if q2_norm == 0 {
        return [0; 4];
    }
    let dot = (v[0] as i128) * q0 + (v[1] as i128) * q1 + (v[2] as i128) * q2 + (v[3] as i128) * q3;
    let lim = (Q_R / 2) as i128;
    [
        ((v[0] as i128) - div_round_i128(dot * q0, q2_norm)).clamp(-lim, lim) as i32,
        ((v[1] as i128) - div_round_i128(dot * q1, q2_norm)).clamp(-lim, lim) as i32,
        ((v[2] as i128) - div_round_i128(dot * q2, q2_norm)).clamp(-lim, lim) as i32,
        ((v[3] as i128) - div_round_i128(dot * q3, q2_norm)).clamp(-lim, lim) as i32,
    ]
}

/// Integer sine `sin(2π * tick / period)` scaled by `amp` (5th-order Taylor in Q16).
#[inline]
pub fn int_sin_q(tick: usize, period: usize, amp: i32) -> i32 {
    if period == 0 || amp == 0 {
        return 0;
    }
    const PI_16: i64 = 205_887;
    const HALF_PI_16: i64 = 102_944;
    let t = (tick % period) as i64;
    let p = period as i64;
    let mut x = (2 * PI_16 * t) / p;
    if x > PI_16 {
        x -= 2 * PI_16;
    }
    if x > HALF_PI_16 {
        x = PI_16 - x;
    } else if x < -HALF_PI_16 {
        x = -PI_16 - x;
    }
    let x2 = (x * x) >> 16;
    let x3 = (x2 * x) >> 16;
    let x5 = (x3 * x2) >> 16;
    let s16 = x - x3 / 6 + x5 / 120;
    ((s16 * amp as i64) >> 16) as i32
}

/// Exact 4x4 integer determinant (`i128` intermediate to prevent overflow on `Q_R = 65 536`).
#[inline]
pub fn det4_i128(a: [i64; 4], b: [i64; 4], c: [i64; 4], d: [i64; 4]) -> i128 {
    let d3 = |x: [i64; 3], y: [i64; 3], z: [i64; 3]| -> i128 {
        let (x0, x1, x2) = (x[0] as i128, x[1] as i128, x[2] as i128);
        let (y0, y1, y2) = (y[0] as i128, y[1] as i128, y[2] as i128);
        let (z0, z1, z2) = (z[0] as i128, z[1] as i128, z[2] as i128);
        x0 * (y1 * z2 - y2 * z1) - x1 * (y0 * z2 - y2 * z0) + x2 * (y0 * z1 - y1 * z0)
    };
    let c0 = d3([b[1], b[2], b[3]], [c[1], c[2], c[3]], [d[1], d[2], d[3]]);
    let c1 = d3([b[0], b[2], b[3]], [c[0], c[2], c[3]], [d[0], d[2], d[3]]);
    let c2 = d3([b[0], b[1], b[3]], [c[0], c[1], c[3]], [d[0], d[1], d[3]]);
    let c3 = d3([b[0], b[1], b[2]], [c[0], c[1], c[2]], [d[0], d[1], d[2]]);
    (a[0] as i128) * c0 - (a[1] as i128) * c1 + (a[2] as i128) * c2 - (a[3] as i128) * c3
}

/// Exact 4D cofactor vector `cof3(x, y, z)` such that `w · cof3(x, y, z) == det4_i128(w, x, y, z)`.
#[inline]
pub fn cof3_i128(x: [i64; 4], y: [i64; 4], z: [i64; 4]) -> [i128; 4] {
    let d3 = |a: [i64; 3], b: [i64; 3], c: [i64; 3]| -> i128 {
        let (a0, a1, a2) = (a[0] as i128, a[1] as i128, a[2] as i128);
        let (b0, b1, b2) = (b[0] as i128, b[1] as i128, b[2] as i128);
        let (c0, c1, c2) = (c[0] as i128, c[1] as i128, c[2] as i128);
        a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)
    };
    [
        d3([x[1], x[2], x[3]], [y[1], y[2], y[3]], [z[1], z[2], z[3]]),
        -d3([x[0], x[2], x[3]], [y[0], y[2], y[3]], [z[0], z[2], z[3]]),
        d3([x[0], x[1], x[3]], [y[0], y[1], y[3]], [z[0], z[1], z[3]]),
        -d3([x[0], x[1], x[2]], [y[0], y[1], y[2]], [z[0], z[1], z[2]]),
    ]
}
