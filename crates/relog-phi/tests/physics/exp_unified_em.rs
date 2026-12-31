//! Unified covariant electromagnetic 4-potential `(φ, A_e)` (`AXIS_EM`) tests:
//!
//! 1. Exact `relog-dc` axioms + `0`-bit kinematic Faraday (`ΔB = -curl E`), `div B = 0`,
//!    and dynamical harmonic-gauge invariance across live `step_regime` evolution.
//! 2. Unified wave speed `c` for scalar `φ`, transverse `A_e` (`B ≠ 0`, with strictly positive
//!    outward gauge-invariant Poynting flux `(E × B) · r̂ > 0`), and longitudinal `A_e` (`div A ≠ 0`)
//!    under a single `em_c2_q` (0-bit Hodge orthogonality).
//! 3. Biot–Savart magnetic field `B` from a moving charged soliton (`p⁺`, `-v`, `e⁻`, `n⁰`).
//! 4. Unified Lorentz force in external test fields (`em_c2_q = 0, coul_g_q = 0`): uniform
//!    inductive `E_x = -∂_t A_x` (`φ = 0`), static magnetic `B_z` (`E = 0`), right-hand-rule
//!    signs, and pure-gauge `A = dχ` (`B = 0, E = 0`) control.
//! 5. Transverse magnetic dipole radiation (`r >= 6`) and outward inductive Poynting flux
//!    `((-∂_t A) × B) · r̂ > 0` from an accelerating `p⁺ + e⁻` pair vs a non-accelerating dipole
//!    control (`coul_g_q = 512, coul_f_q = 0`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use relog_dc::{Fabric, HoldKind, MarkId, RegimeSpec, check_algebra_axioms};
use relog_phi::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_V4, FieldConfig,
    PhiAlgebra, PhiState, Q_R, project_s3,
};
use relog_phi::core::gpu::{GpuBatch, step_regime_accelerated};
use relog_phi::core::model::ModelPreset;
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_04_solitons::closed_s3_tangent_coords;

type S3CacheEntry = (PhiSpace, Vec<[f64; 3]>);
type S3CacheMap = HashMap<(u32, usize), S3CacheEntry>;

fn build_s3_space(seed: u32, target_nodes: usize) -> S3CacheEntry {
    static CACHE: OnceLock<Mutex<S3CacheMap>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(&(seed, target_nodes)).cloned() {
        return hit;
    }
    let mut space = PhiSpace::new(GraphConfig::closed_s3(), seed);
    space.unfold_s3_to(target_nodes, 200);
    let coords = closed_s3_tangent_coords(&space, [1.0, 0.0, 0.0, 0.0]);
    let entry = (space, coords);
    cache
        .lock()
        .unwrap()
        .insert((seed, target_nodes), entry.clone());
    entry
}

fn bfs_distances(space: &PhiSpace, src: MarkId) -> Vec<u32> {
    let adj = space.build_adj();
    let mut dist = vec![u32::MAX; adj.len()];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let d = dist[u] + 1;
        for &v in &adj[u] {
            if dist[v] == u32::MAX {
                dist[v] = d;
                q.push_back(v);
            }
        }
    }
    dist
}

fn nuclei_field_config() -> FieldConfig {
    ModelPreset::NucleiV4.params().baryon.to_field_config()
}

fn collect_active_edges(fabric: &Fabric<PhiState>) -> Vec<(usize, MarkId, MarkId)> {
    fabric
        .holds
        .iter()
        .filter(|h| h.active && h.kind == HoldKind::Link && h.members.len() == 2)
        .map(|h| (h.id, h.members[0], h.members[1]))
        .collect()
}

fn collect_active_tris(
    fabric: &Fabric<PhiState>,
) -> Vec<(usize, [(usize, i64); 3])> {
    let mut out = Vec::new();
    for h in &fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 3 {
            let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
            let Some((hab, sab)) = fabric.find_oriented_pair_hold(a, b) else {
                continue;
            };
            let Some((hbc, sbc)) = fabric.find_oriented_pair_hold(b, c) else {
                continue;
            };
            let Some((hca, sca)) = fabric.find_oriented_pair_hold(c, a) else {
                continue;
            };
            out.push((h.id, [(hab, sab), (hbc, sbc), (hca, sca)]));
        }
    }
    out
}

fn collect_active_quads(
    fabric: &Fabric<PhiState>,
) -> Vec<[MarkId; 4]> {
    fabric
        .holds
        .iter()
        .filter(|h| h.active && h.kind == HoldKind::Link && h.members.len() == 4)
        .map(|h| [h.members[0], h.members[1], h.members[2], h.members[3]])
        .collect()
}

/// Unified gauge-invariant electric field on oriented 2-ary hold `e = (u -> v)`:
/// `E_e = -(A_e(cur) - A_e(prev)) - (φ_v(cur) - φ_u(cur))`.
#[inline]
fn unified_e_on_edge(fabric: &Fabric<PhiState>, eid: usize, u: MarkId, v: MarkId) -> i64 {
    let h = &fabric.holds[eid];
    let da = h.val - h.prev_val;
    let dphi = fabric.marks[v].state.phi as i64 - fabric.marks[u].state.phi as i64;
    -da - dphi
}

/// Unified gauge-invariant magnetic flux on oriented 3-ary hold `(a, b, c)`:
/// `B_t = s_ab A_ab + s_bc A_bc + s_ca A_ca`.
#[inline]
fn unified_b_on_tri(fabric: &Fabric<PhiState>, tri_edges: [(usize, i64); 3]) -> i64 {
    let mut b = 0i64;
    for &(eid, sgn) in &tri_edges {
        b += sgn * fabric.holds[eid].val;
    }
    b
}

#[inline]
fn unified_b_prev_on_tri(fabric: &Fabric<PhiState>, tri_edges: [(usize, i64); 3]) -> i64 {
    let mut b = 0i64;
    for &(eid, sgn) in &tri_edges {
        b += sgn * fabric.holds[eid].prev_val;
    }
    b
}

fn solve_3x3(m: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-12 {
        return None;
    }
    let det_col = |c: usize| -> f64 {
        let mut a = m;
        a[0][c] = rhs[0];
        a[1][c] = rhs[1];
        a[2][c] = rhs[2];
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    Some([det_col(0) / det, det_col(1) / det, det_col(2) / det])
}

struct ShellVertex {
    r_hat: [f64; 3],
    inc_edges: Vec<(usize, MarkId, MarkId, [f64; 3], f64)>,
    m_e: [[f64; 3]; 3],
    inc_tris: Vec<(usize, [f64; 3])>,
    m_b: [[f64; 3]; 3],
}

/// Read-only tangent-space least-squares Poynting probe on BFS shell `r ∈ [r_min, r_max]`
/// (strictly external measurement, never read by the engine).
struct ShellPoyntingProbe {
    verts: Vec<ShellVertex>,
}

impl ShellPoyntingProbe {
    fn build(
        space: &PhiSpace,
        coords: &[[f64; 3]],
        dist: &[u32],
        edges: &[(usize, MarkId, MarkId)],
        tris: &[(usize, [(usize, i64); 3])],
        r_min: u32,
        r_max: u32,
    ) -> Self {
        let mut shell_idx_of = vec![usize::MAX; coords.len()];
        let mut verts: Vec<ShellVertex> = Vec::new();
        for (u, &p) in coords.iter().enumerate() {
            if space.is_trace(u) && dist[u] >= r_min && dist[u] <= r_max {
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                if r > 1e-9 {
                    shell_idx_of[u] = verts.len();
                    verts.push(ShellVertex {
                        r_hat: [p[0] / r, p[1] / r, p[2] / r],
                        inc_edges: Vec::new(),
                        m_e: [[0.0; 3]; 3],
                        inc_tris: Vec::new(),
                        m_b: [[0.0; 3]; 3],
                    });
                }
            }
        }
        for &(eid, a, b) in edges {
            for &(u, v, sgn) in &[(a, b, 1.0f64), (b, a, -1.0f64)] {
                let si = shell_idx_of[u];
                if si != usize::MAX {
                    let dr = [
                        coords[v][0] - coords[u][0],
                        coords[v][1] - coords[u][1],
                        coords[v][2] - coords[u][2],
                    ];
                    let sv = &mut verts[si];
                    sv.inc_edges.push((eid, a, b, dr, sgn));
                    for i in 0..3 {
                        for j in 0..3 {
                            sv.m_e[i][j] += dr[i] * dr[j];
                        }
                    }
                }
            }
        }
        for (ti, &(tid, _)) in tris.iter().enumerate() {
            let m = &space.fabric.holds[tid].members;
            let (pa, pb, pc) = (coords[m[0]], coords[m[1]], coords[m[2]]);
            let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let ds = [
                0.5 * (u[1] * v[2] - u[2] * v[1]),
                0.5 * (u[2] * v[0] - u[0] * v[2]),
                0.5 * (u[0] * v[1] - u[1] * v[0]),
            ];
            for &mv in m {
                let si = shell_idx_of[mv];
                if si != usize::MAX {
                    let sv = &mut verts[si];
                    sv.inc_tris.push((ti, ds));
                    for i in 0..3 {
                        for j in 0..3 {
                            sv.m_b[i][j] += ds[i] * ds[j];
                        }
                    }
                }
            }
        }
        Self { verts }
    }

    /// Returns `(s_full, s_ind)` at midpoint `t - 1/2`:
    /// - `s_full = ∑ ((E_mid × B_mid) · r̂)` with `E_mid = -∂_t A - ∇φ_mid`
    /// - `s_ind  = ∑ (((-∂_t A) × B_mid) · r̂)` (inductive/radiative part)
    fn measure(&self, fabric: &Fabric<PhiState>, tris: &[(usize, [(usize, i64); 3])]) -> (f64, f64) {
        let mut s_full = 0.0f64;
        let mut s_ind = 0.0f64;
        for sv in &self.verts {
            let mut rhs_e = [0.0f64; 3];
            let mut rhs_e_ind = [0.0f64; 3];
            for &(eid, a, b, dr, sgn) in &sv.inc_edges {
                let h = &fabric.holds[eid];
                let da = (h.val - h.prev_val) as f64;
                let dphi_cur =
                    (fabric.marks[b].state.phi as i64 - fabric.marks[a].state.phi as i64) as f64;
                let dphi_prev =
                    (fabric.marks[b].prev.phi as i64 - fabric.marks[a].prev.phi as i64) as f64;
                let e_ind = sgn * (-da);
                let e_mid = sgn * (-da - 0.5 * (dphi_cur + dphi_prev));
                for i in 0..3 {
                    rhs_e[i] += e_mid * dr[i];
                    rhs_e_ind[i] += e_ind * dr[i];
                }
            }
            let mut rhs_b = [0.0f64; 3];
            for &(ti, ds) in &sv.inc_tris {
                let te = tris[ti].1;
                let b_mid = 0.5
                    * (unified_b_on_tri(fabric, te) + unified_b_prev_on_tri(fabric, te)) as f64;
                for i in 0..3 {
                    rhs_b[i] += b_mid * ds[i];
                }
            }
            if let (Some(ev), Some(ev_ind), Some(bv)) = (
                solve_3x3(sv.m_e, rhs_e),
                solve_3x3(sv.m_e, rhs_e_ind),
                solve_3x3(sv.m_b, rhs_b),
            ) {
                let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
                    [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ]
                };
                let p_full = cross(ev, bv);
                let p_ind = cross(ev_ind, bv);
                s_full +=
                    p_full[0] * sv.r_hat[0] + p_full[1] * sv.r_hat[1] + p_full[2] * sv.r_hat[2];
                s_ind += p_ind[0] * sv.r_hat[0] + p_ind[1] * sv.r_hat[1] + p_ind[2] * sv.r_hat[2];
            }
        }
        (s_full, s_ind)
    }
}

/// Seed a `B = +1` (or `L = +1` on `qe`) hedgehog Skyrmion at center `c0` with optional
/// initial translational velocity `vel` (`prev` shifted by `-vel`).
fn seed_moving_skyrmion(
    space: &mut PhiSpace,
    coords: &[[f64; 3]],
    center: [f64; 3],
    vel: [f64; 3],
    radius: f64,
    on_electron: bool,
    iso_val: i32,
) {
    let eval_q = |p: [f64; 3], ctr: [f64; 3]| -> [i32; 4] {
        let dx = p[0] - ctr[0];
        let dy = p[1] - ctr[1];
        let dz = p[2] - ctr[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let f = std::f64::consts::PI * (-r / radius).exp();
        let c = f.cos();
        let s = f.sin();
        let raw = if r < 1e-12 {
            [(c * Q_R as f64).round() as i64, 0, 0, 0]
        } else {
            // Standard positive `det4` orientation (`B = +1`).
            let k = (s / r) * (Q_R as f64);
            [
                (c * Q_R as f64).round() as i64,
                (k * dx).round() as i64,
                (k * dy).round() as i64,
                (k * dz).round() as i64,
            ]
        };
        project_s3(raw, [Q_R, 0, 0, 0])
    };
    let prev_center = [center[0] - vel[0], center[1] - vel[1], center[2] - vel[2]];
    for (u, &p) in coords.iter().enumerate() {
        let qc = eval_q(p, center);
        let qp = eval_q(p, prev_center);
        if on_electron {
            space.fabric.marks[u].state.qe = qc;
            space.fabric.marks[u].prev.qe = qp;
        } else {
            space.fabric.marks[u].state.q = qc;
            space.fabric.marks[u].prev.q = qp;
            space.fabric.marks[u].state.iso = iso_val;
            space.fabric.marks[u].prev.iso = iso_val;
        }
    }
}

fn core_centroid(fabric: &Fabric<PhiState>, coords: &[[f64; 3]], on_electron: bool) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut wtot = 0.0f64;
    for (u, &p) in coords.iter().enumerate() {
        let q0 = if on_electron {
            fabric.marks[u].state.qe[0]
        } else {
            fabric.marks[u].state.q[0]
        };
        let w = ((Q_R - q0).max(0) as f64) / (Q_R as f64);
        let w2 = w * w;
        if w2 > 1e-6 {
            sum[0] += w2 * p[0];
            sum[1] += w2 * p[1];
            sum[2] += w2 * p[2];
            wtot += w2;
        }
    }
    if wtot > 0.0 {
        [sum[0] / wtot, sum[1] / wtot, sum[2] / wtot]
    } else {
        [0.0; 3]
    }
}

#[test]
fn unified_em_axioms_gauge_invariance_faraday_and_div_b_zero() {
    // 1. Verify all `relog-dc` axioms (including `hold_step` div_diff oddness and
    //    `quad_hold_feedback` rest/even/odd permutation symmetries) on `AXIS_EM`.
    let mut alg = PhiAlgebra::from_config(nuclei_field_config());
    alg.em_c2_q = 128;
    alg.em_damp_q = 32;
    alg.coul_g_q = 128;
    alg.coul_f_q = 512;
    alg.e_stiffness_q = 32;
    alg.e_skyrme_q = 3600;
    alg.iso_k_q = 28;
    alg.iso_well_q = 800;

    let samples = [
        PhiState::rest(),
        PhiState {
            q: project_s3([50_000, 30_000, -25_000, 15_000], [Q_R, 0, 0, 0]),
            qe: project_s3([45_000, -35_000, 20_000, -20_000], [Q_R, 0, 0, 0]),
            phi: 1_234,
            iso: 40_000,
            ..PhiState::rest()
        },
        PhiState {
            q: project_s3([-20_000, 40_000, 35_000, -30_000], [Q_R, 0, 0, 0]),
            qe: project_s3([10_000, 50_000, -30_000, 25_000], [Q_R, 0, 0, 0]),
            phi: -2_345,
            iso: -30_000,
            ..PhiState::rest()
        },
        PhiState {
            q: project_s3([15_000, -45_000, 20_000, 40_000], [Q_R, 0, 0, 0]),
            qe: project_s3([-30_000, 15_000, 45_000, -35_000], [Q_R, 0, 0, 0]),
            phi: 567,
            iso: 15_000,
            ..PhiState::rest()
        },
    ];
    for axes in [
        vec![AXIS_EM],
        vec![AXIS_E2, AXIS_E4, AXIS_EM],
        vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM],
        vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_ISOSPIN],
    ] {
        check_algebra_axioms(&alg, &samples, &axes)
            .unwrap_or_else(|e| panic!("AXIS_EM axiom failure for {axes:?}: {e}"));
    }

    // 2. On 3 independent amorphous closed `S³` fabrics:
    //    - verify exact `0`-bit gauge invariance of `(E, B)` under arbitrary integer `χ(u, t)`
    //    - verify exact `0`-bit Faraday's law `ΔB + curl E == 0` on every triangle for 40 ticks
    //    - verify exact `0`-bit `div B == 0` on every tetrahedron for 40 ticks
    for seed in [7u32, 42, 137] {
        let (mut space, _coords) = build_s3_space(seed, 4_000);
        let n = space.fabric.marks.len();
        let active_traces: Vec<MarkId> = (0..n).filter(|&u| space.is_trace(u)).collect();
        let edges = collect_active_edges(&space.fabric);
        let tris = collect_active_tris(&space.fabric);
        let quads = collect_active_quads(&space.fabric);

        // Seed nontrivial mixed `(φ, A_e)` fields.
        let mut rng = (seed as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next_r = || -> i64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 33) as i64 % 2001) - 1000
        };
        for &u in &active_traces {
            space.fabric.marks[u].state.phi = next_r() as i32;
            space.fabric.marks[u].prev.phi = next_r() as i32;
        }
        for &(eid, _, _) in &edges {
            space.fabric.holds[eid].val = next_r();
            space.fabric.holds[eid].prev_val = next_r();
        }

        // Snapshot `(E, B)` before gauge transform.
        let e_before: Vec<i64> = edges
            .iter()
            .map(|&(eid, u, v)| unified_e_on_edge(&space.fabric, eid, u, v))
            .collect();
        let b_before: Vec<i64> = tris
            .iter()
            .map(|&(_, te)| unified_b_on_tri(&space.fabric, te))
            .collect();

        // Apply arbitrary integer gauge shift `χ_cur`, `χ_prev`:
        // `φ_u(cur) -> φ_u(cur) - (χ_cur[u] - χ_prev[u])`
        // `A_{u->v}(cur) -> A_{u->v}(cur) + (χ_cur[v] - χ_cur[u])`
        // `A_{u->v}(prev) -> A_{u->v}(prev) + (χ_prev[v] - χ_prev[u])`
        let chi_cur: Vec<i64> = (0..n).map(|_| next_r() * 7).collect();
        let chi_prev: Vec<i64> = (0..n).map(|_| next_r() * 7).collect();
        for &u in &active_traces {
            space.fabric.marks[u].state.phi -= (chi_cur[u] - chi_prev[u]) as i32;
        }
        for &(eid, u, v) in &edges {
            space.fabric.holds[eid].val += chi_cur[v] - chi_cur[u];
            space.fabric.holds[eid].prev_val += chi_prev[v] - chi_prev[u];
        }

        let mut max_gauge_e_err = 0i64;
        for (i, &(eid, u, v)) in edges.iter().enumerate() {
            let err = (unified_e_on_edge(&space.fabric, eid, u, v) - e_before[i]).abs();
            max_gauge_e_err = max_gauge_e_err.max(err);
        }
        let mut max_gauge_b_err = 0i64;
        for (i, &(_, te)) in tris.iter().enumerate() {
            let err = (unified_b_on_tri(&space.fabric, te) - b_before[i]).abs();
            max_gauge_b_err = max_gauge_b_err.max(err);
        }
        assert_eq!(max_gauge_e_err, 0, "seed={seed}: E must be 0-bit gauge invariant");
        assert_eq!(max_gauge_b_err, 0, "seed={seed}: B must be 0-bit gauge invariant");

        // Dynamical harmonic-gauge invariance across 20 ticks of live `step_regime` evolution:
        // shifting `φ -> φ + C` (constant) and `A -> A` preserves `(E, B)` to `0` bits dynamically
        // when `coul_m2_q == 0, coul_damp_q == 0`.
        let mut space_dyn_a = space.clone();
        let mut space_dyn_b = space.clone();
        for &u in &active_traces {
            space_dyn_b.fabric.marks[u].state.phi += 50_000;
            space_dyn_b.fabric.marks[u].prev.phi += 50_000;
        }
        let reg_a = space_dyn_a.fabric.add_regime(
            RegimeSpec {
                active_axes: vec![AXIS_EM],
                ..RegimeSpec::default()
            },
            PhiState::rest(),
        );
        space_dyn_a.fabric.add_hold_with_kind(
            HoldKind::Scope,
            std::iter::once(reg_a).chain(active_traces.iter().copied()).collect(),
        );
        let reg_b = space_dyn_b.fabric.add_regime(
            RegimeSpec {
                active_axes: vec![AXIS_EM],
                ..RegimeSpec::default()
            },
            PhiState::rest(),
        );
        space_dyn_b.fabric.add_hold_with_kind(
            HoldKind::Scope,
            std::iter::once(reg_b).chain(active_traces.iter().copied()).collect(),
        );
        let mut alg_dyn = PhiAlgebra::from_config(nuclei_field_config());
        alg_dyn.em_c2_q = 128;
        alg_dyn.em_damp_q = 0;
        step_regime_accelerated(&mut space_dyn_a.fabric, reg_a, &alg_dyn, 20);
        step_regime_accelerated(&mut space_dyn_b.fabric, reg_b, &alg_dyn, 20);
        let mut max_dyn_e_err = 0i64;
        let mut max_dyn_b_err = 0i64;
        for &(eid, u, v) in &edges {
            let ea = unified_e_on_edge(&space_dyn_a.fabric, eid, u, v);
            let eb = unified_e_on_edge(&space_dyn_b.fabric, eid, u, v);
            max_dyn_e_err = max_dyn_e_err.max((ea - eb).abs());
        }
        for &(_, te) in &tris {
            let ba = unified_b_on_tri(&space_dyn_a.fabric, te);
            let bb = unified_b_on_tri(&space_dyn_b.fabric, te);
            max_dyn_b_err = max_dyn_b_err.max((ba - bb).abs());
        }
        assert_eq!(max_dyn_e_err, 0, "seed={seed}: dynamical E must stay 0-bit invariant under φ -> φ + C");
        assert_eq!(max_dyn_b_err, 0, "seed={seed}: dynamical B must stay 0-bit invariant under φ -> φ + C");

        // Evolve 40 ticks under `AXIS_EM` and check kinematic Bianchi/Faraday (`ΔB + curl E == 0`,
        // `div B == 0`, exact `d² = 0` identities on the discrete cochain complex).
        let regime = space.fabric.add_regime(
            RegimeSpec {
                active_axes: vec![AXIS_EM],
                ..RegimeSpec::default()
            },
            PhiState::rest(),
        );
        space.fabric.add_hold_with_kind(
            HoldKind::Scope,
            std::iter::once(regime).chain(active_traces.iter().copied()).collect(),
        );
        let mut alg_em = PhiAlgebra::from_config(nuclei_field_config());
        alg_em.em_c2_q = 128;
        alg_em.em_damp_q = 0;

        let mut max_faraday_err = 0i64;
        let mut max_div_b_err = 0i64;
        let mut max_b_seen = 0i64;
        let mut batch = GpuBatch::new();
        for _ in 0..40 {
            batch.step_n(&mut space.fabric, regime, &alg_em, 1);
            for &(_, te) in &tris {
                let db = unified_b_on_tri(&space.fabric, te)
                    - unified_b_prev_on_tri(&space.fabric, te);
                let mut curl_e = 0i64;
                for &(eid, sgn) in &te {
                    let h = &space.fabric.holds[eid];
                    let (u, v) = (h.members[0], h.members[1]);
                    curl_e += sgn * unified_e_on_edge(&space.fabric, eid, u, v);
                }
                max_faraday_err = max_faraday_err.max((db + curl_e).abs());
                max_b_seen = max_b_seen.max(unified_b_on_tri(&space.fabric, te).abs());
            }
            // Check exact `div B = d₂ B = 0` on every tetrahedron `[a, b, c, d]`:
            // `∂(a,b,c,d) = +(b,c,d) - (a,c,d) + (a,b,d) - (a,b,c)`.
            for &[a, b, c, d] in &quads {
                let face_b = |x: MarkId, y: MarkId, z: MarkId| -> Option<i64> {
                    let (h1, s1) = space.fabric.find_oriented_pair_hold(x, y)?;
                    let (h2, s2) = space.fabric.find_oriented_pair_hold(y, z)?;
                    let (h3, s3) = space.fabric.find_oriented_pair_hold(z, x)?;
                    Some(
                        s1 * space.fabric.holds[h1].val
                            + s2 * space.fabric.holds[h2].val
                            + s3 * space.fabric.holds[h3].val,
                    )
                };
                if let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
                    face_b(b, c, d),
                    face_b(a, c, d),
                    face_b(a, b, d),
                    face_b(a, b, c),
                ) {
                    max_div_b_err = max_div_b_err.max((b0 - b1 + b2 - b3).abs());
                }
            }
        }
        println!(
            "[unified-em-1 seed={seed}] gauge_E_err={max_gauge_e_err} gauge_B_err={max_gauge_b_err} faraday_err={max_faraday_err} divB_err={max_div_b_err} max|B|={max_b_seen}"
        );
        assert!(max_b_seen > 100, "seed={seed}: field must stay active");
        assert_eq!(max_faraday_err, 0, "seed={seed}: Faraday ΔB + curl E must be 0 bits");
        assert_eq!(max_div_b_err, 0, "seed={seed}: div B must be 0 bits on every tetrahedron");
    }
}

#[test]
fn unified_em_shared_wave_speed_for_phi_transverse_and_longitudinal_a() {
    for seed in [7u32, 42, 137] {
        let (base_space, coords) = build_s3_space(seed, 10_000);
        let n = base_space.fabric.marks.len();
        let active_traces: Vec<MarkId> = (0..n).filter(|&u| base_space.is_trace(u)).collect();
        // Pick trace closest to tangent origin `(0, 0, 0)` for BFS shells.
        let src = *active_traces
            .iter()
            .min_by(|&&a, &&b| {
                let da = coords[a][0].powi(2) + coords[a][1].powi(2) + coords[a][2].powi(2);
                let db = coords[b][0].powi(2) + coords[b][1].powi(2) + coords[b][2].powi(2);
                da.total_cmp(&db)
            })
            .unwrap();
        let dist = bfs_distances(&base_space, src);
        let edges = collect_active_edges(&base_space.fabric);
        let tris = collect_active_tris(&base_space.fabric);

        // Measure shell-to-shell leading wavefront transit time `Δt = t(r_hi) - t(r_lo)` across
        // interior shells `r_lo = 4 -> r_hi = 7` (eliminating initial source-radius offsets between
        // scalar `φ`, gradient `d₀ φ`, and curl `δ₂ B`), plus exact `0`-bit Hodge orthogonality.
        let ticks = 55usize;
        let r_lo = 4usize;
        let r_hi = 7usize;
        let env_u = |u: MarkId| -> i64 {
            let r2 = coords[u][0].powi(2) + coords[u][1].powi(2) + coords[u][2].powi(2);
            if r2 > 6.25 {
                0
            } else {
                (100_000.0 * (-r2 / 2.5).exp()).round() as i64
            }
        };

        let arrival_tick = |series: &[f64]| -> f64 {
            let peak = series.iter().copied().fold(0.0f64, f64::max);
            if peak <= 0.0 {
                return series.len() as f64;
            }
            let th = 0.15 * peak;
            if let Some(i) = series.iter().position(|&v| v >= th) {
                let prev = if i > 0 { series[i - 1] } else { 0.0 };
                let cur = series[i];
                let frac = if cur > prev { (th - prev) / (cur - prev) } else { 0.0 };
                (i as f64) + frac
            } else {
                series.len() as f64
            }
        };

        let measure_phi_speed = |c2: i32| -> (f64, f64) {
            let mut s = base_space.clone();
            let mut a = PhiAlgebra::from_config(nuclei_field_config());
            a.em_c2_q = c2;
            a.em_damp_q = 0;
            for &u in &active_traces {
                let v0 = env_u(u) as i32;
                s.fabric.marks[u].state.phi = v0;
                s.fabric.marks[u].prev.phi = v0;
            }
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_EM],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(active_traces.iter().copied()).collect(),
            );
            let mut s_lo = Vec::with_capacity(ticks);
            let mut s_hi = Vec::with_capacity(ticks);
            let mut batch = GpuBatch::new();
            for _ in 1..=ticks {
                batch.step_n(&mut s.fabric, reg, &a, 1);
                let (mut e_lo, mut e_hi) = (0.0f64, 0.0f64);
                for &u in &active_traces {
                    let du = dist[u] as usize;
                    if du == r_lo {
                        e_lo += (s.fabric.marks[u].state.phi as f64).powi(2);
                    } else if du == r_hi {
                        e_hi += (s.fabric.marks[u].state.phi as f64).powi(2);
                    }
                }
                s_lo.push(e_lo);
                s_hi.push(e_hi);
            }
            let dt = (arrival_tick(&s_hi) - arrival_tick(&s_lo)).max(0.5);
            ((r_hi - r_lo) as f64 / dt, dt)
        };

        let measure_long_speed = |c2: i32| -> (f64, f64, i64) {
            let mut s = base_space.clone();
            let mut a = PhiAlgebra::from_config(nuclei_field_config());
            a.em_c2_q = c2;
            a.em_damp_q = 0;
            for &(eid, u, v) in &edges {
                let a0 = env_u(v) - env_u(u);
                s.fabric.holds[eid].val = a0;
                s.fabric.holds[eid].prev_val = a0;
            }
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_EM],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(active_traces.iter().copied()).collect(),
            );
            let mut s_lo = Vec::with_capacity(ticks);
            let mut s_hi = Vec::with_capacity(ticks);
            let mut max_b = 0i64;
            let mut batch = GpuBatch::new();
            for t in 1..=ticks {
                batch.step_n(&mut s.fabric, reg, &a, 1);
                let mut div_a = vec![0i64; n];
                for &(eid, u, v) in &edges {
                    let av = s.fabric.holds[eid].val;
                    div_a[u] += av;
                    div_a[v] -= av;
                }
                let (mut e_lo, mut e_hi) = (0.0f64, 0.0f64);
                for &u in &active_traces {
                    let du = dist[u] as usize;
                    if du == r_lo {
                        e_lo += (div_a[u] as f64).powi(2);
                    } else if du == r_hi {
                        e_hi += (div_a[u] as f64).powi(2);
                    }
                }
                s_lo.push(e_lo);
                s_hi.push(e_hi);
                if t == ticks {
                    for &(_, te) in &tris {
                        max_b = max_b.max(unified_b_on_tri(&s.fabric, te).abs());
                    }
                }
            }
            let dt = (arrival_tick(&s_hi) - arrival_tick(&s_lo)).max(0.5);
            ((r_hi - r_lo) as f64 / dt, dt, max_b)
        };

        let probe_tr = ShellPoyntingProbe::build(
            &base_space,
            &coords,
            &dist,
            &edges,
            &tris,
            r_lo as u32,
            r_hi as u32,
        );
        let measure_trans_speed = |c2: i32| -> (f64, f64, i64, f64) {
            let mut s = base_space.clone();
            let mut a = PhiAlgebra::from_config(nuclei_field_config());
            a.em_c2_q = c2;
            a.em_damp_q = 0;
            for &(tid, te) in &tris {
                let m = &s.fabric.holds[tid].members;
                let (pa, pb, pc) = (coords[m[0]], coords[m[1]], coords[m[2]]);
                let ctr = [
                    (pa[0] + pb[0] + pc[0]) / 3.0,
                    (pa[1] + pb[1] + pc[1]) / 3.0,
                    (pa[2] + pb[2] + pc[2]) / 3.0,
                ];
                let r2 = ctr[0].powi(2) + ctr[1].powi(2) + ctr[2].powi(2);
                if r2 <= 6.25 {
                    let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                    let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                    let nz = u[0] * v[1] - u[1] * v[0];
                    let flux_t = (100_000.0 * nz * (-r2 / 2.5).exp()).round() as i64;
                    for &(eid, sgn) in &te {
                        s.fabric.holds[eid].val += sgn * flux_t;
                        s.fabric.holds[eid].prev_val += sgn * flux_t;
                    }
                }
            }
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_EM],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(active_traces.iter().copied()).collect(),
            );
            let mut s_lo = Vec::with_capacity(ticks);
            let mut s_hi = Vec::with_capacity(ticks);
            let mut max_div = 0i64;
            let mut poynting_out = 0.0f64;
            let mut batch = GpuBatch::new();
            for t in 1..=ticks {
                batch.step_n(&mut s.fabric, reg, &a, 1);
                if t % 5 == 0 {
                    let (sf, _) = probe_tr.measure(&s.fabric, &tris);
                    poynting_out += sf;
                }
                let (mut e_lo, mut e_hi) = (0.0f64, 0.0f64);
                for &(tid, te) in &tris {
                    let m = &s.fabric.holds[tid].members;
                    let rm = (dist[m[0]] + dist[m[1]] + dist[m[2]]) as usize / 3;
                    if rm == r_lo {
                        e_lo += (unified_b_on_tri(&s.fabric, te) as f64).powi(2);
                    } else if rm == r_hi {
                        e_hi += (unified_b_on_tri(&s.fabric, te) as f64).powi(2);
                    }
                }
                s_lo.push(e_lo);
                s_hi.push(e_hi);
                if t == ticks {
                    let mut div_a = vec![0i64; n];
                    for &(eid, u, v) in &edges {
                        let av = s.fabric.holds[eid].val;
                        div_a[u] += av;
                        div_a[v] -= av;
                    }
                    for &d in &div_a {
                        max_div = max_div.max(d.abs());
                    }
                }
            }
            let dt = (arrival_tick(&s_hi) - arrival_tick(&s_lo)).max(0.5);
            ((r_hi - r_lo) as f64 / dt, dt, max_div, poynting_out)
        };

        let (c_phi, dt_phi) = measure_phi_speed(64);
        let (c_long, dt_long, max_b_long) = measure_long_speed(64);
        let (c_tr, dt_tr, max_div_tr, s_out_tr) = measure_trans_speed(64);
        println!(
            "[unified-em-2 seed={seed}] r={r_lo}->{r_hi} em_c2=64 (15%-front): phi dt={dt_phi:.2} (c={c_phi:.3}) | long dt={dt_long:.2} (c={c_long:.3}, max|B|={max_b_long}) | trans dt={dt_tr:.2} (c={c_tr:.3}, max|divA|={max_div_tr}, S_out={s_out_tr:+.2e})"
        );
        // Exact 0-bit Hodge orthogonality:
        assert_eq!(max_b_long, 0, "seed={seed}: longitudinal A must stay B==0 to 0 bits");
        assert_eq!(max_div_tr, 0, "seed={seed}: transverse A must stay div(A)==0 to 0 bits");
        // Free expanding transverse EM wave (`φ = 0, div A = 0`) carries strictly positive outward Poynting flux `(E × B) · r̂ > 0`!
        assert!(
            s_out_tr > 0.0,
            "seed={seed}: free transverse EM wave must carry strictly outward Poynting flux (E x B)·r_hat > 0 (got {s_out_tr:+.2e})"
        );
        // All three modes (scalar `φ`, longitudinal `div A`, transverse `B`) travel at ONE unified speed `c`!
        assert!(
            (c_phi / c_tr - 1.0).abs() < 0.25 && (c_long / c_tr - 1.0).abs() < 0.25,
            "seed={seed}: unified wave speeds diverged: c_phi={c_phi:.3}, c_long={c_long:.3}, c_trans={c_tr:.3}"
        );
    }
}

#[test]
fn unified_em_biot_savart_from_moving_soliton_and_dipole_radiation() {
    for seed in [7u32, 42, 137] {
        let (base_space, coords) = build_s3_space(seed, 12_000);
        let n = base_space.active_trace_count();
        let tris = collect_active_tris(&base_space.fabric);

        // Compute oriented area vector `n_t` of each triangle in tangent coords (measurement ONLY!)
        // to measure azimuthal circulation `∑ B_t · (r_hat × v_hat)` around the `+x` axis.
        let tri_geom: Vec<([f64; 3], [f64; 3])> = base_space
            .fabric
            .holds
            .iter()
            .filter(|h| h.active && h.kind == HoldKind::Link && h.members.len() == 3)
            .filter_map(|h| {
                let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
                let _ = base_space.fabric.find_oriented_pair_hold(a, b)?;
                let _ = base_space.fabric.find_oriented_pair_hold(b, c)?;
                let _ = base_space.fabric.find_oriented_pair_hold(c, a)?;
                let (pa, pb, pc) = (coords[a], coords[b], coords[c]);
                let ctr = [
                    (pa[0] + pb[0] + pc[0]) / 3.0,
                    (pa[1] + pb[1] + pc[1]) / 3.0,
                    (pa[2] + pb[2] + pc[2]) / 3.0,
                ];
                let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                let norm = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                Some((ctr, norm))
            })
            .collect();
        assert_eq!(tri_geom.len(), tris.len());

        let run_case = |vx: f64, on_electron: bool, iso_val: i32| -> (f64, f64) {
            let mut s = base_space.clone();
            seed_moving_skyrmion(&mut s, &coords, [0.0, 0.0, 0.0], [vx, 0.0, 0.0], 2.5, on_electron, iso_val);
            let mut alg = PhiAlgebra::from_config(nuclei_field_config());
            alg.keep_bulk_q = 4096;
            alg.e_stiffness_q = 64;
            alg.e_skyrme_q = 1600;
            alg.e_keep_bulk_q = 4096;
            alg.em_c2_q = 128;
            alg.em_damp_q = 0;
            alg.coul_g_q = 512;
            alg.coul_f_q = 0; // pure source measurement first
            alg.coul_m2_q = 0;
            alg.iso_k_q = 28;
            alg.iso_keep_q = 3650;
            alg.iso_well_q = 800;
            let axes = if on_electron {
                vec![AXIS_ELECTRON, AXIS_E4, AXIS_EM]
            } else {
                vec![AXIS_E2, AXIS_E4, AXIS_ISOSPIN, AXIS_EM]
            };
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: axes,
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(0..n).collect(),
            );
            step_regime_accelerated(&mut s.fabric, reg, &alg, 16);
            // Measure total magnetic energy `H_B` and Biot–Savart azimuthal projection
            // around `+x` axis (`phi_hat = (0, -z, y) / rho` in the `y-z` plane around core).
            let mut hb = 0.0f64;
            let mut bs_circ = 0.0f64;
            for (ti, &(_, te)) in tris.iter().enumerate() {
                let b = unified_b_on_tri(&s.fabric, te) as f64;
                hb += b * b;
                let (ctr, norm) = tri_geom[ti];
                let rho_yz = (ctr[1] * ctr[1] + ctr[2] * ctr[2]).sqrt();
                let r3 = (ctr[0] * ctr[0] + ctr[1] * ctr[1] + ctr[2] * ctr[2]).sqrt();
                if rho_yz > 0.5 && r3 < 8.0 {
                    let phi_hat = [0.0, -ctr[2] / rho_yz, ctr[1] / rho_yz];
                    let n_len = (norm[0] * norm[0] + norm[1] * norm[1] + norm[2] * norm[2]).sqrt().max(1e-12);
                    let align = (norm[0] * phi_hat[0] + norm[1] * phi_hat[1] + norm[2] * phi_hat[2]) / n_len;
                    bs_circ += b * align;
                }
            }
            (hb, bs_circ)
        };

        let (hb_pos, circ_pos) = run_case(0.25, false, Q_R);
        let (hb_neg, circ_neg) = run_case(-0.25, false, Q_R);
        let (hb_stat, _circ_stat) = run_case(0.0, false, Q_R);
        let (hb_elec, circ_elec) = run_case(0.25, true, Q_R);
        let (hb_neut, circ_neut) = run_case(0.25, false, -Q_R);

        println!(
            "[unified-em-3 Biot-Savart seed={seed}] p(+v): H_B={hb_pos:.0} circ={circ_pos:+.1} | p(-v): H_B={hb_neg:.0} circ={circ_neg:+.1} | p(0): H_B={hb_stat:.0} | e(+v): H_B={hb_elec:.0} circ={circ_elec:+.1} | n(+v): H_B={hb_neut:.0} circ={circ_neut:+.1}"
        );
        // Moving proton creates strong magnetic field vs static proton and neutral neutron.
        assert!(hb_pos > hb_stat * 3.0 && hb_pos > 1e5, "seed={seed}: moving proton must generate B");
        assert!(hb_neut < hb_pos * 1e-3, "seed={seed}: neutral neutron must generate ~0 B");
        // Reversing velocity `-v` OR flipping charge `e⁻` reverses Biot–Savart circulation sign!
        // `phi_hat = (0, -z, y) / rho` follows the right-hand rule around `+x`, so `p⁺(+v)` must be `+`.
        assert!(
            circ_pos > 500.0,
            "seed={seed}: right-hand-rule Biot-Savart circulation must be positive for p+(+v): {circ_pos}"
        );
        assert!(
            circ_pos * circ_neg < 0.0,
            "seed={seed}: reversing velocity must reverse B circulation ({circ_pos:+.1} vs {circ_neg:+.1})"
        );
        assert!(
            circ_pos * circ_elec < 0.0,
            "seed={seed}: electron must produce opposite B circulation to proton ({circ_pos:+.1} vs {circ_elec:+.1})"
        );
    }
}

#[test]
fn unified_em_lorentz_inductive_wave_kick_and_magnetic_deflection() {
    for seed in [7u32, 42, 137] {
        let (base_space, coords) = build_s3_space(seed, 12_000);
        let n = base_space.active_trace_count();
        let edges = collect_active_edges(&base_space.fabric);

        // --- Part A: Pure inductive electric wave `E_x = -∂_t A_x > 0` (`φ == 0` everywhere!) ---
        // Seed `A_e(t) = -E0 * (x_v - x_u) * t` on a static proton (`p⁺`), electron (`e⁻`), and neutron (`n⁰`).
        let run_inductive = |on_electron: bool, iso_val: i32| -> f64 {
            let mut s = base_space.clone();
            seed_moving_skyrmion(&mut s, &coords, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 2.5, on_electron, iso_val);
            let x0 = core_centroid(&s.fabric, &coords, on_electron)[0];

            let mut alg = PhiAlgebra::from_config(nuclei_field_config());
            alg.keep_bulk_q = 4096;
            alg.e_stiffness_q = 64;
            alg.e_skyrme_q = 1600;
            alg.e_keep_bulk_q = 4096;
            alg.em_c2_q = 0; // keep uniform pure-E ramp `-∂_t A_x = +E0` cleanly isolated
            alg.coul_g_q = 0;
            alg.coul_f_q = 2048;
            alg.iso_k_q = 28;
            alg.iso_keep_q = 3650;
            alg.iso_well_q = 800;

            // Uniform constant `-∂_t A_x = +E0` via `A_cur - A_prev = -E0 * (x_v - x_u)` (zero curl, zero phi!).
            let e0 = 4_000.0f64;
            for &(eid, u, v) in &edges {
                let dx = coords[v][0] - coords[u][0];
                let da = (-e0 * dx).round() as i64;
                s.fabric.holds[eid].prev_val = 0;
                s.fabric.holds[eid].val = da;
            }
            let axes = if on_electron {
                vec![AXIS_ELECTRON, AXIS_E4, AXIS_EM]
            } else {
                vec![AXIS_E2, AXIS_E4, AXIS_ISOSPIN, AXIS_EM]
            };
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: axes,
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(0..n).collect(),
            );
            step_regime_accelerated(&mut s.fabric, reg, &alg, 24);
            core_centroid(&s.fabric, &coords, on_electron)[0] - x0
        };

        let dx_p = run_inductive(false, Q_R);
        let dx_e = run_inductive(true, Q_R);
        let dx_n = run_inductive(false, -Q_R);

        // --- Part B: Pure static magnetic field `B_z` (`E == 0`, `φ == 0`, `A_y = B_z * x`) ---
        // Moving particle (`v_x > 0`) must deflect along `q (v × B)`:
        // `p⁺ (+x, +B_z)` -> `-y`, `p⁺ (+x, -B_z)` -> `+y`, `e⁻ (+x, +B_z)` -> `+y`, `n⁰` -> `0`.
        let run_lorentz_b = |bz: f64, on_electron: bool, iso_val: i32| -> f64 {
            let mut s = base_space.clone();
            seed_moving_skyrmion(&mut s, &coords, [0.0, 0.0, 0.0], [0.22, 0.0, 0.0], 2.5, on_electron, iso_val);
            let y0 = core_centroid(&s.fabric, &coords, on_electron)[1];

            let mut alg = PhiAlgebra::from_config(nuclei_field_config());
            alg.keep_bulk_q = 4096;
            alg.e_stiffness_q = 64;
            alg.e_skyrme_q = 1600;
            alg.e_keep_bulk_q = 4096;
            alg.em_c2_q = 0; // hold uniform static `B_z` background constant
            alg.coul_g_q = 0;
            alg.coul_f_q = 4096;
            alg.iso_k_q = 28;
            alg.iso_keep_q = 3650;
            alg.iso_well_q = 800;

            for &(eid, u, v) in &edges {
                let xm = 0.5 * (coords[u][0] + coords[v][0]);
                let dy = coords[v][1] - coords[u][1];
                let a = (bz * xm * dy).round() as i64;
                s.fabric.holds[eid].val = a;
                s.fabric.holds[eid].prev_val = a;
            }
            let axes = if on_electron {
                vec![AXIS_ELECTRON, AXIS_E4, AXIS_EM]
            } else {
                vec![AXIS_E2, AXIS_E4, AXIS_ISOSPIN, AXIS_EM]
            };
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: axes,
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(0..n).collect(),
            );
            step_regime_accelerated(&mut s.fabric, reg, &alg, 30);
            core_centroid(&s.fabric, &coords, on_electron)[1] - y0
        };

        let dy_p_pos = run_lorentz_b(12_000.0, false, Q_R);
        let dy_p_neg = run_lorentz_b(-12_000.0, false, Q_R);
        let dy_p_zero = run_lorentz_b(0.0, false, Q_R);
        let dy_e_pos = run_lorentz_b(12_000.0, true, Q_R);
        let dy_n_pos = run_lorentz_b(12_000.0, false, -Q_R);

        // Matched-gradient pure-gauge control: quadratic `χ = 0.5 * B_z * x * y` gives
        // `A_x = 0.5 B_z y, A_y = 0.5 B_z x` (same scale and spatial gradient `∇A` as `B_z`,
        // yet `B = curl A == 0` identically to 0 bits on every triangle!) on moving `p⁺`.
        let dy_p_gauge = {
            let mut s = base_space.clone();
            seed_moving_skyrmion(&mut s, &coords, [0.0, 0.0, 0.0], [0.22, 0.0, 0.0], 2.5, false, Q_R);
            let y0 = core_centroid(&s.fabric, &coords, false)[1];
            let mut alg = PhiAlgebra::from_config(nuclei_field_config());
            alg.keep_bulk_q = 4096;
            alg.em_c2_q = 0;
            alg.coul_g_q = 0;
            alg.coul_f_q = 4096;
            let chi: Vec<i64> = (0..coords.len())
                .map(|u| (0.5 * 12_000.0 * coords[u][0] * coords[u][1]).round() as i64)
                .collect();
            for &(eid, u, v) in &edges {
                let a = chi[v] - chi[u];
                s.fabric.holds[eid].val = a;
                s.fabric.holds[eid].prev_val = a;
            }
            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_E2, AXIS_E4, AXIS_EM],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(0..n).collect(),
            );
            step_regime_accelerated(&mut s.fabric, reg, &alg, 30);
            core_centroid(&s.fabric, &coords, false)[1] - y0
        };

        println!(
            "[unified-em-4 Lorentz seed={seed}] ind E_x>0: dx(p+)={dx_p:+.3} dx(e-)={dx_e:+.3} dx(n0)={dx_n:+.3} | B_z: dy(p+,+B)={dy_p_pos:+.3} dy(p+,-B)={dy_p_neg:+.3} dy(p+,0)={dy_p_zero:+.3} dy(p+,gauge)={dy_p_gauge:+.3} dy(e-,+B)={dy_e_pos:+.3} dy(n0,+B)={dy_n_pos:+.3}"
        );
        // Inductive `E_x = -∂_t A_x > 0` (`φ = 0`): proton moves `+x`, electron moves `-x`, neutron ~0.
        assert!(dx_p > 0.15, "seed={seed}: proton must accelerate in +x under -∂_t A_x > 0 (got {dx_p:+.3})");
        assert!(dx_e < -0.15, "seed={seed}: electron must accelerate in -x under -∂_t A_x > 0 (got {dx_e:+.3})");
        assert!(dx_n.abs() < 0.05, "seed={seed}: neutral neutron must not accelerate under E (got {dx_n:+.3})");

        // Magnetic Lorentz `q (v × B)` with explicit right-hand-rule signs (`+x × +z = -y`):
        // `p⁺ (+x, +B_z) -> -y`, `p⁺ (+x, -B_z) -> +y`, `e⁻ (+x, +B_z) -> +y`, `n⁰ -> ~0`, pure gauge -> ~0.
        let defl_p_pos = dy_p_pos - dy_p_zero;
        let defl_p_neg = dy_p_neg - dy_p_zero;
        let defl_e_pos = dy_e_pos - dy_p_zero;
        let defl_n_pos = dy_n_pos - dy_p_zero;
        let defl_gauge = dy_p_gauge - dy_p_zero;
        assert!(
            defl_p_pos < -0.50 && defl_p_neg > 0.50,
            "seed={seed}: right-hand-rule sign violated for proton in ±B_z ({defl_p_pos:+.3} vs {defl_p_neg:+.3})"
        );
        assert!(
            defl_e_pos > 0.50,
            "seed={seed}: electron must deflect +y in +B_z (got {defl_e_pos:+.3})"
        );
        assert!(
            defl_n_pos.abs() < defl_p_pos.abs() * 0.25,
            "seed={seed}: neutral neutron must not deflect in B_z ({defl_n_pos:+.3} vs {defl_p_pos:+.3})"
        );
        assert!(
            defl_gauge.abs() < defl_p_pos.abs() * 0.15,
            "seed={seed}: pure-gauge A = dχ (B=0) deflection too large ({defl_gauge:+.3} vs real B {defl_p_pos:+.3})"
        );
    }
}

#[test]
fn unified_em_dipole_acceleration_radiates_transverse_b_wave() {
    for seed in [7u32, 42, 137] {
        let (base_space, coords) = build_s3_space(seed, 12_000);
        let n = base_space.active_trace_count();
        let edges = collect_active_edges(&base_space.fabric);
        let tris = collect_active_tris(&base_space.fabric);
        // Find vertex closest to origin `(0, 0, 0)` for BFS far-zone shell measurement.
        let origin_u = (0..n)
            .min_by(|&a, &b| {
                let da = coords[a][0].powi(2) + coords[a][1].powi(2) + coords[a][2].powi(2);
                let db = coords[b][0].powi(2) + coords[b][1].powi(2) + coords[b][2].powi(2);
                da.total_cmp(&db)
            })
            .unwrap();
        let dist = bfs_distances(&base_space, origin_u);
        let probe = ShellPoyntingProbe::build(&base_space, &coords, &dist, &edges, &tris, 5, 7);

        let run_dipole = |coul_g_q: i32, coul_f_q: i32| -> (f64, f64, f64, f64, f64) {
            let mut s = base_space.clone();
            // Place `p⁺` at `(-3.2, 0, 0)` and `e⁻` at `(+3.2, 0, 0)` with stable Chemistry4Pot cores (`B=+1, L=+1`).
            seed_moving_skyrmion(&mut s, &coords, [-3.2, 0.0, 0.0], [0.0, 0.0, 0.0], 3.4, false, Q_R);
            seed_moving_skyrmion(&mut s, &coords, [3.2, 0.0, 0.0], [0.0, 0.0, 0.0], 3.4, true, Q_R);

            let mut alg_base = ModelPreset::Chemistry4Pot.params().to_algebra();
            alg_base.keep_bulk_q = 3650;
            alg_base.e_keep_bulk_q = 3650;
            let active_traces: Vec<MarkId> = (0..s.fabric.marks.len()).filter(|&u| s.is_trace(u)).collect();
            let reg_rel = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg_rel).chain(active_traces.iter().copied()).collect(),
            );
            step_regime_accelerated(&mut s.fabric, reg_rel, &alg_base, 30);
            for &u in &active_traces {
                s.fabric.marks[u].prev.q = s.fabric.marks[u].state.q;
                s.fabric.marks[u].prev.qe = s.fabric.marks[u].state.qe;
            }
            let d0 = {
                let cp = core_centroid(&s.fabric, &coords, false);
                let ce = core_centroid(&s.fabric, &coords, true);
                ((cp[0] - ce[0]).powi(2) + (cp[1] - ce[1]).powi(2) + (cp[2] - ce[2]).powi(2)).sqrt()
            };

            let mut alg = ModelPreset::Chemistry4Pot.params().to_algebra();
            alg.keep_bulk_q = 4030;
            alg.e_keep_bulk_q = 4030;
            alg.em_c2_q = 64;
            alg.em_damp_q = 0;
            alg.coul_damp_q = 0;
            alg.coul_m2_q = 0;
            alg.coul_g_q = coul_g_q;
            alg.coul_f_q = coul_f_q;

            let b_init = s.baryon_charge_diff3(&alg);
            let l_init = s.lepton_charge_diff3(&alg);
            assert_eq!((b_init, l_init), (1, 1), "seed={seed}: dipole must start with B=+1, L=+1");

            let reg = s.fabric.add_regime(
                RegimeSpec {
                    active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_E4, AXIS_V4, AXIS_DAMP, AXIS_EM],
                    ..RegimeSpec::default()
                },
                PhiState::rest(),
            );
            s.fabric.add_hold_with_kind(
                HoldKind::Scope,
                std::iter::once(reg).chain(active_traces.iter().copied()).collect(),
            );
            let mut batch = GpuBatch::new();
            let mut poynting_full_sum = 0.0f64;
            let mut poynting_ind_sum = 0.0f64;
            for chunk in 1..=14 {
                batch.step_n_resident(&mut s.fabric, reg, &alg, 10);
                let t = chunk * 10;
                if (30..=110).contains(&t) {
                    let (sf, si) = probe.measure(&s.fabric, &tris);
                    poynting_full_sum += sf;
                    poynting_ind_sum += si;
                }
            }
            let b_fin = s.baryon_charge_diff3(&alg);
            let l_fin = s.lepton_charge_diff3(&alg);
            assert_eq!((b_fin, l_fin), (1, 1), "seed={seed}: dipole must preserve B=+1, L=+1");
            let d1 = {
                let cp = core_centroid(&s.fabric, &coords, false);
                let ce = core_centroid(&s.fabric, &coords, true);
                ((cp[0] - ce[0]).powi(2) + (cp[1] - ce[1]).powi(2) + (cp[2] - ce[2]).powi(2)).sqrt()
            };
            let phi_min = active_traces.iter().map(|&u| s.fabric.marks[u].state.phi).min().unwrap_or(0);
            let phi_max = active_traces.iter().map(|&u| s.fabric.marks[u].state.phi).max().unwrap_or(0);
            // Measure far-zone magnetic wave energy `H_B(r >= 6)` radiated by the accelerating dipole!
            let mut hb_far = 0.0f64;
            for &(tid, te) in &tris {
                let m = &s.fabric.holds[tid].members;
                let r_min = dist[m[0]].min(dist[m[1]]).min(dist[m[2]]);
                if r_min >= 6 {
                    let b = unified_b_on_tri(&s.fabric, te) as f64;
                    hb_far += b * b;
                }
            }
            println!(
                "  [dipole g={coul_g_q} f={coul_f_q}] B={b_fin:+} L={l_fin:+} phi=[{phi_min}, {phi_max}] d={d0:.2}->{d1:.2} far_HB={hb_far:.0} S_ind={poynting_ind_sum:+.2e} S_full={poynting_full_sum:+.2e}"
            );
            (d0, d1, hb_far, poynting_full_sum, poynting_ind_sum)
        };

        let (d0_on, d1_on, hb_on, s_full_on, s_ind_on) = run_dipole(512, 1024);
        // Fair non-accelerating control: identical `coul_g_q = 512` source and identical turn-on/breathing,
        // with `coul_f_q = 0` so `p⁺` and `e⁻` do not mutually accelerate.
        let (_d0_ctl, d1_ctl, hb_ctl, s_full_ctl, s_ind_ctl) = run_dipole(512, 0);
        println!(
            "[unified-em-5 DipoleRad seed={seed}] ACCEL: d={d0_on:.2}->{d1_on:.2} far_H_B(r>=6)={hb_on:.0} S_ind={s_ind_on:+.2e} S_full={s_full_on:+.2e} | NO-ACCEL CTL (g=512,f=0): d->{d1_ctl:.2} far_H_B={hb_ctl:.0} S_ind={s_ind_ctl:+.2e} S_full={s_full_ctl:+.2e} | HB_ratio={:.1}x S_ind_ratio={:.1}x",
            hb_on / hb_ctl.max(1.0),
            s_ind_on / s_ind_ctl.abs().max(1.0)
        );
        // Accelerating `p⁺ + e⁻` pair must attract and radiate strictly more transverse `B` and
        // strictly more outward inductive Poynting flux `((-∂_t A) × B) · r̂ > 0` than the
        // non-accelerating control (`coul_g_q = 512, coul_f_q = 0`). Meanwhile, in the near/mid
        // zone (`r = 5..7`, `k r ~ 1`) the full Poynting flux `((-∂_t A - ∇φ) × B) · r̂` is
        // negative (inward), reflecting electrostatic field energy flowing into the falling charges.
        assert!(
            d1_on < d1_ctl - 0.3,
            "seed={seed}: unified EM must attract p+ and e- ({d1_on:.2} vs ctl {d1_ctl:.2})"
        );
        assert!(
            hb_on > hb_ctl * 3.0 && hb_on > 1e6,
            "seed={seed}: accelerating p+e- dipole must radiate >= 3x more transverse B than non-accelerating control ({hb_on:.0} vs {hb_ctl:.0})"
        );
        assert!(
            s_ind_on > 0.0 && s_ind_on > s_ind_ctl.abs() * 5.0,
            "seed={seed}: accelerating dipole must carry >= 5x more outward inductive Poynting flux ((-d_t A) x B)·r_hat > 0 than non-accelerating control ({s_ind_on:+.2e} vs {s_ind_ctl:+.2e})"
        );
        assert!(
            s_full_on < 0.0,
            "seed={seed}: collapsing dipole near/mid-zone full Poynting flux (E x B)·r_hat must be inward (< 0) as Coulomb energy converts to kinetic energy (got {s_full_on:+.2e})"
        );
    }
}
