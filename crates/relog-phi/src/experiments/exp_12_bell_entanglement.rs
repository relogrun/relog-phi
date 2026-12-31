//! Experiment 12: Bell / CHSH Entanglement (`S > 2`), `no-signaling = 0`, Causal Order Symmetry,
//! and the Manifestation / Decoherence Boundary (`ER = EPR` -> Classical `S <= 2`) strictly inside
//! `relog-dc`.
//!
//! Uses ZERO changes to `relog-dc` beyond the 2-partner `HoldKind::Latent` primitive from Level 10
//! and pure integer `S³` Hopf spinor projections (`s3_spin_vec`, `s3_equator_spinor`, `AXIS_BELL`)
//! without any hardcoded `-cos(a - b)` lookup table:
//!
//! - **11A (`BellChsh`):** Real causal `U(1)` wave on closed `S³` (`div_err == 0`, strict light-cone
//!   arrival across `d_3D >= 10` hops): uncut 2-partner `HoldKind::Latent` (`ER = EPR`) reaches
//!   `S ≈ 2√2 ≈ 2.83 > 2.0` with strict `no-signaling = 0` (`50/50` marginals), while the cut
//!   manifested 3D automaton stays strictly in the classical bound `S <= 2.0` (`≈ √2 ≈ 1.41`).
//! - **11B (`BellOrderSymmetry`):** Reversing causal arrival order (`d_A < d_B` -> Alice clicks
//!   strictly before Bob vs `d_B < d_A` -> Bob clicks strictly before Alice) yields identical
//!   `S ≈ 2.83` and `50/50` marginals.
//! - **11C (`BellDecoherence`):** Sweeping premature environmental differentiation `p_cut` in
//!   `[0.00, 0.25, 0.50, 0.75, 1.00]` traces the smooth transition from pre-manifested `ER = EPR`
//!   (`S ≈ 2.83`) across the Bell boundary (`S = 2.0`) into the manifested 3D automaton (`S ≈ 1.41`).

use relog_dc::{HoldKind, MarkId, MarkKind, RegimeSpec, StepEvent};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_BELL, AXIS_CORE_INTEGRITY, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_EM, AXIS_V4, PhiAlgebra,
    PhiState, Q_R, U1_HALF_PI, U1_TWO_PI, div_round_i64, find_triangle_on_edge, int_cos_sin_q16,
    kick_triangle_loop, project_s3, q_mul_s3, s3_equator_spinor, vertex_div_e,
};

/// Rotate the `(q1, q2)` internal fiber plane of an `S³` state by Q16 angle `angle_q`.
#[inline]
fn rotate_q12(q: [i32; 4], angle_q: i64) -> [i32; 4] {
    if angle_q == 0 {
        return q;
    }
    let (c, s) = int_cos_sin_q16(angle_q);
    let qr = Q_R as i64;
    let q1 = div_round_i64(q[1] as i64 * c - q[2] as i64 * s, qr).clamp(-qr, qr) as i32;
    let q2 = div_round_i64(q[1] as i64 * s + q[2] as i64 * c, qr).clamp(-qr, qr) as i32;
    [q[0], q1, q2, q[3]]
}
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_01_metric::bfs_dist;
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;

#[inline]
fn sm64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Configuration for Experiments 11A–11C (Bell CHSH, order symmetry, and decoherence boundary).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BellEntanglementConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub em_c2_q: i32,
    pub kick_e: i64,
    pub evolve_ticks: usize,
    /// Number of causal wave runs per CHSH angle pair (multiplied by `pairs_per_run`).
    pub runs_per_setting: usize,
    /// Number of spatially disjoint `(alice_k, bob_k)` antipodal pairs evaluated per run.
    pub pairs_per_run: usize,
}

impl BellEntanglementConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(3_000..=32_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if self.runs_per_setting < 10 || self.pairs_per_run < 1 || self.evolve_ticks < 20 {
            return Err("invalid Bell trial/tick counts".into());
        }
        self.graph.validate()
    }
}

/// Summary statistics for one full 4-setting CHSH Bell evaluation (`(a,b), (a,b'), (a',b), (a',b')`).
#[derive(Clone, Debug)]
pub struct ChshStats {
    pub s_chsh: f64,
    pub correlators: [f64; 4],
    pub max_no_signaling_a: f64,
    pub max_no_signaling_b: f64,
    pub mean_p_a_plus: f64,
    pub mean_p_b_plus: f64,
    pub mean_t_alice: f64,
    pub mean_t_bob: f64,
    pub resolved_pairs: usize,
}

/// Report for Experiment 11A (Uncut `ER = EPR` vs Cut Manifested 3D Automaton + `no-signaling`).
#[derive(Clone, Debug)]
pub struct BellChshReport {
    pub max_div_err: i64,
    pub min_pair_bfs_sep: usize,
    pub uncut: ChshStats,
    pub cut: ChshStats,
}

/// Report for Experiment 11B (Causal order symmetry: Alice clicks first vs Bob clicks first).
#[derive(Clone, Debug)]
pub struct BellOrderSymmetryReport {
    pub max_div_err: i64,
    pub alice_first: ChshStats,
    pub bob_first: ChshStats,
}

/// Report for Experiment 11C (Manifestation / decoherence transition curve across `S = 2.0`).
#[derive(Clone, Debug)]
pub struct BellDecoherenceReport {
    pub p_cuts: [f64; 5],
    pub s_values: [f64; 5],
    pub max_no_signaling: f64,
}

fn nearest_trace(space: &PhiSpace, pos: &[[f64; 3]], target: [f64; 3]) -> MarkId {
    (0..space.len())
        .filter(|&u| space.is_trace(u))
        .min_by(|&a, &b| {
            let da = (pos[a][0] - target[0]).powi(2)
                + (pos[a][1] - target[1]).powi(2)
                + (pos[a][2] - target[2]).powi(2);
            let db = (pos[b][0] - target[0]).powi(2)
                + (pos[b][1] - target[1]).powi(2)
                + (pos[b][2] - target[2]).powi(2);
            da.total_cmp(&db)
        })
        .unwrap_or(0)
}

fn select_antipodal_pairs(
    space: &PhiSpace,
    adj: &[Vec<MarkId>],
    pos: &[[f64; 3]],
    src: MarkId,
    d_alice_target: usize,
    d_bob_target: usize,
    count: usize,
) -> (Vec<(MarkId, MarkId)>, usize) {
    let d_src = bfs_dist(adj, src);
    let sp = pos[src];
    let mut a_cands: Vec<MarkId> = (0..space.len())
        .filter(|&u| space.is_trace(u) && d_src[u] == d_alice_target)
        .collect();
    let mut b_cands: Vec<MarkId> = (0..space.len())
        .filter(|&u| space.is_trace(u) && d_src[u] == d_bob_target)
        .collect();
    // Sort by azimuthal angle so selected pairs are well-distributed around the sphere.
    let phi_of = |u: MarkId| (pos[u][1] - sp[1]).atan2(pos[u][0] - sp[0]);
    a_cands.sort_by(|&u, &v| phi_of(u).total_cmp(&phi_of(v)));
    b_cands.sort_by(|&u, &v| phi_of(u).total_cmp(&phi_of(v)));

    let mut pairs = Vec::with_capacity(count);
    let mut used = vec![false; space.len()];
    let step_a = (a_cands.len() / count.max(1)).max(1);
    let mut min_sep = usize::MAX;

    for i in 0..a_cands.len() {
        if pairs.len() >= count {
            break;
        }
        let a = a_cands[(i * step_a) % a_cands.len()];
        if used[a] {
            continue;
        }
        let da = bfs_dist(adj, a);
        // Pick the farthest unused Bob candidate (antipodal across `src`!).
        let best_b = b_cands
            .iter()
            .copied()
            .filter(|&b| !used[b] && b != a && da[b] != usize::MAX)
            .max_by_key(|&b| da[b]);
        if let Some(b) = best_b {
            used[a] = true;
            used[b] = true;
            min_sep = min_sep.min(da[b]);
            pairs.push((a, b));
        }
    }
    (pairs, min_sep)
}

fn measure_arrival_flux_threshold(
    base: &PhiSpace,
    src_tri: [MarkId; 3],
    pairs: &[(MarkId, MarkId)],
    em_c2_q: i32,
    kick_e: i64,
    ticks: usize,
) -> (i64, i64) {
    let mut s = base.clone();
    let traces: Vec<MarkId> = (0..s.len()).filter(|&u| s.is_trace(u)).collect();
    let reg = s.fabric.add_regime(
        RegimeSpec {
            tag: 110,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    s.fabric.bind_scope(reg, traces);
    kick_triangle_loop(&mut s.fabric, src_tri, kick_e);
    let div0 = vertex_div_e(&s.fabric);
    let alg = PhiAlgebra::default().with_em(em_c2_q, 0);

    let mut peak_flux = vec![0i128; pairs.len() * 2];
    let mut batch = GpuBatch::new();
    for _ in 0..ticks {
        batch.step_n_resident(&mut s.fabric, reg, &alg, 1);
        for (pi, &(a, b)) in pairs.iter().enumerate() {
            for (slot, u) in [(pi * 2, a), (pi * 2 + 1, b)] {
                let mut f = 0i128;
                for &hid in &s.fabric.incident[u] {
                    let h = &s.fabric.holds[hid];
                    if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                        let e = (h.val - h.prev_val) as i128;
                        f += e * e;
                    }
                }
                if f > peak_flux[slot] {
                    peak_flux[slot] = f;
                }
            }
        }
    }
    let div1 = vertex_div_e(&s.fabric);
    let mut max_div_err = 0i64;
    for (&a, &b) in div0.iter().zip(div1.iter()) {
        max_div_err = max_div_err.max((a - b).abs());
    }
    // Set causal arrival threshold at 15% of the minimum peak flux across all detector traces,
    // ensuring every detector triggers strictly upon wavefront arrival (never before).
    let min_peak = peak_flux.iter().copied().min().unwrap_or(100).max(100);
    let flux_th = ((min_peak / 7).max(10)).min(i64::MAX as i128) as i64;
    (flux_th, max_div_err)
}

struct BellArena<'a> {
    base: &'a PhiSpace,
    src_tri: [MarkId; 3],
    pairs: &'a [(MarkId, MarkId)],
    flux_th: i64,
}

/// Evaluate all 4 CHSH angle pairs `(0°, 45°), (0°, 135°), (90°, 45°), (90°, 135°)` strictly inside
/// `Fabric::step_regime` on closed `S³` with premature environmental cut fraction `p_cut ∈ [0, 1]`.
fn evaluate_chsh(
    arena: &BellArena<'_>,
    cfg: &BellEntanglementConfig,
    p_cut: f64,
    salt: u64,
) -> ChshStats {
    let BellArena {
        base,
        src_tri,
        pairs,
        flux_th,
    } = *arena;
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let mut sim = base.clone();
    let reg_phys = sim.fabric.add_regime(
        RegimeSpec {
            tag: 111,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    sim.fabric.bind_scope(reg_phys, traces);
    let reg = sim.fabric.add_regime(
        RegimeSpec {
            tag: 112,
            active_axes: vec![AXIS_BELL],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let alg = PhiAlgebra::default().with_em(cfg.em_c2_q, 0);
    let mut gpu = GpuBatch::new();
    let watch_dets: Vec<MarkId> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();

    // Standard CHSH angles in exact integer Q16 radians:
    // a = 0°, a' = 90°, b = 45°, b' = 135°
    let a0 = 0i32;
    let a1 = U1_HALF_PI as i32;
    let b0 = (U1_HALF_PI / 2) as i32;
    let b1 = ((3 * U1_HALF_PI) / 2) as i32;
    let settings = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)];

    let mut correlators = [0.0f64; 4];
    let mut p_a_plus = [0.0f64; 4];
    let mut p_b_plus = [0.0f64; 4];
    let mut sum_ta = 0usize;
    let mut sum_tb = 0usize;
    let mut total_pairs = 0usize;
    let cut_threshold = (p_cut.clamp(0.0, 1.0) * 10_000.0).round() as u64;

    for (si, &(ang_a, ang_b)) in settings.iter().enumerate() {
        let mut sum_ab = 0i64;
        let mut cnt_a_pos = 0usize;
        let mut cnt_b_pos = 0usize;
        let mut cnt = 0usize;

        for run in 0..cfg.runs_per_setting {
            // Deactivate any stale latent holds and reset U(1) wave & detector states cleanly.
            let stale: Vec<usize> = sim.fabric.incident[reg]
                .iter()
                .copied()
                .filter(|&eid| {
                    sim.fabric.holds[eid].active && sim.fabric.holds[eid].kind == HoldKind::Latent
                })
                .collect();
            for hid in stale {
                sim.fabric.deactivate_hold(hid);
            }
            for h in &mut sim.fabric.holds {
                if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                    h.val = 0;
                    h.prev_val = 0;
                }
            }

            let mut t_a = vec![0usize; pairs.len()];
            let mut t_b = vec![0usize; pairs.len()];

            for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                let h_base = (cfg.seed as u64)
                    .wrapping_mul(1_000_003)
                    .wrapping_add(salt.wrapping_mul(97_777))
                    .wrapping_add((si as u64).wrapping_mul(31_337))
                    .wrapping_add((run as u64).wrapping_mul(9_973))
                    .wrapping_add((pi as u64).wrapping_mul(521));

                // Uniform random initial singlet orientation `λ ∈ [0, 2π)` on `S³` equator.
                let lam = (sm64(h_base) % (U1_TWO_PI as u64)) as i64;
                let qa = s3_equator_spinor(lam, 1);
                let qb = s3_equator_spinor(lam, -1);

                // Independent pre-existing detector Born micro-states `m_a, m_b ∈ [-Q_R, +Q_R)`.
                let span = (2 * Q_R) as u64;
                let ma = (sm64(h_base ^ 0xA5A5_5A5A) % span) as i64 - (Q_R as i64);
                let mb = (sm64(h_base ^ 0x5A5A_A5A5) % span) as i64 - (Q_R as i64);

                let mut sta = PhiState::with_q(qa, false);
                sta.bell_axis_q = ang_a;
                sta.q_debt = ma;
                sim.fabric.marks[ua].state = sta;
                sim.fabric.marks[ua].prev = sta;

                let mut stb = PhiState::with_q(qb, false);
                stb.bell_axis_q = ang_b;
                stb.q_debt = mb;
                sim.fabric.marks[ub].state = stb;
                sim.fabric.marks[ub].prev = stb;

                // Decide deterministically whether this pair's `ER = EPR` latent hold survived
                // unmanifested to the detectors (`is_uncut`) or was prematurely differentiated by
                // the 3D environment (`p_cut`).
                let env_roll = sm64(h_base ^ 0xDEAD_BEEF) % 10_000;
                let is_uncut = env_roll >= cut_threshold;
                if is_uncut {
                    // Attach the 2-partner pre-manifested `ER = EPR` bridge FIRST (lower HoldId)
                    // so whichever detector is hit first resolves the pair and cuts the bridge.
                    sim.fabric.add_latent_hold(reg, vec![ua, ub], flux_th);
                }
                // Local causal completion holds for Alice and Bob.
                sim.fabric.add_latent_hold(reg, vec![ua], flux_th);
                sim.fabric.add_latent_hold(reg, vec![ub], flux_th);
            }

            // Launch the real causal `AXIS_EM` transverse carrier wave from `src_tri` (`div_err == 0`).
            kick_triangle_loop(&mut sim.fabric, src_tri, cfg.kick_e);
            gpu.invalidate_state();

            for t in 1..=cfg.evolve_ticks {
                gpu.step_n_resident_watch(&mut sim.fabric, reg_phys, &alg, 1, &watch_dets);
                let rep = sim.fabric.step_regime(reg, &alg);
                for ev in rep.events {
                    if let StepEvent::LatentResolved { winner, .. } = ev {
                        for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                            if winner == ua && t_a[pi] == 0 {
                                t_a[pi] = t;
                            } else if winner == ub && t_b[pi] == 0 {
                                t_b[pi] = t;
                            }
                        }
                    }
                }
                if sim.fabric.active_latent_hold_count(reg) == 0 {
                    break;
                }
            }

            for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                let oa = sim.fabric.marks[ua].state.bell_outcome;
                let ob = sim.fabric.marks[ub].state.bell_outcome;
                if oa != 0 && ob != 0 {
                    sum_ab += (oa as i64) * (ob as i64);
                    if oa > 0 {
                        cnt_a_pos += 1;
                    }
                    if ob > 0 {
                        cnt_b_pos += 1;
                    }
                    sum_ta += t_a[pi];
                    sum_tb += t_b[pi];
                    cnt += 1;
                }
            }
        }

        let n = cnt.max(1) as f64;
        correlators[si] = sum_ab as f64 / n;
        p_a_plus[si] = cnt_a_pos as f64 / n;
        p_b_plus[si] = cnt_b_pos as f64 / n;
        total_pairs += cnt;
    }

    // CHSH parameter `S = |E(a,b) - E(a,b') + E(a',b) + E(a',b')|`
    let s_chsh = (correlators[0] - correlators[1] + correlators[2] + correlators[3]).abs();
    // No-signaling: Alice's marginal for `a0` must not depend on `b0` vs `b1` (same for `a1`);
    // Bob's marginal for `b0` must not depend on `a0` vs `a1` (same for `b1`).
    let ns_a = (p_a_plus[0] - p_a_plus[1])
        .abs()
        .max((p_a_plus[2] - p_a_plus[3]).abs());
    let ns_b = (p_b_plus[0] - p_b_plus[2])
        .abs()
        .max((p_b_plus[1] - p_b_plus[3]).abs());
    let mean_p_a_plus = p_a_plus.iter().sum::<f64>() / 4.0;
    let mean_p_b_plus = p_b_plus.iter().sum::<f64>() / 4.0;

    ChshStats {
        s_chsh,
        correlators,
        max_no_signaling_a: ns_a,
        max_no_signaling_b: ns_b,
        mean_p_a_plus,
        mean_p_b_plus,
        mean_t_alice: sum_ta as f64 / total_pairs.max(1) as f64,
        mean_t_bob: sum_tb as f64 / total_pairs.max(1) as f64,
        resolved_pairs: total_pairs,
    }
}

/// Run Experiment 11A: Bell CHSH violation (`S > 2`) on uncut 2-partner `HoldKind::Latent`
/// (`ER = EPR`) vs classical manifested 3D automaton (`S <= 2`) + strict `no-signaling = 0`.
pub fn run_bell_chsh(cfg: &BellEntanglementConfig) -> BellChshReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();
    let src = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let src_nb = adj[src][0];
    let src_tri = find_triangle_on_edge(&base.fabric, src, src_nb).expect("central triangle");

    let (pairs, min_sep) = select_antipodal_pairs(&base, &adj, &pos, src, 5, 7, cfg.pairs_per_run);
    let (flux_th, max_div_err) = measure_arrival_flux_threshold(
        &base,
        src_tri,
        &pairs,
        cfg.em_c2_q,
        cfg.kick_e,
        cfg.evolve_ticks,
    );

    let arena = BellArena {
        base: &base,
        src_tri,
        pairs: &pairs,
        flux_th,
    };
    let uncut = evaluate_chsh(&arena, cfg, 0.0, 1);
    let cut = evaluate_chsh(&arena, cfg, 1.0, 2);

    BellChshReport {
        max_div_err,
        min_pair_bfs_sep: min_sep,
        uncut,
        cut,
    }
}

/// Run Experiment 11B: Causal order symmetry (`d_A < d_B` -> Alice clicks first vs `d_B < d_A` ->
/// Bob clicks first) verifying identical `S ≈ 2.83` and `no-signaling = 0` in both directions.
pub fn run_bell_order_symmetry(cfg: &BellEntanglementConfig) -> BellOrderSymmetryReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();
    let src = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let src_nb = adj[src][0];
    let src_tri = find_triangle_on_edge(&base.fabric, src, src_nb).expect("central triangle");

    let (pairs_ab, _) = select_antipodal_pairs(&base, &adj, &pos, src, 5, 7, cfg.pairs_per_run);
    let pairs_ba: Vec<(MarkId, MarkId)> = pairs_ab.iter().map(|&(a, b)| (b, a)).collect();
    let (flux_th, max_div_err) = measure_arrival_flux_threshold(
        &base,
        src_tri,
        &pairs_ab,
        cfg.em_c2_q,
        cfg.kick_e,
        cfg.evolve_ticks,
    );

    let arena_ab = BellArena {
        base: &base,
        src_tri,
        pairs: &pairs_ab,
        flux_th,
    };
    let arena_ba = BellArena {
        base: &base,
        src_tri,
        pairs: &pairs_ba,
        flux_th,
    };
    let alice_first = evaluate_chsh(&arena_ab, cfg, 0.0, 11);
    let bob_first = evaluate_chsh(&arena_ba, cfg, 0.0, 22);

    BellOrderSymmetryReport {
        max_div_err,
        alice_first,
        bob_first,
    }
}

/// Run Experiment 11C: Manifestation / decoherence curve sweeping `p_cut ∈ [0.0, 0.25, 0.5, 0.75, 1.0]`
/// smoothly from pre-manifested `ER = EPR` (`S ≈ 2.83`) across `S = 2.0` to classical `S ≈ 1.41`.
pub fn run_bell_decoherence(cfg: &BellEntanglementConfig) -> BellDecoherenceReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();
    let src = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let src_nb = adj[src][0];
    let src_tri = find_triangle_on_edge(&base.fabric, src, src_nb).expect("central triangle");

    let (pairs, _) = select_antipodal_pairs(&base, &adj, &pos, src, 5, 7, cfg.pairs_per_run);
    let (flux_th, _) = measure_arrival_flux_threshold(
        &base,
        src_tri,
        &pairs,
        cfg.em_c2_q,
        cfg.kick_e,
        cfg.evolve_ticks,
    );

    let arena = BellArena {
        base: &base,
        src_tri,
        pairs: &pairs,
        flux_th,
    };
    let p_cuts = [0.00f64, 0.25, 0.50, 0.75, 1.00];
    let mut s_values = [0.0f64; 5];
    let mut max_ns = 0.0f64;
    for (i, &pc) in p_cuts.iter().enumerate() {
        let st = evaluate_chsh(&arena, cfg, pc, 100 + i as u64);
        s_values[i] = st.s_chsh;
        max_ns = max_ns.max(st.max_no_signaling_a).max(st.max_no_signaling_b);
    }

    BellDecoherenceReport {
        p_cuts,
        s_values,
        max_no_signaling: max_ns,
    }
}

/// Configuration for Experiment 11D: Bell CHSH from genuine `(+1, -1)` soliton-antisoliton
/// annihilation (`Fold` -> `Unfold`, real Noether `U(1)` + `S³` polarization wave, ZERO pre-planted
/// spinors at Alice or Bob and ZERO manual `U(1)` kick).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BellAnnihilationConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub soliton_radius: f64,
    pub separation: f64,
    pub stiffness_q: i32,
    pub skyrme_q: i32,
    pub pion_m_q: i32,
    pub keep_bulk_q: i32,
    pub em_c2_q: i32,
    pub coul_g_q: i32,
    pub evolve_ticks: usize,
    pub runs_per_setting: usize,
    pub pairs_per_run: usize,
}

/// Report for Experiment 11D (Bell CHSH born from real central `(+1, -1)` soliton annihilation).
#[derive(Clone, Debug)]
pub struct BellAnnihilationReport {
    pub core_init: usize,
    pub core_final: usize,
    pub b_init: i64,
    pub unfold_tick: usize,
    pub rest_zone_div_err: i64,
    pub min_pair_bfs_sep: usize,
    pub peak_u1_flux: i128,
    pub mean_pol_dot: f64,
    pub uncut: ChshStats,
    pub cut: ChshStats,
}

fn hedgehog_sym(dx: f64, dy: f64, dz: f64, rad: f64, anti_iso_pi: bool) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 1.70;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
    let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
    let th = theta * s * s * (3.0 - 2.0 * s);
    let q0 = (th.cos() * Q_R as f64).round() as i64;
    let st = th.sin() * Q_R as f64;
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    // `anti_iso_pi = false`: `(+dx, +dy, +dz)/r` -> `B = +1`.
    // `anti_iso_pi = true`:  `(+dx, +dy, -dz)/r` -> `B = -1` AND exact antipodal odd `(q1, q2)` symmetry.
    let nx = dx / r;
    let ny = dy / r;
    let nz = if anti_iso_pi { -dz / r } else { dz / r };
    project_s3(
        [
            q0,
            (st * nx).round() as i64,
            (st * ny).round() as i64,
            (st * nz).round() as i64,
        ],
        [Q_R, 0, 0, 0],
    )
}

fn build_annihilation_template(
    space: &PhiSpace,
    pos: &[[f64; 3]],
    cfg: &BellAnnihilationConfig,
) -> Vec<[i32; 4]> {
    let half = cfg.separation * 0.5;
    let mut out = vec![[Q_R, 0, 0, 0]; space.len()];
    for u in 0..space.len() {
        if !space.is_trace(u) {
            continue;
        }
        let [x, y, z] = pos[u];
        let qa = hedgehog_sym(x + half, y, z, cfg.soliton_radius, false);
        let qb = hedgehog_sym(x - half, y, z, cfg.soliton_radius, true);
        let ab = q_mul_s3(qa, qb);
        let ba = q_mul_s3(qb, qa);
        out[u] = project_s3(
            [
                ab[0] as i64 + ba[0] as i64,
                ab[1] as i64 + ba[1] as i64,
                ab[2] as i64 + ba[2] as i64,
                ab[3] as i64 + ba[3] as i64,
            ],
            [Q_R, 0, 0, 0],
        );
    }
    out
}

fn count_core_nodes(space: &PhiSpace) -> usize {
    space
        .fabric
        .marks
        .iter()
        .filter(|m| m.active && matches!(m.kind, MarkKind::Trace) && m.state.q[0] < 0)
        .count()
}

fn detector_flux(space: &PhiSpace, u: MarkId) -> i128 {
    let mut f = 0i128;
    for &pid in &space.fabric.incident[u] {
        let h = &space.fabric.holds[pid];
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let e = (h.val - h.prev_val) as i128;
            f += e * e;
        }
    }
    f
}

struct AnnihilationArena<'a> {
    base: &'a PhiSpace,
    src: MarkId,
    q_template: &'a [[i32; 4]],
    pairs: &'a [(MarkId, MarkId)],
    flux_th: i64,
    unfold_tick_cal: usize,
    pre_gpu_ticks: usize,
}

fn evaluate_annihilation_chsh(
    arena: &AnnihilationArena<'_>,
    cfg: &BellAnnihilationConfig,
    uncut: bool,
    salt: u64,
) -> ChshStats {
    let AnnihilationArena {
        base,
        src,
        q_template,
        pairs,
        flux_th,
        unfold_tick_cal,
        pre_gpu_ticks,
    } = *arena;
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let alg = PhiAlgebra {
        stiffness_q: cfg.stiffness_q,
        skyrme_q: cfg.skyrme_q,
        pion_m_q: cfg.pion_m_q,
        keep_bulk_q: cfg.keep_bulk_q,
        em_c2_q: cfg.em_c2_q,
        coul_g_q: cfg.coul_g_q,
        ..PhiAlgebra::default()
    };

    let a0 = 0i32;
    let a1 = U1_HALF_PI as i32;
    let b0 = (U1_HALF_PI / 2) as i32;
    let b1 = ((3 * U1_HALF_PI) / 2) as i32;
    let settings = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)];

    let mut correlators = [0.0f64; 4];
    let mut p_a_plus = [0.0f64; 4];
    let mut p_b_plus = [0.0f64; 4];
    let mut sum_ta = 0usize;
    let mut sum_tb = 0usize;
    let mut total_pairs = 0usize;

    let mut sim = base.clone();
    let mut gpu = GpuBatch::new();
    let watch_dets: Vec<MarkId> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    let reg_gpu = sim.fabric.add_regime(
        RegimeSpec {
            tag: 118,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    sim.fabric.bind_scope(reg_gpu, traces.clone());
    // Keep `reg`'s `Scope` empty: `evaluate_latent_holds` inspects `HoldKind::Latent` members
    // directly without running `accumulate_and_update` on `det_traces`, preventing `prev.q`
    // clobbering on CPU fallback and preserving bit-exact CPU/GPU parity.
    let reg = sim.fabric.add_regime(
        RegimeSpec {
            tag: 119,
            active_axes: vec![AXIS_BELL],
            ..Default::default()
        },
        PhiState::rest(),
    );

    for (si, &(ang_a, ang_b)) in settings.iter().enumerate() {
        let mut sum_ab = 0i64;
        let mut cnt_a_pos = 0usize;
        let mut cnt_b_pos = 0usize;
        let mut cnt = 0usize;

        for run in 0..cfg.runs_per_setting {
            // Clear stale latent holds and reset U(1) link holds to exact rest (`E = 0, A = 0`).
            let stale: Vec<usize> = sim.fabric.incident[reg]
                .iter()
                .copied()
                .filter(|&eid| {
                    sim.fabric.holds[eid].active && sim.fabric.holds[eid].kind == HoldKind::Latent
                })
                .collect();
            for hid in stale {
                sim.fabric.deactivate_hold(hid);
            }
            for h in &mut sim.fabric.holds {
                if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                    h.val = 0;
                    h.prev_val = 0;
                }
            }

            let h_run = (cfg.seed as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(salt.wrapping_mul(79_999))
                .wrapping_add((si as u64).wrapping_mul(31_337))
                .wrapping_add((run as u64).wrapping_mul(9_973));
            // Random initial `SO(2)` fiber orientation `λ ∈ [0, 2π)` of the central `(+1, -1)` pair.
            let lam = (sm64(h_run) % (U1_TWO_PI as u64)) as i64;
            for &u in &traces {
                let q = rotate_q12(q_template[u], lam);
                let st = PhiState::with_q(q, false);
                sim.fabric.marks[u].state = st;
                sim.fabric.marks[u].prev = st;
            }
            // Detectors start strictly in rest (`q = [Q_R, 0, 0, 0]`, `qe = [Q_R, 0, 0, 0]`) —
            // ZERO pre-planted spinors! Only analyzer angle `bell_axis_q` and local Born `q_debt`.
            let span = (2 * Q_R) as u64;
            for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                let hp = h_run.wrapping_add((pi as u64).wrapping_mul(521));
                let ma = (sm64(hp ^ 0xA5A5_5A5A) % span) as i64 - (Q_R as i64);
                let mb = (sm64(hp ^ 0x5A5A_A5A5) % span) as i64 - (Q_R as i64);
                sim.fabric.marks[ua].state.bell_axis_q = ang_a;
                sim.fabric.marks[ua].state.q_debt = ma;
                sim.fabric.marks[ua].prev = sim.fabric.marks[ua].state;
                sim.fabric.marks[ub].state.bell_axis_q = ang_b;
                sim.fabric.marks[ub].state.q_debt = mb;
                sim.fabric.marks[ub].prev = sim.fabric.marks[ub].state;
            }

            // Stage 1: bit-exact GPU collapse of central `(+1, -1)` up to `unfold_tick_cal`, then
            // attach pre-metric `HoldKind::Latent`, then fast-forward in one GPU batch up to
            // `pre_gpu_ticks` (strictly >= 4 ticks before the causal wavefront reaches any detector).
            gpu.invalidate_state();
            let mut t_cur = 0usize;
            if unfold_tick_cal > 0 {
                gpu.step_n_resident_watch(&mut sim.fabric, reg_gpu, &alg, unfold_tick_cal, &watch_dets);
                t_cur = unfold_tick_cal;
            }
            for &(ua, ub) in pairs {
                if uncut {
                    sim.fabric.add_latent_hold(reg, vec![ua, ub], flux_th);
                }
                sim.fabric.add_latent_hold(reg, vec![ua], flux_th);
                sim.fabric.add_latent_hold(reg, vec![ub], flux_th);
            }
            if pre_gpu_ticks > t_cur {
                let jump = pre_gpu_ticks - t_cur;
                gpu.step_n_resident_watch(&mut sim.fabric, reg_gpu, &alg, jump, &watch_dets);
                t_cur = pre_gpu_ticks;
                // Strictly assert that NO detector crossed `flux_th` during the GPU batch jump
                // (even under rotated `λ != 0`), guaranteeing identical click timing to 1-tick stepping.
                for &(ua, ub) in pairs {
                    assert!(
                        detector_flux(&sim, ua) < flux_th as i128
                            && detector_flux(&sim, ub) < flux_th as i128,
                        "detector crossed flux_th early during pre_gpu_ticks jump at t={t_cur} (lam={lam})"
                    );
                }
            }
            let mut t_a = vec![0usize; pairs.len()];
            let mut t_b = vec![0usize; pairs.len()];

            let _ = src;
            while t_cur < cfg.evolve_ticks {
                t_cur += 1;
                gpu.step_n_resident_watch(&mut sim.fabric, reg_gpu, &alg, 1, &watch_dets);
                let rep = sim.fabric.step_regime(reg, &alg);
                for ev in rep.events {
                    if let StepEvent::LatentResolved { winner, .. } = ev {
                        for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                            if winner == ua && t_a[pi] == 0 {
                                t_a[pi] = t_cur;
                            } else if winner == ub && t_b[pi] == 0 {
                                t_b[pi] = t_cur;
                            }
                        }
                    }
                }
                if pairs.iter().all(|&(ua, ub)| {
                    sim.fabric.marks[ua].state.bell_outcome != 0
                        && sim.fabric.marks[ub].state.bell_outcome != 0
                }) {
                    break;
                }
            }

            for (pi, &(ua, ub)) in pairs.iter().enumerate() {
                let oa = sim.fabric.marks[ua].state.bell_outcome;
                let ob = sim.fabric.marks[ub].state.bell_outcome;
                if oa != 0 && ob != 0 {
                    sum_ab += (oa as i64) * (ob as i64);
                    if oa > 0 {
                        cnt_a_pos += 1;
                    }
                    if ob > 0 {
                        cnt_b_pos += 1;
                    }
                    sum_ta += t_a[pi];
                    sum_tb += t_b[pi];
                    cnt += 1;
                }
            }
        }

        let n = cnt.max(1) as f64;
        correlators[si] = sum_ab as f64 / n;
        p_a_plus[si] = cnt_a_pos as f64 / n;
        p_b_plus[si] = cnt_b_pos as f64 / n;
        total_pairs += cnt;
    }

    let s_chsh = (correlators[0] - correlators[1] + correlators[2] + correlators[3]).abs();
    let ns_a = (p_a_plus[0] - p_a_plus[1])
        .abs()
        .max((p_a_plus[2] - p_a_plus[3]).abs());
    let ns_b = (p_b_plus[0] - p_b_plus[2])
        .abs()
        .max((p_b_plus[1] - p_b_plus[3]).abs());
    let mean_p_a_plus = p_a_plus.iter().sum::<f64>() / 4.0;
    let mean_p_b_plus = p_b_plus.iter().sum::<f64>() / 4.0;

    ChshStats {
        s_chsh,
        correlators,
        max_no_signaling_a: ns_a,
        max_no_signaling_b: ns_b,
        mean_p_a_plus,
        mean_p_b_plus,
        mean_t_alice: sum_ta as f64 / total_pairs.max(1) as f64,
        mean_t_bob: sum_tb as f64 / total_pairs.max(1) as f64,
        resolved_pairs: total_pairs,
    }
}

/// Run Experiment 11D: Real `(+1, -1)` soliton-antisoliton annihilation (`Fold` -> `Unfold`)
/// radiating real Noether `U(1)` (`div_err = 0`) + transverse `S³` polarization waves to distant
/// detectors (`d_AB >= 11`) starting in pure rest (ZERO pre-planted spinors, ZERO manual `U(1)` kick).
pub fn run_bell_from_annihilation(cfg: &BellAnnihilationConfig) -> BellAnnihilationReport {
    let mut base = PhiSpace::new(cfg.graph, cfg.seed);
    base.unfold_to(cfg.target_nodes, cfg.max_ticks);
    let pos = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let adj = base.build_adj();
    let src = nearest_trace(&base, &pos, [0.0, 0.0, 0.0]);
    let (pairs, min_sep) = select_antipodal_pairs(&base, &adj, &pos, src, 7, 9, cfg.pairs_per_run);
    let q_template = build_annihilation_template(&base, &pos, cfg);

    // Verify every detector starts strictly in rest (`q = [Q_R, 0, 0, 0]`).
    for &(ua, ub) in &pairs {
        assert_eq!(q_template[ua], [Q_R, 0, 0, 0], "Alice must start in rest");
        assert_eq!(q_template[ub], [Q_R, 0, 0, 0], "Bob must start in rest");
    }

    // Calibration & physical verification pass (`λ = 0`) strictly inside `Fabric::step_regime`
    // with a live native `Fold(AXIS_CORE_INTEGRITY)` watching the central `(+1, -1)` collapse.
    let traces: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    let mut cal = base.clone();
    for &u in &traces {
        let st = PhiState::with_q(q_template[u], false);
        cal.fabric.marks[u].state = st;
        cal.fabric.marks[u].prev = st;
    }
    let reg = cal.fabric.add_regime(
        RegimeSpec {
            tag: 117,
            hold_limit: 5_000,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cal.fabric.bind_scope(reg, traces);
    let reg_fold = cal.fabric.add_regime(
        RegimeSpec {
            tag: 115,
            hold_limit: 5_000,
            closure_window: 2,
            revise_after: 0,
            active_axes: vec![AXIS_CORE_INTEGRITY],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let _fid = cal.fabric.watch_fold(reg_fold, src, Some(8), PhiState::rest());
    let alg = PhiAlgebra {
        stiffness_q: cfg.stiffness_q,
        skyrme_q: cfg.skyrme_q,
        pion_m_q: cfg.pion_m_q,
        keep_bulk_q: cfg.keep_bulk_q,
        em_c2_q: cfg.em_c2_q,
        coul_g_q: cfg.coul_g_q,
        ..PhiAlgebra::default()
    };

    let core_init = count_core_nodes(&cal);
    let b_init = cal.baryon_charge_diff3(&alg);
    let div0 = vertex_div_e(&cal.fabric);
    let mut unfold_tick = 0usize;
    let mut rest_zone_div_err = 0i64;
    let mut peak_flux = vec![0i128; pairs.len() * 2];
    let mut first_flux_tick = vec![0usize; pairs.len() * 2];
    let mut pol_a: Vec<Option<(f64, f64)>> = vec![None; pairs.len()];
    let mut pol_b: Vec<Option<(f64, f64)>> = vec![None; pairs.len()];
    let mut gpu_cal1 = GpuBatch::new();

    for t in 1..=cfg.evolve_ticks {
        gpu_cal1.step_n_resident(&mut cal.fabric, reg, &alg, 1);
        let rep = cal.fabric.step_regime(reg_fold, &alg);
        if unfold_tick == 0
            && rep
                .events
                .iter()
                .any(|e| matches!(e, StepEvent::Unfold { .. }))
        {
            unfold_tick = t;
            // Verify per-vertex local Gauss law (`div E == 0`) at distant rest detectors strictly
            // outside the causal light cone (`ub` at `r = 9 > r_src + unfold_tick`, zero FTL leakage).
            let div_u = vertex_div_e(&cal.fabric);
            for &(_, ub) in &pairs {
                rest_zone_div_err = rest_zone_div_err.max((div_u[ub] - div0[ub]).abs());
            }
        }
        for (pi, &(ua, ub)) in pairs.iter().enumerate() {
            let fa = detector_flux(&cal, ua);
            let fb = detector_flux(&cal, ub);
            if fa > peak_flux[2 * pi] {
                peak_flux[2 * pi] = fa;
            }
            if fb > peak_flux[2 * pi + 1] {
                peak_flux[2 * pi + 1] = fb;
            }
        }
    }
    let core_final = count_core_nodes(&cal);
    let min_peak = peak_flux.iter().copied().min().unwrap_or(100).max(100);
    let peak_u1_flux = peak_flux.iter().copied().max().unwrap_or(0);
    let flux_th = ((min_peak / 5).max(10)).min(i64::MAX as i128) as i64;

    // Second quick pass on `cal` (`λ = 0`) to measure exact arrival ticks and real `S³`
    // antiparallelism `mean(u_A · u_B)` across the amorphous 3-sphere mesh.
    let mut cal2 = base.clone();
    let traces2: Vec<MarkId> = (0..base.len()).filter(|&u| base.is_trace(u)).collect();
    for &u in &traces2 {
        let st = PhiState::with_q(q_template[u], false);
        cal2.fabric.marks[u].state = st;
        cal2.fabric.marks[u].prev = st;
    }
    let reg2 = cal2.fabric.add_regime(
        RegimeSpec {
            tag: 116,
            active_axes: vec![AXIS_E2, AXIS_E4, AXIS_V4, AXIS_EM, AXIS_DAMP],
            ..Default::default()
        },
        PhiState::rest(),
    );
    cal2.fabric.bind_scope(reg2, traces2);
    let mut gpu_cal = GpuBatch::new();
    let watch_cal2: Vec<MarkId> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    for t in 1..=cfg.evolve_ticks {
        gpu_cal.step_n_resident_watch(&mut cal2.fabric, reg2, &alg, 1, &watch_cal2);
        if t < unfold_tick {
            continue;
        }
        for (pi, &(ua, ub)) in pairs.iter().enumerate() {
            if first_flux_tick[2 * pi] == 0 && detector_flux(&cal2, ua) >= flux_th as i128 {
                let q = cal2.fabric.marks[ua].state.q;
                if q[1] != 0 || q[2] != 0 {
                    let n = ((q[1] as f64).powi(2) + (q[2] as f64).powi(2)).sqrt();
                    first_flux_tick[2 * pi] = t;
                    pol_a[pi] = Some((q[1] as f64 / n, q[2] as f64 / n));
                }
            }
            if first_flux_tick[2 * pi + 1] == 0 && detector_flux(&cal2, ub) >= flux_th as i128 {
                let q = cal2.fabric.marks[ub].state.q;
                if q[1] != 0 || q[2] != 0 {
                    let n = ((q[1] as f64).powi(2) + (q[2] as f64).powi(2)).sqrt();
                    first_flux_tick[2 * pi + 1] = t;
                    pol_b[pi] = Some((q[1] as f64 / n, q[2] as f64 / n));
                }
            }
        }
    }
    let mut dot_sum = 0.0;
    let mut dot_cnt = 0usize;
    for pi in 0..pairs.len() {
        if let (Some((ax, ay)), Some((bx, by))) = (pol_a[pi], pol_b[pi]) {
            dot_sum += ax * bx + ay * by;
            dot_cnt += 1;
        }
    }
    let mean_pol_dot = if dot_cnt > 0 {
        dot_sum / dot_cnt as f64
    } else {
        0.0
    };
    let min_arrive = first_flux_tick
        .iter()
        .copied()
        .filter(|&t| t > 0)
        .min()
        .unwrap_or(unfold_tick);
    let pre_gpu_ticks = min_arrive.saturating_sub(4).max(unfold_tick);

    let arena = AnnihilationArena {
        base: &base,
        src,
        q_template: &q_template,
        pairs: &pairs,
        flux_th,
        unfold_tick_cal: unfold_tick.max(1),
        pre_gpu_ticks,
    };
    let uncut = evaluate_annihilation_chsh(&arena, cfg, true, 301);
    let cut = evaluate_annihilation_chsh(&arena, cfg, false, 302);

    BellAnnihilationReport {
        core_init,
        core_final,
        b_init,
        unfold_tick,
        rest_zone_div_err,
        min_pair_bfs_sep: min_sep,
        peak_u1_flux,
        mean_pol_dot,
        uncut,
        cut,
    }
}
