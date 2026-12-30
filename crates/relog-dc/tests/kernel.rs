//! Kernel tests for `relog-dc v0.1.0` over integer tuples `[i64; 4]`:
//! - `check_algebra_axioms` (rest, symmetry, monoid associativity/commutativity, degeneracy,
//!   and permutation antisymmetry across `diff2`, `diff3`, and `diff_k` for `p = 4`)
//! - `Split`, `preserve_diff2`, `Merge` (with `Fold` anchor redirect & triple dedup), `diff4` (`k = 5`)
//! - Retention `prev` inertia & `FoldSummary::max_retention_diff`
//! - Dynamic `Fold`, recursive `Lift`, top-down `Unfold`, `Revise`

use relog_dc::{
    AxisId, DistinctionAlgebra, Fabric, FoldSummary, HoldCoupling, Projection, RegimeSpec,
    Remainder, StepEvent, check_algebra_axioms,
};

const AX_MAIN: AxisId = 1;
const AX_HIDDEN: AxisId = 2;
const AX_DIFF_HIGH: AxisId = 3;
const AX_RETENTION: AxisId = 4;
const AX_DROP_ORTHO: AxisId = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IntQuad {
    v: [i64; 4],
}

impl IntQuad {
    fn new(a: i64, b: i64, c: i64, d: i64) -> Self {
        Self { v: [a, b, c, d] }
    }
}

#[inline]
fn det3(a: [i64; 3], b: [i64; 3], c: [i64; 3]) -> i64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[inline]
fn det4(a: [i64; 4], b: [i64; 4], c: [i64; 4], d: [i64; 4]) -> i64 {
    let c0 = det3([b[1], b[2], b[3]], [c[1], c[2], c[3]], [d[1], d[2], d[3]]);
    let c1 = det3([b[0], b[2], b[3]], [c[0], c[2], c[3]], [d[0], d[2], d[3]]);
    let c2 = det3([b[0], b[1], b[3]], [c[0], c[1], c[3]], [d[0], d[1], d[3]]);
    let c3 = det3([b[0], b[1], b[2]], [c[0], c[1], c[2]], [d[0], d[1], d[2]]);
    a[0] * c0 - a[1] * c1 + a[2] * c2 - a[3] * c3
}

#[derive(Clone, Copy, Debug, Default)]
struct ToyAlgebra;

impl DistinctionAlgebra<IntQuad> for ToyAlgebra {
    type Diff = [i64; 4];

    fn zero_diff(&self) -> [i64; 4] {
        [0; 4]
    }

    fn diff1(
        &self,
        origin: &IntQuad,
        peer: &IntQuad,
        axes: &[AxisId],
    ) -> ([i64; 4], AxisId, i64) {
        let d = [
            peer.v[0] - origin.v[0],
            peer.v[1] - origin.v[1],
            peer.v[2] - origin.v[2],
            peer.v[3] - origin.v[3],
        ];
        let mag = if axes.contains(&AX_HIDDEN) {
            d[0].abs() + d[1].abs() + d[2].abs() + d[3].abs()
        } else {
            d[0].abs()
        };
        let axis = if axes.contains(&AX_HIDDEN) && d[1].abs() > d[0].abs() {
            AX_HIDDEN
        } else {
            AX_MAIN
        };
        (d, axis, mag)
    }

    fn diff2(&self, d1: &[i64; 4], d2: &[i64; 4], _axes: &[AxisId]) -> ([i64; 4], i64) {
        let cross = (d1[0] * d2[1] - d1[1] * d2[0]).abs()
            + (d1[0] * d2[2] - d1[2] * d2[0]).abs()
            + (d1[1] * d2[2] - d1[2] * d2[1]).abs();
        ([0; 4], cross)
    }

    fn diff3(
        &self,
        _origin: &IntQuad,
        d1: &[i64; 4],
        d2: &[i64; 4],
        d3: &[i64; 4],
        axes: &[AxisId],
    ) -> i64 {
        if !axes.contains(&AX_DIFF_HIGH) {
            return 0;
        }
        det3(
            [d1[0], d1[1], d1[2]],
            [d2[0], d2[1], d2[2]],
            [d3[0], d3[1], d3[2]],
        )
    }

    fn diff_k(&self, origin: &IntQuad, diffs: &[[i64; 4]], axes: &[AxisId]) -> i64 {
        match diffs.len() {
            2 => self.diff2(&diffs[0], &diffs[1], axes).1,
            3 => self.diff3(origin, &diffs[0], &diffs[1], &diffs[2], axes),
            4 if axes.contains(&AX_DIFF_HIGH) => det4(diffs[0], diffs[1], diffs[2], diffs[3]),
            _ => 0,
        }
    }

    fn accum_diff(&self, acc: &mut [i64; 4], delta: &[i64; 4]) {
        for c in 0..4 {
            acc[c] += delta[c];
        }
    }

    fn apply_step(
        &self,
        cur: &IntQuad,
        prev: &IntQuad,
        net_d1: &[i64; 4],
        _net_d2: &[i64; 4],
        degree: usize,
        axes: &[AxisId],
    ) -> IntQuad {
        if degree == 0 || !axes.contains(&AX_MAIN) {
            return *cur;
        }
        let den = 4 * degree as i64;
        if axes.contains(&AX_RETENTION) {
            // Discrete Verlet inertia from `prev` retention (no velocity field in `IntQuad`).
            return IntQuad {
                v: [
                    cur.v[0] + (cur.v[0] - prev.v[0]) + net_d1[0] / den,
                    cur.v[1] + (cur.v[1] - prev.v[1]) + net_d1[1] / den,
                    cur.v[2] + (cur.v[2] - prev.v[2]) + net_d1[2] / den,
                    cur.v[3] + (cur.v[3] - prev.v[3]) + net_d1[3] / den,
                ],
            };
        }
        IntQuad {
            v: [
                cur.v[0] + net_d1[0] / den,
                cur.v[1] + net_d1[1] / den,
                cur.v[2] + net_d1[2] / den,
                cur.v[3] + net_d1[3] / den,
            ],
        }
    }

    fn mediate_split(&self, locus: &[&IntQuad], _rem: &Remainder, axes: &[AxisId]) -> IntQuad {
        let a = locus[0];
        let b = locus.get(1).copied().unwrap_or(a);
        if axes.contains(&AX_DROP_ORTHO) {
            return IntQuad::new((a.v[0] + b.v[0]) / 2, 0, 0, 0);
        }
        IntQuad {
            v: [
                (a.v[0] + b.v[0]) / 2,
                (a.v[1] + b.v[1]) / 2,
                (a.v[2] + b.v[2]) / 2,
                (a.v[3] + b.v[3]) / 2,
            ],
        }
    }

    fn merge_traces(&self, kept: &IntQuad, dropped: &IntQuad) -> IntQuad {
        IntQuad {
            v: [
                (kept.v[0] + dropped.v[0]) / 2,
                (kept.v[1] + dropped.v[1]) / 2,
                (kept.v[2] + dropped.v[2]) / 2,
                (kept.v[3] + dropped.v[3]) / 2,
            ],
        }
    }

    fn project_invariant(
        &self,
        members: &[&IntQuad],
        metrics: &FoldSummary,
        axes: &[AxisId],
    ) -> Projection {
        if axes.contains(&AX_RETENTION) {
            return Projection {
                invariant: if metrics.max_retention_diff == 0 { 1 } else { 0 },
                axis: AX_RETENTION,
                magnitude: metrics.max_retention_diff,
            };
        }
        if axes.contains(&AX_DIFF_HIGH) {
            return Projection {
                invariant: metrics.diff3_total + metrics.diff_high_total,
                axis: AX_DIFF_HIGH,
                magnitude: 0,
            };
        }
        let max_0 = members.iter().map(|m| m.v[0]).max().unwrap_or(0);
        let min_0 = members.iter().map(|m| m.v[0]).min().unwrap_or(0);
        let spread_0 = max_0 - min_0;
        if axes.contains(&AX_HIDDEN) {
            let max_1 = members.iter().map(|m| m.v[1]).max().unwrap_or(0);
            let min_1 = members.iter().map(|m| m.v[1]).min().unwrap_or(0);
            let spread_1 = max_1 - min_1;
            let p = spread_0.max(spread_1);
            let ax = if spread_1 > spread_0 {
                AX_HIDDEN
            } else {
                AX_MAIN
            };
            return Projection {
                invariant: max_0 + max_1,
                axis: ax,
                magnitude: p,
            };
        }
        Projection {
            invariant: max_0,
            axis: AX_MAIN,
            magnitude: spread_0,
        }
    }

    fn lift_state(
        &self,
        members: &[&IntQuad],
        _proj: &Projection,
        _axes: &[AxisId],
    ) -> Option<IntQuad> {
        let mut s = [0i64; 4];
        for m in members {
            for c in 0..4 {
                s[c] += m.v[c];
            }
        }
        let n = members.len().max(1) as i64;
        Some(IntQuad::new(s[0] / n, s[1] / n, s[2] / n, s[3] / n))
    }
}

#[test]
fn kernel_algebra_axioms_and_diff4_k5() {
    let alg = ToyAlgebra;
    let samples = [
        IntQuad::new(0, 0, 0, 0),
        IntQuad::new(2, 0, 0, 0),
        IntQuad::new(0, 3, 0, 0),
        IntQuad::new(0, 0, 5, 0),
        IntQuad::new(0, 0, 0, 7),
    ];
    check_algebra_axioms(&alg, &samples, &[AX_MAIN, AX_HIDDEN, AX_DIFF_HIGH])
        .expect("ToyAlgebra must satisfy every DC axiom through diff4");

    // Verify 5-ary holding (`k = 5`, `diff4`) evaluates inside `Fabric` & `FoldSummary`.
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let ids: Vec<usize> = samples.iter().map(|&s| fab.add_trace(s)).collect();
    fab.add_hold(ids.clone());
    let reg = fab.add_regime(
        RegimeSpec {
            tag: 1,
            closure_window: 1,
            active_axes: vec![AX_DIFF_HIGH],
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, ids.clone());
    let fold = fab.watch_fold(reg, ids[0], None, IntQuad::default());
    let rep = fab.step_regime(reg, &alg);
    // 4x4 determinant of diag(2, 3, 5, 7) = 210.
    assert_eq!(rep.diff_high_total, 210);
    assert!(fab.fold_view(fold).unwrap().closed);
    assert_eq!(fab.fold_view(fold).unwrap().invariant, 210);
}

#[test]
fn kernel_split_merge_and_diff2_guard() {
    let alg = ToyAlgebra;
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let a = fab.add_trace(IntQuad::new(0, 0, 0, 0));
    let b = fab.add_trace(IntQuad::new(100, 0, 0, 0));
    let c = fab.add_trace(IntQuad::new(0, 100, 0, 0));
    fab.add_hold(vec![a, b]);
    fab.add_hold(vec![b, c]);
    fab.add_hold(vec![c, a]);
    fab.add_hold(vec![a, b, c]);

    let reg = fab.add_regime(
        RegimeSpec {
            tag: 1,
            hold_limit: 20,
            active_axes: vec![AX_MAIN],
            allow_split: true,
            preserve_diff2: true,
            split_cap: 1,
            record_remainders: true,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, vec![a, b, c]);
    let rep = fab.step_regime(reg, &alg);
    assert!(rep.events.iter().any(|e| matches!(e, StepEvent::Split { .. })));
    assert!(!rep.active_remainders.is_empty());
    assert_eq!(fab.active_trace_count(), 4);
    assert_eq!(fab.active_hold_count(3), 2);

    // A mediator that drops the orthogonal component shrinks `diff2` below the 9/10 guard,
    // so `preserve_diff2` must block the split and leave the triple intact.
    let mut fb: Fabric<IntQuad> = Fabric::new();
    let ba = fb.add_trace(IntQuad::new(0, 100, 0, 0));
    let bb = fb.add_trace(IntQuad::new(100, 100, 0, 0));
    let bc = fb.add_trace(IntQuad::new(50, 0, 0, 0));
    fb.add_hold(vec![ba, bb]);
    fb.add_hold(vec![bb, bc]);
    fb.add_hold(vec![bc, ba]);
    fb.add_hold(vec![ba, bb, bc]);
    let reg_b = fb.add_regime(
        RegimeSpec {
            tag: 2,
            hold_limit: 60,
            active_axes: vec![AX_MAIN, AX_DROP_ORTHO],
            allow_split: true,
            preserve_diff2: true,
            split_cap: 2,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fb.bind_scope(reg_b, vec![ba, bb, bc]);
    let rb = fb.step_regime(reg_b, &alg);
    assert!(rb.events.iter().any(|e| matches!(
        e,
        StepEvent::SplitBlockedDiff2 {
            diff2_before,
            diff2_after,
            ..
        } if *diff2_before > 0 && *diff2_after * 10 < *diff2_before * 9
    )));
    assert!(!rb.events.iter().any(|e| matches!(e, StepEvent::Split { .. })));
    assert_eq!(fb.active_trace_count(), 3);
    assert_eq!(fb.active_hold_count(3), 1);

    let mut fm: Fabric<IntQuad> = Fabric::new();
    let u = fm.add_trace(IntQuad::new(10, 0, 0, 0));
    let v = fm.add_trace(IntQuad::new(11, 0, 0, 0));
    fm.add_hold(vec![u, v]);
    let reg_m = fm.add_regime(
        RegimeSpec {
            tag: 3,
            hold_limit: 100,
            merge_floor: 5,
            active_axes: vec![AX_MAIN],
            allow_merge: true,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fm.bind_scope(reg_m, vec![u, v]);
    let rm = fm.step_regime(reg_m, &alg);
    assert!(rm.events.iter().any(|e| matches!(e, StepEvent::Merge { .. })));
    assert_eq!(fm.active_trace_count(), 1);
    assert_eq!(fm.background_remainders.len(), 1);
}

#[test]
fn kernel_diff3_signed_orientation() {
    let alg = ToyAlgebra;
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let t0 = fab.add_trace(IntQuad::new(0, 0, 0, 0));
    let t1 = fab.add_trace(IntQuad::new(10, 0, 0, 0));
    let t2 = fab.add_trace(IntQuad::new(0, 10, 0, 0));
    let t3 = fab.add_trace(IntQuad::new(0, 0, 3, 0));
    let e_pos = fab.add_hold(vec![t0, t1, t2, t3]);

    let reg = fab.add_regime(
        RegimeSpec {
            tag: 11,
            active_axes: vec![AX_DIFF_HIGH],
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, vec![t0, t1, t2, t3]);
    assert_eq!(fab.step_regime(reg, &alg).diff3_total, 300);

    // Swapping two members flips the exact sign of `diff3_total`.
    fab.deactivate_hold(e_pos);
    fab.add_hold(vec![t0, t2, t1, t3]);
    assert_eq!(fab.step_regime(reg, &alg).diff3_total, -300);
    assert_eq!(fab.hop_distances(t0)[t0], 0);
}

#[test]
fn kernel_dynamic_fold_recursive_lift_topdown_unfold_and_revise() {
    let alg = ToyAlgebra;
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let a1 = fab.add_trace(IntQuad::new(10, 0, 0, 0));
    let a2 = fab.add_trace(IntQuad::new(10, 0, 0, 0));
    fab.add_hold(vec![a1, a2]);

    let b1 = fab.add_trace(IntQuad::new(10, 0, 0, 0));
    let b2 = fab.add_trace(IntQuad::new(10, 0, 0, 0));
    fab.add_hold(vec![b1, b2]);

    let reg_a = fab.add_regime(
        RegimeSpec {
            tag: 20,
            hold_limit: 2,
            closure_window: 2,
            revise_after: 1,
            active_axes: vec![AX_MAIN],
            ..Default::default()
        },
        IntQuad::default(),
    );
    let reg_b = fab.add_regime(
        RegimeSpec {
            tag: 21,
            hold_limit: 2,
            closure_window: 2,
            revise_after: 1,
            active_axes: vec![AX_MAIN],
            ..Default::default()
        },
        IntQuad::default(),
    );
    let reg_top = fab.add_regime(
        RegimeSpec {
            tag: 22,
            hold_limit: 2,
            closure_window: 2,
            revise_after: 2,
            active_axes: vec![AX_MAIN, AX_HIDDEN],
            ..Default::default()
        },
        IntQuad::default(),
    );

    let v_a = fab.watch_fold(reg_a, a1, None, IntQuad::default());
    let v_b = fab.watch_fold(reg_b, b1, None, IntQuad::default());
    fab.add_hold(vec![v_a, v_b]);
    fab.bind_scope(reg_top, vec![v_a, v_b]);
    let fold_top = fab.watch_fold(reg_top, v_a, None, IntQuad::default());

    for _ in 0..2 {
        fab.step_regime(reg_a, &alg);
        fab.step_regime(reg_b, &alg);
    }
    assert!(fab.fold_view(v_a).unwrap().closed);
    assert!(fab.fold_view(v_b).unwrap().closed);
    for _ in 0..2 {
        fab.step_regime(reg_top, &alg);
    }
    assert!(fab.fold_view(fold_top).unwrap().closed);

    fab.marks[b1].state.v[1] = 50;
    fab.marks[b2].state.v[1] = 50;
    fab.step_regime(reg_b, &alg);
    assert!(fab.fold_view(v_b).unwrap().closed);
    assert_eq!(fab.marks[v_b].state.v[1], 50);

    let r_top = fab.step_regime(reg_top, &alg);
    assert!(r_top
        .events
        .iter()
        .any(|e| matches!(e, StepEvent::Unfold { folded, .. } if *folded == v_b)));
    assert!(r_top.events.iter().any(|e| matches!(
        e,
        StepEvent::RegimeRevised {
            regime,
            promoted_axis: AX_HIDDEN,
            ..
        } if *regime == reg_b
    )));
    assert!(fab.regime_spec(reg_b).unwrap().has_axis(AX_HIDDEN));
    assert!(!fab.fold_view(fold_top).unwrap().closed);
}

#[test]
fn kernel_retention_inertia_and_fold_motion() {
    let alg = ToyAlgebra;
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let a = fab.add_trace(IntQuad::new(0, 0, 0, 0));
    let b = fab.add_trace(IntQuad::new(100, 0, 0, 0));
    fab.add_hold(vec![a, b]);

    let reg = fab.add_regime(
        RegimeSpec {
            tag: 30,
            hold_limit: 5,
            closure_window: 1,
            active_axes: vec![AX_MAIN, AX_RETENTION],
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, vec![a, b]);
    let fold = fab.watch_fold(reg, a, None, IntQuad::default());

    // Step 1: `a` moves from 0 -> 25 (`prev = 0`), `b` moves 100 -> 75 (`prev = 100`).
    fab.step_regime(reg, &alg);
    assert_eq!(fab.marks[a].state.v[0], 25);
    assert_eq!(fab.marks[b].state.v[0], 75);
    // Still moving (`max_retention_diff == 25 > 5`), so Fold stays open.
    assert!(!fab.fold_view(fold).unwrap().closed);

    // Step 2: retention inertia `(cur - prev) = +25` carries `a` past the midpoint (`25 + 25 + 12 = 62`).
    // Without `prev`, `a` would not overshoot the midpoint 50.
    fab.step_regime(reg, &alg);
    assert!(fab.marks[a].state.v[0] > 50);
    assert!(fab.marks[b].state.v[0] < 50);
}

#[test]
fn kernel_merge_fold_anchor_and_triple_dedup() {
    let alg = ToyAlgebra;
    // `Merge` dropping a `Fold` anchor `v` must redirect `FoldView.seed` to `u`,
    // record the real `axis`, and deduplicate 3-ary holds.
    let mut fm: Fabric<IntQuad> = Fabric::new();
    let u = fm.add_trace(IntQuad::new(10, 0, 0, 0));
    let v = fm.add_trace(IntQuad::new(11, 0, 0, 0));
    let w = fm.add_trace(IntQuad::new(10, 0, 0, 0));
    let z = fm.add_trace(IntQuad::new(10, 0, 0, 0));
    fm.add_hold(vec![u, v]);
    fm.add_hold(vec![v, w]);
    fm.add_hold(vec![u, w]);
    fm.add_hold(vec![u, w, z]);
    fm.add_hold(vec![v, w, z]); // becomes duplicate `(u, w, z)` on merge

    let reg_m = fm.add_regime(
        RegimeSpec {
            tag: 42,
            hold_limit: 50,
            merge_floor: 5,
            closure_window: 1,
            active_axes: vec![AX_MAIN],
            allow_merge: true,
            merge_cap: 1,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fm.bind_scope(reg_m, vec![u, v, w, z]);
    let fold = fm.watch_fold(reg_m, v, None, IntQuad::default());
    let rm = fm.step_regime(reg_m, &alg);
    assert!(rm.events.iter().any(|e| matches!(e, StepEvent::Merge { dropped, .. } if *dropped == v)));
    let fv = fm.fold_view(fold).unwrap();
    assert_eq!(fv.seed, u);
    assert!(fv.closed);
    assert_eq!(fm.background_remainders[0].axis, AX_MAIN);
    assert_eq!(fm.active_hold_count(3), 1);
}

struct RewireAlgebra;

impl DistinctionAlgebra<IntQuad> for RewireAlgebra {
    type Diff = [i64; 4];

    fn zero_diff(&self) -> Self::Diff {
        [0; 4]
    }

    fn diff1(&self, origin: &IntQuad, peer: &IntQuad, _axes: &[AxisId]) -> (Self::Diff, AxisId, i64) {
        let d = [
            peer.v[0] - origin.v[0],
            peer.v[1] - origin.v[1],
            peer.v[2] - origin.v[2],
            peer.v[3] - origin.v[3],
        ];
        (d, AX_MAIN, d[0].abs())
    }

    fn diff2(&self, _d1: &Self::Diff, _d2: &Self::Diff, _axes: &[AxisId]) -> (Self::Diff, i64) {
        ([0; 4], 0)
    }

    fn accum_diff(&self, acc: &mut Self::Diff, delta: &Self::Diff) {
        for i in 0..4 {
            acc[i] += delta[i];
        }
    }

    fn apply_step(
        &self,
        cur: &IntQuad,
        _prev: &IntQuad,
        _net_d1: &Self::Diff,
        _net_d2: &Self::Diff,
        _degree: usize,
        _axes: &[AxisId],
    ) -> IntQuad {
        // Increment local age stored in `v[2]`.
        IntQuad::new(cur.v[0], cur.v[1], cur.v[2] + 1, cur.v[3])
    }

    fn mediate_split(&self, locus: &[&IntQuad], _rem: &Remainder, _axes: &[AxisId]) -> IntQuad {
        let a = locus[0];
        let b = locus[1];
        IntQuad::new((a.v[0] + b.v[0]) / 2, a.v[1], a.v[2].min(b.v[2]), 0)
    }

    fn mediate_split_prev(
        &self,
        prev_locus: &[&IntQuad],
        med_state: &IntQuad,
        _rem: &Remainder,
        _axes: &[AxisId],
    ) -> IntQuad {
        let a = prev_locus[0];
        let b = prev_locus[1];
        IntQuad::new((a.v[0] + b.v[0]) / 2, med_state.v[1], med_state.v[2], 0)
    }

    fn merge_traces(&self, kept: &IntQuad, dropped: &IntQuad) -> IntQuad {
        IntQuad::new((kept.v[0] + dropped.v[0]) / 2, kept.v[1], kept.v[2], kept.v[3])
    }

    fn allow_merge_pair(
        &self,
        kept_cur: &IntQuad,
        kept_prev: &IntQuad,
        drop_cur: &IntQuad,
        drop_prev: &IntQuad,
        _axes: &[AxisId],
    ) -> bool {
        // Reject merge when retention motion is high (`|cur - prev| > 2`).
        (kept_cur.v[0] - kept_prev.v[0]).abs() <= 2 && (drop_cur.v[0] - drop_prev.v[0]).abs() <= 2
    }

    fn project_invariant(
        &self,
        _members: &[&IntQuad],
        summary: &FoldSummary,
        _axes: &[AxisId],
    ) -> Projection {
        Projection {
            invariant: 0,
            axis: AX_MAIN,
            magnitude: summary.max_diff1,
        }
    }
}

#[test]
fn kernel_split_prev_min_traces_and_retention_guards() {
    let alg = RewireAlgebra;

    // 1. `mediate_split_prev` preserves retention momentum during `Split`.
    let mut fs: Fabric<IntQuad> = Fabric::new();
    let s0 = fs.add_trace(IntQuad::new(0, 0, 0, 0));
    let s1 = fs.add_trace(IntQuad::new(100, 0, 0, 0));
    fs.marks[s0].prev = IntQuad::new(-20, 0, 0, 0);
    fs.marks[s1].prev = IntQuad::new(80, 0, 0, 0);
    fs.add_hold(vec![s0, s1]);
    let reg_s = fs.add_regime(
        RegimeSpec {
            tag: 52,
            hold_limit: 50,
            active_axes: vec![AX_MAIN],
            allow_split: true,
            split_cap: 1,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fs.bind_scope(reg_s, vec![s0, s1]);
    let rs = fs.step_regime(reg_s, &alg);
    let med = rs
        .events
        .iter()
        .find_map(|e| match e {
            StepEvent::Split { mediator, .. } => Some(*mediator),
            _ => None,
        })
        .expect("split fired");
    assert_eq!(fs.marks[med].state.v[0], 50);

    // 2. `min_traces` stops `Merge` at the exact baseline trace count.
    let mut fmin: Fabric<IntQuad> = Fabric::new();
    let a0 = fmin.add_trace(IntQuad::new(10, 0, 0, 0));
    let a1 = fmin.add_trace(IntQuad::new(11, 0, 0, 0));
    let a2 = fmin.add_trace(IntQuad::new(10, 0, 0, 0));
    fmin.add_hold(vec![a0, a1]);
    fmin.add_hold(vec![a1, a2]);
    let reg_min = fmin.add_regime(
        RegimeSpec {
            tag: 54,
            hold_limit: 50,
            merge_floor: 5,
            active_axes: vec![AX_MAIN],
            allow_merge: true,
            merge_cap: 4,
            min_traces: 2,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fmin.bind_scope(reg_min, vec![a0, a1, a2]);
    fmin.step_regime(reg_min, &ToyAlgebra);
    assert_eq!(fmin.active_trace_count(), 2, "min_traces must bound Merge floor");

    // 3. `allow_merge_pair` blocks merging moving traces with high retention velocity.
    let mut fm: Fabric<IntQuad> = Fabric::new();
    let m0 = fm.add_trace(IntQuad::new(10, 0, 0, 0));
    let m1 = fm.add_trace(IntQuad::new(11, 0, 0, 0));
    fm.add_hold(vec![m0, m1]);
    // Use Toy-like moving state via an algebra where apply_step moves v[0] by +10 so |cur-prev|=10 > 2.
    struct FastAlg;
    impl DistinctionAlgebra<IntQuad> for FastAlg {
        type Diff = [i64; 4];
        fn zero_diff(&self) -> Self::Diff { [0; 4] }
        fn diff1(&self, a: &IntQuad, b: &IntQuad, _: &[AxisId]) -> (Self::Diff, AxisId, i64) {
            ([b.v[0] - a.v[0], 0, 0, 0], AX_MAIN, (b.v[0] - a.v[0]).abs())
        }
        fn diff2(&self, _: &Self::Diff, _: &Self::Diff, _: &[AxisId]) -> (Self::Diff, i64) { ([0; 4], 0) }
        fn accum_diff(&self, a: &mut Self::Diff, b: &Self::Diff) { a[0] += b[0]; }
        fn apply_step(&self, cur: &IntQuad, _: &IntQuad, _: &Self::Diff, _: &Self::Diff, _: usize, _: &[AxisId]) -> IntQuad {
            IntQuad::new(cur.v[0] + 10, 0, 0, 0)
        }
        fn mediate_split(&self, l: &[&IntQuad], _: &Remainder, _: &[AxisId]) -> IntQuad { *l[0] }
        fn merge_traces(&self, k: &IntQuad, _: &IntQuad) -> IntQuad { *k }
        fn allow_merge_pair(&self, kc: &IntQuad, kp: &IntQuad, dc: &IntQuad, dp: &IntQuad, _: &[AxisId]) -> bool {
            (kc.v[0] - kp.v[0]).abs() <= 2 && (dc.v[0] - dp.v[0]).abs() <= 2
        }
        fn project_invariant(&self, _: &[&IntQuad], s: &FoldSummary, _: &[AxisId]) -> Projection {
            Projection { invariant: 0, axis: AX_MAIN, magnitude: s.max_diff1 }
        }
    }
    let reg_m = fm.add_regime(
        RegimeSpec {
            tag: 53,
            hold_limit: 50,
            merge_floor: 5,
            active_axes: vec![AX_MAIN],
            allow_merge: true,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fm.bind_scope(reg_m, vec![m0, m1]);
    let rm = fm.step_regime(reg_m, &FastAlg);
    assert!(!rm.events.iter().any(|e| matches!(e, StepEvent::Merge { .. })));
    assert_eq!(fm.active_trace_count(), 2);
}

#[test]
fn kernel_auto_triples_exact_closure_across_split_and_merge() {
    use std::collections::BTreeSet;
    let alg = ToyAlgebra;
    let mut fab: Fabric<IntQuad> = Fabric::with_auto_triples();
    // Build a 6-vertex octahedron-like patch with an overloaded central diagonal (0, 1).
    let ids: Vec<usize> = (0..6)
        .map(|i| fab.add_trace(IntQuad::new(if i == 0 { 0 } else if i == 1 { 100 } else { 50 }, 0, 0, 0)))
        .collect();
    for &(u, v) in &[
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 3), (3, 4), (4, 5), (5, 2),
    ] {
        fab.add_hold(vec![ids[u], ids[v]]);
    }

    let check_closure = |f: &Fabric<IntQuad>| {
        let mut expected = BTreeSet::new();
        let n = f.marks.len();
        for a in 0..n {
            if !f.marks[a].active { continue; }
            for b in (a + 1)..n {
                if !f.marks[b].active || !f.has_pair_hold(a, b) { continue; }
                for c in (b + 1)..n {
                    if !f.marks[c].active { continue; }
                    if f.has_pair_hold(a, c) && f.has_pair_hold(b, c) {
                        expected.insert([a, b, c]);
                    }
                }
            }
        }
        let mut actual = BTreeSet::new();
        let mut count = 0usize;
        for h in &f.holds {
            if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 3 {
                count += 1;
                let mut t = [h.members[0], h.members[1], h.members[2]];
                t.sort_unstable();
                assert!(actual.insert(t), "duplicate 3-ary hold {:?}", t);
            }
        }
        assert_eq!(count, expected.len());
        assert_eq!(actual, expected);
    };

    check_closure(&fab);
    assert_eq!(fab.active_hold_count(3), 12);

    // Split high-tension edge (0, 1) -> mediator inserts and auto_triples closes all child + equatorial triangles.
    let reg = fab.add_regime(
        RegimeSpec {
            tag: 60,
            hold_limit: 20,
            merge_floor: 0,
            active_axes: vec![AX_MAIN],
            allow_split: true,
            split_min_common: 3,
            split_cap: 1,
            max_degree: 24,
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, ids.clone());
    let rs = fab.step_regime(reg, &alg);
    assert!(rs.events.iter().any(|e| matches!(e, StepEvent::Split { .. })));
    check_closure(&fab);

    // Relax states to equal and trigger Merge -> auto_triples keeps closure exact.
    for m in &mut fab.marks {
        m.state = IntQuad::new(50, 0, 0, 0);
        m.prev = m.state;
    }
    if let Some(spec) = fab.regime_spec_mut(reg) {
        spec.allow_split = false;
        spec.allow_merge = true;
        spec.merge_floor = 5;
        spec.merge_cap = 2;
        spec.merge_max_extra = Some(1);
    }
    let rm = fab.step_regime(reg, &alg);
    assert!(rm.events.iter().any(|e| matches!(e, StepEvent::Merge { .. })));
    check_closure(&fab);
}

const AX_HOLD_DYN: AxisId = 77;

struct HoldCurlAlgebra {
    c2_num: i64,
    c2_den: i64,
}

impl DistinctionAlgebra<IntQuad> for HoldCurlAlgebra {
    type Diff = [i64; 4];

    fn zero_diff(&self) -> Self::Diff {
        [0; 4]
    }

    fn diff1(&self, origin: &IntQuad, peer: &IntQuad, _axes: &[AxisId]) -> (Self::Diff, AxisId, i64) {
        let d = [
            peer.v[0] - origin.v[0],
            peer.v[1] - origin.v[1],
            peer.v[2] - origin.v[2],
            peer.v[3] - origin.v[3],
        ];
        (d, AX_MAIN, d[0].abs())
    }

    fn diff2(&self, _d1: &Self::Diff, _d2: &Self::Diff, _axes: &[AxisId]) -> (Self::Diff, i64) {
        ([0; 4], 0)
    }

    fn accum_diff(&self, acc: &mut Self::Diff, delta: &Self::Diff) {
        for i in 0..4 {
            acc[i] += delta[i];
        }
    }

    fn apply_step(
        &self,
        cur: &IntQuad,
        _prev: &IntQuad,
        _net_d1: &Self::Diff,
        _net_d2: &Self::Diff,
        _degree: usize,
        _axes: &[AxisId],
    ) -> IntQuad {
        *cur
    }

    fn enable_hold_dynamics(&self, axes: &[AxisId]) -> bool {
        axes.contains(&AX_HOLD_DYN)
    }

    fn hold_curvature(&self, flux: i64, _flux_prev: i64, axes: &[AxisId]) -> i64 {
        if !axes.contains(&AX_HOLD_DYN) {
            return 0;
        }
        let num = flux * self.c2_num;
        if num >= 0 {
            (num + self.c2_den / 2) / self.c2_den
        } else {
            (num - self.c2_den / 2) / self.c2_den
        }
    }

    fn hold_step(
        &self,
        _u: &IntQuad,
        _u_prev: &IntQuad,
        _v: &IntQuad,
        _v_prev: &IntQuad,
        val: i64,
        prev_val: i64,
        coupling: HoldCoupling,
        axes: &[AxisId],
    ) -> i64 {
        if !axes.contains(&AX_HOLD_DYN) {
            return val;
        }
        let rate = (val - prev_val) - coupling.curl;
        val + rate
    }

    fn mediate_split(&self, locus: &[&IntQuad], _rem: &Remainder, _axes: &[AxisId]) -> IntQuad {
        let a = locus[0];
        let b = locus.get(1).copied().unwrap_or(a);
        IntQuad::new((a.v[0] + b.v[0]) / 2, 0, 0, 0)
    }

    fn merge_traces(&self, kept: &IntQuad, _dropped: &IntQuad) -> IntQuad {
        *kept
    }

    fn project_invariant(
        &self,
        _members: &[&IntQuad],
        summary: &FoldSummary,
        _axes: &[AxisId],
    ) -> Projection {
        Projection {
            invariant: 0,
            axis: AX_HOLD_DYN,
            magnitude: summary.max_diff1,
        }
    }
}

#[test]
fn kernel_hold_retention_curvature_and_exact_gauss() {
    let alg = HoldCurlAlgebra {
        c2_num: 1,
        c2_den: 16,
    };
    let samples = [
        IntQuad::new(0, 0, 0, 0),
        IntQuad::new(10, 0, 0, 0),
        IntQuad::new(20, 5, 0, 0),
        IntQuad::new(-15, 7, 3, 0),
    ];
    check_algebra_axioms(&alg, &samples, &[AX_HOLD_DYN])
        .expect("HoldCurlAlgebra must pass all 8 relog-dc axioms");

    // 7-trace octahedron with center (12 triangles via auto_triples).
    let mut fab: Fabric<IntQuad> = Fabric::with_auto_triples();
    let ids: Vec<usize> = (0..7).map(|i| fab.add_trace(IntQuad::new(i as i64 * 10, 0, 0, 0))).collect();
    let edges = [
        (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
        (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 3), (3, 4), (4, 5), (5, 2),
        (2, 6), (3, 6), (4, 6), (5, 6),
    ];
    for &(u, v) in &edges {
        fab.add_hold(vec![u, v]);
    }
    // Kick electric rate `E = val - prev_val = +10_000` on edge `(0, 6)` -> dipole (+10_000 at 0, -10_000 at 6).
    assert!(fab.set_pair_hold_state(0, 6, 0, -10_000));

    let reg = fab.add_regime(
        RegimeSpec {
            tag: 77,
            active_axes: vec![AX_HOLD_DYN],
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, ids.clone());

    let vertex_div = |f: &Fabric<IntQuad>| -> Vec<i64> {
        let mut div = vec![0i64; 7];
        for h in &f.holds {
            if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
                let (u, v) = (h.members[0], h.members[1]);
                let e = h.val - h.prev_val;
                div[u] += e;
                div[v] -= e;
            }
        }
        div
    };

    let div0 = vertex_div(&fab);
    assert_eq!(div0[0], 10_000);
    assert_eq!(div0[6], -10_000);

    let mut max_flux = 0i64;
    for _ in 0..80 {
        fab.step_regime(reg, &alg);
        // Exact discrete Gauss conservation `div(E)(u, t) == div(E)(u, 0)` bit-for-bit on EVERY vertex!
        assert_eq!(vertex_div(&fab), div0);
        for h in &fab.holds {
            if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 3 {
                let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
                let flux = fab.directed_hold_val(a, b)
                    + fab.directed_hold_val(b, c)
                    + fab.directed_hold_val(c, a);
                max_flux = max_flux.max(flux.abs());
            }
        }
    }
    assert!(max_flux > 1_000, "evolving hold retention must induce nonzero 3-ary holonomy");

    // Verify `Split` preserves exact oriented phase sum `val(u->m) + val(m->v) == val(u->v)`.
    let (h06, s06) = fab.find_oriented_pair_hold(0, 6).unwrap();
    let val_before = s06 * fab.holds[h06].val;
    fab.marks[0].state = IntQuad::new(0, 0, 0, 0);
    fab.marks[6].state = IntQuad::new(100, 0, 0, 0);
    if let Some(spec) = fab.regime_spec_mut(reg) {
        spec.allow_split = true;
        spec.hold_limit = 80;
        spec.split_cap = 1;
        spec.active_axes = vec![AX_MAIN];
    }
    let rs = fab.step_regime(reg, &alg);
    let med = rs
        .events
        .iter()
        .find_map(|e| match *e {
            StepEvent::Split { mediator, .. } => Some(mediator),
            _ => None,
        })
        .expect("edge (0, 6) must split");
    let val_after = fab.directed_hold_val(0, med) + fab.directed_hold_val(med, 6);
    assert_eq!(val_after, val_before, "Split must conserve oriented hold phase sum exactly");
}

struct LatentTestAlgebra;

impl DistinctionAlgebra<IntQuad> for LatentTestAlgebra {
    type Diff = [i64; 4];
    fn zero_diff(&self) -> Self::Diff {
        [0; 4]
    }
    fn diff1(&self, origin: &IntQuad, peer: &IntQuad, _axes: &[AxisId]) -> (Self::Diff, AxisId, i64) {
        let d = peer.v[0] - origin.v[0];
        ([d, 0, 0, 0], AX_MAIN, d.abs())
    }
    fn diff2(&self, _d1: &Self::Diff, _d2: &Self::Diff, _axes: &[AxisId]) -> (Self::Diff, i64) {
        ([0; 4], 0)
    }
    fn accum_diff(&self, acc: &mut Self::Diff, delta: &Self::Diff) {
        acc[0] += delta[0];
    }
    fn apply_step(
        &self,
        cur: &IntQuad,
        _prev: &IntQuad,
        _net_d1: &Self::Diff,
        _net_d2: &Self::Diff,
        _degree: usize,
        _axes: &[AxisId],
    ) -> IntQuad {
        *cur
    }
    fn mediate_split(&self, locus: &[&IntQuad], _rem: &Remainder, _axes: &[AxisId]) -> IntQuad {
        *locus[0]
    }
    fn merge_traces(&self, kept: &IntQuad, _dropped: &IntQuad) -> IntQuad {
        *kept
    }
    fn project_invariant(&self, _m: &[&IntQuad], _s: &FoldSummary, _a: &[AxisId]) -> Projection {
        Projection {
            invariant: 0,
            axis: AX_MAIN,
            magnitude: 0,
        }
    }
    fn latent_accumulate(
        &self,
        state: &mut IntQuad,
        _prev: &IntQuad,
        local_flux: i128,
        _local_accel: i128,
        _axes: &[AxisId],
    ) {
        // v[1] = countdown readiness debt; v[2] = click count.
        if state.v[1] > 0 {
            state.v[1] -= local_flux as i64;
        }
    }
    fn latent_ready(
        &self,
        state: &IntQuad,
        _prev: &IntQuad,
        hold_val: i64,
        local_flux: i128,
        _axes: &[AxisId],
    ) -> Option<i64> {
        if hold_val <= 0 || local_flux <= 0 {
            return None;
        }
        if state.v[1] <= 0 && state.v[2] == 0 {
            Some(state.v[1])
        } else {
            None
        }
    }
    fn resolve_latent(
        &self,
        winner_state: &mut IntQuad,
        _winner_prev: &mut IntQuad,
        partner: Option<(&mut IntQuad, &mut IntQuad)>,
        hold_val: i64,
        _axes: &[AxisId],
    ) -> i64 {
        winner_state.v[2] += 1;
        winner_state.v[3] = hold_val;
        if let Some((ps, _)) = partner {
            ps.v[3] = -hold_val;
        }
        hold_val
    }
}

#[test]
fn kernel_latent_hold_one_shot_exclusivity_and_partner_resolution() {
    let alg = LatentTestAlgebra;
    check_algebra_axioms(
        &alg,
        &[
            IntQuad::new(0, 100, 0, 0),
            IntQuad::new(10, 50, 0, 0),
            IntQuad::new(-5, 80, 0, 0),
            IntQuad::new(20, 20, 0, 0),
        ],
        &[AX_MAIN],
    )
    .expect("LatentTestAlgebra must pass all axioms including #9");

    // 1. Exclusivity: 1 latent hold shared across 3 traces fires strictly ONCE (`g²(0) = 0`).
    let mut fab: Fabric<IntQuad> = Fabric::new();
    let s = fab.add_trace(IntQuad::new(0, 0, 0, 0));
    let a = fab.add_trace(IntQuad::new(0, 15, 0, 0));
    let b = fab.add_trace(IntQuad::new(0, 5, 0, 0)); // smallest debt -> wins first
    let c = fab.add_trace(IntQuad::new(0, 10, 0, 0));
    fab.add_hold(vec![s, a]);
    fab.add_hold(vec![s, b]);
    fab.add_hold(vec![s, c]);
    assert!(fab.set_pair_hold_state(s, a, 10, 0)); // flux = 100
    assert!(fab.set_pair_hold_state(s, b, 10, 0)); // flux = 100
    assert!(fab.set_pair_hold_state(s, c, 10, 0)); // flux = 100

    let reg = fab.add_regime(
        RegimeSpec {
            tag: 99,
            active_axes: vec![AX_MAIN],
            ..Default::default()
        },
        IntQuad::default(),
    );
    fab.bind_scope(reg, vec![s, a, b, c]);
    let hid = fab.add_latent_hold(reg, vec![a, b, c], 42);
    assert_eq!(fab.active_latent_hold_count(reg), 1);

    let r1 = fab.step_regime(reg, &alg);
    let resolved: Vec<_> = r1
        .events
        .iter()
        .filter(|e| matches!(e, StepEvent::LatentResolved { .. }))
        .collect();
    assert_eq!(resolved.len(), 1);
    assert_eq!(
        resolved[0],
        &StepEvent::LatentResolved {
            regime: reg,
            hold: hid,
            winner: b,
            value: 42
        }
    );
    assert_eq!(fab.active_latent_hold_count(reg), 0);
    assert_eq!(fab.marks[a].state.v[2], 0);
    assert_eq!(fab.marks[b].state.v[2], 1);
    assert_eq!(fab.marks[c].state.v[2], 0);

    // Subsequent step must never re-fire the deactivated hold.
    let r2 = fab.step_regime(reg, &alg);
    assert!(
        !r2.events
            .iter()
            .any(|e| matches!(e, StepEvent::LatentResolved { .. }))
    );

    // 2. 2-partner latent hold (`ER = EPR` bridge): resolving winner updates partner atomically.
    let mut f2: Fabric<IntQuad> = Fabric::new();
    let src = f2.add_trace(IntQuad::new(0, 0, 0, 0));
    let alice = f2.add_trace(IntQuad::new(0, 5, 0, 0));
    let bob = f2.add_trace(IntQuad::new(0, 500, 0, 0));
    f2.add_hold(vec![src, alice]);
    assert!(f2.set_pair_hold_state(src, alice, 10, 0));
    let reg2 = f2.add_regime(
        RegimeSpec {
            tag: 101,
            active_axes: vec![AX_MAIN],
            ..Default::default()
        },
        IntQuad::default(),
    );
    f2.bind_scope(reg2, vec![src, alice, bob]);
    let hpair = f2.add_latent_hold(reg2, vec![alice, bob], 777);
    let rp = f2.step_regime(reg2, &alg);
    assert!(rp.events.contains(&StepEvent::LatentResolved {
        regime: reg2,
        hold: hpair,
        winner: alice,
        value: 777,
    }));
    assert_eq!(f2.marks[alice].state.v[3], 777);
    assert_eq!(f2.marks[bob].state.v[3], -777);
    assert_eq!(f2.active_latent_hold_count(reg2), 0);
}
