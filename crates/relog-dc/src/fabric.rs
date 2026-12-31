//! Unified fabric and local rewriting engine (`Step`, `Split`, `Merge`, `Fold`/`Unfold`, `Revise`, `Latent`).
//!
//! All `k = 2, 3, 4, …` traversals use the `O(deg)` incidence index (`incident`) and reusable
//! stamp-indexed scratch buffers (`StepScratch`).

use std::collections::VecDeque;

use crate::algebra::{
    AxisId, DIFF2_KEEP_DEN, DIFF2_KEEP_NUM, DistinctionAlgebra, FoldSummary, FoldView, Hold,
    HoldCoupling, HoldId, HoldKind, Mark, MarkId, MarkKind, RegimeSpec, Remainder, StepEvent,
    StepReport,
};

#[inline]
fn next_rng(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_below(state: &mut u64, n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (next_rng(state) % (n as u64)) as usize
    }
}

fn shuffle_slice<T>(slice: &mut [T], rng: &mut u64) {
    if *rng == 0 || slice.len() <= 1 {
        return;
    }
    for k in 0..slice.len() {
        let r = k + rng_below(rng, slice.len() - k);
        slice.swap(k, r);
    }
}

/// Flat contiguous topology snapshot for a single regime (`O(1)` reuse across ticks while
/// `topo_version` is unchanged, and zero-copy input for SIMD / GPU compute backends).
#[derive(Clone, Debug, Default)]
pub struct RegimeFlatCache {
    pub valid: bool,
    pub regime: MarkId,
    pub topo_version: u64,
    pub collect_max_k: usize,
    pub hold_dyn: bool,
    pub has_folded: bool,
    pub scope: Vec<MarkId>,
    /// Active 2-ary `Link` holds inside `scope`: `(hold_id, u, v)`.
    pub pair_holds: Vec<(HoldId, MarkId, MarkId)>,
    /// Active 3-ary `Link` holds inside `scope`: `(hold_id, a, b, c)`.
    pub tri_holds: Vec<(HoldId, MarkId, MarkId, MarkId)>,
    /// Pre-resolved oriented boundary 2-ary holds for each 3-ary hold when `hold_dyn` is true:
    /// `[ (hab, sab), (hbc, sbc), (hca, sca) ]` (`sign == 0` if missing).
    pub tri_edges: Vec<[(HoldId, i8); 3]>,
    /// Active 4-ary `Link` holds inside `scope`: `(hold_id, [a, b, c, d])`.
    pub quad_holds: Vec<(HoldId, [MarkId; 4])>,
    /// Pre-resolved oriented boundary 2-ary holds for each 4-ary hold when `hold_dyn` is true:
    /// `[(ab, sab), (ac, sac), (ad, sad), (bc, sbc), (bd, sbd), (cd, scd)]` (`sign == 0` if missing).
    pub quad_edges: Vec<[(HoldId, i8); 6]>,
    /// Active `k >= 5` `Link` holds inside `scope`.
    pub high_holds: Vec<HoldId>,
    /// Active 2-ary degree (plus `k >= 5` pairwise exchanges) for each mark in `scope`.
    pub deg_of: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
struct StepScratch {
    stamp: u64,
    in_scope_stamp: Vec<u64>,
    seen_hold_stamp: Vec<u64>,
    reach_stamp: u64,
    reach_seen: Vec<u64>,
    hold_curl: Vec<i64>,
    hold_div: Vec<i64>,
    hold_div_prev: Vec<i64>,
    hold_tri_cnt: Vec<usize>,
    hold_accel: Vec<i64>,
    next_holds: Vec<(HoldId, i64)>,
    cache: RegimeFlatCache,
}

impl StepScratch {
    #[inline]
    fn next_stamp(&mut self, n_marks: usize, n_holds: usize) -> u64 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.in_scope_stamp.fill(0);
            self.seen_hold_stamp.fill(0);
            self.stamp = 1;
        }
        if self.in_scope_stamp.len() < n_marks {
            self.in_scope_stamp.resize(n_marks, 0);
        }
        if self.seen_hold_stamp.len() < n_holds {
            self.seen_hold_stamp.resize(n_holds, 0);
        }
        if self.hold_curl.len() < n_holds {
            self.hold_curl.resize(n_holds, 0);
        }
        if self.hold_div.len() < n_marks {
            self.hold_div.resize(n_marks, 0);
        }
        if self.hold_div_prev.len() < n_marks {
            self.hold_div_prev.resize(n_marks, 0);
        }
        if self.hold_tri_cnt.len() < n_holds {
            self.hold_tri_cnt.resize(n_holds, 0);
        }
        if self.hold_accel.len() < n_holds {
            self.hold_accel.resize(n_holds, 0);
        }
        self.stamp
    }

    #[inline]
    fn ensure_hold_scratch(&mut self, n_marks: usize, n_holds: usize) {
        if self.hold_curl.len() < n_holds {
            self.hold_curl.resize(n_holds, 0);
        }
        if self.hold_div.len() < n_marks {
            self.hold_div.resize(n_marks, 0);
        }
        if self.hold_div_prev.len() < n_marks {
            self.hold_div_prev.resize(n_marks, 0);
        }
        if self.hold_tri_cnt.len() < n_holds {
            self.hold_tri_cnt.resize(n_holds, 0);
        }
        if self.hold_accel.len() < n_holds {
            self.hold_accel.resize(n_holds, 0);
        }
    }

    #[inline]
    fn next_reach_stamp(&mut self, n_marks: usize) -> u64 {
        self.reach_stamp = self.reach_stamp.wrapping_add(1);
        if self.reach_stamp == 0 {
            self.reach_seen.fill(0);
            self.reach_stamp = 1;
        }
        if self.reach_seen.len() < n_marks {
            self.reach_seen.resize(n_marks, 0);
        }
        self.reach_stamp
    }
}

/// The single unified fabric holding ordinary traces, dynamic folded shortcuts `v_r`,
/// regimes `m_r`, and an `O(deg)` incidence index `incident`.
#[derive(Clone, Debug)]
pub struct Fabric<S> {
    pub marks: Vec<Mark<S>>,
    pub holds: Vec<Hold>,
    /// Incidence index: `incident[m]` lists all currently active holds containing mark `m`.
    pub incident: Vec<Vec<HoldId>>,
    /// Fast incidence index for active 2-ary `Link` holds (keeps `k = 2` queries `O(pair_deg)`
    /// even when 3-ary/4-ary holds are populated).
    pair_incident: Vec<Vec<HoldId>>,
    /// When `true`, adding/deactivating a 2-ary `Link` hold automatically maintains exact
    /// 3-ary simplicial closure (`⟨a, b, c⟩` active iff all 3 pair links are active).
    pub auto_triples: bool,
    pub background_remainders: Vec<Remainder>,
    pub ticks: u64,
    /// Monotonic counter bumped on every topological mutation so flat regime caches stay exact.
    topo_version: u64,
    scratch: StepScratch,
}

impl<S: Clone> Default for Fabric<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Clone> Fabric<S> {
    pub fn new() -> Self {
        Self {
            marks: Vec::new(),
            holds: Vec::new(),
            incident: Vec::new(),
            pair_incident: Vec::new(),
            auto_triples: false,
            background_remainders: Vec::new(),
            ticks: 0,
            topo_version: 1,
            scratch: StepScratch::default(),
        }
    }

    /// Manually invalidate cached flat regime buffers after out-of-band direct mutations
    /// to `marks[..].active` or `holds[..].active`.
    #[inline]
    pub fn invalidate_cache(&mut self) {
        self.topo_version = self.topo_version.wrapping_add(1);
    }

    /// Current monotonic topology version (changes on every structural add/deactivate/merge/fold toggle).
    #[inline]
    pub fn topo_version(&self) -> u64 {
        self.topo_version
    }

    /// Create a `Fabric` that automatically closes every 1-hop triangle of 2-ary `Link` holds
    /// into an active 3-ary `Link` hold on every `add_hold` / `deactivate_hold` (`Split`, `Merge`).
    pub fn with_auto_triples() -> Self {
        let mut f = Self::new();
        f.auto_triples = true;
        f
    }

    fn push_mark(&mut self, kind: MarkKind, state: S) -> MarkId {
        let id = self.marks.len();
        self.marks.push(Mark {
            id,
            kind,
            prev: state.clone(),
            state,
            active: true,
        });
        self.incident.push(Vec::new());
        self.pair_incident.push(Vec::new());
        self.topo_version = self.topo_version.wrapping_add(1);
        id
    }

    /// Add an ordinary trace to `Fabric` (initial retention `prev = state`).
    pub fn add_trace(&mut self, state: S) -> MarkId {
        self.push_mark(MarkKind::Trace, state)
    }

    /// Install a distinction regime `m_r` directly inside `Fabric` as a first-class mark.
    pub fn add_regime(&mut self, spec: RegimeSpec, anchor_state: S) -> MarkId {
        self.push_mark(MarkKind::Regime(spec), anchor_state)
    }

    /// Add an ordinary hold `h = ⟨m₁, …, m_k⟩` (`k >= 2`), preserving member orientation.
    pub fn add_hold(&mut self, members: Vec<MarkId>) -> HoldId {
        self.add_hold_with_kind(HoldKind::Link, members)
    }

    /// Add a typed hold (`Link`, `Scope`, or `Fold`) preserving member orientation.
    pub fn add_hold_with_kind(&mut self, kind: HoldKind, members: Vec<MarkId>) -> HoldId {
        assert!(members.len() >= 2, "hold requires at least 2 marks");
        let id = self.holds.len();
        let is_pair_link = kind == HoldKind::Link && members.len() == 2;
        let pair_uv = if is_pair_link {
            Some((members[0], members[1]))
        } else {
            None
        };
        for &m in &members {
            if !self.incident[m].contains(&id) {
                self.incident[m].push(id);
            }
            if is_pair_link && !self.pair_incident[m].contains(&id) {
                self.pair_incident[m].push(id);
            }
        }
        self.holds.push(Hold {
            id,
            kind,
            members,
            active: true,
            val: 0,
            prev_val: 0,
        });
        if kind != HoldKind::Latent {
            self.topo_version = self.topo_version.wrapping_add(1);
        }
        if self.auto_triples
            && let Some((u, v)) = pair_uv
            && u != v
            && self.marks[u].active
            && self.marks[v].active
        {
            let common = self.common_pair_neighbors(u, v);
            for z in common {
                if !self.has_triple_hold(u, v, z) {
                    self.add_hold_with_kind(HoldKind::Link, vec![u, v, z]);
                }
            }
        }
        id
    }

    /// Add an indivisible pre-manifested (`HoldKind::Latent`) hold bound to `regime` over
    /// `candidates` (`len >= 1`) carrying discrete integer payload `val`.
    pub fn add_latent_hold(
        &mut self,
        regime: MarkId,
        candidates: Vec<MarkId>,
        val: i64,
    ) -> HoldId {
        assert!(
            !candidates.is_empty(),
            "latent hold requires at least 1 candidate trace"
        );
        let mut members = Vec::with_capacity(1 + candidates.len());
        members.push(regime);
        members.extend(candidates);
        let hid = self.add_hold_with_kind(HoldKind::Latent, members);
        self.holds[hid].val = val;
        self.holds[hid].prev_val = val;
        hid
    }

    /// Count active `HoldKind::Latent` holds bound to `regime`.
    pub fn active_latent_hold_count(&self, regime: MarkId) -> usize {
        if regime >= self.incident.len() {
            return 0;
        }
        self.incident[regime]
            .iter()
            .filter(|&&eid| {
                let e = &self.holds[eid];
                e.active && e.kind == HoldKind::Latent && e.members.first() == Some(&regime)
            })
            .count()
    }

    /// Deactivate a hold and prune it from the `O(deg)` incidence indices.
    pub fn deactivate_hold(&mut self, eid: HoldId) {
        if !self.holds[eid].active {
            return;
        }
        self.holds[eid].active = false;
        let kind = self.holds[eid].kind;
        if kind != HoldKind::Latent {
            self.topo_version = self.topo_version.wrapping_add(1);
        }
        let is_pair_link = kind == HoldKind::Link && self.holds[eid].members.len() == 2;
        let pair_uv = if is_pair_link {
            Some((self.holds[eid].members[0], self.holds[eid].members[1]))
        } else {
            None
        };
        for &m in &self.holds[eid].members {
            if let Some(pos) = self.incident[m].iter().position(|&x| x == eid) {
                self.incident[m].swap_remove(pos);
            }
            if is_pair_link
                && let Some(pos) = self.pair_incident[m].iter().position(|&x| x == eid)
            {
                self.pair_incident[m].swap_remove(pos);
            }
        }
        if self.auto_triples
            && let Some((u, v)) = pair_uv
        {
            let stale_tris: Vec<HoldId> = self.incident[u]
                .iter()
                .copied()
                .filter(|&tid| {
                    let te = &self.holds[tid];
                    te.active
                        && te.kind == HoldKind::Link
                        && te.members.len() == 3
                        && te.members.contains(&v)
                })
                .collect();
            for tid in stale_tris {
                self.deactivate_hold(tid);
            }
        }
    }

    /// `O(pair_deg)` lookup of an active 2-ary `Link` hold joining `u` and `v`.
    pub fn find_pair_hold(&self, u: MarkId, v: MarkId) -> Option<HoldId> {
        if u == v || u >= self.pair_incident.len() {
            return None;
        }
        self.pair_incident[u].iter().copied().find(|&eid| {
            let e = &self.holds[eid];
            e.active
                && ((e.members[0] == u && e.members[1] == v)
                    || (e.members[0] == v && e.members[1] == u))
        })
    }

    /// `O(pair_deg)` check whether an active 2-ary `Hold` already joins `u` and `v`.
    pub fn has_pair_hold(&self, u: MarkId, v: MarkId) -> bool {
        self.find_pair_hold(u, v).is_some()
    }

    /// `O(1)` count of active 2-ary `Link` holds incident to `u`.
    pub fn pair_degree(&self, u: MarkId) -> usize {
        if u >= self.pair_incident.len() {
            return 0;
        }
        self.pair_incident[u].len()
    }

    fn pair_neighbors(&self, u: MarkId) -> Vec<MarkId> {
        if u >= self.pair_incident.len() {
            return Vec::new();
        }
        self.pair_incident[u]
            .iter()
            .filter_map(|&eid| {
                let e = &self.holds[eid];
                if e.active {
                    let other = if e.members[0] == u {
                        e.members[1]
                    } else {
                        e.members[0]
                    };
                    if self.marks[other].active {
                        Some(other)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect()
    }

    fn common_pair_neighbors(&self, u: MarkId, v: MarkId) -> Vec<MarkId> {
        self.pair_neighbors(u)
            .into_iter()
            .filter(|&x| x != v && self.has_pair_hold(v, x))
            .collect()
    }

    /// `O(deg)` check whether an active 3-ary `Hold` already covers `{a, b, c}` (any order).
    pub fn has_triple_hold(&self, a: MarkId, b: MarkId, c: MarkId) -> bool {
        if a >= self.incident.len() {
            return false;
        }
        self.incident[a].iter().any(|&eid| {
            let e = &self.holds[eid];
            e.active
                && e.kind == HoldKind::Link
                && e.members.len() == 3
                && e.members.contains(&a)
                && e.members.contains(&b)
                && e.members.contains(&c)
        })
    }

    /// `O(deg)` check whether an active 4-ary `Hold` already covers `{a, b, c, d}` (any order).
    pub fn has_quad_hold(&self, a: MarkId, b: MarkId, c: MarkId, d: MarkId) -> bool {
        if a >= self.incident.len() {
            return false;
        }
        self.incident[a].iter().any(|&eid| {
            let e = &self.holds[eid];
            e.active
                && e.kind == HoldKind::Link
                && e.members.len() == 4
                && e.members.contains(&a)
                && e.members.contains(&b)
                && e.members.contains(&c)
                && e.members.contains(&d)
        })
    }

    /// Attach traces to a regime's scope via a `Scope` hold inside `Fabric`.
    pub fn bind_scope(&mut self, regime: MarkId, traces: Vec<MarkId>) -> HoldId {
        let mut members = Vec::with_capacity(traces.len() + 1);
        members.push(regime);
        members.extend(traces);
        self.add_hold_with_kind(HoldKind::Scope, members)
    }

    /// Register a dynamic non-destructive `Fold` view `v_r` anchored at `seed` with hop depth `radius`.
    pub fn watch_fold(
        &mut self,
        regime: MarkId,
        seed: MarkId,
        radius: Option<u32>,
        anchor_state: S,
    ) -> MarkId {
        let id = self.push_mark(
            MarkKind::Folded(FoldView {
                regime,
                seed,
                radius,
                invariant: 0,
                stable_ticks: 0,
                closed: false,
                unfolds: 0,
            }),
            anchor_state,
        );
        self.add_hold_with_kind(HoldKind::Fold, vec![id, regime, seed]);
        id
    }

    pub fn regime_spec(&self, regime: MarkId) -> Option<&RegimeSpec> {
        match &self.marks.get(regime)?.kind {
            MarkKind::Regime(spec) => Some(spec),
            _ => None,
        }
    }

    pub fn regime_spec_mut(&mut self, regime: MarkId) -> Option<&mut RegimeSpec> {
        match &mut self.marks.get_mut(regime)?.kind {
            MarkKind::Regime(spec) => Some(spec),
            _ => None,
        }
    }

    pub fn fold_view(&self, folded: MarkId) -> Option<&FoldView> {
        match &self.marks.get(folded)?.kind {
            MarkKind::Folded(v) => Some(v),
            _ => None,
        }
    }

    pub fn active_trace_count(&self) -> usize {
        self.marks
            .iter()
            .filter(|m| m.active && matches!(m.kind, MarkKind::Trace))
            .count()
    }

    pub fn active_hold_count(&self, arity: usize) -> usize {
        self.holds
            .iter()
            .filter(|e| e.active && e.kind == HoldKind::Link && e.members.len() == arity)
            .count()
    }

    /// `O(|component|)` BFS hop distances from `seed` over active 2-ary `Hold` holds.
    pub fn hop_distances(&self, seed: MarkId) -> Vec<u32> {
        let n = self.marks.len();
        let mut dist = vec![u32::MAX; n];
        if seed >= n || !self.marks[seed].active {
            return dist;
        }
        let mut dq = VecDeque::new();
        dist[seed] = 0;
        dq.push_back(seed);
        while let Some(u) = dq.pop_front() {
            let du = dist[u];
            for &eid in &self.pair_incident[u] {
                let e = &self.holds[eid];
                if !e.active {
                    continue;
                }
                let v = if e.members[0] == u {
                    e.members[1]
                } else {
                    e.members[0]
                };
                if v < n && self.marks[v].active && dist[v] == u32::MAX {
                    dist[v] = du + 1;
                    dq.push_back(v);
                }
            }
        }
        dist
    }

    /// Dynamically collect all active carriers reachable from `seed` through active `Hold`
    /// holds within `radius` hops (`None` = entire connected component).
    pub fn reachable_traces(&self, seed: MarkId, radius: Option<u32>) -> Vec<MarkId> {
        let n = self.marks.len();
        if seed >= n || !self.marks[seed].active {
            return Vec::new();
        }
        let mut seen = vec![false; n];
        let mut dq = VecDeque::new();
        let mut out = Vec::new();
        seen[seed] = true;
        dq.push_back((seed, 0u32));
        while let Some((u, dist)) = dq.pop_front() {
            let is_carrier = matches!(self.marks[u].kind, MarkKind::Trace)
                || matches!(&self.marks[u].kind, MarkKind::Folded(fv) if fv.closed);
            if is_carrier {
                out.push(u);
            }
            if radius.is_some_and(|r| dist >= r) {
                continue;
            }
            for &eid in &self.incident[u] {
                let e = &self.holds[eid];
                if !e.active || e.kind != HoldKind::Link {
                    continue;
                }
                for &v in &e.members {
                    if v < n && self.marks[v].active && !seen[v] {
                        seen[v] = true;
                        dq.push_back((v, dist + 1));
                    }
                }
            }
        }
        out
    }

    /// Stamp-indexed internal reachability query reusing `StepScratch` (zero `vec![false; n]`).
    fn reachable_traces_scratch(&mut self, seed: MarkId, radius: Option<u32>) -> Vec<MarkId> {
        let n = self.marks.len();
        if seed >= n || !self.marks[seed].active {
            return Vec::new();
        }
        let stamp = self.scratch.next_reach_stamp(n);
        let mut dq = VecDeque::new();
        let mut out = Vec::new();
        self.scratch.reach_seen[seed] = stamp;
        dq.push_back((seed, 0u32));
        while let Some((u, dist)) = dq.pop_front() {
            let is_carrier = matches!(self.marks[u].kind, MarkKind::Trace)
                || matches!(&self.marks[u].kind, MarkKind::Folded(fv) if fv.closed);
            if is_carrier {
                out.push(u);
            }
            if radius.is_some_and(|r| dist >= r) {
                continue;
            }
            for &eid in &self.incident[u] {
                let e = &self.holds[eid];
                if !e.active || e.kind != HoldKind::Link {
                    continue;
                }
                for &v in &e.members {
                    if v < n && self.marks[v].active && self.scratch.reach_seen[v] != stamp {
                        self.scratch.reach_seen[v] = stamp;
                        dq.push_back((v, dist + 1));
                    }
                }
            }
        }
        out
    }

    /// Collect all active carriers inside `regime`'s `Scope` holds via `incident[regime]`.
    fn scoped_traces(&self, regime: MarkId) -> Vec<MarkId> {
        let mut out = Vec::new();
        if regime >= self.incident.len() {
            return out;
        }
        for &eid in &self.incident[regime] {
            let e = &self.holds[eid];
            if e.active && e.kind == HoldKind::Scope && e.members.first() == Some(&regime) {
                for &m in &e.members[1..] {
                    if !self.marks[m].active {
                        continue;
                    }
                    let usable = match &self.marks[m].kind {
                        MarkKind::Trace => true,
                        MarkKind::Folded(fv) => fv.closed && fv.regime != regime,
                        MarkKind::Regime(_) => false,
                    };
                    if usable {
                        out.push(m);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Compute total 2nd-order distinction magnitude `∑ ‖diff2‖` on a 3-ary holding `(a, b, c)`.
    fn triple_diff2_sum<A: DistinctionAlgebra<S>>(
        &self,
        algebra: &A,
        sa: &S,
        sb: &S,
        sc: &S,
        axes: &[AxisId],
    ) -> i64 {
        let (dab, _, _) = algebra.diff1(sa, sb, axes);
        let (dac, _, _) = algebra.diff1(sa, sc, axes);
        let (_, m0) = algebra.diff2(&dab, &dac, axes);
        let (dba, _, _) = algebra.diff1(sb, sa, axes);
        let (dbc, _, _) = algebra.diff1(sb, sc, axes);
        let (_, m1) = algebra.diff2(&dba, &dbc, axes);
        let (dca, _, _) = algebra.diff1(sc, sa, axes);
        let (dcb, _, _) = algebra.diff1(sc, sb, axes);
        let (_, m2) = algebra.diff2(&dca, &dcb, axes);
        m0 + m1 + m2
    }

    /// Find an active 2-ary `Link` hold between `u` and `v`, returning `(hid, sign)` where
    /// `sign = +1` if `members == [u, v]` and `sign = -1` if `members == [v, u]`.
    #[inline]
    pub fn find_oriented_pair_hold(&self, u: MarkId, v: MarkId) -> Option<(HoldId, i64)> {
        if u >= self.pair_incident.len() {
            return None;
        }
        for &eid in &self.pair_incident[u] {
            let e = &self.holds[eid];
            if e.active {
                if e.members[0] == u && e.members[1] == v {
                    return Some((eid, 1));
                }
                if e.members[1] == u && e.members[0] == v {
                    return Some((eid, -1));
                }
            }
        }
        None
    }

    /// Oriented relational value `val` of the active 2-ary `Link` hold from `u` to `v` (`0` if absent).
    #[inline]
    pub fn directed_hold_val(&self, u: MarkId, v: MarkId) -> i64 {
        match self.find_oriented_pair_hold(u, v) {
            Some((eid, sign)) => sign * self.holds[eid].val,
            None => 0,
        }
    }

    /// Oriented retention rate `val - prev_val` of the active 2-ary `Link` hold from `u` to `v`.
    #[inline]
    pub fn directed_hold_rate(&self, u: MarkId, v: MarkId) -> i64 {
        match self.find_oriented_pair_hold(u, v) {
            Some((eid, sign)) => sign * (self.holds[eid].val - self.holds[eid].prev_val),
            None => 0,
        }
    }

    /// Set the oriented `(val, prev_val)` on the active 2-ary `Link` hold from `u` to `v`.
    pub fn set_pair_hold_state(&mut self, u: MarkId, v: MarkId, val: i64, prev_val: i64) -> bool {
        if let Some((eid, sign)) = self.find_oriented_pair_hold(u, v) {
            self.holds[eid].val = sign * val;
            self.holds[eid].prev_val = sign * prev_val;
            if eid < self.scratch.hold_accel.len() {
                self.scratch.hold_accel[eid] = 0;
            }
            true
        } else {
            false
        }
    }

    /// Apply a bit-exact external 2-ary hold update `(new_val, new_prev_val)` computed by a
    /// native accelerator (e.g. Metal / CUDA), recording exact 2nd-order retention curvature
    /// `hold_accel = (new_val - new_prev_val) - (old_val - old_prev_val)` when `record_accel`
    /// is `true` (single-tick sync).
    #[inline]
    pub fn apply_external_hold_step(
        &mut self,
        eid: HoldId,
        new_val: i64,
        new_prev_val: i64,
        record_accel: bool,
    ) {
        if record_accel {
            if self.scratch.hold_accel.len() < self.holds.len() {
                self.scratch.hold_accel.resize(self.holds.len(), 0);
            }
            let old = self.holds[eid].val;
            let old_prev = self.holds[eid].prev_val;
            self.scratch.hold_accel[eid] = if old == new_prev_val {
                (new_val - new_prev_val) - (old - old_prev)
            } else {
                0
            };
        } else if eid < self.scratch.hold_accel.len() {
            self.scratch.hold_accel[eid] = 0;
        }
        self.holds[eid].prev_val = new_prev_val;
        self.holds[eid].val = new_val;
    }

    /// Ensure the cached flat regime topology buffers match `(regime, topo_version, collect_max_k, hold_dyn)`
    /// and return a read-only reference for zero-copy CPU / GPU compute backends.
    pub fn prepare_regime_flat(
        &mut self,
        regime: MarkId,
        collect_max_k: usize,
        hold_dyn: bool,
    ) -> &RegimeFlatCache {
        self.rebuild_regime_cache_if_needed(regime, collect_max_k, hold_dyn);
        &self.scratch.cache
    }

    fn rebuild_regime_cache_if_needed(
        &mut self,
        regime: MarkId,
        collect_max_k: usize,
        hold_dyn: bool,
    ) {
        let hit = self.scratch.cache.valid
            && self.scratch.cache.regime == regime
            && self.scratch.cache.topo_version == self.topo_version
            && self.scratch.cache.collect_max_k == collect_max_k
            && (!hold_dyn || self.scratch.cache.hold_dyn);
        if hit {
            self.scratch.ensure_hold_scratch(self.marks.len(), self.holds.len());
            return;
        }

        let n = self.marks.len();
        let scope = self.scoped_traces(regime);
        let has_folded = scope
            .iter()
            .any(|&m| matches!(self.marks[m].kind, MarkKind::Folded(_)));
        let stamp = self.scratch.next_stamp(n, self.holds.len());

        let mut cache = std::mem::take(&mut self.scratch.cache);
        cache.valid = true;
        cache.regime = regime;
        cache.topo_version = self.topo_version;
        cache.collect_max_k = collect_max_k;
        cache.hold_dyn = hold_dyn;
        cache.has_folded = has_folded;
        cache.pair_holds.clear();
        cache.tri_holds.clear();
        cache.tri_edges.clear();
        cache.quad_holds.clear();
        cache.quad_edges.clear();
        cache.high_holds.clear();
        if cache.deg_of.len() < n {
            cache.deg_of.resize(n, 0);
        }
        for &m in &scope {
            self.scratch.in_scope_stamp[m] = stamp;
            cache.deg_of[m] = 0;
        }

        if collect_max_k == 2 {
            for &u in &scope {
                for &eid in &self.pair_incident[u] {
                    if self.scratch.seen_hold_stamp[eid] == stamp {
                        continue;
                    }
                    self.scratch.seen_hold_stamp[eid] = stamp;
                    let e = &self.holds[eid];
                    if e.active {
                        let (a, b) = (e.members[0], e.members[1]);
                        if a < n
                            && b < n
                            && self.scratch.in_scope_stamp[a] == stamp
                            && self.scratch.in_scope_stamp[b] == stamp
                            && self.marks[a].active
                            && self.marks[b].active
                        {
                            cache.pair_holds.push((eid, a, b));
                            cache.deg_of[a] += 1;
                            cache.deg_of[b] += 1;
                        }
                    }
                }
            }
        } else {
            for &u in &scope {
                for &eid in &self.incident[u] {
                    if self.scratch.seen_hold_stamp[eid] == stamp {
                        continue;
                    }
                    self.scratch.seen_hold_stamp[eid] = stamp;
                    let e = &self.holds[eid];
                    if e.active
                        && e.kind == HoldKind::Link
                        && e.members.len() <= collect_max_k
                        && e.members.iter().all(|&m| {
                            m < n
                                && self.scratch.in_scope_stamp[m] == stamp
                                && self.marks[m].active
                        })
                    {
                        match e.members.len() {
                            2 => {
                                let (a, b) = (e.members[0], e.members[1]);
                                cache.pair_holds.push((eid, a, b));
                                cache.deg_of[a] += 1;
                                cache.deg_of[b] += 1;
                            }
                            3 => {
                                let (a, b, c) = (e.members[0], e.members[1], e.members[2]);
                                cache.tri_holds.push((eid, a, b, c));
                                if hold_dyn {
                                    let ab = self
                                        .find_oriented_pair_hold(a, b)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let bc = self
                                        .find_oriented_pair_hold(b, c)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let ca = self
                                        .find_oriented_pair_hold(c, a)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    cache.tri_edges.push([ab, bc, ca]);
                                }
                            }
                            4 => {
                                let [a, b, c, d] =
                                    [e.members[0], e.members[1], e.members[2], e.members[3]];
                                cache.quad_holds.push((eid, [a, b, c, d]));
                                if hold_dyn {
                                    let ab = self
                                        .find_oriented_pair_hold(a, b)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let ac = self
                                        .find_oriented_pair_hold(a, c)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let ad = self
                                        .find_oriented_pair_hold(a, d)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let bc = self
                                        .find_oriented_pair_hold(b, c)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let bd = self
                                        .find_oriented_pair_hold(b, d)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    let cd = self
                                        .find_oriented_pair_hold(c, d)
                                        .map(|(h, s)| (h, s as i8))
                                        .unwrap_or((0, 0));
                                    cache.quad_edges.push([ab, ac, ad, bc, bd, cd]);
                                }
                            }
                            k => {
                                cache.high_holds.push(eid);
                                for &m in &e.members {
                                    cache.deg_of[m] += k - 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        cache.scope = scope;
        self.scratch.cache = cache;
    }

    /// Execute one synchronous calculus step for regime `m_r` in `Fabric`.
    pub fn step_regime<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        algebra: &A,
    ) -> StepReport {
        let spec = match self.regime_spec(regime) {
            Some(s) => s.clone(),
            None => return StepReport::default(),
        };

        let mut report = StepReport::default();
        let hold_dyn = algebra.enable_hold_dynamics(&spec.active_axes);
        let quad_fb = algebra.enable_quad_hold_feedback(&spec.active_axes);
        let max_k = algebra
            .max_active_arity(&spec.active_axes)
            .max(if quad_fb {
                4
            } else if hold_dyn {
                3
            } else {
                2
            });
        let collect_max_k = if spec.allow_split && !self.auto_triples {
            usize::MAX
        } else {
            max_k
        };

        self.rebuild_regime_cache_if_needed(regime, collect_max_k, hold_dyn);
        let cache = std::mem::take(&mut self.scratch.cache);
        let has_folded = cache.has_folded;
        let mut rng = spec.shuffle_seed;

        // 1. Accumulate `diff1` (`k=2`), `diff2` (`k=3`), `diff3` (`k=4`), and `diff_k` (`k>=5`), then `apply_step`.
        self.accumulate_and_update(&cache, max_k, hold_dyn, &spec, algebra, &mut report);

        // 2 & 3. Measure post-step remainders and execute `Split` / `Merge` / top-down `Unfold`.
        if spec.allow_split || spec.allow_merge || has_folded || spec.record_remainders {
            let (split_candidates, merge_candidates, topdown_unfolds) =
                self.measure_remainders(&cache, &spec, algebra, &mut report);
            if spec.allow_split && !split_candidates.is_empty() {
                self.apply_splits(
                    regime,
                    split_candidates,
                    &spec,
                    algebra,
                    &mut rng,
                    &mut report,
                );
            }
            if spec.allow_merge && !merge_candidates.is_empty() {
                self.apply_merge(
                    regime,
                    merge_candidates,
                    &spec,
                    algebra,
                    &mut rng,
                    &mut report,
                );
            }
            if !topdown_unfolds.is_empty() {
                self.apply_topdown_unfolds(regime, topdown_unfolds, algebra, &mut report);
            }
        }

        // Persist updated PRNG state back into the regime mark inside `Fabric`.
        if spec.shuffle_seed != 0
            && let MarkKind::Regime(r) = &mut self.marks[regime].kind
        {
            r.shuffle_seed = rng;
        }

        // Return cached flat topology buffers to `scratch` for reuse on the next tick.
        self.scratch.cache = cache;

        // 4. Pre-manifested one-shot `HoldKind::Latent` differentiation (`LatentResolved`).
        self.evaluate_latent_holds(regime, &spec, algebra, &mut report);

        // 5 & 6. Dynamic `Fold` / `Unfold` and `Revise(m_r)`.
        let unfold_axes = self.evaluate_folds(regime, &spec, algebra, &mut report);
        if !unfold_axes.is_empty() {
            self.apply_revisions(regime, unfold_axes, algebra, &mut report);
        }

        self.ticks += 1;
        report.ticks = self.ticks;
        report
    }

    fn accumulate_and_update<A: DistinctionAlgebra<S>>(
        &mut self,
        cache: &RegimeFlatCache,
        max_k: usize,
        hold_dyn: bool,
        spec: &RegimeSpec,
        algebra: &A,
        report: &mut StepReport,
    ) {
        let n = self.marks.len();
        let axes = &spec.active_axes;
        let trace_dyn = algebra.enable_trace_dynamics(axes);
        let tri_diff2 = max_k >= 3 && algebra.enable_tri_diff2(axes);
        let tri_curr = hold_dyn && max_k >= 3 && algebra.enable_tri_hold_current(axes);
        let quad_diff3 = max_k >= 4 && algebra.enable_quad_diff3(axes);
        let quad_hold_fb = hold_dyn && max_k >= 4 && algebra.enable_quad_hold_feedback(axes);
        let need_d1 = trace_dyn;
        let need_d2 = trace_dyn && (tri_diff2 || max_k >= 4);

        let mut net_d1: Vec<A::Diff> = if need_d1 {
            vec![algebra.zero_diff(); n]
        } else {
            Vec::new()
        };
        let mut net_d2: Vec<A::Diff> = if need_d2 {
            vec![algebra.zero_diff(); n]
        } else {
            Vec::new()
        };
        if hold_dyn {
            for &(eid, _, _) in &cache.pair_holds {
                self.scratch.hold_curl[eid] = 0;
                self.scratch.hold_tri_cnt[eid] = 0;
            }
            for &u in &cache.scope {
                self.scratch.hold_div[u] = 0;
                self.scratch.hold_div_prev[u] = 0;
            }
        }

        // Flat `k = 2` pass (zero `Hold.members` heap indirection, single `mag` per pair).
        if hold_dyn {
            for &(eid, u, v) in &cache.pair_holds {
                let e = &self.holds[eid];
                let (hv, hp) = (e.val, e.prev_val);
                self.scratch.hold_div[u] += hv;
                self.scratch.hold_div[v] -= hv;
                self.scratch.hold_div_prev[u] += hp;
                self.scratch.hold_div_prev[v] -= hp;
                if trace_dyn {
                    let su = &self.marks[u].state;
                    let sv = &self.marks[v].state;
                    let (duv, _, mag) = algebra.diff1_on_hold(su, sv, hv, hp, axes);
                    let dvu = algebra.diff1_on_hold_vec(sv, su, -hv, -hp, axes);
                    if mag > report.max_magnitude {
                        report.max_magnitude = mag;
                    }
                    algebra.accum_diff(&mut net_d1[u], &duv);
                    algebra.accum_diff(&mut net_d1[v], &dvu);
                }
            }
        } else if trace_dyn {
            for &(_, u, v) in &cache.pair_holds {
                let su = &self.marks[u].state;
                let sv = &self.marks[v].state;
                let (duv, _, mag) = algebra.diff1(su, sv, axes);
                let dvu = algebra.diff1_vec(sv, su, axes);
                if mag > report.max_magnitude {
                    report.max_magnitude = mag;
                }
                algebra.accum_diff(&mut net_d1[u], &duv);
                algebra.accum_diff(&mut net_d1[v], &dvu);
            }
        }

        // Flat `k = 3` pass (zero `Hold.members` indirection, zero wasted `isqrt`, pre-resolved U(1) edges).
        if max_k >= 3 {
            if hold_dyn {
                for (ti, &(_, a, b, c)) in cache.tri_holds.iter().enumerate() {
                    let [(hab, sab), (hbc, sbc), (hca, sca)] = cache.tri_edges[ti];
                    let (v_ab, p_ab) = if sab != 0 {
                        let s = sab as i64;
                        let h = &self.holds[hab];
                        (s * h.val, s * h.prev_val)
                    } else {
                        (0, 0)
                    };
                    let (v_bc, p_bc) = if sbc != 0 {
                        let s = sbc as i64;
                        let h = &self.holds[hbc];
                        (s * h.val, s * h.prev_val)
                    } else {
                        (0, 0)
                    };
                    let (v_ca, p_ca) = if sca != 0 {
                        let s = sca as i64;
                        let h = &self.holds[hca];
                        (s * h.val, s * h.prev_val)
                    } else {
                        (0, 0)
                    };

                    if sab != 0 && sbc != 0 && sca != 0 {
                        let flux = v_ab + v_bc + v_ca;
                        let flux_prev = p_ab + p_bc + p_ca;
                        if flux != 0 || flux_prev != 0 {
                            let scaled = algebra.hold_curvature(flux, flux_prev, axes);
                            if scaled != 0 {
                                self.scratch.hold_curl[hab] += (sab as i64) * scaled;
                                self.scratch.hold_curl[hbc] += (sbc as i64) * scaled;
                                self.scratch.hold_curl[hca] += (sca as i64) * scaled;
                            }
                        }
                        if tri_curr {
                            let sa = &self.marks[a].state;
                            let sb = &self.marks[b].state;
                            let sc = &self.marks[c].state;
                            let [j_ab, j_bc, j_ca] =
                                algebra.tri_hold_current([sa, sb, sc], [v_ab, v_bc, v_ca], axes);
                            if j_ab != 0 {
                                self.scratch.hold_curl[hab] -= (sab as i64) * j_ab;
                            }
                            if j_bc != 0 {
                                self.scratch.hold_curl[hbc] -= (sbc as i64) * j_bc;
                            }
                            if j_ca != 0 {
                                self.scratch.hold_curl[hca] -= (sca as i64) * j_ca;
                            }
                        }
                        self.scratch.hold_tri_cnt[hab] += 1;
                        self.scratch.hold_tri_cnt[hbc] += 1;
                        self.scratch.hold_tri_cnt[hca] += 1;
                    }

                    if need_d2 && tri_diff2 {
                        let sa = &self.marks[a].state;
                        let sb = &self.marks[b].state;
                        let sc = &self.marks[c].state;

                        let dab = algebra.diff1_on_hold_vec(sa, sb, v_ab, p_ab, axes);
                        let dac = algebra.diff1_on_hold_vec(sa, sc, -v_ca, -p_ca, axes);
                        let (wa, co) = algebra.diff2(&dab, &dac, axes);
                        if co > report.max_magnitude {
                            report.max_magnitude = co;
                        }
                        algebra.accum_diff(&mut net_d2[a], &wa);

                        let dba = algebra.diff1_on_hold_vec(sb, sa, -v_ab, -p_ab, axes);
                        let dbc = algebra.diff1_on_hold_vec(sb, sc, v_bc, p_bc, axes);
                        let wb = algebra.diff2_vec(&dba, &dbc, axes);
                        algebra.accum_diff(&mut net_d2[b], &wb);

                        let dca = algebra.diff1_on_hold_vec(sc, sa, v_ca, p_ca, axes);
                        let dcb = algebra.diff1_on_hold_vec(sc, sb, -v_bc, -p_bc, axes);
                        let wc = algebra.diff2_vec(&dca, &dcb, axes);
                        algebra.accum_diff(&mut net_d2[c], &wc);
                    }
                }
            } else if need_d2 && tri_diff2 {
                for &(_, a, b, c) in &cache.tri_holds {
                    let sa = &self.marks[a].state;
                    let sb = &self.marks[b].state;
                    let sc = &self.marks[c].state;

                    let dab = algebra.diff1_vec(sa, sb, axes);
                    let dac = algebra.diff1_vec(sa, sc, axes);
                    let (wa, co) = algebra.diff2(&dab, &dac, axes);
                    if co > report.max_magnitude {
                        report.max_magnitude = co;
                    }
                    algebra.accum_diff(&mut net_d2[a], &wa);

                    let dba = algebra.diff1_vec(sb, sa, axes);
                    let dbc = algebra.diff1_vec(sb, sc, axes);
                    let wb = algebra.diff2_vec(&dba, &dbc, axes);
                    algebra.accum_diff(&mut net_d2[b], &wb);

                    let dca = algebra.diff1_vec(sc, sa, axes);
                    let dcb = algebra.diff1_vec(sc, sb, axes);
                    let wc = algebra.diff2_vec(&dca, &dcb, axes);
                    algebra.accum_diff(&mut net_d2[c], &wc);
                }
            }
        }

        // Flat `k = 4` pass.
        if max_k >= 4 {
            for (qi, &(_, [a, b, c, d])) in cache.quad_holds.iter().enumerate() {
                let sa = &self.marks[a].state;
                let sb = &self.marks[b].state;
                let sc = &self.marks[c].state;
                let sd = &self.marks[d].state;
                if quad_diff3 {
                    let dab = algebra.diff1_vec(sa, sb, axes);
                    let dac = algebra.diff1_vec(sa, sc, axes);
                    let dad = algebra.diff1_vec(sa, sd, axes);
                    report.diff3_total += algebra.diff3(sa, &dab, &dac, &dad, axes);
                }
                if quad_hold_fb {
                    let pa = &self.marks[a].prev;
                    let pb = &self.marks[b].prev;
                    let pc = &self.marks[c].prev;
                    let pd = &self.marks[d].prev;
                    let qedges = cache.quad_edges[qi];
                    let mut ev = [0i64; 6];
                    let mut ep = [0i64; 6];
                    for k in 0..6 {
                        let (hid, sgn) = qedges[k];
                        if sgn != 0 {
                            let s = sgn as i64;
                            let h = &self.holds[hid];
                            ev[k] = s * h.val;
                            ep[k] = s * h.prev_val;
                        }
                    }
                    let ([fa, fb, fc, fd], j_edges) = algebra.quad_hold_feedback(
                        [sa, sb, sc, sd],
                        [pa, pb, pc, pd],
                        ev,
                        ep,
                        axes,
                    );
                    if need_d2 {
                        algebra.accum_diff(&mut net_d2[a], &fa);
                        algebra.accum_diff(&mut net_d2[b], &fb);
                        algebra.accum_diff(&mut net_d2[c], &fc);
                        algebra.accum_diff(&mut net_d2[d], &fd);
                    }
                    for k in 0..6 {
                        let (hid, sgn) = qedges[k];
                        if sgn != 0 && j_edges[k] != 0 {
                            self.scratch.hold_curl[hid] -= (sgn as i64) * j_edges[k];
                        }
                    }
                }
            }
        }

        // General `k >= 5` pass.
        if max_k >= 5 {
            for &eid in &cache.high_holds {
                let e = &self.holds[eid];
                if e.members.len() > max_k {
                    continue;
                }
                let m0 = e.members[0];
                let s0 = &self.marks[m0].state;
                let mut anchor_diffs: Vec<A::Diff> = Vec::with_capacity(e.members.len() - 1);
                for &mk in &e.members[1..] {
                    anchor_diffs.push(algebra.diff1_vec(s0, &self.marks[mk].state, axes));
                }
                report.diff_high_total += algebra.diff_k(s0, &anchor_diffs, axes);
                if need_d1 {
                    for i in 0..e.members.len() {
                        for j in (i + 1)..e.members.len() {
                            let (u, v) = (e.members[i], e.members[j]);
                            let duv = algebra.diff1_vec(&self.marks[u].state, &self.marks[v].state, axes);
                            let dvu = algebra.diff1_vec(&self.marks[v].state, &self.marks[u].state, axes);
                            algebra.accum_diff(&mut net_d1[u], &duv);
                            algebra.accum_diff(&mut net_d1[v], &dvu);
                        }
                    }
                }
            }
        }

        let mut next_states: Vec<(MarkId, S)> = if trace_dyn {
            let zero_d2 = algebra.zero_diff();
            let mut out = Vec::with_capacity(cache.scope.len());
            for &u in &cache.scope {
                let d2_ref = if need_d2 { &net_d2[u] } else { &zero_d2 };
                let ns = algebra.apply_step(
                    &self.marks[u].state,
                    &self.marks[u].prev,
                    &net_d1[u],
                    d2_ref,
                    cache.deg_of[u],
                    axes,
                );
                out.push((u, ns));
            }
            out
        } else {
            Vec::new()
        };
        let mut next_holds = std::mem::take(&mut self.scratch.next_holds);
        next_holds.clear();
        if hold_dyn {
            for &u in &cache.scope {
                let d = self.scratch.hold_div[u];
                let dp = self.scratch.hold_div_prev[u];
                self.scratch.hold_div[u] = if d != 0 || dp != 0 {
                    algebra.hold_divergence(d, dp, axes)
                } else {
                    0
                };
            }
            next_holds.reserve(cache.pair_holds.len());
            for &(eid, u, v) in &cache.pair_holds {
                let e = &self.holds[eid];
                let coupling = HoldCoupling {
                    curl: self.scratch.hold_curl[eid],
                    div_grad: self.scratch.hold_div[u] - self.scratch.hold_div[v],
                    tri_count: self.scratch.hold_tri_cnt[eid],
                };
                let nv = algebra.hold_step(
                    &self.marks[u].state,
                    &self.marks[u].prev,
                    &self.marks[v].state,
                    &self.marks[v].prev,
                    e.val,
                    e.prev_val,
                    coupling,
                    axes,
                );
                next_holds.push((eid, nv));
            }
        }
        if trace_dyn {
            for (u, ns) in next_states.drain(..) {
                let old = std::mem::replace(&mut self.marks[u].state, ns);
                self.marks[u].prev = old;
                report.moved_traces += 1;
            }
        } else {
            for &u in &cache.scope {
                self.marks[u].prev = self.marks[u].state.clone();
                report.moved_traces += 1;
            }
        }
        if self.scratch.hold_accel.len() < self.holds.len() {
            self.scratch.hold_accel.resize(self.holds.len(), 0);
        }
        for &(eid, nv) in &next_holds {
            let old = self.holds[eid].val;
            let old_prev = self.holds[eid].prev_val;
            let accel = ((nv as i128) - (old as i128)) - ((old as i128) - (old_prev as i128));
            self.scratch.hold_accel[eid] = accel.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            self.holds[eid].prev_val = old;
            self.holds[eid].val = nv;
        }
        self.scratch.next_holds = next_holds;
    }

    #[allow(clippy::type_complexity)]
    fn measure_remainders<A: DistinctionAlgebra<S>>(
        &self,
        cache: &RegimeFlatCache,
        spec: &RegimeSpec,
        algebra: &A,
        report: &mut StepReport,
    ) -> (
        Vec<(HoldId, Remainder)>,
        Vec<(HoldId, MarkId, MarkId, AxisId, i64)>,
        Vec<(MarkId, AxisId, i64)>,
    ) {
        let mut split_candidates: Vec<(HoldId, Remainder)> = Vec::new();
        let mut merge_candidates: Vec<(HoldId, MarkId, MarkId, AxisId, i64)> = Vec::new();
        let mut topdown_unfolds: Vec<(MarkId, AxisId, i64)> = Vec::new();

        for &(eid, u, v) in &cache.pair_holds {
            let (_, axis, mag) =
                algebra.diff1(&self.marks[u].state, &self.marks[v].state, &spec.active_axes);
            if mag > report.max_magnitude {
                report.max_magnitude = mag;
            }
            if mag > spec.hold_limit {
                let has_folded = matches!(self.marks[u].kind, MarkKind::Folded(_))
                    || matches!(self.marks[v].kind, MarkKind::Folded(_));
                if has_folded {
                    if matches!(self.marks[u].kind, MarkKind::Folded(_)) {
                        topdown_unfolds.push((u, axis, mag));
                    }
                    if matches!(self.marks[v].kind, MarkKind::Folded(_)) {
                        topdown_unfolds.push((v, axis, mag));
                    }
                } else if spec.allow_split {
                    split_candidates.push((
                        eid,
                        Remainder {
                            locus: vec![u, v],
                            axis,
                            magnitude: mag,
                        },
                    ));
                }
            }
            if spec.record_remainders && mag > 0 {
                report.active_remainders.push(Remainder {
                    locus: vec![u, v],
                    axis,
                    magnitude: mag,
                });
            }
            if spec.allow_merge
                && spec.merge_floor > 0
                && mag < spec.merge_floor
                && !matches!(self.marks[u].kind, MarkKind::Folded(_))
                && !matches!(self.marks[v].kind, MarkKind::Folded(_))
            {
                merge_candidates.push((eid, u, v, axis, mag));
            }
        }

        if spec.allow_split || spec.record_remainders {
            for &(eid, a, b, c) in &cache.tri_holds {
                let mut worst: Option<Remainder> = None;
                for &(u, v) in &[(a, b), (a, c), (b, c)] {
                    if self.has_pair_hold(u, v) {
                        continue;
                    }
                    let (_, axis, mag) = algebra.diff1(
                        &self.marks[u].state,
                        &self.marks[v].state,
                        &spec.active_axes,
                    );
                    if worst.as_ref().is_none_or(|w| mag > w.magnitude) {
                        worst = Some(Remainder {
                            locus: vec![u, v],
                            axis,
                            magnitude: mag,
                        });
                    }
                }
                if let Some(rem) = worst {
                    if rem.magnitude > report.max_magnitude {
                        report.max_magnitude = rem.magnitude;
                    }
                    if spec.allow_split && rem.magnitude > spec.hold_limit {
                        split_candidates.push((eid, rem.clone()));
                    }
                    if spec.record_remainders && rem.magnitude > 0 {
                        report.active_remainders.push(rem);
                    }
                }
            }

            for &(eid, [a, b, c, d]) in &cache.quad_holds {
                let mut worst: Option<Remainder> = None;
                for &(u, v) in &[(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)] {
                    if self.has_pair_hold(u, v) {
                        continue;
                    }
                    let (_, axis, mag) = algebra.diff1(
                        &self.marks[u].state,
                        &self.marks[v].state,
                        &spec.active_axes,
                    );
                    if worst.as_ref().is_none_or(|w| mag > w.magnitude) {
                        worst = Some(Remainder {
                            locus: vec![u, v],
                            axis,
                            magnitude: mag,
                        });
                    }
                }
                if let Some(rem) = worst {
                    if rem.magnitude > report.max_magnitude {
                        report.max_magnitude = rem.magnitude;
                    }
                    if spec.allow_split && rem.magnitude > spec.hold_limit {
                        split_candidates.push((eid, rem.clone()));
                    }
                    if spec.record_remainders && rem.magnitude > 0 {
                        report.active_remainders.push(rem);
                    }
                }
            }

            for &eid in &cache.high_holds {
                let members = &self.holds[eid].members;
                let mut worst: Option<Remainder> = None;
                for i in 0..members.len() {
                    for j in (i + 1)..members.len() {
                        let (u, v) = (members[i], members[j]);
                        let (_, axis, mag) = algebra.diff1(
                            &self.marks[u].state,
                            &self.marks[v].state,
                            &spec.active_axes,
                        );
                        if worst.as_ref().is_none_or(|w| mag > w.magnitude) {
                            worst = Some(Remainder {
                                locus: vec![u, v],
                                axis,
                                magnitude: mag,
                            });
                        }
                    }
                }
                if let Some(rem) = worst {
                    if rem.magnitude > report.max_magnitude {
                        report.max_magnitude = rem.magnitude;
                    }
                    if spec.allow_split && rem.magnitude > spec.hold_limit {
                        split_candidates.push((eid, rem.clone()));
                    }
                    if spec.record_remainders && rem.magnitude > 0 {
                        report.active_remainders.push(rem);
                    }
                }
            }
        }

        (split_candidates, merge_candidates, topdown_unfolds)
    }

    fn apply_splits<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        mut split_candidates: Vec<(HoldId, Remainder)>,
        spec: &RegimeSpec,
        algebra: &A,
        rng: &mut u64,
        report: &mut StepReport,
    ) {
        let protect_diff2 = spec.preserve_diff2;
        if *rng != 0 {
            shuffle_slice(&mut split_candidates, rng);
        } else {
            split_candidates.sort_by_key(|a| std::cmp::Reverse(a.1.magnitude));
        }
        let mut splits_done = 0usize;
        let mut new_mediators: Vec<MarkId> = Vec::new();
        let mut live_trace_cnt = if spec.max_traces > 0 {
            self.active_trace_count()
        } else {
            0
        };

        for (eid, rem) in split_candidates {
            if splits_done >= spec.split_cap {
                break;
            }
            if spec.max_traces > 0 && live_trace_cnt >= spec.max_traces {
                break;
            }
            if !self.holds[eid].active {
                continue;
            }
            let old_members = self.holds[eid].members.clone();
            let mut extra_attach: Vec<MarkId> = Vec::new();
            if old_members.len() == 2 {
                let (u, v) = (old_members[0], old_members[1]);
                if !self.marks[u].active
                    || !self.marks[v].active
                    || !algebra.allow_split_pair(
                        &self.marks[u].state,
                        &self.marks[u].prev,
                        &self.marks[v].state,
                        &self.marks[v].prev,
                        &spec.active_axes,
                    )
                {
                    continue;
                }
                let (_, _, live_mag) = algebra.diff1(
                    &self.marks[u].state,
                    &self.marks[v].state,
                    &spec.active_axes,
                );
                if live_mag <= spec.hold_limit {
                    continue;
                }
                if spec.split_min_common > 0 {
                    let common = self.common_pair_neighbors(u, v);
                    if common.len() < spec.split_min_common {
                        continue;
                    }
                    let limit = if spec.max_degree > 0 {
                        spec.max_degree.saturating_sub(2)
                    } else {
                        usize::MAX
                    };
                    if self.auto_triples {
                        if common.len() > limit
                            || (spec.max_degree > 0
                                && common.iter().any(|&c| self.pair_degree(c) >= spec.max_degree))
                        {
                            continue;
                        }
                        extra_attach = common;
                    } else {
                        extra_attach = common
                            .into_iter()
                            .filter(|&c| {
                                spec.max_degree == 0 || self.pair_degree(c) < spec.max_degree
                            })
                            .take(limit)
                            .collect();
                        if extra_attach.len() < spec.split_min_common {
                            continue;
                        }
                    }
                }
            }

            let locus_states: Vec<&S> = rem.locus.iter().map(|&m| &self.marks[m].state).collect();
            let prev_locus: Vec<&S> = rem.locus.iter().map(|&m| &self.marks[m].prev).collect();
            let med_state = algebra.mediate_split(&locus_states, &rem, &spec.active_axes);
            let med_prev =
                algebra.mediate_split_prev(&prev_locus, &med_state, &rem, &spec.active_axes);

            if protect_diff2 {
                let mut d2_before = 0i64;
                let mut d2_after = 0i64;
                if old_members.len() == 2 {
                    let (u, v) = (old_members[0], old_members[1]);
                    for &te_id in &self.incident[u] {
                        let te = &self.holds[te_id];
                        if te.active
                            && te.kind == HoldKind::Link
                            && te.members.len() == 3
                            && te.members.contains(&v)
                            && let Some(&t) = te.members.iter().find(|&&x| x != u && x != v)
                        {
                            let su = &self.marks[u].state;
                            let sv = &self.marks[v].state;
                            let st = &self.marks[t].state;
                            d2_before +=
                                self.triple_diff2_sum(algebra, su, sv, st, &spec.active_axes);
                            d2_after += self.triple_diff2_sum(
                                algebra,
                                su,
                                &med_state,
                                st,
                                &spec.active_axes,
                            );
                            d2_after += self.triple_diff2_sum(
                                algebra,
                                &med_state,
                                sv,
                                st,
                                &spec.active_axes,
                            );
                        }
                    }
                } else if old_members.len() == 3 {
                    let (a, b, c) = (old_members[0], old_members[1], old_members[2]);
                    d2_before = self.triple_diff2_sum(
                        algebra,
                        &self.marks[a].state,
                        &self.marks[b].state,
                        &self.marks[c].state,
                        &spec.active_axes,
                    );
                    let u = rem.locus[0];
                    let v = rem.locus[1];
                    if let Some(&other) = old_members.iter().find(|&&x| x != u && x != v) {
                        let so = &self.marks[other].state;
                        d2_after += self.triple_diff2_sum(
                            algebra,
                            so,
                            &self.marks[u].state,
                            &med_state,
                            &spec.active_axes,
                        );
                        d2_after += self.triple_diff2_sum(
                            algebra,
                            so,
                            &self.marks[v].state,
                            &med_state,
                            &spec.active_axes,
                        );
                    }
                }
                if d2_before > 0 && d2_after * DIFF2_KEEP_DEN < d2_before * DIFF2_KEEP_NUM {
                    report.events.push(StepEvent::SplitBlockedDiff2 {
                        regime,
                        hold: eid,
                        diff2_before: d2_before,
                        diff2_after: d2_after,
                    });
                    continue;
                }
            }

            let med = self.add_trace(med_state.clone());
            self.marks[med].prev = med_prev;
            live_trace_cnt += 1;
            new_mediators.push(med);

            if old_members.len() == 2 {
                let (u, v) = (old_members[0], old_members[1]);

                let inc_u: Vec<HoldId> = self.incident[u].clone();
                let mut shared_tri_ids: Vec<HoldId> = Vec::new();
                let mut shared_quad_ids: Vec<HoldId> = Vec::new();
                for te_id in inc_u {
                    let te = &self.holds[te_id];
                    if te.active && te.kind == HoldKind::Link && te.members.contains(&v) {
                        if te.members.len() == 3 {
                            shared_tri_ids.push(te_id);
                        } else if te.members.len() == 4 {
                            shared_quad_ids.push(te_id);
                        }
                    }
                }
                let had_tris = !shared_tri_ids.is_empty();
                let mut thirds: Vec<MarkId> = Vec::new();
                let mut child_triples: Vec<Vec<MarkId>> = Vec::new();
                for &te_id in &shared_tri_ids {
                    let ms = self.holds[te_id].members.clone();
                    if let Some(&third) = ms.iter().find(|&&x| x != u && x != v) {
                        thirds.push(third);
                        if !self.auto_triples {
                            let c1: Vec<MarkId> =
                                ms.iter().map(|&x| if x == v { med } else { x }).collect();
                            let c2: Vec<MarkId> =
                                ms.iter().map(|&x| if x == u { med } else { x }).collect();
                            child_triples.push(c1);
                            child_triples.push(c2);
                        }
                    }
                }
                thirds.sort_unstable();
                thirds.dedup();

                let old_val = self.holds[eid].val;
                let old_prev = self.holds[eid].prev_val;
                self.deactivate_hold(eid);
                if !self.auto_triples {
                    for te_id in shared_tri_ids {
                        self.deactivate_hold(te_id);
                    }
                }

                let h_um = self.add_hold(vec![u, med]);
                let h_mv = self.add_hold(vec![med, v]);
                let half_val = old_val / 2;
                let half_prev = old_prev / 2;
                self.holds[h_um].val = half_val;
                self.holds[h_um].prev_val = half_prev;
                self.holds[h_mv].val = old_val - half_val;
                self.holds[h_mv].prev_val = old_prev - half_prev;

                if self.auto_triples {
                    if spec.split_min_common > 0 {
                        for &c in &extra_attach {
                            if !self.has_pair_hold(med, c) {
                                self.add_hold(vec![med, c]);
                            }
                        }
                    } else {
                        for &third in &thirds {
                            if !self.has_pair_hold(med, third) {
                                self.add_hold(vec![med, third]);
                            }
                        }
                    }
                } else {
                    for &third in &thirds {
                        if !self.has_pair_hold(med, third) {
                            self.add_hold(vec![med, third]);
                        }
                    }
                    for tri in child_triples {
                        self.add_hold(tri);
                    }

                    for &c in &extra_attach {
                        if !self.has_pair_hold(med, c) {
                            self.add_hold(vec![med, c]);
                        }
                        if had_tris {
                            if !self.has_triple_hold(med, u, c) {
                                self.add_hold(vec![med, u, c]);
                            }
                            if !self.has_triple_hold(med, v, c) {
                                self.add_hold(vec![med, v, c]);
                            }
                        }
                    }

                    if had_tris {
                        let mut attached = thirds;
                        attached.extend(extra_attach.iter().copied());
                        attached.sort_unstable();
                        attached.dedup();
                        for i in 0..attached.len() {
                            for j in (i + 1)..attached.len() {
                                let (a, b) = (attached[i], attached[j]);
                                if self.has_pair_hold(a, b) && !self.has_triple_hold(med, a, b) {
                                    self.add_hold(vec![med, a, b]);
                                }
                            }
                        }
                    }
                }

                for qe_id in shared_quad_ids {
                    let ms = self.holds[qe_id].members.clone();
                    self.deactivate_hold(qe_id);
                    let others: Vec<MarkId> =
                        ms.iter().copied().filter(|&x| x != u && x != v).collect();
                    if others.len() == 2 {
                        let (p, q) = (others[0], others[1]);
                        if !self.has_pair_hold(med, p) {
                            self.add_hold(vec![med, p]);
                        }
                        if !self.has_pair_hold(med, q) {
                            self.add_hold(vec![med, q]);
                        }
                        if !self.has_triple_hold(med, p, q) {
                            self.add_hold(vec![med, p, q]);
                        }
                    }
                    let q1: Vec<MarkId> =
                        ms.iter().map(|&x| if x == v { med } else { x }).collect();
                    let q2: Vec<MarkId> =
                        ms.iter().map(|&x| if x == u { med } else { x }).collect();
                    self.add_hold(q1);
                    self.add_hold(q2);
                }
            } else {
                self.deactivate_hold(eid);
                let u = rem.locus[0];
                let v = rem.locus[1];
                let left: Vec<MarkId> = old_members
                    .iter()
                    .map(|&m| if m == v { med } else { m })
                    .collect();
                let right: Vec<MarkId> = old_members
                    .iter()
                    .map(|&m| if m == u { med } else { m })
                    .collect();
                self.add_hold(left);
                self.add_hold(right);
            }

            report.events.push(StepEvent::Split {
                regime,
                old_hold: eid,
                mediator: med,
                axis: rem.axis,
                magnitude: rem.magnitude,
            });
            splits_done += 1;
        }
        if !new_mediators.is_empty() {
            self.bind_scope(regime, new_mediators);
        }
    }

    /// Exact Dey–Edelsbrunner–Guha 3D simplicial link condition for edge contraction `(u, v) -> u`:
    /// guarantees that contracting `(u, v)` preserves closed 3-manifold topology (`∂T = 0`,
    /// no pinched faces/edges, no collapsed duplicate tetrahedra).
    /// Returns `true` vacuously when neither `u` nor `v` has incident 4-ary `Link` holds.
    fn satisfies_3d_link_condition(&self, u: MarkId, v: MarkId) -> bool {
        let mut quads_u: Vec<[MarkId; 4]> = Vec::new();
        let mut quads_v: Vec<[MarkId; 4]> = Vec::new();
        for &hid in &self.incident[u] {
            let h = &self.holds[hid];
            if h.active && h.kind == HoldKind::Link && h.members.len() == 4 {
                quads_u.push([h.members[0], h.members[1], h.members[2], h.members[3]]);
            }
        }
        for &hid in &self.incident[v] {
            let h = &self.holds[hid];
            if h.active && h.kind == HoldKind::Link && h.members.len() == 4 {
                quads_v.push([h.members[0], h.members[1], h.members[2], h.members[3]]);
            }
        }
        if quads_u.is_empty() && quads_v.is_empty() {
            return true;
        }

        // Collect 0-simplices `w` and 1-simplices `(a, b)` in `Lk(u, v)` (quads containing both `u` and `v`).
        let mut lk0_uv: Vec<MarkId> = Vec::new();
        let mut lk1_uv: Vec<(MarkId, MarkId)> = Vec::new();
        for &q in &quads_u {
            if !q.contains(&v) {
                continue;
            }
            let mut rem = [0usize; 2];
            let mut k = 0usize;
            for &m in &q {
                if m != u && m != v {
                    rem[k] = m;
                    k += 1;
                }
            }
            if k == 2 {
                let (a, b) = if rem[0] < rem[1] {
                    (rem[0], rem[1])
                } else {
                    (rem[1], rem[0])
                };
                lk0_uv.push(a);
                lk0_uv.push(b);
                lk1_uv.push((a, b));
            }
        }
        if lk1_uv.len() < 3 {
            return false;
        }
        lk0_uv.sort_unstable();
        lk0_uv.dedup();
        lk1_uv.sort_unstable();
        lk1_uv.dedup();

        // 1. 0-link condition: `Lk_0(u) ∩ Lk_0(v) == Lk_0(u, v)`.
        for w in self.common_pair_neighbors(u, v) {
            if lk0_uv.binary_search(&w).is_err() {
                return false;
            }
        }

        // Collect `Lk_1(u)` (edges `{a, b}` with `a, b ∉ {u, v}` forming a face `(u, a, b)` of a quad at `u`).
        let mut lk1_u: Vec<(MarkId, MarkId)> = Vec::new();
        for &q in &quads_u {
            let mut others = [0usize; 3];
            let mut k = 0usize;
            for &m in &q {
                if m != u {
                    others[k] = m;
                    k += 1;
                }
            }
            if k == 3 {
                for &(x, y) in &[
                    (others[0], others[1]),
                    (others[0], others[2]),
                    (others[1], others[2]),
                ] {
                    if x != v && y != v {
                        lk1_u.push(if x < y { (x, y) } else { (y, x) });
                    }
                }
            }
        }
        lk1_u.sort_unstable();
        lk1_u.dedup();

        // 2. 1-link & 2-link conditions over all surviving quads at `v`.
        for &q in &quads_v {
            if q.contains(&u) {
                continue;
            }
            let mut others = [0usize; 3];
            let mut k = 0usize;
            for &m in &q {
                if m != v {
                    others[k] = m;
                    k += 1;
                }
            }
            if k == 3 {
                // 2-link: `Lk_2(u) ∩ Lk_2(v) == ∅` (no existing quad `(u, a, b, c)`).
                if self.has_quad_hold(u, others[0], others[1], others[2]) {
                    return false;
                }
                // 1-link: every `(a, b) ∈ Lk_1(u) ∩ Lk_1(v)` must lie in `Lk_1(u, v)`.
                for &(x, y) in &[
                    (others[0], others[1]),
                    (others[0], others[2]),
                    (others[1], others[2]),
                ] {
                    let edge = if x < y { (x, y) } else { (y, x) };
                    if lk1_u.binary_search(&edge).is_ok() && lk1_uv.binary_search(&edge).is_err() {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn apply_merge<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        mut merge_candidates: Vec<(HoldId, MarkId, MarkId, AxisId, i64)>,
        spec: &RegimeSpec,
        algebra: &A,
        rng: &mut u64,
        report: &mut StepReport,
    ) {
        if *rng != 0 {
            shuffle_slice(&mut merge_candidates, rng);
        }
        let cap = spec.merge_cap.max(1);
        let mut live_traces = if spec.min_traces > 0 {
            self.active_trace_count()
        } else {
            usize::MAX
        };
        let mut merges_done = 0usize;
        for (eid, raw_u, raw_v, axis, mag) in merge_candidates {
            if merges_done >= cap || (spec.min_traces > 0 && live_traces <= spec.min_traces) {
                break;
            }
            if !self.holds[eid].active || !self.marks[raw_u].active || !self.marks[raw_v].active {
                continue;
            }
            let (u, v) = if spec.merge_max_extra.is_some()
                && self.pair_degree(raw_v) > self.pair_degree(raw_u)
            {
                (raw_v, raw_u)
            } else {
                (raw_u, raw_v)
            };
            if !algebra.allow_merge_pair(
                &self.marks[u].state,
                &self.marks[u].prev,
                &self.marks[v].state,
                &self.marks[v].prev,
                &spec.active_axes,
            ) {
                continue;
            }
            let (_, _, live_mag) =
                algebra.diff1(&self.marks[u].state, &self.marks[v].state, &spec.active_axes);
            if live_mag >= spec.merge_floor {
                continue;
            }
            if let Some(max_extra) = spec.merge_max_extra {
                let common = self.common_pair_neighbors(u, v);
                if common.len() < 3 || common.iter().any(|&c| self.pair_degree(c) <= 3) {
                    continue;
                }
                let extra = self
                    .pair_neighbors(v)
                    .into_iter()
                    .filter(|&x| x != u && !self.has_pair_hold(u, x))
                    .count();
                if extra > max_extra {
                    continue;
                }
                let merged_deg = self.pair_degree(u).saturating_sub(1) + extra;
                if merged_deg < 4 || (spec.max_degree > 0 && merged_deg > spec.max_degree) {
                    continue;
                }
            }
            if !self.satisfies_3d_link_condition(u, v) {
                continue;
            }
            let kept_cur = self.marks[u].state.clone();
            let kept_prev = self.marks[u].prev.clone();
            let drop_cur = self.marks[v].state.clone();
            let drop_prev = self.marks[v].prev.clone();
            let merged = algebra.merge_traces(&kept_cur, &drop_cur);
            let merged_prev =
                algebra.merge_traces_prev(&kept_cur, &kept_prev, &drop_cur, &drop_prev, &merged);
            self.marks[u].prev = merged_prev;
            self.marks[u].state = merged;
            self.marks[v].active = false;
            live_traces = live_traces.saturating_sub(1);
            self.topo_version = self.topo_version.wrapping_add(1);
            self.deactivate_hold(eid);

            // Rewire incident `Hold` holds (deduplicating 2/3/4-ary holds) and redirect
            // any `Fold` / `FoldView.seed` anchored at `v` to the surviving trace `u`.
            let inc_v: Vec<HoldId> = self.incident[v].clone();
            for ve_id in inc_v {
                if !self.holds[ve_id].active {
                    continue;
                }
                match self.holds[ve_id].kind {
                    HoldKind::Link => {
                        if self.auto_triples && self.holds[ve_id].members.len() == 3 {
                            self.deactivate_hold(ve_id);
                            continue;
                        }
                        let old_len = self.holds[ve_id].members.len();
                        let old_val = self.holds[ve_id].val;
                        let old_prev = self.holds[ve_id].prev_val;
                        let mut new_members: Vec<MarkId> = Vec::new();
                        for &m in &self.holds[ve_id].members {
                            let mapped = if m == v { u } else { m };
                            if !new_members.contains(&mapped) {
                                new_members.push(mapped);
                            }
                        }
                        self.deactivate_hold(ve_id);
                        if new_members.len() != old_len {
                            continue;
                        }
                        let duplicate = match new_members.len() {
                            2 => self.has_pair_hold(new_members[0], new_members[1]),
                            3 => self.has_triple_hold(
                                new_members[0],
                                new_members[1],
                                new_members[2],
                            ),
                            4 => self.has_quad_hold(
                                new_members[0],
                                new_members[1],
                                new_members[2],
                                new_members[3],
                            ),
                            _ => false,
                        };
                        if new_members.len() >= 2 && !duplicate {
                            let is_pair = new_members.len() == 2;
                            let nhid = self.add_hold(new_members);
                            if is_pair {
                                self.holds[nhid].val = old_val;
                                self.holds[nhid].prev_val = old_prev;
                            }
                        }
                    }
                    HoldKind::Fold => {
                        let ms = self.holds[ve_id].members.clone();
                        if ms.len() >= 3 && ms[2] == v {
                            let fid = ms[0];
                            let reg = ms[1];
                            if let MarkKind::Folded(fv) = &mut self.marks[fid].kind
                                && fv.seed == v
                            {
                                fv.seed = u;
                            }
                            self.deactivate_hold(ve_id);
                            self.add_hold_with_kind(HoldKind::Fold, vec![fid, reg, u]);
                        }
                    }
                    HoldKind::Scope | HoldKind::Latent => {
                        let old_members = &self.holds[ve_id].members;
                        if old_members.len() >= 2 && old_members[1..].contains(&v) {
                            let mut cleaned = Vec::with_capacity(old_members.len());
                            cleaned.push(old_members[0]);
                            for &m in &old_members[1..] {
                                let mapped = if m == v { u } else { m };
                                if !cleaned[1..].contains(&mapped) {
                                    cleaned.push(mapped);
                                }
                            }
                            if let Some(pos) = self.incident[v].iter().position(|&id| id == ve_id) {
                                self.incident[v].swap_remove(pos);
                            }
                            if !self.incident[u].contains(&ve_id) {
                                self.incident[u].push(ve_id);
                            }
                            self.holds[ve_id].members = cleaned;
                        }
                    }
                }
            }
            self.background_remainders.push(Remainder {
                locus: vec![u, v],
                axis,
                magnitude: mag,
            });
            report.events.push(StepEvent::Merge {
                regime,
                hold: eid,
                kept: u,
                dropped: v,
                remainder: mag,
            });
            merges_done += 1;
        }
    }

    fn apply_topdown_unfolds<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        topdown_unfolds: Vec<(MarkId, AxisId, i64)>,
        algebra: &A,
        report: &mut StepReport,
    ) {
        let mut cascaded_meta: Vec<(MarkId, AxisId)> = Vec::new();
        for (fid, axis, mag) in topdown_unfolds {
            let mut owner_regime = None;
            if let MarkKind::Folded(fv) = &mut self.marks[fid].kind
                && fv.closed
            {
                fv.closed = false;
                fv.stable_ticks = 0;
                fv.unfolds += 1;
                owner_regime = Some(fv.regime);
            }
            if let Some(low_reg) = owner_regime {
                self.topo_version = self.topo_version.wrapping_add(1);
                cascaded_meta.push((low_reg, axis));
                report.events.push(StepEvent::Unfold {
                    regime,
                    folded: fid,
                    axis,
                    magnitude: mag,
                });
            }
        }
        for (low_reg, axis) in cascaded_meta {
            self.record_meta_remainder(low_reg, axis, algebra, report);
        }
    }

    /// Compute `FoldSummary` over all active `Hold` holds fully inside `live_ids` (`O(|C|)`).
    fn fold_summary<A: DistinctionAlgebra<S>>(
        &mut self,
        live_ids: &[MarkId],
        axes: &[AxisId],
        algebra: &A,
    ) -> FoldSummary {
        let mut fs = FoldSummary::default();
        let max_k = algebra.max_active_arity(axes).max(2);
        let n = self.marks.len();
        let stamp = self.scratch.next_stamp(n, self.holds.len());
        for &m in live_ids {
            self.scratch.in_scope_stamp[m] = stamp;
            let (_, _, rmag) = algebra.diff1(&self.marks[m].prev, &self.marks[m].state, axes);
            if rmag > fs.max_retention_diff {
                fs.max_retention_diff = rmag;
            }
        }
        for &u in live_ids {
            for &eid in &self.incident[u] {
                if self.scratch.seen_hold_stamp[eid] == stamp {
                    continue;
                }
                self.scratch.seen_hold_stamp[eid] = stamp;
                let e = &self.holds[eid];
                if !e.active
                    || e.kind != HoldKind::Link
                    || e.members.len() > max_k
                    || !e
                        .members
                        .iter()
                        .all(|&m| m < n && self.scratch.in_scope_stamp[m] == stamp)
                {
                    continue;
                }
                match e.members.len() {
                    2 => {
                        let (a, b) = (e.members[0], e.members[1]);
                        let (_, _, mag) =
                            algebra.diff1(&self.marks[a].state, &self.marks[b].state, axes);
                        fs.hold_pair_count += 1;
                        fs.sum_diff1 += mag;
                        if mag > fs.max_diff1 {
                            fs.max_diff1 = mag;
                        }
                    }
                    3 => {
                        let (a, b, c) = (e.members[0], e.members[1], e.members[2]);
                        let sa = &self.marks[a].state;
                        let (dab, _, _) = algebra.diff1(sa, &self.marks[b].state, axes);
                        let (dac, _, _) = algebra.diff1(sa, &self.marks[c].state, axes);
                        let (_, d2) = algebra.diff2(&dab, &dac, axes);
                        fs.sum_diff2 += d2;
                    }
                    4 => {
                        let (a, b, c, d) =
                            (e.members[0], e.members[1], e.members[2], e.members[3]);
                        let sa = &self.marks[a].state;
                        let (dab, _, _) = algebra.diff1(sa, &self.marks[b].state, axes);
                        let (dac, _, _) = algebra.diff1(sa, &self.marks[c].state, axes);
                        let (dad, _, _) = algebra.diff1(sa, &self.marks[d].state, axes);
                        fs.diff3_total += algebra.diff3(sa, &dab, &dac, &dad, axes);
                    }
                    _ => {
                        let s0 = &self.marks[e.members[0]].state;
                        let diffs: Vec<A::Diff> = e.members[1..]
                            .iter()
                            .map(|&mk| algebra.diff1(s0, &self.marks[mk].state, axes).0)
                            .collect();
                        fs.diff_high_total += algebra.diff_k(s0, &diffs, axes);
                    }
                }
            }
        }
        fs
    }

    fn evaluate_latent_holds<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        spec: &RegimeSpec,
        algebra: &A,
        report: &mut StepReport,
    ) {
        if regime >= self.incident.len() {
            return;
        }
        let mut latent_ids: Vec<HoldId> = self.incident[regime]
            .iter()
            .copied()
            .filter(|&eid| {
                let e = &self.holds[eid];
                e.active && e.kind == HoldKind::Latent && e.members.first() == Some(&regime)
            })
            .collect();
        if latent_ids.is_empty() {
            return;
        }
        latent_ids.sort_unstable();

        // Collect unique active candidate traces across all active latent holds on this regime.
        let mut unique_cands: Vec<MarkId> = Vec::new();
        for &hid in &latent_ids {
            for &u in &self.holds[hid].members[1..] {
                if u < self.marks.len() && self.marks[u].active {
                    unique_cands.push(u);
                }
            }
        }
        unique_cands.sort_unstable();
        unique_cands.dedup();

        // Phase 1: compute exact 1-hop incident hold-retention flux `∑ (val - prev_val)²` and
        // 2nd-order retention curvature `∑ (Δ²val)²` once per candidate trace.
        let mut cand_flux: Vec<(MarkId, i128)> = Vec::with_capacity(unique_cands.len());
        for &u in &unique_cands {
            let mut flux = 0i128;
            let mut accel = 0i128;
            for &pid in &self.pair_incident[u] {
                let h = &self.holds[pid];
                if h.active {
                    let e = (h.val as i128) - (h.prev_val as i128);
                    flux += e * e;
                    if pid < self.scratch.hold_accel.len() {
                        let de = self.scratch.hold_accel[pid] as i128;
                        accel += de * de;
                    }
                }
            }
            cand_flux.push((u, flux));
            let prev_copy = self.marks[u].prev.clone();
            algebra.latent_accumulate(
                &mut self.marks[u].state,
                &prev_copy,
                flux,
                accel,
                &spec.active_axes,
            );
        }

        // Phase 2: resolve each active latent hold at most once (deterministic winner by `(prio, u)`).
        for hid in latent_ids {
            if !self.holds[hid].active {
                continue;
            }
            let hold_val = self.holds[hid].val;
            let cands: Vec<MarkId> = self.holds[hid].members[1..].to_vec();
            let mut best: Option<(i64, MarkId)> = None;
            for &u in &cands {
                if u >= self.marks.len() || !self.marks[u].active {
                    continue;
                }
                let flux = cand_flux
                    .binary_search_by_key(&u, |&(id, _)| id)
                    .map(|idx| cand_flux[idx].1)
                    .unwrap_or(0);
                if let Some(prio) = algebra.latent_ready(
                    &self.marks[u].state,
                    &self.marks[u].prev,
                    hold_val,
                    flux,
                    &spec.active_axes,
                ) && best.is_none_or(|(bp, bu)| (prio, u) < (bp, bu))
                {
                    best = Some((prio, u));
                }
            }
            let Some((_, winner)) = best else {
                continue;
            };
            let partner_id = if cands.len() == 2 {
                let other = if cands[0] == winner { cands[1] } else { cands[0] };
                if other != winner && other < self.marks.len() && self.marks[other].active {
                    Some(other)
                } else {
                    None
                }
            } else {
                None
            };
            let value = if let Some(pid) = partner_id {
                if winner < pid {
                    let (left, right) = self.marks.split_at_mut(pid);
                    let w = &mut left[winner];
                    let p = &mut right[0];
                    algebra.resolve_latent(
                        &mut w.state,
                        &mut w.prev,
                        Some((&mut p.state, &mut p.prev)),
                        hold_val,
                        &spec.active_axes,
                    )
                } else {
                    let (left, right) = self.marks.split_at_mut(winner);
                    let p = &mut left[pid];
                    let w = &mut right[0];
                    algebra.resolve_latent(
                        &mut w.state,
                        &mut w.prev,
                        Some((&mut p.state, &mut p.prev)),
                        hold_val,
                        &spec.active_axes,
                    )
                }
            } else {
                let w = &mut self.marks[winner];
                algebra.resolve_latent(
                    &mut w.state,
                    &mut w.prev,
                    None,
                    hold_val,
                    &spec.active_axes,
                )
            };
            self.deactivate_hold(hid);
            report.events.push(StepEvent::LatentResolved {
                regime,
                hold: hid,
                winner,
                value,
            });
        }
    }

    fn evaluate_folds<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        spec: &RegimeSpec,
        algebra: &A,
        report: &mut StepReport,
    ) -> Vec<AxisId> {
        let mut folded_ids: Vec<MarkId> = Vec::new();
        for &eid in &self.incident[regime] {
            let e = &self.holds[eid];
            if e.active && e.kind == HoldKind::Fold && e.members.get(1) == Some(&regime) {
                let fid = e.members[0];
                if self.marks[fid].active {
                    folded_ids.push(fid);
                }
            }
        }

        folded_ids.sort_unstable();
        let mut unfold_axes: Vec<AxisId> = Vec::new();
        for fid in folded_ids {
            let (seed, radius, was_closed, prev_inv, prev_stable) = match &self.marks[fid].kind {
                MarkKind::Folded(fv) => {
                    (fv.seed, fv.radius, fv.closed, fv.invariant, fv.stable_ticks)
                }
                _ => continue,
            };
            let live_ids = self.reachable_traces_scratch(seed, radius);
            if live_ids.is_empty() {
                if was_closed {
                    if let MarkKind::Folded(fv) = &mut self.marks[fid].kind {
                        fv.closed = false;
                        fv.stable_ticks = 0;
                        fv.unfolds += 1;
                    }
                    self.topo_version = self.topo_version.wrapping_add(1);
                    report.events.push(StepEvent::Unfold {
                        regime,
                        folded: fid,
                        axis: 0,
                        magnitude: spec.hold_limit.saturating_add(1),
                    });
                }
                continue;
            }
            let summary = self.fold_summary(&live_ids, &spec.active_axes, algebra);
            let live_states: Vec<&S> = live_ids.iter().map(|&m| &self.marks[m].state).collect();
            let proj = algebra.project_invariant(&live_states, &summary, &spec.active_axes);
            let lifted_opt = algebra.lift_state(&live_states, &proj, &spec.active_axes);
            let breached =
                proj.magnitude > spec.hold_limit || (was_closed && proj.invariant != prev_inv);

            if was_closed && breached {
                if let MarkKind::Folded(fv) = &mut self.marks[fid].kind {
                    fv.closed = false;
                    fv.stable_ticks = 0;
                    fv.unfolds += 1;
                    fv.invariant = proj.invariant;
                }
                self.topo_version = self.topo_version.wrapping_add(1);
                if let Some(ls) = lifted_opt {
                    self.marks[fid].prev = self.marks[fid].state.clone();
                    self.marks[fid].state = ls;
                }
                unfold_axes.push(proj.axis);
                report.events.push(StepEvent::Unfold {
                    regime,
                    folded: fid,
                    axis: proj.axis,
                    magnitude: proj.magnitude,
                });
            } else if !was_closed {
                let stable = if proj.magnitude <= spec.hold_limit
                    && (prev_stable == 0 || proj.invariant == prev_inv)
                {
                    prev_stable + 1
                } else {
                    0
                };
                let now_closed = !breached && stable >= spec.closure_window;
                if let MarkKind::Folded(fv) = &mut self.marks[fid].kind {
                    fv.invariant = proj.invariant;
                    fv.stable_ticks = stable;
                    fv.closed = now_closed;
                }
                if now_closed {
                    self.topo_version = self.topo_version.wrapping_add(1);
                    if let Some(ls) = lifted_opt {
                        self.marks[fid].prev = ls.clone();
                        self.marks[fid].state = ls;
                    }
                    report.events.push(StepEvent::FoldClosed {
                        regime,
                        folded: fid,
                        invariant: proj.invariant,
                    });
                }
            } else if let Some(ls) = lifted_opt {
                self.marks[fid].prev = self.marks[fid].state.clone();
                self.marks[fid].state = ls;
            }
        }
        unfold_axes
    }

    fn record_meta_remainder<A: DistinctionAlgebra<S>>(
        &mut self,
        target_regime: MarkId,
        axis: AxisId,
        algebra: &A,
        report: &mut StepReport,
    ) {
        let trigger_revise = if let MarkKind::Regime(r) = &mut self.marks[target_regime].kind {
            let cnt = r.meta_ledger.entry(axis).or_insert(0);
            *cnt += 1;
            r.revise_after > 0 && *cnt >= r.revise_after
        } else {
            false
        };
        if trigger_revise
            && let MarkKind::Regime(r) = &mut self.marks[target_regime].kind
        {
            algebra.revise_regime(r, axis);
            r.meta_ledger.insert(axis, 0);
            let rev = r.revisions;
            report.events.push(StepEvent::RegimeRevised {
                regime: target_regime,
                promoted_axis: axis,
                revision: rev,
            });
        }
    }

    fn apply_revisions<A: DistinctionAlgebra<S>>(
        &mut self,
        regime: MarkId,
        unfold_axes: Vec<AxisId>,
        algebra: &A,
        report: &mut StepReport,
    ) {
        for axis in unfold_axes {
            self.record_meta_remainder(regime, axis, algebra, report);
        }
    }
}
