//! Unified boundary-free closed-sphere unfolding (`S¹`, `S²`, `S³`) and coupled topology
//! evolution strictly inside `relog_dc::Fabric::step_regime`.
//!
//! Hard invariants:
//! - ZERO spatial coordinates `(x, y, z)`.
//! - ZERO floating-point arithmetic (`f32`/`f64`).
//! - ZERO boxes, outer walls, sponges, or 6-lobed frontier scaffolding (`Bud`/`Flip`/`rank`/`ph`).
//! - Single universal unfolding rule across 1D (`S¹`), 2D (`S²`), and 3D (`S³`):
//!   `diff1 + Split` inside `relog_dc::Fabric::step_regime` starting from the minimal `2(d + 1)`
//!   integer cross-polytope seed (`∂T = 0`).

use relog_dc::{DistinctionAlgebra, Fabric, HoldKind, MarkId, MarkKind, RegimeSpec, StepEvent};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_CHARGE_B, AXIS_CHARGE_L, AXIS_E2, PhiAlgebra, PhiState, Q_R, TopoConfig, det4_i128,
    project_s3,
};
use crate::core::rng::Rng;

/// Minimal closed boundary-free cross-polytope seed (`2(d + 1)` integer traces, `∂T = 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedShape {
    /// Closed 1-sphere circle `S¹` (`4`-trace square, `4` pair holds).
    ClosedS1,
    /// Closed 2-sphere `S²` (`6`-trace octahedron, `12` pair holds, `8` triangles).
    ClosedS2,
    /// Closed 3-sphere `S³` (`8`-trace 16-cell, `24` pair holds, `16` oriented 4-ary tetrahedra).
    #[default]
    ClosedS3,
}

/// Pure integer-only unfolding parameters for closed-sphere `PhiSpace`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphConfig {
    /// Closed cross-polytope seed dimension (`closed_s1`, `closed_s2`, or `closed_s3`).
    #[serde(default)]
    pub seed_shape: SeedShape,
    /// Falsification A/B control: when `true`, replace longest-`diff1` Rivara bisection with
    /// shuffled random edge splitting (`shuffle_seed != 0`).
    #[serde(default)]
    pub random_split: bool,
}

impl GraphConfig {
    pub const fn closed_s1() -> Self {
        Self {
            seed_shape: SeedShape::ClosedS1,
            random_split: false,
        }
    }

    pub const fn closed_s2() -> Self {
        Self {
            seed_shape: SeedShape::ClosedS2,
            random_split: false,
        }
    }

    pub const fn closed_s3() -> Self {
        Self {
            seed_shape: SeedShape::ClosedS3,
            random_split: false,
        }
    }

    pub const fn closed_s3_random_control() -> Self {
        Self {
            seed_shape: SeedShape::ClosedS3,
            random_split: true,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Autonomous relational space backed strictly by `relog_dc::Fabric<PhiState>`.
#[derive(Clone, Debug)]
pub struct PhiSpace {
    pub fabric: Fabric<PhiState>,
    /// First-class unfolding regime mark `m_g` inside `fabric`.
    pub growth_reg: MarkId,
    /// Read-only integer snapshot of unfolded `Sᵈ` states immediately after `unfold_to`
    /// (NEVER read by `PhiAlgebra` or `Fabric` during subsequent physics).
    unfold_q: Vec<[i32; 4]>,
    /// Total unfolding ticks elapsed.
    pub ticks: usize,
    pub config: GraphConfig,
    rng: Rng,
}

impl PhiSpace {
    /// Initialize the minimal closed cross-polytope (`S¹`, `S²`, or `S³`) strictly inside a fresh
    /// `relog_dc::Fabric<PhiState>` with zero box, zero walls, and zero coordinates.
    ///
    /// A tiny deterministic integer tie-break (`±1..±3` projected onto `S³`) distinguishes
    /// independent seeds while keeping exact `∂T = 0` and exact `diff3 = +1` (for `S³`).
    pub fn new(config: GraphConfig, seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let qr = Q_R as i64;
        let (mut fabric, n_seed) = match config.seed_shape {
            SeedShape::ClosedS1 => (Fabric::new(), 4usize),
            SeedShape::ClosedS2 | SeedShape::ClosedS3 => (
                Fabric::with_auto_triples(),
                if config.seed_shape == SeedShape::ClosedS2 {
                    6
                } else {
                    8
                },
            ),
        };

        let all_poles: [[i64; 4]; 8] = [
            [qr, 0, 0, 0],
            [-qr, 0, 0, 0],
            [0, qr, 0, 0],
            [0, -qr, 0, 0],
            [0, 0, qr, 0],
            [0, 0, -qr, 0],
            [0, 0, 0, qr],
            [0, 0, 0, -qr],
        ];
        let active_dims = n_seed / 2;
        for &raw in all_poles.iter().take(n_seed) {
            let mut p = raw;
            for c in p.iter_mut().take(active_dims) {
                let jitter = (rng.next_u32() % 7) as i64 - 3;
                *c += jitter;
            }
            let q = project_s3(p, [Q_R, 0, 0, 0]);
            fabric.add_trace(PhiState::with_q(q, false));
        }

        // Cross-polytope 1-skeleton: all pairs except antipodes `2k` and `2k + 1`.
        for i in 0..n_seed {
            for j in (i + 1)..n_seed {
                if (i ^ 1) != j {
                    fabric.add_hold(vec![i, j]);
                }
            }
        }

        // For `ClosedS3`, add the 16 oriented 4-ary tetrahedra (`∂T = 0`, `det4 < 0` so a `+1`
        // hedgehog gives `diff3 = +1`).
        if config.seed_shape == SeedShape::ClosedS3 {
            for s0 in 0..2 {
                for s1 in 0..2 {
                    for s2 in 0..2 {
                        for s3 in 0..2 {
                            let mut t = [s0, 2 + s1, 4 + s2, 6 + s3];
                            let qa = fabric.marks[t[0]].state.q.map(|x| x as i64);
                            let qb = fabric.marks[t[1]].state.q.map(|x| x as i64);
                            let qc = fabric.marks[t[2]].state.q.map(|x| x as i64);
                            let qd = fabric.marks[t[3]].state.q.map(|x| x as i64);
                            if det4_i128(qa, qb, qc, qd) > 0 {
                                t.swap(2, 3);
                            }
                            fabric.add_hold(t.to_vec());
                        }
                    }
                }
            }
        }

        let growth_reg = fabric.add_regime(
            RegimeSpec {
                tag: 1,
                active_axes: vec![AXIS_E2],
                allow_split: true,
                hold_limit: 1,
                split_cap: 4,
                shuffle_seed: if config.random_split {
                    rng.next_u64().max(1)
                } else {
                    0
                },
                ..Default::default()
            },
            PhiState::rest(),
        );
        fabric.bind_scope(growth_reg, (0..n_seed).collect());

        Self {
            fabric,
            growth_reg,
            unfold_q: Vec::new(),
            ticks: 0,
            config,
            rng,
        }
    }

    /// Convenience constructor for a closed boundary-free 3-sphere `S³`.
    pub fn new_closed_s3(seed: u32) -> Self {
        Self::new(GraphConfig::closed_s3(), seed)
    }

    /// Unfold the closed sphere strictly inside `relog_dc::Fabric::step_regime` via `diff1 + Split`
    /// (Rivara longest-edge bisection in synchronous waves) until `active_trace_count() >= target_nodes`.
    /// Snapshots the integer unfolded states `unfold_q` upon completion.
    pub fn unfold_to(&mut self, target_nodes: usize, max_ticks: usize) -> usize {
        let alg = PhiAlgebra {
            stiffness_q: 0,
            skyrme_q: 0,
            ..PhiAlgebra::default()
        };
        let mut steps = 0usize;
        while self.active_trace_count() < target_nodes && steps < max_ticks {
            let live = self.active_trace_count();
            let wave_cap = (live / 2).max(4);
            if let Some(spec) = self.fabric.regime_spec_mut(self.growth_reg) {
                spec.max_traces = target_nodes;
                spec.split_cap = wave_cap;
                if self.config.random_split {
                    spec.shuffle_seed = self.rng.next_u64().max(1);
                }
            }
            let report = self.fabric.step_regime(self.growth_reg, &alg);
            self.ticks += 1;
            steps += 1;
            let any_split = report
                .events
                .iter()
                .any(|ev| matches!(ev, StepEvent::Split { .. }));
            if !any_split {
                break;
            }
        }
        self.unfold_q = self.fabric.marks.iter().map(|m| m.state.q).collect();
        steps
    }

    /// Alias for [`PhiSpace::unfold_to`] (kept for `ClosedS3` callers).
    #[inline]
    pub fn unfold_s3_to(&mut self, target_nodes: usize, max_ticks: usize) -> usize {
        self.unfold_to(target_nodes, max_ticks)
    }

    /// Alias for [`PhiSpace::unfold_to`] across experiments.
    #[inline]
    pub fn grow_to(&mut self, target_nodes: usize, max_ticks: usize) -> usize {
        self.unfold_to(target_nodes, max_ticks)
    }

    /// Read-only integer snapshot of unfolded sphere states immediately after `unfold_to`.
    #[inline]
    pub fn unfold_q(&self) -> &[[i32; 4]] {
        &self.unfold_q
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.fabric.marks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fabric.marks.is_empty()
    }

    #[inline]
    pub fn is_trace(&self, u: MarkId) -> bool {
        u < self.fabric.marks.len()
            && self.fabric.marks[u].active
            && matches!(self.fabric.marks[u].kind, MarkKind::Trace)
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.fabric.active_hold_count(2)
    }

    #[inline]
    pub fn has_edge(&self, u: MarkId, v: MarkId) -> bool {
        self.fabric.has_pair_hold(u, v)
    }

    #[inline]
    pub fn deg(&self, u: MarkId) -> usize {
        self.fabric.pair_degree(u)
    }

    #[inline]
    pub fn active_trace_count(&self) -> usize {
        self.fabric.active_trace_count()
    }

    /// Advance one autonomous tick on `growth_reg` using a caller-supplied `PhiAlgebra`
    /// (supports simultaneous unfolding `Split` + field evolution in one regime).
    pub fn step_with(&mut self, max_nodes: usize, alg: &PhiAlgebra) -> bool {
        self.ticks += 1;
        if let Some(spec) = self.fabric.regime_spec_mut(self.growth_reg) {
            spec.max_traces = max_nodes;
        }
        let report = self.fabric.step_regime(self.growth_reg, alg);
        report
            .events
            .iter()
            .any(|ev| matches!(ev, StepEvent::Split { .. } | StepEvent::Merge { .. }))
    }

    /// Build a read-only adjacency snapshot from active 2-ary holds in `Fabric` (for BFS/measurement).
    pub fn build_adj(&self) -> Vec<Vec<usize>> {
        let n = self.fabric.marks.len();
        let mut adj = vec![Vec::new(); n];
        for h in &self.fabric.holds {
            if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
                let (u, v) = (h.members[0], h.members[1]);
                if self.is_trace(u) && self.is_trace(v) {
                    adj[u].push(v);
                    adj[v].push(u);
                }
            }
        }
        adj
    }

    /// Execute one coupled tick strictly through `relog_dc::Fabric::step_regime`
    /// (`Step` + native `Split` + native `Merge`), returning `(split_triples, merges_done)`.
    pub fn step_coupled_events(
        &mut self,
        reg: MarkId,
        alg: &PhiAlgebra,
        topo: &TopoConfig,
        protected: Option<&[bool]>,
    ) -> (Vec<(MarkId, MarkId, MarkId)>, usize) {
        if let Some(prot) = protected {
            for (u, &p) in prot.iter().enumerate() {
                if u < self.fabric.marks.len() {
                    self.fabric.marks[u].state.protected = p;
                }
            }
        }
        let shuffle_seed = self.rng.next_u64().max(1);
        if let Some(spec) = self.fabric.regime_spec_mut(reg) {
            topo.apply_to_regime(spec, shuffle_seed);
        }
        let coupled_alg = alg.with_merge_ke_th(topo.merge_th);
        let report = self.fabric.step_regime(reg, &coupled_alg);

        let mut split_events: Vec<(MarkId, MarkId, MarkId)> = Vec::new();
        let mut merges_done = 0usize;
        for ev in &report.events {
            match *ev {
                StepEvent::Split {
                    old_hold, mediator, ..
                } => {
                    let ms = &self.fabric.holds[old_hold].members;
                    if ms.len() >= 2 {
                        split_events.push((ms[0], ms[1], mediator));
                    }
                }
                StepEvent::Merge { .. } => {
                    merges_done += 1;
                }
                _ => {}
            }
        }
        (split_events, merges_done)
    }

    /// Execute one coupled tick strictly through `relog_dc::Fabric::step_regime`
    /// and return `(splits_done, merges_done)`.
    pub fn step_coupled(
        &mut self,
        reg: MarkId,
        alg: &PhiAlgebra,
        topo: &TopoConfig,
        protected: Option<&[bool]>,
    ) -> (usize, usize) {
        let (splits, merges) = self.step_coupled_events(reg, alg, topo, protected);
        (splits.len(), merges)
    }

    pub fn active_deg_le_2_count(&self) -> usize {
        self.fabric
            .marks
            .iter()
            .filter(|m| m.active && matches!(m.kind, MarkKind::Trace) && self.deg(m.id) <= 2)
            .count()
    }

    pub fn deg_le_2_count(&self) -> usize {
        self.active_deg_le_2_count()
    }

    pub fn max_degree(&self) -> usize {
        self.fabric
            .marks
            .iter()
            .filter(|m| m.active && matches!(m.kind, MarkKind::Trace))
            .map(|m| self.deg(m.id))
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn rng_mut(&mut self) -> &mut Rng {
        &mut self.rng
    }

    /// Exact integer topological baryon charge `B ∈ ℤ` computed strictly via `PhiAlgebra::diff3`
    /// over native 4-ary `Fabric` holds (`ZERO` coordinates, `ZERO` floats, `ZERO` probe spheres).
    pub fn baryon_charge_diff3(&self, alg: &PhiAlgebra) -> i64 {
        const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_B];
        let marks = &self.fabric.marks;
        let mut total = 0i64;
        for h in &self.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.q[0] >= 0 && sb.q[0] >= 0 && sc.q[0] >= 0 && sd.q[0] >= 0 {
                continue;
            }
            let d1 = alg.diff1_vec(sa, sb, &AXES);
            let d2 = alg.diff1_vec(sa, sc, &AXES);
            let d3 = alg.diff1_vec(sa, sd, &AXES);
            total += alg.diff3(sa, &d1, &d2, &d3, &AXES);
        }
        total
    }

    /// Exact integer topological baryon, proton, and neutron counts `(B, Z, N)` computed strictly
    /// via `PhiAlgebra::diff3` (`AXIS_CHARGE_B`) and the `SO(4)`-invariant 4-ary Coulomb charge
    /// fraction `q_frac = (4*Q_R + ∑ iso) / 8` over native 4-ary `Fabric` holds (`0` coordinates, `0` floats).
    pub fn nucleon_charges_diff3(&self, alg: &PhiAlgebra) -> (i64, i64, i64) {
        use crate::core::algebra::{Q_R, det4_i128, div_round_i64, div_round_i128, div_round_q16};

        const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_B];
        let marks = &self.fabric.marks;
        let mut b_tot = 0i64;
        let mut sum_b = 0i128;
        let mut sum_z = 0i128;
        for h in &self.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.q[0] < 0 || sb.q[0] < 0 || sc.q[0] < 0 || sd.q[0] < 0 {
                let d1 = alg.diff1_vec(sa, sb, &AXES);
                let d2 = alg.diff1_vec(sa, sc, &AXES);
                let d3 = alg.diff1_vec(sa, sd, &AXES);
                b_tot += alg.diff3(sa, &d1, &d2, &d3, &AXES);
            }
            let det = det4_i128(
                sa.q.map(|x| x as i64),
                sb.q.map(|x| x as i64),
                sc.q.map(|x| x as i64),
                sd.q.map(|x| x as i64),
            );
            let rho = div_round_i128(det, 1i128 << 48) as i64;
            if rho != 0 {
                let iso_sum = sa.iso as i64 + sb.iso as i64 + sc.iso as i64 + sd.iso as i64;
                let q_frac = div_round_i64(4 * (Q_R as i64) + iso_sum, 8).clamp(0, Q_R as i64);
                sum_b += rho as i128;
                sum_z += div_round_q16(rho * q_frac) as i128;
            }
        }
        let z_tot = if b_tot != 0 && sum_b != 0 {
            let num = (b_tot as i128) * sum_z;
            let (n_eff, d_eff) = if sum_b < 0 { (-num, -sum_b) } else { (num, sum_b) };
            div_round_i128(n_eff, d_eff) as i64
        } else {
            0
        };
        (b_tot, z_tot, b_tot - z_tot)
    }

    /// Exact integer topological lepton charge `L ∈ ℤ` on the electronic layer `S³_e`
    /// computed strictly via `PhiAlgebra::diff3` (`AXIS_CHARGE_L`) over native 4-ary `Fabric` holds.
    pub fn lepton_charge_diff3(&self, alg: &PhiAlgebra) -> i64 {
        const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_L];
        let marks = &self.fabric.marks;
        let mut total = 0i64;
        for h in &self.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.qe[0] >= 0 && sb.qe[0] >= 0 && sc.qe[0] >= 0 && sd.qe[0] >= 0 {
                continue;
            }
            let d1 = alg.diff1_vec(sa, sb, &AXES);
            let d2 = alg.diff1_vec(sa, sc, &AXES);
            let d3 = alg.diff1_vec(sa, sd, &AXES);
            total += alg.diff3(sa, &d1, &d2, &d3, &AXES);
        }
        total
    }

    /// Audit the exact closed 3-manifold identity `∂T = 0` over active native 4-ary holds.
    /// Returns the number of unmatched boundary faces (strictly `0` on a closed 3-sphere `S³`).
    pub fn verify_closed_s3_boundary(&self) -> usize {
        use std::collections::BTreeMap;
        let mut counts: BTreeMap<[MarkId; 3], i32> = BTreeMap::new();
        let add_face = |map: &mut BTreeMap<[MarkId; 3], i32>, mut f: [MarkId; 3], mut s: i32| {
            if f[0] > f[1] {
                f.swap(0, 1);
                s = -s;
            }
            if f[1] > f[2] {
                f.swap(1, 2);
                s = -s;
            }
            if f[0] > f[1] {
                f.swap(0, 1);
                s = -s;
            }
            *map.entry(f).or_insert(0) += s;
        };
        for h in &self.fabric.holds {
            if h.active && h.kind == HoldKind::Link && h.members.len() == 4 {
                let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
                add_face(&mut counts, [b, c, d], 1);
                add_face(&mut counts, [a, c, d], -1);
                add_face(&mut counts, [a, b, d], 1);
                add_face(&mut counts, [a, b, c], -1);
            }
        }
        counts.values().filter(|&&cnt| cnt != 0).count()
    }

    /// Audit the exact closed 2-manifold identity `∂S = 0` over active 3-ary triangles (`ClosedS2`):
    /// every active 2-ary edge must sit on exactly 2 active triangles.
    pub fn verify_closed_s2_boundary(&self) -> usize {
        use std::collections::BTreeMap;
        let mut edge_cnt: BTreeMap<(MarkId, MarkId), usize> = BTreeMap::new();
        for h in &self.fabric.holds {
            if h.active && h.kind == HoldKind::Link && h.members.len() == 3 {
                let [a, b, c] = [h.members[0], h.members[1], h.members[2]];
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    *edge_cnt.entry(key).or_insert(0) += 1;
                }
            }
        }
        edge_cnt.values().filter(|&&cnt| cnt != 2).count()
    }

    /// Exact per-cluster integer baryon charges `(core_nodes, B_exact, min_q0_raw)` for all
    /// connected `q0 < 0` core clusters, computed strictly from the graph and `PhiAlgebra::diff3`
    /// (zero coordinates, zero floats).
    pub fn cluster_charges_diff3(
        &self,
        alg: &PhiAlgebra,
        adj: &[Vec<usize>],
    ) -> Vec<(usize, i64, i32)> {
        const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_B];
        let n = self.fabric.marks.len();
        let mut comp_of = vec![usize::MAX; n];
        let mut clusters: Vec<(usize, i64, i32)> = Vec::new();
        let mut stack = Vec::new();
        for u in 0..n {
            if !self.is_trace(u) || comp_of[u] != usize::MAX || self.fabric.marks[u].state.q[0] >= 0
            {
                continue;
            }
            let cid = clusters.len();
            let mut cnt = 0usize;
            let mut min_q0 = Q_R;
            comp_of[u] = cid;
            stack.push(u);
            while let Some(v) = stack.pop() {
                cnt += 1;
                let q0 = self.fabric.marks[v].state.q[0];
                if q0 < min_q0 {
                    min_q0 = q0;
                }
                for &nb in &adj[v] {
                    if nb < n
                        && self.is_trace(nb)
                        && comp_of[nb] == usize::MAX
                        && self.fabric.marks[nb].state.q[0] < 0
                    {
                        comp_of[nb] = cid;
                        stack.push(nb);
                    }
                }
            }
            clusters.push((cnt, 0, min_q0));
        }

        let marks = &self.fabric.marks;
        for h in &self.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.q[0] >= 0 && sb.q[0] >= 0 && sc.q[0] >= 0 && sd.q[0] >= 0 {
                continue;
            }
            let d1 = alg.diff1_vec(sa, sb, &AXES);
            let d2 = alg.diff1_vec(sa, sc, &AXES);
            let d3 = alg.diff1_vec(sa, sd, &AXES);
            let w = alg.diff3(sa, &d1, &d2, &d3, &AXES);
            if w != 0 {
                let deepest = [a, b, c, d]
                    .into_iter()
                    .min_by_key(|&m| marks[m].state.q[0])
                    .unwrap();
                let cid = comp_of[deepest];
                if cid != usize::MAX {
                    clusters[cid].1 += w;
                }
            }
        }

        clusters
    }

    /// Exact per-cluster integer lepton charges `(core_nodes, L_exact, min_qe0_raw)` for all
    /// connected `qe[0] < 0` core clusters on the electronic layer `S³_e`.
    pub fn electron_cluster_charges_diff3(
        &self,
        alg: &PhiAlgebra,
        adj: &[Vec<usize>],
    ) -> Vec<(usize, i64, i32)> {
        const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_L];
        let n = self.fabric.marks.len();
        let mut comp_of = vec![usize::MAX; n];
        let mut clusters: Vec<(usize, i64, i32)> = Vec::new();
        let mut stack = Vec::new();
        for u in 0..n {
            if !self.is_trace(u)
                || comp_of[u] != usize::MAX
                || self.fabric.marks[u].state.qe[0] >= 0
            {
                continue;
            }
            let cid = clusters.len();
            let mut cnt = 0usize;
            let mut min_q0 = Q_R;
            comp_of[u] = cid;
            stack.push(u);
            while let Some(v) = stack.pop() {
                cnt += 1;
                let q0 = self.fabric.marks[v].state.qe[0];
                if q0 < min_q0 {
                    min_q0 = q0;
                }
                for &nb in &adj[v] {
                    if nb < n
                        && self.is_trace(nb)
                        && comp_of[nb] == usize::MAX
                        && self.fabric.marks[nb].state.qe[0] < 0
                    {
                        comp_of[nb] = cid;
                        stack.push(nb);
                    }
                }
            }
            clusters.push((cnt, 0, min_q0));
        }

        let marks = &self.fabric.marks;
        for h in &self.fabric.holds {
            if !h.active || h.kind != HoldKind::Link || h.members.len() != 4 {
                continue;
            }
            let [a, b, c, d] = [h.members[0], h.members[1], h.members[2], h.members[3]];
            let sa = &marks[a].state;
            let sb = &marks[b].state;
            let sc = &marks[c].state;
            let sd = &marks[d].state;
            if sa.qe[0] >= 0 && sb.qe[0] >= 0 && sc.qe[0] >= 0 && sd.qe[0] >= 0 {
                continue;
            }
            let d1 = alg.diff1_vec(sa, sb, &AXES);
            let d2 = alg.diff1_vec(sa, sc, &AXES);
            let d3 = alg.diff1_vec(sa, sd, &AXES);
            let w = alg.diff3(sa, &d1, &d2, &d3, &AXES);
            if w != 0 {
                let deepest = [a, b, c, d]
                    .into_iter()
                    .min_by_key(|&m| marks[m].state.qe[0])
                    .unwrap();
                let cid = comp_of[deepest];
                if cid != usize::MAX {
                    clusters[cid].1 += w;
                }
            }
        }

        clusters
    }
}
