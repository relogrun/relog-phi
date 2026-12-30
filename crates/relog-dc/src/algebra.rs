//! Core types, `DistinctionAlgebra<S>` trait contract, and axiom verifier for `relog-dc v0.2.0`.
//!
//! All traces, dynamic folded shortcuts `v_r`, and regimes `m_r` share one integer-only
//! addressable fabric.

use std::collections::BTreeMap;

/// Address of any trace inside the single fabric.
pub type MarkId = usize;

/// Address of any hold (hold `⟨m₁ ∧ … ∧ m_k⟩`) inside `Fabric`.
pub type HoldId = usize;

/// Discrete axis identifier carried inside determinate remainders and regime truncations.
pub type AxisId = u32;

/// Minimum retained fraction (`DIFF2_KEEP_NUM / DIFF2_KEEP_DEN = 9/10`) of local `∑ ‖diff2‖`
/// required to allow a `Split` when `RegimeSpec::preserve_diff2` is enabled.
pub const DIFF2_KEEP_NUM: i64 = 9;
pub const DIFF2_KEEP_DEN: i64 = 10;

/// Determinate remainder `rem(e) = (locus, axis, magnitude)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Remainder {
    pub locus: Vec<MarkId>,
    pub axis: AxisId,
    pub magnitude: i64,
}

/// Configuration of a distinction regime stored as a mark `m_r` in `Fabric`.
#[derive(Clone, Debug, Default)]
pub struct RegimeSpec {
    pub tag: u32,
    /// Upper holding threshold (`limit`): `magnitude > hold_limit` triggers `Split` / `Unfold`.
    pub hold_limit: i64,
    /// Lower redundancy floor (`floor`): `0 < merge_floor` and `magnitude < merge_floor` triggers `Merge`.
    pub merge_floor: i64,
    /// Consecutive invariant ticks required for relative closure of a `Fold`.
    pub closure_window: u32,
    /// Revision threshold: repeated `Unfold` on one axis triggers `Revise`.
    pub revise_after: u32,
    /// Explicit distinction axes currently active in this regime.
    pub active_axes: Vec<AxisId>,
    /// Meta-remainder ledger: `(axis -> recurring unfold count)` stored directly on `m_r`.
    pub meta_ledger: BTreeMap<AxisId, u32>,
    /// Revision counter (how many times `Revise` transformed this regime).
    pub revisions: u32,
    /// Whether `Split` (2-ary mediation) is enabled during horizontal steps.
    pub allow_split: bool,
    /// Block `Split` whenever it would drop local `∑ ‖diff2‖` below `DIFF2_KEEP_NUM / DIFF2_KEEP_DEN`.
    pub preserve_diff2: bool,
    /// Whether `Merge` (redundancy collapse) is enabled during horizontal steps.
    pub allow_merge: bool,
    /// Maximum horizontal splits applied per step inside this regime.
    pub split_cap: usize,
    /// Maximum horizontal merges applied per step inside this regime (`0` defaults to `1`).
    pub merge_cap: usize,
    /// Optional upper bound on total active traces (`0` = unbounded) during `Split`.
    pub max_traces: usize,
    /// Optional lower bound on total active traces (`0` = unbounded) during `Merge`.
    pub min_traces: usize,
    /// Optional diagnostic capture: record every non-zero remainder in `StepReport::active_remainders`.
    pub record_remainders: bool,
    /// Minimum number of common 2-ary neighbors required to attach a `Split` mediator to the
    /// surrounding link (`0` = disabled, `2` = 2D triangulation, `3` = 3D simplicial link).
    pub split_min_common: usize,
    /// Optional upper bound on total 2-ary degree (`0` = unbounded) during `Split` / `Merge`.
    pub max_degree: usize,
    /// Optional topological redundancy cap during `Merge`: require the dropped trace to have
    /// at most this many neighbors not already linked to the kept trace (`None` = unchecked).
    pub merge_max_extra: Option<usize>,
    /// Deterministic PRNG state for isotropic shuffling inside `step_regime` (`0` = disabled).
    pub shuffle_seed: u64,
}

impl RegimeSpec {
    #[inline]
    pub fn has_axis(&self, axis: AxisId) -> bool {
        self.active_axes.contains(&axis)
    }
}

/// Dynamic non-destructive folded view `v_r` anchored at `seed` inside the same `Fabric`.
#[derive(Clone, Debug)]
pub struct FoldView {
    pub regime: MarkId,
    pub seed: MarkId,
    pub radius: Option<u32>,
    pub invariant: i64,
    pub stable_ticks: u32,
    pub closed: bool,
    pub unfolds: u32,
}

/// Kind of mark living in the unified `Fabric`.
#[derive(Clone, Debug)]
pub enum MarkKind {
    /// Ordinary trace of a distinction.
    Trace,
    /// Dynamic non-destructive folded shortcut `v_r` anchored over live holds in `Fabric`.
    Folded(FoldView),
    /// A distinction regime `m_r` in `Fabric` living in the same fabric.
    Regime(RegimeSpec),
}

/// A single addressable mark in `Fabric`, carrying its discrete value and retention `prev`.
#[derive(Clone, Debug)]
pub struct Mark<S> {
    pub id: MarkId,
    pub kind: MarkKind,
    pub state: S,
    pub prev: S,
    pub active: bool,
}

/// Role of a hold `h = ⟨m₁, …, m_k⟩` inside `Fabric`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldKind {
    /// Ordinary hold (`k = 2` pair, `k = 3` triple, `k = 4` quad, or general `k >= 2`).
    Link,
    /// Links a regime `m_r` to the traces in its active scope.
    Scope,
    /// Links a folded shortcut `v_r` to its regime `m_r` and anchor trace `seed`.
    Fold,
    /// Indivisible pre-manifested hold `⟨regime, m₁, …, m_k⟩` resolved at most once via
    /// `StepEvent::LatentResolved` when a candidate trace locally crosses differentiation.
    Latent,
}

/// Finite co-presence holding `e = ⟨m₁ ∧ … ∧ m_k⟩` (`k >= 2`), preserving member orientation
/// and optional oriented relational distinction state (`val`, retention `prev_val`).
#[derive(Clone, Debug)]
pub struct Hold {
    pub id: HoldId,
    pub kind: HoldKind,
    pub members: Vec<MarkId>,
    pub active: bool,
    /// Oriented relational distinction value carried by a 2-ary hold `⟨u, v⟩`
    /// (`+val` from `u` to `v`, `-val` from `v` to `u`).
    pub val: i64,
    /// Previous tick's relational value (retention on the hold; temporal change is `val - prev_val`).
    pub prev_val: i64,
}

/// Observable events emitted by one calculus step (`Step`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepEvent {
    Split {
        regime: MarkId,
        old_hold: HoldId,
        mediator: MarkId,
        axis: AxisId,
        magnitude: i64,
    },
    SplitBlockedDiff2 {
        regime: MarkId,
        hold: HoldId,
        diff2_before: i64,
        diff2_after: i64,
    },
    Merge {
        regime: MarkId,
        hold: HoldId,
        kept: MarkId,
        dropped: MarkId,
        remainder: i64,
    },
    FoldClosed {
        regime: MarkId,
        folded: MarkId,
        invariant: i64,
    },
    Unfold {
        regime: MarkId,
        folded: MarkId,
        axis: AxisId,
        magnitude: i64,
    },
    RegimeRevised {
        regime: MarkId,
        promoted_axis: AxisId,
        revision: u32,
    },
    LatentResolved {
        regime: MarkId,
        hold: HoldId,
        winner: MarkId,
        value: i64,
    },
}

/// Outcome of one synchronous `Fabric::step_regime` invocation.
#[derive(Clone, Debug, Default)]
pub struct StepReport {
    pub ticks: u64,
    pub moved_traces: usize,
    pub max_magnitude: i64,
    pub diff3_total: i64,
    pub diff_high_total: i64,
    pub active_remainders: Vec<Remainder>,
    pub events: Vec<StepEvent>,
}

/// Hold-level aggregate summary over the live reachable sub-configuration `C` of a `Fold`.
///
/// Gives `project_invariant` direct visibility into holding tensions and higher-order `diff2`/`diff3`/`diff_k`
/// totals inside `C` without exposing neighbor lists to the adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FoldSummary {
    pub hold_pair_count: usize,
    pub sum_diff1: i64,
    pub max_diff1: i64,
    pub max_retention_diff: i64,
    pub sum_diff2: i64,
    pub diff3_total: i64,
    pub diff_high_total: i64,
}

/// Projection summary returned by `DistinctionAlgebra::project_invariant` for `Fold`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Projection {
    pub invariant: i64,
    pub axis: AxisId,
    pub magnitude: i64,
}

/// Oriented coboundary/boundary neighborhood couplings delivered to `hold_step` on a 2-ary hold
/// `⟨u, v⟩`: upper 3-ary curvature (`curl = δ₂ hold_curvature(d₁ A)`), lower 1-ary divergence
/// gradient (`div_grad = (d₀ hold_divergence(δ₁ A))_{u→v} = sdiv(u) - sdiv(v)`), and incident
/// 3-ary hold count. All signed fields negate under edge reversal `(u, v) -> (v, u)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HoldCoupling {
    pub curl: i64,
    pub div_grad: i64,
    pub tri_count: usize,
}

/// Discrete, integer-only first-class `Diff` algebra supplied by a projection (`relog-dc v0.1.0`).
///
/// The algebra does not traverse neighbors or holds: `Fabric` performs all `k = 2, 3, 4, …`
/// traversal via its `O(deg)` incidence index, accumulates `net_d1 = ∑ diff1`, `net_d2 = ∑ diff2`,
/// `diff3_total = ∑ diff3`, and `diff_high_total = ∑ diff_k`, executes `Split`/`Merge`,
/// resolves dynamic `Fold` reachability, and executes `Revise`.
///
/// Note on naming: `diff2`, `diff3`, and `diff_k` are **higher-order wedge/area/volume distinctions**
/// (vanishing on repeated distinctions; `diff3` and `diff_k` flip sign on transposition, while
/// `diff2`'s area magnitude is symmetric under swapping its two arguments), NOT 1D second finite
/// differences.
pub trait DistinctionAlgebra<S: Clone> {
    /// First-class discrete difference value `Δ`.
    type Diff: Clone;

    /// Neutral zero difference.
    fn zero_diff(&self) -> Self::Diff;

    /// 1st-order directed difference `diff1(origin, peer)` under `axes` ->
    /// `(directed_diff, axis, magnitude)`.
    fn diff1(&self, origin: &S, peer: &S, axes: &[AxisId]) -> (Self::Diff, AxisId, i64);

    /// Fast directed difference `diff1(origin, peer).0` when axis and magnitude are unused
    /// (for example on 3-ary triangle corners and reverse 2-ary endpoints).
    /// Must agree bit-for-bit with `self.diff1(origin, peer, axes).0`.
    #[inline]
    fn diff1_vec(&self, origin: &S, peer: &S, axes: &[AxisId]) -> Self::Diff {
        self.diff1(origin, peer, axes).0
    }

    /// Optional 1st-order directed difference across a 2-ary hold carrying oriented relational
    /// state `(hold_val, hold_prev)` from `origin` to `peer`. Defaults to `diff1(origin, peer)`.
    fn diff1_on_hold(
        &self,
        origin: &S,
        peer: &S,
        _hold_val: i64,
        _hold_prev: i64,
        axes: &[AxisId],
    ) -> (Self::Diff, AxisId, i64) {
        self.diff1(origin, peer, axes)
    }

    /// Fast directed difference `diff1_on_hold(...).0` when axis and magnitude are unused.
    /// Must agree bit-for-bit with `self.diff1_on_hold(origin, peer, hold_val, hold_prev, axes).0`.
    #[inline]
    fn diff1_on_hold_vec(
        &self,
        origin: &S,
        peer: &S,
        hold_val: i64,
        hold_prev: i64,
        axes: &[AxisId],
    ) -> Self::Diff {
        self.diff1_on_hold(origin, peer, hold_val, hold_prev, axes).0
    }

    /// Whether 2-ary holds carry live evolving relational state (`val`, `prev_val`) under `axes`.
    /// Defaults to `false` (zero overhead for purely trace-valued regimes).
    fn enable_hold_dynamics(&self, _axes: &[AxisId]) -> bool {
        false
    }

    /// Transform/scale a 3-ary hold holonomy `(flux, flux_prev)` (`flux = s_ab·a_ab + s_bc·a_bc + s_ca·a_ca`)
    /// before accumulating `s_e · scaled_flux` onto each of its 3 boundary 2-ary holds.
    /// Integer rounding at the 3-ary hold preserves exact discrete `div(curl) == 0` bit-for-bit,
    /// and passing `flux_prev` enables retention-based curvature damping (`flux - flux_prev`) without breaking `div`.
    fn hold_curvature(&self, flux: i64, _flux_prev: i64, _axes: &[AxisId]) -> i64 {
        flux
    }

    /// Transform/scale a 0-ary trace divergence `(div, div_prev)` (`div = ∑_{u→v} A - ∑_{v→u} A`)
    /// before taking the exact discrete gradient `div_grad = scaled_div(u) - scaled_div(v)` on
    /// every 2-ary hold `⟨u, v⟩`. Integer rounding at the trace preserves exact discrete
    /// `curl(grad div) == 0` bit-for-bit. Defaults to `0` (disabled unless overridden).
    fn hold_divergence(&self, _div: i64, _div_prev: i64, _axes: &[AxisId]) -> i64 {
        0
    }

    /// Optional 3-ary hold-backreaction current `[j_ab, j_bc, j_ca]` along the 3 oriented
    /// boundary 2-ary holds `(a -> b, b -> c, c -> a)` of a 3-ary hold `(a, b, c)`.
    /// Balances `diff2` dependence on `hold_val` so coupled higher-order dynamics conserve both
    /// local gauge invariance and total energy. Defaults to `[0, 0, 0]`.
    fn tri_hold_current(
        &self,
        _states: [&S; 3],
        _hold_vals: [i64; 3],
        _axes: &[AxisId],
    ) -> [i64; 3] {
        [0, 0, 0]
    }

    /// Local retention-aware update of an oriented 2-ary hold `⟨u, v⟩` (`val`, `prev_val`)
    /// given endpoint trace states and accumulated Hodge couplings (`curl = δ₂ hold_curvature(d₁ A)`,
    /// `div_grad = d₀ hold_divergence(δ₁ A)`). Must be odd under reversal
    /// `(u, v, +val, +prev, +curl, +div_grad) -> (v, u, -val, -prev, -curl, -div_grad)`.
    #[allow(clippy::too_many_arguments)]
    fn hold_step(
        &self,
        _u: &S,
        _u_prev: &S,
        _v: &S,
        _v_prev: &S,
        val: i64,
        _prev_val: i64,
        _coupling: HoldCoupling,
        _axes: &[AxisId],
    ) -> i64 {
        val
    }

    /// 2nd-order alternating distinction `diff2(d₁, d₂)` for two distinctions leaving a shared trace
    /// inside a 3-ary hold -> `(restoring_diff, diff2_magnitude)`.
    /// Vanishes when `d₁` and `d₂` are dependent (`diff2(d, d) == 0`).
    fn diff2(&self, d1: &Self::Diff, d2: &Self::Diff, axes: &[AxisId]) -> (Self::Diff, i64);

    /// Fast restoring difference `diff2(d₁, d₂).0` when the unsigned area magnitude is unused.
    /// Must agree bit-for-bit with `self.diff2(d1, d2, axes).0`.
    #[inline]
    fn diff2_vec(&self, d1: &Self::Diff, d2: &Self::Diff, axes: &[AxisId]) -> Self::Diff {
        self.diff2(d1, d2, axes).0
    }

    /// 3rd-order alternating distinction `diff3(origin, d₁, d₂, d₃)` over an oriented 4-ary holding
    /// `(a, b, c, d)` anchored at `a`. Optional (defaults to `0`).
    fn diff3(
        &self,
        _origin: &S,
        _d1: &Self::Diff,
        _d2: &Self::Diff,
        _d3: &Self::Diff,
        _axes: &[AxisId],
    ) -> i64 {
        0
    }

    /// Arbitrary-order alternating distinction `diff_k(origin, [d₁, …, d_p])` over an oriented
    /// `(p + 1)`-ary holding (`p >= 2`). Delegates to `diff2` for `p = 2` and `diff3` for `p = 3`;
    /// override to support `diff4`, `diff5`, … (`k >= 5`).
    fn diff_k(&self, origin: &S, diffs: &[Self::Diff], axes: &[AxisId]) -> i64 {
        match diffs.len() {
            2 => self.diff2(&diffs[0], &diffs[1], axes).1,
            3 => self.diff3(origin, &diffs[0], &diffs[1], &diffs[2], axes),
            _ => 0,
        }
    }

    /// Optional 4-ary variational feedback `[f_a, f_b, f_c, f_d]` from an oriented 4-ary hold
    /// `[a, b, c, d]` onto its 4 member traces (accumulated into `net_d2`).
    /// Must vanish on rest `[a, a, a, a]`, permute identically under even permutations, and
    /// negate under odd permutations (matching oriented `diff3`). Defaults to zero.
    fn diff3_feedback(&self, _states: [&S; 4], _axes: &[AxisId]) -> [Self::Diff; 4] {
        let z = self.zero_diff();
        [z.clone(), z.clone(), z.clone(), z]
    }

    /// Optional performance hint: whether `quad_hold_feedback` exchanges retention-aware feedback
    /// and 6 boundary 2-ary hold currents `[ab, ac, ad, bc, bd, cd]` on 4-ary holds under `axes`.
    fn enable_quad_hold_feedback(&self, _axes: &[AxisId]) -> bool {
        false
    }

    /// Optional retention- and edge-aware 4-ary hold feedback on `[a, b, c, d]` with boundary
    /// 2-ary holds ordered `[ab, ac, ad, bc, bd, cd]`. Returns `(trace_diffs, edge_currents)`.
    /// Must vanish on stationary rest, permute equivariantly under even permutations, and
    /// antisymmetrically under odd permutations. Defaults to `(diff3_feedback, [0; 6])`.
    fn quad_hold_feedback(
        &self,
        states: [&S; 4],
        _prev_states: [&S; 4],
        _edge_vals: [i64; 6],
        _edge_prev: [i64; 6],
        axes: &[AxisId],
    ) -> ([Self::Diff; 4], [i64; 6]) {
        (self.diff3_feedback(states, axes), [0; 6])
    }

    /// Optional performance hint: highest holding arity (`k >= 2`) active under `axes`.
    /// Defaults to `usize::MAX` (evaluate all arities). Returning `2` lets `Fabric` skip
    /// `k >= 3` traversal when `diff2`/`diff3`/`diff_k` are identically zero under `axes`.
    fn max_active_arity(&self, _axes: &[AxisId]) -> usize {
        usize::MAX
    }

    /// Optional performance hint: whether `apply_step` can modify trace states under `axes`.
    /// Returning `false` when trace fields are frozen (e.g. pure 2-ary hold wave regimes)
    /// skips unused `net_d1` accumulation while still advancing trace retention (`prev = state`).
    fn enable_trace_dynamics(&self, _axes: &[AxisId]) -> bool {
        true
    }

    /// Optional performance hint: whether 3-ary `diff2` is non-zero under `axes`.
    /// Returning `false` lets `Fabric` skip 3-ary corner `diff1`/`diff2` evaluation during
    /// `hold_dyn` triangle holonomy passes (`0/0` bit-exact).
    fn enable_tri_diff2(&self, _axes: &[AxisId]) -> bool {
        true
    }

    /// Optional performance hint: whether 3-ary `tri_hold_current` is non-zero under `axes`.
    fn enable_tri_hold_current(&self, _axes: &[AxisId]) -> bool {
        true
    }

    /// Optional performance hint: whether 4-ary topological `diff3` is non-zero under `axes`.
    fn enable_quad_diff3(&self, _axes: &[AxisId]) -> bool {
        true
    }

    /// Accumulate a difference contribution into `acc`.
    fn accum_diff(&self, acc: &mut Self::Diff, delta: &Self::Diff);

    /// Local retention-aware update `apply(cur, prev, net_d1, net_d2, degree, axes) -> next`.
    fn apply_step(
        &self,
        cur: &S,
        prev: &S,
        net_d1: &Self::Diff,
        net_d2: &Self::Diff,
        degree: usize,
        axes: &[AxisId],
    ) -> S;

    /// Determinate synthesis of a mediating trace `m_new` for `Split(e, rem)`.
    fn mediate_split(&self, locus: &[&S], rem: &Remainder, axes: &[AxisId]) -> S;

    /// Optional retention-aware synthesis of `prev` for a newly created `Split` mediator.
    /// Defaults to `med_state.clone()` (zero initial velocity).
    fn mediate_split_prev(
        &self,
        _prev_locus: &[&S],
        med_state: &S,
        _rem: &Remainder,
        _axes: &[AxisId],
    ) -> S {
        med_state.clone()
    }

    /// Optional eligibility guard for splitting a 2-ary hold `(u, v)`.
    fn allow_split_pair(
        &self,
        _u_cur: &S,
        _u_prev: &S,
        _v_cur: &S,
        _v_prev: &S,
        _axes: &[AxisId],
    ) -> bool {
        true
    }

    /// Redundancy collapse for `Merge(e)`.
    fn merge_traces(&self, kept: &S, dropped: &S) -> S;

    /// Optional eligibility guard for merging a 2-ary hold `(kept, dropped)`.
    fn allow_merge_pair(
        &self,
        _kept_cur: &S,
        _kept_prev: &S,
        _drop_cur: &S,
        _drop_prev: &S,
        _axes: &[AxisId],
    ) -> bool {
        true
    }

    /// Optional retention-aware synthesis of `prev` after `Merge(kept, dropped)`.
    /// Defaults to `kept_cur.clone()`.
    fn merge_traces_prev(
        &self,
        kept_cur: &S,
        _kept_prev: &S,
        _drop_cur: &S,
        _drop_prev: &S,
        _merged: &S,
    ) -> S {
        kept_cur.clone()
    }

    /// Summary projection over a dynamically collected sub-configuration `C` and its holding summary.
    fn project_invariant(
        &self,
        members: &[&S],
        summary: &FoldSummary,
        axes: &[AxisId],
    ) -> Projection;

    /// Optional lifted trace synthesis for `Fold` marks `v_r` serving as carriers in a higher regime.
    fn lift_state(&self, _members: &[&S], _proj: &Projection, _axes: &[AxisId]) -> Option<S> {
        None
    }

    /// Reflexive revision hook when `Revise(m_r, axis)` fires on recurring `Unfold` axes.
    fn revise_regime(&self, spec: &mut RegimeSpec, axis: AxisId) {
        if !spec.active_axes.contains(&axis) {
            spec.active_axes.push(axis);
        } else {
            spec.hold_limit = spec.hold_limit.saturating_mul(3) / 2 + 1;
        }
        spec.revisions += 1;
    }

    /// Optional local 1-hop accumulation hook invoked once per tick for each active trace
    /// attached to at least one active `HoldKind::Latent` hold on `regime`.
    /// `local_flux` is the exact sum `∑ (e.val - e.prev_val)²` over incident 2-ary `Link` holds,
    /// and `local_accel` is the exact 2nd-order hold-retention sum `∑ (Δ²e)²`.
    fn latent_accumulate(
        &self,
        _state: &mut S,
        _prev: &S,
        _local_flux: i128,
        _local_accel: i128,
        _axes: &[AxisId],
    ) {
    }

    /// Optional readiness predicate for an indivisible `HoldKind::Latent` hold carrying `hold_val`.
    /// Returns `Some(priority)` (smaller resolves first inside the tick) when this trace crosses
    /// differentiation under `(state, prev, hold_val, local_flux, axes)`.
    fn latent_ready(
        &self,
        _state: &S,
        _prev: &S,
        _hold_val: i64,
        _local_flux: i128,
        _axes: &[AxisId],
    ) -> Option<i64> {
        None
    }

    /// Optional one-shot differentiation (`Resolve`) when `winner` consumes a `HoldKind::Latent`
    /// hold. For a 2-partner latent hold (`[regime, a, b]`), `partner` supplies the coupled partner
    /// trace `(state, prev)`. Immediately afterward, `Fabric` irreversibly deactivates the hold.
    fn resolve_latent(
        &self,
        _winner_state: &mut S,
        _winner_prev: &mut S,
        _partner: Option<(&mut S, &mut S)>,
        _hold_val: i64,
        _axes: &[AxisId],
    ) -> i64 {
        0
    }
}

/// Automated contract verifier for the core Calculus of Distinctions axioms on any projection:
/// 1. Rest identity: `mag(diff1(a, a)) == 0`.
/// 2. Symmetric magnitude: `mag(diff1(a, b)) == mag(diff1(b, a))`.
/// 3. Accumulation monoid: neutral `zero_diff`, commutativity `d₁ + d₂ == d₂ + d₁`,
///    and associativity `(d₁ + d₂) + d₃ == d₁ + (d₂ + d₃)`.
/// 4. Repetition degeneracy: `diff2(d, d) == 0`, `diff3(o, d, d, d₂) == 0`,
///    and `diff_k(o, [d, d, d₂, d₃]) == 0`.
/// 5. Permutation symmetry/antisymmetry:
///    `mag(diff2(d₁, d₂)) == mag(diff2(d₂, d₁))`,
///    `diff3(o, d₁, d₂, d₃) == -diff3(o, d₂, d₁, d₃) == -diff3(o, d₁, d₃, d₂)`,
///    and `diff_k(o, [d₁, d₂, d₃, d₄]) == -diff_k(o, [d₂, d₁, d₃, d₄])`.
/// 6. Pair-guard symmetry: `allow_split_pair` and `allow_merge_pair` are order-independent.
/// 7. Hold orientation antisymmetry (when `enable_hold_dynamics` is true).
pub fn check_algebra_axioms<S, A>(
    algebra: &A,
    samples: &[S],
    axes: &[AxisId],
) -> Result<(), String>
where
    S: Clone,
    A: DistinctionAlgebra<S>,
    A::Diff: PartialEq + core::fmt::Debug,
{
    let zero = algebra.zero_diff();
    let add = |a: &A::Diff, b: &A::Diff| -> A::Diff {
        let mut out = a.clone();
        algebra.accum_diff(&mut out, b);
        out
    };

    // 1. Rest identity & 2. Symmetric magnitude.
    for (i, a) in samples.iter().enumerate() {
        let (_, _, self_mag) = algebra.diff1(a, a, axes);
        if self_mag != 0 {
            return Err(format!("rest axiom violated at sample[{i}]: mag(diff1(a,a)) = {self_mag}"));
        }
        for (j, b) in samples.iter().enumerate().skip(i + 1) {
            let (dab, _, mab) = algebra.diff1(a, b, axes);
            let (dba, _, mba) = algebra.diff1(b, a, axes);
            if algebra.diff1_vec(a, b, axes) != dab || algebra.diff1_vec(b, a, axes) != dba {
                return Err(format!("diff1_vec disagrees with diff1 on ({i},{j})"));
            }
            if mab != mba {
                return Err(format!(
                    "magnitude symmetry violated on ({i},{j}): {mab} != {mba}"
                ));
            }
            // Neutral zero check.
            if add(&zero, &dab) != dab || add(&dab, &zero) != dab {
                return Err(format!("zero_diff neutral axiom violated on ({i},{j})"));
            }
            if add(&dab, &dba) != add(&dba, &dab) {
                return Err(format!("accum_diff commutativity violated on ({i},{j})"));
            }
            // `diff2` degeneracy & swap-invariance of unsigned magnitude.
            let (_, d2_deg) = algebra.diff2(&dab, &dab, axes);
            if d2_deg != 0 {
                return Err(format!("diff2 degeneracy violated on ({i},{j}): {d2_deg}"));
            }
        }
    }

    // 3–5. Higher-order checks over triples & quads of samples anchored at `origin = samples[0]`.
    if samples.len() >= 4 {
        let o = &samples[0];
        let diffs: Vec<A::Diff> = samples[1..]
            .iter()
            .map(|s| algebra.diff1(o, s, axes).0)
            .collect();
        let (d0, d1, d2) = (&diffs[0], &diffs[1], &diffs[2]);

        // Associativity of `accum_diff`.
        if add(&add(d0, d1), d2) != add(d0, &add(d1, d2)) {
            return Err("accum_diff associativity violated".to_string());
        }
        // `diff2` swap invariance of unsigned measure and `diff2_vec` consistency.
        let (r01, w01) = algebra.diff2(d0, d1, axes);
        let (r10, w10) = algebra.diff2(d1, d0, axes);
        if algebra.diff2_vec(d0, d1, axes) != r01 || algebra.diff2_vec(d1, d0, axes) != r10 {
            return Err("diff2_vec disagrees with diff2".to_string());
        }
        if w01 != w10 {
            return Err(format!("diff2 swap invariance violated: {w01} != {w10}"));
        }
        // `diff3` degeneracy and permutation antisymmetry.
        let d3_deg = algebra.diff3(o, d0, d0, d1, axes);
        if d3_deg != 0 {
            return Err(format!("diff3 degeneracy violated: {d3_deg}"));
        }
        let d3_012 = algebra.diff3(o, d0, d1, d2, axes);
        let d3_102 = algebra.diff3(o, d1, d0, d2, axes);
        let d3_021 = algebra.diff3(o, d0, d2, d1, axes);
        if d3_012 != -d3_102 || d3_012 != -d3_021 {
            return Err(format!(
                "diff3 antisymmetry violated: (0,1,2)={d3_012}, (1,0,2)={d3_102}, (0,2,1)={d3_021}"
            ));
        }
        // `diff_k` consistency for `p = 3` and (when `>= 5` samples) `p = 4` degeneracy & antisymmetry.
        if algebra.diff_k(o, &[d0.clone(), d1.clone(), d2.clone()], axes) != d3_012 {
            return Err("diff_k(p=3) disagrees with diff3".to_string());
        }
        if diffs.len() >= 4 {
            let d3 = &diffs[3];
            let d4_deg = algebra.diff_k(o, &[d0.clone(), d0.clone(), d1.clone(), d2.clone()], axes);
            if d4_deg != 0 {
                return Err(format!("diff_k(p=4) degeneracy violated: {d4_deg}"));
            }
            let d4_a = algebra.diff_k(o, &[d0.clone(), d1.clone(), d2.clone(), d3.clone()], axes);
            let d4_b = algebra.diff_k(o, &[d1.clone(), d0.clone(), d2.clone(), d3.clone()], axes);
            if d4_a != -d4_b {
                return Err(format!(
                    "diff_k(p=4) antisymmetry violated: {d4_a} != -{d4_b}"
                ));
            }
        }
    }

    // 6. Order-independent pair guards (`allow_split_pair`, `allow_merge_pair`).
    for (i, a) in samples.iter().enumerate() {
        for (j, b) in samples.iter().enumerate().skip(i + 1) {
            if algebra.allow_split_pair(a, a, b, b, axes)
                != algebra.allow_split_pair(b, b, a, a, axes)
            {
                return Err(format!("allow_split_pair symmetry violated on ({i},{j})"));
            }
            if algebra.allow_merge_pair(a, a, b, b, axes)
                != algebra.allow_merge_pair(b, b, a, a, axes)
            {
                return Err(format!("allow_merge_pair symmetry violated on ({i},{j})"));
            }
        }
    }

    // 7. Hold orientation antisymmetry (when `enable_hold_dynamics(axes)` is true):
    // reversing a 2-ary hold `(u, v) -> (v, u)` flips the signs of `val`, `prev_val`,
    // `net_curl`, and `hold_step`, while keeping `mag(diff1_on_hold)` invariant.
    if algebra.enable_hold_dynamics(axes) {
        if algebra.hold_curvature(0, 0, axes) != 0 {
            return Err("hold_curvature(0, 0) must be 0".to_string());
        }
        if algebra.hold_divergence(0, 0, axes) != 0 {
            return Err("hold_divergence(0, 0) must be 0".to_string());
        }
        for (flux, fprev) in [(1i64, 0i64), (17, 5), (1024, 900), (65_536, 40_000)] {
            let fp = algebra.hold_curvature(flux, fprev, axes);
            let fm = algebra.hold_curvature(-flux, -fprev, axes);
            if fp != -fm {
                return Err(format!(
                    "hold_curvature antisymmetry violated at flux=({flux},{fprev}): {fp} != -{fm}"
                ));
            }
            let dp = algebra.hold_divergence(flux, fprev, axes);
            let dm = algebra.hold_divergence(-flux, -fprev, axes);
            if dp != -dm {
                return Err(format!(
                    "hold_divergence antisymmetry violated at div=({flux},{fprev}): {dp} != -{dm}"
                ));
            }
        }
        for (i, a) in samples.iter().enumerate() {
            for (j, b) in samples.iter().enumerate().skip(i + 1) {
                let (dab_h, _, mab) = algebra.diff1_on_hold(a, b, 300, 120, axes);
                let (dba_h, _, mba) = algebra.diff1_on_hold(b, a, -300, -120, axes);
                if algebra.diff1_on_hold_vec(a, b, 300, 120, axes) != dab_h
                    || algebra.diff1_on_hold_vec(b, a, -300, -120, axes) != dba_h
                {
                    return Err(format!("diff1_on_hold_vec disagrees with diff1_on_hold on ({i},{j})"));
                }
                if mab != mba {
                    return Err(format!(
                        "diff1_on_hold magnitude reversal violated on ({i},{j}): {mab} != {mba}"
                    ));
                }
                let fwd = algebra.hold_step(
                    a,
                    a,
                    b,
                    b,
                    300,
                    120,
                    HoldCoupling {
                        curl: 45,
                        div_grad: 28,
                        tri_count: 5,
                    },
                    axes,
                );
                let rev = algebra.hold_step(
                    b,
                    b,
                    a,
                    a,
                    -300,
                    -120,
                    HoldCoupling {
                        curl: -45,
                        div_grad: -28,
                        tri_count: 5,
                    },
                    axes,
                );
                if fwd != -rev {
                    return Err(format!(
                        "hold_step orientation antisymmetry violated on ({i},{j}): {fwd} != -{rev}"
                    ));
                }
            }
        }
        if samples.len() >= 3 {
            let (a, b, c) = (&samples[0], &samples[1], &samples[2]);
            let rest_j = algebra.tri_hold_current([a, a, a], [0, 0, 0], axes);
            if rest_j != [0, 0, 0] {
                return Err(format!("tri_hold_current rest axiom violated: {rest_j:?}"));
            }
            let vals = [1200i64, -850, 430];
            let j0 = algebra.tri_hold_current([a, b, c], vals, axes);
            let j_cyc = algebra.tri_hold_current([b, c, a], [vals[1], vals[2], vals[0]], axes);
            if j_cyc != [j0[1], j0[2], j0[0]] {
                return Err(format!(
                    "tri_hold_current cyclic symmetry violated: {j_cyc:?} vs {:?}",
                    [j0[1], j0[2], j0[0]]
                ));
            }
            let j_rev = algebra.tri_hold_current([a, c, b], [-vals[2], -vals[1], -vals[0]], axes);
            if j_rev != [-j0[2], -j0[1], -j0[0]] {
                return Err(format!(
                    "tri_hold_current reversal antisymmetry violated: {j_rev:?} vs {:?}",
                    [-j0[2], -j0[1], -j0[0]]
                ));
            }
        }
    }

    // 8. 4-ary oriented feedback axioms (`diff3_feedback`): rest identity, even-permutation
    // equivariance, and odd-transposition cancellation via `accum_diff`.
    if samples.len() >= 4 {
        let (a, b, c, d) = (&samples[0], &samples[1], &samples[2], &samples[3]);
        let z = algebra.zero_diff();
        let rest_f = algebra.diff3_feedback([a, a, a, a], axes);
        if rest_f != [z.clone(), z.clone(), z.clone(), z.clone()] {
            return Err(format!("diff3_feedback rest axiom violated: {rest_f:?}"));
        }
        let f0 = algebra.diff3_feedback([a, b, c, d], axes);
        let f_even = algebra.diff3_feedback([b, c, a, d], axes);
        if f_even != [f0[1].clone(), f0[2].clone(), f0[0].clone(), f0[3].clone()] {
            return Err(format!(
                "diff3_feedback even-permutation equivariance violated: {f_even:?}"
            ));
        }
        let f_odd = algebra.diff3_feedback([a, b, d, c], axes);
        let pairs = [
            (&f0[0], &f_odd[0]),
            (&f0[1], &f_odd[1]),
            (&f0[2], &f_odd[3]),
            (&f0[3], &f_odd[2]),
        ];
        for (idx, (p, q)) in pairs.iter().enumerate() {
            let mut sum = (*p).clone();
            algebra.accum_diff(&mut sum, q);
            if sum != z {
                return Err(format!(
                    "diff3_feedback odd-transposition antisymmetry violated at slot {idx}: {sum:?}"
                ));
            }
        }
        if algebra.enable_hold_dynamics(axes) && algebra.enable_quad_hold_feedback(axes) {
            let rest_q = algebra.quad_hold_feedback(
                [a, a, a, a],
                [a, a, a, a],
                [0; 6],
                [0; 6],
                axes,
            );
            if rest_q.0 != [z.clone(), z.clone(), z.clone(), z.clone()] || rest_q.1 != [0; 6] {
                return Err(format!("quad_hold_feedback rest axiom violated: {rest_q:?}"));
            }
            let prev_s = [b, c, d, a];
            let ev = [120, -85, 43, -61, 97, -34];
            let ep = [100, -70, 50, -55, 80, -30];
            let (qf0, qj0) = algebra.quad_hold_feedback([a, b, c, d], prev_s, ev, ep, axes);
            // Even permutation `(a, b, c, d) -> (b, c, a, d)`:
            // edges `[bc, ba, bd, ca, cd, ad] = [e3, -e0, e4, -e1, e5, e2]`.
            let ev_even = [ev[3], -ev[0], ev[4], -ev[1], ev[5], ev[2]];
            let ep_even = [ep[3], -ep[0], ep[4], -ep[1], ep[5], ep[2]];
            let (qf_e, qj_e) = algebra.quad_hold_feedback(
                [b, c, a, d],
                [prev_s[1], prev_s[2], prev_s[0], prev_s[3]],
                ev_even,
                ep_even,
                axes,
            );
            let exp_je = [qj0[3], -qj0[0], qj0[4], -qj0[1], qj0[5], qj0[2]];
            if qf_e != [qf0[1].clone(), qf0[2].clone(), qf0[0].clone(), qf0[3].clone()]
                || qj_e != exp_je
            {
                return Err(format!(
                    "quad_hold_feedback even-permutation equivariance violated: {qj_e:?} vs {exp_je:?}"
                ));
            }
            // Odd transposition `(a, b, c, d) -> (a, b, d, c)`:
            // edges `[ab, ad, ac, bd, bc, dc] = [e0, e2, e1, e4, e3, -e5]`,
            // and tet orientation flips sign on both trace feedback and edge currents.
            let ev_odd = [ev[0], ev[2], ev[1], ev[4], ev[3], -ev[5]];
            let ep_odd = [ep[0], ep[2], ep[1], ep[4], ep[3], -ep[5]];
            let (qf_o, qj_o) = algebra.quad_hold_feedback(
                [a, b, d, c],
                [prev_s[0], prev_s[1], prev_s[3], prev_s[2]],
                ev_odd,
                ep_odd,
                axes,
            );
            let exp_jo = [-qj0[0], -qj0[2], -qj0[1], -qj0[4], -qj0[3], qj0[5]];
            let qpairs = [
                (&qf0[0], &qf_o[0]),
                (&qf0[1], &qf_o[1]),
                (&qf0[2], &qf_o[3]),
                (&qf0[3], &qf_o[2]),
            ];
            for (idx, (p, q)) in qpairs.iter().enumerate() {
                let mut sum = (*p).clone();
                algebra.accum_diff(&mut sum, q);
                if sum != z {
                    return Err(format!(
                        "quad_hold_feedback odd-transposition trace antisymmetry violated at slot {idx}: {sum:?}"
                    ));
                }
            }
            if qj_o != exp_jo {
                return Err(format!(
                    "quad_hold_feedback odd-transposition edge antisymmetry violated: {qj_o:?} vs {exp_jo:?}"
                ));
            }
        }
    }

    // 9. Latent hold null-flux axiom: zero payload (`hold_val == 0`) with zero incident flux
    // (`local_flux == 0`) on a stationary trace must never spontaneously trigger resolution.
    for (i, a) in samples.iter().enumerate() {
        if let Some(p) = algebra.latent_ready(a, a, 0, 0, axes) {
            return Err(format!(
                "latent_ready null axiom violated at sample[{i}]: returned Some({p}) at hold_val=0, local_flux=0"
            ));
        }
    }

    // 10. Performance hint soundness: any disabled hint must match zero/no-op behavior on samples.
    let max_k = algebra.max_active_arity(axes);
    if samples.len() >= 4 {
        let o = &samples[0];
        let diffs: Vec<A::Diff> = samples[1..]
            .iter()
            .map(|s| algebra.diff1(o, s, axes).0)
            .collect();
        let (d0, d1, d2) = (&diffs[0], &diffs[1], &diffs[2]);
        if (!algebra.enable_tri_diff2(axes) || max_k < 3)
            && (algebra.diff2(d0, d1, axes) != (zero.clone(), 0)
                || algebra.diff2_vec(d0, d1, axes) != zero)
        {
            return Err("enable_tri_diff2 / max_active_arity hint disagrees with non-zero diff2".to_string());
        }
        if algebra.enable_hold_dynamics(axes)
            && !algebra.enable_tri_hold_current(axes)
            && algebra.tri_hold_current([&samples[0], &samples[1], &samples[2]], [1200, -850, 430], axes)
                != [0, 0, 0]
        {
            return Err("enable_tri_hold_current hint disagrees with non-zero tri_hold_current".to_string());
        }
        if (!algebra.enable_quad_diff3(axes) || max_k < 4)
            && algebra.diff3(o, d0, d1, d2, axes) != 0
        {
            return Err("enable_quad_diff3 / max_active_arity hint disagrees with non-zero diff3".to_string());
        }
        if max_k < 4 {
            let fb = algebra.diff3_feedback([&samples[0], &samples[1], &samples[2], &samples[3]], axes);
            if fb != [zero.clone(), zero.clone(), zero.clone(), zero.clone()] {
                return Err("max_active_arity < 4 disagrees with non-zero diff3_feedback".to_string());
            }
        }
    }

    Ok(())
}
