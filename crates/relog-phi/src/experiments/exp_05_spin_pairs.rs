//! Experiment 05: Spin `720°` (`SU(2)` double cover vs `2D SO(2)` control),
//! native vertical `Fold → Lift → Unfold → Revise` in `relog-dc`, and two-soliton
//! interactions (`(+1, -1)` annihilation vs `(+1, +1)` charge conservation and channels).
//!
//! All state evolution and vertical `Fold / Lift / Unfold / Revise` transitions run strictly
//! inside `relog_dc::Fabric::step_regime` on closed spheres (`S³` / `S²`) with zero coordinates,
//! zero outer walls/sponges, and zero floating-point arithmetic inside the engine.

use std::collections::VecDeque;

use relog_dc::{MarkKind, RegimeSpec, StepEvent};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_CORE_INTEGRITY, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_S1_PLANAR, AXIS_SO3, AXIS_SPINOR,
    AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R, energy_components_fabric,
    potential_energy_fabric, project_s3, q_mul_s3,
};
use crate::core::gpu::GpuBatch;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_01_metric::bfs_dist;
use crate::experiments::exp_04_solitons::{closed_s3_tangent_coords, inspect_core};

/// Configuration for the coordinate-free `360°` vs `720°` Dirac belt untwisting test.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpinBeltConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub field: FieldConfig,
    /// Number of half-turns (`π` on `S³`): `1` = `360°` in `SO(3)`, `2` = `720°` in `SO(3)`.
    pub turns_half: u8,
    /// Restrict fiber to `S¹` (`SO(2)`, `q2 = q3 = 0`) for the 2D falsification control.
    pub planar_s1: bool,
    pub evolve_ticks: usize,
}

impl SpinBeltConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(500..=40_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if self.turns_half == 0 || self.turns_half > 6 {
            return Err(format!("turns_half must be 1..=6, got {}", self.turns_half));
        }
        self.graph.validate()?;
        self.field.validate()
    }
}

/// Quantitative report for a single `360°` or `720°` belt evolution.
#[derive(Clone, Copy, Debug)]
pub struct SpinBeltReport {
    pub turns_half: u8,
    pub planar_s1: bool,
    pub e2_init: i64,
    pub e2_final: i64,
    pub e2_ratio: f64,
    pub min_q0_init: f64,
    pub min_q0_final: f64,
}

/// Quantitative report for native `relog-dc` `Fold → Lift → Unfold → Revise` over `0° → 360° → 720°`.
#[derive(Clone, Copy, Debug)]
pub struct SpinorReviseReport {
    pub closed_at_rest: bool,
    pub invariant_at_rest: i64,
    pub unfolded_on_360: bool,
    pub revised_to_spinor: bool,
    pub revisions_after_360: u32,
    pub closed_at_360: bool,
    pub invariant_at_360: i64,
    pub lifted_q0_at_360: i32,
    pub e2_trapped_360: i64,
    pub closed_at_720: bool,
    pub invariant_at_720: i64,
    pub lifted_q0_at_720: i32,
    pub e2_unwound_720: i64,
    pub min_q0_after_720: f64,
}

/// Two-soliton interaction channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairMode {
    /// Opposite topological charges `B = +1` and `B = -1` (annihilates to rest + waves).
    Annihilate,
    /// Same charges `B = +1` and `B = +1` with `0°` relative iso-orientation (repulsive).
    SameRepulsive,
    /// Same charges `B = +1` and `B = +1` with `180°` relative iso-rotation (attractive `B = 2`).
    SameAttractive,
}

/// Configuration for two-soliton collisions on a closed 3-sphere `PhiSpace`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairConfig {
    pub mode: PairMode,
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub field: FieldConfig,
    pub soliton_radius: f64,
    pub separation: f64,
    pub relax_ticks: usize,
    pub relax_keep_q: i32,
    pub evolve_ticks: usize,
}

impl PairConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(2_000..=50_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if !(1.0..=6.0).contains(&self.soliton_radius) {
            return Err(format!("soliton_radius out of range: {}", self.soliton_radius));
        }
        if !(2.0..=14.0).contains(&self.separation) {
            return Err(format!("separation out of range: {}", self.separation));
        }
        self.graph.validate()?;
        self.field.validate()
    }
}

/// Quantitative report for a two-soliton collision (`(+1, -1)` vs `(+1, +1)`).
#[derive(Clone, Copy, Debug)]
pub struct PairReport {
    pub mode: PairMode,
    pub b_init: f64,
    pub b_final: f64,
    pub min_q0_init: f64,
    pub min_q0_final: f64,
    pub core_nodes_init: usize,
    pub core_nodes_final: usize,
    pub core_count_init: usize,
    pub core_count_final: usize,
    pub core_rms_init: f64,
    pub core_rms_final: f64,
    pub h_init: i64,
    pub h_final: i64,
    pub h_retained_ratio: f64,
    pub fold_closed_initially: bool,
    pub fold_closed_finally: bool,
    pub fold_unfolds: u32,
}

/// Hop distance to the antipodal cap (`d_core >= max_d - 1`) on a closed sphere `S²` / `S³`.
fn antipode_distances(space: &PhiSpace, adj: &[Vec<usize>], d_core: &[usize]) -> Vec<usize> {
    let n = space.len();
    let max_d = d_core
        .iter()
        .copied()
        .filter(|&d| d < usize::MAX)
        .max()
        .unwrap_or(8);
    let mut dr = vec![usize::MAX; n];
    let mut dq = VecDeque::new();
    for u in 0..n {
        if space.is_trace(u) && d_core[u] < usize::MAX && d_core[u] >= max_d.saturating_sub(1) {
            dr[u] = 0;
            dq.push_back(u);
        }
    }
    while let Some(u) = dq.pop_front() {
        let nd = dr[u] + 1;
        for &v in &adj[u] {
            if dr[v] == usize::MAX {
                dr[v] = nd;
                dq.push_back(v);
            }
        }
    }
    dr
}

/// Paint a coordinate-free radial twist of `turns_half * π` on `S³` (or `S¹` when `planar_s1`)
/// using purely BFS hop distances `(d_core, d_anti)`.
fn paint_radial_twist(
    space: &mut PhiSpace,
    d_core: &[usize],
    d_anti: &[usize],
    turns_half: u8,
    planar_s1: bool,
) {
    let n = space.len();
    let core_q0 = if turns_half % 2 == 1 { -Q_R } else { Q_R };
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        if d_anti[u] == 0 {
            space.fabric.marks[u].state = PhiState::with_q([Q_R, 0, 0, 0], true);
        } else if d_core[u] <= 1 {
            space.fabric.marks[u].state = PhiState::with_q([core_q0, 0, 0, 0], true);
        } else {
            let dc = d_core[u].min(1000) as f64;
            let dr = d_anti[u].min(1000) as f64;
            let s = dc / (dc + dr).max(1.0);
            let angle = std::f64::consts::PI * (turns_half as f64) * (1.0 - s);
            let q0 = (angle.cos() * Q_R as f64).round() as i64;
            let q1 = (angle.sin() * Q_R as f64).round() as i64;
            let q2 = if planar_s1 {
                0
            } else {
                (0.15 * (std::f64::consts::PI * s).sin() * Q_R as f64).round() as i64
            };
            let q = project_s3([q0, q1, q2, 0], [Q_R, 0, 0, 0]);
            space.fabric.marks[u].state = PhiState::with_q(q, false);
        }
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }
}

fn min_q0_norm(space: &PhiSpace) -> f64 {
    let mut min_q0 = Q_R;
    for m in &space.fabric.marks {
        if m.active && matches!(m.kind, MarkKind::Trace) && m.state.q[0] < min_q0 {
            min_q0 = m.state.q[0];
        }
    }
    min_q0 as f64 / Q_R as f64
}

/// Run the coordinate-free `360°` vs `720°` belt relaxation strictly inside `Fabric::step_regime`.
pub fn run_spin_belt(cfg: &SpinBeltConfig) -> SpinBeltReport {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let n = space.len();
    let adj = space.build_adj();
    let d_core = bfs_dist(&adj, 0);
    let d_anti = antipode_distances(&space, &adj, &d_core);

    paint_radial_twist(&mut space, &d_core, &d_anti, cfg.turns_half, cfg.planar_s1);

    let mut axes = vec![AXIS_E2, AXIS_DAMP];
    if cfg.planar_s1 {
        axes.push(AXIS_S1_PLANAR);
    }
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 5,
            active_axes: axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());

    let alg = PhiAlgebra::from_config(cfg.field);
    let (_, e2_init, _) = energy_components_fabric(&space.fabric, cfg.field.stiffness_q, 0);
    let min_q0_init = min_q0_norm(&space);

    GpuBatch::new().step_n(&mut space.fabric, reg, &alg, cfg.evolve_ticks);

    let (_, e2_final, _) = energy_components_fabric(&space.fabric, cfg.field.stiffness_q, 0);
    let min_q0_final = min_q0_norm(&space);
    let e2_ratio = if e2_init > 0 {
        e2_final as f64 / e2_init as f64
    } else {
        0.0
    };

    SpinBeltReport {
        turns_half: cfg.turns_half,
        planar_s1: cfg.planar_s1,
        e2_init,
        e2_final,
        e2_ratio,
        min_q0_init,
        min_q0_final,
    }
}

/// Demonstrate native `relog-dc` `Fold → Lift → Unfold → Revise` over a `0° → 360° → 720°` cycle
/// on a closed 3-sphere `PhiSpace` (`SO(3)` coarse regime revises itself to `SU(2)` spinor `±1`).
pub fn run_spinor_fold_revise(seed: u32) -> SpinorReviseReport {
    let mut space = PhiSpace::new_closed_s3(seed);
    space.grow_to(8_000, 200);
    let n = space.len();
    let adj = space.build_adj();
    let d_core = bfs_dist(&adj, 0);
    let d_anti = antipode_distances(&space, &adj, &d_core);

    // Phase 0: `0°` rest everywhere.
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        space.fabric.marks[u].state =
            PhiState::with_q([Q_R, 0, 0, 0], d_anti[u] == 0 || d_core[u] <= 1);
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 50,
            hold_limit: 2_000,
            closure_window: 5,
            revise_after: 1,
            active_axes: vec![AXIS_E2, AXIS_DAMP, AXIS_SO3],
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());
    let fid = space.fabric.watch_fold(reg, 0, Some(4), PhiState::rest());

    let field = FieldConfig {
        stiffness_q: 2048,
        skyrme_q: 0,
        keep_bulk_q: 3840,
        ..FieldConfig::default()
    };
    let alg = PhiAlgebra::from_config(field);

    for _ in 0..10 {
        space.fabric.step_regime(reg, &alg);
    }
    let (closed_at_rest, invariant_at_rest) = match &space.fabric.marks[fid].kind {
        MarkKind::Folded(fv) => (fv.closed, fv.invariant),
        _ => (false, 0),
    };

    // Phase 1: `360°` twist (`core = -I`, `antipode = +I`).
    paint_radial_twist(&mut space, &d_core, &d_anti, 1, false);
    let mut unfolded_on_360 = false;
    let mut revised_to_spinor = false;
    for _ in 0..260 {
        let rep = space.fabric.step_regime(reg, &alg);
        for ev in &rep.events {
            if matches!(ev, StepEvent::Unfold { axis, .. } if *axis == AXIS_SPINOR) {
                unfolded_on_360 = true;
            }
            if matches!(ev, StepEvent::RegimeRevised { promoted_axis, .. } if *promoted_axis == AXIS_SPINOR)
            {
                revised_to_spinor = true;
            }
        }
    }
    let (closed_at_360, invariant_at_360) = match &space.fabric.marks[fid].kind {
        MarkKind::Folded(fv) => (fv.closed, fv.invariant),
        _ => (false, 0),
    };
    let lifted_q0_at_360 = space.fabric.marks[fid].state.q[0];
    let (_, e2_trapped_360, _) = energy_components_fabric(&space.fabric, field.stiffness_q, 0);
    let revisions_after_360 = match &space.fabric.marks[reg].kind {
        MarkKind::Regime(r) => r.revisions,
        _ => 0,
    };

    // Phase 2: another `360°` -> `720°` total (`4π` loop unwinds to rest).
    paint_radial_twist(&mut space, &d_core, &d_anti, 2, false);
    for _ in 0..400 {
        space.fabric.step_regime(reg, &alg);
    }
    let (closed_at_720, invariant_at_720) = match &space.fabric.marks[fid].kind {
        MarkKind::Folded(fv) => (fv.closed, fv.invariant),
        _ => (false, 0),
    };
    let lifted_q0_at_720 = space.fabric.marks[fid].state.q[0];
    let (_, e2_unwound_720, _) = energy_components_fabric(&space.fabric, field.stiffness_q, 0);
    let min_q0_after_720 = min_q0_norm(&space);

    SpinorReviseReport {
        closed_at_rest,
        invariant_at_rest,
        unfolded_on_360,
        revised_to_spinor,
        revisions_after_360,
        closed_at_360,
        invariant_at_360,
        lifted_q0_at_360,
        e2_trapped_360,
        closed_at_720,
        invariant_at_720,
        lifted_q0_at_720,
        e2_unwound_720,
        min_q0_after_720,
    }
}

/// Evaluate a single Skyrmion hedgehog quaternion at displacement `(dx, dy, dz)` with optional
/// conjugate (`anti = true` -> `B = -1`) and optional `180°` iso-rotation around `z` (`iso_pi = true`).
fn hedgehog_q(dx: f64, dy: f64, dz: f64, rad: f64, anti: bool, iso_pi: bool) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 4.0;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    let theta = std::f64::consts::PI * (1.0 - r / (r + rad));
    let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
    let th = theta * s * s * (3.0 - 2.0 * s);
    let q0 = (th.cos() * Q_R as f64).round() as i64;
    let st = th.sin() * Q_R as f64;
    let sign = if anti { -1.0 } else { 1.0 };
    let (nx, ny, nz) = if r > 1e-6 {
        let mut vx = sign * dx / r;
        let mut vy = sign * dy / r;
        let vz = sign * dz / r;
        if iso_pi {
            vx = -vx;
            vy = -vy;
        }
        (vx, vy, vz)
    } else {
        return [-Q_R, 0, 0, 0];
    };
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

/// Purely graph-intrinsic (coordinate-free) weighted RMS BFS radius of the soliton core
/// (`q[0] < 0`) measured from the deepest core trace (`argmin q[0]`).
fn core_bfs_spread(space: &PhiSpace, adj: &[Vec<usize>]) -> f64 {
    let mut deepest: Option<(usize, i32)> = None;
    for m in &space.fabric.marks {
        if m.active
            && matches!(m.kind, MarkKind::Trace)
            && m.state.q[0] < 0
            && deepest.is_none_or(|(_, best)| m.state.q[0] < best)
        {
            deepest = Some((m.id, m.state.q[0]));
        }
    }
    let Some((center, _)) = deepest else {
        return 0.0;
    };
    let d = bfs_dist(adj, center);
    let mut r2 = 0.0;
    let mut wsum = 0.0;
    for m in &space.fabric.marks {
        if m.active && matches!(m.kind, MarkKind::Trace) && m.state.q[0] < 0 && d[m.id] != usize::MAX {
            let w = (-m.state.q[0] as f64) / Q_R as f64;
            let dist = d[m.id] as f64;
            r2 += dist * dist * w;
            wsum += w;
        }
    }
    if wsum <= 1e-9 {
        0.0
    } else {
        (r2 / wsum).sqrt()
    }
}

/// Run a two-soliton collision strictly inside `relog_dc::Fabric::step_regime`, with a native
/// `FoldView` (`AXIS_CORE_INTEGRITY`) monitoring core survival vs annihilation (`Unfold`).
pub fn run_soliton_pair(cfg: &PairConfig) -> PairReport {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let n = space.len();
    let adj = space.build_adj();
    let pos = closed_s3_tangent_coords(&space, [1.0, 0.0, 0.0, 0.0]);

    let half_sep = cfg.separation * 0.5;
    let (anti_b, iso_pi_b) = match cfg.mode {
        PairMode::Annihilate => (true, false),
        PairMode::SameRepulsive => (false, false),
        PairMode::SameAttractive => (false, true),
    };

    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let [x, y, z] = pos[u];
        let qa = hedgehog_q(x + half_sep, y, z, cfg.soliton_radius, false, false);
        let qb = hedgehog_q(x - half_sep, y, z, cfg.soliton_radius, anti_b, iso_pi_b);
        let q = q_mul_s3(qa, qb);
        space.fabric.marks[u].state = PhiState::with_q(q, false);
        space.fabric.marks[u].prev = space.fabric.marks[u].state;
    }

    let mut pair_axes = vec![AXIS_E2, AXIS_E4, AXIS_DAMP];
    if cfg.field.pion_m_q != 0 || cfg.field.v4_q != 0 {
        pair_axes.push(AXIS_V4);
    }
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 51,
            hold_limit: 5_000,
            active_axes: pair_axes,
            ..Default::default()
        },
        PhiState::rest(),
    );
    space.fabric.bind_scope(reg, (0..n).collect());

    // Dedicated read-only `FoldView` observer regime (empty `Scope`) so fixed-topology `E2+E4`
    // steps execute bit-exact on GPU while `relog-dc` evaluates `Fold`/`Unfold` natively on every tick.
    let reg_fold = space.fabric.add_regime(
        RegimeSpec {
            tag: 52,
            hold_limit: 5_000,
            closure_window: 5,
            revise_after: 0,
            active_axes: vec![AXIS_CORE_INTEGRITY],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let fid = space.fabric.watch_fold(reg_fold, 0, Some(8), PhiState::rest());
    let mut batch = GpuBatch::new();

    if cfg.relax_ticks > 0 {
        let mut relax_alg = PhiAlgebra::from_config(cfg.field);
        relax_alg.keep_bulk_q = cfg.relax_keep_q;
        for _ in 0..cfg.relax_ticks {
            batch.step_n_resident(&mut space.fabric, reg, &relax_alg, 1);
            let ticks_before_fold = space.fabric.ticks;
            space.fabric.step_regime(reg_fold, &relax_alg);
            space.fabric.ticks = ticks_before_fold;
        }
        for m in &mut space.fabric.marks {
            if matches!(m.kind, MarkKind::Trace) {
                m.prev.q = m.state.q;
            }
        }
        batch.invalidate_state();
    }

    let (min_q0_init, core_nodes_init, _, core_count_init, _) = inspect_core(&space, &pos);
    let core_rms_init = core_bfs_spread(&space, &adj);
    let evolve_alg = PhiAlgebra::from_config(cfg.field);
    let b_init = space.baryon_charge_diff3(&evolve_alg) as f64;
    let (ke0, e2_0, e4_0) =
        energy_components_fabric(&space.fabric, cfg.field.stiffness_q, cfg.field.skyrme_q);
    let (epi0, ev4_0) =
        potential_energy_fabric(&space.fabric, cfg.field.pion_m_q, cfg.field.v4_q);
    let h_init = ke0 + e2_0 + e4_0 + epi0 + ev4_0;
    let fold_closed_initially = matches!(
        &space.fabric.marks[fid].kind,
        MarkKind::Folded(fv) if fv.closed
    );

    for _ in 0..cfg.evolve_ticks {
        batch.step_n_resident(&mut space.fabric, reg, &evolve_alg, 1);
        let ticks_before_fold = space.fabric.ticks;
        space.fabric.step_regime(reg_fold, &evolve_alg);
        space.fabric.ticks = ticks_before_fold;
    }

    let (min_q0_final, core_nodes_final, _, core_count_final, _) = inspect_core(&space, &pos);
    let core_rms_final = core_bfs_spread(&space, &adj);
    let b_final = space.baryon_charge_diff3(&evolve_alg) as f64;
    let (ke1, e2_1, e4_1) =
        energy_components_fabric(&space.fabric, cfg.field.stiffness_q, cfg.field.skyrme_q);
    let (epi1, ev4_1) =
        potential_energy_fabric(&space.fabric, cfg.field.pion_m_q, cfg.field.v4_q);
    let h_final = ke1 + e2_1 + e4_1 + epi1 + ev4_1;
    let h_retained_ratio = if h_init > 0 {
        h_final as f64 / h_init as f64
    } else {
        0.0
    };
    let (fold_closed_finally, fold_unfolds) = match &space.fabric.marks[fid].kind {
        MarkKind::Folded(fv) => (fv.closed, fv.unfolds),
        _ => (false, 0),
    };

    PairReport {
        mode: cfg.mode,
        b_init,
        b_final,
        min_q0_init,
        min_q0_final,
        core_nodes_init,
        core_nodes_final,
        core_count_init,
        core_count_final,
        core_rms_init,
        core_rms_final,
        h_init,
        h_final,
        h_retained_ratio,
        fold_closed_initially,
        fold_closed_finally,
        fold_unfolds,
    }
}
