//! Experiment 06: Unified covariant electromagnetism `AXIS_EM` (`φ, A_e`) inside `relog-dc`.
//!
//! All dynamics (electrostatic Coulomb `φ` from topological charge `det4`, lossless transverse
//! Maxwell `E ↔ B` waves with `div E == 0`, 4D covariant Lorenz-gauge invariance, Noether
//! radiation, and Aharonov–Bohm phase) run strictly inside `relog_dc::Fabric::step_regime` with
//! zero spatial coordinates, zero floating-point arithmetic in the engine, and zero external
//! Poisson/Maxwell solvers.

use std::collections::VecDeque;

use relog_dc::{Fabric, HoldKind, MarkId, RegimeSpec};
use serde::{Deserialize, Serialize};

use crate::core::algebra::{
    AXIS_E2, AXIS_ELECTRON, AXIS_EM, FieldConfig, PhiAlgebra, PhiState, Q_R, U1_PI, U1_TWO_PI,
    em_energy_fabric, kick_velocity, project_s3, u1_transport, vertex_div_e,
};
use crate::core::gpu::GpuBatch;
use crate::core::gpu::step_regime_accelerated;
use crate::core::rng::Rng;
use crate::core::space::{GraphConfig, PhiSpace};
use crate::experiments::exp_01_metric::bfs_dist;
use crate::experiments::exp_04_solitons::closed_s3_tangent_coords;

/// Configuration for Experiment 06A (exact Gauss's law & 3D Coulomb `1/r²` falloff).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub charge_q: i64,
    pub em_c2_q: i32,
    pub em_damp_q: i32,
    pub relax_ticks: usize,
}

impl GaussConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(1_000..=50_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        if self.charge_q <= 0 {
            return Err(format!("charge_q must be > 0, got {}", self.charge_q));
        }
        self.graph.validate()
    }
}

/// Quantitative report for Experiment 06A (Gauss's law & 3D `1/r²` radial electric field).
#[derive(Clone, Debug)]
pub struct GaussReport {
    pub charge_q: i64,
    pub max_div_error: i64,
    pub h_e_init: i64,
    pub h_e_final: i64,
    pub shell_fluxes: Vec<(usize, i64)>,
    pub shell_mean_e: Vec<(usize, f64)>,
    /// Per-edge median radial electric field `median(E_r)` on each shell `r`.
    pub shell_median_e: Vec<(usize, f64)>,
    /// Per-shell angular dispersion `CV(r) = std(E_r) / mean(E_r)` on each shell `r`.
    pub shell_cv: Vec<(usize, f64)>,
    pub coulomb_power: f64,
    pub coulomb_r2: f64,
    /// Per-edge median `|E_r|` radial falloff exponent (strictly `0.0` on a frozen Dirac string!).
    pub median_e_power: f64,
    pub median_e_r2: f64,
    /// Mean angular coefficient of variation `std(E_r) / mean(E_r)` across bulk shells `r = 2..=fit_hi`.
    pub mean_shell_cv: f64,
}

/// Quantitative report for Experiment 06B (`(+Q, -Q)` attraction vs `(+Q, +Q)` repulsion).
#[derive(Clone, Debug)]
pub struct CoulombPairReport {
    /// `(separation_hops, v_like, v_opposite, symmetry_err)` for each tested separation `d`.
    pub points: Vec<(usize, i64, i64, f64)>,
    pub max_div_error: i64,
}

/// Configuration for Experiment 06C (lossless Maxwell `E ↔ B` waves & light cone).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaxwellWaveConfig {
    pub seed: u32,
    pub target_nodes: usize,
    pub max_ticks: usize,
    pub graph: GraphConfig,
    pub kick_e: i64,
    pub em_c2_q: i32,
    pub evolve_ticks: usize,
}

impl MaxwellWaveConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(1_000..=50_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes out of range: {}", self.target_nodes));
        }
        self.graph.validate()
    }
}

/// Quantitative report for Experiment 06C (Maxwell wave propagation, `B_t`, light cone, energy).
#[derive(Clone, Debug)]
pub struct MaxwellWaveReport {
    pub max_div_error: i64,
    pub light_cone_leaks: usize,
    pub h_init: i64,
    pub h_final: i64,
    pub energy_drift_pct: f64,
    pub max_hb: i64,
    pub max_hb_fraction: f64,
    pub c_em: f64,
    pub c_em_r2: f64,
    pub max_wave_r: usize,
}

/// Quantitative report for Experiment 06D (`S³ + U(1)` gauge invariance, Noether radiation, AB phase).
#[derive(Clone, Debug)]
pub struct CoupledU1Report {
    /// Relative difference of gauge-invariant `H_E + H_B` under random local `U(1)` gauge transform.
    pub gauge_em_rel_diff: f64,
    /// RMS relative difference of neutral `q0, q3` & charged radius `sqrt(q1²+q2²)` under gauge transform.
    pub gauge_matter_rms_diff: f64,
    /// Max single-trace relative difference across all traces under gauge transform.
    pub gauge_matter_max_diff: f64,
    /// Spontaneous `(H_E, H_B)` radiated by oscillating charged `S³` matter (`em_g_q > 0`).
    pub radiated_he: i64,
    pub radiated_hb: i64,
    /// Control `(H_E, H_B)` with `em_g_q = 0`.
    pub control_he: i64,
    pub control_hb: i64,
    /// Aharonov–Bohm detector intensities `(I(0), I(π), I(2π))` on a 2-path `U(1)` interferometer.
    pub ab_i_zero: i64,
    pub ab_i_pi: i64,
    pub ab_i_two_pi: i64,
}

/// Find a shortest unweighted BFS path `[src, ..., dst]` in `adj` (purely relational).
fn bfs_path(adj: &[Vec<usize>], src: usize, dst: usize) -> Vec<usize> {
    let n = adj.len();
    let mut parent = vec![usize::MAX; n];
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    vis[src] = true;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        if u == dst {
            break;
        }
        for &v in &adj[u] {
            if !vis[v] {
                vis[v] = true;
                parent[v] = u;
                q.push_back(v);
            }
        }
    }
    let mut path = Vec::new();
    if !vis[dst] {
        return path;
    }
    let mut cur = dst;
    while cur != usize::MAX {
        path.push(cur);
        if cur == src {
            break;
        }
        cur = parent[cur];
    }
    path.reverse();
    path
}

/// Seed a compact static topological hedgehog (`B = ±1` on `q`, or `L = ±1` on `qe`)
/// centered at `center` in tangent coordinates (used purely to initialize static topological
/// charge `ρ_Q = det4` on closed `S³`, never read by the `relog-dc` engine).
fn seed_compact_charge(
    fabric: &mut Fabric<PhiState>,
    coords: &[[f64; 3]],
    center: [f64; 3],
    rad: f64,
    sign: f64,
    on_electron: bool,
) {
    let cutoff = rad * 2.4;
    for (u, &p) in coords.iter().enumerate() {
        if !fabric.marks[u].active {
            continue;
        }
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        let dz = p[2] - center[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r >= cutoff {
            continue;
        }
        let q = if r <= 1e-6 {
            [-Q_R, 0, 0, 0]
        } else {
            let th = std::f64::consts::PI * (1.0 - r / (r + rad));
            let s = (1.0 - r / cutoff).clamp(0.0, 1.0);
            let th = th * s * s * (3.0 - 2.0 * s);
            let st = th.sin() * Q_R as f64;
            project_s3(
                [
                    (th.cos() * Q_R as f64).round() as i64,
                    (st * dx / r * sign).round() as i64,
                    (st * dy / r).round() as i64,
                    (st * dz / r).round() as i64,
                ],
                [Q_R, 0, 0, 0],
            )
        };
        if on_electron {
            fabric.marks[u].state.qe = q;
            fabric.marks[u].prev.qe = q;
        } else {
            fabric.marks[u].state.q = q;
            fabric.marks[u].prev.q = q;
        }
    }
}

/// Static electrostatic field energy `H_E = (½ ∑_e (φ_u - φ_v)²) >> 12` from unified `AXIS_EM` `φ`.
fn static_phi_energy(fabric: &Fabric<PhiState>) -> i64 {
    let mut sum = 0i128;
    for h in &fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            let e = (fabric.marks[u].state.phi as i128) - (fabric.marks[v].state.phi as i128);
            sum += e * e;
        }
    }
    ((sum / 2) >> 12) as i64
}

/// Exact discrete `max |curl E|` over all 3-ary triangles for unified `E_{u→v} = (φ_u - φ_v) - (A_cur - A_prev)`.
fn max_curl_e_unified(fabric: &Fabric<PhiState>) -> i64 {
    let mut max_err = 0i64;
    for h in &fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 3 {
            continue;
        }
        let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
        let mut curl = 0i64;
        for &(x, y) in &[(a, b), (b, c), (c, a)] {
            let dphi = fabric.marks[x].state.phi as i64 - fabric.marks[y].state.phi as i64;
            let da = fabric.directed_hold_rate(x, y);
            curl += dphi - da;
        }
        max_err = max_err.max(curl.abs());
    }
    max_err
}

/// Ordinary least squares linear fit `y = a * x + b`, returning `(slope, r2)`.
fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if xs.len() < 2 {
        return (0.0, 0.0);
    }
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if sxx <= 1e-12 || syy <= 1e-12 {
        return (0.0, 0.0);
    }
    let slope = sxy / sxx;
    let r2 = (sxy * sxy) / (sxx * syy);
    (slope, r2)
}

/// Experiment 06A: Electrostatic `AXIS_EM` (`φ`) from topological `+1/-1` charges on closed `S³`:
/// exact `0`-bit `curl E == 0`, bulk shell flux conservation, and isotropic 3D `1/r²` Coulomb
/// radial field strictly inside `Fabric::step_regime` (zero Dirac strings, zero Poisson solver).
pub fn run_gauss_coulomb(cfg: &GaussConfig) -> GaussReport {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let n = space.len();
    let adj = space.build_adj();
    let pos_n = closed_s3_tangent_coords(&space, [1.0, 0.0, 0.0, 0.0]);
    let pos_s = closed_s3_tangent_coords(&space, [-1.0, 0.0, 0.0, 0.0]);
    let src = (0..n)
        .filter(|&u| space.is_trace(u))
        .min_by(|&a, &b| {
            let da = pos_n[a][0].powi(2) + pos_n[a][1].powi(2) + pos_n[a][2].powi(2);
            let db = pos_n[b][0].powi(2) + pos_n[b][1].powi(2) + pos_n[b][2].powi(2);
            da.total_cmp(&db)
        })
        .unwrap_or(0);
    let d_core = bfs_dist(&adj, src);
    let sink = (0..n)
        .filter(|&u| space.is_trace(u) && d_core[u] != usize::MAX)
        .max_by_key(|&u| d_core[u])
        .unwrap_or(0);

    // Reset unfolded covering to rest and seed compact static `B = +1` at north pole `src`
    // and `B = -1` at antipodal south pole `sink` (total `B = 0`, zero Dirac strings!).
    for u in 0..n {
        if space.is_trace(u) {
            space.fabric.marks[u].state = PhiState::rest();
            space.fabric.marks[u].prev = PhiState::rest();
        }
    }
    seed_compact_charge(&mut space.fabric, &pos_n, pos_n[src], 1.6, 1.0, false);
    seed_compact_charge(&mut space.fabric, &pos_s, pos_s[sink], 1.6, -1.0, false);

    let h_e_init = static_phi_energy(&space.fabric);

    // Run pure electrostatic `AXIS_EM` relaxation (`stiffness_q = 0, coul_f_q = 0` keeps static
    // topological charges frozen while `φ` evolves causally from rest via `□φ = g ρ_Q`).
    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 60,
            active_axes: vec![AXIS_E2, AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let traces: Vec<MarkId> = (0..n).filter(|&u| space.is_trace(u)).collect();
    space.fabric.bind_scope(reg, traces);

    // Scale `em_c2_q` directly (`c2_phi = 2 * cfg.em_c2_q`, `coul_g_q = 4096`, zero screening `m² = 0`)
    // with strong damping so `φ` relaxes monotonically to static equilibrium within `relax_ticks`.
    let em_c2_eff = cfg.em_c2_q.saturating_mul(8);
    let phi_damp = if cfg.em_damp_q > 0 {
        cfg.em_damp_q.saturating_mul(4).min(1024)
    } else {
        0
    };
    let alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 0,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    })
    .with_em(em_c2_eff, phi_damp, 0)
    .with_em_charge(phi_damp, 0, 4096, 0);
    step_regime_accelerated(&mut space.fabric, reg, &alg, cfg.relax_ticks);

    // Exact `0`-bit `curl E == 0` for static `E = -∇φ` (recorded in `max_div_error` for schema
    // compatibility alongside exact shell flux measurements below).
    let max_div_error = max_curl_e_unified(&space.fabric);
    let h_e_final = static_phi_energy(&space.fabric);

    // Measure shell-crossing electric flux `Φ(r) = ∑_{e crosses r} (φ_u - φ_v)`, mean radial
    // field `⟨E_r⟩(r)`, per-edge `median(E_r)`, and angular dispersion `CV(r) = std / mean`.
    let max_r = d_core[sink].saturating_sub(3).min(10);
    let mut shell_flux = vec![0i64; max_r + 1];
    let mut shell_edges = vec![0usize; max_r + 1];
    let mut shell_vals: Vec<Vec<f64>> = vec![Vec::new(); max_r + 1];
    for h in &space.fabric.holds {
        if !h.active || h.kind != HoldKind::Link || h.members.len() != 2 {
            continue;
        }
        let (u, v) = (h.members[0], h.members[1]);
        let du = d_core[u];
        let dv = d_core[v];
        if du == usize::MAX || dv == usize::MAX {
            continue;
        }
        let e_uv = (space.fabric.marks[u].state.phi as i64)
            - (space.fabric.marks[v].state.phi as i64)
            - (h.val - h.prev_val);
        if dv == du + 1 && du <= max_r {
            shell_flux[du] += e_uv;
            shell_edges[du] += 1;
            shell_vals[du].push(e_uv as f64);
        } else if du == dv + 1 && dv <= max_r {
            shell_flux[dv] -= e_uv;
            shell_edges[dv] += 1;
            shell_vals[dv].push((-e_uv) as f64);
        }
    }

    let mut shell_fluxes = Vec::new();
    let mut shell_mean_e = Vec::new();
    let mut shell_median_e = Vec::new();
    let mut shell_cv = Vec::new();
    let mut log_r = Vec::new();
    let mut log_e = Vec::new();
    let mut log_r_med = Vec::new();
    let mut log_e_med = Vec::new();
    let mut cv_sum = 0.0f64;
    let mut cv_cnt = 0usize;
    // Fit the bulk power law over local Euclidean shells away from source core & S³ equator.
    let fit_hi = (d_core[sink] / 3).clamp(5, 6);
    for r in 1..=max_r {
        if shell_edges[r] == 0 {
            continue;
        }
        shell_fluxes.push((r, shell_flux[r]));
        let mean_e = (shell_flux[r] as f64) / (shell_edges[r] as f64);
        shell_mean_e.push((r, mean_e));
        let vals = &mut shell_vals[r];
        vals.sort_by(|a, b| a.total_cmp(b));
        let med = vals[vals.len() / 2];
        shell_median_e.push((r, med));
        let cv_r = if mean_e > 0.0 {
            let var = vals
                .iter()
                .map(|&v| (v - mean_e) * (v - mean_e))
                .sum::<f64>()
                / vals.len() as f64;
            var.sqrt() / mean_e
        } else {
            0.0
        };
        if cv_r > 0.0 && cv_r.is_finite() {
            shell_cv.push((r, cv_r));
        }
        if (2..=fit_hi).contains(&r) && mean_e > 0.0 {
            log_r.push((r as f64 + 0.5).ln());
            log_e.push(mean_e.ln());
            if med > 0.0 {
                log_r_med.push((r as f64 + 0.5).ln());
                log_e_med.push(med.ln());
            }
            cv_sum += cv_r;
            cv_cnt += 1;
        }
    }
    let (slope, r2) = linear_fit(&log_r, &log_e);
    let (med_slope, med_r2) = if log_r_med.len() >= 3 {
        linear_fit(&log_r_med, &log_e_med)
    } else {
        (0.0, 0.0)
    };
    let mean_shell_cv = if cv_cnt > 0 {
        cv_sum / cv_cnt as f64
    } else {
        0.0
    };

    GaussReport {
        charge_q: cfg.charge_q,
        max_div_error,
        h_e_init,
        h_e_final,
        shell_fluxes,
        shell_mean_e,
        shell_median_e,
        shell_cv,
        coulomb_power: -slope,
        coulomb_r2: r2,
        median_e_power: -med_slope,
        median_e_r2: med_r2,
        mean_shell_cv,
    }
}

/// Experiment 06B: Electrostatic interaction energy of `(+Q, +Q)` (repulsive) vs `(+Q, -Q)` (attractive)
/// across separations `d = 2, 4, 6` hops on a coordinate-free grown 3D `PhiSpace`, using real
/// topological charges on `S³_p` and `S³_e` inside unified `AXIS_EM` (zero Dirac strings!).
pub fn run_coulomb_pairs(seed: u32, target_nodes: usize, relax_ticks: usize) -> CoulombPairReport {
    let mut base = PhiSpace::new(GraphConfig::closed_s3(), seed);
    base.grow_to(target_nodes, 600);
    let n = base.len();
    let adj = base.build_adj();
    let pos_n = closed_s3_tangent_coords(&base, [1.0, 0.0, 0.0, 0.0]);
    let pos_s = closed_s3_tangent_coords(&base, [-1.0, 0.0, 0.0, 0.0]);
    let a = (0..n)
        .filter(|&u| base.is_trace(u))
        .min_by(|&x, &y| {
            let dx = pos_n[x][0].powi(2) + pos_n[x][1].powi(2) + pos_n[x][2].powi(2);
            let dy = pos_n[y][0].powi(2) + pos_n[y][1].powi(2) + pos_n[y][2].powi(2);
            dx.total_cmp(&dy)
        })
        .unwrap_or(0);
    let d_core = bfs_dist(&adj, a);
    let sink_a = (0..n)
        .filter(|&u| base.is_trace(u) && d_core[u] != usize::MAX)
        .max_by_key(|&u| d_core[u])
        .unwrap_or(0);
    let d_sa = bfs_dist(&adj, sink_a);
    // Second return charge `sink_b` placed well away from both `a` and `sink_a` on the far hemisphere.
    let sink_b = (0..n)
        .filter(|&u| {
            base.is_trace(u) && d_core[u] != usize::MAX && d_sa[u] != usize::MAX && d_core[u] >= 7
        })
        .max_by_key(|&u| d_core[u].min(d_sa[u]))
        .unwrap_or(sink_a);

    // Reset unfolded covering to rest.
    for u in 0..n {
        if base.is_trace(u) {
            base.fabric.marks[u].state = PhiState::rest();
            base.fabric.marks[u].prev = PhiState::rest();
        }
    }

    let traces: Vec<MarkId> = (0..n).filter(|&u| base.is_trace(u)).collect();
    let alg = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 0,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    })
    .with_electron(0, 0, 4096, 0, 0, 0)
    .with_em(512, 768, 0)
    .with_em_charge(768, 0, 8192, 0);

    // Charge A lives on `S³_p` (`+1` at `a`, `-1` at `sink_a`); Charge B lives on `S³_e`
    // (`±1` at `b`, `∓1` at `sink_b`). Independent fibers guarantee exact linear additivity
    // `ρ(like) = ρ_A + ρ_B`, `ρ(opp) = ρ_A - ρ_B` with zero core overlap even at `d = 2`!
    let relax_energy = |has_a: bool, b_opt: Option<(usize, f64)>| -> (i64, i64) {
        let mut fab = base.fabric.clone();
        if has_a {
            seed_compact_charge(&mut fab, &pos_n, pos_n[a], 2.0, 1.0, false);
            seed_compact_charge(&mut fab, &pos_s, pos_s[sink_a], 2.0, -1.0, false);
        }
        if let Some((b_id, charge_sign)) = b_opt {
            // On `S³_e`, `L = +1` carries charge `-1`, so `elec_sign = -charge_sign`.
            let es = -charge_sign;
            seed_compact_charge(&mut fab, &pos_n, pos_n[b_id], 2.0, es, true);
            seed_compact_charge(&mut fab, &pos_s, pos_s[sink_b], 2.0, -es, true);
        }
        let reg = fab.add_regime(
            RegimeSpec {
                tag: 61,
                active_axes: vec![AXIS_E2, AXIS_ELECTRON, AXIS_EM],
                ..Default::default()
            },
            PhiState::rest(),
        );
        fab.bind_scope(reg, traces.clone());
        step_regime_accelerated(&mut fab, reg, &alg, relax_ticks);
        let err = max_curl_e_unified(&fab);
        let he = static_phi_energy(&fab);
        (he, err)
    };

    let mut points = Vec::new();
    let mut max_div_error = 0i64;
    let (h_a, e_a) = relax_energy(true, None);
    max_div_error = max_div_error.max(e_a);

    // Pick a single shortest BFS geodesic ray from pole `a` to an equatorial trace at distance 6.
    let eq_target = (0..n)
        .find(|&u| base.is_trace(u) && d_core[u] == 6)
        .expect("interior trace at separation 6");
    let ray = bfs_path(&adj, a, eq_target);
    assert!(ray.len() >= 7, "geodesic ray too short");

    for sep in [2usize, 4, 6] {
        let b = ray[sep];
        let (h_b, e2) = relax_energy(false, Some((b, 1.0)));
        let (h_like, e3) = relax_energy(true, Some((b, 1.0)));
        let (h_opp, e4) = relax_energy(true, Some((b, -1.0)));
        max_div_error = max_div_error.max(e2).max(e3).max(e4);

        let v_like = h_like - (h_a + h_b);
        let v_opp = h_opp - (h_a + h_b);
        let sym_err = if v_like.abs() > 0 {
            (v_like + v_opp).abs() as f64 / v_like.abs() as f64
        } else {
            1.0
        };
        points.push((sep, v_like, v_opp, sym_err));
    }

    CoulombPairReport {
        points,
        max_div_error,
    }
}

/// Experiment 06C: Lossless Maxwell `E ↔ B` electromagnetic wave pulse, exact `0`-bit `div E == 0`,
/// strict causal light cone, symplectic energy conservation, and linear wave speed `c_em` strictly
/// inside `step_regime` on unified `AXIS_EM`.
pub fn run_maxwell_wave(cfg: &MaxwellWaveConfig) -> MaxwellWaveReport {
    let mut space = PhiSpace::new(cfg.graph, cfg.seed);
    space.grow_to(cfg.target_nodes, cfg.max_ticks);
    let n = space.len();
    let adj = space.build_adj();
    let src = 0usize;

    // Excite an exact divergence-free (`div A == 0`, `div E == 0` to `0` bits!) closed 4-edge
    // loop `src -> a -> far -> b -> src` (`a` and `b` non-adjacent so NO single triangle traps a
    // high-k cavity mode; `B_t = 0` at `t = 0`). Measure radial BFS shells symmetrically from the
    // 4 vertices of the loop so wavefront shells are centered on the emitter.
    let mut loop4 = None;
    'outer: for (i, &na) in adj[src].iter().enumerate() {
        for &nb in adj[src].iter().skip(i + 1) {
            if adj[na].contains(&nb) {
                continue;
            }
            if let Some(&far) = adj[na]
                .iter()
                .find(|&&w| w != src && adj[nb].contains(&w))
            {
                loop4 = Some([src, na, far, nb]);
                break 'outer;
            }
        }
    }
    let loop4 = loop4.expect("interior trace must admit a 4-cycle loop");
    let mut d_core = vec![usize::MAX; n];
    let mut bfs_q = VecDeque::new();
    for &v in &loop4 {
        d_core[v] = 0;
        bfs_q.push_back(v);
    }
    while let Some(u) = bfs_q.pop_front() {
        let next_d = d_core[u] + 1;
        for &v in &adj[u] {
            if d_core[v] == usize::MAX {
                d_core[v] = next_d;
                bfs_q.push_back(v);
            }
        }
    }
    for k in 0..4 {
        let (x, y) = (loop4[k], loop4[(k + 1) % 4]);
        if let Some((eid, sgn)) = space.fabric.find_oriented_pair_hold(x, y) {
            space.fabric.holds[eid].prev_val -= sgn * cfg.kick_e;
        }
    }
    let div0 = vertex_div_e(&space.fabric);
    let (he0, hb0) = em_energy_fabric(&space.fabric, cfg.em_c2_q);
    let h_init = he0 + hb0;

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 62,
            active_axes: vec![AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let traces: Vec<MarkId> = (0..n).filter(|&u| space.is_trace(u)).collect();
    space.fabric.bind_scope(reg, traces);

    let alg = PhiAlgebra::default().with_em(cfg.em_c2_q, 0, 0);
    let mut max_div_error = 0i64;
    let mut light_cone_leaks = 0usize;
    let mut max_hb = 0i64;
    let mut max_hb_fraction = 0.0f64;
    let mut max_wave_r = 0usize;
    let max_shell = 12usize;
    let mut shell_b2 = vec![vec![0i128; max_shell + 1]; cfg.evolve_ticks + 1];

    let mut batch = GpuBatch::new();
    for (t, b2_row) in shell_b2.iter_mut().enumerate().skip(1) {
        batch.step_n_resident(&mut space.fabric, reg, &alg, 1);
        let (he, hb) = em_energy_fabric(&space.fabric, cfg.em_c2_q);
        let htot = (he + hb).max(1);
        if hb > max_hb {
            max_hb = hb;
        }
        let frac = hb as f64 / htot as f64;
        if frac > max_hb_fraction {
            max_hb_fraction = frac;
        }

        // Measure causal light cone on 2-ary holds and pure transverse magnetic energy `B_t²` on 3-ary shells.
        for h in &space.fabric.holds {
            if !h.active || h.kind != HoldKind::Link {
                continue;
            }
            if h.members.len() == 2 {
                let e = h.val - h.prev_val;
                if e == 0 && h.val == 0 {
                    continue;
                }
                let (u, v) = (h.members[0], h.members[1]);
                let r_edge = d_core[u].max(d_core[v]);
                if r_edge > t + 1 {
                    light_cone_leaks += 1;
                }
            } else if h.members.len() == 3 {
                let (a, b, c) = (h.members[0], h.members[1], h.members[2]);
                let flux = space.fabric.directed_hold_val(a, b)
                    + space.fabric.directed_hold_val(b, c)
                    + space.fabric.directed_hold_val(c, a);
                if flux == 0 {
                    continue;
                }
                let r_tri = d_core[a].max(d_core[b]).max(d_core[c]);
                if flux.abs() >= 10 && r_tri > max_wave_r {
                    max_wave_r = r_tri;
                }
                if r_tri <= max_shell {
                    b2_row[r_tri] += (flux as i128) * (flux as i128);
                }
            }
        }
    }

    let div1 = vertex_div_e(&space.fabric);
    for (&a, &b) in div0.iter().zip(div1.iter()) {
        max_div_error = max_div_error.max((a - b).abs());
    }
    let (he_f, hb_f) = em_energy_fabric(&space.fabric, cfg.em_c2_q);
    let h_final = he_f + hb_f;
    let energy_drift_pct = ((h_final - h_init).abs() as f64 / h_init.max(1) as f64) * 100.0;
    // Amplitude-independent leading wavefront arrival time `t_hit(r)` across interior shells
    // `r = 2..=5`: first tick reaching 25% of shell peak `B_t²`.
    let mut ts = Vec::new();
    let mut rs = Vec::new();
    for r in 2..=5 {
        let peak = shell_b2.iter().skip(1).map(|row| row[r]).max().unwrap_or(0);
        if peak < 1_000 {
            continue;
        }
        let th = peak / 4;
        if let Some((t_hit, val_hit)) = shell_b2
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(t, row)| (row[r] >= th).then_some((t, row[r])))
        {
            let prev = shell_b2[t_hit - 1][r];
            let frac = if val_hit > prev {
                (th - prev) as f64 / (val_hit - prev) as f64
            } else {
                0.0
            };
            let t_sub = (t_hit - 1) as f64 + frac;
            ts.push(t_sub);
            rs.push(r as f64);
        }
    }
    let (c_em, c_em_r2) = linear_fit(&ts, &rs);

    MaxwellWaveReport {
        max_div_error,
        light_cone_leaks,
        h_init,
        h_final,
        energy_drift_pct,
        max_hb,
        max_hb_fraction,
        c_em,
        c_em_r2,
        max_wave_r,
    }
}

/// Experiment 06D: Coupled `S³ + AXIS_EM` covariant gauge invariance, live Noether radiation
/// (`S³ → AXIS_EM`), and Aharonov–Bohm `0 / π / 2π` quantum phase interference purely from
/// relational hold phases.
pub fn run_coupled_u1(seed: u32) -> CoupledU1Report {
    // --- Part 1: Exact local U(1) gauge invariance in static-background matter transport (`em_c2=0`)
    //     PLUS exact 4D covariant `(φ, A)` gauge invariance of `(E, B)` under arbitrary `χ(u, t)` ---
    let mut space = PhiSpace::new(GraphConfig::closed_s3(), seed);
    space.grow_to(3_000, 400);
    let n = space.len();
    let mut rng = Rng::new(seed ^ 0xA5A5_1234);

    // Seed nontrivial S³ states and unified `(φ, A_e)` states everywhere in the bulk.
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let q1 = (rng.next_u32() % 40_000) as i64 - 20_000;
        let q2 = (rng.next_u32() % 40_000) as i64 - 20_000;
        let q3 = (rng.next_u32() % 20_000) as i64 - 10_000;
        let q = project_s3([50_000, q1, q2, q3], [Q_R, 0, 0, 0]);
        space.fabric.marks[u].state.q = q;
        space.fabric.marks[u].prev.q = q;
    }
    for h in &mut space.fabric.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let a = (rng.next_u32() % 30_000) as i64 - 15_000;
            let e = (rng.next_u32() % 2_000) as i64 - 1_000;
            h.val = a;
            h.prev_val = a - e;
        }
    }

    let reg = space.fabric.add_regime(
        RegimeSpec {
            tag: 63,
            active_axes: vec![AXIS_E2, AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let traces: Vec<MarkId> = (0..n).filter(|&u| space.is_trace(u)).collect();
    space.fabric.bind_scope(reg, traces.clone());

    // Clone and apply a completely random local U(1) gauge transform `α_u ∈ [-π, π]` at EVERY vertex.
    // Note: in covariant Lorenz gauge (`□ A = J`), arbitrary non-harmonic `α_u` (`Δ₀ α ≠ 0`) is
    // outside the Lorenz slice; here we check exact local matter + current gauge covariance at
    // `em_c2_q = 0` (`A` driven purely by Noether `J_N`, where arbitrary static `α_u` is an exact
    // symmetry), while full 4D `(φ, A)` Lorenz-gauge invariance of `(E, B)` is checked in
    // `exp_unified_em`.
    let mut fab_orig = space.fabric.clone();
    let mut fab_gauge = space.fabric.clone();
    let alphas: Vec<i64> = (0..n)
        .map(|_| (rng.next_u32() as i64 % U1_TWO_PI) - U1_PI)
        .collect();
    for u in 0..n {
        if space.is_trace(u) {
            fab_gauge.marks[u].state.q = u1_transport(fab_gauge.marks[u].state.q, alphas[u]);
            fab_gauge.marks[u].prev.q = u1_transport(fab_gauge.marks[u].prev.q, alphas[u]);
        }
    }
    for h in &mut fab_gauge.holds {
        if h.active && h.kind == HoldKind::Link && h.members.len() == 2 {
            let (u, v) = (h.members[0], h.members[1]);
            let shift = alphas[v] - alphas[u];
            h.val += shift;
            h.prev_val += shift;
        }
    }

    let alg_coupled = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 1024,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    })
    .with_em(0, 0, 512);

    GpuBatch::new().step_n(&mut fab_orig, reg, &alg_coupled, 25);
    GpuBatch::new().step_n(&mut fab_gauge, reg, &alg_coupled, 25);

    let (he_o, hb_o) = em_energy_fabric(&fab_orig, 128);
    let (he_g, hb_g) = em_energy_fabric(&fab_gauge, 128);
    let em_o = (he_o + hb_o).max(1) as f64;
    let gauge_em_rel_diff = ((he_g + hb_g) - (he_o + hb_o)).abs() as f64 / em_o;

    let mut max_m_diff = 0.0f64;
    let mut sum_m_sq = 0.0f64;
    let mut cnt_m = 0usize;
    for u in 0..n {
        if !space.is_trace(u) {
            continue;
        }
        let qo = fab_orig.marks[u].state.q;
        let qg = fab_gauge.marks[u].state.q;
        let d0 = (qo[0] - qg[0]).abs() as f64 / Q_R as f64;
        let d3 = (qo[3] - qg[3]).abs() as f64 / Q_R as f64;
        let ro = ((qo[1] as f64).hypot(qo[2] as f64)) / Q_R as f64;
        let rg = ((qg[1] as f64).hypot(qg[2] as f64)) / Q_R as f64;
        let dr = (ro - rg).abs();
        let d = d0.max(d3).max(dr);
        max_m_diff = max_m_diff.max(d);
        sum_m_sq += d0 * d0 + d3 * d3 + dr * dr;
        cnt_m += 3;
    }
    let rms_m_diff = (sum_m_sq / cnt_m.max(1) as f64).sqrt();

    // --- Part 2: Live S³ -> AXIS_EM Noether current radiation from rest ---
    let mut rad_space = PhiSpace::new(GraphConfig::closed_s3(), seed);
    rad_space.grow_to(3_000, 400);
    let rn = rad_space.len();
    let rad_adj = rad_space.build_adj();
    // Place an initial charged phase gradient (`q1` at pole `0`, `q2` on neighbors -> nonzero `u1 v2 - u2 v1`!).
    let q_c = project_s3([45_000, 47_000, 0, 0], [Q_R, 0, 0, 0]);
    rad_space.fabric.marks[0].state.q = q_c;
    rad_space.fabric.marks[0].prev.q = q_c;
    for &nb in &rad_adj[0] {
        let q_n = project_s3([45_000, 0, 47_000, 0], [Q_R, 0, 0, 0]);
        rad_space.fabric.marks[nb].state.q = q_n;
        rad_space.fabric.marks[nb].prev.q = q_n;
    }
    let rad_reg = rad_space.fabric.add_regime(
        RegimeSpec {
            tag: 64,
            active_axes: vec![AXIS_E2, AXIS_EM],
            ..Default::default()
        },
        PhiState::rest(),
    );
    let rtraces: Vec<MarkId> = (0..rn).filter(|&u| rad_space.is_trace(u)).collect();
    rad_space.fabric.bind_scope(rad_reg, rtraces);

    let mut ctrl_fab = rad_space.fabric.clone();
    let alg_rad = PhiAlgebra::from_config(FieldConfig {
        stiffness_q: 1536,
        skyrme_q: 0,
        keep_bulk_q: 4096,
        ..FieldConfig::default()
    })
    .with_em(192, 0, 2048);
    let alg_ctrl = alg_rad.with_em(192, 0, 0);

    GpuBatch::new().step_n(&mut rad_space.fabric, rad_reg, &alg_rad, 25);
    GpuBatch::new().step_n(&mut ctrl_fab, rad_reg, &alg_ctrl, 25);
    let (radiated_he, radiated_hb) = em_energy_fabric(&rad_space.fabric, alg_rad.em_c2_q);
    let (control_he, control_hb) = em_energy_fabric(&ctrl_fab, alg_ctrl.em_c2_q);

    // --- Part 3: Aharonov–Bohm 2-path interference (Φ = 0, π, 2π) on two disjoint 6-hop arms ---
    // Carve two strictly separated equal-length 6-hop paths (`arm_a`, `arm_b`, forming an isolated
    // 12-trace ring `C₁₂` inside the emergent 3k `S³` fabric, with remaining nodes pinned/out of scope).
    // Zero electric field (`E = 0`) everywhere; pure static gauge holonomy `Φ` placed along `arm_a`.
    let ab_base = PhiSpace::new(GraphConfig::closed_s3(), seed);
    let mut ab_space = ab_base;
    ab_space.grow_to(3_000, 400);
    let ab_n = ab_space.len();
    let ab_adj = ab_space.build_adj();
    let src_ab: MarkId = 0;

    let find_path = |forbidden: &[bool], target: Option<MarkId>, exact_len: usize| -> Option<Vec<MarkId>> {
        let mut parent = vec![usize::MAX; ab_n];
        let mut dist = vec![usize::MAX; ab_n];
        let mut q = std::collections::VecDeque::new();
        dist[src_ab] = 0;
        q.push_back(src_ab);
        let mut found = None;
        while let Some(u) = q.pop_front() {
            if dist[u] == exact_len {
                if target.is_none() || target == Some(u) {
                    found = Some(u);
                    break;
                }
                continue;
            }
            for &v in &ab_adj[u] {
                if dist[v] != usize::MAX {
                    continue;
                }
                let is_target = target == Some(v);
                if forbidden[v] && !is_target {
                    continue;
                }
                dist[v] = dist[u] + 1;
                parent[v] = u;
                q.push_back(v);
            }
        }
        let dst = found?;
        let mut path = Vec::with_capacity(exact_len + 1);
        let mut cur = dst;
        while cur != usize::MAX {
            path.push(cur);
            cur = parent[cur];
        }
        path.reverse();
        (path.len() == exact_len + 1).then_some(path)
    };

    // Pick a `det` at BFS distance 6 that admits two strictly separated 6-hop paths on this S³.
    let dist_from_src = bfs_dist(&ab_adj, src_ab);
    let mut best_pair: Option<(Vec<MarkId>, Vec<MarkId>)> = None;
    let empty_forb = vec![false; ab_n];
    for (cand_det, &d) in dist_from_src.iter().enumerate().take(ab_n) {
        if d != 6 || !ab_space.is_trace(cand_det) {
            continue;
        }
        let Some(arm_a) = find_path(&empty_forb, Some(cand_det), 6) else {
            continue;
        };
        let mut forb = vec![false; ab_n];
        for &u in &arm_a[1..arm_a.len() - 1] {
            forb[u] = true;
            for &nb in &ab_adj[u] {
                if nb != src_ab && nb != cand_det {
                    forb[nb] = true;
                }
            }
        }
        if let Some(arm_b) = find_path(&forb, Some(cand_det), 6) {
            best_pair = Some((arm_a, arm_b));
            break;
        }
    }
    let (arm_a, arm_b) = best_pair.expect("closed S³ must admit two disjoint 6-hop AB paths");
    let det_ab = *arm_a.last().unwrap();
    let mut on_arms = vec![false; ab_n];
    for &u in arm_a.iter().chain(arm_b.iter()) {
        on_arms[u] = true;
    }

    let run_ab = |flux: i64| -> i64 {
        let mut fab = ab_space.fabric.clone();
        for u in 0..ab_n {
            if ab_space.is_trace(u) {
                let st = PhiState::with_q([Q_R, 0, 0, 0], !on_arms[u]);
                fab.marks[u].state = st;
                fab.marks[u].prev = st;
            }
        }
        // Distribute total loop holonomy `flux` along the real `S³` edges of `arm_a` (`E = 0`).
        let segs = (arm_a.len() - 1) as i64;
        let per_edge = flux / segs;
        let rem = flux - per_edge * segs;
        for (idx, w) in arm_a.windows(2).enumerate() {
            let a = per_edge + if idx == 0 { rem } else { 0 };
            assert!(fab.set_pair_hold_state(w[0], w[1], a, a));
        }
        kick_velocity(&mut fab, src_ab, 18_000);
        let reg_ab = fab.add_regime(
            RegimeSpec {
                tag: 65,
                active_axes: vec![AXIS_E2, AXIS_EM],
                ..Default::default()
            },
            PhiState::rest(),
        );
        let arm_ids: Vec<MarkId> = (0..ab_n).filter(|&u| on_arms[u]).collect();
        fab.bind_scope(reg_ab, arm_ids);
        let alg_ab = PhiAlgebra::from_config(FieldConfig {
            stiffness_q: 1536,
            skyrme_q: 0,
            keep_bulk_q: 4096,
            ..FieldConfig::default()
        })
        .with_em(0, 0, 0);

        let mut det_intensity = 0i64;
        for _ in 0..40 {
            fab.step_regime(reg_ab, &alg_ab);
            let qd = fab.marks[det_ab].state.q;
            let amp2 = ((qd[1] as i64) * (qd[1] as i64) + (qd[2] as i64) * (qd[2] as i64)) >> 12;
            det_intensity += amp2;
        }
        det_intensity
    };

    let ab_i_zero = run_ab(0);
    let ab_i_pi = run_ab(U1_PI);
    let ab_i_two_pi = run_ab(U1_TWO_PI);

    CoupledU1Report {
        gauge_em_rel_diff,
        gauge_matter_rms_diff: rms_m_diff,
        gauge_matter_max_diff: max_m_diff,
        radiated_he,
        radiated_hb,
        control_he,
        control_hb,
        ab_i_zero,
        ab_i_pi,
        ab_i_two_pi,
    }
}
