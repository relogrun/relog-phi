//! Experiment 01: Coordinate-free metric emergence (`D(r)` and `1/r^α` flux law).
//!
//! Measures the emergent geometry strictly by graph hop distance (BFS) and
//! discrete Laplace flux (`L * phi = 0`) on the adjacency list — ZERO spatial
//! coordinates are ever used.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::graph::{Graph, GraphConfig};

pub const PROBE_MAX_R: usize = 16;

fn default_max_ticks() -> usize {
    600
}

/// Configuration for Experiment 01 (`"experiment": "metric"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricConfig {
    pub seed: u32,
    pub target_nodes: usize,
    #[serde(default = "default_max_ticks")]
    pub max_ticks: usize,
    pub graph: GraphConfig,
}

impl MetricConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(32..=200_000).contains(&self.target_nodes) {
            return Err(format!("target_nodes must be 32..=200000, got {}", self.target_nodes));
        }
        if !(1..=10_000).contains(&self.max_ticks) {
            return Err(format!("max_ticks must be 1..=10000, got {}", self.max_ticks));
        }
        self.graph.validate()
    }
}

/// Measured hop-metric observables of a grown relational graph.
#[derive(Clone, Debug)]
pub struct MetricReport {
    pub nodes: usize,
    pub edges: usize,
    pub ticks: usize,
    pub diameter: u32,
    pub max_edge_gen_gap: u16,
    pub deg_avg: f64,
    pub deg_max: usize,
    pub deg_le_2_pct: f64,
    /// Surface scaling exponent `alpha_s` from `S(r) ~ r^alpha_s`.
    pub alpha_s: f64,
    /// Emergent Hausdorff dimension `D = 1 + alpha_s` (`V(r) ~ r^D`).
    pub dim: f64,
    /// Goodness of fit `R²` for `S(r) ~ r^alpha_s`.
    pub r2_s: f64,
    /// Radial Laplace potential-drop exponent `beta_flux` from
    /// `Δφ(r) = avg_phi(r) - avg_phi(r+1) ~ 1 / (r + 0.5)^beta_flux`.
    pub beta_flux: f64,
    /// Goodness of fit `R²` for `Δφ(r) ~ 1 / (r + 0.5)^beta_flux`.
    pub r2_flux: f64,
    /// Mean angular anisotropy `std(phi) / avg(phi)` over interior BFS shells (`r = 2..=valid_f_hi`),
    /// expressed as a percentage (`0%` = perfectly isotropic harmonic shells).
    pub phi_aniso_pct: f64,
    /// Per-radius mean shell count `S(r)` (`r = 1..=valid_s_hi`).
    pub shell_s: Vec<(usize, f64)>,
    /// Per-radius normalized radial Laplace potential drop `Δφ(r) / Δφ(2)` (`r = 1..=valid_f_hi`).
    pub flux_e: Vec<(usize, f64)>,
    /// Coordinate-free isotropy of the frontier from the solid center vertex `6`:
    /// `(min_hop, max_hop)` across frontier vertices (`child == NONE`).
    pub rim_hop_range: (usize, usize),
    /// Global causal shell-area exponent `p` from `N_shell(gen) ~ gen^p` (`0` = 1D tube,
    /// `1` = linear cone, `2` = flat 3D Euclidean, `>2` = hyperbolic / super-Euclidean).
    pub shell_gen_exp: f64,
    /// Goodness of fit `R²` for `N_shell(gen) ~ gen^p`.
    pub shell_gen_r2: f64,
}

/// Run Experiment 01 from a `MetricConfig` and return both the grown `Graph` and its `MetricReport`.
pub fn run(cfg: &MetricConfig) -> (Graph, MetricReport) {
    let mut g = Graph::new(cfg.graph, cfg.seed);
    g.grow_to(cfg.target_nodes, cfg.max_ticks);
    let report = measure_metric(&g);
    (g, report)
}

/// Pure hop-distance BFS from `src`.
pub fn bfs_dist(adj: &[Vec<usize>], src: usize) -> Vec<usize> {
    let mut dist = vec![usize::MAX; adj.len()];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in &adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = nd;
                q.push_back(v);
            }
        }
    }
    dist
}

/// Measure emergent Hausdorff dimension `D = 1 + alpha_s` and discrete Laplace flux
/// `Flux(r) ~ 1 / r^beta_flux` strictly from the graph's adjacency list.
pub fn measure_metric(graph: &Graph) -> MetricReport {
    let adj = &graph.adj;
    let n = adj.len();
    let edges = graph.edge_count();
    let deg_avg = if n > 0 { (2 * edges) as f64 / n as f64 } else { 0.0 };
    let deg_max = graph.max_degree();
    let deg_le_2_pct = if n > 0 {
        100.0 * graph.deg_le_2_count() as f64 / n as f64
    } else {
        0.0
    };
    let max_edge_gen_gap = graph.max_edge_gen_gap();

    if n < 30 {
        return MetricReport {
            nodes: n,
            edges,
            ticks: graph.ticks,
            diameter: 2,
            max_edge_gen_gap,
            deg_avg,
            deg_max,
            deg_le_2_pct,
            alpha_s: 0.0,
            dim: 1.0,
            r2_s: 0.0,
            beta_flux: 0.0,
            r2_flux: 0.0,
            phi_aniso_pct: 0.0,
            shell_s: Vec::new(),
            flux_e: Vec::new(),
            rim_hop_range: (0, 0),
            shell_gen_exp: 0.0,
            shell_gen_r2: 0.0,
        };
    }

    // 2-sweep graph diameter estimate.
    let d0 = bfs_dist(adj, 0);
    let p1 = (0..n)
        .filter(|&i| d0[i] < usize::MAX)
        .max_by_key(|&i| d0[i])
        .unwrap_or(0);
    let dp1 = bfs_dist(adj, p1);
    let p2 = (0..n)
        .filter(|&i| dp1[i] < usize::MAX)
        .max_by_key(|&i| dp1[i])
        .unwrap_or(0);
    let diameter = dp1[p2] as u32;

    // Select 3 low-eccentricity interior origins (no coordinates, strictly graph eccentricity).
    let mut cands = Vec::new();
    let stride = (n / 36).max(1);
    for u in (0..n).step_by(stride) {
        if adj[u].len() >= 4 {
            let du = bfs_dist(adj, u);
            let ecc = du
                .iter()
                .copied()
                .filter(|&x| x < usize::MAX)
                .max()
                .unwrap_or(usize::MAX);
            cands.push((ecc, u));
        }
    }
    if cands.len() < 3 {
        cands.clear();
        let mut by_deg: Vec<(usize, usize)> = (0..n).map(|u| (adj[u].len(), u)).collect();
        by_deg.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for &(_, u) in by_deg.iter().take(24) {
            if adj[u].len() >= 2 {
                let du = bfs_dist(adj, u);
                let ecc = du
                    .iter()
                    .copied()
                    .filter(|&x| x < usize::MAX)
                    .max()
                    .unwrap_or(usize::MAX);
                cands.push((ecc, u));
            }
        }
    }
    cands.sort_by_key(|&(e, _)| e);
    let sources: Vec<usize> = cands.into_iter().take(3).map(|(_, u)| u).collect();

    let mut s_acc = [0.0f64; PROBE_MAX_R + 1];
    let mut f_acc = [0.0f64; PROBE_MAX_R + 1];
    let mut aniso_acc = [0.0f64; PROBE_MAX_R + 1];
    let mut cnt_s = [0usize; PROBE_MAX_R + 1];
    let mut cnt_f = [0usize; PROBE_MAX_R + 1];
    let mut min_s_lim = PROBE_MAX_R;
    let mut min_sink_r = PROBE_MAX_R + 4;

    for &src in &sources {
        let d = bfs_dist(adj, src);
        let max_d = d
            .iter()
            .copied()
            .filter(|&x| x < usize::MAX)
            .max()
            .unwrap_or(1);

        // Place the Dirichlet sink (`phi = 0`) at a complete closed BFS sphere strictly
        // inside the finite graph: never past the nearest outer frontier (`child == NONE`)
        // and never past `peak_r + 1`, so no partial/Neumann boundary wall mixes in.
        let cap_r = max_d.min(PROBE_MAX_R + 4);
        let mut raw_sh = vec![0usize; cap_r + 1];
        let mut min_rim_d = cap_r;
        for (i, &di) in d.iter().enumerate() {
            if di <= cap_r {
                raw_sh[di] += 1;
            }
            if graph.child[i] == crate::core::graph::NONE && di < min_rim_d {
                min_rim_d = di;
            }
        }
        let mut peak_r = 2usize.min(cap_r);
        let mut peak_cnt = 0usize;
        for r in 2..=cap_r.saturating_sub(1) {
            if raw_sh[r] >= peak_cnt {
                peak_cnt = raw_sh[r];
                peak_r = r;
            }
        }
        // Flat 1D tube (`S(r) ≈ const`): extend sink along the full tube.
        if peak_r <= 2 && peak_cnt > 0 {
            for r in 3..=cap_r.saturating_sub(1) {
                if raw_sh[r] * 2 >= peak_cnt {
                    peak_r = r;
                } else {
                    break;
                }
            }
        }
        let s_lim = max_d.saturating_sub(2).min(PROBE_MAX_R);
        min_s_lim = min_s_lim.min(s_lim);
        let sink_r = (peak_r + 1).min(min_rim_d).min(max_d).clamp(5, PROBE_MAX_R + 4);
        min_sink_r = min_sink_r.min(sink_r);

        // Solve discrete Laplace equation `L * phi = 0` via SOR Gauss-Seidel
        // with unit source at `src` (`phi = 1`) and closed spherical Dirichlet sink at `d >= sink_r` (`phi = 0`).
        let mut phi = vec![0.0f64; n];
        phi[src] = 1.0;
        let omega = 1.45;
        for _ in 0..600 {
            let mut max_diff = 0.0f64;
            for i in 0..n {
                let di = d[i];
                if di == 0 || di >= sink_r {
                    continue;
                }
                let deg = adj[i].len();
                if deg == 0 {
                    continue;
                }
                let sum: f64 = adj[i].iter().map(|&j| phi[j]).sum();
                let target = sum / deg as f64;
                let old = phi[i];
                let val = old + omega * (target - old);
                let diff = (val - old).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                phi[i] = val;
            }
            if max_diff < 1e-8 {
                break;
            }
        }

        let mut sh_cnt = [0usize; PROBE_MAX_R + 2];
        let mut phi_sum = [0.0f64; PROBE_MAX_R + 2];
        let mut phi_sq = [0.0f64; PROBE_MAX_R + 2];
        for i in 0..n {
            let di = d[i];
            if di <= PROBE_MAX_R + 1 {
                sh_cnt[di] += 1;
                phi_sum[di] += phi[i];
                phi_sq[di] += phi[i] * phi[i];
            }
        }

        for r in 1..=s_lim {
            if sh_cnt[r] > 0 {
                s_acc[r] += sh_cnt[r] as f64;
                cnt_s[r] += 1;
            }
        }
        // Stay strictly inside the closed spherical sink: `r + 1 < sink_r`.
        let r_f_lim = sink_r.saturating_sub(2).min(PROBE_MAX_R);
        for r in 1..=r_f_lim {
            if sh_cnt[r] > 0 && sh_cnt[r + 1] > 0 {
                let avg_r = phi_sum[r] / sh_cnt[r] as f64;
                let avg_next = phi_sum[r + 1] / sh_cnt[r + 1] as f64;
                let drop = avg_r - avg_next;
                if drop > 1e-12 && avg_r > 1e-12 {
                    let var_r = (phi_sq[r] / sh_cnt[r] as f64 - avg_r * avg_r).max(0.0);
                    let rel_std = var_r.sqrt() / avg_r;
                    f_acc[r] += drop;
                    aniso_acc[r] += rel_std;
                    cnt_f[r] += 1;
                }
            }
        }
    }

    let need_cnt = sources.len().max(1);
    let max_common_s = min_s_lim;
    let max_common_f = min_sink_r.saturating_sub(2).min(PROBE_MAX_R);

    // Stop power-law fit at the expanding interior peak (before finite-ball outer boundary).
    let mut peak_s_r = 2usize;
    let mut peak_s = 0.0f64;
    for r in 2..=max_common_s {
        if cnt_s[r] == need_cnt {
            let sr = s_acc[r] / need_cnt as f64;
            if sr >= peak_s {
                peak_s = sr;
                peak_s_r = r;
            }
        }
    }

    // For a 1D tube (`S(r) ≈ const`), small noise at `r = 2` can make `peak_s_r == 2`
    // even though the tube stays constant all the way to `max_common_s`.
    if peak_s_r <= 2 && peak_s > 0.0 {
        for r in 3..=max_common_s {
            if cnt_s[r] == need_cnt && (s_acc[r] / need_cnt as f64) >= 0.5 * peak_s {
                peak_s_r = r;
            } else {
                break;
            }
        }
    }

    let valid_s_hi = peak_s_r.min(max_common_s);
    let valid_f_hi = valid_s_hi.min(max_common_f);
    let f2 = if cnt_f[2] == need_cnt {
        (f_acc[2] / need_cnt as f64).max(1e-12)
    } else {
        1.0
    };

    let mut shell_s = Vec::new();
    let mut flux_e = Vec::new();
    let mut xs_s = Vec::new();
    let mut ys_s = Vec::new();
    let mut xs_f = Vec::new();
    let mut ys_f = Vec::new();
    let mut aniso_sum = 0.0f64;
    let mut aniso_n = 0usize;

    for r in 1..=valid_s_hi {
        if cnt_s[r] == need_cnt {
            let sr = s_acc[r] / need_cnt as f64;
            shell_s.push((r, sr));
            if r >= 2 {
                xs_s.push(r as f64);
                ys_s.push(sr);
            }
        }
    }
    for r in 1..=valid_f_hi {
        if cnt_f[r] == need_cnt {
            let fr = f_acc[r] / need_cnt as f64;
            flux_e.push((r, fr / f2));
            if r >= 2 {
                // `Δφ(r) = avg_phi(r) - avg_phi(r+1)` is centered at midpoint `r + 0.5`.
                xs_f.push(r as f64 + 0.5);
                ys_f.push(fr);
                aniso_sum += aniso_acc[r] / need_cnt as f64;
                aniso_n += 1;
            }
        }
    }
    let phi_aniso_pct = if aniso_n > 0 {
        100.0 * aniso_sum / aniso_n as f64
    } else {
        0.0
    };

    let (alpha_s, r2_s) = fit_power_law(&xs_s, &ys_s);
    let (slope_f, r2_flux) = fit_power_law(&xs_f, &ys_f);

    // Coordinate-free frontier isotropy from solid center vertex `6` (if present).
    let rim_hop_range = if n > 6 {
        let dc = bfs_dist(adj, 6);
        let mut rmin = usize::MAX;
        let mut rmax = 0usize;
        for u in 0..n {
            if graph.child[u] == crate::core::graph::NONE && dc[u] < usize::MAX {
                rmin = rmin.min(dc[u]);
                rmax = rmax.max(dc[u]);
            }
        }
        if rmin == usize::MAX { (0, 0) } else { (rmin, rmax) }
    } else {
        (0, 0)
    };

    // Global causal shell-area exponent `N_shell(gen) ~ gen^p` over interior completed shells.
    let dgen = graph.diag_gen();
    let max_g = dgen.iter().copied().max().unwrap_or(0) as usize;
    let mut g_cnt = vec![0usize; max_g + 1];
    for &g in dgen {
        g_cnt[g as usize] += 1;
    }
    let mut gx = Vec::new();
    let mut gy = Vec::new();
    let g_hi = max_g.saturating_sub(2);
    for g in 2..=g_hi {
        if g_cnt[g] > 0 {
            gx.push(g as f64);
            gy.push(g_cnt[g] as f64);
        }
    }
    let (shell_gen_exp, shell_gen_r2) = fit_power_law(&gx, &gy);

    MetricReport {
        nodes: n,
        edges,
        ticks: graph.ticks,
        diameter,
        max_edge_gen_gap,
        deg_avg,
        deg_max,
        deg_le_2_pct,
        alpha_s,
        dim: 1.0 + alpha_s,
        r2_s,
        beta_flux: -slope_f,
        r2_flux,
        phi_aniso_pct,
        shell_s,
        flux_e,
        rim_hop_range,
        shell_gen_exp,
        shell_gen_r2,
    }
}

fn fit_power_law(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let mut lx = Vec::new();
    let mut ly = Vec::new();
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x > 0.0 && y > 1e-12 {
            lx.push(x.ln());
            ly.push(y.ln());
        }
    }
    let m = lx.len();
    if m < 3 {
        return (0.0, 0.0);
    }
    let mx = lx.iter().sum::<f64>() / m as f64;
    let my = ly.iter().sum::<f64>() / m as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..m {
        let dx = lx[i] - mx;
        num += dx * (ly[i] - my);
        den += dx * dx;
    }
    if den < 1e-15 {
        return (0.0, 0.0);
    }
    let slope = num / den;
    let intercept = my - slope * mx;
    let mut ss_tot = 0.0;
    let mut ss_res = 0.0;
    for i in 0..m {
        let pred = intercept + slope * lx[i];
        ss_res += (ly[i] - pred).powi(2);
        ss_tot += (ly[i] - my).powi(2);
    }
    let r2 = if ss_tot > 1e-15 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (slope, r2)
}
