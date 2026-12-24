//! Pure-integer, coordinate-free autonomous 1-graph growth engine (`v0.1.0`).
//!
//! Hard invariants:
//! - ZERO spatial coordinates `(x, y, z)` anywhere in the engine.
//! - ZERO floating-point arithmetic (`f32`/`f64`) anywhere in `src/core/`.
//! - ZERO global shell orchestrators or global frontier size counters.
//!
//! Each vertex carries only strictly local small-integer state:
//! - `ph ∈ {0, 1, 2}`: 2-bit cyclic causal phase (`mod 3`)
//! - `rank`: local split-cascade rank (`0..=max_rank`)
//! - `age: u8`: local maturity counter
//! - `split_cnt: u8`: local edge-split counter on the current frontier
//! - `parent` / `child`: local causal extrusion links
//!
//! The causal phase rule enforces `|gen(u) - gen(v)| <= 1` on EVERY edge forever,
//! making the 2-bit cyclic phase `mod 3` unambiguous without storing a global layer number.

use serde::{Deserialize, Serialize};

use crate::core::rng::Rng;

/// Sentinel value for absent vertex references (`parent`, `child`).
pub const NONE: usize = usize::MAX;

/// Pure-index local topology rewrite emitted by `split_edge` / `merge_edge` (zero coordinates).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopoEvent {
    /// Edge `(u, v)` was split by inserting new vertex `w` (`w == new_len - 1`).
    Split { u: usize, v: usize, w: usize },
    /// Edge `(keep_old, drop)` was collapsed: `drop` was removed via `swap_remove`
    /// (moving `moved_last` into `drop` if `drop != moved_last`), leaving the merged vertex at `keep_new`.
    Merge {
        keep_old: usize,
        drop: usize,
        keep_new: usize,
        moved_last: usize,
    },
}

/// Minimal chord-free starting seed (always `7` vertices: `6` frontier + `1` solid center).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedShape {
    /// Minimal 2-sphere octahedron `O_6` around 1 solid center (default).
    #[default]
    Ball3d,
    /// Minimal 1-circle hexagon `C_6` around 1 solid center (grows a flat 2D disk).
    Disk2d,
}

/// Local pure-integer rule parameters for autonomous 1-graph growth.
///
/// Notice there is NO "target dimension" knob: the emergent Hausdorff dimension `D`
/// and inverse-power flux law arise solely from the seed topology, local split cascade
/// `max_rank`, and local topological smoothing (`edge_flips`, `spread_passes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphConfig {
    /// Starting 7-vertex seed topology (`ball3d` = octahedron, `disk2d` = hexagon).
    #[serde(default)]
    pub seed_shape: SeedShape,
    /// Local split-cascade depth (`Some(0)` -> 1D tube, `Some(1)` -> 2D disk / linear cone,
    /// `Some(2)` -> flat 3D ball, `Some(3)` -> super-cubic growth,
    /// `None` -> unbounded splits / hyperbolic expansion).
    pub max_rank: Option<u8>,
    /// Maximum splits per frontier layer for a vertex at `rank == max_rank`.
    pub top_splits: u8,
    /// Number of strictly local 1-hop repulsion/diffusion passes for active tokens per tick.
    pub spread_passes: u8,
    /// Enable local `2↔2` diagonal flips to smooth peer degree toward `6`.
    pub edge_flips: bool,
    /// Number of local `2↔2` diagonal flip passes per tick.
    pub flip_passes: u8,
    /// Minimum local maturity ticks before a vertex may extrude a child into `(ph + 1) % 3`.
    pub mature_age: u8,
}

impl GraphConfig {
    /// Canonical flat 3D Euclidean regime (`O_6` + `rank ∈ {0, 1, 2}` -> `D ≈ 3.00`, `Flux ~ 1/r²`).
    pub const fn flat_3d() -> Self {
        Self {
            seed_shape: SeedShape::Ball3d,
            max_rank: Some(2),
            top_splits: 3,
            spread_passes: 4,
            edge_flips: true,
            flip_passes: 4,
            mature_age: 7,
        }
    }

    /// Canonical flat 2D Euclidean disk regime (`C_6` + `rank ∈ {0, 1}` -> `D ≈ 2.00`, `Flux ~ 1/r`).
    pub const fn flat_2d() -> Self {
        Self {
            seed_shape: SeedShape::Disk2d,
            max_rank: Some(1),
            top_splits: 1,
            spread_passes: 4,
            edge_flips: false,
            flip_passes: 0,
            mature_age: 6,
        }
    }

    /// 1D tube regime (`O_6` + `rank = 0`, zero frontier splits -> `S(r) = const`, `D ≈ 1.0`).
    pub const fn tube_1d() -> Self {
        Self {
            seed_shape: SeedShape::Ball3d,
            max_rank: Some(0),
            top_splits: 0,
            spread_passes: 0,
            edge_flips: false,
            flip_passes: 0,
            mature_age: 4,
        }
    }

    /// Unbounded split regime (`O_6` + `max_rank = None` -> exponential / hyperbolic expansion).
    pub const fn hyperbolic() -> Self {
        Self {
            seed_shape: SeedShape::Ball3d,
            max_rank: None,
            top_splits: 1,
            spread_passes: 0,
            edge_flips: true,
            flip_passes: 2,
            mature_age: 6,
        }
    }

    /// Strict parameter validation shared across CLI, tests, and future layers.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(r) = self.max_rank {
            if r > 4 {
                return Err(format!("graph.max_rank must be 0..=4 or null, got {r}"));
            }
        }
        if self.top_splits > 8 {
            return Err(format!("graph.top_splits must be 0..=8, got {}", self.top_splits));
        }
        if self.spread_passes > 12 {
            return Err(format!("graph.spread_passes must be 0..=12, got {}", self.spread_passes));
        }
        if self.flip_passes > 12 {
            return Err(format!("graph.flip_passes must be 0..=12, got {}", self.flip_passes));
        }
        if !(2..=20).contains(&self.mature_age) {
            return Err(format!("graph.mature_age must be 2..=20, got {}", self.mature_age));
        }
        Ok(())
    }
}

/// Pure-integer coordinate-free relational graph.
#[derive(Clone, Debug)]
pub struct Graph {
    /// Undirected adjacency list for every vertex `0..n`.
    pub adj: Vec<Vec<usize>>,
    /// 2-bit cyclic causal phase `ph ∈ {0, 1, 2}` (`mod 3`).
    pub ph: Vec<u8>,
    /// Local split-cascade rank (`0..=max_rank`).
    pub rank: Vec<u8>,
    /// Local maturity counter in ticks.
    pub age: Vec<u8>,
    /// Number of edge splits performed on the current frontier layer.
    pub split_cnt: Vec<u8>,
    /// Causal child in `(ph + 1) % 3`, or `NONE` if still on the active frontier.
    pub child: Vec<usize>,
    /// Causal parent in `(ph + 2) % 3`, or `NONE` for the initial shell.
    pub parent: Vec<usize>,
    /// Read-only diagnostic generation counter (NEVER read by any growth rule;
    /// used strictly to audit the causal invariant `|gen(u) - gen(v)| <= 1`).
    diag_gen: Vec<u16>,
    /// Total autonomous ticks elapsed.
    pub ticks: usize,
    /// Rule configuration driving this graph.
    pub config: GraphConfig,
    /// Deterministic pure-integer PRNG.
    rng: Rng,
}

impl Graph {
    /// Initialize the minimal 7-vertex chord-free seed (`O_6` ball or `C_6` disk)
    /// enclosing `1` solid center vertex (`6`).
    pub fn new(config: GraphConfig, seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let adj = match config.seed_shape {
            SeedShape::Ball3d => vec![
                vec![2, 3, 4, 5, 6],       // 0: pole A
                vec![2, 3, 4, 5, 6],       // 1: pole B
                vec![0, 1, 3, 5, 6],       // 2: equator
                vec![0, 1, 2, 4, 6],       // 3: equator
                vec![0, 1, 3, 5, 6],       // 4: equator
                vec![0, 1, 2, 4, 6],       // 5: equator
                vec![0, 1, 2, 3, 4, 5],    // 6: solid center
            ],
            SeedShape::Disk2d => vec![
                vec![1, 5, 6],             // 0: hex ring
                vec![0, 2, 6],             // 1: hex ring
                vec![1, 3, 6],             // 2: hex ring
                vec![2, 4, 6],             // 3: hex ring
                vec![3, 5, 6],             // 4: hex ring
                vec![4, 0, 6],             // 5: hex ring
                vec![0, 1, 2, 3, 4, 5],    // 6: solid center
            ],
        };
        let seed_n = adj.len();
        let mut ph = vec![0u8; seed_n];
        ph[6] = 2; // Center lies in `prev_ph(0)` relative to the `O_6` shell.

        let mut age = vec![0u8; seed_n];
        for a in &mut age {
            *a = (rng.next_u32() % 3) as u8;
        }

        let mut child = vec![NONE; seed_n];
        child[6] = 0; // Center is already enclosed interior; never extrudes outward.

        let init_rank = config.max_rank.unwrap_or(0);
        let mut rank = vec![init_rank; seed_n];
        rank[6] = 0;

        let mut diag_gen = vec![1u16; seed_n];
        diag_gen[6] = 0;

        Self {
            adj,
            ph,
            rank,
            age,
            split_cnt: vec![0u8; seed_n],
            child,
            parent: vec![NONE; seed_n],
            diag_gen,
            ticks: 0,
            config,
            rng,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.adj.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.adj.is_empty()
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.adj.iter().map(Vec::len).sum::<usize>() / 2
    }

    #[inline]
    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        self.adj[u].contains(&v)
    }

    #[inline]
    fn add_edge(&mut self, u: usize, v: usize) {
        if u == v {
            return;
        }
        if !self.adj[u].contains(&v) {
            self.adj[u].push(v);
        }
        if !self.adj[v].contains(&u) {
            self.adj[v].push(u);
        }
    }

    #[inline]
    fn rem_edge(&mut self, u: usize, v: usize) {
        if let Some(pos) = self.adj[u].iter().position(|&x| x == v) {
            self.adj[u].swap_remove(pos);
        }
        if let Some(pos) = self.adj[v].iter().position(|&x| x == u) {
            self.adj[v].swap_remove(pos);
        }
    }

    #[inline]
    fn prev_ph(p: u8) -> u8 {
        (p + 2) % 3
    }

    #[inline]
    fn next_ph(p: u8) -> u8 {
        (p + 1) % 3
    }

    #[inline]
    fn peer_deg(&self, u: usize) -> usize {
        let pu = self.ph[u];
        self.adj[u].iter().filter(|&&v| self.ph[v] == pu).count()
    }

    fn peer_common(&self, u: usize, v: usize) -> Vec<usize> {
        let pu = self.ph[u];
        self.adj[u]
            .iter()
            .copied()
            .filter(|&x| x != v && self.ph[x] == pu && self.adj[v].contains(&x))
            .collect()
    }

    fn past_common(&self, u: usize, v: usize) -> Vec<usize> {
        let pp = Self::prev_ph(self.ph[u]);
        self.adj[u]
            .iter()
            .copied()
            .filter(|&x| x != v && self.ph[x] == pp && self.adj[v].contains(&x))
            .collect()
    }

    /// Strictly local readiness check: `u` is on the frontier and all peers of its
    /// causal parent have already extruded into `u`'s phase.
    #[inline]
    fn is_locally_ready(&self, u: usize) -> bool {
        if self.child[u] != NONE {
            return false;
        }
        let p = self.parent[u];
        if p == NONE {
            return true;
        }
        let pp = self.ph[p];
        for &q in &self.adj[p] {
            if self.ph[q] == pp && self.child[q] == NONE {
                return false;
            }
        }
        true
    }

    fn push_vertex(
        &mut self,
        ph: u8,
        rank: u8,
        age: u8,
        split_cnt: u8,
        parent: usize,
        diag_gen: u16,
    ) -> usize {
        let id = self.adj.len();
        self.adj.push(Vec::new());
        self.ph.push(ph);
        self.rank.push(rank);
        self.age.push(age);
        self.split_cnt.push(split_cnt);
        self.child.push(NONE);
        self.parent.push(parent);
        self.diag_gen.push(diag_gen);
        id
    }

    /// Advance the graph by ONE autonomous local tick, stopping vertex creation
    /// once `self.len() >= max_nodes`. Returns `true` if topology changed.
    pub fn step(&mut self, max_nodes: usize) -> bool {
        self.ticks += 1;
        let n_start = self.adj.len();
        for i in 0..n_start {
            self.age[i] = self.age[i].saturating_add(1);
        }

        // Random asynchronous update order over active frontier vertices.
        let mut active: Vec<usize> = (0..n_start).filter(|&u| self.child[u] == NONE).collect();
        for k in 0..active.len() {
            let r = k + self.rng.usize_below(active.len() - k);
            active.swap(k, r);
        }

        let mut changed = false;

        // Pass 0: Strictly local 1-hop repulsion / diffusion of active cascade tokens.
        // Conserves the count of every rank > 0 with ZERO global counters.
        if let Some(mr) = self.config.max_rank {
            if mr >= 1 && self.config.spread_passes > 0 {
                for _ in 0..self.config.spread_passes {
                    for &u in &active {
                        if self.child[u] != NONE {
                            continue;
                        }
                        let ru = self.rank[u];
                        // Every active token (`rank >= 1`) diffuses and repels over `rank == 0`.
                        if ru == 0 {
                            continue;
                        }
                        let pu = self.ph[u];
                        let cu = self.adj[u]
                            .iter()
                            .filter(|&&x| self.ph[x] == pu && self.rank[x] >= 1)
                            .count();
                        let mut best_v = NONE;
                        let mut best_c = cu;
                        let mut tie_cnt = 0usize;
                        for &v in &self.adj[u] {
                            if self.ph[v] == pu && self.child[v] == NONE && self.rank[v] == 0 {
                                let cv = self.adj[v]
                                    .iter()
                                    .filter(|&&x| x != u && self.ph[x] == pu && self.rank[x] >= 1)
                                    .count();
                                if cv < best_c {
                                    best_c = cv;
                                    best_v = v;
                                    tie_cnt = 1;
                                } else if cv == best_c && (cu > 0 || cv == 0) {
                                    tie_cnt += 1;
                                    if self.rng.usize_below(tie_cnt) == 0 {
                                        best_v = v;
                                    }
                                }
                            }
                        }
                        if best_v != NONE {
                            self.rank.swap(u, best_v);
                            self.split_cnt.swap(u, best_v);
                        }
                    }
                }
            }
        }

        // Pass 1: Autonomous local 1B edge splits on the frontier.
        for &u in &active {
            if self.adj.len() >= max_nodes {
                break;
            }
            if self.child[u] != NONE || self.age[u] < 2 || !self.is_locally_ready(u) {
                continue;
            }
            let pu = self.ph[u];
            let du = self.peer_deg(u) as i32;
            let mut best_v = NONE;
            let mut best_sc = i32::MIN;
            let mut tie_cnt = 0usize;

            if let Some(mr) = self.config.max_rank {
                let ru = self.rank[u];
                let quota = if ru == 0 {
                    0
                } else if ru == mr {
                    self.config.top_splits
                } else {
                    1
                };
                if self.split_cnt[u] >= quota {
                    continue;
                }
                for &v in &self.adj[u] {
                    if self.ph[v] != pu || self.child[v] != NONE || self.age[v] < 2 {
                        continue;
                    }
                    if self.split_cnt[v] > 0 && !(ru == mr && self.rank[v] == 0) {
                        continue;
                    }
                    if ru < mr && self.rank[v] > ru {
                        continue;
                    }
                    let dv = self.peer_deg(v) as i32;
                    let active_near_v = self.adj[v]
                        .iter()
                        .filter(|&&x| self.ph[x] == pu && self.rank[x] >= 1)
                        .count() as i32;
                    let mut sc = (12 - (du + dv)).max(0) * 4;
                    if ru < mr {
                        if self.rank[v] == 0 {
                            sc += 40;
                        }
                        sc -= active_near_v * 18;
                    } else {
                        if self.rank[v] == 0 {
                            sc += 20;
                        }
                        sc -= active_near_v * 10;
                    }
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                        tie_cnt = 1;
                    } else if sc == best_sc {
                        tie_cnt += 1;
                        if self.rng.usize_below(tie_cnt) == 0 {
                            best_v = v;
                        }
                    }
                }
            } else {
                // Unbounded mode (`max_rank == None`): every frontier vertex may split once.
                if self.split_cnt[u] > 0 {
                    continue;
                }
                for &v in &self.adj[u] {
                    if self.ph[v] == pu
                        && self.split_cnt[v] == 0
                        && self.child[v] == NONE
                        && self.age[v] >= 2
                    {
                        let dv = self.peer_deg(v) as i32;
                        let sc = (12 - (du + dv)).max(0) * 4;
                        if sc > best_sc {
                            best_sc = sc;
                            best_v = v;
                            tie_cnt = 1;
                        } else if sc == best_sc {
                            tie_cnt += 1;
                            if self.rng.usize_below(tie_cnt) == 0 {
                                best_v = v;
                            }
                        }
                    }
                }
            }

            if best_v == NONE {
                continue;
            }
            let v = best_v;
            if !self.is_locally_ready(v) {
                continue;
            }
            let lc = self.peer_common(u, v);
            if lc.len() > 2 || (lc.len() == 2 && self.has_edge(lc[0], lc[1])) {
                continue;
            }
            let mut lc_ok = true;
            for &c in &lc {
                if !self.is_locally_ready(c) || self.peer_deg(c) >= 10 || self.adj[c].len() >= 24 {
                    lc_ok = false;
                    break;
                }
            }
            if !lc_ok {
                continue;
            }

            // Pick at most one past-phase anchor so `|gen(u) - gen(v)| <= 1` holds.
            let pp = Self::prev_ph(pu);
            let mut parents: Vec<usize> = self
                .past_common(u, v)
                .into_iter()
                .filter(|&p| self.adj[p].len() < 24)
                .collect();
            let has_past = self.parent[u] != NONE || self.parent[v] != NONE;
            if parents.is_empty() && has_past {
                if let Some(&pu_n) = self.adj[u]
                    .iter()
                    .find(|&&x| self.ph[x] == pp && self.adj[x].len() < 24)
                {
                    parents.push(pu_n);
                }
                if let Some(&pv_n) = self.adj[v]
                    .iter()
                    .find(|&&x| self.ph[x] == pp && !parents.contains(&x) && self.adj[x].len() < 24)
                {
                    parents.push(pv_n);
                }
                if parents.is_empty() {
                    continue;
                }
            }
            parents.sort_by_key(|&p| self.adj[p].len());
            let par = parents.first().copied().unwrap_or(NONE);

            let nw_age = self.age[u].min(self.age[v]);
            let nw_gen = self.diag_gen[u];
            let (nw_rank, nw_sc) = if let Some(mr) = self.config.max_rank {
                let ru = self.rank[u];
                let next_sc = self.split_cnt[u].saturating_add(1);
                let out = if ru == mr {
                    self.split_cnt[u] = next_sc;
                    (ru - 1, 99u8)
                } else if ru == 1 {
                    if self.rank[v] == 0 {
                        self.rank[u] = 0;
                        self.split_cnt[u] = 99;
                        (1u8, next_sc)
                    } else {
                        self.split_cnt[u] = next_sc;
                        (0u8, 99u8)
                    }
                } else {
                    // Intermediate rank `2 <= ru < mr` (for `mr >= 3`).
                    self.split_cnt[u] = next_sc;
                    (ru - 1, 99u8)
                };
                if self.rank[v] == 0 {
                    self.split_cnt[v] = self.split_cnt[v].saturating_add(1);
                }
                out
            } else {
                self.split_cnt[u] = 1;
                self.split_cnt[v] = 1;
                (0u8, 1u8)
            };

            let nw = self.push_vertex(pu, nw_rank, nw_age, nw_sc, par, nw_gen);
            self.rem_edge(u, v);
            self.add_edge(nw, u);
            self.add_edge(nw, v);
            for &c in &lc {
                self.add_edge(nw, c);
            }
            if par != NONE {
                self.add_edge(nw, par);
            }
            changed = true;
        }

        // Pass 2: Autonomous local `2↔2` diagonal flips (strict variance decrease around `deg = 6`).
        if self.config.edge_flips && self.config.flip_passes > 0 {
            for _ in 0..self.config.flip_passes {
                let mut fdone = 0usize;
                for &u in &active {
                    if self.child[u] != NONE
                        || self.peer_deg(u) < 7
                        || !self.is_locally_ready(u)
                    {
                        continue;
                    }
                    let pu = self.ph[u];
                    let peers: Vec<usize> = self.adj[u]
                        .iter()
                        .copied()
                        .filter(|&v| self.ph[v] == pu)
                        .collect();
                    for v in peers {
                        if !self.has_edge(u, v) || !self.is_locally_ready(v) {
                            continue;
                        }
                        let lc = self.peer_common(u, v);
                        if lc.len() != 2 {
                            continue;
                        }
                        let (a, b) = (lc[0], lc[1]);
                        if !self.is_locally_ready(a) || !self.is_locally_ready(b) {
                            continue;
                        }
                        if self.has_edge(a, b) || self.peer_common(a, b).len() != 2 {
                            continue;
                        }
                        let du = self.peer_deg(u) as i32;
                        let dv = self.peer_deg(v) as i32;
                        let da = self.peer_deg(a) as i32;
                        let db = self.peer_deg(b) as i32;
                        let var_before = (du - 6).pow(2)
                            + (dv - 6).pow(2)
                            + (da - 6).pow(2)
                            + (db - 6).pow(2);
                        let var_after = (du - 7).pow(2)
                            + (dv - 7).pow(2)
                            + (da - 5).pow(2)
                            + (db - 5).pow(2);
                        if du < 5 || dv < 5 || var_after >= var_before {
                            continue;
                        }

                        let pc_uv = self.past_common(u, v);
                        self.rem_edge(u, v);
                        self.add_edge(a, b);
                        if self.past_common(a, b).is_empty() {
                            for p in pc_uv {
                                if self.adj[p].len() < 22 {
                                    let pa_e = self.has_edge(p, a);
                                    let pb_e = self.has_edge(p, b);
                                    if pa_e && !pb_e && self.adj[b].len() < 22 {
                                        self.add_edge(p, b);
                                        break;
                                    } else if pb_e && !pa_e && self.adj[a].len() < 22 {
                                        self.add_edge(p, a);
                                        break;
                                    }
                                }
                            }
                        }

                        fdone += 1;
                        changed = true;
                        break;
                    }
                }
                if fdone == 0 {
                    break;
                }
            }
        }

        // Pass 3: Autonomous local causal extrusion into `(ph + 1) % 3`.
        for &u in &active {
            if self.adj.len() >= max_nodes {
                break;
            }
            if self.age[u] < self.config.mature_age || !self.is_locally_ready(u) {
                continue;
            }
            let pu = self.ph[u];
            let mut peer_ready = true;
            for &v in &self.adj[u] {
                if self.ph[v] == pu && self.child[v] == NONE && self.age[v] < 2 {
                    peer_ready = false;
                    break;
                }
            }
            if !peer_ready {
                continue;
            }

            let nph = Self::next_ph(pu);
            let cu = self.push_vertex(nph, self.rank[u], 0, 0, u, self.diag_gen[u] + 1);
            self.child[u] = cu;
            self.add_edge(u, cu);

            let peers_with_children: Vec<(usize, usize)> = self.adj[u]
                .iter()
                .copied()
                .filter(|&v| self.ph[v] == pu && self.child[v] != NONE)
                .map(|v| (v, self.child[v]))
                .collect();
            for (v, cv) in peers_with_children {
                self.add_edge(cu, cv);
                let du_cv = self.adj[u].len() + self.adj[cv].len();
                let dv_cu = self.adj[v].len() + self.adj[cu].len();
                if du_cv < dv_cu || (du_cv == dv_cu && (self.rng.next_u32() & 1) == 0) {
                    self.add_edge(u, cv);
                } else {
                    self.add_edge(v, cu);
                }
            }
            changed = true;
        }

        changed
    }

    /// Grow autonomously until `self.len() >= target_nodes` or `max_ticks` elapsed.
    pub fn grow_to(&mut self, target_nodes: usize, max_ticks: usize) -> usize {
        let mut steps = 0usize;
        while self.adj.len() < target_nodes && steps < max_ticks {
            self.step(target_nodes);
            steps += 1;
        }
        steps
    }

    /// Read-only access to diagnostic causal generation numbers (NEVER read by growth rules;
    /// exposed solely for external measurement and causal-invariant auditing).
    #[inline]
    pub fn diag_gen(&self) -> &[u16] {
        &self.diag_gen
    }

    /// Audit the causal invariant: maximum generation gap across ANY edge in the graph.
    /// Must always be `<= 1` (proving 2-bit `mod 3` causal phase is unambiguous).
    pub fn max_edge_gen_gap(&self) -> u16 {
        let mut max_gap = 0u16;
        for u in 0..self.adj.len() {
            for &v in &self.adj[u] {
                if v > u {
                    let gap = self.diag_gen[u].abs_diff(self.diag_gen[v]);
                    if gap > max_gap {
                        max_gap = gap;
                    }
                }
            }
        }
        max_gap
    }

    /// Topological outer boundary mask (`true` on childless frontier vertices and their
    /// immediate parents whose peers are still on the frontier).
    pub fn rim_mask(&self) -> Vec<bool> {
        let n = self.adj.len();
        (0..n)
            .map(|u| {
                self.child[u] == NONE
                    || self.adj[u]
                        .iter()
                        .any(|&v| self.child[v] == NONE && self.ph[v] == Self::next_ph(self.ph[u]))
            })
            .collect()
    }

    /// Number of degenerate low-degree vertices (`deg <= 2`).
    pub fn deg_le_2_count(&self) -> usize {
        self.adj.iter().filter(|a| a.len() <= 2).count()
    }

    /// Maximum vertex degree in the graph.
    pub fn max_degree(&self) -> usize {
        self.adj.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Access the graph's deterministic pure-integer PRNG for isotropic local topology updates.
    #[inline]
    pub fn rng_mut(&mut self) -> &mut Rng {
        &mut self.rng
    }

    /// Common neighbors of `u` and `v` (strictly 1-hop local).
    pub fn common_neighbors(&self, u: usize, v: usize) -> Vec<usize> {
        self.adj[u]
            .iter()
            .copied()
            .filter(|&x| x != v && self.adj[v].contains(&x))
            .collect()
    }

    /// Pure-integer local edge split: inserts a new vertex `w` between `(u, v)` and connects `w`
    /// to `(u, v)` plus all shared 1-hop neighbors (increasing local graph hop density).
    /// Zero coordinates, zero floats.
    pub fn split_edge(&mut self, u: usize, v: usize, max_deg: usize) -> Option<TopoEvent> {
        let n = self.adj.len();
        if u == v || u >= n || v >= n || !self.has_edge(u, v) {
            return None;
        }
        let common = self.common_neighbors(u, v);
        if common.len() < 2 {
            return None;
        }
        let attach: Vec<usize> = common
            .into_iter()
            .filter(|&c| self.adj[c].len() < max_deg)
            .take(max_deg.saturating_sub(2))
            .collect();
        if attach.len() < 2 {
            return None;
        }
        let gen_w = self.diag_gen[u].min(self.diag_gen[v]);
        let w = self.push_vertex(self.ph[u], 0, 0, 0, NONE, gen_w);
        // Mark `w` as interior (`child != NONE`) so it is not treated as an outer frontier rim node.
        self.child[w] = u;
        self.rem_edge(u, v);
        self.add_edge(w, u);
        self.add_edge(w, v);
        if self.child[u] == v {
            self.child[u] = w;
        }
        if self.child[v] == u {
            self.child[v] = w;
        }
        if self.parent[u] == v {
            self.parent[u] = w;
        }
        if self.parent[v] == u {
            self.parent[v] = w;
        }
        for c in attach {
            self.add_edge(w, c);
        }
        Some(TopoEvent::Split { u, v, w })
    }

    /// Pure-integer local edge collapse: folds vertex `v` into neighbor `u` when they share
    /// at least 3 common neighbors (preserving local graph connectivity without holes)
    /// and neither vertex is pinned. Compacts indices via `swap_remove(v)`.
    pub fn merge_edge(
        &mut self,
        u: usize,
        v: usize,
        max_deg: usize,
        pinned: Option<&[bool]>,
    ) -> Option<TopoEvent> {
        let n = self.adj.len();
        if u == v || u >= n || v >= n || !self.has_edge(u, v) {
            return None;
        }
        if let Some(pin) = pinned {
            if pin.get(u).copied().unwrap_or(false) || pin.get(v).copied().unwrap_or(false) {
                return None;
            }
        }
        let common = self.common_neighbors(u, v);
        if common.len() < 3 {
            return None;
        }
        // Folding `v` into `u` reduces every shared neighbor's degree by 1: never create `deg <= 2`.
        if common.iter().any(|&c| self.adj[c].len() <= 3) {
            return None;
        }
        // Check resulting degree of `u` (union of `N(u)` and `N(v)` excluding `u`, `v`).
        let extra = self.adj[v]
            .iter()
            .filter(|&&x| x != u && !self.adj[u].contains(&x))
            .count();
        let merged_deg = self.adj[u].len().saturating_sub(1) + extra;
        if merged_deg < 4 || merged_deg > max_deg {
            return None;
        }

        // Rewire all neighbors of `v` onto `u`, updating `parent`/`child` links, then isolate `v`.
        let v_nbrs = self.adj[v].clone();
        for &x in &v_nbrs {
            self.rem_edge(v, x);
            if x != u {
                self.add_edge(u, x);
                if self.parent[x] == v {
                    self.parent[x] = u;
                }
                if self.child[x] == v {
                    self.child[x] = u;
                }
            } else {
                if self.parent[u] == v {
                    self.parent[u] = NONE;
                }
                if self.child[u] == v {
                    self.child[u] = NONE;
                }
            }
        }

        let last = n - 1;
        let keep_new = if u == last { v } else { u };
        if v != last {
            let last_nbrs = self.adj[last].clone();
            for &y in &last_nbrs {
                for slot in &mut self.adj[y] {
                    if *slot == last {
                        *slot = v;
                    }
                }
            }
            for &y in &last_nbrs {
                if self.parent[y] == last {
                    self.parent[y] = v;
                }
                if self.child[y] == last {
                    self.child[y] = v;
                }
            }
        }

        self.adj.swap_remove(v);
        self.ph.swap_remove(v);
        self.rank.swap_remove(v);
        self.age.swap_remove(v);
        self.split_cnt.swap_remove(v);
        self.child.swap_remove(v);
        self.parent.swap_remove(v);
        self.diag_gen.swap_remove(v);

        Some(TopoEvent::Merge {
            keep_old: u,
            drop: v,
            keep_new,
            moved_last: last,
        })
    }
}
