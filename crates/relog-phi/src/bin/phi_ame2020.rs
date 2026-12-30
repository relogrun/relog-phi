//! GPU-accelerated `AME2020` nuclear binding curve (`B = 1..32`) on `relog-phi`.
//!
//! - Physics runs 100% inside `relog_dc::Fabric::step_regime` / bit-exact persistent Metal/CUDA
//!   VRAM sessions (`GpuBatch::step_n_resident`), strictly integer-only and coordinate-free,
//!   with open rest-fabric boundary (`pinned = false`).
//! - Topological baryon charge `B ∈ ℤ` is measured strictly via the coordinate-free 4-ary
//!   simplicial cobordism invariant `PhiSpace::baryon_charge_diff3` (zero probe spheres,
//!   zero `embed_space_3d`).
//! - A parameter-free read-only Landmark MDS layout is used ONLY at `t = 0` to place canonical
//!   FCC attractive-channel `S³` hedgehogs into the calm fabric interior.

use std::time::Instant;

use relog_dc::{DistinctionAlgebra, Fabric, RegimeSpec};
use relog_phi::core::algebra::{
    AXIS_CHARGE_B, AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_V4, FieldConfig, PhiAlgebra, PhiState, Q_R,
    energy_components_fabric, potential_energy_fabric, project_s3, q_mul_s3,
};
use relog_phi::core::gpu::{GpuBatch, gpu_backend_name, gpu_device_name};
use relog_phi::core::space::PhiSpace;

/// Experimental AME2020 binding energy per nucleon `E_B / A` (MeV) for the most stable isobar
/// at baryon number `A = B` (Wang et al., Chinese Physics C 45, 030003, 2021).
fn ame2020_be_per_a_mev(b: usize) -> Option<(&'static str, f64)> {
    match b {
        1 => Some(("1H", 0.000)),
        2 => Some(("2H", 1.112)),
        3 => Some(("3H", 2.827)),
        4 => Some(("4He", 7.074)),
        5 => Some(("5He*", 5.481)),
        6 => Some(("6Li", 5.332)),
        7 => Some(("7Li", 5.606)),
        8 => Some(("8Be", 7.062)),
        12 => Some(("12C", 7.680)),
        16 => Some(("16O", 7.976)),
        20 => Some(("20Ne", 8.032)),
        24 => Some(("24Mg", 8.261)),
        28 => Some(("28Si", 8.448)),
        32 => Some(("32S", 8.493)),
        _ => None,
    }
}

struct Args {
    nodes: usize,
    seeds: Vec<u32>,
    b_list: Vec<usize>,
    ansatz: String,
    k2: i32,
    k4: i32,
    mpi: i32,
    v4: i32,
    spacing: f64,
    rad: f64,
    cool_ticks: usize,
    cool_keep_q: i32,
    ticks: usize,
    keep_q: i32,
    b1_offset: f64,
    b1_probes: usize,
    trace_every: usize,
    control_lattice: usize,
    unfold_s3: usize,
    json_out: Option<std::path::PathBuf>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            nodes: 100_000,
            seeds: vec![42],
            b_list: vec![1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32],
            ansatz: "fcc".to_string(),
            k2: 64,
            k4: 1600,
            mpi: 3,
            v4: 120,
            spacing: 7.6,
            rad: 2.6,
            cool_ticks: 150,
            cool_keep_q: 2400,
            ticks: 1200,
            keep_q: 3800,
            b1_offset: 3.0,
            b1_probes: 8,
            trace_every: 0,
            control_lattice: 0,
            unfold_s3: 0,
            json_out: None,
        }
    }
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let val = |it: &mut std::iter::Skip<std::env::Args>, flag: &str| -> String {
            it.next().unwrap_or_else(|| panic!("missing value for {flag}"))
        };
        match k.as_str() {
            "--nodes" => a.nodes = val(&mut it, "--nodes").parse().unwrap(),
            "--seeds" => {
                a.seeds = val(&mut it, "--seeds")
                    .split(',')
                    .map(|s| s.trim().parse().unwrap())
                    .collect();
            }
            "--b-list" => {
                a.b_list = val(&mut it, "--b-list")
                    .split(',')
                    .map(|s| s.trim().parse().unwrap())
                    .collect();
            }
            "--ansatz" => a.ansatz = val(&mut it, "--ansatz"),
            "--k2" => a.k2 = val(&mut it, "--k2").parse().unwrap(),
            "--k4" => a.k4 = val(&mut it, "--k4").parse().unwrap(),
            "--mpi" => a.mpi = val(&mut it, "--mpi").parse().unwrap(),
            "--v4" => a.v4 = val(&mut it, "--v4").parse().unwrap(),
            "--spacing" => a.spacing = val(&mut it, "--spacing").parse().unwrap(),
            "--rad" => a.rad = val(&mut it, "--rad").parse().unwrap(),
            "--cool-ticks" => a.cool_ticks = val(&mut it, "--cool-ticks").parse().unwrap(),
            "--cool-keep-q" => a.cool_keep_q = val(&mut it, "--cool-keep-q").parse().unwrap(),
            "--ticks" => a.ticks = val(&mut it, "--ticks").parse().unwrap(),
            "--keep-q" => a.keep_q = val(&mut it, "--keep-q").parse().unwrap(),
            "--b1-offset" => a.b1_offset = val(&mut it, "--b1-offset").parse().unwrap(),
            "--b1-probes" => a.b1_probes = val(&mut it, "--b1-probes").parse().unwrap(),
            "--trace-every" => a.trace_every = val(&mut it, "--trace-every").parse().unwrap(),
            "--control-lattice" => {
                a.control_lattice = val(&mut it, "--control-lattice").parse().unwrap()
            }
            "--unfold-s3" => a.unfold_s3 = val(&mut it, "--unfold-s3").parse().unwrap(),
            "--json-out" => a.json_out = Some(std::path::PathBuf::from(val(&mut it, "--json-out"))),
            "--help" | "-h" => {
                eprintln!(
                    "Usage: phi_ame2020 [--nodes 100000] [--seeds 7,42,137] [--b-list 1,2,3,4,6,8,12,16,20,24,28,32] [--k2 128] [--k4 3500] [--mpi 6] [--v4 48] [--spacing 3.2] [--rad 2.2] [--ticks 700] [--keep-q 3600] [--b1-offset 3.5] [--b1-probes 7]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown flag: {other}"),
        }
    }
    a
}

/// Canonical Face-Centered Cubic (FCC) attractive-channel cluster of `b` nucleons.
///
/// Every nearest-neighbor bond on the 4-sublattice FCC lattice (`i + j + k` even) is in the
/// maximally attractive Skyrme channel (`180°` isospin rotation perpendicular to the bond).
/// Anchoring at `(0.25, 0.25, 0.25)` produces exact compact alpha-cluster sub-blocks:
/// `B = 1` single, `B = 2` pair, `B = 3` triangle, `B = 4` regular alpha tetrahedron,
/// `B = 16` 4-alpha cluster, `B = 32` `2×2×2` FCC supercell.
fn fcc_cluster(b: usize, spacing: f64, center_shift: [f64; 3]) -> Vec<([f64; 3], u8)> {
    let mut sites: Vec<(f64, [i32; 3], u8)> = Vec::new();
    let anchor = [0.25f64, 0.25, 0.25];
    for i in -4i32..=4 {
        for j in -4i32..=4 {
            for k in -4i32..=4 {
                if (i + j + k).rem_euclid(2) != 0 {
                    continue;
                }
                let dx = i as f64 - anchor[0];
                let dy = j as f64 - anchor[1];
                let dz = k as f64 - anchor[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let iso = match (i.rem_euclid(2), j.rem_euclid(2), k.rem_euclid(2)) {
                    (0, 0, 0) => 0u8,
                    (0, 1, 1) => 1u8,
                    (1, 0, 1) => 2u8,
                    _ => 3u8,
                };
                sites.push((d2, [i, j, k], iso));
            }
        }
    }
    sites.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let chosen = &sites[..b];
    let scale = spacing / std::f64::consts::SQRT_2;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for &(_, [i, j, k], _) in chosen {
        cx += i as f64 * scale;
        cy += j as f64 * scale;
        cz += k as f64 * scale;
    }
    cx /= b as f64;
    cy /= b as f64;
    cz /= b as f64;
    chosen
        .iter()
        .map(|&(_, [i, j, k], iso)| {
            (
                [
                    i as f64 * scale - cx + center_shift[0],
                    j as f64 * scale - cy + center_shift[1],
                    k as f64 * scale - cz + center_shift[2],
                ],
                iso,
            )
        })
        .collect()
}

fn hedgehog_iso(dx: f64, dy: f64, dz: f64, rad: f64, iso_axis: u8) -> [i32; 4] {
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let cutoff = rad * 2.0;
    if r >= cutoff {
        return [Q_R, 0, 0, 0];
    }
    if r <= 1e-6 {
        return [-Q_R, 0, 0, 0];
    }
    let s = (r / cutoff).clamp(0.0, 1.0);
    let u = 1.0 - s;
    let th = std::f64::consts::PI * u * u * (1.0 + 2.0 * s);
    let q0 = (th.cos() * Q_R as f64).round() as i64;
    let st = th.sin() * Q_R as f64;
    let (mut nx, mut ny, mut nz) = (dx / r, dy / r, dz / r);
    match iso_axis {
        1 => {
            ny = -ny;
            nz = -nz;
        }
        2 => {
            nx = -nx;
            nz = -nz;
        }
        3 => {
            nx = -nx;
            ny = -ny;
        }
        _ => {}
    }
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

#[derive(Clone, Copy, Debug)]
struct RunResult {
    b_init: i64,
    b_final: i64,
    h: i64,
    ke: i64,
    e2: i64,
    e4: i64,
    e_pi: i64,
    e_v4: i64,
    core_nodes: usize,
    elapsed_s: f64,
}

#[derive(Clone, Copy)]
struct Cpx(f64, f64);

impl Cpx {
    #[inline]
    fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1) }
    #[inline]
    fn mul(self, o: Self) -> Self { Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    #[inline]
    fn scale(self, s: f64) -> Self { Self(self.0 * s, self.1 * s) }
    #[inline]
    fn powi(self, mut n: usize) -> Self {
        let mut r = Self(1.0, 0.0);
        let mut b = self;
        while n > 0 {
            if n & 1 == 1 {
                r = r.mul(b);
            }
            b = b.mul(b);
            n >>= 1;
        }
        r
    }
    #[inline]
    fn norm2(self) -> f64 { self.0 * self.0 + self.1 * self.1 }
}

/// Evaluate exact degree-`n` Houghton–Manton–Sutcliffe rational map `R_n(z) = P(z)/Q(z)`
/// mapping `S² -> S²` (`dir = (dx, dy, dz)/r`).
fn eval_ratmap_n(dir: [f64; 3], n: usize) -> [f64; 3] {
    let [x, y, z] = dir;
    if n == 1 {
        return dir;
    }
    // Near the south pole `z -> -1`, invert `w = 1/z_s = (x - i y) / (1 - z)` to avoid overflow,
    // or clamp `1 + z` cleanly to `1e-9` and use homogeneous `(P, Q)`.
    let (u, v) = if 1.0 + z > 1e-6 {
        let d = 1.0 + z;
        (x / d, y / d)
    } else {
        // Large |z_s| limit: map `z_s -> R(∞)` cleanly via `1e6` radius.
        let rxy = (x * x + y * y).sqrt().max(1e-12);
        (x / rxy * 1e4, y / rxy * 1e4)
    };
    let w = Cpx(u, v);
    let (p, q) = match n {
        2 => (w.powi(2), Cpx(1.0, 0.0)),
        3 => {
            // Exact tetrahedral T_d map: (sqrt(3) i z^2 - 1) / (z^3 - sqrt(3) i z).
            let s3i = Cpx(0.0, 3.0f64.sqrt());
            let num = s3i.mul(w.powi(2)).sub(Cpx(1.0, 0.0));
            let den = w.powi(3).sub(s3i.mul(w));
            (num, den)
        }
        4 => {
            // Exact cubic O_h (4He alpha) map: (z^4 + 2 sqrt(3) i z^2 + 1) / (z^4 - 2 sqrt(3) i z^2 + 1).
            let c = Cpx(0.0, 2.0 * 3.0f64.sqrt());
            let w2 = w.powi(2);
            let w4 = w2.powi(2);
            let num = w4.add(c.mul(w2)).add(Cpx(1.0, 0.0));
            let den = w4.sub(c.mul(w2)).add(Cpx(1.0, 0.0));
            (num, den)
        }
        5 => {
            // Exact D_2d map: z(z^4 + b z^2 + a) / (a z^4 - b z^2 + 1).
            let a = 3.07;
            let b = 3.94;
            let w2 = w.powi(2);
            let w4 = w2.powi(2);
            let num = w.mul(w4.add(w2.scale(b)).add(Cpx(a, 0.0)));
            let den = w4.scale(a).sub(w2.scale(b)).add(Cpx(1.0, 0.0));
            (num, den)
        }
        6 => {
            // Exact D_4d map: (z^4 + i a) / (z^2 (i a z^4 + 1)), a = 0.16.
            let ia = Cpx(0.0, 0.16);
            let w2 = w.powi(2);
            let w4 = w2.powi(2);
            let num = w4.add(ia);
            let den = w2.mul(ia.mul(w4).add(Cpx(1.0, 0.0)));
            (num, den)
        }
        7 => {
            // Exact icosahedral I_h map: (z^7 - 7 z^5 - 7 z^2 - 1) / (z^7 + 7 z^5 - 7 z^2 + 1).
            let w2 = w.powi(2);
            let w5 = w.powi(5);
            let w7 = w5.mul(w2);
            let num = w7.sub(w5.scale(7.0)).sub(w2.scale(7.0)).sub(Cpx(1.0, 0.0));
            let den = w7.add(w5.scale(7.0)).sub(w2.scale(7.0)).add(Cpx(1.0, 0.0));
            (num, den)
        }
        _ => {
            // Exact D_{(n-2)d} symmetric map for n >= 8: (z^{n-2} - a) / (z^2 (a z^{n-2} + 1)).
            let a = 0.14;
            let wn2 = w.powi(n - 2);
            let w2 = w.powi(2);
            let num = wn2.sub(Cpx(a, 0.0));
            let den = w2.mul(wn2.scale(a).add(Cpx(1.0, 0.0)));
            (num, den)
        }
    };
    let p2 = p.norm2();
    let q2 = q.norm2();
    let denom = p2 + q2;
    if denom <= 1e-30 {
        return [0.0, 0.0, -1.0];
    }
    // Homogeneous stereographic inverse: `R = p / q` -> `(2 Re(p q*), 2 Im(p q*), |q|^2 - |p|^2) / (|p|^2 + |q|^2)`.
    let re_pq = p.0 * q.0 + p.1 * q.1;
    let im_pq = p.1 * q.0 - p.0 * q.1;
    [2.0 * re_pq / denom, 2.0 * im_pq / denom, (q2 - p2) / denom]
}

/// Canonical Manton–Piette multi-shell decomposition for charge `b`.
fn ratmap_shells(b: usize) -> Vec<usize> {
    match b {
        1..=8 => vec![b],
        12 => vec![4, 8],
        16 => vec![4, 12],
        20 => vec![6, 14],
        24 => vec![4, 8, 12],
        28 => vec![4, 10, 14],
        32 => vec![4, 10, 18],
        _ => {
            if b <= 10 {
                vec![b]
            } else {
                let inner = (b / 3).clamp(4, 8);
                vec![inner, b - inner]
            }
        }
    }
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 2 || xs.len() != ys.len() {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 1e-18 || vy <= 1e-18 {
        0.0
    } else {
        cov / (vx * vy).sqrt()
    }
}

/// Compute exact integer Brouwer charge `B ∈ ℤ` over an explicit tet list via `PhiAlgebra::diff3`.
fn diff3_charge_on_tets(fabric: &Fabric<PhiState>, tets: &[[usize; 4]], alg: &PhiAlgebra) -> i64 {
    const AXES: [relog_dc::AxisId; 1] = [AXIS_CHARGE_B];
    let marks = &fabric.marks;
    let mut total = 0i64;
    for &[a, b, c, d] in tets {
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

/// Diagnostic A/B control on a flat Euclidean 3D Kuhn-triangulated cube `L × L × L` (`deg = 14`,
/// identical `Fabric::with_auto_triples`, `PhiAlgebra`, and `GpuBatch`) to separate graph-geometry
/// effects from `PhiAlgebra::diff2` discretization.
fn run_control_lattice(args: &Args, field: FieldConfig, alg_cool: &PhiAlgebra, alg: &PhiAlgebra) {
    let l = args.control_lattice;
    let t0 = Instant::now();
    let mut fabric: Fabric<PhiState> = Fabric::with_auto_triples();
    let n = l * l * l;
    let idx = |x: usize, y: usize, z: usize| -> usize { (z * l + y) * l + x };
    let half = (l as f64 - 1.0) * 0.5;
    let mut pos = Vec::with_capacity(n);
    let mut d_rim = Vec::with_capacity(n);
    for z in 0..l {
        for y in 0..l {
            for x in 0..l {
                fabric.add_trace(PhiState::rest());
                pos.push([x as f64 - half, y as f64 - half, z as f64 - half]);
                let rim = x.min(l - 1 - x).min(y).min(l - 1 - y).min(z).min(l - 1 - z);
                d_rim.push(rim);
            }
        }
    }
    let mut tets = Vec::with_capacity(6 * (l - 1).pow(3));
    for z in 0..l {
        for y in 0..l {
            for x in 0..l {
                let u = idx(x, y, z);
                if x + 1 < l { fabric.add_hold(vec![u, idx(x + 1, y, z)]); }
                if y + 1 < l { fabric.add_hold(vec![u, idx(x, y + 1, z)]); }
                if z + 1 < l { fabric.add_hold(vec![u, idx(x, y, z + 1)]); }
                if x + 1 < l && y + 1 < l { fabric.add_hold(vec![u, idx(x + 1, y + 1, z)]); }
                if x + 1 < l && z + 1 < l { fabric.add_hold(vec![u, idx(x + 1, y, z + 1)]); }
                if y + 1 < l && z + 1 < l { fabric.add_hold(vec![u, idx(x, y + 1, z + 1)]); }
                if x + 1 < l && y + 1 < l && z + 1 < l {
                    let v000 = u;
                    let v100 = idx(x + 1, y, z);
                    let v010 = idx(x, y + 1, z);
                    let v001 = idx(x, y, z + 1);
                    let v110 = idx(x + 1, y + 1, z);
                    let v101 = idx(x + 1, y, z + 1);
                    let v011 = idx(x, y + 1, z + 1);
                    let v111 = idx(x + 1, y + 1, z + 1);
                    fabric.add_hold(vec![v000, v111]);
                    // 6 coherently oriented Kuhn tetrahedra (matching `+1` diff3 for `+1` hedgehog).
                    tets.push([v000, v100, v111, v110]);
                    tets.push([v000, v100, v101, v111]);
                    tets.push([v000, v010, v110, v111]);
                    tets.push([v000, v010, v111, v011]);
                    tets.push([v000, v001, v111, v101]);
                    tets.push([v000, v001, v011, v111]);
                }
            }
        }
    }
    let mut axes = vec![AXIS_E2, AXIS_E4, AXIS_DAMP];
    if field.pion_m_q != 0 || field.v4_q != 0 {
        axes.push(AXIS_V4);
    }
    let reg = fabric.add_regime(
        RegimeSpec { tag: 79, active_axes: axes, ..Default::default() },
        PhiState::rest(),
    );
    fabric.bind_scope(reg, (0..n).collect());
    let mut batch = GpuBatch::new();
    println!(
        "\n--- Control Flat Kuhn Lattice {l}³: N={n} tris={} tets={} (prep {:.2}s) ---",
        fabric.active_hold_count(3),
        tets.len(),
        t0.elapsed().as_secs_f64(),
    );
    println!(
        "{:>3} {:>5} {:>7} {:>10} {:>7} {:>7} {:>7} {:>7} {:>6} {:>7} {:>8} {:>6}",
        "B", "Nuc", "B_diff3", "H/B", "E4/E2", "KE/H%", "core/B", "bindH%", "bindE2", "bindE4", "AME2020", "t(s)"
    );
    let mut h1 = 1.0f64;
    let mut e2_1 = 1.0f64;
    let mut e4_1 = 1.0f64;
    let mut sim_v = Vec::new();
    let mut exp_v = Vec::new();
    for &b in &args.b_list {
        let tr = Instant::now();
        let shells = ratmap_shells(b);
        let k_shells = shells.len();
        let mut bounds = Vec::with_capacity(k_shells + 1);
        bounds.push(0.0f64);
        let mut r_cur = 0.0f64;
        for &sb in &shells {
            let dr = if k_shells == 1 {
                2.0 * args.rad * (sb as f64).powf(0.46)
            } else {
                1.75 * args.rad * (sb as f64).powf(0.36)
            };
            r_cur += dr;
            bounds.push(r_cur);
        }
        let r_out = r_cur;
        for u in 0..n {
            let [dx, dy, dz] = pos[u];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let q = if r >= r_out {
                [Q_R, 0, 0, 0]
            } else if r <= 1e-6 {
                if k_shells % 2 == 1 { [-Q_R, 0, 0, 0] } else { [Q_R, 0, 0, 0] }
            } else {
                let mut si = k_shells - 1;
                for i in 0..k_shells {
                    if r < bounds[i + 1] { si = i; break; }
                }
                let s = ((r - bounds[si]) / (bounds[si + 1] - bounds[si]).max(1e-6)).clamp(0.0, 1.0);
                let w = 1.0 - s;
                let th = std::f64::consts::PI * ((k_shells - 1 - si) as f64 + w * w * (1.0 + 2.0 * s));
                let nv = eval_ratmap_n([dx / r, dy / r, dz / r], shells[si]);
                let st = th.sin() * Q_R as f64;
                project_s3(
                    [
                        (th.cos() * Q_R as f64).round() as i64,
                        (st * nv[0]).round() as i64,
                        (st * nv[1]).round() as i64,
                        (st * nv[2]).round() as i64,
                    ],
                    [Q_R, 0, 0, 0],
                )
            };
            fabric.marks[u].state = PhiState::with_q(q, false);
            fabric.marks[u].prev = fabric.marks[u].state;
        }
        let b_init = diff3_charge_on_tets(&fabric, &tets, alg);
        batch.invalidate_state();
        if args.cool_ticks > 0 {
            batch.step_n_resident(&mut fabric, reg, alg_cool, args.cool_ticks);
        }
        batch.step_n_resident(&mut fabric, reg, alg, args.ticks);
        let b_final = diff3_charge_on_tets(&fabric, &tets, alg);
        let (ke, e2, e4) = energy_components_fabric(&fabric, field.stiffness_q, field.skyrme_q);
        let (epi, ev4) = potential_energy_fabric(&fabric, field.pion_m_q, field.v4_q);
        let h = ke + e2 + e4 + epi + ev4;
        let core_nodes = fabric.marks.iter().take(n).filter(|m| m.state.q[0] < 0).count();
        if b == 1 {
            h1 = h as f64;
            e2_1 = e2 as f64;
            e4_1 = e4 as f64;
        }
        let bind_h = (1.0 - (h as f64 / b as f64) / h1) * 100.0;
        let bind_e2 = (1.0 - (e2 as f64 / b as f64) / e2_1) * 100.0;
        let bind_e4 = (1.0 - (e4 as f64 / b as f64) / e4_1) * 100.0;
        let (nuc, ame_pct) = ame2020_be_per_a_mev(b)
            .map(|(nm, mev)| (nm, mev / 938.92 * 100.0))
            .unwrap_or(("?", 0.0));
        println!(
            "{:>3} {:>5} {:>+3}->{:<+3} {:>10.0} {:>7.3} {:>6.3}% {:>7.1} {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>7.3}% {:>5.2}s",
            b, nuc, b_init, b_final, h as f64 / b as f64, e4 as f64 / e2.max(1) as f64,
            ke as f64 / h.max(1) as f64 * 100.0, core_nodes as f64 / b as f64,
            bind_h, bind_e2, bind_e4, ame_pct, tr.elapsed().as_secs_f64(),
        );
        if b_final == b as i64 && ame2020_be_per_a_mev(b).is_some() {
            sim_v.push(bind_h);
            exp_v.push(ame_pct);
        }
    }
    println!(
        "[Control Lattice Pearson r(bindH, AME2020)] r = {:+.4} ({} points)",
        pearson_r(&sim_v, &exp_v),
        sim_v.len(),
    );
}

/// Unfold a closed 3-sphere `S³` strictly inside `relog_dc::Fabric::step_regime`
/// (`PhiSpace::new_closed_s3` + `unfold_s3_to`, `ZERO` box/walls/sponge) and run multi-seed
/// `AME2020` `B = 1..32` on Apple Metal / NVIDIA CUDA GPU.
fn run_unfold_s3(args: &Args, field: FieldConfig, alg_cool: &PhiAlgebra, alg: &PhiAlgebra) {
    use relog_phi::core::algebra::det4_i128;

    let mut per_b_bind_h: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
    let mut per_b_bind_e2: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
    let mut per_b_core: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
    let mut seed_json_entries: Vec<String> = Vec::new();

    for &seed in &args.seeds {
        let t0 = Instant::now();
        let mut space = PhiSpace::new_closed_s3(seed);
        let u_ticks = space.unfold_s3_to(args.unfold_s3, 200);
        let n = space.len();
        let n_traces = space.active_trace_count();
        let qs = space.unfold_q().to_vec();

        // Compute mean edge length on `S³` strictly for converting geodesic angle into hop units
        // in the read-only `t = 0` placement chart.
        let mut edge_len_sum = 0.0f64;
        let mut edge_cnt = 0usize;
        for h in &space.fabric.holds {
            if h.active && h.kind == relog_dc::HoldKind::Link && h.members.len() == 2 {
                let (u, v) = (h.members[0], h.members[1]);
                let du = [
                    (qs[u][0] - qs[v][0]) as f64 / Q_R as f64,
                    (qs[u][1] - qs[v][1]) as f64 / Q_R as f64,
                    (qs[u][2] - qs[v][2]) as f64 / Q_R as f64,
                    (qs[u][3] - qs[v][3]) as f64 / Q_R as f64,
                ];
                edge_len_sum +=
                    (du[0] * du[0] + du[1] * du[1] + du[2] * du[2] + du[3] * du[3]).sqrt();
                edge_cnt += 1;
            }
        }
        let r_scale = 1.0 / (edge_len_sum / edge_cnt.max(1) as f64);

        let mut axes = vec![AXIS_E2, AXIS_E4, AXIS_DAMP];
        if field.pion_m_q != 0 || field.v4_q != 0 {
            axes.push(AXIS_V4);
        }
        let reg = space.fabric.add_regime(
            RegimeSpec {
                tag: 79,
                active_axes: axes,
                ..Default::default()
            },
            PhiState::rest(),
        );
        space
            .fabric
            .bind_scope(reg, (0..n).filter(|&u| space.is_trace(u)).collect());
        let mut batch = GpuBatch::new();

        println!(
            "\n--- Closed S³ Seed {seed} (relog-dc step_regime {u_ticks} ticks, ansatz={}): N={n_traces} tris={} tets={} R_univ≈{:.1} (prep {:.2}s) ---",
            args.ansatz,
            space.fabric.active_hold_count(3),
            space.fabric.active_hold_count(4),
            std::f64::consts::PI * r_scale,
            t0.elapsed().as_secs_f64(),
        );

        let build_basis = |center_q: [f64; 4]| -> [[f64; 4]; 3] {
            let mut basis = [[0.0f64; 4]; 3];
            let mut k_b = 0;
            for ax in 0..4 {
                if k_b == 3 {
                    break;
                }
                let mut v = [0.0f64; 4];
                v[ax] = 1.0;
                let d0 = v[0] * center_q[0]
                    + v[1] * center_q[1]
                    + v[2] * center_q[2]
                    + v[3] * center_q[3];
                for c in 0..4 {
                    v[c] -= d0 * center_q[c];
                }
                for prev in basis.iter().take(k_b) {
                    let dp =
                        v[0] * prev[0] + v[1] * prev[1] + v[2] * prev[2] + v[3] * prev[3];
                    for c in 0..4 {
                        v[c] -= dp * prev[c];
                    }
                }
                let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                if norm > 0.1 {
                    for vc in &mut v {
                        *vc /= norm;
                    }
                    basis[k_b] = v;
                    k_b += 1;
                }
            }
            let d_sign = det4_i128(
                [
                    (center_q[0] * 1e4) as i64,
                    (center_q[1] * 1e4) as i64,
                    (center_q[2] * 1e4) as i64,
                    (center_q[3] * 1e4) as i64,
                ],
                [
                    (basis[0][0] * 1e4) as i64,
                    (basis[0][1] * 1e4) as i64,
                    (basis[0][2] * 1e4) as i64,
                    (basis[0][3] * 1e4) as i64,
                ],
                [
                    (basis[1][0] * 1e4) as i64,
                    (basis[1][1] * 1e4) as i64,
                    (basis[1][2] * 1e4) as i64,
                    (basis[1][3] * 1e4) as i64,
                ],
                [
                    (basis[2][0] * 1e4) as i64,
                    (basis[2][1] * 1e4) as i64,
                    (basis[2][2] * 1e4) as i64,
                    (basis[2][3] * 1e4) as i64,
                ],
            );
            if d_sign < 0 {
                for bc in &mut basis[2] {
                    *bc = -*bc;
                }
            }
            basis
        };

        // Tangent-space Euclidean coordinates `(dx, dy, dz)` in hop units around `center_q ∈ S³`.
        let tangent_coords = |u: usize, center_q: [f64; 4], basis: &[[f64; 4]; 3]| -> ([f64; 3], f64) {
            let qu = [
                qs[u][0] as f64 / Q_R as f64,
                qs[u][1] as f64 / Q_R as f64,
                qs[u][2] as f64 / Q_R as f64,
                qs[u][3] as f64 / Q_R as f64,
            ];
            let dot = (qu[0] * center_q[0]
                + qu[1] * center_q[1]
                + qu[2] * center_q[2]
                + qu[3] * center_q[3])
                .clamp(-1.0, 1.0);
            let r = dot.acos() * r_scale;
            let mut t = [0.0f64; 3];
            for ax in 0..3 {
                t[ax] = qu[0] * basis[ax][0]
                    + qu[1] * basis[ax][1]
                    + qu[2] * basis[ax][2]
                    + qu[3] * basis[ax][3];
            }
            let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if tl > 1e-12 {
                ([t[0] / tl * r, t[1] / tl * r, t[2] / tl * r], r)
            } else {
                ([0.0, 0.0, 0.0], r)
            }
        };

        let seed_ratmap_s3 = |space: &mut PhiSpace, b: usize, center_q: [f64; 4]| {
            let basis = build_basis(center_q);
            let shells = ratmap_shells(b);
            let k_shells = shells.len();
            let mut bounds = Vec::with_capacity(k_shells + 1);
            bounds.push(0.0f64);
            let mut r_cur = 0.0f64;
            for &sb in &shells {
                let dr = if k_shells == 1 {
                    2.0 * args.rad * (sb as f64).powf(0.46)
                } else {
                    1.75 * args.rad * (sb as f64).powf(0.36)
                };
                r_cur += dr;
                bounds.push(r_cur);
            }
            let r_out = r_cur;
            for u in 0..n {
                if !space.is_trace(u) {
                    continue;
                }
                let ([tx, ty, tz], r) = tangent_coords(u, center_q, &basis);
                let q = if r >= r_out {
                    [Q_R, 0, 0, 0]
                } else if r <= 1e-6 {
                    if k_shells % 2 == 1 { [-Q_R, 0, 0, 0] } else { [Q_R, 0, 0, 0] }
                } else {
                    let dir = [tx / r, ty / r, tz / r];
                    let mut si = k_shells - 1;
                    for i in 0..k_shells {
                        if r < bounds[i + 1] {
                            si = i;
                            break;
                        }
                    }
                    let s = ((r - bounds[si]) / (bounds[si + 1] - bounds[si]).max(1e-6))
                        .clamp(0.0, 1.0);
                    let w = 1.0 - s;
                    let th = std::f64::consts::PI
                        * ((k_shells - 1 - si) as f64 + w * w * (1.0 + 2.0 * s));
                    let nv = eval_ratmap_n(dir, shells[si]);
                    let st = th.sin() * Q_R as f64;
                    project_s3(
                        [
                            (th.cos() * Q_R as f64).round() as i64,
                            (st * nv[0]).round() as i64,
                            (st * nv[1]).round() as i64,
                            (st * nv[2]).round() as i64,
                        ],
                        [Q_R, 0, 0, 0],
                    )
                };
                space.fabric.marks[u].state = PhiState::with_q(q, false);
                space.fabric.marks[u].prev = space.fabric.marks[u].state;
            }
        };

        let seed_fcc_s3 = |space: &mut PhiSpace, b: usize, center_q: [f64; 4]| {
            let basis = build_basis(center_q);
            let centers = fcc_cluster(b, args.spacing, [0.0, 0.0, 0.0]);
            let cut2 = (args.rad * 2.05).powi(2);
            let max_site_r = centers
                .iter()
                .map(|&(c, _)| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
                .fold(0.0f64, f64::max)
                + args.rad * 2.1;
            for u in 0..n {
                if !space.is_trace(u) {
                    continue;
                }
                let ([tx, ty, tz], r) = tangent_coords(u, center_q, &basis);
                let mut acc = [Q_R, 0, 0, 0];
                if r <= max_site_r {
                    for &(c, iso) in &centers {
                        let dx = tx - c[0];
                        let dy = ty - c[1];
                        let dz = tz - c[2];
                        if dx * dx + dy * dy + dz * dz < cut2 {
                            acc = q_mul_s3(acc, hedgehog_iso(dx, dy, dz, args.rad, iso));
                        }
                    }
                }
                space.fabric.marks[u].state = PhiState::with_q(acc, false);
                space.fabric.marks[u].prev = space.fabric.marks[u].state;
            }
        };

        let run_one = |space: &mut PhiSpace, batch: &mut GpuBatch| -> RunResult {
            let tr = Instant::now();
            let b_init = space.baryon_charge_diff3(alg);
            batch.invalidate_state();
            if args.cool_ticks > 0 {
                batch.step_n_resident(&mut space.fabric, reg, alg_cool, args.cool_ticks);
                if args.trace_every > 0 {
                    let bn = space.baryon_charge_diff3(alg);
                    let (ke, e2, e4) = energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
                    let cn = space.fabric.marks.iter().filter(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace) && m.state.q[0] < 0).count();
                    println!("    [cool t={}] B={bn:+} E2={e2} E4={e4} KE={ke} core={cn}", args.cool_ticks);
                }
            }
            if args.trace_every == 0 {
                batch.step_n_resident(&mut space.fabric, reg, alg, args.ticks);
            } else {
                let mut done = 0usize;
                while done < args.ticks {
                    let ch = args.trace_every.min(args.ticks - done);
                    batch.step_n_resident(&mut space.fabric, reg, alg, ch);
                    done += ch;
                    let bn = space.baryon_charge_diff3(alg);
                    let (ke, e2, e4) = energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
                    let cn = space.fabric.marks.iter().filter(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace) && m.state.q[0] < 0).count();
                    println!("    [t={:>4}] B={bn:+} E2={e2} E4={e4} KE={ke} core={cn}", args.cool_ticks + done);
                }
            }
            let b_final = space.baryon_charge_diff3(alg);
            let (ke, e2, e4) =
                energy_components_fabric(&space.fabric, field.stiffness_q, field.skyrme_q);
            let (e_pi, e_v4) =
                potential_energy_fabric(&space.fabric, field.pion_m_q, field.v4_q);
            let core_nodes = space
                .fabric
                .marks
                .iter()
                .filter(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace) && m.state.q[0] < 0)
                .count();
            RunResult {
                b_init,
                b_final,
                h: ke + e2 + e4 + e_pi + e_v4,
                ke,
                e2,
                e4,
                e_pi,
                e_v4,
                core_nodes,
                elapsed_s: tr.elapsed().as_secs_f64(),
            }
        };

        let probe_poles: [[f64; 4]; 8] = [
            [0.5, 0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5, 0.5],
            [0.5, -0.5, -0.5, 0.5],
        ];
        let n_probes = args.b1_probes.clamp(1, probe_poles.len());
        let mut b1_h = Vec::new();
        let mut b1_e2 = Vec::new();
        let mut b1_e4 = Vec::new();
        let mut b1_r0 = None;
        for (pi, &pole) in probe_poles[..n_probes].iter().enumerate() {
            seed_fcc_s3(&mut space, 1, pole);
            let r = run_one(&mut space, &mut batch);
            println!(
                "  S³ probe[{pi}] pole={pole:?}: B={:+}->{:+} H={} E2={} E4={} E4/E2={:.3} core={} KE/H={:.4}% ({:.2}s)",
                r.b_init,
                r.b_final,
                r.h,
                r.e2,
                r.e4,
                r.e4 as f64 / r.e2.max(1) as f64,
                r.core_nodes,
                r.ke as f64 / r.h.max(1) as f64 * 100.0,
                r.elapsed_s,
            );
            if r.b_final == 1 {
                b1_h.push(r.h as f64);
                b1_e2.push(r.e2 as f64);
                b1_e4.push(r.e4 as f64);
                if b1_r0.is_none() {
                    b1_r0 = Some(r);
                }
            }
        }
        let Some(r0) = b1_r0 else {
            eprintln!("No surviving B=1 probes on seed {seed}");
            continue;
        };
        let mean_h1 = b1_h.iter().sum::<f64>() / b1_h.len() as f64;
        let mean_e2_1 = b1_e2.iter().sum::<f64>() / b1_e2.len() as f64;
        let mean_e4_1 = b1_e4.iter().sum::<f64>() / b1_e4.len() as f64;
        let std_h1 = if b1_h.len() > 1 {
            (b1_h.iter().map(|x| (x - mean_h1).powi(2)).sum::<f64>() / (b1_h.len() - 1) as f64)
                .sqrt()
        } else {
            0.0
        };
        println!(
            "[S³ B=1 ref ({} poles)] mean_H1={mean_h1:.0} (±{:.2}%) | E2={mean_e2_1:.0} E4={mean_e4_1:.0} E4/E2={:.3} core={}",
            b1_h.len(),
            std_h1 / mean_h1.max(1.0) * 100.0,
            mean_e4_1 / mean_e2_1.max(1.0),
            r0.core_nodes,
        );
        println!(
            "{:>3} {:>5} {:>7} {:>10} {:>7} {:>7} {:>7} {:>7} {:>6} {:>7} {:>8} {:>6}",
            "B", "Nuc", "B_diff3", "H/B", "E4/E2", "KE/H%", "core/B", "bindH%", "bindE2", "bindE4", "AME2020", "t(s)"
        );
        let mut sim_v = Vec::new();
        let mut exp_v = Vec::new();
        let mut pts_json = Vec::new();
        for &b in &args.b_list {
            let r = if b == 1 {
                RunResult {
                    b_init: 1,
                    b_final: 1,
                    h: mean_h1.round() as i64,
                    ke: r0.ke,
                    e2: mean_e2_1.round() as i64,
                    e4: mean_e4_1.round() as i64,
                    e_pi: r0.e_pi,
                    e_v4: r0.e_v4,
                    core_nodes: r0.core_nodes,
                    elapsed_s: r0.elapsed_s,
                }
            } else {
                let use_fcc = args.ansatz == "fcc"
                    || (args.ansatz == "hybrid" && b >= 8);
                if use_fcc {
                    seed_fcc_s3(&mut space, b, [0.5, 0.5, 0.5, 0.5]);
                } else {
                    seed_ratmap_s3(&mut space, b, [0.5, 0.5, 0.5, 0.5]);
                }
                run_one(&mut space, &mut batch)
            };
            let bind_h = (1.0 - (r.h as f64 / b as f64) / mean_h1) * 100.0;
            let bind_e2 = (1.0 - (r.e2 as f64 / b as f64) / mean_e2_1) * 100.0;
            let bind_e4 = (1.0 - (r.e4 as f64 / b as f64) / mean_e4_1) * 100.0;
            let (nuc, ame_pct) = ame2020_be_per_a_mev(b)
                .map(|(nm, mev)| (nm, mev / 938.92 * 100.0))
                .unwrap_or(("?", 0.0));
            println!(
                "{:>3} {:>5} {:>+3}->{:<+3} {:>10.0} {:>7.3} {:>6.3}% {:>7.1} {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>7.3}% {:>5.2}s",
                b,
                nuc,
                r.b_init,
                r.b_final,
                r.h as f64 / b as f64,
                r.e4 as f64 / r.e2.max(1) as f64,
                r.ke as f64 / r.h.max(1) as f64 * 100.0,
                r.core_nodes as f64 / b as f64,
                bind_h,
                bind_e2,
                bind_e4,
                ame_pct,
                r.elapsed_s,
            );
            if r.b_final == b as i64 {
                per_b_bind_h.entry(b).or_default().push(bind_h);
                per_b_bind_e2.entry(b).or_default().push(bind_e2);
                per_b_core
                    .entry(b)
                    .or_default()
                    .push(r.core_nodes as f64 / b as f64);
                pts_json.push(format!(
                    "{{\"b\":{b},\"nuc\":\"{nuc}\",\"bind_pct\":{bind_h:.5},\"ame_pct\":{ame_pct:.5},\"core_per_b\":{:.3}}}",
                    r.core_nodes as f64 / b as f64
                ));
                if ame2020_be_per_a_mev(b).is_some() {
                    sim_v.push(bind_h);
                    exp_v.push(ame_pct);
                }
            }
        }
        let seed_r = pearson_r(&sim_v, &exp_v);
        println!(
            "[Closed S³ Seed {seed} Pearson r(bindH, AME2020)] r = {:+.4} ({} points)",
            seed_r,
            sim_v.len(),
        );
        seed_json_entries.push(format!(
            "    {{\"seed\":{seed},\"pearson_r\":{seed_r:.5},\"points\":[{}]}}",
            pts_json.join(",")
        ));
    }

    let mut summary_json = Vec::new();
    let mut sim_m = Vec::new();
    let mut exp_m = Vec::new();
    for &b in &args.b_list {
        let Some(vh) = per_b_bind_h.get(&b) else {
            continue;
        };
        let ve2 = &per_b_bind_e2[&b];
        let vc = &per_b_core[&b];
        let mh = vh.iter().sum::<f64>() / vh.len() as f64;
        let sh = if vh.len() > 1 {
            (vh.iter().map(|x| (x - mh).powi(2)).sum::<f64>() / (vh.len() - 1) as f64).sqrt()
        } else {
            0.0
        };
        let me2 = ve2.iter().sum::<f64>() / ve2.len() as f64;
        let mc = vc.iter().sum::<f64>() / vc.len() as f64;
        let (nuc, ame_pct) = ame2020_be_per_a_mev(b)
            .map(|(nm, mev)| (nm, mev / 938.92 * 100.0))
            .unwrap_or(("?", 0.0));
        if args.seeds.len() > 1 {
            println!(
                "B={b:>2} ({nuc:>4}, n={}): bindH={mh:>+6.2}% ±{sh:.2}% | bindE2={me2:>+6.2}% | core/B={mc:>5.1} | AME2020={ame_pct:>6.3}%",
                vh.len()
            );
        }
        if ame2020_be_per_a_mev(b).is_some() {
            sim_m.push(mh);
            exp_m.push(ame_pct);
        }
        summary_json.push(format!(
            "    {{\"b\":{b},\"nuc\":\"{nuc}\",\"count\":{},\"bind_mean\":{mh:.5},\"bind_std\":{sh:.5},\"ame_pct\":{ame_pct:.5}}}",
            vh.len()
        ));
    }
    let multi_r = pearson_r(&sim_m, &exp_m);
    if args.seeds.len() > 1 {
        println!(
            "[Closed S³ Multi-seed Pearson r(bindH, AME2020)] r = {:+.4} ({} points)",
            multi_r,
            sim_m.len(),
        );
    }

    if let Some(ref path) = args.json_out {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = format!(
            "{{\n  \"chart\": \"07_ame2020\",\n  \"nodes\": {},\n  \"seeds_count\": {},\n  \"ansatz\": \"{}\",\n  \"pearson_r\": {:.5},\n  \"seeds\": [\n{}\n  ],\n  \"summary\": [\n{}\n  ]\n}}\n",
            args.unfold_s3,
            args.seeds.len(),
            args.ansatz,
            multi_r,
            seed_json_entries.join(",\n"),
            summary_json.join(",\n"),
        );
        std::fs::write(path, json).expect("failed to write --json-out");
        println!("[phi_ame2020] wrote {}", path.display());
    }
}

fn main() {
    let mut args = parse_args();
    if args.unfold_s3 == 0 {
        args.unfold_s3 = args.nodes;
    }
    println!(
        "=== phi_ame2020 | GPU={}/{} | N={} seeds={:?} k2={} k4={} mpi={} v4={} spacing={:.2} rad={:.2} ticks={} keep_q={} ===",
        gpu_backend_name().unwrap_or_else(|| "CPU".to_string()),
        gpu_device_name().unwrap_or_else(|| "fallback".to_string()),
        args.unfold_s3,
        args.seeds,
        args.k2,
        args.k4,
        args.mpi,
        args.v4,
        args.spacing,
        args.rad,
        args.ticks,
        args.keep_q,
    );

    let field = FieldConfig {
        stiffness_q: args.k2,
        skyrme_q: args.k4,
        keep_bulk_q: args.keep_q,
        pion_m_q: args.mpi,
        v4_q: args.v4,
    };
    let alg = PhiAlgebra::from_config(field);
    let mut alg_cool = alg;
    alg_cool.keep_bulk_q = args.cool_keep_q;

    if args.control_lattice > 0 {
        run_control_lattice(&args, field, &alg_cool, &alg);
        return;
    }
    run_unfold_s3(&args, field, &alg_cool, &alg);
}
