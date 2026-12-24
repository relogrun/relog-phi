use relog_phi::core::field::{FieldConfig, TopoConfig};
use relog_phi::core::graph::GraphConfig;
use relog_phi::experiments::exp_03_gravity::{self, GravityConfig};

fn base_gravity_cfg(seed: u32) -> GravityConfig {
    GravityConfig {
        seed,
        target_nodes: 20_000,
        max_ticks: 600,
        graph: GraphConfig::flat_3d(),
        field: FieldConfig {
            stiffness_q: 2048,
            keep_bulk_q: 4096,
            keep_rim_q: 3200,
        },
        topo: TopoConfig {
            allow_split: true,
            allow_merge: false,
            split_th: 640,
            merge_th: 2,
            split_cap: 48,
            merge_cap: 0,
            max_deg: 26,
            max_nodes: 28_000,
        },
        mass_radius: 2,
        mass_amp: 50_000,
        mass_period: 20,
        warmup_ticks: 96,
        probe_ticks: 56,
        probe_amp: 350,
        source_dist: 5,
        screen_dist: 5,
        cool_ticks: 0,
    }
}

#[test]
fn shapiro_delay_and_wavefront_lensing_across_5_seeds() {
    let seeds = [7u32, 42, 137, 2026, 9999];
    let mut dt_ctr_sum = 0.0;
    let mut dt_out_sum = 0.0;
    let mut bend_sum = 0.0;
    let mut bend_norm_sum = 0.0;

    for &seed in &seeds {
        let cfg = base_gravity_cfg(seed);
        let (_g, _f, _setup, r) = exp_03_gravity::run(&cfg);
        println!(
            "[gravity seed={seed:>4}] nodes={}->{} splits={} center_dt={:+.2} (norm {:+.2}) outer_dt={:+.2} bend={:+.2} (norm {:+.2}) bins={}",
            r.initial_nodes,
            r.final_nodes,
            r.splits_total,
            r.center_delay_dt,
            r.center_delay_norm_dt,
            r.outer_delay_dt,
            r.lensing_bend_dt,
            r.lensing_bend_norm_dt,
            r.impact_bins.len()
        );
        assert!(
            r.splits_total >= 400 && r.splits_total < 4_000,
            "seed {seed}: expected self-saturating local splits (400..4000), got {}",
            r.splits_total
        );
        assert!(
            r.impact_bins.len() >= 4,
            "seed {seed}: too few impact bins: {}",
            r.impact_bins.len()
        );
        assert!(
            r.center_delay_dt >= 0.9,
            "seed {seed}: expected Shapiro delay >= 0.9 tick at center, got {:+.2}",
            r.center_delay_dt
        );
        assert!(
            r.outer_delay_dt.abs() < 0.5,
            "seed {seed}: expected calm outer graph (|outer_dt| < 0.5), got {:+.2}",
            r.outer_delay_dt
        );
        // Verify genuine radial taper across impact parameter (not just an isolated b=0 spike)
        // and causal lower bound (`source_dist + screen_dist = 10` hops => arrival >= 10 ticks).
        let mid_bin = r.impact_bins[r.impact_bins.len() / 2];
        assert!(
            r.center_delay_dt > mid_bin.delta_t && mid_bin.delta_t > r.outer_delay_dt,
            "seed {seed}: expected radial taper center ({:+.2}) > mid ({:+.2}) > outer ({:+.2})",
            r.center_delay_dt,
            mid_bin.delta_t,
            r.outer_delay_dt
        );
        for bin in &r.impact_bins {
            assert!(
                bin.t_off >= 10.0 && bin.t_on >= 10.0,
                "seed {seed}: causal bound violated at b={}: t_off={:.2}, t_on={:.2}",
                bin.impact_b,
                bin.t_off,
                bin.t_on
            );
        }
        assert!(
            r.impact_bins.first().unwrap().amp_ratio >= 0.70,
            "seed {seed}: central ray attenuated too strongly (not transparent): amp_ratio={:.3}",
            r.impact_bins.first().unwrap().amp_ratio
        );
        assert!(
            r.lensing_bend_dt >= 0.8,
            "seed {seed}: expected wavefront lensing bend >= 0.8, got {:+.2}",
            r.lensing_bend_dt
        );
        assert!(
            r.lensing_bend_norm_dt >= 0.5,
            "seed {seed}: self-normalized lensing bend must also be >= 0.5 (not an amplitude artifact), got {:+.2}",
            r.lensing_bend_norm_dt
        );
        dt_ctr_sum += r.center_delay_dt;
        dt_out_sum += r.outer_delay_dt;
        bend_sum += r.lensing_bend_dt;
        bend_norm_sum += r.lensing_bend_norm_dt;
    }

    let n = seeds.len() as f64;
    let dt_ctr_mean = dt_ctr_sum / n;
    let dt_out_mean = dt_out_sum / n;
    let bend_mean = bend_sum / n;
    let bend_norm_mean = bend_norm_sum / n;
    println!(
        "[gravity 5-seed mean @ 20k] center_dt = {:+.2} ticks, outer_dt = {:+.2} ticks, bend = {:+.2} (norm {:+.2}) ticks",
        dt_ctr_mean, dt_out_mean, bend_mean, bend_norm_mean
    );
    assert!(dt_ctr_mean >= 1.3, "5-seed mean Shapiro delay too small: {dt_ctr_mean:+.2}");
    assert!(bend_mean >= 1.1, "5-seed mean lensing bend too small: {bend_mean:+.2}");
    assert!(bend_norm_mean >= 1.1, "5-seed mean self-normalized bend too small: {bend_norm_mean:+.2}");
}

#[test]
fn gravity_controls_zero_mass_mass_scaling_and_split_merge_relaxation() {
    // 1. Zero-mass control (`mass_amp = 0` with `allow_split = true`):
    //    Weak linear probe wave alone must cause strictly 0 splits and 0.00 delay.
    let mut zero_cfg = base_gravity_cfg(42);
    zero_cfg.mass_amp = 0;
    let (_g0, _f0, _s0, r0) = exp_03_gravity::run(&zero_cfg);
    println!(
        "[gravity control: mass=0] splits={} center_dt={:+.2} bend={:+.2}",
        r0.splits_total, r0.center_delay_dt, r0.lensing_bend_dt
    );
    assert_eq!(r0.splits_total, 0, "probe wave alone must not self-split below split_th");
    assert!(r0.center_delay_dt.abs() < 1e-6);
    assert!(r0.lensing_bend_dt.abs() < 1e-6);

    // 2. Mass scaling (`mass_amp = 0 -> 36000 -> 46000 -> 54000`):
    //    Stronger localized energy core must monotonically increase splits, Shapiro delay, and lensing bend.
    let mut delays = Vec::new();
    for &amp in &[0i32, 36_000, 46_000, 54_000] {
        let mut c = base_gravity_cfg(42);
        c.mass_amp = amp;
        let (_, _, _, r) = exp_03_gravity::run(&c);
        println!(
            "[gravity mass scaling amp={amp:>5}] splits={:<4} center_dt={:+.2} outer_dt={:+.2} bend={:+.2}",
            r.splits_total, r.center_delay_dt, r.outer_delay_dt, r.lensing_bend_dt
        );
        delays.push((amp, r.splits_total, r.center_delay_dt, r.lensing_bend_dt));
    }
    assert!(
        delays[1].1 < delays[2].1 && delays[2].1 < delays[3].1,
        "local splits must grow monotonically with mass amplitude: {delays:?}"
    );
    assert!(
        delays[2].2 > delays[1].2 && delays[3].2 > delays[2].2,
        "Shapiro delay must grow monotonically with mass amplitude: {delays:?}"
    );
    assert!(
        delays[3].3 > delays[1].3,
        "wavefront lensing bend must grow with mass amplitude: {delays:?}"
    );

    // 3. Frozen-graph control (`feedback = OFF`): strictly 0.00 delay across all bins.
    let mut off_cfg = base_gravity_cfg(42);
    off_cfg.topo.allow_split = false;
    off_cfg.topo.allow_merge = false;
    let (goff, _, _, roff) = exp_03_gravity::run(&off_cfg);
    assert_eq!(roff.splits_total, 0);
    assert!(roff.center_delay_dt.abs() < 1e-6);
    assert!(roff.lensing_bend_dt.abs() < 1e-6);
    let init_deg_le_2 = goff.deg_le_2_count();

    // 4. Living `split + merge` with explicit gentle bulk dissipation (`keep_bulk_q = 4048` in config,
    //    zero hidden overrides) and post-probe cooldown: splits during active mass -> Shapiro delay,
    //    then relaxes calm redundant edges back via dimension-independent `extra <= 1` `merge_edge`
    //    (`final + 100 < peak`, zero new deg<=2). Also verify zero-mass background stays intact.
    let mut sm_cfg = base_gravity_cfg(42);
    sm_cfg.field.keep_bulk_q = 4048;
    sm_cfg.topo.allow_merge = true;
    sm_cfg.topo.merge_th = 10;
    sm_cfg.topo.merge_cap = 64;
    sm_cfg.cool_ticks = 260;

    let mut sm_calm_cfg = sm_cfg.clone();
    sm_calm_cfg.mass_amp = 0;
    let (_, _, _, rsm_calm) = exp_03_gravity::run(&sm_calm_cfg);
    println!(
        "[gravity split+merge calm control] nodes={} -> {} (merges={}) center_dt={:+.2} outer_dt={:+.2}",
        rsm_calm.initial_nodes, rsm_calm.final_nodes, rsm_calm.merges_total, rsm_calm.center_delay_dt, rsm_calm.outer_delay_dt
    );
    assert_eq!(rsm_calm.splits_total, 0);
    assert!(
        rsm_calm.merges_total <= 20,
        "calm merge rule eroded zero-mass background: merges={}",
        rsm_calm.merges_total
    );
    assert!(rsm_calm.center_delay_dt.abs() < 0.05);
    assert!(rsm_calm.outer_delay_dt.abs() < 0.05);

    let (gsm, fsm, _ssm, rsm) = exp_03_gravity::run(&sm_cfg);
    println!(
        "[gravity split+merge] nodes={} -> peak {} -> final {} (splits={}, merges={}) center_dt={:+.2} bend={:+.2}",
        rsm.initial_nodes, rsm.peak_nodes, rsm.final_nodes, rsm.splits_total, rsm.merges_total, rsm.center_delay_dt, rsm.lensing_bend_dt
    );
    assert!(rsm.center_delay_dt >= 0.7, "split+merge Shapiro delay too small: {:+.2}", rsm.center_delay_dt);
    assert!(rsm.outer_delay_dt.abs() < 0.25, "split+merge corrupted calm outer graph: {:+.2}", rsm.outer_delay_dt);
    assert!(rsm.lensing_bend_dt >= 0.65, "split+merge lensing bend too small: {:+.2}", rsm.lensing_bend_dt);
    assert!(rsm.merges_total >= 350, "expected cooldown merges >= 350 (keep_bulk_q=4048), got {}", rsm.merges_total);
    assert!(
        rsm.final_nodes + 100 < rsm.peak_nodes,
        "expected substantial cooldown relaxation: final={} vs peak={}",
        rsm.final_nodes,
        rsm.peak_nodes
    );
    assert_eq!(gsm.len(), fsm.len());
    assert!(
        gsm.deg_le_2_count() <= init_deg_le_2,
        "merges must not create any new deg<=2 vertices: final={} vs initial={}",
        gsm.deg_le_2_count(),
        init_deg_le_2
    );
    // Verify graph remains a single connected component after hundreds of splits + merges.
    let mut visited = vec![false; gsm.len()];
    let mut q = std::collections::VecDeque::new();
    visited[0] = true;
    q.push_back(0usize);
    let mut seen = 0usize;
    while let Some(u) = q.pop_front() {
        seen += 1;
        for &nb in &gsm.adj[u] {
            if !visited[nb] {
                visited[nb] = true;
                q.push_back(nb);
            }
        }
    }
    assert_eq!(seen, gsm.len(), "split+merge graph disconnected: {seen}/{}", gsm.len());
}

#[test]
fn pure_metric_erasure_proves_delay_is_pure_topology() {
    use relog_phi::core::field::Field;
    use relog_phi::core::graph::Graph;
    use std::collections::BTreeMap;

    // Warm up `g_on` so `split_edge` refines the graph around `q2`, then COMPLETELY ERASE
    // the entire field (`q = [Q_R,0,0,0], v = 0`) on BOTH `g_off` and `g_on` and disable
    // topology feedback before sending the `q1` probe. Any remaining delay is 100% pure
    // graph topology (zero `q1-q2` nonlinear field coupling).
    let cfg = base_gravity_cfg(42);
    let mut g_off = Graph::new(cfg.graph, cfg.seed);
    g_off.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (mut f_on, mut setup_on) = exp_03_gravity::prepare(&g_off, &cfg);
    let setup_off = setup_on.clone();
    let mut g_on = g_off.clone();
    let mut splits = 0usize;
    for t in 0..cfg.warmup_ticks {
        exp_03_gravity::drive_mass_core(&mut f_on, &setup_on, &cfg, t);
        let evs = f_on.step_coupled(&mut g_on, &cfg.topo, Some(&setup_on.pinned));
        splits += evs.len();
        exp_03_gravity::apply_setup_events(&mut setup_on, &evs);
    }

    // Verify directly on the graph that refinement stays localized around `center`
    // (remember `g_on` itself stretched radial hops near `center`!) and never leaks to the outer rim.
    let d_from_ctr = relog_phi::experiments::exp_01_metric::bfs_dist(&g_on.adj, setup_on.center);
    let mut new_dist_sum = 0usize;
    let mut all_dist_sum = 0usize;
    let mut on_sponge = 0usize;
    for u in 0..g_on.len() {
        if d_from_ctr[u] < usize::MAX {
            all_dist_sum += d_from_ctr[u];
        }
    }
    for w in cfg.target_nodes..g_on.len() {
        new_dist_sum += d_from_ctr[w];
        if f_on.sponge[w] {
            on_sponge += 1;
        }
    }
    let total_new = g_on.len() - cfg.target_nodes;
    let mean_new = new_dist_sum as f64 / (total_new.max(1) as f64);
    let mean_all = all_dist_sum as f64 / (g_on.len().max(1) as f64);
    assert_eq!(on_sponge, 0, "splits must never leak into the outer absorbing rim");
    assert!(
        mean_new < mean_all * 0.60,
        "refinement not localized around core: mean_new={mean_new:.2} vs mean_all={mean_all:.2}"
    );

    let (f_tmp_off, _) = exp_03_gravity::prepare(&g_off, &cfg);
    let mut clean_off = Field::new(&g_off, cfg.field);
    let mut clean_on = Field::new(&g_on, cfg.field);
    clean_off.sponge = f_tmp_off.sponge;
    clean_on.sponge = f_on.sponge.clone();

    let s_len = setup_off.screen_nodes.len();
    let mut tr0 = vec![vec![0i32; cfg.probe_ticks]; s_len];
    let mut tr1 = vec![vec![0i32; cfg.probe_ticks]; s_len];
    let mut pk0 = vec![0i32; s_len];
    let mut pk1 = vec![0i32; s_len];
    for pt in 0..cfg.probe_ticks {
        exp_03_gravity::drive_probe_pulse(&mut clean_off, &setup_off, &cfg, pt);
        exp_03_gravity::drive_probe_pulse(&mut clean_on, &setup_on, &cfg, pt);
        clean_off.step(&g_off);
        clean_on.step(&g_on);
        for i in 0..s_len {
            let a0 = clean_off.amp(setup_off.screen_nodes[i]);
            let a1 = clean_on.amp(setup_on.screen_nodes[i]);
            tr0[i][pt] = a0;
            tr1[i][pt] = a1;
            if a0 > pk0[i] { pk0[i] = a0; }
            if a1 > pk1[i] { pk1[i] = a1; }
        }
    }
    let cross = |tr: &[i32], thr: f64| -> f64 {
        for pt in 1..tr.len() {
            let c = tr[pt] as f64;
            if c >= thr {
                let p = tr[pt - 1] as f64;
                return pt as f64 + if c > p { (thr - p) / (c - p) } else { 0.0 };
            }
        }
        0.0
    };
    let mut bins: BTreeMap<i32, (f64, f64, f64, usize)> = BTreeMap::new();
    for i in 0..s_len {
        let p0 = pk0[i] as f64;
        let p1 = pk1[i] as f64;
        if p0 < 10.0 || p1 < 10.0 { continue; }
        let t0 = cross(&tr0[i], 0.25 * p0);
        let t1_ref = cross(&tr1[i], 0.25 * p0);
        let t1_nrm = cross(&tr1[i], 0.25 * p1);
        let t0_50 = cross(&tr0[i], 0.50 * p0);
        let t1_50 = cross(&tr1[i], 0.50 * p1);
        if t0 <= 0.0 || t1_ref <= 0.0 || t1_nrm <= 0.0 || t0_50 <= 0.0 || t1_50 <= 0.0 {
            continue;
        }
        let e = bins.entry(setup_on.screen_b[i]).or_insert((0.0, 0.0, 0.0, 0));
        e.0 += t1_ref - t0;
        e.1 += t1_nrm - t0;
        e.2 += t1_50 - t0_50;
        e.3 += 1;
    }
    let valid: Vec<(i32, f64, f64, f64)> = bins
        .into_iter()
        .filter(|&(_, (_, _, _, c))| c >= 5)
        .map(|(b, (sr, sn, s50, c))| (b, sr / c as f64, sn / c as f64, s50 / c as f64))
        .collect();
    let ctr_ref = valid.first().unwrap().1;
    let out_ref = valid.last().unwrap().1;
    let ctr_nrm = valid.first().unwrap().2;
    let out_nrm = valid.last().unwrap().2;
    let ctr_50 = valid.first().unwrap().3;
    let out_50 = valid.last().unwrap().3;
    println!(
        "[audit: q2=0 erasure] splits={splits} ctr={ctr_ref:+.2} (norm25 {ctr_nrm:+.2}, norm50 {ctr_50:+.2}) out={out_ref:+.2} bend={:+.2} (norm25 {:+.2}, norm50 {:+.2})",
        ctr_ref - out_ref,
        ctr_nrm - out_nrm,
        ctr_50 - out_50
    );
    assert!(ctr_ref >= 1.1, "pure-topology delay vanished after erasing q2: {ctr_ref:+.2}");
    assert!(ctr_nrm >= 1.0, "pure-topology norm25 delay vanished after erasing q2: {ctr_nrm:+.2}");
    assert!(ctr_50 >= 1.0, "pure-topology norm50 delay vanished after erasing q2: {ctr_50:+.2}");
    assert!(out_ref.abs() < 0.25, "outer ray should stay calm after erasing q2: {out_ref:+.2}");
    assert!(ctr_ref - out_ref >= 1.0, "pure-topology lensing bend too small");
    assert!(ctr_nrm - out_nrm >= 1.0, "pure-topology norm25 lensing bend too small");
    assert!(ctr_50 - out_50 >= 1.0, "pure-topology norm50 lensing bend too small");
}
