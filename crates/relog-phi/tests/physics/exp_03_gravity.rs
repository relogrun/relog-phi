use relog_phi::core::algebra::{FieldConfig, PhiAlgebra, Q_R, TopoConfig};
use relog_phi::core::space::{GraphConfig, PhiSpace};
use relog_phi::experiments::exp_03_gravity::{self, GravityConfig};

fn base_gravity_cfg(seed: u32) -> GravityConfig {
    GravityConfig {
        seed,
        target_nodes: 20_000,
        max_ticks: 600,
        graph: GraphConfig::closed_s3(),
        field: FieldConfig {
            stiffness_q: 2048,
            skyrme_q: 0,
            keep_bulk_q: 4096,
            ..FieldConfig::default()
        },
        topo: TopoConfig {
            allow_split: true,
            allow_merge: false,
            split_th: 640,
            merge_th: 2,
            split_cap: 48,
            merge_cap: 0,
            max_deg: 40,
            max_nodes: 28_000,
            min_nodes: 0,
            preserve_diff2: false,
        },
        mass_radius: 2,
        mass_amp: 50_000,
        mass_period: 20,
        warmup_ticks: 96,
        probe_ticks: 56,
        probe_amp: 200,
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
            r.center_delay_dt >= 0.60,
            "seed {seed}: expected Shapiro delay >= 0.60 tick at center, got {:+.2}",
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
            r.lensing_bend_dt >= 0.60,
            "seed {seed}: expected wavefront lensing bend >= 0.60, got {:+.2}",
            r.lensing_bend_dt
        );
        assert!(
            r.lensing_bend_norm_dt >= 0.25,
            "seed {seed}: self-normalized lensing bend must also be >= 0.25 (not an amplitude artifact), got {:+.2}",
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
    assert!(dt_ctr_mean >= 1.0, "5-seed mean Shapiro delay too small: {dt_ctr_mean:+.2}");
    assert!(bend_mean >= 1.0, "5-seed mean lensing bend too small: {bend_mean:+.2}");
    assert!(bend_norm_mean >= 0.55, "5-seed mean self-normalized bend too small: {bend_norm_mean:+.2}");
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
    let init_deg_le_2 = goff.active_deg_le_2_count();

    // 4. Living `split + merge` with explicit gentle bulk dissipation (`keep_bulk_q = 4048` in config,
    //    zero hidden overrides) and post-probe cooldown: splits during active mass -> Shapiro delay,
    //    then relaxes calm redundant edges back via `extra <= 1` `Merge` down to the IR resolution
    //    floor `min_nodes = target_nodes` (without an IR floor, zero-gradient calm edges would merge
    //    indefinitely). Also verify `mass_amp = 0` produces zero spurious splits and zero delay.
    let mut sm_cfg = base_gravity_cfg(42);
    sm_cfg.field.keep_bulk_q = 4048;
    sm_cfg.topo.allow_merge = true;
    sm_cfg.topo.merge_th = 10;
    sm_cfg.topo.merge_cap = 6;
    sm_cfg.topo.min_nodes = sm_cfg.target_nodes;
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

    let (gsm, _reg, _ssm, rsm) = exp_03_gravity::run(&sm_cfg);
    println!(
        "[gravity split+merge] nodes={} -> peak {} -> final {} (splits={}, merges={}) center_dt={:+.2} bend={:+.2}",
        rsm.initial_nodes, rsm.peak_nodes, rsm.final_nodes, rsm.splits_total, rsm.merges_total, rsm.center_delay_dt, rsm.lensing_bend_dt
    );
    assert!(rsm.center_delay_dt >= 0.45, "split+merge Shapiro delay too small: {:+.2}", rsm.center_delay_dt);
    assert!(
        rsm.outer_delay_dt <= 0.15 && rsm.outer_delay_dt >= -0.75,
        "split+merge outer ray outside expected closed-S3 rarefaction band: {:+.2}",
        rsm.outer_delay_dt
    );
    assert!(rsm.lensing_bend_dt >= 0.80, "split+merge lensing bend too small: {:+.2}", rsm.lensing_bend_dt);
    assert!(
        rsm.merges_total >= 250 && rsm.merges_total * 2 >= rsm.splits_total,
        "expected substantial cooldown merges (>= 250 and >= 50% of splits), got merges={} splits={}",
        rsm.merges_total,
        rsm.splits_total
    );
    assert!(
        rsm.final_nodes < rsm.peak_nodes && rsm.final_nodes + 250 < rsm.initial_nodes + rsm.splits_total,
        "expected cooldown relaxation below peak and cumulative splits: final={} peak={} init={} splits={}",
        rsm.final_nodes,
        rsm.peak_nodes,
        rsm.initial_nodes,
        rsm.splits_total
    );
    assert!(
        gsm.active_deg_le_2_count() <= init_deg_le_2,
        "merges must not create any new deg<=2 vertices: final={} vs initial={}",
        gsm.active_deg_le_2_count(),
        init_deg_le_2
    );
    let bd_err = gsm.verify_closed_s3_boundary();
    assert_eq!(
        bd_err, 0,
        "closed S³ simplicial boundary ∂T must stay strictly 0 after hundreds of splits + merges (got {bd_err})"
    );
    // Verify active fabric remains a single connected component after hundreds of splits + merges.
    let adj_sm = gsm.build_adj();
    let mut visited = vec![false; adj_sm.len()];
    let mut q = std::collections::VecDeque::new();
    let start = gsm.fabric.marks.iter().find(|m| m.active && matches!(m.kind, relog_dc::MarkKind::Trace)).unwrap().id;
    visited[start] = true;
    q.push_back(start);
    let mut seen = 0usize;
    while let Some(u) = q.pop_front() {
        seen += 1;
        for &nb in &adj_sm[u] {
            if !visited[nb] {
                visited[nb] = true;
                q.push_back(nb);
            }
        }
    }
    assert_eq!(seen, gsm.active_trace_count(), "split+merge fabric disconnected: {seen}/{}", gsm.active_trace_count());
}

#[test]
fn pure_metric_erasure_proves_delay_is_pure_topology() {
    use std::collections::BTreeMap;

    // Warm up `s_on` so `Split` refines the fabric around `q2`, then COMPLETELY ERASE
    // the entire field (`q = [Q_R,0,0,0], prev = state`) on BOTH `s_off` and `s_on` and disable
    // topology feedback before sending the `q1` probe. Any remaining delay is 100% pure
    // fabric topology (zero `q1-q2` nonlinear field coupling).
    let cfg = base_gravity_cfg(42);
    let mut s_off = PhiSpace::new(cfg.graph, cfg.seed);
    s_off.grow_to(cfg.target_nodes, cfg.max_ticks);
    let (reg, setup_on) = exp_03_gravity::prepare(&mut s_off, &cfg);
    let alg = PhiAlgebra::from_config(cfg.field);
    let setup_off = setup_on.clone();
    let mut s_on = s_off.clone();
    let mut splits = 0usize;
    for t in 0..cfg.warmup_ticks {
        exp_03_gravity::drive_mass_core(&mut s_on, &setup_on, &cfg, t);
        let (sp, _) = s_on.step_coupled(reg, &alg, &cfg.topo, Some(&setup_on.protected));
        splits += sp;
    }

    let adj_on = s_on.build_adj();
    let d_from_ctr = relog_phi::experiments::exp_01_metric::bfs_dist(&adj_on, setup_on.center);
    let mut new_dist_sum = 0usize;
    let mut all_dist_sum = 0usize;
    let mut total_all = 0usize;
    let mut total_new = 0usize;
    for m in &s_on.fabric.marks {
        if !m.active || !matches!(m.kind, relog_dc::MarkKind::Trace) {
            continue;
        }
        if d_from_ctr[m.id] < usize::MAX {
            all_dist_sum += d_from_ctr[m.id];
            total_all += 1;
        }
        if m.id > reg {
            new_dist_sum += d_from_ctr[m.id];
            total_new += 1;
        }
    }
    let mean_new = new_dist_sum as f64 / (total_new.max(1) as f64);
    let mean_all = all_dist_sum as f64 / (total_all.max(1) as f64);
    assert!(
        mean_new < mean_all * 0.60,
        "refinement not localized around core: mean_new={mean_new:.2} vs mean_all={mean_all:.2}"
    );

    // Erase the entire field on BOTH `s_off` and `s_on` (`q = [Q_R,0,0,0], prev = state`).
    for m in &mut s_off.fabric.marks {
        m.state.q = [Q_R, 0, 0, 0];
        m.prev.q = [Q_R, 0, 0, 0];
    }
    for m in &mut s_on.fabric.marks {
        m.state.q = [Q_R, 0, 0, 0];
        m.prev.q = [Q_R, 0, 0, 0];
    }

    let s_len = setup_off.screen_nodes.len();
    let mut tr0 = vec![vec![0i32; cfg.probe_ticks]; s_len];
    let mut tr1 = vec![vec![0i32; cfg.probe_ticks]; s_len];
    let mut pk0 = vec![0i32; s_len];
    let mut pk1 = vec![0i32; s_len];
    for pt in 0..cfg.probe_ticks {
        exp_03_gravity::drive_probe_pulse(&mut s_off, &setup_off, &cfg, pt);
        exp_03_gravity::drive_probe_pulse(&mut s_on, &setup_on, &cfg, pt);
        s_off.fabric.step_regime(reg, &alg);
        s_on.fabric.step_regime(reg, &alg);
        for i in 0..s_len {
            let a0 = s_off.fabric.marks[setup_off.screen_nodes[i]].state.q[1];
            let a1 = s_on.fabric.marks[setup_on.screen_nodes[i]].state.q[1];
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
    assert!(ctr_ref >= 0.55, "pure-topology delay vanished after erasing q2: {ctr_ref:+.2}");
    assert!(ctr_nrm >= 0.25, "pure-topology norm25 delay vanished after erasing q2: {ctr_nrm:+.2}");
    assert!(ctr_50 >= 0.25, "pure-topology norm50 delay vanished after erasing q2: {ctr_50:+.2}");
    assert!(out_ref.abs() < 0.25, "outer ray should stay calm after erasing q2: {out_ref:+.2}");
    assert!(ctr_ref - out_ref >= 0.55, "pure-topology lensing bend too small");
    assert!(ctr_nrm - out_nrm >= 0.40, "pure-topology norm25 lensing bend too small");
    assert!(ctr_50 - out_50 >= 0.25, "pure-topology norm50 lensing bend too small");
}
