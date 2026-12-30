//! Chart data exporter (`phi_charts`) for `relog-phi`.
//!
//! Runs the exact multi-seed physics scenarios from `relog-phi` and writes clean JSON
//! measurement tables for external plotting (zero external crates, zero floats in engine).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use relog_phi::core::algebra::FieldConfig;
use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_02_waves::{self, WaveConfig, WaveMode};
use relog_phi::experiments::exp_06_electromagnetism::{self, GaussConfig};
use relog_phi::experiments::exp_12_bell_entanglement::{self, BellEntanglementConfig};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut chart: Option<String> = None;
    let mut seeds: Vec<u32> = Vec::new();
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => {
                i += 1;
                chart = Some(args.get(i).expect("missing value after --chart").clone());
            }
            "--seeds" => {
                i += 1;
                let raw = args.get(i).expect("missing value after --seeds");
                seeds = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<u32>().expect("invalid u32 in --seeds"))
                    .collect();
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).expect("missing value after --out"),
                ));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: phi_charts --chart 02_slits|06_coulomb|12_bell --seeds 7,42,137 [--out path.json]"
                );
                return;
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }

    let chart = chart.expect("missing required --chart <name> (e.g. --chart 02_slits)");
    assert!(
        !seeds.is_empty(),
        "missing required --seeds <csv> (e.g. --seeds 7,42,137,2026,9999)"
    );

    let json = match chart.as_str() {
        "02_slits" => run_02_slits(&seeds),
        "06_coulomb" => run_06_coulomb(&seeds),
        "12_bell" => run_12_bell(&seeds),
        other => panic!("unknown --chart {other} (expected 02_slits|06_coulomb|12_bell)"),
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &json).expect("failed to write JSON output");
        println!("[phi_charts] wrote {}", path.display());
    } else {
        println!("{json}");
    }
}

fn run_02_slits(seeds: &[u32]) -> String {
    let t0 = Instant::now();
    let mut seed_entries = Vec::with_capacity(seeds.len());
    let mut by_dr: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
    let mut max_sum = 0.0;
    let mut min_sum = 0.0;
    let mut vis_sum = 0.0;

    for &seed in seeds {
        let cfg = WaveConfig {
            mode: WaveMode::DoubleSlit,
            seed,
            target_nodes: 30_000,
            max_ticks: 800,
            graph: GraphConfig::closed_s3(),
            field: FieldConfig {
                stiffness_q: 2048,
                skyrme_q: 0,
                keep_bulk_q: 4096,
                ..FieldConfig::default()
            },
            wave_ticks: 240,
            source_period: 24,
            source_amp: 12_000,
            slit_sep: 8,
            slit_half_width: 1,
            screen_dist: 7,
            source_dist: 4,
        };
        let (_g, _f, _setup, r) = exp_02_waves::run(&cfg);
        eprintln!(
            "[phi_charts:02_slits seed={seed:>4}] bins={} max={:.3}x min={:.3}x vis={:.3}",
            r.screen_bins.len(),
            r.max_constructive_ratio,
            r.min_destructive_ratio,
            r.fringe_visibility
        );
        max_sum += r.max_constructive_ratio;
        min_sum += r.min_destructive_ratio;
        vis_sum += r.fringe_visibility;

        let mut bins_json = Vec::with_capacity(r.screen_bins.len());
        for b in &r.screen_bins {
            by_dr.entry(b.delta_r).or_default().push(b.ratio);
            bins_json.push(format!(
                "{{\"delta_r\":{},\"ratio\":{:.5}}}",
                b.delta_r, b.ratio
            ));
        }
        seed_entries.push(format!(
            "    {{\"seed\":{seed},\"max_ratio\":{:.5},\"min_ratio\":{:.5},\"visibility\":{:.5},\"bins\":[{}]}}",
            r.max_constructive_ratio,
            r.min_destructive_ratio,
            r.fringe_visibility,
            bins_json.join(",")
        ));
    }

    let min_cov = ((seeds.len() * 4).div_ceil(5)).max(1);
    let mut mean_entries = Vec::new();
    for (dr, vals) in &by_dr {
        // Keep delta_r bins covered by at least 80% of seeds so edge outliers don't distort mean.
        if vals.len() < min_cov {
            continue;
        }
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let vmin = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let vmax = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let std = var.sqrt();
        mean_entries.push(format!(
            "    {{\"delta_r\":{dr},\"count\":{},\"mean\":{:.5},\"std\":{:.5},\"min\":{:.5},\"max\":{:.5}}}",
            vals.len(),
            mean,
            std,
            vmin,
            vmax
        ));
    }

    let n_s = seeds.len() as f64;
    eprintln!(
        "[phi_charts:02_slits] 5-seed mean: max={:.3}x min={:.3}x vis={:.3} in {:.2}s",
        max_sum / n_s,
        min_sum / n_s,
        vis_sum / n_s,
        t0.elapsed().as_secs_f64()
    );

    format!(
        "{{\n  \"chart\": \"02_slits\",\n  \"target_nodes\": 30000,\n  \"seeds_count\": {},\n  \"mean_max_ratio\": {:.5},\n  \"mean_min_ratio\": {:.5},\n  \"mean_visibility\": {:.5},\n  \"seeds\": [\n{}\n  ],\n  \"mean_bins\": [\n{}\n  ]\n}}\n",
        seeds.len(),
        max_sum / n_s,
        min_sum / n_s,
        vis_sum / n_s,
        seed_entries.join(",\n"),
        mean_entries.join(",\n"),
    )
}

fn run_06_coulomb(seeds: &[u32]) -> String {
    let t0 = Instant::now();
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            hs.push(s.spawn(move || {
                let cfg = GaussConfig {
                    seed,
                    target_nodes: 24_000,
                    max_ticks: 200,
                    graph: GraphConfig::closed_s3(),
                    charge_q: 100_000,
                    em_c2_q: 64,
                    em_damp_q: 160,
                    relax_ticks: 260,
                };
                let r_on = exp_06_electromagnetism::run_gauss_coulomb(&cfg);
                let mut cfg_off = cfg;
                cfg_off.em_c2_q = 0;
                cfg_off.em_damp_q = 0;
                cfg_off.relax_ticks = 20;
                let r_off = exp_06_electromagnetism::run_gauss_coulomb(&cfg_off);
                (seed, r_on, r_off)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut seed_entries = Vec::with_capacity(results.len());
    let mut med_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut mean_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut cv_on_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut cv_off_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();

    let mut med_p_sum = 0.0;
    let mut mean_p_sum = 0.0;
    let mut cv_on_sum = 0.0;
    let mut cv_off_sum = 0.0;

    for (seed, r_on, r_off) in &results {
        eprintln!(
            "[phi_charts:06_coulomb seed={seed:>4}] div_err={} mean~1/r^{:.3} med~1/r^{:.3} (R2={:.4}) CV_on={:.3} CV_off={:.2} ({:.1}x drop)",
            r_on.max_div_error,
            r_on.coulomb_power,
            r_on.median_e_power,
            r_on.median_e_r2,
            r_on.mean_shell_cv,
            r_off.mean_shell_cv,
            r_off.mean_shell_cv / r_on.mean_shell_cv.max(1e-9),
        );
        med_p_sum += r_on.median_e_power;
        mean_p_sum += r_on.coulomb_power;
        cv_on_sum += r_on.mean_shell_cv;
        cv_off_sum += r_off.mean_shell_cv;

        let mut shells_json = Vec::new();
        for (&(r, me), &(_, med)) in r_on.shell_mean_e.iter().zip(r_on.shell_median_e.iter()) {
            let cv_on = r_on
                .shell_cv
                .iter()
                .find(|&&(rr, _)| rr == r)
                .map(|&(_, v)| v)
                .unwrap_or(0.0);
            let cv_off = r_off
                .shell_cv
                .iter()
                .find(|&&(rr, _)| rr == r)
                .map(|&(_, v)| v)
                .unwrap_or(0.0);
            mean_by_r.entry(r).or_default().push(me);
            med_by_r.entry(r).or_default().push(med);
            if cv_on > 0.0 {
                cv_on_by_r.entry(r).or_default().push(cv_on);
            }
            if cv_off > 0.0 {
                cv_off_by_r.entry(r).or_default().push(cv_off);
            }
            shells_json.push(format!(
                "{{\"r\":{r},\"mean_e\":{me:.5},\"median_e\":{med:.5},\"cv_on\":{cv_on:.5},\"cv_off\":{cv_off:.5}}}"
            ));
        }

        seed_entries.push(format!(
            "    {{\"seed\":{seed},\"div_err\":{},\"mean_power\":{:.5},\"median_power\":{:.5},\"median_r2\":{:.5},\"cv_on\":{:.5},\"cv_off\":{:.5},\"shells\":[{}]}}",
            r_on.max_div_error,
            r_on.coulomb_power,
            r_on.median_e_power,
            r_on.median_e_r2,
            r_on.mean_shell_cv,
            r_off.mean_shell_cv,
            shells_json.join(",")
        ));
    }

    let mut summary_shells = Vec::new();
    for (&r, meds) in &med_by_r {
        if meds.len() < seeds.len() {
            continue;
        }
        let n = meds.len() as f64;
        let med_mean = meds.iter().sum::<f64>() / n;
        let med_std = (meds
            .iter()
            .map(|v| (v - med_mean) * (v - med_mean))
            .sum::<f64>()
            / n)
            .sqrt();
        let means = &mean_by_r[&r];
        let mean_mean = means.iter().sum::<f64>() / n;
        let cv_on_vals = cv_on_by_r.get(&r).map(Vec::as_slice).unwrap_or(&[]);
        let cv_on_mean = if cv_on_vals.is_empty() {
            0.0
        } else {
            cv_on_vals.iter().sum::<f64>() / cv_on_vals.len() as f64
        };
        let cv_off_vals = cv_off_by_r.get(&r).map(Vec::as_slice).unwrap_or(&[]);
        let cv_off_mean = if cv_off_vals.is_empty() {
            0.0
        } else {
            cv_off_vals.iter().sum::<f64>() / cv_off_vals.len() as f64
        };
        summary_shells.push(format!(
            "    {{\"r\":{r},\"mean_e\":{mean_mean:.5},\"median_e\":{med_mean:.5},\"median_std\":{med_std:.5},\"cv_on\":{cv_on_mean:.5},\"cv_off\":{cv_off_mean:.5}}}"
        ));
    }

    let n_s = seeds.len() as f64;
    let avg_cv_on = cv_on_sum / n_s;
    let avg_cv_off = cv_off_sum / n_s;
    eprintln!(
        "[phi_charts:06_coulomb] {}-seed mean: mean~1/r^{:.3} med~1/r^{:.3} CV={:.3} vs {:.2} ({:.1}x drop) in {:.2}s",
        seeds.len(),
        mean_p_sum / n_s,
        med_p_sum / n_s,
        avg_cv_on,
        avg_cv_off,
        avg_cv_off / avg_cv_on.max(1e-9),
        t0.elapsed().as_secs_f64()
    );

    format!(
        "{{\n  \"chart\": \"06_coulomb\",\n  \"target_nodes\": 24000,\n  \"seeds_count\": {},\n  \"mean_power\": {:.5},\n  \"median_power\": {:.5},\n  \"mean_cv_on\": {:.5},\n  \"mean_cv_off\": {:.5},\n  \"cv_drop_factor\": {:.5},\n  \"seeds\": [\n{}\n  ],\n  \"summary_shells\": [\n{}\n  ]\n}}\n",
        seeds.len(),
        mean_p_sum / n_s,
        med_p_sum / n_s,
        avg_cv_on,
        avg_cv_off,
        avg_cv_off / avg_cv_on.max(1e-9),
        seed_entries.join(",\n"),
        summary_shells.join(",\n"),
    )
}

fn run_12_bell(seeds: &[u32]) -> String {
    let t0 = Instant::now();
    let results: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            hs.push(s.spawn(move || {
                let cfg = BellEntanglementConfig {
                    seed,
                    target_nodes: 4_000,
                    max_ticks: 160,
                    graph: GraphConfig::closed_s3(),
                    em_c2_q: 256,
                    kick_e: 1_000_000,
                    evolve_ticks: 45,
                    runs_per_setting: 50,
                    pairs_per_run: 12,
                };
                (seed, exp_12_bell_entanglement::run_bell_decoherence(&cfg))
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let p_cuts = [0.00f64, 0.25, 0.50, 0.75, 1.00];
    let mut per_p: [Vec<f64>; 5] = Default::default();
    let mut seed_entries = Vec::with_capacity(results.len());
    let mut max_ns_all = 0.0f64;

    for (seed, r) in &results {
        eprintln!(
            "[phi_charts:12_bell seed={seed:>4}] S={:?} max_NS={:.3}",
            r.s_values.map(|x| (x * 1000.0).round() / 1000.0),
            r.max_no_signaling
        );
        max_ns_all = max_ns_all.max(r.max_no_signaling);
        let mut pts = Vec::with_capacity(5);
        for i in 0..5 {
            per_p[i].push(r.s_values[i]);
            pts.push(format!(
                "{{\"p_cut\":{:.2},\"s\":{:.5}}}",
                r.p_cuts[i], r.s_values[i]
            ));
        }
        seed_entries.push(format!(
            "    {{\"seed\":{seed},\"max_ns\":{:.5},\"points\":[{}]}}",
            r.max_no_signaling,
            pts.join(",")
        ));
    }

    let mut summary = Vec::with_capacity(5);
    for i in 0..5 {
        let vals = &per_p[i];
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let std = (vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        summary.push(format!(
            "    {{\"p_cut\":{:.2},\"mean\":{mean:.5},\"std\":{std:.5}}}",
            p_cuts[i]
        ));
    }
    eprintln!(
        "[phi_charts:12_bell] {}-seed decoherence curve done in {:.2}s (max_NS={:.3})",
        seeds.len(),
        t0.elapsed().as_secs_f64(),
        max_ns_all
    );

    format!(
        "{{\n  \"chart\": \"12_bell\",\n  \"target_nodes\": 4000,\n  \"seeds_count\": {},\n  \"max_no_signaling\": {:.5},\n  \"seeds\": [\n{}\n  ],\n  \"summary\": [\n{}\n  ]\n}}\n",
        seeds.len(),
        max_ns_all,
        seed_entries.join(",\n"),
        summary.join(",\n"),
    )
}
