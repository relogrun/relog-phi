//! CLI runner for `relog-phi` JSON experiment configs.
//!
//! Usage:
//!   cargo run --release -- configs/01_metric/3d.json

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use relog_phi::experiments::{ExperimentConfig, exp_01_metric, exp_02_waves, exp_03_gravity};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: cargo run --release -- <config.json> [more_configs.json ...]");
        return ExitCode::FAILURE;
    }

    for path in &args {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to read {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let cleaned: String = raw
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let cfg: ExperimentConfig = match serde_json::from_str(&cleaned) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Invalid config JSON in {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = cfg.validate() {
            eprintln!("Config validation failed in {path}: {e}");
            return ExitCode::FAILURE;
        }

        let t0 = Instant::now();
        match cfg {
            ExperimentConfig::Metric(mcfg) => {
                let (_g, r) = exp_01_metric::run(&mcfg);
                let dt = t0.elapsed().as_secs_f64();
                println!("=== {path} ({dt:.2}s) ===");
                println!(
                    "  nodes={} edges={} ticks={} diam={} deg_avg={:.2} deg_max={} deg<=2={:.2}% max_Δgen={}",
                    r.nodes, r.edges, r.ticks, r.diameter, r.deg_avg, r.deg_max, r.deg_le_2_pct, r.max_edge_gen_gap
                );
                println!(
                    "  D = {:.2} (S(r) ~ r^{:.2}, R²={:.4})  |  Δφ ~ 1/r^{:.2} (R²={:.4}, std/avg={:.1}%)",
                    r.dim, r.alpha_s, r.r2_s, r.beta_flux, r.r2_flux, r.phi_aniso_pct
                );
                println!(
                    "  N_shell(gen) ~ gen^{:.2} (R²={:.4})  |  rim_hops = {}..{}",
                    r.shell_gen_exp, r.shell_gen_r2, r.rim_hop_range.0, r.rim_hop_range.1
                );
                println!("  hop  |   S(r)   | Δφ(r)/Δφ(2)");
                println!("  -----+----------+------------");
                for &(rad, sr) in &r.shell_s {
                    let fl = r
                        .flux_e
                        .iter()
                        .find(|&&(rf, _)| rf == rad)
                        .map(|&(_, v)| format!("{v:>8.4}"))
                        .unwrap_or_else(|| "     -  ".to_string());
                    println!("  r={rad:<2} | {sr:>8.1} | {fl}");
                }
                println!();
            }
            ExperimentConfig::Waves(wcfg) => {
                let (_g, _f, _setup, r) = exp_02_waves::run(&wcfg);
                let dt = t0.elapsed().as_secs_f64();
                println!("=== {path} ({dt:.2}s) ===");
                println!(
                    "  mode={:?} nodes={} edges={} wave_ticks={}",
                    r.mode, r.nodes, r.edges, r.wave_ticks
                );
                if r.mode == exp_02_waves::WaveMode::Pulse {
                    println!(
                        "  light_cone_leak={}  |  c = {:.3} hops/tick (R²={:.4})  |  arrival std/avg = {:.1}%  |  A ~ 1/r^{:.2} (R²={:.4})",
                        r.max_outside_cone, r.wave_speed_c, r.speed_r2, r.arrival_aniso_pct, r.amp_decay_exp, r.amp_decay_r2
                    );
                    println!("  hop  | t_peak | A(r)/A(2)");
                    println!("  -----+--------+----------");
                    for &(rad, tp, ar) in &r.pulse_shells {
                        println!("  r={rad:<2} | {tp:>6.2} | {ar:>8.4}");
                    }
                } else {
                    println!(
                        "  I_AB/(I_A+I_B): max={:.2}x (constructive)  min={:.2}x (destructive)  visibility={:.3}",
                        r.max_constructive_ratio, r.min_destructive_ratio, r.fringe_visibility
                    );
                    println!("   Δr  |  I_AB  | I_A+I_B | ratio | pattern");
                    println!("  -----+--------+---------+-------+-------------------------");
                    for b in &r.screen_bins {
                        let bar = "#".repeat((b.i_both * 24.0).round() as usize);
                        println!(
                            "  {:>+3}  | {:>6.3} |  {:>6.3} | {:>4.2}x | {}",
                            b.delta_r, b.i_both, b.i_sum, b.ratio, bar
                        );
                    }
                }
                println!();
            }
            ExperimentConfig::Gravity(gcfg) => {
                let (_g, _f, _setup, r) = exp_03_gravity::run(&gcfg);
                let dt = t0.elapsed().as_secs_f64();
                println!("=== {path} ({dt:.2}s) ===");
                println!(
                    "  nodes: {} -> peak {} -> final {}  (splits={}, merges={})",
                    r.initial_nodes, r.peak_nodes, r.final_nodes, r.splits_total, r.merges_total
                );
                println!(
                    "  Shapiro delay: center Δt = {:+.2} ticks (norm {:+.2})  |  outer Δt = {:+.2} ticks  |  lensing bend = {:+.2} ticks",
                    r.center_delay_dt, r.center_delay_norm_dt, r.outer_delay_dt, r.lensing_bend_dt
                );
                println!("   b  |  n  |  t_off |  t_on  |   Δt   | Δt_nrm |  amp  | Δhops");
                println!("  ----+-----+--------+--------+--------+--------+-------+------");
                for b in &r.impact_bins {
                    println!(
                        "  {:>2}  | {:>3} | {:>6.2} | {:>6.2} | {:>+6.2} | {:>+6.2} | {:>5.3} | {:>+5.2}",
                        b.impact_b, b.count, b.t_off, b.t_on, b.delta_t, b.delta_t_norm, b.amp_ratio, b.hop_on - b.hop_off
                    );
                }
                println!();
            }
        }
    }

    ExitCode::SUCCESS
}
