//! CLI runner for `relog-phi` JSON experiment configs.
//!
//! Usage:
//!   cargo run --release -- configs/01_metric/3d.json

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use relog_phi::experiments::{ExperimentConfig, exp_01_metric};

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
        }
    }

    ExitCode::SUCCESS
}
