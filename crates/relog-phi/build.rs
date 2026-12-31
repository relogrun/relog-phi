//! Build script for `relog-phi`: compiles the optional zero-dependency native GPU compute bridge
//! for the active host platform:
//! - macOS (`target_os = "macos"`): Apple Metal (`src/backends/metal_bridge.m`, disable via `PHI_DISABLE_METAL=1`).
//! - Linux & Windows (`target_os = "linux" | "windows"`): NVIDIA CUDA (`src/backends/cuda_bridge.cu`,
//!   targeting H100/A100/L4/T4 via `nvcc` / `nvcc.exe` when CUDA Toolkit is installed; otherwise
//!   falls back cleanly to pure Rust CPU, disable via `PHI_DISABLE_CUDA=1`).
//! - Other targets (`wasm32`, cross-compilation, etc.): pure Rust CPU fallback.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_flag_enabled(name: &str) -> bool {
    match env::var(name) {
        Ok(val) => {
            let v = val.trim();
            !v.is_empty() && !v.eq_ignore_ascii_case("0") && !v.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    }
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(phi_gpu_native)");
    println!("cargo:rerun-if-changed=src/backends/metal_bridge.m");
    println!("cargo:rerun-if-changed=src/backends/cuda_bridge.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=PHI_DISABLE_CUDA");
    println!("cargo:rerun-if-env-changed=PHI_DISABLE_METAL");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_native_host = target_os == env::consts::OS && target_arch == env::consts::ARCH;
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));

    if !is_native_host {
        return;
    }

    if target_os == "macos" && !env_flag_enabled("PHI_DISABLE_METAL") {
        build_metal(&out_dir);
    } else if (target_os == "linux" || target_os == "windows")
        && !env_flag_enabled("PHI_DISABLE_CUDA")
    {
        try_build_cuda(&out_dir, target_os == "windows");
    }
}

fn build_metal(out_dir: &Path) {
    let obj_path = out_dir.join("metal_bridge.o");
    let lib_path = out_dir.join("libphi_gpu_bridge.a");

    let clang = if Path::new("/Library/Developer/CommandLineTools/usr/bin/clang").exists() {
        "/Library/Developer/CommandLineTools/usr/bin/clang"
    } else {
        "clang"
    };
    let ar = if Path::new("/Library/Developer/CommandLineTools/usr/bin/ar").exists() {
        "/Library/Developer/CommandLineTools/usr/bin/ar"
    } else {
        "ar"
    };

    let mut cmd = Command::new(clang);
    let clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
    if Path::new(clt_sdk).exists() {
        cmd.arg("-isysroot").arg(clt_sdk);
    }
    let status = cmd
        .args(["-fobjc-arc", "-O3", "-c", "src/backends/metal_bridge.m", "-o"])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang for metal_bridge.m");
    assert!(status.success(), "clang failed to compile metal_bridge.m");

    let ar_status = Command::new(ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libphi_gpu_bridge.a");
    assert!(ar_status.success(), "ar failed to archive libphi_gpu_bridge.a");

    println!("cargo:rustc-cfg=phi_gpu_native");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=phi_gpu_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

fn find_nvcc(is_windows: bool) -> Option<(PathBuf, Option<PathBuf>)> {
    let bin_name = if is_windows { "nvcc.exe" } else { "nvcc" };
    for env_key in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(root) = env::var(env_key) {
            let root_path = PathBuf::from(&root);
            let p = root_path.join("bin").join(bin_name);
            if p.exists() {
                return Some((p, Some(root_path)));
            }
        }
    }
    if is_windows {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.join("bin").join(bin_name).exists())
                .collect();
            versions.sort();
            if let Some(latest) = versions.pop() {
                let p = latest.join("bin").join(bin_name);
                return Some((p, Some(latest)));
            }
        }
    } else {
        let default_root = PathBuf::from("/usr/local/cuda");
        let default_nvcc = default_root.join("bin").join(bin_name);
        if default_nvcc.exists() {
            return Some((default_nvcc, Some(default_root)));
        }
    }
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if cand.exists() {
                let root = dir.parent().map(Path::to_path_buf);
                return Some((cand, root));
            }
        }
    }
    if Command::new(bin_name)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return Some((PathBuf::from(bin_name), None));
    }
    None
}

fn try_build_cuda(out_dir: &Path, is_windows: bool) {
    let Some((nvcc, cuda_root)) = find_nvcc(is_windows) else {
        return;
    };

    let obj_path = out_dir.join(if is_windows {
        "cuda_bridge.obj"
    } else {
        "cuda_bridge.o"
    });
    let lib_path = out_dir.join(if is_windows {
        "phi_gpu_bridge.lib"
    } else {
        "libphi_gpu_bridge.a"
    });

    // Target Hopper (H100 sm_90), Ada (L4/4090 sm_89), Ampere (A100 sm_80), and Turing (T4 sm_75)
    // plus forward-compatible PTX (`compute_90`).
    // Profile 2 drops `sm_75` for CUDA 13+ toolkits that deprecate/remove Turing;
    // Profile 3 targets legacy CUDA 11 (`sm_75`/`sm_80`).
    let arch_sets: &[&[&str]] = &[
        &[
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_80,code=sm_80",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_90,code=sm_90",
            "-gencode", "arch=compute_90,code=compute_90",
        ],
        &[
            "-gencode", "arch=compute_80,code=sm_80",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_90,code=sm_90",
            "-gencode", "arch=compute_90,code=compute_90",
        ],
        &[
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_80,code=sm_80",
            "-gencode", "arch=compute_80,code=compute_80",
        ],
    ];

    let compiler_opt = if is_windows { "/MD" } else { "-fPIC" };
    let mut compiled = false;
    for arches in arch_sets {
        let status = Command::new(&nvcc)
            .args(["-O3", "-std=c++17", "--compiler-options", compiler_opt, "-c"])
            .args(*arches)
            .arg("src/backends/cuda_bridge.cu")
            .arg("-o")
            .arg(&obj_path)
            .status();
        if status.is_ok_and(|s| s.success()) {
            compiled = true;
            break;
        }
    }
    if !compiled {
        println!(
            "cargo:warning=nvcc failed to compile src/backends/cuda_bridge.cu; falling back to pure Rust CPU"
        );
        return;
    }

    let archived = if is_windows {
        Command::new(&nvcc)
            .arg("--lib")
            .arg("-o")
            .arg(&lib_path)
            .arg(&obj_path)
            .status()
            .is_ok_and(|s| s.success())
    } else {
        Command::new("ar")
            .arg("rcs")
            .arg(&lib_path)
            .arg(&obj_path)
            .status()
            .is_ok_and(|s| s.success())
    };
    if !archived {
        println!(
            "cargo:warning=failed to archive phi_gpu_bridge; falling back to pure Rust CPU"
        );
        return;
    }

    println!("cargo:rustc-cfg=phi_gpu_native");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=phi_gpu_bridge");
    if let Some(root) = cuda_root {
        let subdirs: &[&str] = if is_windows {
            &["lib\\x64", "lib/x64", "lib"]
        } else {
            &["lib64", "lib"]
        };
        for sub in subdirs {
            let lp = root.join(sub);
            if lp.exists() {
                println!("cargo:rustc-link-search=native={}", lp.display());
                if !is_windows {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lp.display());
                }
            }
        }
    }
    if !is_windows {
        for sys_dir in [
            "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
        ] {
            if Path::new(sys_dir).exists() {
                println!("cargo:rustc-link-search=native={sys_dir}");
                if sys_dir.contains("cuda") {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{sys_dir}");
                }
            }
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    if !is_windows {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
