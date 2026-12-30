# relog-phi

Pure-integer, coordinate-free physical automaton built on the Discrete Calculus of Distinctions (`relog-dc`), covering 12 levels from closed `S³` space unfolding (`01`) to nuclei, chemistry, beta decay (`07`–`10`), and pre-metric quantum tests (`11`–`12`).

- Overview and visual results: [phi.relog.run](https://phi.relog.run)
- Parameters and presets: [MODEL.md](MODEL.md)

## Build & Run

Requires Rust. Apple Metal and NVIDIA CUDA are detected automatically at build time (`PHI_DISABLE_METAL=1` or `PHI_DISABLE_CUDA=1` forces CPU). Video renders require `ffmpeg` in `PATH`.

```bash
# Kernel and core unit tests (includes CPU vs GPU bit-exact parity)
cargo test --release -p relog-dc
cargo test --release --test core_unit -- --nocapture

# Individual levels (exp_01 .. exp_12, exp_unified_em) or full suite
cargo test --release --test physics exp_unified_em -- --nocapture
cargo test --release --test physics exp_10 -- --nocapture
cargo test --release --workspace

# Charts, AME2020 multi-seed curve, and 3D renders
cargo run --release --bin phi_charts -- --chart 02_slits --seeds 7,42,137,2026,9999
cargo run --release --bin phi_ame2020 -- --nodes 350000 --seeds 7,42,137,2026,9999,101,202,303,404,505
cargo run --release --bin phi_render -- --scene unfold --graph-seed 42
```

Available `--scene` values: `unfold`, `quench`, `lorentz`, `nuclei`, `h2`, `beta`, `bell`.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE)

Required Notice: Copyright 2026 relog (https://relog.run)
