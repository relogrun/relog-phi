# relog-phi

Pure-integer, coordinate-free relational graph automaton in Rust and WebAssembly.

Live browser simulator: [phi.relog.run/sim](https://phi.relog.run/sim/).

Inside `src/core/`: zero spatial coordinates `(x, y, z)`, zero floating-point types (`f32`/`f64`), zero global shell counters.

## Experiments

- `01_metric` (`configs/01_metric/`): growing `1D`, `2D`, `3D`, and `Hyperbolic` graph metrics from a 7-node seed (`src/core/graph.rs`).
- `02_waves` (`configs/02_waves/`): pure-integer `S³` waves, causal light cone, and Feynman double-slit interference on the grown `D ≈ 3` graph (`src/core/field.rs`).
- `03_gravity` (`configs/03_gravity/`): local field-to-graph feedback (`split_edge` / `merge_edge`), Shapiro arrival delay, wavefront lensing, and calm cooldown relaxation inside the same unified core.

## Run

Run all unit and physics tests:

```bash
cargo test --release
```

Run any experiment config from `configs/`:

```bash
cargo run --release -- configs/01_metric/3d.json
cargo run --release -- configs/02_waves/double_slit.json
cargo run --release -- configs/02_waves/single_slit.json
cargo run --release -- configs/02_waves/pulse.json
cargo run --release -- configs/03_gravity/shapiro.json
cargo run --release -- configs/03_gravity/split_merge.json
cargo run --release -- configs/03_gravity/control.json
```
