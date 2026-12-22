# relog-phi

Pure-integer, coordinate-free relational graph automaton.
Live browser simulator: [phi.relog.run/sim](https://phi.relog.run/sim/).

Inside `src/core/`: zero coordinates `(x, y, z)`, zero floating-point types (`f32`/`f64`), zero global shell counters.

## Run

Run all code and physics tests:

```bash
cargo test --release
```

Or run them separately:

```bash
cargo test --test core_unit
cargo test --release --test physics
```

Run any experiment config from `configs/`:

```bash
cargo run --release -- configs/01_metric/3d.json
```

## Build `sim.wasm`

```bash
cargo build --release --target wasm32-unknown-unknown --lib
```
