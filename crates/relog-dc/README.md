# relog-dc

Integer-only Discrete Calculus of Distinctions kernel.

- `src/algebra.rs` — `DistinctionAlgebra` trait and `check_algebra_axioms` (oriented hold antisymmetry, 3-ary `tri_hold_current` symmetry, 4-ary `quad_hold_feedback` permutation equivariance).
- `src/fabric.rs` — `Fabric<S>` engine with traces, retention (`prev`), `k`-ary holds (`Link`, `Scope`, `Fold`, `Latent`), regimes, and transitions (`Step`, `Split`, `Merge`, `Fold / Unfold / Lift`, `Revise`).

```bash
cargo test -p relog-dc --release
```
