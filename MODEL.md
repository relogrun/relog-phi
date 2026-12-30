# `relog-phi` Model Passport

Single reference map of the automaton tick loop, all 29 integer field parameters plus topology controls, and the 10 canonical presets (`02–12`). The programmatic equivalent (`ModelParams` and `ModelPreset::ALL` with `serde` JSON support, validation, and direct compilation into `PhiAlgebra` + `RegimeSpec`) lives in `crates/relog-phi/src/core/model.rs`.

## 1. Anatomy of One `Fabric::step_regime` Tick

All state and topology dynamics execute strictly inside the integer-only automaton `relog_dc::Fabric::step_regime` with zero `f32`/`f64` arithmetic and zero spatial coordinates:

1. **Rest background:** every trace at rest holds `q = [65536, 0, 0, 0]`, `qe = [65536, 0, 0, 0]`, `phi = 0`, `iso = 0`, and `A_e = 0`. There is no empty vacuum box; the background is the rest state of the fabric of traces and holds.
2. **2-ary holds (`diff1_on_hold`, `hold_divergence`, `hold_step`):**
   - `AXIS_E2`: gradient stiffness of the heavy baryonic layer `S³_p` (waves and edge tension).
   - `AXIS_ELECTRON`: gradient stiffness of the light electronic layer `S³_e` (`qe`).
   - `AXIS_EM`: unified covariant electromagnetic 4-potential `(φ, A_e)` in discrete Lorenz gauge (`□φ = ρ_Q`, `□A_e = J_Q`, `E_e = -ΔA_e - ∇φ`, `B_t = curl A_e`), with simplicial Hodge ratio `c_φ² = c_em² / 4` (calibrated to the average vertex degree `~13.5` vs edge triangle count `~5.2` of the closed `S³` triangulation, matching scalar, longitudinal, and transverse light speeds `1:1`) and two mutually exclusive matter-coupling modes: minimal `U(1)` phase transport (`em_g_q / em_ge_q`) or 4-ary topological 4-current `(ρ_Q, J_Q)` + Lorentz force (`coul_g_q / coul_f_q`).
   - `AXIS_ISOSPIN`: alignment of weak isospin `iso ∈ [-Q_R, +Q_R]`.
3. **3-ary holds (triangles):**
   - `diff2` (`AXIS_E4`): Skyrme quartic core stabilizer `E₄` preventing 3D vortex collapse.
   - `hold_curvature` / `tri_hold_current` (`AXIS_EM`): magnetic loop flux `B_t`, discrete `curl B`, 0-bit discrete `div E = 0` for source-free transverse waves (`06C`, `11A/B`, `12A–C`), and 0-bit discrete `curl E = 0` (static), Faraday's law, and `div B = 0` across the unified field (`06A/B`, `exp_unified_em`).
4. **4-ary holds (tetrahedra):**
   - `diff3` (`AXIS_CHARGE_B`, `AXIS_CHARGE_L`): exact signed integer Brouwer topological charges `B, L ∈ ℤ`.
   - `quad_hold_feedback` (`AXIS_EM`): conserved topological 4-current `(ρ_Q, J_Q)` sourcing both `φ` and `A_e` (Biot–Savart magnetic field of moving charges) and exact variational Lorentz force `q(E + v × B)` onto `S³_p` and `S³_e` (coupled to weak isospin via `Q = (1 + iso/Q_R)/2 · B`).
5. **Trace update (`apply_step`):** Verlet inertia through retention `cur - prev`, integer projection onto the 3-sphere `S³` of radius `Q_R = 65536`, local nuclear potential `AXIS_V4` (`m_π + V₄`), bulk damping `AXIS_DAMP`, and local chiral weak hinge `AXIS_WEAK` (`n⁰ → p⁺ + e⁻ + recoil wave`).
6. **Topology and pre-metric holds:**
   - `Split` / `Merge` (`TopoConfig`): closed `S³` unfolding from 8 traces (Rivara longest-`diff1` bisection) and live field-driven metric densification (`03`, `04`, `07`).
   - `HoldKind::Latent` (`AXIS_QUANTUM`, `AXIS_BELL`): pre-metric one-shot differentiation for indivisible single photons (`11`) and 2-partner entanglement (`12`).
   - `Fold` / `Revise` (`AXIS_CORE_INTEGRITY`, `AXIS_VALENCE`, `AXIS_SO3`, `AXIS_SPINOR`): invariant observation of shell closure and `720°` spinor double cover.

All fractional couplings use the fixed-point integer scale `Q_SCALE = 4096` (`2048` means `0.5`, `4096` means `1.0`).

---

## 2. All 5 Field Parameter Blocks + Topology (`ModelParams`)

### Block 1: `baryon` (heavy baryonic layer `S³_p`)
| Parameter | Axis | Meaning | Typical values |
| --- | --- | --- | --- |
| `stiffness_q` | `AXIS_E2` | Pairwise `E₂` stiffness (`/ 4096`) | `2048` (waves), `32–64` (solitons, nuclei, chemistry) |
| `skyrme_q` | `AXIS_E4` | 3-ary Skyrme stiffness `E₄` (`/ 4096`) | `0` (waves), `1600` (nuclei), `2600` (atoms) |
| `keep_bulk_q` | `AXIS_DAMP` | Velocity retention factor per tick (`4096` = lossless) | `4096` (evolution), `3800–3860` (relaxation) |
| `pion_m_q` | `AXIS_V4` | Local rest-state attraction `m_π²` (exponential tail) | `0` (pure Skyrme), `3–16` (nuclei and atoms) |
| `v4_q` | `AXIS_V4` | Lightly Bound Skyrme potential `V₄ = μ(1 - q₀/R)⁴` | `0`, `100–120` (nuclear compactification) |

### Block 2: `em` (unified covariant 4-potential `(φ, A_e)`)
| Parameter | Axis | Meaning | Typical values |
| --- | --- | --- | --- |
| `em_c2_q` | `AXIS_EM` | Unified EM wave stiffness `c²_em / 4096` (`φ` and `div A` use simplicial Hodge ratio `em_c2_q / 4` calibrated to `S³` mesh connectivity) | `128` (`06`), `256` (`11–12`), `320` (`08`), `512` (`09–10`) |
| `em_damp_q` | `AXIS_EM` | Curvature/divergence retention damping (preserves 0-bit `div E = 0` on source-free transverse waves) | `0` (waves), `64` (`09–10`), `96` (`11C`), `160` (`08`) |
| `em_g_q` | `AXIS_EM` | Minimal `U(1)` phase-transport current coupling `S³_p -> A_e` (mutually exclusive with `coul_g_q / coul_f_q`) | `0` (`06A–C`, `09–11`, `12A–C`), `4` (`08`), `32–64` (`06D`, `12D`) |
| `coul_damp_q` | `AXIS_EM` | Radiative damping of `φ` | `0` (`06C–D`, `08`, `11A/B`, `12`, `exp_unified_em`), `512` (`09–10`, `11C`), `640` (`06A`), `768` (`06B`) |
| `coul_m2_q` | `AXIS_EM` | IR Yukawa screening mass (anchors zero of `φ` on closed `S³` for `Q ≠ 0`) | `0` (`06`, `exp_unified_em`), `6` (`09–10`, `11C`) |
| `coul_g_q` | `AXIS_EM` | 4-ary topological 4-current `(ρ_Q, J_Q)` source gain -> `(φ, A_e)` (mutually exclusive with `em_g_q / em_ge_q`) | `0` (`06C–D`, `08`, `11A/B`, `12`), `256` (`09–10`, `11C`), `512` (`exp_unified_em`), `4096–8192` (`06A/B`) |
| `coul_f_q` | `AXIS_EM` | 4-ary variational Lorentz force `q(E + v × B) -> S³` (mutually exclusive with `em_g_q / em_ge_q`) | `0` (`06`, `08`, `11A/B`, `12`), `1024` (`09–10`, `11C`), `1024–4096` (`exp_unified_em`) |

### Block 3: `electron` (light electronic layer `S³_e`)
| Parameter | Axis | Meaning | Typical values |
| --- | --- | --- | --- |
| `e_stiffness_q` | `AXIS_ELECTRON` | Electronic `E₂` stiffness (lower than baryon -> wider cloud) | `32` (`08–10`) |
| `e_skyrme_q` | `AXIS_ELECTRON, AXIS_E4` | Electronic 3-ary Skyrme stiffness `E₄` | `3600` (`08–10`) |
| `e_keep_bulk_q` | `AXIS_DAMP` | Electronic retention keep factor per tick | `3860–3900` (`08–10`) |
| `e_pion_m_q`, `e_v4_q` | `AXIS_V4` | Local tail and `V₄` potential for `S³_e` | `8`, `40` (`08–10`) |
| `em_ge_q` | `AXIS_EM` | Coupling `S³_e -> A_e` (enters with opposite sign `-J_L`) | `2` (`08`), `0` (`09–10`) |

### Block 4: `weak` (weak isospin `(p⁺, n⁰)` and beta decay)
| Parameter | Axis | Meaning | Typical values |
| --- | --- | --- | --- |
| `iso_k_q` | `AXIS_ISOSPIN` | 2-ary isospin alignment inside a nucleon core | `28` (`10`) |
| `iso_keep_q` | `AXIS_ISOSPIN` | Isospin retention keep factor per tick | `3650` (`10`) |
| `iso_well_q` | `AXIS_ISOSPIN` | Bistable `p⁺ (+Q_R)` / `n⁰ (-Q_R)` double-well inside cores | `800` (`10`) |
| `iso_bias_q` | `AXIS_ISOSPIN` | Neutron–proton mass gap `m_n > m_p` (biases free `n⁰ -> p⁺`) | `495` (`10`) |
| `weak_g_q` | `AXIS_WEAK` | Chiral weak hinge `Δiso ≠ 0 -> S³_e` (signed electron nucleation) | `48000` (`10`) |

### Block 5: `quantum` (`HoldKind::Latent`) and `topo` (`Split` / `Merge`)
| Parameter | Axis / Mechanism | Meaning | Typical values |
| --- | --- | --- | --- |
| `q_flux_shift`, `q_rearm` | `AXIS_QUANTUM` | Bit-shift scaling `AXIS_EM` flux into `q_debt` and re-arm margin | `16`, `0` (`11`) |
| `q_work_fn`, `q_kick_scale` | `AXIS_QUANTUM` | Photoelectric work function `W` and `S³_e` recoil gain | `580`, `80000` (`11C`) |
| `q_warmup_ticks`, `q_ready_ticks` | `AXIS_QUANTUM` | Warmup and accumulation window for local frequency `ω_q` | `85`, `125` (`11C`) |
| `allow_split`, `allow_merge` | `TopoConfig` | Enable edge splitting and merging inside `step_regime` | `true/false` (`03`, `04`, `07`) |
| `split_th`, `merge_th`, `merge_ke_th`, `max_deg` | `TopoConfig` | `diff1` split/merge thresholds, kinetic merge threshold, degree cap, and `max_nodes`/`min_nodes` | `640`, `2`, `0`, `40` (`03`) |

---

## 3. Summary Table of All 10 Presets (`ModelPreset::ALL`)

| Preset (`ModelPreset`) | Levels | Active Axes | Key Values |
| --- | --- | --- | --- |
| `Waves` | `02` | `E2` | `k2 = 2048`, `keep = 4096` |
| `GravityMetric` | `03` | `E2` + `Split` | `k2 = 2048`, `split_th = 640`, `max_deg = 40` |
| `Solitons` | `04–05` | `E2, E4` | `k2 = 32`, `k4 = 1600`, `keep = 4096` |
| `MaxwellU1` | `06` | `EM` | `em_c2 = 128`, `baryon = off` |
| `NucleiV4` | `07 / AME2020` | `E2, E4, DAMP, V4` | `k2 = 64`, `k4 = 1600`, `m_π = 3`, `V4 = 120`, `keep = 3800` |
| `ChemistryU1` | `08` | `E2, E4, DAMP, V4, EM, ELECTRON` | `k2 = 64/32`, `k4 = 2600/3600`, `em_c2 = 320`, `g = 4/2` |
| `Chemistry4Pot` | `09` | `E2, E4, DAMP, V4, ELECTRON, EM` | `em_c2 = 512`, `coul_g = 256`, `coul_f = 1024`, `m2 = 6` |
| `BetaDecay` | `10` | `Chemistry4Pot + ISOSPIN, WEAK` | `iso_k = 28`, `well = 800`, `bias = 495`, `weak_g = 48000` |
| `QuantumPhoton` | `11` | `EM, QUANTUM` | `em_c2 = 256`, `em_damp = 96`, `W = 580`, `kick = 80000`, `win = 85/125` |
| `BellEntanglement` | `12` | `EM, BELL` | `em_c2 = 256`, `2`-partner `HoldKind::Latent` |

### Why is `k2 = 2048` in waves (`02–03`) vs `k2 = 64` in nuclei (`07`)?

This is not a change of physical law, but the discrete timestep (`dt`) and core-radius choice on a finite graph:
- In pure waves (`02`, `03`), `E₄ = 0`, so `k2 = 2048` achieves the highest stable wave speed (`c ≈ 0.35` hops/tick) within the Courant limit.
- With the nonlinear 3-ary Skyrme term `E₄ > 0` (`04–10`), `E₄` constrains the stable timestep, while the equilibrium soliton core radius scales as `sqrt(k4 / k2)`. Choosing `k2 = 32..64` and `k4 = 1600..3600` places the core radius at `~3–4` hops — wide enough to prevent discrete baryon-charge slippage on `16k–100k` meshes while preserving Derrick's virial balance (`E₄ ~ E₂`).

## 4. Usage in Code

```rust
use relog_phi::core::model::ModelPreset;

let params = ModelPreset::BetaDecay.params();
params.validate().unwrap();

let alg = params.to_algebra();
let spec = params.regime_spec(100);
```

Any preset serializes losslessly to and from JSON via `serde_json`.
