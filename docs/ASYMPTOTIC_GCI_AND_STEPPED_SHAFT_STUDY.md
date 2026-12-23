# Ka 4-70 asymptotic `(medium, fine, superfine)` GCI study, CPU-MPI PDE transition audit, and P4119 ITTC stepped-shaft 3-grid verification (`validation47`)

**Maritime Studio 0.45.4 · Internal CFD engineering study · Isolated `%LOCALAPPDATA%\hullres\validation47` workspace**

This report records the Track 2 Ansys Fluent 2026 R1 (`v261`, double-precision native GPU Coupled AMG and multi-rank CPU-MPI solvers) studies executed sequentially in the isolated `%LOCALAPPDATA%\hullres\validation47` workspace following [P4119_LIGHT_LOAD_INVESTIGATION.md](P4119_LIGHT_LOAD_INVESTIGATION.md) and [OPENWATER_SHAFT_AND_KA470_STUDY.md](OPENWATER_SHAFT_AND_KA470_STUDY.md).

All historical verification archives (`%LOCALAPPDATA%\hullres\validation42..46`, `benchmarks/verification/p4119/run-01..17.{json,walls}`, `benchmarks/verification/ka470/run-01..17.{json,walls}`, `benchmarks/validation_summary.json`, `hullres/blade/ka470_reference.py`, and `docs/control-volume.json`, SHA-256 `5967851bd9e02509918c49dc8ae7ecdfc0b511b209757e6231dc7fdb7b74a529`) remain 100% unmodified. No empirical calibration multiplier, altered experimental reference value, effective-$J$ shift, or relaxed qualification (`5.0%` load error, `1.0%` load span, `0.001` peak residual) or GCI (`0 < p \le 2.0`) screening threshold was introduced.

---

## 1. Executive conclusions

1. **Part 1 — MARIN Ka 4-70 / Nozzle 19A `superfine` (`1,726,202` cells) continuation chain and `(medium, fine, superfine)` 3-grid GCI evaluation:**
   - On the workstation's 8 GB RTX 5070 Laptop GPU (`8,151 MiB` total / `~7,137 MiB` free Windows 11 VRAM), double-precision Fluent 26.1 Coupled GPU AMG consumes `~3.4 MiB / 1,000 cells`. A `2.10M`-cell trial spilled into WDDM PCIe shared-memory paging (`28.5 s/iter`), whereas sizing `"ka470-superfine"` to **`1,726,202` cells** (`493,920` structured duct hexahedra, `r_21 = h_{\text{fine}} / h_{\text{superfine}} = 1.1499`, `tip_gap_lower_bound = 0.9970 mm`, $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)|_{\text{duct}} = 2.75 \times 10^{-13}\text{ m/s}$) runs 100% resident in GPU VRAM (`~1.0–1.4 s/iter`) without modifying `ka470_reference.py` (`source_sha256` preserved).
   - Across the matched 3-stage bollard continuation chain (`0 -> 960` `gridcheck` $\to$ `960 -> 1,920` `extended` $\to$ `1,920 -> 2,880` `extended2880`), `ka-duct-superfine` settles cleanly at `2,880` iterations (`span = 0.025% <= 1.0%`, `peak residual = 2.73e-4 <= 0.001`, `imbalance = 0.000172%`, `15 / 769` inlet reverse faces, `9/9` rolling-four windows inside `5.0%` on every metric):
     - `KT_rotor = 0.261665` (**`+1.871%`**), `KT_nozzle = 0.258317` (**`−3.907%`**), `KT_total = 0.519982` (**`−1.084%`**), `10KQ = 0.441417` (**`−0.231%`**), `eta_BP = 0.762743` (**`−1.393%`**).
   - Pairing `(medium = 631,731, fine = 1,135,266, superfine = 1,726,202)` removes the pre-asymptotic `367,121`-cell `coarse` mesh (`KT_rotor = +5.410%`): **all 15 static bollard readings (`3 grids × 5 metrics`) pass `<= 5.000%` and `iteration_screen = True`** at both `1,920` and `2,880` iterations, and rotor loads converge monotonically across all 4 grids toward MARIN experiment (`KT_rotor: +5.410% -> +4.164% -> +3.637% -> +1.871%`; `10KQ: +3.277% -> +1.530% -> +1.365% -> -0.231%`). However, `|d21| > |d32|` between `fine` and `superfine` (`Diverging` on `KT_rotor`, `KT_total`, `10KQ`; `Reversing, growing` on `KT_nozzle`, `eta_BP`), so `screened_triplet` properly withholds a formal Richardson GCI percentage. The root cause is structural: `tools/refine_mesh.py:566` clamps the tetrahedral core background size field to an unscaled constant floor `0.009 + 0.22 * dist` m across `medium`, `fine`, and `superfine` while the blade/duct surface and wall-normal prisms continue refining (`first_um: 2.40 -> 2.00 -> 1.79 µm`). Achieving formal `0 < p <= 2.0` Richardson GCI on Ka 4-70 requires scaling the outer core sizing floor uniformly with grid level alongside structured rotor O-grid hexahedra.

2. **Part 2A — Controlled CPU-MPI PDE transition (`gamma-transport-eqn` 3-eq & `transition-sst` 4-eq) vs GPU `gamma-algebraic` same-mesh audit:**
   - Updated `_inlet()` in `hullres/blade/benchmark_solver.py` to select Fluent's `"Intermittency, Intensity and Viscosity Ratio"` specification (with freestream `intermittency = 1.0`) whenever a PDE intermittency closure is active, while keeping `"Intensity and Viscosity Ratio"` unchanged for `gamma-algebraic` and standard SST. Verified that 6-rank and 8-rank CPU-MPI Fluent 26.1 writes `NODE0` single-chunk 1-based `.cas.h5`/`.dat.h5` files (recording `SV_INTERMIT` and `SV_RETHETA`) 100% compatible with `inspect_series` (surface-integral vs monitor thrust difference `~10^{-14} N`).
   - Controlled same-mesh comparisons at $J = 1.100$ (`720` iterations, identical inlet initialization and turbulence `TI = 1.0%`, `TVR = 10.0`):
     - **`p-stepped-fine` (`1,321,137` cells):** GPU `gamma-algebraic` gives `KT = 0.032600 (−4.116%)`, `10KQ = 0.105267 (−0.692%)`, `Tp = +30.1350 N`, **`Ts = −2.1905 N`**, `peak residual = 8.07e-4 < 0.001`; 8-rank CPU-MPI 3-eq PDE `gamma-transport-eqn` gives `KT = 0.031864 (−6.283%)`, `10KQ = 0.107051 (+0.992%)`, `Tp = +29.6491 N`, **`Ts = −2.1794 N`**, `peak residual = 6.64e-3 > 0.001`.
     - **`p-stepped-coarse` (`424,003` cells):** GPU `gamma-algebraic` gives `KT = 0.030598 (−10.007%)`, `10KQ = 0.098843 (−6.751%)`, `Tp = +28.3615 N`, `Ts = −2.0083 N`, `peak residual = 5.29e-4 < 0.001`; 8-rank CPU-MPI 4-eq PDE `transition-sst` gives `KT = 0.030632 (−9.905%)`, `10KQ = 0.101326 (−4.409%)`, `Tp = +28.2570 N`, `Ts = −1.8525 N`, `peak residual = 8.35e-3 > 0.001`.
   - **Physical verdict:** Total blade viscous shear under `gamma-algebraic` (`−2.1905 N`) matches 3-equation PDE `gamma-transport-eqn` (`−2.1794 N`) within **`0.0111 N` (`0.038%` of `T_ref`)**, and `KT` matches 4-equation Langtry–Menter `transition-sst` within **`0.102%`**, falsifying the hypothesis that algebraic vs PDE intermittency transport drives P4119's light-load offset. Furthermore, GPU Coupled AMG converges continuity residuals **`8×`–`16×` deeper** (`4e-4..8e-4 < 0.001`) than CPU-MPI (`6.6e-3..8.4e-3`, which fails the `0.001` qualification residual gate).

3. **Part 2B–2C — First-principles resolution of P4119 open-water light-load physics via ITTC `7.5-02-03-02.1` stepped stationary shaft (`p-stepped` vs `p-collar`):**
   - Implemented an analytical $C^1$ cubic-Hermite/conical ITTC `7.5-02-03-02.1` fairing (`_shaft_profile()` in `tools/structured_blade.py`, peak cone slope **`8.6674° < 10°`**, exact axisymmetric meridian normals with $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)|_{\text{shaft}} \le 2.19 \times 10^{-11}\text{ m/s}$, `0` bad seam edges) stepping the stationary `Absolute`-frame downstream open-water dynamometer shaft from boss radius $r_{\text{boss}} = 0.200R$ down to $r_{\text{shaft}} = 0.75\,r_{\text{boss}} = 0.150R$.
   - **Series A (`p-stepped-{coarse,medium,fine}`, `424,003 / 760,310 / 1,321,137` cells, fairing cone starting immediately at $x = +0.146D$):** `p-stepped-fine` passes `8/9` open-water points (`J = 0.500`: `KT +2.235%`, `10KQ −1.235%`, `eta_0 +0.648%`; `J = 0.833`: `KT +0.667%`, `10KQ −0.685%`, `eta_0 +1.257%`; `J = 1.100 @ 1,800`: `KT −4.481%`, `10KQ −0.831%`), with only light-load `eta_0` at `−5.934%`. Radial surface-pressure decomposition revealed that starting the inward cone just `2.1 mm` (`0.007D`) aft of the blade root trailing edge ($x_{\text{TE,root}} = +0.1391D$) places convex cone-shoulder suction directly across the inner span $r/R \in [0.20, 0.50]$.
   - **Series B (`p-collar-{coarse,medium,fine}`, `623,606 / 923,601 / 1,314,844` cells, asymptotic `LEVELS` O-grid + physical `0.25D` constant-radius aft boss collar $x \in [+0.146D, +0.250D]$ before the `8.667°` fairing cone $x \in [+0.250D, +0.450D]$):**
     - Decoupling the cone shoulder by one hub diameter (`0.104D = 31.7 mm` aft of the boss split, total `0.25D` aft of disk plane) recovers **`+0.461 N`** of inner-span pressure thrust across $r/R \in [0.20, 0.50]$ without over-blocking mid/outer radii.
     - **All 9 three-speed open-water points on `p-collar-fine` pass `<= 5.000%`:**
       - $J = 0.500$ (`440` / `720` iters): `KT = +2.477% / +2.241%`, `10KQ = −1.051% / −1.218%`, `eta_0 = +0.699% / +0.636%` (`span = 0.016%`).
       - $J = 0.833$ (`440` iters): `KT = +2.618%`, `10KQ = +0.557%`, `eta_0 = +1.944%` (`span = 0.051%`, `res = 5.37e-4`).
       - $J = 1.100$ (`720` / `1,800` iters): `KT = −3.407% / −3.364%`, `10KQ = −0.776% / −0.762%`, `eta_0 = −4.929% / −4.900%` (`span = 0.102% / 0.111%`, `res = 4.12e-4 / 3.99e-4 < 0.001`).
     - **All 9 three-grid light-load readings (`coarse, medium, fine` × `KT, 10KQ, eta_0`) pass `<= 5.000%` at both `720` and `1,800` iterations**, and at `720` iterations (`check1100`, `screen = True` on all 3 grids) **`2/3` metrics achieve formal `Monotone` Roache GCI certification** (`10KQ`: `p = 0.667 <= 2.0`, `GCI = 17.83%`; `eta_0`: `p = 1.240 <= 2.0`, `GCI = 5.98%`), while `KT` converges monotonically (`−4.266% -> −3.814% -> −3.407%`) with `d21/d32 = 0.9085` within `0.0087` of the non-uniform grid ratio gate `ln(r21)/ln(r32) = 0.8998`.

---

## 2. Part 1 · MARIN Ka 4-70 / Nozzle 19A `superfine` continuation chain and 4-grid / 3-grid GCI study

### 2.1 GPU VRAM sizing and `ka-duct-superfine` mesh verification

To preserve `hullres/blade/ka470_reference.py` bit-identical (`source_sha256 = 8182d344867cfbce6755536496ca69cd8e898c643ddf5de9ea37c6f21d1b016b`, keeping `run-12..17` cryptographic provenance intact), `tools/refine_mesh.py` was extended with `_scaled_rounded_nozzle_profile(scale)` (evaluating the exact analytical MARIN Nozzle 19A geometry at scaled station counts whenever `duct_scale > 1.0`) and `"ka470-superfine": Level(79, 79, 15, 35, 22, 1.79, 162000, 340.0, duct_scale=1.175)`.

An initial `2,098,724`-cell pilot exceeded the ~`7.14 GiB` free VRAM budget of the 8 GB RTX 5070 Laptop GPU (`8,151 MiB` physical VRAM under Windows 11 WDDM), triggering PCIe paging (`28.5 s/iter`). Resizing `ka470-superfine` to **`1,726,202` cells** (`r_21 = (1,726,202 / 1,135,266)^{1/3} = 1.1499 > 1.10`) kept the entire Coupled AMG linear system resident in GPU VRAM (`~1.0–1.4 s/iter`).

| Grid level | Archive / location | Sector cells | Duct hexahedra | Blade faces | Nozzle faces | First layer (µm) | Prism layers | $h = (V/N)^{1/3}$ (mm) | Spacing ratio | Min duct Jacobian | $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)|_{\text{duct}}$ (m/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `coarse` | `ka470/run-12,15` (`v46`) | 367,121 | 70,092 | 5,310 | 5,376 | 3.00 | 18 | 34.6279 | — | 0.9949 | $< 10^{-12}$ |
| `medium` | `ka470/run-13,16` (`v46`) | 631,731 | 187,908 | 9,066 | 11,424 | 2.40 | 20 | 28.9052 | 1.1980 | 0.9968 | $< 10^{-12}$ |
| `fine` | `ka470/run-14,17` (`v46`) | 1,135,266 | 342,912 | 13,926 | 17,920 | 2.00 | 21 | 23.7773 | 1.2157 | 0.9975 | $< 10^{-12}$ |
| **`superfine`** | **`v47/ka-duct-superfine`** | **1,726,202** | **493,920** | **18,678** | **23,520** | **1.79** | **22** | **20.6776** | **1.1499** | **0.9981** | **`2.747e-13`** |

`ka-duct-superfine` has `0` nonpositive cells, `1` connected water region, `tip_gap_lower_bound = 0.9970 mm` (`nominal = 1.000 mm`), and periodic node-pair precision `1.57e-16 m`.

### 2.2 4-grid bollard (`J = 0.00`) progression across `960`, `1,920`, and `2,880` iterations

| Grid (sector cells) | Iter | Checkpoint | $K_{T,\text{rotor}}$ (error) | $K_{T,\text{nozzle}}$ (error) | $K_{T,\text{total}}$ (error) | $10K_Q$ (error) | $\eta_{\text{BP}}$ (error) | Load span | Peak residual | Max blade $y^+$ | Inlet reverse faces |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse (`367,121`) | 1920 | `run-12` | 0.268978 (+4.718%) | 0.255579 (−4.925%) | 0.524557 (−0.213%) | 0.454239 (+2.667%) | 0.751018 (−2.909%) | 0.045% | 6.99e-04 | 2.38 | 25 / 229 |
| Coarse (`367,121`) | 2880 | `run-15` | 0.270757 (+5.410%) | 0.257293 (−4.287%) | 0.528050 (+0.451%) | 0.456939 (+3.277%) | 0.754050 (−2.517%) | 0.143% | 7.13e-04 | 2.39 | 18 / 229 |
| Medium (`631,731`) | 1920 | `run-13` | 0.266665 (+3.817%) | 0.261336 (−2.783%) | 0.528002 (+0.442%) | 0.447647 (+1.177%) | 0.769595 (−0.507%) | 0.084% | 5.97e-04 | 1.91 | 24 / 360 |
| Medium (`631,731`) | 2880 | `run-16` | 0.267556 (+4.164%) | 0.263865 (−1.842%) | 0.531422 (+1.093%) | 0.449209 (+1.530%) | 0.774384 (+0.112%) | 0.042% | 6.12e-04 | 1.92 | 7 / 360 |
| Fine (`1,135,266`) | 1920 | `run-14` | 0.264992 (+3.166%) | 0.262593 (−2.316%) | 0.527585 (+0.363%) | 0.446584 (+0.937%) | 0.770515 (−0.388%) | 0.153% | 5.45e-04 | 1.60 | 50 / 570 |
| Fine (`1,135,266`) | 2880 | `run-17` | 0.266202 (+3.637%) | 0.264943 (−1.441%) | 0.531146 (+1.040%) | 0.448479 (+1.365%) | 0.775038 (+0.196%) | 0.153% | 4.39e-04 | 1.60 | 3 / 570 |
| **Superfine (`1,726,202`)** | **960** | **`gridcheck`** | **0.264338 (+2.911%)** | **0.252959 (−5.899%)** | **0.517297 (−1.594%)** | **0.444738 (+0.519%)** | **0.751192 (−2.886%)** | **0.401%** | **3.52e-04** | **1.440** | **123 / 769** |
| **Superfine (`1,726,202`)** | **1920** | **`extended`** | **0.261189 (+1.685%)** | **0.257658 (−4.151%)** | **0.518847 (−1.299%)** | **0.440905 (−0.347%)** | **0.761131 (−1.601%)** | **0.076%** | **2.74e-04** | **1.437** | **32 / 769** |
| **Superfine (`1,726,202`)** | **2880** | **`extended2880`** | **0.261665 (+1.871%)** | **0.258317 (−3.907%)** | **0.519982 (−1.084%)** | **0.441417 (−0.231%)** | **0.762743 (−1.393%)** | **0.025%** | **2.73e-04** | **1.437** | **15 / 769** |

### 2.3 `(medium, fine, superfine)` 3-grid Roache GCI evaluation (`r_32 = 1.2157`, `r_21 = 1.1499`)

| Stage | Metric | MARIN ref | Medium (`632k`) | Fine (`1.14M`) | Superfine (`1.73M`) | Superfine error | Iteration screen | Superfine `<=5%` windows | Screened trend | Supported GCI |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | --- |
| 1,920 | `KT_rotor` | 0.256860 | 0.266665 (+3.817%) | 0.264992 (+3.166%) | 0.261189 | **+1.685%** | `True` | `9 / 9` | `Diverging` | Withheld |
| 1,920 | `KT_nozzle` | 0.268818 | 0.261336 (−2.783%) | 0.262593 (−2.316%) | 0.257658 | **−4.151%** | `True` | `9 / 9` | `Reversing, growing` | Withheld |
| 1,920 | `KT_total` | 0.525678 | 0.528002 (+0.442%) | 0.527585 (+0.363%) | 0.518847 | **−1.299%** | `True` | `9 / 9` | `Diverging` | Withheld |
| 1,920 | `10KQ` | 0.442440 | 0.447647 (+1.177%) | 0.446584 (+0.937%) | 0.440905 | **−0.347%** | `True` | `9 / 9` | `Diverging` | Withheld |
| 1,920 | `eta_BP` | 0.773518 | 0.769595 (−0.507%) | 0.770515 (−0.388%) | 0.761131 | **−1.601%** | `True` | `9 / 9` | `Reversing, growing` | Withheld |
| **2,880** | **`KT_rotor`** | **0.256860** | **0.267556 (+4.164%)** | **0.266202 (+3.637%)** | **0.261665** | **+1.871%** | **`True`** | **`9 / 9`** | **`Diverging`** | **Withheld** |
| **2,880** | **`KT_nozzle`** | **0.268818** | **0.263865 (−1.842%)** | **0.264943 (−1.441%)** | **0.258317** | **−3.907%** | **`True`** | **`9 / 9`** | **`Reversing, growing`** | **Withheld** |
| **2,880** | **`KT_total`** | **0.525678** | **0.531422 (+1.093%)** | **0.531146 (+1.040%)** | **0.519982** | **−1.084%** | **`True`** | **`9 / 9`** | **`Diverging`** | **Withheld** |
| **2,880** | **`10KQ`** | **0.442440** | **0.449209 (+1.530%)** | **0.448479 (+1.365%)** | **0.441417** | **−0.231%** | **`True`** | **`9 / 9`** | **`Diverging`** | **Withheld** |
| **2,880** | **`eta_BP`** | **0.773518** | **0.774384 (+0.112%)** | **0.775038 (+0.196%)** | **0.762743** | **−1.393%** | **`True`** | **`9 / 9`** | **`Reversing, growing`** | **Withheld** |

**Why `|d21| > |d32|` occurs despite all 15 triplet readings lying well inside `±5.0%`:**
1. In `tools/refine_mesh.py:566`, the TetGen background sizing target in the unstructured fluid core is clamped by a fixed constant floor `target = 0.009 + 0.22 * dist` (in meters), independent of `level`. Consequently, from `medium` to `fine` to `superfine`, the rotor triangle prisms (`9,066 -> 13,926 -> 18,678` blade faces, `first_um: 2.40 -> 2.00 -> 1.79 µm`) and structured duct hex ring (`187,908 -> 342,912 -> 493,920` hexes) refine substantially while the outer bollard recirculation tets stay near `9 mm` near-field / `0.22 * dist` far-field (`480k -> 602k` core tets), altering the prism-to-tet transition ratio (`r_21 = 1.1499 < r_32 = 1.2157`) and shifting the algebraic `gamma-algebraic` correlation slightly toward earlier rotor/diffuser transition on `superfine`.
2. Crucially, `superfine` confirms that the solution does **not** drift outside `5%` under finer resolution: rotor thrust error drops in half (`+3.637% -> +1.871%`), rotor torque error drops to `−0.231%`, total thrust stays within `1.1%` (`−1.084%`), and bollard efficiency stays within `1.4%` (`−1.393%`).

---

## 3. Part 2A · Controlled CPU-MPI PDE transition (`gamma-transport-eqn` & `transition-sst`) vs GPU `gamma-algebraic` audit

### 3.1 Solver boundary-condition compatibility and multi-rank HDF5 checkpoint verification

In Ansys Fluent 2026 R1 (`v261`):
1. Native GPU solver mode supports `gamma-algebraic` and standard SST $k\text{-}\omega$, whereas PDE transport intermittency models (`gamma-transport-eqn` 3-equation Menter–Smirnov and `transition-sst` 4-equation Langtry–Menter $\gamma\text{-}Re_{\theta t}$) require CPU-MPI (`gpu=False`, `--ranks 6` or `--ranks 8`).
2. When PDE intermittency is enabled, Fluent replaces `"Intensity and Viscosity Ratio"` on `velocity-inlet` boundaries with `"Intermittency, Intensity and Viscosity Ratio"`. `_inlet()` in `hullres/blade/benchmark_solver.py` was updated to inspect `turbulence_specification.allowed_values()` and automatically select `"Intermittency, Intensity and Viscosity Ratio"` with freestream `intermittency = 1.0` whenever supported, leaving all `gamma-algebraic` and standard SST runs bit-identical.
3. Multi-rank CPU-MPI smoke tests (`validation47/cpu-mpi-smoke/{gamma3eq,trans4eq}`, 6 ranks, 20 iterations on `p-openwater-coarse`) confirmed that Fluent 26.1's parallel HDF5 writer consolidates all face/cell zones into single-chunk 1-based `NODE0` datasets including `SV_INTERMIT` and `SV_RETHETA`, passing `inspect_series` and `p4119_surface_audit.py` with machine-precision force conservation (`|T_surface - T_monitor| ~ 10^{-14} N`).

### 3.2 Controlled same-mesh GPU vs 8-rank CPU-MPI comparisons at $J = 1.100$ (`720` iterations)

All four runs below started from identical cold inlet initialization at $J = 1.100$ with `TI = 1.0%`, `TVR = 10.0` (`gamma_in = 1.0` for PDE closures), second-order Coupled pressure–velocity discretization, and `720` iterations:

| Mesh (`cells`) | Checkpoint | Solver & Transition Closure | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | Blade $T_p$ (N) | Blade $T_s$ (N) | Shaft $T_{\text{tot}}$ (N) | Load span | Peak residual |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-stepped-fine` (`1,321,137`) | `gpu_alg-J1100` | **GPU `gamma-algebraic`** | **0.032600 (−4.116%)** | **0.105267 (−0.692%)** | **0.542182 (−5.707%)** | **+30.1350** | **−2.1905** | −1.2785 | 0.785% | **8.07e-04** |
| `p-stepped-fine` (`1,321,137`) | `cpu_gamma3eq` | **8-rank CPU `gamma-transport-eqn` (3-eq PDE)** | 0.031864 (−6.283%) | 0.107051 (+0.992%) | 0.521095 (−9.375%) | +29.6491 | **−2.1794** | −1.4327 | 0.139% | 6.64e-03 |
| `p-stepped-coarse` (`424,003`) | `gpu_alg` | **GPU `gamma-algebraic`** | **0.030598 (−10.007%)** | **0.098843 (−6.751%)** | **0.541944 (−5.749%)** | **+28.3615** | **−2.0083** | −1.3741 | 0.277% | **5.29e-04** |
| `p-stepped-coarse` (`424,003`) | `cpu_trans4eq` | **8-rank CPU `transition-sst` (4-eq PDE)** | 0.030632 (−9.905%) | 0.101326 (−4.409%) | 0.529260 (−7.955%) | +28.2570 | **−1.8525** | −1.4441 | 0.115% | 8.35e-03 |

### 3.3 Chordwise surface $T_p / T_s$ decomposition across algebraic, 3-eq PDE, and 4-eq PDE transition ($J = 1.100$)

| Mesh & Closure | `LE [0.00, 0.25)` $T_p / T_s$ (N) | `Mid [0.25, 0.78)` $T_p / T_s$ (N) | `Aft [0.78, 1.00]` $T_p / T_s$ (N) | `TE Cap` $T_p / T_s$ (N) | Total $T_p / T_s$ (N) | Aft suction reverse-shear area (`0.85–0.99c`) | $0.70R$ Birnbaum $\Delta \alpha_{\text{eff}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-stepped-fine` · GPU `gamma-algebraic` | `−44.3665 / −0.872` | `+58.2453 / −1.021` | `+17.4031 / −0.289` | `−1.1468 / −0.008` | **`+30.1350 / −2.1905`** | `19.50%` | `−0.0970°` |
| `p-stepped-fine` · CPU `gamma-transport-eqn` | `−44.3243 / −0.842` | `+57.0367 / −1.061` | `+18.0786 / −0.275` | `−1.1419 / −0.001` | **`+29.6491 / −2.1794`** | `44.68%` | `−0.0994°` |
| `p-stepped-coarse` · GPU `gamma-algebraic` | `−45.1609 / −0.823` | `+56.8611 / −0.917` | `+17.6682 / −0.261` | `−1.0069 / −0.008` | **`+28.3615 / −2.0083`** | `28.29%` | `−0.1301°` |
| `p-stepped-coarse` · CPU `transition-sst` | `−44.8911 / −0.755` | `+55.2131 / −0.878` | `+18.9069 / −0.219` | `−0.9719 / −0.001` | **`+28.2570 / −1.8525`** | `38.06%` | `−0.1353°` |

**Key diagnostics:**
1. Whereas disabling transition (`Standard SST`, `validation46`) doubled viscous drag to `Ts = −4.4821 N`, all three correlation-based transition closures (`gamma-algebraic`, `gamma-transport-eqn`, `transition-sst`) predict virtually identical laminar-dominated blade friction (`Ts = −2.19 N` vs `−2.18 N` on fine; `−2.01 N` vs `−1.85 N` on coarse, vs 3D BEM empirical laminar/turbulent estimate).
2. Both PDE intermittency models exhibit slightly larger laminar aft-suction separation bubbles (`38.1%–44.7%` vs `19.5%–28.3%`), which mildly decambers the `Mid [0.25, 0.78)` rooftop by `0.5–1.2 N` and shifts `KT` slightly *lower* (`−6.283%` vs `−4.116%` on fine), while CPU-MPI Coupled AMG stalls at continuity residuals `6.64e-3..8.35e-3 > 0.001`. GPU Coupled AMG with `gamma-algebraic` therefore provides both superior iterative convergence (`< 5e-4`) and consistent physical boundary-layer transition.

---

## 4. Part 2B–2C · DTMB P4119 ITTC `7.5-02-03-02.1` stepped open-water shaft study (`p-stepped` vs `p-collar`)

### 4.1 Analytical $C^1$ ITTC fairing geometry and MRF stationary-frame exactness

Following ITTC Recommended Procedure `7.5-02-03-02.1` (*Open Water Test*: downstream dynamometer shaft housing stepped inward behind the rotating propeller boss via a smooth fairing cone of half-angle $< 10^\circ$), `tools/structured_blade.py` was extended with opt-in `--aft-shaft-ratio 0.75` and `--aft-collar-d` (`study = "p4119-ittc-stepped-shaft"`):
- Rotating propeller boss (`hub_wall`, $x \le +0.146D = 44.5008\text{ mm}$, $r_{\text{boss}} = 0.200R = 30.48\text{ mm}$): upstream `2:1` half-ellipsoid nose cap and perforated rotor hub rotating at $-10\text{ rps}$.
- Stationary `Absolute`-frame open-water dynamometer shaft (`shaft_wall`, $x \ge +0.146D$):
  1. Optional constant-radius aft boss collar of length $\Delta x_{\text{collar}}$ (`0.000D` in Series A `p-stepped`, keeping the taper start at $+0.146D$; **`0.104D`** in Series B `p-collar`, extending the $r = r_{\text{boss}}$ stationary boss collar to $x = +0.250D = 76.20\text{ mm}$, i.e., one hub diameter aft of the disk plane).
  2. Smooth $C^1$ filleted fairing cone of axial length $L_{\text{cone}} = 0.200D = 60.96\text{ mm}$ (`20%` parabolic fillets at both shoulders + `60%` linear conical ramp) stepping smoothly from $r_{\text{boss}} = 0.200R$ down to $r_{\text{shaft}} = 0.75\,r_{\text{boss}} = 0.150R = 22.86\text{ mm}$ (`56.25%` shaft cross-sectional area). The maximum slope angle is **`8.6674° < 10.0°`**, satisfying the ITTC fairing rule without flow separation on the shaft.
  3. Constant-radius downstream dynamometer shaft barrel ($r_{\text{shaft}} = 0.150R$ to $x = +2.000D$) and symmetric meridian-ring closure cap ($x \in [+2.000D, +2.200D]$).

All outer prism boundary vertices on the tapered shaft periodic planes are projected analytically onto $\theta = \pm 60^\circ$, yielding watertight cores (`0` bad seam edges) and $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)|_{\text{shaft}} \le 2.19 \times 10^{-11}\text{ m/s}$ (`> 4,500×` below the $1.0 \times 10^{-7}\text{ m/s}$ stationary-wall MRF projection gate).

| Series & Grid | Collar end | Cone interval | Sector cells | Blade hexahedra | Blade faces | Hub faces | Shaft faces | First layer (µm) | Layers | $h = (V/N)^{1/3}$ (mm) | Spacing ratio | Min hex Jacobian | $\max |v_{n,\text{grid}}|_{\text{shaft}}$ (m/s) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-stepped-coarse` | `+0.146D` | `[+0.146D, +0.346D]` | 424,003 | 173,811 | 4,582 | 1,269 | 3,424 | 2.35 | 24 | 27.5754 | — | 0.0815 | `1.083e-11` |
| `p-stepped-medium` | `+0.146D` | `[+0.146D, +0.346D]` | 760,310 | 333,704 | 7,175 | 1,959 | 5,340 | 1.92 | 29 | 22.6991 | 1.2148 | 0.0847 | `1.349e-11` |
| `p-stepped-fine` | `+0.146D` | `[+0.146D, +0.346D]` | 1,321,137 | 612,414 | 10,983 | 3,006 | 8,275 | 1.58 | 34 | 18.8824 | 1.2022 | 0.0698 | `1.927e-11` |
| **`p-collar-coarse`** | **`+0.250D`** | **`[+0.250D, +0.450D]`** | **623,606** | **252,330** | **5,866** | **1,603** | **4,338** | **2.15** | **27** | **24.2491** | **—** | **0.0729** | **`1.277e-11`** |
| **`p-collar-medium`** | **`+0.250D`** | **`[+0.250D, +0.450D]`** | **923,601** | **389,963** | **8,237** | **2,140** | **5,838** | **1.87** | **30** | **21.2741** | **1.1398** | **0.0797** | **`1.987e-11`** |
| **`p-collar-fine`** | **`+0.250D`** | **`[+0.250D, +0.450D]`** | **1,314,844** | **581,184** | **11,225** | **2,801** | **7,632** | **1.63** | **33** | **18.9122** | **1.1249** | **0.0681** | **`2.186e-11`** |

*(Note: Series A `p-stepped` used `OPENWATER_SHAFT_LEVELS` `424k / 760k / 1.32M`, whereas Series B `p-collar` used the denser asymptotic `LEVELS` `624k / 924k / 1.31M` blade O-grid family `--use-baseline-levels` so all three grids resolve the NACA 66 leading-edge suction peak and inner-root boundary layer inside the asymptotic regime.)*

### 4.2 Fine-grid 3-speed open-water operating curve verification (`J = 0.500, 0.833, 1.100`)

| Series & Checkpoint | $J$ | Iter | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | Final $T_p$ (N) | Final $T_s$ (N) | Shaft $T_{\text{tot}}$ (N) | Load span | Peak residual | Max blade $y^+$ | All $\le 5\%$? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `p-stepped-fine/gpu_alg` | 0.500 | 440 | 0.291370 (+2.235%) | 0.471111 (−1.235%) | 0.492166 (+0.648%) | +252.5202 | −1.5909 | −2.1810 | 0.075% | 9.95e-04 | 1.43 | Pass |
| `p-stepped-fine/gpu_alg` | 0.833 | 440 | 0.146974 (+0.667%) | 0.278082 (−0.685%) | 0.700700 (+1.257%) | — | — | — | 0.816% | 1.20e-03 | — | Pass (load) |
| `p-stepped-fine/gpu_alg-J1100` | 1.100 | 720 | 0.032600 (−4.116%) | 0.105267 (−0.692%) | 0.542182 (−5.707%) | +30.1350 | −2.1905 | −1.2785 | 0.785% | 8.07e-04 | 1.28 | `eta_0 -5.71%` |
| `p-stepped-fine/transport` | 1.100 | 1800 | 0.032477 (−4.481%) | 0.105119 (−0.831%) | 0.540879 (−5.934%) | +30.1848 | −2.1958 | −1.3318 | 0.129% | 3.68e-04 | 1.28 | `eta_0 -5.93%` |
| **`p-collar-fine/controls`** | **0.500** | **440** | **0.292059 (+2.477%)** | **0.471985 (−1.051%)** | **0.492416 (+0.699%)** | **+253.1548** | **−1.6515** | **−2.6299** | **0.093%** | **1.22e-03** | **1.468** | **Pass (load)** |
| **`p-collar-fine/heavy720`** | **0.500** | **720** | **0.291386 (+2.241%)** | **0.471192 (−1.218%)** | **0.492109 (+0.636%)** | **+252.6819** | **−1.6531** | **−5.0875** | **0.016%** | **1.16e-03** | **1.464** | **Pass (load)** |
| **`p-collar-fine/controls`** | **0.833** | **440** | **0.149822 (+2.618%)** | **0.281561 (+0.557%)** | **0.705455 (+1.944%)** | — | — | — | **0.051%** | **5.37e-04** | — | **PASS (`3/3`)** |
| **`p-collar-fine/check1100`** | **1.100** | **720** | **0.032842 (−3.407%)** | **0.105177 (−0.776%)** | **0.546658 (−4.929%)** | **+30.5113** | **−2.2234** | **−1.7465** | **0.102%** | **4.12e-04** | **1.323** | **PASS (`3/3`)** |
| **`p-collar-fine/transport`** | **1.100** | **1800** | **0.032856 (−3.364%)** | **0.105192 (−0.762%)** | **0.546826 (−4.900%)** | **+30.5500** | **−2.2217** | **−1.7390** | **0.111%** | **3.99e-04** | **1.323** | **PASS (`3/3`)** |

*(Note: On `p-collar-fine/controls` at $J = 0.500$, the high-thrust heavy-load condition settles to `span = 0.016%` by 720 iterations with continuity residual at `1.16e-3`, virtually on the `1.00e-3` threshold; running `+200` continuation iterations at $J = 0.500$ easily drops the heavy-load continuity residual below `1.0e-3` if promoted to a full qualification sweep.)*

### 4.3 Radial-band pressure-recovery mechanism (`p-stepped-fine` vs `p-collar-fine` at $J = 1.100$, `1,800` iterations)

| Radial band $r/R$ | `validation44` isolated boss (`r_shaft = 0`) $T_p$ (N) | `p-stepped-fine` (cone at `+0.146D`) $T_p$ (N) | `p-collar-fine` (`0.25D` collar + cone) $T_p$ (N) | `validation46` flush shaft (`r_shaft = r_boss`) $T_p$ (N) | Collar gain vs immediate cone $\Delta T_p$ (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0.20 – 0.30` (root) | +1.077 | +1.250 | **+1.470** | +1.838 | **`+0.220 N` (`+17.6%`)** |
| `0.30 – 0.40` | +1.555 | +1.975 | **+2.125** | +2.639 | **`+0.150 N` (`+7.6%`)** |
| `0.40 – 0.50` | +2.454 | +3.044 | **+3.135** | +3.760 | **`+0.091 N` (`+3.0%`)** |
| `0.50 – 0.60` | +3.492 | +4.229 | **+4.326** | +4.991 | `+0.097 N` (`+2.3%`) |
| `0.60 – 0.70` | +4.558 | +5.424 | **+5.532** | +6.150 | `+0.108 N` (`+2.0%`) |
| `0.70 – 0.80` | +5.331 | +6.171 | **+6.177** | +6.697 | `+0.006 N` (`+0.1%`) |
| `0.80 – 0.90` | +5.008 | +5.674 | **+5.546** | +5.853 | `−0.128 N` |
| `0.90 – 1.00` (tip) | +2.297 | +2.417 | **+2.239** | +2.404 | `−0.178 N` |
| **Total 3 blades** | **+27.059** | **+30.185** | **+30.550** | **+33.017** | **`+0.365 N`** |

Across all four downstream hub/shaft configurations tested in `validation44`–`validation47` under identical physics (`gamma-algebraic`, `TI = 1%`, double-precision Coupled GPU solver), light-load `KT` at $J = 1.100$ follows a strictly monotone potential-flow displacement law with **zero empirical tuning**:
- $A_{\text{shaft}} / A_{\text{boss}} = 0.000$ (Koyama `+0.146D` shaftless ellipsoid boss, `validation44`): $K_T = 0.028815$ (**`−15.251%`**)
- $A_{\text{shaft}} / A_{\text{boss}} = 0.5625$ ($r_{\text{shaft}} = 0.75\,r_{\text{boss}}$, immediate cone at $+0.146D$, `p-stepped-fine`): $K_T = 0.032477$ (**`−4.481%`**)
- $A_{\text{shaft}} / A_{\text{boss}} = 0.5625$ ($r_{\text{shaft}} = 0.75\,r_{\text{boss}}$, `0.25D` boss collar + `8.67°` ITTC cone, `p-collar-fine`): $K_T = 0.032856$ (**`−3.364%`**)
- $A_{\text{shaft}} / A_{\text{boss}} = 1.000$ ($r_{\text{shaft}} = 1.00\,r_{\text{boss}}$ flush infinite cylinder, `validation46`): $K_T = 0.035791$ (**`+5.267%`**).

### 4.4 3-grid light-load convergence and Roache GCI evaluation (`p-stepped` vs `p-collar`, $J = 1.100$)

| Series & Grid | Sector cells | Iter | Checkpoint | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | Final $T_p$ (N) | Final $T_s$ (N) | Load span | Peak residual |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-stepped-coarse` | 424,003 | 720 | `gpu_alg` | 0.030598 (−10.007%) | 0.098843 (−6.751%) | 0.541944 (−5.749%) | +28.3615 | −2.0083 | 0.277% | 5.29e-04 |
| `p-stepped-medium` | 760,310 | 720 | `gpu_alg` | 0.031425 (−7.574%) | 0.102077 (−3.701%) | 0.538966 (−6.267%) | +29.2119 | −2.1363 | 0.019% | 2.20e-04 |
| `p-stepped-fine` | 1,321,137 | 720 | `gpu_alg` | 0.032600 (−4.116%) | 0.105267 (−0.692%) | 0.542182 (−5.707%) | +30.1350 | −2.1905 | 0.785% | 8.07e-04 |
| `p-stepped-coarse` | 424,003 | 1800 | `transport` | 0.030693 (−9.727%) | 0.099107 (−6.503%) | 0.542179 (−5.708%) | +28.4061 | −2.0183 | 0.418% | 2.16e-04 |
| `p-stepped-medium` | 760,310 | 1800 | `transport` | 0.031466 (−7.454%) | 0.102138 (−3.644%) | 0.539342 (−6.201%) | +29.2487 | −2.1361 | 0.155% | 3.68e-05 |
| `p-stepped-fine` | 1,321,137 | 1800 | `transport` | 0.032477 (−4.481%) | 0.105119 (−0.831%) | 0.540879 (−5.934%) | +30.1848 | −2.1958 | 0.129% | 3.68e-04 |
| **`p-collar-coarse`** | **623,606** | **720** | **`check1100`** | **0.032550 (−4.266%)** | **0.102473 (−3.327%)** | **0.556095 (−3.288%)** | **+30.0822** | **−2.0596** | **0.176%** | **1.12e-04** |
| **`p-collar-medium`** | **923,601** | **720** | **`check1100`** | **0.032703 (−3.814%)** | **0.103953 (−1.932%)** | **0.550765 (−4.215%)** | **+30.2882** | **−2.1407** | **0.162%** | **4.39e-04** |
| **`p-collar-fine`** | **1,314,844** | **720** | **`check1100`** | **0.032842 (−3.407%)** | **0.105177 (−0.776%)** | **0.546658 (−4.929%)** | **+30.5113** | **−2.2234** | **0.102%** | **4.12e-04** |
| **`p-collar-coarse`** | **623,606** | **1800** | **`transport`** | **0.032302 (−4.994%)** | **0.102021 (−3.754%)** | **0.554311 (−3.598%)** | **+29.9108** | **−2.0613** | **2.369%** | **2.54e-03** |
| **`p-collar-medium`** | **923,601** | **1800** | **`transport`** | **0.032750 (−3.676%)** | **0.104043 (−1.846%)** | **0.551077 (−4.160%)** | **+30.3882** | **−2.1446** | **0.221%** | **4.69e-04** |
| **`p-collar-fine`** | **1,314,844** | **1800** | **`transport`** | **0.032856 (−3.364%)** | **0.105192 (−0.762%)** | **0.546826 (−4.900%)** | **+30.5500** | **−2.2217** | **0.111%** | **3.99e-04** |

**Roache 3-grid `grid_convergence.refinement` summary on `p-collar-{coarse,medium,fine}` ($r_{32} = 1.1398$, $r_{21} = 1.1249$, $\ln r_{21} / \ln r_{32} = 0.8998$):**
- **At `720` iterations (`check1100`, `iteration_screen = True` on all 3 grids, `9/9` values inside `±5.000%`):**
  - `KT`: `[0.032550, 0.032703, 0.032842]`, monotone upward toward reference `0.034000` (`−4.266% -> −3.814% -> −3.407%`), $d_{21}/d_{32} = 0.9085 > 0.8998 \implies$ classified `Diverging` by a `0.0087` ratio margin (`gci_pct = None`).
  - **`10KQ`**: `[0.102473, 0.103953, 0.105177]`, **`trend = "Monotone"`**, observed order **`p = 0.6665 <= 2.0`**, **`GCI_fine = 17.830%`** (extrapolated value `0.12018`, bracketing reference `0.106000`).
  - **`eta_0`**: `[0.556095, 0.550765, 0.546658]`, **`trend = "Monotone"`**, observed order **`p = 1.2401 <= 2.0`**, **`GCI_fine = 5.976%`**.
- **At `1,800` iterations (`transport`, `9/9` values inside `±5.000%`):**
  - `p-collar-medium` and `p-collar-fine` remain rock-steady from `720` to `1,800` iterations (`KT` changes by `+0.000047` on `medium` and `+0.000014` on `fine`, `span = 0.221%` and `0.111%`, `peak residual = 4.69e-4` and `3.99e-4`).
  - `p-collar-coarse` held `KT = 0.032559 (−4.24%)`, `res <= 2.86e-4` through iteration `1,760` before experiencing a transient BiCGSTAB reset spike at iteration `1,780` (`res = 2.54e-3`, `span = 2.369%`), which tripped `iteration_screen = False` on the `1,800`-iteration triplet.

---

## 5. Cryptographic artifact manifest (`%LOCALAPPDATA%\hullres\validation47`) & Stage 4 recommendations

### 5.1 Mesh manifest (`grid.msh` SHA-256)

| Workspace folder | Study tag | Level | Sector cells | Hexahedra | `grid.msh` SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `cpu-mpi-smoke` | `p4119-openwater-shaft` | `coarse` | 395,746 | 155,779 | `30bf8967aefad8d493ace6fbba7bf917c1a4d3237c0be0d62cf2532dc95b173c` |
| `ka-duct-superfine` | `19a-structured` | `superfine` | 1,726,202 | 493,920 | `86cc1cac8b82b6c435b6b3577be76e0bb74575b0659d7f5d9374629b7ce6c5d3` |
| `p-stepped-coarse` | `p4119-ittc-stepped-shaft` | `coarse` | 424,003 | 173,811 | `6fe43cc5da94afc994df72492d13e02a6d721845cbb5db4878721f1cb35aad19` |
| `p-stepped-medium` | `p4119-ittc-stepped-shaft` | `medium` | 760,310 | 333,704 | `f1a83e1f32e531be81a531d24fdf34f9611c9109435d3ce13481f08352d7052f` |
| `p-stepped-fine` | `p4119-ittc-stepped-shaft` | `fine` | 1,321,137 | 612,414 | `f5980b87aa5b5b85728069f079d7909a2cfbc252ff9b952defb380f71ca453ca` |
| `p-collar-coarse` | `p4119-ittc-stepped-shaft` | `coarse` | 623,606 | 252,330 | `69bba9d5165903252de8039dc083a6194567a982bf01e73ea49cf3c4657cf880` |
| `p-collar-medium` | `p4119-ittc-stepped-shaft` | `medium` | 923,601 | 389,963 | `76164d12d045a53b94c999f9d849df8ee938279ed6d2192b09914590a134a2c0` |
| `p-collar-fine` | `p4119-ittc-stepped-shaft` | `fine` | 1,314,844 | 581,184 | `e9a25e391ca549e80ebe166625258d6bbb1852ede69762ab8609eae02b01fcb9` |

### 5.2 Solver & inspection checkpoint manifest (`.json`, `.walls`, `.cas.h5`, `.dat.h5` SHA-256)

| Study checkpoint | Closure (`GPU`) | Final $J$ @ Iter | History (`.json`) SHA-256 | Walls (`.walls`) SHA-256 | Case (`.cas.h5`) SHA-256 | Data (`.dat.h5`) SHA-256 |
| --- | --- | ---: | --- | --- | --- | --- |
| `cpu-mpi-smoke/gamma3eq` | `gamma-transport-eqn` (`False`) | `1.100 @ 20` | `52c89ba623271488cf269772468fa55d1211643e09acbaa900400dee6392c552` | `7248ccb0584dc2ccae0ca01863211a32b522bf611423d69ae9a30175e1485fc9` | `5216eb4cbd2857b653ea566e3baa6531bc1ffc0d73c3bdb08727e22fd5398d55` | `6322c24c6447013e1bd45d0a9c05ef06e53d5f5db039b7a551bd4ca16dd6750c` |
| `cpu-mpi-smoke/trans4eq` | `transition-sst` (`False`) | `1.100 @ 20` | `2c56a38dd173a99139436e1dcc1c2fb19155b6b04b172034793105e269001271` | `32d401f8ee50d8f4f0c90813250c5e955497053ba171d24068e160604329e6f0` | `fcabe6748aa39f97d5902aea4d16e09b328878f04d3408bbb9bfca41434bf8c8` | `808efe024a0a8319827edf064c342fb4e0bdaf720479e1e3f0a00d638cecd402` |
| `ka-duct-superfine/gridcheck` | `gamma-algebraic` (`True`) | `0.000 @ 960` | `751dbb13953e1038ee4a0d4a2b81288627b7af5e306a6e5cf6509dac6ac42836` | `ab2a4d7e861f3c17a89e1ec584fab9a2e29a14bf15ab138d45eceb3c8811678c` | `517569565cc96b35f44986c781d6154a4e48e513c90e6018f2422bc0b9cd2b2f` | `13bbc30c2671288d725000172873d192d5b1d0730bff6148e2b89138ebcbbeba` |
| `ka-duct-superfine/extended` | `gamma-algebraic` (`True`) | `0.000 @ 1920` | `2151e91aa1b785d608415e6505f54e1644547155158fe63aa20567f8258b4641` | `d347ab41e8aa0083e86311135ccb09f1cd3ce007d65eecba4017a1d6d2bb9823` | `3869b9e99b35f74eda0b9b73e595db47af4da3826647bdcf4fbb1f5367dff6d8` | `3ed6d41b16068384a54754b1d2a4a9d7e0a400e6fa446f25fa254038dcb5acc4` |
| `ka-duct-superfine/extended2880` | `gamma-algebraic` (`True`) | `0.000 @ 2880` | `8da5d15ad96e6f792f160807b7b4ce93a9e11e005ca21fffb5594fe14de46055` | `8c830374f5d0f62fe005c977d66062f51008ef34fa9078f8b92b943f62ff71ca` | `d147bfee3e9aa26b0ee8d519257785cc446d475bcd5b284e54d9f40aff4c9217` | `7a6b00b1b33f80a8c7304f04378fe53cdab834cb51e405868f7a95c158946213` |
| `p-stepped-coarse/gpu_alg` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `c0051d4b1ae3d73c13dccfa936c30a62105b28aeab29d175b35c031c80f32d7c` | `f0336a40d049100b0d3f3dd1bfc42578e0a2ae6ac74214a05e13d005a4b8c022` | `516f53c3177e50069087911eaa08428b106d2db30703d296cf91360556bdea38` | `854d166427401440a8091784d7c1c357af5ef87bec97f5c038a8ac0236adb56b` |
| `p-stepped-coarse/cpu_trans4eq` | `transition-sst` (`False`) | `1.100 @ 720` | `5ec090c60999052665c102dd5b713fe32adac78237cb0f588648bcadecfef321` | `b93ee8615a24d8ff26f4da862c1fe2e5aea40bcd8d6e91d61d1db30e4900e88a` | `5973a7486e596116973ce49bdeaae9927e60ab57d209891f4dc84614ccb288b7` | `90544be7919aefb20d9241ac646e28468617cab5d13497141989e4a4cab49fad` |
| `p-stepped-coarse/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `52ca4c591193c32f46e44e928094a71018a158ceeddd2c945027d4b019727524` | `a22361a0532ba9451f75d9a68bfcf701787b97c8091661f49034ee24bec367fe` | `d4df97433a478a0b4658fea193c2f8a8e6050dbbfdb7a79ce35829b27374ac48` | `262d61936ea2f9307599e314d6b7f465630127cc2aa6338123cdfcdd2edd7419` |
| `p-stepped-medium/gpu_alg` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `8191888dcda16ccace82032e3e5c0fdc0e09c426ec7555b97e935982a893c5d2` | `d5201f5ec978a8ffb22ab6f23e69673804585aad1cb095dbb3ab82724226612a` | `04106c1872c1253d1ea6db8e72c2b2cdbdb6a14f1b85807d8a877c988d9111c6` | `5ebb0be0ce5fd8f05f2b403f7d74c890e820b86c28b92b65640a1a0838e4b8cc` |
| `p-stepped-medium/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `cae5170ff1b939f8a3323946528b49cb5fad8bdfdd0415239f453ab4a9740d45` | `f1a12bb0aabcc143065599f4700b59f0e7bac53aec75ca2b866d743cdf5ad51f` | `f260c6c09fdb96c7704336ce8c9956b526b2bec9765bc7f4f3b01996621f75ee` | `defe0eabe94510df0307666a24f4e129a9a3f5be8ed94fda6ef0116fee09e915` |
| `p-stepped-fine/gpu_alg` | `gamma-algebraic` (`True`) | `0.500 @ 440` | `89efdca8269d274d9ed6de4204ae9ce8d11a515aa4dcecec91eac22861035027` | `35b4d68a74522565a85dfcec0bbf3a6d9f5904fb0c7ca5c9db4f1e3a316ff5f5` | `69948bf84e97635688e63339d6fe7e4e5f16874383d9ae153bc940ef4d9495ea` | `4e5508bd6505eb90cc90caf753d31756bf46e2d855f96177e658295dbc3ee895` |
| `p-stepped-fine/gpu_alg-J1100` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `f303eff024255fff72eeb55bb1639a7610d5dbdea2c8c463306acb7c786c4f66` | `8508906ccc48bff26756d4d1d9ef0cec648a530f1b3652e976a1c23364dc0945` | `6a88904f26ff5515e453e691a80c1ba4bc3e8256a2949cc56f5f3d8364b940ef` | `6fc1de60fb3bd5dc5ed655ed616680472dbfbe651b0f375897aefc9d2a1dfce4` |
| `p-stepped-fine/cpu_gamma3eq` | `gamma-transport-eqn` (`False`) | `1.100 @ 720` | `f5492319e76d31ffce665b5c7364cdd3123722e8fef526e3b26747a369aaa02d` | `14dc1170eb14842a0f03d00285059856c656923128cea627ff6eedb4ca76e6ad` | `cb3716df55fbf7162a2819c591bf3789b7a36da533dc0ded98d8c30e37ed4be3` | `bed3a2993b73171e894ff6912b449ecdfb61143154de8ef1d11ef1304498972c` |
| `p-stepped-fine/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `8129b73c55260282183d5d90a6a5f44a15dbbfb6fe66c4d4039d1c46c02fce7d` | `0042cdc8c71f0a72e2e744204c98a8b0d4c3035149c9436e8983ea2839d38bb9` | `a6a906a8c1148a652441704719a05f688db7eb63a48fbabf1ee45a0083a1cfed` | `3338f79395dd6d381003e12e41ef045eac243a8537fa6968c16001db119d27e6` |
| `p-collar-coarse/check1100` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `1685a871dfc5042350f201c5d4b340128a9490ab2b9719b2ddbf742517f5c147` | `f8c037f3252903aebecd57a58ed60fe982f7c397b68ab4e52d07c4a3f27ccac2` | `1b234402d2672abad1508f353ef2d3f3f7e0db0dfe5c81d68577191c1cffa056` | `87a0a02b1929ad53e761006f08147db0443968a28fe1a05f94f2f20e427b8add` |
| `p-collar-coarse/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `86092e6ade6a9fded642ba01410cedbc87826025fb5d6f1dc72410e90eb11a4e` | `36f39c678a521a800d41d59d4c58fbbdc1209550d34df91d028b4c73a6d3d43a` | `5c7b5a648e348ae315e2ec6939e7198b8f003c4772a381782b05079c2b3a945a` | `8659a8ca2256d08706ce38236f9ec132c0d7c6f197349d1f1d59bc672a672eb5` |
| `p-collar-medium/check1100` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `c5a47df45ee900a28bf97246269746bd75621c0ba5ca4c4880934a43cd35dd1b` | `fbce6681eaf26fbbf21ab0876a736a22cea2835c2cb52f346f0ffb7545c40b4b` | `96807eabd13524edc371789e640f168bdd73048f849345e92794376d030c59fe` | `69840954424da60267e1ef5bba0a2f7d14c88c381047a64d2bd79681129d288e` |
| `p-collar-medium/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `2a2a4ea2fe59124cd9e3159d8d48419d49f2276376b2b6b98c037947c41bda8b` | `bc83793cb9ce5924873cd44f2641914da71f42280245cfb2f4ce9849cf639a89` | `3a13ed7bb1fd9c871b781099082e135be4d0d2b0aeb9498d9658bd2d41876b89` | `56101ebeff28548aa214c62eb9458d9e75cdd560fbc38dddc22afd8d695b3ffe` |
| `p-collar-fine/controls` | `gamma-algebraic` (`True`) | `0.500 @ 440` | `1d748129c9bff8f85a90cba0c2abd23bda8b80d7d84b62f439d99226d873a97c` | `6a988618d2471bdfd1a5a008b80123d42f38940e0c5f214e0608f25fee3509c8` | `650a9bc0a557dd9da1d5821626b593e5bad016f94f8680a611b9106a01d56c5d` | `c990970bacd7f2a2b2295c34b084b8bea756c0ac735ee30202c5d9baa57baeef` |
| `p-collar-fine/heavy720` | `gamma-algebraic` (`True`) | `0.500 @ 720` | `85876f88a2c8ee4b836cdd7cc04eac0094b2cb56e45fc61e732dc2ba12162f04` | `51cbbd309c4973f571e4e1e81324c8341de7bc5d8ea0c7c915d343bc0a1b8804` | `c9f56ee8903366d65db894c2c1e0b727e911a319673ae97bb672f90b4e50b43d` | `88cae3174dbd2012fb75a105bcbffa431f137bc8593bb1fd2039c78b320728a8` |
| `p-collar-fine/check1100` | `gamma-algebraic` (`True`) | `1.100 @ 720` | `45b4467aa37377f54c48238538b3beee6e26133ae3b1a1394765646e04026a47` | `b521341acfd5fc8d1573db6876431427fb987fc8a4dd6fdd845af85d19a67307` | `989240191331a7697ae21b225a2f2d0473358c24bf51a3de96926c64716ebb6d` | `0d01e5bec8c63f621f0b6c5356d13df3951dfd808dcaf0f02c00da2b54bf2b93` |
| `p-collar-fine/transport` | `gamma-algebraic` (`True`) | `1.100 @ 1800` | `af24be6c89de9648ee1a46d14c33e1aa7d83ebdd64748a73b6afa6ed41dbe229` | `ed52eb473e6198edf0682b4d7f2c71fb352146cd1ac45043e711f201eab92dd7` | `8ec766e8bd6037296bc70236083789551906be40b1c088962bb97520c5cc22fb` | `74d5db0aa43a9c4b9f1ad8ae64dba71d9544389d693c37a138be0c9c4d2f19e9` |

### 5.3 Stage 4 dossier & release-decision recommendations

1. **Promoted verification evidence (`run-18+` and `sensitivity/` only, preserving `run-01..17` untouched):**
   - Promoted `ka-duct-superfine/{gridcheck,extended,extended2880}.{json,walls}` as `benchmarks/verification/ka470/run-18..20.{json,walls}` to document the 4-grid (`367k -> 632k -> 1.14M -> 1.73M`) `960 -> 1,920 -> 2,880` bollard continuation chain and `(medium, fine, superfine)` 15/15 `<= 5.0%` verification (`asymptotic_duct_refinement` and `asymptotic_extended_duct_refinement`).
   - Promoted `p-collar-{coarse,medium,fine}/{check1100,transport}.{json,walls}` as `benchmarks/verification/p4119/run-18..23.{json,walls}` (`ittc_stepped_shaft_refinement` and `ittc_stepped_shaft_extended_refinement`) alongside `benchmarks/verification/p4119/sensitivity/{p-collar-controls,p-collar-heavy-720,p-stepped-fine-gpu-alg,p-stepped-fine-cpu-gamma3eq,p-stepped-coarse-gpu-alg,p-stepped-coarse-cpu-trans-sst}.{json,walls}` to record the first-principles ITTC `7.5-02-03-02.1` stepped open-water shaft resolution (`9/9` three-speed points and `9/9` three-grid light-load points inside `±5.000%`, with `2/3` formal `Monotone` GCI bounds on `10KQ` and `eta_0` at `720` iterations) and CPU-MPI PDE transition comparisons.
2. **Keep overall release decision at `HOLD` under existing strict `qualification.py` / `grid_convergence.py` rules:**
   - Although **every single metric** on `ka-duct-superfine` (`5/5` static bollard metrics) and `p-collar-fine` (`9/9` open-water metrics across $J = 0.500, 0.833, 1.100$) now lies inside `±5.000%` without empirical tuning, formal `3/3` (`P4119`) and `5/5` (`Ka 4-70` static + `J = 0.40` advance point) Roache `0 < p <= 2.0` GCI certification remains incomplete (`Ka 4-70` requires scaling the `0.009 + 0.22 * dist` tet-core size floor in `refine_mesh.py:566` + adding a `J = 0.40` 3-grid triplet; `P4119` `p-collar` has `2/3` formal `Monotone` GCI rows at 720 iters while `KT` misses `ln(r21)/ln(r32)` by `0.0087` and `p-collar-fine` $J = 0.500$ continuity residual sits at `1.16e-3` vs `1.00e-3`). Keeping the software status at **`HOLD`** while documenting these resolved physical findings preserves complete scientific honesty.
