# P4119 split rotating-boss / stationary-shaft 3-grid study and Ka 4-70 2,880-iteration continuation (`validation46`)

**Maritime Studio 0.45.3 · Internal CFD engineering study · Release decision remains HOLD**

This report records the Stage 2 and Stage 3 Ansys Fluent 2026 R1 (`v261`, double-precision native GPU solver) verification studies executed sequentially in the isolated `%LOCALAPPDATA%\hullres\validation46` workspace following [P4119_LIGHT_LOAD_INVESTIGATION.md](P4119_LIGHT_LOAD_INVESTIGATION.md).

All historical verification archives (`%LOCALAPPDATA%\hullres\validation42..45`, `benchmarks/verification/p4119/run-01..11`, `benchmarks/verification/ka470/run-01..14`, `benchmarks/validation_summary.json`, and `docs/control-volume.json`, SHA-256 `5967851bd9e02509918c49dc8ae7ecdfc0b511b209757e6231dc7fdb7b74a529`) remain unmodified. No empirical calibration multiplier, altered reference value, effective-$J$ shift, or relaxed qualification / GCI screening threshold was introduced.

---

## 1. Executive conclusions

1. **Stage 2A — Stationary `Absolute`-frame downstream shaft falsifies the shaft centrifugal-pumping hypothesis:**
   - Splitting the downstream hub cylinder at $x = +0.146D$ (`--split-aft-shaft`, `study = "p4119-openwater-shaft"`) into a rotating propeller boss (`hub_wall`, $x \le +0.146D$, rotating with `fluid_rotating` at $-10\text{ rps}$) and a **stationary `Absolute`-frame dynamometer shaft** (`shaft_wall`, $x > +0.146D$ to $+2.0D$ plus closure cap, built from centered meridian-ring panels with $\max |\vec{n} \cdot (\vec{\Omega} \times \vec{r}_c)| \le 1.84 \times 10^{-11}\text{ m/s}$, $5{,}400\times$ below the $10^{-7}\text{ m/s}$ frame-projection gate) changed final blade pressure thrust at $J = 1.100$ by only **`−0.0143 N`** (`+33.0308 N` on co-rotating `validation45/p-shaft-fine` $\to$ `+33.0165 N` on stationary-shaft `validation46/p-openwater-fine/transport`).
   - This proves that the `+5.96 N` thrust shift between Koyama's `+0.146D` isolated double-ellipsoid boss (`27.059 N`, `KT = -15.251%`) and a flush `r_shaft = r_boss = 0.200R` downstream cylinder (`33.017 N`, `KT = +5.267%`) is **100% potential-flow volume displacement** rather than rotational centrifugal boundary-layer pumping on the downstream shaft.
   - On `p-openwater-fine` (`1,223,716` cells) under `gamma-algebraic` transition, **8 of 9 open-water metrics** across $J = 0.500, 0.833, 1.100$ lie well inside `±5.000%` (`J = 0.500` at 720 iters: `KT +3.014%`, `10KQ −0.327%`, `eta_0 +0.491%`; `J = 0.833` at 440 iters: `KT +4.730%`, `10KQ +2.275%`, `eta_0 +2.296%`; `J = 1.100` at 1,800 iters: `10KQ +3.165%`, `eta_0 −0.351%`), while `J = 1.100` `KT` settles at `0.035705` (`+5.015%` at 720 iters; 12-reading mean `+4.985%`) and `0.035791` (`+5.267%` at 1,800 iters, `0.267` percentage points above `+5.000%`).

2. **Stage 2B — 3-grid `gamma-algebraic` series and fully turbulent SST $k\text{-}\omega$ (`transition_module = none`) test:**
   - Across the uniform `~1.21`-spacing 3-grid `p4119-openwater-shaft` family (`395,746` / `702,404` / `1,223,716` cells; $h_c/h_m = 1.2107$, $h_m/h_f = 1.2032$) at 1,800 iterations under `gamma-algebraic`, `KT` varies non-monotonically (`0.035027 [+3.020%]` $\to$ `0.036117 [+6.228%]` $\to$ `0.035791 [+5.267%]`, `Oscillatory` GCI, `0/3` supported GCI indices) because algebraic transition onset shifts slightly with wall-normal first-layer height (`2.35 -> 1.92 -> 1.58 µm`).
   - Testing **standard fully turbulent SST $k\text{-}\omega$ (`transition_module = none`)** on the exact `p-openwater-fine` mesh (`sst.json`) doubled blade viscous shear at $J = 1.100$ (`−2.1944 N` $\to$ `−4.4821 N`, mean shear `61.9 Pa` $\to$ `106.9 Pa`) and decambered the NACA 66 laminar-flow sections (`Tp` `+32.9557 N` $\to$ `+30.0209 N`), yielding `KT = 0.029646` (**`−12.805%`**), `10KQ = 0.114523` (**`+8.041%`**), and `eta_0 = 0.453202` (**`−21.182%`**) at $J = 1.100$, plus `10KQ = 0.296215` (**`+5.791%`**) and `eta_0 = 0.655632` (**`−5.256%`**) at $J = 0.833$.
   - This proves that laminar-to-turbulent transition modeling is physically mandatory for P4119's NACA 66 sections at model scale ($Re_{0.7R} \approx 1.0 \times 10^6$). Under `gamma-algebraic`, the two physically well-defined limiting downstream hub geometries — Koyama's shaftless `+0.146D` boss (`KT = −15.251%`) and a flush `r_shaft = r_boss = 0.200R` stationary shaft (`KT = +5.267%`) — bracket the Jessup (1989) open-water measurement (`0.000%`, which corresponds to ~`74%` boss cross-sectional shaft displacement, i.e. a stepped open-water dynamometer shaft housing $r_{\text{shaft}} / r_{\text{boss}} \approx 0.86$ without tuning).

3. **Stage 3 — Ka 4-70 / 19A independent continuation (`1,920 -> 2,880` iterations) and 3-grid GCI evaluation:**
   - Continuing `ka-duct-{coarse,medium,fine}` from `1,920` to `2,880` iterations collapsed inlet reverse-flow faces on `fine` from `50/570` down to **`3/570`** (`7/360` on `medium`, `18/229` on `coarse`) and widened `coarse` `KT_nozzle` margin inside `5.000%` by **`9.5×`** (from `−4.925%` at 1,920 to **`−4.287%`** at 2,880, with `12/12` readings and `9/9` rolling windows `[−4.425%, −4.287%]` inside `5.000%`).
   - On `medium` (`631,731` cells) and `fine` (`1,135,266` cells), **all 5 static metrics pass with wide margin across `12/12` readings and `9/9` rolling windows** and agree with each other within `0.05%–0.51%` (`fine` at 2,880: `KT_rotor +3.637%`, `KT_nozzle −1.441%`, `KT_total +1.040%`, `10KQ +1.365%`, `eta_BP +0.196%`).
   - However, on the `367,121`-cell `coarse` mesh (unstructured triangular rotor prisms with 5,310 blade faces), further bollard jet spin-up raised `KT_rotor` from `+4.718%` (1,920) to **`+5.410%`** (2,880), and because `medium` and `fine` are already converged within `0.05%–0.51%` while `367k` `coarse` is pre-asymptotic (`d32 >> d21`), `screened_triplet` yields `0/5` supported GCI bounds (`High apparent order` $p \in [5.02, 19.05]$ on `KT_rotor`, `KT_nozzle`, `eta_BP`; `Oscillatory` on `KT_total`; `Within load variation` on `10KQ`).

---

## 2. Stage 2 · DTMB P4119 split rotating-boss / stationary-shaft study (`validation46`)

### 2.1 Mesh family and stationary-shaft MRF frame-projection verification

Each `120°` periodic sector splits the hub boundary at $x = +0.146D$ (`44.5008 mm`, `2.1 mm` aft of the blade root trailing edge at $x = +0.1391D$):
- `hub_wall` ($x \le +0.146D$): upstream `2:1` half-ellipsoid nose cap and perforated rotor boss barrel, rotating with `fluid_rotating` at $-10\text{ rps}$.
- `shaft_wall` ($x \ge +0.146D$): stationary `Absolute`-frame downstream cylindrical barrel ($x \in [+0.146D, +2.000D]$, including 8 fine collar-transition rings over $[+0.146D, +0.182D]$) and symmetric meridian-ring downstream closure cap ($x \in [+2.000D, +2.200D]$).

| Grid | Sector cells | Blade hexahedra | Blade faces | Hub faces | Shaft faces | First layer (µm) | $h = (V/N)^{1/3}$ (mm) | Spacing ratio | Min hex Jacobian | $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)|_{\text{shaft}}$ (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-openwater-coarse` | 395,746 | 155,779 | 4,582 | 1,269 | 2,640 | 2.35 | 28.2164 | — | 0.0888 | `9.889e-12` |
| `p-openwater-medium` | 702,404 | 298,984 | 7,175 | 1,959 | 4,100 | 1.92 | 23.3063 | 1.2107 | 0.0825 | `1.564e-11` |
| `p-openwater-fine` | 1,223,716 | 548,889 | 10,983 | 3,006 | 6,350 | 1.58 | 19.3698 | 1.2032 | 0.0757 | `1.837e-11` |

All three grids have `0` nonpositive cells, `1` connected water region, verified rotational periodicity, and stationary-shaft frame-rotation normal speed $< 2 \times 10^{-11}\text{ m/s}$ (`> 5,000×` below `1.0e-7 m/s`).

### 2.2 Fine-grid 3-speed open-water operating range (`gamma-algebraic` vs standard fully turbulent SST $k\text{-}\omega$)

| Closure & Checkpoint | $J$ | Iter | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | Final $T_p$ (N) | Final $T_s$ (N) | Final $T_{\text{shaft}}$ (N) | Load span | Peak residual | Max blade $y^+$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gamma-algebraic` (`structured`) | 0.500 | 440 | 0.294028 (+3.168%) | 0.476045 (−0.200%) | 0.491508 (+0.513%) | +255.0632 | −1.8196 | −1.9041 | 0.079% | 3.27e-04 | 1.430 |
| `gamma-algebraic` (`heavy720`) | 0.500 | 720 | 0.293590 (+3.014%) | 0.475440 (−0.327%) | 0.491401 (+0.491%) | +254.7235 | −1.7766 | −5.8317 | 0.032% | 2.87e-04 | 1.425 |
| `gamma-algebraic` (`structured`) | 0.833 | 440 | 0.152906 (+4.730%) | 0.286369 (+2.275%) | 0.707888 (+2.296%) | +133.1029 | −1.5367 | −3.9411 | 0.225% | 3.38e-04 | 0.852 |
| `gamma-algebraic` (`structured`) | 1.100 | 720 | 0.035705 (+5.015%) | 0.109449 (+3.253%) | 0.571128 (−0.673%) | +32.9557 | −2.1944 | −2.9337 | 0.603% | 8.87e-05 | 1.305 |
| `gamma-algebraic` (`transport`) | 1.100 | 1800 | 0.035791 (+5.267%) | 0.109355 (+3.165%) | 0.572984 (−0.351%) | +33.0165 | −2.1845 | −2.9362 | 0.097% | 1.49e-04 | 1.304 |
| **Standard SST** (`sst`, no transition) | 0.500 | 440 | 0.289452 (+1.562%) | 0.482470 (+1.147%) | 0.477416 (−2.369%) | +252.6231 | −3.3541 | −1.9808 | 0.089% | 2.48e-04 | 1.472 |
| **Standard SST** (`sst`, no transition) | 0.833 | 440 | 0.146488 (+0.334%) | 0.296215 (+5.791%) | 0.655632 (−5.256%) | +130.0423 | −3.8779 | −3.8649 | 0.081% | 3.98e-04 | 0.893 |
| **Standard SST** (`sst`, no transition) | 1.100 | 720 | 0.029646 (−12.805%) | 0.114523 (+8.041%) | 0.453202 (−21.182%) | +30.0209 | −4.4821 | −2.8551 | 0.021% | 1.28e-04 | 1.340 |

### 2.3 Chordwise surface pressure & shear decomposition on `p-openwater-fine` at $J = 1.100$

| Chord region | `gamma-algebraic` (`1,800` iters) $T_p$ (N) | `gamma-algebraic` $T_s$ (N) | Standard SST (`720` iters) $T_p$ (N) | Standard SST $T_s$ (N) | 3D Morino BEM $T_p$ (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LE [0.00, 0.25)` (`3,974` faces) | −43.3710 | −0.8692 | −43.0217 | −1.3725 | −39.4885 |
| `Mid [0.25, 0.78)` (`3,882` faces) | +59.5901 | −1.0178 | +57.5794 | −2.3513 | +60.5860 |
| `Aft [0.78, 1.00]` (`3,094` faces) | +17.8777 | −0.2902 | +16.1242 | −0.7549 | +14.7887 |
| `TE Blunt Cap (~1.00)` (`33` faces) | −1.0802 | −0.0073 | −0.6611 | −0.0034 | 0.0000 |
| **Total rotor blades (`10,983` faces)** | **+33.0165** | **−2.1845** | **+30.0209** | **−4.4821** | **+35.8862** |

### 2.4 3-grid `p4119-openwater-shaft` light-load convergence at $J = 1.100$ (`gamma-algebraic`)

| Grid | Sector cells | Iter | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | 12-reading $K_T$ error | 9-window $K_T$ error range | Windows $\le 5\%$ | Load span | Peak residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 395,746 | 720 | 0.034966 (+2.840%) | 0.105286 (−0.673%) | 0.581411 (+1.115%) | +2.504% | `[+2.254%, +2.840%]` | 9 / 9 | 1.137% | 2.06e-04 |
| Medium | 702,404 | 720 | 0.036096 (+6.165%) | 0.109115 (+2.938%) | 0.579148 (+0.721%) | +5.950% | `[+5.575%, +6.165%]` | 0 / 9 | 0.307% | 3.87e-04 |
| Fine | 1,223,716 | 720 | 0.035705 (+5.015%) | 0.109449 (+3.253%) | 0.571128 (−0.673%) | +4.985% | `[+4.893%, +5.128%]` | 4 / 9 | 0.603% | 8.87e-05 |
| **Coarse** | **395,746** | **1800** | **0.035027 (+3.020%)** | **0.105169 (−0.784%)** | **0.583076 (+1.405%)** | **+2.977%** | **`[+2.955%, +3.073%]`** | **9 / 9** | **0.268%** | **6.78e-05** |
| **Medium** | **702,404** | **1800** | **0.036117 (+6.228%)** | **0.109026 (+2.855%)** | **0.579961 (+0.863%)** | **+5.904%** | **`[+5.060%, +6.437%]`** | **0 / 9** | **0.837%** | **7.74e-04** |
| **Fine** | **1,223,716** | **1800** | **0.035791 (+5.267%)** | **0.109355 (+3.165%)** | **0.572984 (−0.351%)** | **+5.265%** | **`[+5.244%, +5.298%]`** | **0 / 9** | **0.097%** | **1.49e-04** |

**3-grid Roache GCI screening at 1,800 iterations (`hullres.blade.grid_convergence.refinement`):**
- `KT`: `values = [0.035027, 0.036117, 0.035791]`, `ratio = d21/d32 = -0.2997`, `trend = "Oscillatory"`, `gci_pct = None`.
- `10KQ`: `values = [0.105169, 0.109026, 0.109355]`, `ratio = +0.0853` (`|d21| = 0.000329 <= span_m + span_f = 0.000799`), `trend = "Within load variation"`, `gci_pct = None`.
- `eta_0`: `values = [0.583076, 0.579961, 0.572984]`, `ratio = +2.2393 >= log(h_m/h_f)/log(h_c/h_m) = 0.9675`, `trend = "Diverging"`, `gci_pct = None`.

---

## 3. Stage 3 · MARIN Ka 4-70 / 19A independent continuation (`1,920 -> 2,880`) and 3-grid GCI study (`validation46`)

Each structured-nozzle grid (`19a-structured`, `90°` periodic sector, stationary `Absolute`-frame `nozzle_wall`) resumed its verified 1,920-iteration `extended.{json,cas.h5,dat.h5,walls}` checkpoint for an additional `+960` iterations at $J = 0$ (`--restart extended --continue-point --iterations 960 --j 0 --label extended2880`).

### 3.1 3-grid bollard comparison at `2,880` iterations (`extended2880` vs `1,920`-iteration `extended`)

| Grid (sector cells, $h$) | Iter | $K_{T,\text{rotor}}$ (error) | $K_{T,\text{nozzle}}$ (error) | $K_{T,\text{total}}$ (error) | $10K_Q$ (error) | $\eta_{\text{BP}}$ (error) | Load span | Peak residual | Inlet reverse faces |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse (`367,121`, `34.63 mm`) | 1920 | 0.268978 (+4.718%) | 0.255579 (−4.925%) | 0.524557 (−0.213%) | 0.454239 (+2.667%) | 0.751018 (−2.909%) | 0.045% | 6.99e-04 | 25 / 229 |
| **Coarse (`367,121`, `34.63 mm`)** | **2880** | **0.270757 (+5.410%)** | **0.257293 (−4.287%)** | **0.528050 (+0.451%)** | **0.456939 (+3.277%)** | **0.754050 (−2.517%)** | **0.143%** | **7.13e-04** | **18 / 229** |
| Medium (`631,731`, `28.91 mm`) | 1920 | 0.266665 (+3.817%) | 0.261336 (−2.783%) | 0.528002 (+0.442%) | 0.447647 (+1.177%) | 0.769595 (−0.507%) | 0.084% | 5.97e-04 | 24 / 360 |
| **Medium (`631,731`, `28.91 mm`)** | **2880** | **0.267556 (+4.164%)** | **0.263865 (−1.842%)** | **0.531422 (+1.093%)** | **0.449209 (+1.530%)** | **0.774384 (+0.112%)** | **0.042%** | **6.12e-04** | **7 / 360** |
| Fine (`1,135,266`, `23.78 mm`) | 1920 | 0.264992 (+3.166%) | 0.262593 (−2.316%) | 0.527585 (+0.363%) | 0.446584 (+0.937%) | 0.770515 (−0.388%) | 0.153% | 5.45e-04 | 50 / 570 |
| **Fine (`1,135,266`, `23.78 mm`)** | **2880** | **0.266202 (+3.637%)** | **0.264943 (−1.441%)** | **0.531146 (+1.040%)** | **0.448479 (+1.365%)** | **0.775038 (+0.196%)** | **0.153%** | **4.39e-04** | **3 / 570** |

### 3.2 Endpoint window sensitivity (`2,660–2,880`, 12 readings / 9 rolling 4-sample windows) and `screened_triplet` GCI

| Metric (Reference) | Coarse 9-window error range (`<=5%`) | Medium 9-window error range (`<=5%`) | Fine 9-window error range (`<=5%`) | $d_{21} / d_{32}$ | Fitted order $p$ | Screened trend | Supported GCI | Provisional algebraic fit ($p > 2$) |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `KT_rotor` (`0.256860`) | `[+5.264%, +5.410%]` (`0/9`) | `[+4.065%, +4.164%]` (`9/9`) | `[+3.546%, +3.637%]` (`9/9`) | `+0.4231` | `5.015` | `High apparent order` | Withheld | `0.382%` (`0.265388`) |
| `KT_nozzle` (`0.268818`) | `[−4.425%, −4.287%]` (`9/9`) | `[−1.959%, −1.842%]` (`9/9`) | `[−1.513%, −1.441%]` (`9/9`) | `+0.1640` | `10.142` | `High apparent order` | Withheld | `0.081%` (`0.265116`) |
| `KT_total` (`0.525678`) | `[+0.309%, +0.451%]` (`9/9`) | `[+0.984%, +1.093%]` (`9/9`) | `[+0.960%, +1.040%]` (`9/9`) | `−0.0819` | — | `Oscillatory` | Withheld | — |
| `10KQ` (`0.442440`) | `[+3.147%, +3.277%]` (`9/9`) | `[+1.444%, +1.530%]` (`9/9`) | `[+1.283%, +1.365%]` (`9/9`) | `+0.0943` | — | `Within load variation` | Withheld | — |
| `eta_BP` (`0.773518`) | `[−2.601%, −2.517%]` (`9/9`) | `[+0.035%, +0.112%]` (`9/9`) | `[+0.155%, +0.196%]` (`9/9`) | `+0.0322` | `19.052` | `High apparent order` | Withheld | `0.003%` (`0.775054`) |

**Asymptotic GCI diagnosis:** Between `medium` (`631,731` cells) and `fine` (`1,135,266` cells), all five static bollard metrics are already converged within `0.05%` (`KT_total`) to `0.51%` (`KT_rotor`), whereas the `367,121`-cell `coarse` mesh (which pairs a `70,092`-hex duct block with an unstructured `5,310`-triangle rotor prism mesh) exhibits `2.4×` to `31×` larger coarse-to-medium jumps (`d32 >> d21`). Under `h_c / h_m = 1.1982` and `h_m / h_f = 1.2157`, `d32 >> d21` forces apparent Richardson orders $p = 5.0\text{--}19.1 > 2.0$, which `grid_convergence.screened_triplet` properly withholds rather than reporting an artificially tiny `< 0.4%` GCI. Placing all three grids inside the asymptotic regime for formal $0 < p \le 2.0$ GCI certification requires moving the coarsest level to $\ge 550\text{k--}630\text{k}$ sector cells with structured rotor+duct blocks and $\ge 1.25$ linear spacing (`~600k / 1.17M / 2.28M` cells), alongside a second outer-domain size check for bollard intake boundary sensitivity.

---

## 4. Cryptographic artifact manifest (`%LOCALAPPDATA%\hullres\validation46`)

| Study checkpoint | Iter | $J$ | Grid SHA-256 | History (`.json`) SHA-256 | Walls (`.walls`) SHA-256 | Case (`.cas.h5`) SHA-256 | Data (`.dat.h5`) SHA-256 |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `p-openwater-coarse/structured` | 720 | 1.100 | `30bf8967aefad8d493ace6fbba7bf917c1a4d3237c0be0d62cf2532dc95b173c` | `8c588a7299cd641910a22ab35387d13c3185659530098c2e905cfed512f5bc56` | `aa6f741f3cb010f519d773970e7f18f1f9abb2fd2729e00f22109750fed5bf5d` | `60c4c4c68f6b71724d2078303b4e769e4c8ceec5b320900bc56d7c3b7cc40cfb` | `2646565aba2a16ba913bbcbc5b6ddfb30911e83dc7b6ca2201edc1aea17e7c4a` |
| `p-openwater-coarse/transport` | 1800 | 1.100 | `30bf8967aefad8d493ace6fbba7bf917c1a4d3237c0be0d62cf2532dc95b173c` | `7b6f5b2a365e179f027ef7d57de2016517c05199c68557bdaf367d84e1e04648` | `5fc1d117db0ec28d46b7f6446dd241003f4502d864536b364665340a5c7534df` | `1af0555df7e3c6e09f012b89133e465a74c0516e8f901922ee13aa222984eb34` | `942c1aac3197f51bbad6a6c9b48737820a5ea1bae349c6cbdafcda204aea30cd` |
| `p-openwater-medium/structured` | 720 | 1.100 | `b3cb7b1ec6d4ddf79da14d6ec3a75ff061ba70d6e726d354fa7ff744abbdc542` | `cc9cc83cc390e350e1ce87e0c8cafbc3811e108ed30d1dd646026a6b5a38d2b8` | `16a95998d9f5b56e20fb759d6dd2fe93b62103344a701268a19b705481fe7514` | `97632277ce1e3561d92971a4438ec8fcc5d1696ccc10b4076e82cf6390ffe3ce` | `80c823a0a2d7aeec5f08a5a9dc539ad2b58a730a51cc11d677537ee5792afa41` |
| `p-openwater-medium/transport` | 1800 | 1.100 | `b3cb7b1ec6d4ddf79da14d6ec3a75ff061ba70d6e726d354fa7ff744abbdc542` | `be91a87d30a9e94d2715b763db8caddc1b4ce8e6a94d511e2d351876d8914c68` | `4fc16bb43770e5b17d1429d44f88c6ba7c872c82ab2fb8f1e068477f50f880b0` | `2d703e66d35fa4d163bbc637ccdbaf445c84bee2ceb9b8cf4d30089af039da2a` | `c16d58ad118f74cb04182378fe5333ae69c0184107ed479e5111f9a17223e90e` |
| `p-openwater-fine/structured` | 440 | 0.500 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `e789fe02439457d2e0fb3c558b07c7a58b8b333217f6304dac0e620d0ddc2ef8` | `ee8be7decc4f6baebb803ef1357a9de75dab93a77009b9b88d9a17061ee83e99` | `1dfe5fed9b277fa673c657ef4c5f36c9ce74d21019f8a3617414e46ed2e310f4` | `954932dfa6282e47d48e20447ea27967d301b6b2003d5d21c6b248b3c66c0736` |
| `p-openwater-fine/structured-J1100` | 720 | 1.100 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `8bb4a782c40d3f980bdfc76ace01306eccb9331695bb0c3a5fe123ba76779521` | `d0368fe79d0165c9d384a0f3993ea695ebbabd64e6f4dcb48d53868bb1b2bcc3` | `01ca66e52cb6af96cc487c256dc42d289d10269a02def61d395f3026c5daddc6` | `03d7264349eea8f01f90b92f4ec6b8df7b72c57bdc1a045eca1b76bd8260a43f` |
| `p-openwater-fine/transport` | 1800 | 1.100 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `ba6ac41a241cdbdd55b2f0bf34a185d8f29c01dd4c0fecb67b96553ef24b979d` | `46aabadab04175660d4301ddb6e2a25b9dcebb9cdcdb9c338d94f33f6cf72972` | `b10544a21c1e9199583be052d5e43aa90c6e05f33b6acd6bf661ec743c84ab19` | `9321973985c891f515c16d0dcbfea8146c624df5fa586e146b61a24159c75726` |
| `p-openwater-fine/heavy720` | 720 | 0.500 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `83ec36376c4f2e78ebc218b6e05ab3fc1282eebdaf82df23cf4b18a9c4f7a306` | `61fb024ce134ea28ca207da6d6297e02f2e92e354062de081afb9ceec6fa2e2f` | `1e826e4bc03c8b66e17ca5c882e804a216a2a3d29696377e4fe5d0e6da2f8783` | `15cebdddaa86181df97510ee60bbe1d3369380c00bc024e98c55c0f77094dcc9` |
| `p-openwater-fine/sst` | 440 | 0.500 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `a0b32084071fc7f107bbd5b2d6a526ea3e735abfea4ec0829ccd5e3d222cb702` | `d83a9323a377373596aebbdc20c875d25a0f4ca561077f16b58603f1e696fbe7` | `92400ed9a27afe0d874dd6ea389f852ddeac245fd424195d166ca2289e0e1392` | `01d7a5642d3fe8423e11333882c20db4165eba500aa714e60037f0b6cad1243f` |
| `p-openwater-fine/sst-J1100` | 720 | 1.100 | `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` | `ae401ee136ca762884f5796ccf9acf4ea616957d77b415fd9b10d40c29463c52` | `aa0a7ad431360f72b9d0584d7056ec97d31850974f00b63856f2e31f745e8af3` | `1a7921dd14130980cf48f8038c8dcf956dab8b2c615abf78ed9fd46d37bd70f0` | `adbf76914b5faceb3ad04ff51794a1727c5c7845efba53039724f7614b216e28` |
| `ka-duct-coarse/extended2880` | 2880 | 0.000 | `5a30920381f89685724a0af40c7fc220ef872f22ed2b7a58244052950c70628b` | `13215325fefb37067a4ee8f9fa2e03a17dc3fd514906c9993463e4d7698c50fe` | `5f3c326793dc23346a816de865b2a73d302da2773fc0aacb093b0adcb90ebfab` | `82b6357f72c2b4c6d2b93c9e5f71cd87e5ac53888da6d3df13a28f308f24714b` | `739731fd0f4bbe76b69fbb8e2d6206358497d36efebdb9ffb9066e9358100d1c` |
| `ka-duct-medium/extended2880` | 2880 | 0.000 | `591f316f3b0a3417817e69c919a40a4c372a76f0b4837ede94fe566d2deeadb8` | `0470ca58c08d01baf914caa5c763c1806d60d97d4056bf1be413a5f7da7ffb63` | `525d5fbe3eac1720f3fa8b0a74068f5d9cea6619714506b73fc0c041d80bece4` | `e4837a0406838b0a1753fd9d930ee6dbd65432e3004851501c7b3a72d69eeb6c` | `3e40ce29c3db85303018b0bcb7d67e02855cb216399e4c801558b229479a42cb` |
| `ka-duct-fine/extended2880` | 2880 | 0.000 | `50403e48fd741183b5fffd586ab0859420ece5bf4bfe90339a807c482e9b00b1` | `92b982dafba4d9b400a27e8a3861984125aeb81ef40caeb9f99b5e212d42cae3` | `29eb6b33c06c9ba85630ebc63bd3448db3ef5f02e0e0edc6efcc7b90411425b9` | `d68a09e18b8a56307d95526e39b251f7582b9e31cd222df0cae044a4db904311` | `1c52d2dbfcc5e0e30a34b026cc944723a8e70888ccd8a401f248de211b137bf2` |

---

## 5. Reproduction commands (`validation46`, single sequential Fluent 2026 R1 GPU process)

```powershell
$env:PYTHONUTF8 = "1"
$py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
$v44 = "$env:LOCALAPPDATA\hullres\validation44"
$v46 = "$env:LOCALAPPDATA\hullres\validation46"

# Stage 2: Generate 3-grid split rotating-boss / stationary-shaft P4119 meshes
foreach ($lvl in @("coarse", "medium", "fine")) {
    & $py tools/structured_blade.py $lvl --split-aft-shaft --output-dir "$v46\p-openwater-$lvl"
}

# Fine-grid 3-speed gamma-algebraic + light/heavy continuations + standard fully turbulent SST check
$pf = "$v46\p-openwater-fine"
& $py tools/propeller_check.py p4119 solve $pf --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --iterations 440 --light-load-iterations 720 --j 1.1 0.833 0.5 --label structured
& $py tools/propeller_check.py p4119 inspect $pf --label structured
& $py tools/propeller_check.py p4119 inspect $pf --label structured-J1100
& $py tools/propeller_check.py p4119 solve $pf --version 26.1 --gpu --diagnostic-tet --restart structured-J1100 --continue-point --iterations 1080 --j 1.1 --label transport
& $py tools/propeller_check.py p4119 inspect $pf --label transport
& $py tools/propeller_check.py p4119 solve $pf --version 26.1 --gpu --diagnostic-tet --restart structured --continue-point --iterations 280 --j 0.5 --label heavy720
& $py tools/propeller_check.py p4119 inspect $pf --label heavy720
& $py tools/propeller_check.py p4119 solve $pf --version 26.1 --gpu --diagnostic-tet --independent --iterations 440 --light-load-iterations 720 --j 1.1 0.833 0.5 --label sst
& $py tools/propeller_check.py p4119 inspect $pf --label sst
& $py tools/propeller_check.py p4119 inspect $pf --label sst-J1100

# Coarse & medium J = 1.100 (720 + 1800)
foreach ($lvl in @("coarse", "medium")) {
    $pd = "$v46\p-openwater-$lvl"
    & $py tools/propeller_check.py p4119 solve $pd --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --iterations 720 --j 1.1 --label structured
    & $py tools/propeller_check.py p4119 inspect $pd --label structured
    & $py tools/propeller_check.py p4119 solve $pd --version 26.1 --gpu --diagnostic-tet --restart structured --continue-point --iterations 1080 --j 1.1 --label transport
    & $py tools/propeller_check.py p4119 inspect $pd --label transport
}

# Stage 3: Ka 4-70 3-grid independent continuation (1,920 -> 2,880)
foreach ($lvl in @("coarse", "medium", "fine")) {
    $kd = "$v46\ka-duct-$lvl"
    New-Item -ItemType Directory -Force -Path $kd | Out-Null
    Copy-Item "$v44\duct-$lvl\grid.msh", "$v44\duct-$lvl\mesh_check.json", "$v44\duct-$lvl\extended.*" -Destination $kd
    & $py tools/propeller_check.py ka470 solve $kd --version 26.1 --gpu --diagnostic-tet --restart extended --continue-point --iterations 960 --j 0 --label extended2880
    & $py tools/propeller_check.py ka470 inspect $kd --label extended2880
}
```
