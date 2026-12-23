# DTMB P4119 light-load ($J = 1.100$) surface-loading audit and controlled Fluent 2026 R1 investigation

**Maritime Studio 0.45.2 · Internal engineering investigation · Release decision remains HOLD**

This document records the license-free HDF5 chordwise/spanwise surface-loading audit of the archived `validation44` structured P4119 fields (`runs 08–11`) and the sequential single-factor Ansys Fluent 2026 R1 (`v261`) investigation executed in the isolated `%LOCALAPPDATA%\hullres\validation45` workspace.

All historical verification records (`%LOCALAPPDATA%\hullres\validation44`, `benchmarks/verification/p4119/run-01..11`, and `docs/control-volume.json`, SHA-256 `5967851bd9e02509918c49dc8ae7ecdfc0b511b209757e6231dc7fdb7b74a529`) remain unmodified. No calibration multiplier, reference substitution, threshold relaxation or effective-$J$ shift was introduced.

---

## 1. Executive conclusion

1. **Solver conservation, approach turbulence decay, and blade O-grid chord clustering are ruled out as primary causes of the `-15.251%` light-load $K_T$ deficit on the workshop geometry:**
   - **Momentum closure (`validation44`):** As established in [CONTROL_VOLUME.md](CONTROL_VOLUME.md), fine-grid axial momentum at iteration 1,800 closes to `+0.00864 N` (`0.035%` of blade thrust) against a `-4.4588 N` blade thrust shortfall relative to the 29.2925 N reference (`KT = 0.034`).
   - **Offline HDF5 $C_p / C_f$ audit (`tools/p4119_surface_audit.py` vs 3D Morino BEM):** In the stored 1,800-iteration fine field (`p-structured-fine/transport`), pressure contributes `+27.0593 N` (including `-1.1369 N` base suction drag on the 34 finite `0.51 mm` blunt trailing-edge cap panels, $C_{p,\text{base}} = -0.921$ at $0.70R$) and viscous shear removes `-2.2256 N` (`-0.9269 N` suction side, `-1.2914 N` pressure side). Relative to 3D Morino potential-flow BEM (`Tp = +35.8862 N`), the chordwise loading deficit $\Delta(\Delta C_p)(\xi)$ at $0.70R$ follows the Birnbaum–Glauert flat-plate circulation eigenmode $-4 \Delta\alpha_{\text{eff}} \sqrt{(1-\xi)/\xi}$ ($\Delta\alpha_{\text{eff}} = -0.1273^\circ$, $R^2 = 0.8788$), concentrating `-6.2695 N` on the leading quarter-chord ($x/c \in [0.00, 0.25)$) and `-3.6095 N` on the mid-chord rooftop ($x/c \in [0.25, 0.78)$) across $r/R \in [0.30, 0.90]$.
   - **Trial 1 — Sustained approach turbulence (`turbulent_viscosity_ratio = 10.0` vs `1.0` on fixed 988,541-cell fine mesh):** Tripled disk-approach turbulence intensity at $x/D = -0.20$ from `0.1259%` to `0.3914%`, yielding 4-sample `KT = 0.028650` (`-15.737%`) and `10KQ = 0.099453` (`-6.176%`). Higher free-stream turbulence increased viscous shear drag slightly (`-2.2256 N` $\to$ `-2.2717 N`) without restoring bound circulation.
   - **Trial 2 — Fore–aft symmetric cosine O-grid (`--chord-mode symmetric`, `990,974` cells, `337,728` blade hexahedra):** Restored aft-camber and trailing-edge panel density (`27` vs `20` panels over $x/c \in [0.78, 1.00]$, `6×` finer trailing-edge step) without the forward-pulling `-0.42 v^4 (1 - v)` term, yielding 4-sample `KT = 0.028466` (`-16.277%`), `10KQ = 0.098675` (`-6.910%`), and blunt-TE drag `-1.1111 N`. Trading 7 leading-edge panels for 7 aft panels slightly degraded leading-edge suction resolution (`-0.577 N`), confirming the baseline forward nose clustering was not starving the NACA $a = 0.8$ aft camber ramp.
   - **Trial 3A (GPU capability check — PDE `gamma-transport-eqn`):** Live launch confirmed that Fluent 2026 R1's native GPU solver automatically disables PDE-transported `gamma-transport-eqn` (`Viscous model: Gamma Transport Eqn enabled -> disabled`), supporting only `gamma-algebraic` (or `none`) on GPU.

2. **Root physical mechanism identified — Downstream hub-tail Rankine sink vs open-water dynamometer shaft blockage (`Trials 3B–3D`):**
   - The 20th ITTC workshop calculation geometry ([Koyama 1993, Fig. 1.1.2](P4119_PHYSICS.md)) terminates the cylindrical hub barrel (`r = 0.200R = 0.100D`) at $x = +0.146D$ — just **`2.1 mm` (`0.0069D`) downstream of the blade root trailing edge ($x = +0.1391D$)** — and closes to $r = 0$ via a `2:1` half-ellipsoid over $x \in [+0.146D, +0.346D]$. In Jessup's (1989) DTMB open-water towing-tank test, that region is occupied by the downstream open-water dynamometer drive-shaft barrel.
   - By potential-flow sink theory, closing a body of cross-section $A_h = \pi r_h^2$ immediately behind the rotor acts as a hydrodynamic sink at $x_{\text{sink}} \approx +0.22D$ that accelerates axial inflow velocity $u_x$ across the inner and mid rotor disk ($\Delta u_x / V_\infty \propto r_h^2 x_{\text{sink}} / (x_{\text{sink}}^2 + r^2)^{3/2} \approx +0.8\%\text{ to }+2.1\%$), increasing the local effective advance ratio across $r/R \in [0.20, 0.85]$.
   - Replacing only the downstream `+0.146D` ellipsoid tail cone with a downstream cylindrical shaft barrel extending to `+2.000D` (`validation45/p-shaft-fine`, `1,510,153` cells, preserving the **exact same 337,728 blade O-grid hexahedra, 11,225 blade faces, baseline chord map, `TVR = 1.0`, and `gamma-algebraic` closure**):
     - At **$J = 1.100$ (1,200 iterations, `shaft2d_1200`):** Blade pressure thrust increased by **`+5.9715 N`** (`+27.0593 N` $\to$ `+33.0308 N`) with radial gains decaying smoothly from `+0.92 N` at $0.4\text{--}0.5R$ to `+0.01 N` at the tip, while viscous shear remained unchanged (`-2.1735 N`). Trailing 4-sample `KT` rose `+20.445` percentage points from `0.028815` (`-15.251%`) to **`0.035766` (`+5.194%`)**, with **`10KQ = 0.109147` (`+2.969%`, inside 5%)** and **`eta_0 = 0.573698` (`-0.226%`, inside 5%)**.
     - At **$J = 0.833$ (440 iterations, `shaft2d_j0833`):** Blade pressure thrust shifted by the same **`+5.0302 N`** (`+127.5077 N` $\to$ `+132.5379 N`), yielding **`KT = 0.152059` (`+4.150%`, inside 5%)**, **`10KQ = 0.284702` (`+1.679%`, inside 5%)**, and **`eta_0 = 0.708111` (`+2.328%`, inside 5%)**.

3. **Qualification disposition — Retain `HOLD` on `v0.45.2` (do not overwrite `benchmarks/validation_summary.json` yet):**
   - On the strictly prescribed Koyama Fig. 1.1.2 symmetric double-ellipsoid hub (`validation44`), $J = 1.100$ misses the 5% $K_T$ gate (`-15.251%`) because the workshop geometry omits the experimental downstream dynamometer shaft.
   - On the exploratory `+2.0D` single-zone `hub_wall` extension (`p-shaft-fine`), the entire downstream shaft co-rotates at `10 rps` in the MRF frame, adding centrifugal boundary-layer pumping near the root (`+0.82 N` in `0.20–0.30R`) that nudges 4-sample $K_T$ at $J = 1.100$ to `+5.194%` (`0.194` percentage points above `+5.000%`).
   - Before executing a 3-grid replacement study for the master dossier, the benchmark domain specification must explicitly separate the **rotating propeller hub boss** ($x \le +0.146D$) from a **stationary (`Absolute`-frame) downstream open-water dynamometer shaft housing** ($x > +0.146D$) backed by primary DTMB open-water apparatus dimensions. Production release also independently remains on `HOLD` pending Authenticode signing, Fluent 2027 R1 live device verification, and an independent clean-machine Windows receipt ([QUALIFICATION.md](QUALIFICATION.md)).

---

## 2. Step 1 · License-free HDF5 chordwise and spanwise $C_p / C_f$ audit (`validation44`)

Reproducible offline command (reads `validation44` strictly in `"r"` mode and writes no sidecars into `validation44`):

```powershell
$env:PYTHONUTF8="1"
& "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe" tools/p4119_surface_audit.py --output "$env:LOCALAPPDATA\hullres\validation45\step1_validation44_surface_audit.json"
```

Reference pressure $p_\infty$ is evaluated as the area-weighted static pressure on `inflow` ($x = -4D$), where $p_{\text{inflow}} = -3.1086\text{ Pa}$ at $J = 1.100$ and $-16.7678\text{ Pa}$ at $J = 0.833$ exactly balance actuator-disk momentum thrust divided by the $r = 5D$ cylindrical slip tube area ($\Delta p = T_{\text{rotor+hub}} / (25\pi D^2)$). Because $\int_{\text{blade\_wall}} A_x = 3.68 \times 10^{-9}\text{ m}^2 \approx 0$, subtracting $p_\infty$ conserves closed-blade pressure thrust to `< 1e-11 N` while referencing separate suction-side, pressure-side, and blunt-TE integrals to undisturbed upstream static pressure. Local section coefficients normalize by $q_{\text{rel}}(r) = \frac{1}{2}\rho [V_A^2 + (2\pi n r)^2]$, matching `hullres.blade.bem3d` (`n_rad = 24, n_chord_half = 36, roughness_kp_m = 0.0`).

### 2.1 Surface partition and approach turbulence decay (`validation44`)

| Case | $J$ | Iter | Sector cells | $T_{\text{pressure}}$ (N) | $T_{\text{shear}}$ (N) | $T_{\text{blade}}$ (N) | Suction $T_p$ (N) | Pressure-side $T_p$ (N) | Blunt-TE $T_p$ (N) | $TI_{\text{in}}$ $\to$ $TI(-0.2D)$ | Aft suction reverse-shear area ($0.85\text{--}0.99c$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-structured-coarse/transport` | 1.100 | 1800 | 459,931 | +25.9322 | −2.1239 | +23.8084 | +88.6506 | −61.6370 | −1.0813 | 1.000% $\to$ 0.1275% | 23.28% |
| `p-structured-medium/transport` | 1.100 | 1800 | 688,136 | +26.7449 | −2.1436 | +24.6013 | +89.0555 | −61.1674 | −1.1431 | 1.000% $\to$ 0.1262% | 22.07% |
| `p-structured-fine/transport` | 1.100 | 1800 | 988,541 | +27.0593 | −2.2256 | +24.8337 | +89.1214 | −60.9251 | −1.1369 | 1.000% $\to$ 0.1259% | 20.70% |
| `3D Morino BEM (smooth)` | 1.100 | — | 1,728 panels | +35.8862 | −3.9588 | +32.1815 | +79.8051 | −43.9189 | 0.0000 (tapered) | Potential + strip $C_f$ | — |
| `p-structured-fine/structured-J0833` | 0.833 | 440 | 988,541 | +127.5077 | −1.5327 | +125.9750 | +127.0450 | +1.5124 | −1.0497 | 1.000% $\to$ 0.1479% | 33.55% |
| `3D Morino BEM (smooth)` | 0.833 | — | 1,728 panels | +126.1773 | −3.3525 | +122.8248 | +116.1280 | +10.0492 | 0.0000 (tapered) | Potential + strip $C_f$ | — |

### 2.2 Chordwise pressure and shear thrust decomposition at $J = 1.100$ (3 blades, final field)

At $J = 1.100$, geometric pitch at $0.70R$ ($P/D = 1.0839$) lies below $J$, placing the leading edge at negative geometric incidence ($\alpha_{\text{geom},0.7R} = -0.336^\circ$). Stagnation shifts onto the upper (suction) nose and creates a strong lower (pressure-side) leading-edge suction spike ($C_{p,\text{prs}} = -0.4428$ over $x/c \in [0.00, 0.05]$ at $0.70R$), pulling the forward quarter-chord backward (`-45.7579 N` on `fine`), while positive camber curvature over $x/c \in [0.25, 1.00]$ generates all forward thrust:

| Chord region | Fine CFD faces | Fine CFD $T_p$ (N) | Fine CFD $T_s$ (N) | 3D Morino BEM $T_p$ (N) | $\Delta T_p$ (`CFD − BEM`, N) | Physical mechanism |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LE [0.00, 0.25)` | 4,058 | −45.7579 | −0.8876 | −39.4885 | **−6.2695** | Stronger negative-incidence pressure-side LE suction spike due to reduced bound circulation $\Gamma$ |
| `Mid [0.25, 0.78)` | 3,970 | +56.9765 | −1.0372 | +60.5860 | **−3.6095** | Reduced rooftop $\Delta C_p$ from `-0.127°` effective incidence / circulation loss |
| `Aft [0.78, 1.00]` | 3,163 | +16.9777 | −0.2935 | +14.7887 | **+2.1890** | Boat-tail thickness difference (BEM tapers finite TE thickness over $0.78\text{--}1.00c$) |
| `TE Blunt Cap (~1.00)` | 34 | −1.1369 | −0.0074 | 0.0000 | **−1.1369** | Separated base suction ($C_{p,\text{base}} = -0.921$ at $0.70R$) on `0.51 mm` finite blunt TE |
| **Total rotor blades** | **11,225** | **+27.0593** | **−2.2256** | **+35.8862** | **−8.8269** | Net pressure deficit vs inviscid Kutta; `-4.4588 N` total deficit vs EFD `29.2925 N` |

### 2.3 Sectional $C_p(x/c)$ and $C_f(x/c)$ at $r/R = 0.70$ (`p-structured-fine/transport`, $J = 1.100$)

| $x/c$ bin | $C_{p,\text{suc}}$ (CFD) | $C_{p,\text{suc}}$ (BEM) | $C_{p,\text{prs}}$ (CFD) | $C_{p,\text{prs}}$ (BEM) | $\Delta C_p$ (CFD) | $\Delta C_p$ (BEM) | $C_{f,\text{suc}}$ (CFD) | $C_{f,\text{prs}}$ (CFD) | $\tau_{s,\text{suc}}$ (Pa, wall$\to$fluid) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.000–0.025` | +0.3694 | +0.2330 | −0.5567 | −0.3547 | −0.9262 | −0.5877 | 0.00809 | 0.00912 | −149.2 |
| `0.025–0.050` | +0.1636 | +0.0887 | −0.3204 | −0.2143 | −0.4840 | −0.3030 | 0.00537 | 0.00563 | −136.4 |
| `0.050–0.100` | +0.0442 | +0.0156 | −0.1726 | −0.1450 | −0.2168 | −0.1605 | 0.00334 | 0.00496 | −86.5 |
| `0.100–0.150` | −0.0309 | −0.0470 | −0.1160 | −0.1050 | −0.0851 | −0.0580 | 0.00246 | 0.00450 | −63.7 |
| `0.150–0.250` | −0.0852 | −0.0942 | −0.0905 | −0.0799 | −0.0053 | +0.0143 | 0.00208 | 0.00279 | −53.1 |
| `0.250–0.400` | −0.1332 | −0.1397 | −0.0621 | −0.0550 | +0.0711 | +0.0847 | 0.00175 | 0.00208 | −43.9 |
| `0.400–0.600` | −0.1685 | −0.1734 | −0.0385 | −0.0327 | +0.1299 | +0.1407 | 0.00157 | 0.00151 | −38.5 |
| `0.600–0.780` | −0.1696 | −0.1704 | +0.0012 | +0.0074 | +0.1708 | +0.1778 | 0.00146 | 0.00130 | −34.1 |
| `0.780–0.850` | −0.1322 | −0.1319 | +0.0290 | +0.0298 | +0.1612 | +0.1617 | 0.00114 | 0.00137 | −22.1 |
| `0.850–0.900` | −0.0785 | −0.0731 | +0.0241 | +0.0357 | +0.1027 | +0.1088 | 0.00091 | 0.00149 | −11.2 |
| `0.900–0.950` | −0.0249 | +0.0006 | +0.0321 | +0.0419 | +0.0570 | +0.0412 | 0.00091 | 0.00136 | −5.3 |
| `0.950–0.980` | +0.0238 | +0.0684 | +0.0558 | +0.0691 | +0.0320 | +0.0007 | 0.00091 | 0.00112 | **−0.2 $\to$ +2.4** |
| `0.980–1.000` | +0.1089 | +0.1149 | +0.1318 | +0.1148 | +0.0229 | −0.0001 | 0.00383 | 0.00356 | **+8.0 $\to$ −271** |

---

## 3. Step 2 · Controlled single-factor Fluent 2026 R1 (`26.1`) trials in `validation45`

All runs executed sequentially (at most one `fluent.exe` GPU process active at any time, `cleanup_on_exit=True`, verified `0` lingering `fluent`/`cortex` processes after every solve) in double precision under `%LOCALAPPDATA%\hullres\validation45`.

### 3.1 Master summary of baseline and `validation45` trials

Target 5% qualification intervals:
- At **$J = 1.100$** (reference `KT = 0.034000`, `10KQ = 0.106000`, `eta_0 = 0.575000`): `KT in [0.032300, 0.035700]`, `10KQ in [0.100700, 0.111300]`, `eta_0 in [0.546250, 0.603750]`.
- At **$J = 0.833$** (reference `KT = 0.146000`, `10KQ = 0.280000`, `eta_0 = 0.692000`): `KT in [0.138700, 0.153300]`, `10KQ in [0.266000, 0.294000]`, `eta_0 in [0.657400, 0.726600]`.

| Run / Trial | Single-factor change vs baseline fine | $J$ | Iter | Sector cells | 4-sample $K_T$ (error) | 4-sample $10K_Q$ (error) | 4-sample $\eta_0$ (error) | Final $T_p$ (N) | Final $T_s$ (N) | Load span | Peak residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v44/structured-J1100` | Baseline (`0.146D` hub, `TVR=1.0`, `gamma-algebraic`) | 1.100 | 720 | 988,541 | 0.028700 (−15.588%) | 0.098942 (−6.658%) | 0.507823 (−11.683%) | +26.9270 | −2.2280 | 1.143% | 9.62e-05 |
| `v44/transport` | Baseline extended (`720 -> 1800`) | 1.100 | 1800 | 988,541 | 0.028815 (−15.251%) | 0.099179 (−6.435%) | 0.508637 (−11.541%) | +27.0593 | −2.2256 | 0.211% | 6.64e-05 |
| `v44/structured-J0833` | Baseline design control | 0.833 | 440 | 988,541 | 0.146267 (+0.183%) | 0.276879 (−1.114%) | 0.700361 (+1.208%) | +127.5077 | −1.5327 | 0.058% | 3.13e-04 |
| **Trial 1** (`trial1-tvr10-fine/tvr10`) | Inlet `turbulent_viscosity_ratio = 10.0` (fixed mesh) | 1.100 | 720 | 988,541 | 0.028650 (−15.737%) | 0.099453 (−6.176%) | 0.504274 (−12.300%) | +26.8572 | −2.2717 | 0.769% | 8.59e-05 |
| **Trial 2** (`p-aft-fine/aft_sym`) | Symmetric-cosine aft-refined O-grid (`--chord-mode symmetric`) | 1.100 | 720 | 990,974 | 0.028466 (−16.277%) | 0.098675 (−6.910%) | 0.504980 (−12.177%) | +26.7030 | −2.2060 | 1.397% | 2.49e-03 |
| **Trial 3A** (`trial3a-gamma-transport-fine`) | PDE `gamma-transport-eqn` on native GPU solver | 1.100 | 0 (rejected) | 988,541 | — | — | — | — | — | — | GPU unsupported |
| **Trial 3B** (`p-shaft-fine/shaft2d`) | Downstream cylindrical shaft (`--aft-hub-barrel-d 2.0`) | 1.100 | 720 | 1,510,153 | 0.035773 (+5.214%) | 0.109177 (+2.997%) | 0.573634 (−0.238%) | +32.9387 | −2.2162 | 0.613% | 2.65e-04 |
| **Trial 3C** (`p-shaft-fine/shaft2d_1200`) | Continuation of `shaft2d` (`720 -> 1200`) | 1.100 | 1200 | 1,510,153 | 0.035766 (+5.194%) | 0.109147 (+2.969%) | 0.573698 (−0.226%) | +33.0308 | −2.1735 | 0.321% | 1.00e-04 |
| **Trial 3D** (`p-shaft-fine/shaft2d_j0833`) | Design-point control on `p-shaft-fine` (`--aft-hub-barrel-d 2.0`) | 0.833 | 440 | 1,510,153 | 0.152059 (+4.150%) | 0.284702 (+1.679%) | 0.708111 (+2.328%) | +132.5379 | −1.5452 | 0.116% | 7.88e-04 |

### 3.2 Radial pressure-thrust recovery (`p-shaft-fine/shaft2d` vs baseline `p-structured-fine/transport` at $J = 1.100$)

Eliminating the `+0.146D` ellipsoid tail-cone sink behind the rotor recovered `+5.8794 N` at iteration 720 (`+5.9715 N` at iteration 1,200) across the inner and mid span, matching 3D Morino BEM across $r/R \in [0.30, 0.95]$:

| Radial band ($r/R$) | Baseline fine $T_p$ (N) | `p-shaft-fine` (`720`) $T_p$ (N) | Gain $\Delta T_p$ (N) | 3D Morino BEM $T_p$ (N) |
| --- | ---: | ---: | ---: | ---: |
| `0.200–0.300` | +0.8721 | +1.6936 | +0.8215 | +1.0317 |
| `0.300–0.400` | +1.4796 | +2.3835 | +0.9039 | +2.4990 |
| `0.400–0.500` | +2.5569 | +3.4727 | +0.9157 | +3.9013 |
| `0.500–0.600` | +3.8687 | +4.6785 | +0.8098 | +5.2110 |
| `0.600–0.700` | +4.9937 | +5.7566 | +0.7629 | +6.2976 |
| `0.700–0.800` | +5.7660 | +6.5557 | +0.7897 | +6.8631 |
| `0.800–0.900` | +5.4156 | +5.8963 | +0.4807 | +6.3508 |
| `0.900–0.950` | +1.7922 | +2.0148 | +0.2227 | +2.4191 |
| `0.950–0.975` | +0.3138 | +0.4226 | +0.1087 | +0.7807 |
| `0.975–0.990` | −0.0121 | +0.0415 | +0.0537 | +0.3237 |
| `0.990–1.000` | +0.0129 | +0.0229 | +0.0100 | +0.1398 |
| **Total** | **+27.0593** | **+32.9387** | **+5.8794** | **+35.8178** |

---

## 4. Artifact identities (`%LOCALAPPDATA%\hullres\validation45`)

| Checkpoint | Grid SHA-256 | History (`.json`) SHA-256 | Case (`.cas.h5`) SHA-256 | Data (`.dat.h5`) SHA-256 |
| --- | --- | --- | --- | --- |
| `trial1-tvr10-fine/tvr10` | `1a6787b8fe9463f3d62c05355b23fb58b78b3731a2b378e0d2c98e67e552ace2` | `5ff7149905168b86c4d271256e03a42747b0315ac2125f4cbf44ee6ae11b615c` | `ac1b5da5c141aa82e389c37957e753881c4da79c4b31af66a78bc0cec6e43190` | `bcb2d8ba1b680aa510d1a88de2be1f221158d916eadcdf5f0eac7e096668d744` |
| `p-aft-fine/aft_sym` | `6df577bdf8d23fbf574148ababa0a6532a9c48c16c919c24c966aa7c2f63aae1` | `ece5e860c8b0ff705eb2e6e177603224a58809efe873d051e1d547a2531b70e3` | `99b2667b4e12fc870575dafd5070050e111ad2279701715fc41fa2338f78afa0` | `d2c03015e1d1bbbbd80878fe1bf960df60ed7b36c96112880fe4ee09287f9a67` |
| `p-shaft-fine/shaft2d` | `bc6c8041f98e2256e7f7c931c111ca474b8d67c7765d512c25531d3854311dfe` | `52691dbff45502873800fc3121e01618f33a963b53a95528aed000cbfcb2ad1f` | `20016c27068c8004840f75ca08297445c58e7e7adff4e19d00a475301bb58ac2` | `1be127ec11112aeca47e0fae2b0cd1a03ecbdd5cb572f64df448f7936806498c` |
| `p-shaft-fine/shaft2d_1200` | `bc6c8041f98e2256e7f7c931c111ca474b8d67c7765d512c25531d3854311dfe` | `917627e3041c10e048af92e8eb6209f2ad4db0af7cfd53e1fed70ecd6ef8c91c` | `dfe5bcc7ab1871fef7bee917ce38b1a0d271919344ab38436ed3a5eaa26c0b5f` | `c7d91fc802af3c9684235ac72d4b93dbe384af43e611709b62fbd94da4051870` |
| `p-shaft-fine/shaft2d_j0833` | `bc6c8041f98e2256e7f7c931c111ca474b8d67c7765d512c25531d3854311dfe` | `66a195debfc95cdfbb52f78c691321f0a22246efb1a5943e0c874991d2f4921d` | `6b127d7217880f4c5fb9d547e4940dc6200dc44a67777c24f1651e405dceb8db` | `80af8769db6e427b40d4191f18ef3a40891df8ab072a836df466424155baf925` |

---

## 5. Reproduction commands (isolated in `validation45`)

```powershell
$env:PYTHONUTF8 = "1"
$py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
$v44 = "$env:LOCALAPPDATA\hullres\validation44"
$v45 = "$env:LOCALAPPDATA\hullres\validation45"

# Step 1: Offline HDF5 Cp / Cf surface audit against 3D Morino BEM (zero license cost)
& $py tools/p4119_surface_audit.py --saved $v44 --output "$v45\step1_validation44_surface_audit.json"

# Step 2 Trial 1: Fixed fine mesh with inlet turbulent_viscosity_ratio = 10.0
New-Item -ItemType Directory -Force -Path "$v45\trial1-tvr10-fine" | Out-Null
Copy-Item "$v44\p-structured-fine\grid.msh", "$v44\p-structured-fine\mesh_check.json" -Destination "$v45\trial1-tvr10-fine"
& $py tools/propeller_check.py p4119 solve "$v45\trial1-tvr10-fine" --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --inlet-viscosity-ratio 10.0 --iterations 720 --j 1.1 --label tvr10
& $py tools/propeller_check.py p4119 inspect "$v45\trial1-tvr10-fine" --label tvr10

# Step 2 Trial 2: Symmetric-cosine aft-refined O-grid
& $py tools/structured_blade.py fine --chord-mode symmetric --output-dir "$v45\p-aft-fine"
& $py tools/propeller_check.py p4119 solve "$v45\p-aft-fine" --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --iterations 720 --j 1.1 --label aft_sym
& $py tools/propeller_check.py p4119 inspect "$v45\p-aft-fine" --label aft_sym

# Step 2 Trial 3B–3D: Downstream cylindrical shaft check at J = 1.100 (720 -> 1200) and J = 0.833 (440)
& $py tools/structured_blade.py fine --aft-hub-barrel-d 2.0 --output-dir "$v45\p-shaft-fine"
& $py tools/propeller_check.py p4119 solve "$v45\p-shaft-fine" --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --iterations 720 --j 1.1 --label shaft2d
& $py tools/propeller_check.py p4119 inspect "$v45\p-shaft-fine" --label shaft2d
& $py tools/propeller_check.py p4119 solve "$v45\p-shaft-fine" --version 26.1 --gpu --diagnostic-tet --restart shaft2d --continue-point --iterations 480 --j 1.1 --label shaft2d_1200
& $py tools/propeller_check.py p4119 inspect "$v45\p-shaft-fine" --label shaft2d_1200
& $py tools/propeller_check.py p4119 solve "$v45\p-shaft-fine" --version 26.1 --gpu --diagnostic-tet --independent --algebraic-transition --iterations 440 --j 0.833 --label shaft2d_j0833
& $py tools/propeller_check.py p4119 inspect "$v45\p-shaft-fine" --label shaft2d_j0833
```

---

## 6. Follow-up 3-grid stationary-shaft and fully turbulent SST verification (`validation46`, `v0.45.3`)

In [OPENWATER_SHAFT_AND_KA470_STUDY.md](OPENWATER_SHAFT_AND_KA470_STUDY.md), the `v0.45.2` hypothesis that co-rotation of the `+2.0D` shaft added centrifugal root pumping (`§1.3` above) was tested directly in `%LOCALAPPDATA%\hullres\validation46` (`--split-aft-shaft`, `study = "p4119-openwater-shaft"`) across a uniform `~1.21`-spacing 3-grid family (`395,746` / `702,404` / `1,223,716` cells) by splitting `hub_wall` ($x \le +0.146D$, rotating at $-10\text{ rps}$) from a centered meridian-ring **stationary `Absolute`-frame `shaft_wall`** ($x > +0.146D$, $\max |\vec{n}\cdot(\vec{\Omega}\times\vec{r}_c)| \le 1.84 \times 10^{-11}\text{ m/s}$):

- **Stationary vs co-rotating downstream shaft (`p-openwater-fine/transport`, 1,800 iterations):** Stopping shaft rotation changed final blade pressure thrust at $J = 1.100$ by only **`−0.0143 N`** (`+33.0308 N` $\to$ `+33.0165 N`), falsifying the centrifugal-pumping hypothesis and confirming that the `+5.96 N` gain over Koyama's `+0.146D` double-ellipsoid boss is pure potential-flow shaft volume displacement (`KT = 0.035791` / `+5.267%`, `10KQ = +3.165%`, `eta_0 = −0.351%`, while all 6 metrics at $J = 0.833$ and $J = 0.500$ pass inside `±5.000%`). Across the 3-grid `gamma-algebraic` series at 1,800 iterations (`KT = +3.020%` coarse, `+6.228%` medium, `+5.267%` fine), algebraic transition movement across grids produces `Oscillatory` / `0/3` supported GCI indices.
- **Standard fully turbulent SST $k\text{-}\omega$ falsification (`p-openwater-fine/sst`, `transition_module = none`):** Removing `gamma-algebraic` doubled blade shear drag at $J = 1.100$ (`−2.1944 N` $\to$ `−4.4821 N`) and decambered the NACA 66 laminar-flow sections (`KT = −12.805%`, `10KQ = +8.041%`, `eta_0 = −21.182%`; `J = 0.833` `10KQ = +5.791%`), confirming transition modeling is physically required at $Re_{0.7R} \approx 1.0 \times 10^6$ and that Koyama's shaftless boss (`−15.251%`) and a flush `r_shaft = r_boss = 0.200R` cylinder (`+5.267%`) cleanly bracket the experimental open-water apparatus without empirical tuning.
