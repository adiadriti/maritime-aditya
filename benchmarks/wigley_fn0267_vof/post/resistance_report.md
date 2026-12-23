# Still-water resistance — wigley_fn0267_vof

> **CHECK** — Plausible, with values to check: steady drag: the drag has not settled: over the last 80 iterations it varied by 4.63 % and drifted by 5.13 % (the steady-drag check allows 0.4 % and 0.1 %); the resistance given is not a settled value: continue the solve.

Speed 1.448 m/s (2.81 kn), Fn = 0.2670, Re = 4.328e+06, LWL = 3 m, T = 0.1875 m, displacement 0.07484 t, WSA (full, static reference) = 1.3389 m², dynamic wetted area 1.3274 m²; half domain.

## Coefficients (full ship, wetted-surface based)

| Quantity | CFD (Fluent VOF/SST) | Empirical |
|---|---|---|
| C_T | 0.00454 | Holtrop-Mennen 0.00477 |
| C_F (CFD shear) | 0.00343 | ITTC-57 0.00349 |
| C_P (CFD pressure) | 0.00111 | — |
| C_R = C_T − C_F | 0.00111 | — |
| C_W ≈ C_T − (1+k)·C_F,ITTC | 0.00074 | Holtrop C_W = 0.00096 |
| (1+k) used | 1.0900 (Holtrop) | — |
| R_T [N] | 6.3616 | 6.6782 |
| P_E [W] | 9.2119 | 9.6703 |

## Fluent monitors (half model, reference area = half wetted area, forces doubled)

- C_d (drag report) = 0.004669091629221527
- C_f (friction expression) = 0.003443614085145087
- vertical force coefficient C_z = 0.5006583332473479, pitch moment coefficient C_m = 2.462605644334517e-05 (about x -0, y +0, z -0.0875 m, CFD frame)
- reference area (model, static) = 0.66945 m²; force source: reduction

## Forces and moments about the centre of gravity (captive hull, whole ship)

- net vertical force (buoyancy at rest 733.9 N removed) = -31.48 N (up +)
- moments about the CG (x -0, y +0, z -0.0875 m, CFD frame): pitch 0.09905 N·m (+ bow up) without the buoyancy at rest (total 0.1035 N·m)
- tow force at the height of the CG: moment about the CG 0 N·m; trimming moment 0.09905 N·m (+ bow up)
- free hull, linear hydrostatic response: sinkage at midship 5.36 mm, at the FP 5.3 mm, at the AP 5.42 mm (down +); trim -0.00214 deg (bow down +)
- linear hydrostatic response of the free hull to the hydrodynamic force and moment of the captive run (the still-water pressure integrated over the CFD hull faces removed): the LCF sinks by the vertical force over rho g A_WP and the hull trims by the moment about the LCF over rho g V GM_L; heave and pitch are coupled through the moment reference (the CG); the tow or thrust force acts horizontally at the height of the CG. Sinkage down +, trim bow down +.

## Convergence marks

- numerical (all scaled residuals below 0.0001): not reached; last maximum residual 2.95e-01 (continuity)
- engineering (cd_drag within 0.4 % over 80 iterations): not reached; band 4.63 % (limit 0.4 %), drift 2.74 % (limit 0.2 %), trend 5.13 % (limit 0.1 %)
- stop policy: none; the configured iteration count was run

What the checks say: The largest residual is continuity at 2.9e-01, 2946.5 times the 0.0001 target; it is falling (1.40 decades per 1000 iterations over the last 200), which would reach the target in about 2,500 more iterations. The drag coefficient varies by 4.63 % over the last 80 iterations (0.4 % allowed), has moved by 2.74 % between the two halves of that window (0.2 % allowed) and is still drifting (5.13 % over the last 80 iterations; 0.1 % allowed), so the steady-drag check is not yet held. Its mean over the window is 0.0045367. Iterative uncertainty of the drag coefficient: about ±2.32 % (half its range over the last 80 iterations). The stop policy is 'none': the solve runs the configured number of iterations whatever the checks say.

## Wall y+ on the hull

- area-weighted mean 41.8, min 2.8, max 194, p5 28.8, p50 41.6, p95 51.1
- target 45.0, band 22.5 .. 90: 98 % of the wetted area inside → good

## Wave profile on the hull

- max elevation 0.03479 m at x = -1.462 m; min -0.01732 m (200 points)

## Centre of gravity and stability (hydrostatics)

| Quantity | Value |
|---|---|
| Length on the waterline LWL | 3 m |
| Beam on the waterline BWL | 0.3 m |
| Draught T | 0.1875 m |
| Displacement volume | 0.074976 m³ |
| Displacement mass | 74.841 kg |
| Wetted surface at rest | 1.3389 m² |
| Waterplane area A_WP | 0.59996 m² |
| Block coefficient C_B | 0.4443 |
| Prismatic C_P / midship C_M / waterplane C_WP | 0.6666 / 0.6665 / 0.6666 |
| LCB from midship (+ fwd) | -0.000111 m |
| KB (centre of buoyancy above keel) | 0.1172 m |
| LCF from midship (+ fwd) | 0 m |
| BM_T / BM_L | 0.04115 / 3.601 m |
| KM_T / KM_L | 0.1583 / 3.718 m |
| LCG from midship (+ fwd) | 0 m (input) |
| KG (centre of gravity above keel) | 0.1 m (input) |
| TCG (+ starboard) | 0 m |
| GM_T (transverse metacentric height) | 0.05835 m |
| GM_L (longitudinal) | 3.618 m |
| TPC (mass per cm immersion) | 5.989 kg/cm |
| MCT 1 cm | 0.9026 kg·m/cm (with GM_L) |
| Trim at rest from LCG − LCB (bow down +) | 0.00176 deg |
| Heel at rest from TCG (starboard down +) | 0 deg |
| Largest GZ computed | 0.1212 m at 90 deg (still rising: the end of the range) |
| Deck-edge immersion | 53.3 deg |
| Area under GZ 0–30° / 0–40° / 30–40° | 0.008022 / 0.01435 / 0.006329 m·rad |
| GM_T from the slope of the curve (check) | 0.05835 m |
| IMO 2008 IS Code (Part A §2.2) | FAIL (area_0_30, area_0_40, area_30_40, gz_30_plus, gm0) |

Righting-arm curve at fixed trim (GZ in m; starboard down):

| heel [deg] | KN [m] | GZ [m] |
|---|---|---|
| 0 | 0.00000 | 0.00000 |
| 5 | 0.01381 | 0.00509 |
| 10 | 0.02755 | 0.01019 |
| 15 | 0.04117 | 0.01529 |
| 20 | 0.05461 | 0.02041 |
| 25 | 0.06783 | 0.02557 |
| 30 | 0.08082 | 0.03082 |
| 35 | 0.09358 | 0.03622 |
| 40 | 0.10616 | 0.04188 |
| 45 | 0.11868 | 0.04797 |
| 50 | 0.13134 | 0.05474 |
| 55 | 0.14449 | 0.06257 |
| 60 | 0.15757 | 0.07097 |
| 65 | 0.16996 | 0.07932 |
| 70 | 0.18155 | 0.08758 |
| 75 | 0.19245 | 0.09586 |
| 80 | 0.20286 | 0.10438 |
| 85 | 0.21316 | 0.11354 |
| 90 | 0.22120 | 0.12120 |


## CFD results on the geometry

- **Pressure coefficient on the hull with the computed wave profile**: Side view of the hull (vertical scale ×2) coloured by the pressure coefficient with the hydrostatic head removed, so only the flow's own pressure shows: on the wetted hull C_p reaches +0.49 at the stem and -0.17 at x/L = -0.28. The hull above the computed free surface is grey; the black line is the free surface on the hull, the dashed line the still waterline; its highest crest stands 34.8 mm above it at the stem. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\hull_cp.png)
- **Skin friction on the hull with limiting streamlines**: Side view (vertical scale ×2) coloured by the local skin-friction coefficient on the wetted hull; the dry hull above the computed free surface is grey. C_f is highest at the stem and in the afterbody (x/L = +0.44) (0.0071 at the 99.5th percentile); its median over the wetted hull is 0.0033. White lines follow the wall-shear direction (limiting streamlines): the near-wall flow is drawn down (-2.9° on average) in the forebody and drawn up (+3.7° on average) in the afterbody. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\hull_friction.png)
- **Axial skin friction on the hull, side and bottom, with the reversed flow marked**: The axial skin friction on the wetted hull, from the side and from below; red is the flow going aft, blue against it. No reversed flow on the wetted hull (C_fx > 0 everywhere): the boundary layer stays attached. Reversed flow on a hull is where its boundary layer has separated or recirculates (behind a transom, a blunt run, a skeg). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\separation_map.png)
- **Pressure coefficient along the girth of the hull, station by station**: The pressure coefficient C_p along the wetted girth of the hull (keel 0, waterline 1) at 7 stations, the suction plotted upwards; right, the same sections. The lowest pressure is at x/L 0.30, 0.95 of the girth from the keel (C_p -0.107). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\girth_cp.png)
- **Pressure coefficient on the bottom of the hull, from below**: The pressure coefficient on the bottom of the hull, seen from below; the bottom is 43 % of the wetted surface. The side views show the bottom only edge-on. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\hull_bottom.png)
- **Wall y+ on the hull**: Side view (vertical scale ×2) coloured by the y+ of the first cell on the wetted hull; the dry hull above the computed free surface is grey. The area-weighted mean is 41.8, 98 % of the wetted area is in the target band 22.5 to 90; 6 % of the wetted mesh points lie in the buffer layer (5 < y+ < 30), where the wall treatment is least exact. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\hull_yplus.png)
- **Where the resistance comes from: distribution along the hull**: Resistance per metre of hull length for the whole ship, from the forces on every hull face: the hydrodynamic pressure (the still-water head removed), the friction and their sum, over the sectional-area curve (grey); below, the resistance accumulated from the bow. The pressure part is 1.717 N and the friction 4.825 N (Fluent: 1.717 N and 4.825 N); the static-pressure integral of the faces reproduces Fluent's pressure force to 0.0 % and the wall-shear integral its viscous force to 0.0 %. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\resistance_x.png)
- **Wave pattern with the hull waterline, the Kelvin wedge and the wave cuts**: Plan view of the free-surface elevation, mirrored about the centre plane, with the hull at its computed waterline (grey), the Kelvin wedge of 19.47° from the stem (dash-dot) and the three longitudinal wave cuts (dotted). Crests are red, troughs blue; the diverging and transverse waves stay inside the wedge. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\wave_plan.png)
- **Longitudinal wave cuts**: Free-surface elevation along three lines parallel to the centre plane (y/L = 0.1, 0.2, 0.3), the wave cuts a towing tank measures. The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\wave_cuts.png)
- **Flow around the hull at half draught**: Horizontal plane at z = -0.094 m (half the draught) coloured by the axial velocity u/V, with streamlines and the hull section (grey): u/V falls to 0.00 ahead of the stem, reaches 1.06 beside the hull, is as low as 0.44 in the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\views\flow_mid.png)

## Figures

- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\convergence_cd_cf.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\forces_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\force_shares.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\wall_time.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\attitude_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\wave_profile_hull.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\wave_pattern.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\free_surface_profile.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof\post\yplus_histogram.png

## Coefficients averaged over the drag's oscillation

- R_T and the coefficients are means over 1 whole period of 107 iterations (iterations 170 to 276): R_T runs from 6.248 N to 6.484 N over it (the last iteration 6.542 N).
- C_T = 0.00454007 ± 1.85 % (iterative uncertainty: half the range over 107 iterations, 1 whole period of 107 iterations, between the drag's mean crossings); C_F = 0.00343189, C_P = 0.00110817
- over 1 whole period of 107 iterations (iterations 170 to 276): R_T min 6.248 N, mean 6.362 N, max 6.484 N; C_T min 0.00446, mean 0.00454, max 0.00463
- the final iteration stands +2.84 % from that mean
