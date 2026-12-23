# Still-water resistance — wigley_converged_selfprop

> **CHECK** — Plausible, with values to check: steady drag: the drag has not settled: over the last 200 iterations it varied by 6.25 % and drifted by 2.71 % (the steady-drag check allows 0.5 % and 0.125 %); the resistance given is not a settled value: continue the solve.

Speed 1.452 m/s (2.82 kn), Fn = 0.2670, Re = 4.914e+06, LWL = 3.014 m, T = 0.1651 m, displacement 0.06188 t, WSA (full, static reference) = 1.21 m², dynamic wetted area 1.2006 m²; full domain.

## Coefficients (full ship, wetted-surface based)

| Quantity | CFD (Fluent VOF/SST) | Empirical |
|---|---|---|
| C_T | 0.00426 | Holtrop-Mennen 0.00460 |
| C_F (CFD shear) | 0.00328 | ITTC-57 0.00341 |
| C_P (CFD pressure) | 0.00098 | — |
| C_R = C_T − C_F | 0.00098 | — |
| C_W ≈ C_T − (1+k)·C_F,ITTC | 0.00057 | Holtrop C_W = 0.00091 |
| (1+k) used | 1.0832 (Holtrop) | — |
| R_T [N] | 5.4228 | 5.8619 |
| P_E [W] | 7.8739 | 8.5115 |

## Fluent monitors (full domain, reference area = wetted area)

- C_d (drag report) = 0.004191555732988757
- C_f (friction expression) = 0.003286506444459693
- vertical force coefficient C_z = 0.4554677673936043, pitch moment coefficient C_m = -0.0001734641790930872 (about x +2.218e-05, y +0, z -0.06512 m, CFD frame)
- reference area (model, static) = 1.20995 m²; force source: reduction

## Forces and moments about the centre of gravity (captive hull, whole ship)

- net vertical force (buoyancy at rest 607 N removed) = -26.44 N (up +)
- moments about the CG (x -6.781e-05, y +0, z -0.06512 m, CFD frame): pitch -0.7179 N·m (+ bow up) without the buoyancy at rest (total -0.7178 N·m), roll 0.003267 N·m, yaw -0.1153 N·m
- tow force at the height of the CG: moment about the CG 0 N·m; trimming moment -0.7179 N·m (+ bow up)
- free hull, linear hydrostatic response: sinkage at midship 4.53 mm, at the FP 4.94 mm, at the AP 4.12 mm (down +); trim 0.0155 deg (bow down +); heel -0.00584 deg (starboard down +)
- linear hydrostatic response of the free hull to the hydrodynamic force and moment of the captive run (the still-water pressure integrated over the CFD hull faces removed): the LCF sinks by the vertical force over rho g A_WP and the hull trims by the moment about the LCF over rho g V GM_L; heave and pitch are coupled through the moment reference (the CG); the tow or thrust force acts horizontally at the height of the CG. Sinkage down +, trim bow down +.

## Convergence marks

- numerical (all scaled residuals below 0.001): not reached; last maximum residual 2.11e-01 (continuity)
- engineering (cd_drag within 0.5 % over 200 iterations): not reached; band 6.25 % (limit 0.5 %), drift 0.14 % (limit 0.25 %), trend 2.71 % (limit 0.125 %)
- stop policy: engineering; a saved state taken before the configured count

What the checks say: The largest residual is continuity at 2.1e-01, 211.4 times the 0.001 target; it is falling (1.47 decades per 1000 iterations over the last 200), which would reach the target in about 1,600 more iterations. The drag coefficient varies by 6.25 % over the last 200 iterations (0.5 % allowed) and is still drifting (2.71 % over the last 200 iterations; 0.125 % allowed), so the steady-drag check is not yet held. Its mean over the window is 0.0042595. Iterative uncertainty of the drag coefficient: about ±3.13 % (half its range over the last 200 iterations). The solve stops early once the steady-drag check holds.

## Wall y+ on the hull

- area-weighted mean 47.4, min 2.3, max 261, p5 19.7, p50 44.2, p95 62.5
- target 50.0, band 25 .. 100: 97 % of the wetted area inside → good

## Nominal wake at the propeller plane

- disk x = 1.537 m, z = -0.1075 m, D = 0.1076 m (hub 0.01937 m)
- nominal wake fraction w_n = 0.1684 (mean u/V = 0.8316); r-weighted 0.1587; local range 0.043 .. 0.600

## Wave profile on the hull

- max elevation 0.0337 m at x = -1.409 m; min -0.01626 m (200 points)

## Centre of gravity and stability (hydrostatics)

| Quantity | Value |
|---|---|
| Length on the waterline LWL | 3.014 m |
| Beam on the waterline BWL | 0.29677 m |
| Draught T | 0.16512 m |
| Displacement volume | 0.061987 m³ |
| Displacement mass | 61.876 kg |
| Wetted surface at rest | 1.21 m² |
| Waterplane area A_WP | 0.59614 m² |
| Block coefficient C_B | 0.4197 |
| Prismatic C_P / midship C_M / waterplane C_WP | 0.6667 / 0.6295 / 0.6665 |
| LCB from midship (+ fwd) | -2.218e-05 m |
| KB (centre of buoyancy above keel) | 0.1044 m |
| LCF from midship (+ fwd) | 2.474e-05 m |
| BM_T / BM_L | 0.0484 / 4.365 m |
| KM_T / KM_L | 0.1528 / 4.47 m |
| LCG from midship (+ fwd) | 6.781e-05 m (at the LCB of the CFD hull (floats level)) |
| KG (centre of gravity above keel) | 0.1 m (input) |
| TCG (+ starboard) | 0 m |
| GM_T (transverse metacentric height) | 0.05283 m |
| GM_L (longitudinal) | 4.37 m |
| TPC (mass per cm immersion) | 5.951 kg/cm |
| MCT 1 cm | 0.8971 kg·m/cm (with GM_L) |
| Trim at rest from LCG − LCB (bow down +) | 0 deg |
| Heel at rest from TCG (starboard down +) | 0 deg |
| Largest GZ computed | 0.1266 m at 90 deg (still rising: the end of the range) |
| Area under GZ 0–30° / 0–40° / 30–40° | 0.007158 / 0.01275 / 0.005596 m·rad |
| GM_T from the slope of the curve (check) | 0.05283 m |
| IMO 2008 IS Code (Part A §2.2) | FAIL (area_0_30, area_0_40, area_30_40, gz_30_plus, gm0) |

Righting-arm curve at fixed trim (GZ in m; starboard down):

| heel [deg] | KN [m] | GZ [m] |
|---|---|---|
| 0 | 0.00000 | 0.00000 |
| 5 | 0.01332 | 0.00461 |
| 10 | 0.02654 | 0.00918 |
| 15 | 0.03958 | 0.01370 |
| 20 | 0.05240 | 0.01819 |
| 25 | 0.06496 | 0.02270 |
| 30 | 0.07728 | 0.02728 |
| 35 | 0.08937 | 0.03202 |
| 40 | 0.10130 | 0.03702 |
| 45 | 0.11321 | 0.04249 |
| 50 | 0.12531 | 0.04871 |
| 55 | 0.13803 | 0.05611 |
| 60 | 0.15195 | 0.06535 |
| 65 | 0.16627 | 0.07564 |
| 70 | 0.18028 | 0.08631 |
| 75 | 0.19397 | 0.09738 |
| 80 | 0.20755 | 0.10907 |
| 85 | 0.21904 | 0.11942 |
| 90 | 0.22658 | 0.12658 |


## CFD results on the geometry

- **The free surface around the hull (3-D)**: The free surface around the hull from the bow quarter (vertical scale ×3), coloured by its elevation. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\render_above.png)
- **Pressure coefficient on the hull (3-D)**: The hull from the bow quarter below the free surface (vertical scale ×2), coloured by the pressure coefficient on the wetted surface (the dry hull is grey), with the computed waterline (black). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\render_hull.png)
- **Streamlines around the hull (3-D)**: 21 streamlines from a rake just ahead of the bow and from just off the bilge, around the hull seen from below the bow quarter and from below the stern quarter (vertical scale ×2), coloured by the axial velocity along them. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\render_streamlines.png)
- **Pressure coefficient on the hull with the computed wave profile**: Side view of the hull (vertical scale ×2) coloured by the pressure coefficient with the hydrostatic head removed, so only the flow's own pressure shows: on the wetted hull C_p reaches +0.38 at the stem and -0.15 at x/L = -0.28. The hull above the computed free surface is grey; the black line is the free surface on the hull, the dashed line the still waterline; its highest crest stands 33.7 mm above it at the stem. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\hull_cp.png)
- **Skin friction on the hull with limiting streamlines**: Side view (vertical scale ×2) coloured by the local skin-friction coefficient on the wetted hull; the dry hull above the computed free surface is grey. C_f is highest at the stern (0.0072 at the 99.5th percentile); its median over the wetted hull is 0.0030. White lines follow the wall-shear direction (limiting streamlines): the near-wall flow is drawn down (-2.4° on average) in the forebody and drawn up (+3.4° on average) in the afterbody. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\hull_friction.png)
- **Axial skin friction on the hull, side and bottom, with the reversed flow marked**: The axial skin friction on the wetted hull, from the side and from below; red is the flow going aft, blue against it. Reversed flow (black dots, C_fx < 0) covers 0.03 % of the wetted surface, at x/L 0.99; 0.03 % on the side and 0.00 % on the bottom. Reversed flow on a hull is where its boundary layer has separated or recirculates (behind a transom, a blunt run, a skeg). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\separation_map.png)
- **Pressure coefficient along the girth of the hull, station by station**: The pressure coefficient C_p along the wetted girth of the hull (keel 0, waterline 1) at 7 stations, the suction plotted upwards; right, the same sections. The lowest pressure is at x/L 0.30, 0.90 of the girth from the keel (C_p -0.085). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\girth_cp.png)
- **Pressure coefficient on the bottom of the hull, from below**: The pressure coefficient on the bottom of the hull, seen from below; the bottom is 44 % of the wetted surface. The side views show the bottom only edge-on. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\hull_bottom.png)
- **Wall y+ on the hull**: Side view (vertical scale ×2) coloured by the y+ of the first cell on the wetted hull; the dry hull above the computed free surface is grey. The area-weighted mean is 47.4, 97 % of the wetted area is in the target band 25 to 100; 16 % of the wetted mesh points lie in the buffer layer (5 < y+ < 30), where the wall treatment is least exact. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\hull_yplus.png)
- **Where the resistance comes from: distribution along the hull**: Resistance per metre of hull length for the whole ship, from the forces on every hull face: the hydrodynamic pressure (the still-water head removed), the friction and their sum, over the sectional-area curve (grey); below, the resistance accumulated from the bow. The pressure part is 1.152 N and the friction 4.184 N (Fluent: 1.152 N and 4.184 N); the static-pressure integral of the faces reproduces Fluent's pressure force to 0.0 % and the wall-shear integral its viscous force to 0.0 %. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\resistance_x.png)
- **Wave pattern with the hull waterline, the Kelvin wedge and the wave cuts**: Plan view of the free-surface elevation with the hull at its computed waterline (grey), the Kelvin wedge of 19.47° from the stem (dash-dot) and the three longitudinal wave cuts (dotted). Crests are red, troughs blue; the diverging and transverse waves stay inside the wedge. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\wave_plan.png)
- **Longitudinal wave cuts**: Free-surface elevation along three lines parallel to the centre plane (y/L = 0.1, 0.2, 0.3), the wave cuts a towing tank measures. The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\wave_cuts.png)
- **Flow around the hull at half draught**: Horizontal plane at z = -0.083 m (half the draught) coloured by the axial velocity u/V, with streamlines and the hull section (grey): u/V falls to 0.60 ahead of the stem, reaches 1.05 beside the hull, is as low as 0.51 in the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\flow_mid.png)
- **Axial velocity at the propeller plane with the hull section and the disk**: Axial velocity ratio u/V on the plane x = 1.537 m, looking forward, with the propeller disk (D = 0.108 m, dashed) and its hub and the free surface (blue line). The contours show how far the hull's boundary layer reaches into the disk. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\wake_plane.png)
- **Flow through transverse sections along the hull and in the wake**: Sections at 9 stations, looking forward (both sides): the axial velocity u/V in colour and the velocity in the plane of the section as arrows (the key gives 0.12 V); the free surface is the blue line, the hull section grey. Just behind the stern u/V falls to 0.32. The arrows show the flow going round the bilge and the secondary flow that feeds the wake. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\sections_flow.png)
- **Axial vorticity in the transverse sections**: The same sections coloured by the axial vorticity ωx L/V (red anticlockwise, blue clockwise, looking forward; the mirrored side has the opposite sign), with u/V contours at 0.6, 0.8 and 0.95 and the in-plane velocity as arrows. A concentrated patch at the bilge that travels aft and down is a bilge vortex. The velocities are smoothed over 24 mm (about one cell of the wake zone) before they are differentiated, and the band at the free surface is left out. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\sections_vorticity.png)
- **Flow on the centre plane**: The centre plane y = 0 (vertical scale ×6): top, the axial velocity u/V with streamlines of the flow in the plane; bottom, the pressure coefficient of the flow (Fluent's static pressure less the still-water head, over ½ρV²). The hull profile is grey, the free surface the blue line: the bow wave, the stagnation pressure at the stem and the boundary layer thickening along the keel to the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\centre_plane.png)
- **Flow around the hull at four depths**: Horizontal planes at four depths, coloured by the axial velocity u/V, with streamlines of the flow in the plane and the hull section (grey). Near the surface the flow follows the waterline; near the keel it shows how the water passes under and round the bilge, and the width and depth of the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\depth_planes.png)
- **Flow into the propeller disk**: The propeller plane looking forward: the axial velocity u/V with the in-plane velocity as arrows, the disk (dashed) and the hull section; then u/V and the tangential velocity u_t/V around the disk at four radii (tangential positive clockwise looking forward). Harmonic amplitudes of the axial wake at 0.7 R, orders 1 to 5: 0.136, 0.100, 0.035, 0.044, 0.013. This is the nominal wake: the hull without a working propeller. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\propeller_flow.png)
- **Boundary layer on the hull side**: Velocity along the wall against the distance from the hull, on the side at mid-draught, at four stations; the dotted lines mark δ₉₉, where the velocity reaches 99 % of its outer value. Each point is one cell the hull normal passes through, at its centre and its wall distance as Fluent stores them. Each profile starts at the centre of the first cell (1.56 mm from the wall): below it the wall function of the turbulence model applies, so the profile does not go to zero. Right: the thickness along the hull against a turbulent flat plate of the same length; a thicker layer towards the stern is the effect of the hull's afterbody shape. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\views\boundary_layer.png)

## Figures

- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\convergence_cd_cf.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\forces_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\force_shares.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\wall_time.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\attitude_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\wave_profile_hull.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\wave_pattern.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\free_surface_profile.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\fluent_wave_elevation_contour.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\mesh_hull_surface.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\mesh_midplane_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\mesh_midship_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\mesh_free_surface_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\yplus_histogram.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop\post\nominal_wake.png

## Coefficients averaged over the drag's oscillation

- R_T and the coefficients are means over two periods of 102 iterations (iterations 547 to 750): R_T runs from 5.257 N to 5.596 N over it (the last iteration 5.337 N).
- C_T = 0.00425926 ± 3.13 % (iterative uncertainty: half the range over 204 iterations, two periods of 102 iterations); C_F = 0.00328341, C_P = 0.000975856
- over two periods of 102 iterations (iterations 547 to 750): R_T min 5.257 N, mean 5.423 N, max 5.596 N; C_T min 0.00413, mean 0.00426, max 0.00440
- the final iteration stands -1.59 % from that mean
