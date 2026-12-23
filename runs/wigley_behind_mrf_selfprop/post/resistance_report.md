# Still-water resistance — wigley_behind_mrf_selfprop

> **CHECK** — Plausible, with values to check: against Holtrop-Mennen: C_T is 3.09 times the Holtrop-Mennen estimate of this hull (0.004604); the two usually agree within about 30 % for ordinary hulls: check the convergence marks, and the hull's fit to the method; friction: the friction from the wall shear is 2.31 times the ITTC-57 line: usually within 0.5-2; check the hull y+ and the prism layers; steady drag: only 120 iterations: too few to tell whether the drag has settled (the steady-drag check needs at least 450), and the drag varied by 1.94e+03 % over them; the resistance given is not a settled value: continue the solve.

Speed 1.452 m/s (2.82 kn), Fn = 0.2670, Re = 4.914e+06, LWL = 3.014 m, T = 0.1651 m, displacement 0.06188 t, WSA (full, static reference) = 1.21 m², dynamic wetted area 1.2167 m²; full domain.

## Coefficients (full ship, wetted-surface based)

| Quantity | CFD (Fluent VOF/SST) | Empirical |
|---|---|---|
| C_T | 0.01423 | Holtrop-Mennen 0.00460 |
| C_F (CFD shear) | 0.00786 | ITTC-57 0.00341 |
| C_P (CFD pressure) | 0.00637 | — |
| C_R = C_T − C_F | 0.00637 | — |
| C_W ≈ C_T − (1+k)·C_F,ITTC | 0.01054 | Holtrop C_W = 0.00091 |
| (1+k) used | 1.0832 (Holtrop) | — |
| R_T [N] | 18.1174 | 5.8619 |
| P_E [W] | 26.3065 | 8.5115 |

## Fluent monitors (full domain, reference area = wetted area)

- C_d (drag report) = 0.01423004818165977
- C_f (friction expression) = 0.007862456564591806
- vertical force coefficient C_z = 0.4726321942644808, pitch moment coefficient C_m = 0.00888656030872015 (about x +2.218e-05, y +0, z -0.06512 m, CFD frame)
- reference area (model, static) = 1.20995 m²; force source: reduction

## Forces and moments about the centre of gravity (captive hull, whole ship)

- net vertical force (buoyancy at rest 607 N removed) = -3.672 N (up +)
- moments about the CG (x +2.113e-05, y +0, z -0.06512 m, CFD frame): pitch 34.1 N·m (+ bow up) without the buoyancy at rest (total 34.1 N·m), roll -0.003323 N·m, yaw 0.2642 N·m
- tow force at the height of the CG: moment about the CG 0 N·m; trimming moment 34.1 N·m (+ bow up)
- free hull, linear hydrostatic response: sinkage at midship 0.629 mm, at the FP -18.7 mm, at the AP 20 mm (down +); trim -0.737 deg (bow down +); heel 0.00594 deg (starboard down +)
- linear hydrostatic response of the free hull to the hydrodynamic force and moment of the captive run (the still-water pressure integrated over the CFD hull faces removed): the LCF sinks by the vertical force over rho g A_WP and the hull trims by the moment about the LCF over rho g V GM_L; heave and pitch are coupled through the moment reference (the CG); the tow or thrust force acts horizontally at the height of the CG. Sinkage down +, trim bow down +.

## Convergence marks

- numerical (all scaled residuals below 0.001): not reached; last maximum residual 1.03e-02 (k)
- engineering (cd_drag within 0.5 % over 200 iterations): not reached; band 1939.46 % (limit 0.5 %)
- stop policy: engineering; a saved state taken before the configured count

What the checks say: The largest residual is k at 1.0e-02, 10.3 times the 0.001 target; it is falling (6.40 decades per 1000 iterations over the last 120), which would reach the target in about 160 more iterations (the check counts only from iteration 450). The steady-drag check starts at iteration 450 and looks at the last 200 iterations (120 values of the drag coefficient so far). The solve stops early once the steady-drag check holds.

## Wall y+ on the hull

- area-weighted mean 72.3, min 12, max 293, p5 43.6, p50 72.8, p95 123.6
- target 50.0, band 25 .. 100: 97 % of the wetted area inside → good

## Nominal wake at the propeller plane

- disk x = 1.537 m, z = -0.1075 m, D = 0.1076 m (hub 0.01937 m)
- nominal wake fraction w_n = 0.0752 (mean u/V = 0.9248); r-weighted 0.0700; local range -0.372 .. 1.092

## Wave profile on the hull

- max elevation 0.01452 m at x = -1.43 m; min -0.008562 m (192 points)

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
| LCG from midship (+ fwd) | -2.113e-05 m (at the LCB of the CFD hull (floats level)) |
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

- **The free surface around the hull (3-D)**: The free surface around the hull from the bow quarter (vertical scale ×3), coloured by its elevation. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\render_above.png)
- **Pressure coefficient on the hull (3-D)**: The hull from the bow quarter below the free surface (vertical scale ×2), coloured by the pressure coefficient on the wetted surface (the dry hull is grey), with the computed waterline (black). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\render_hull.png)
- **Streamlines around the hull (3-D)**: 56 streamlines from a rake just ahead of the bow and from just off the bilge, around the hull seen from below the bow quarter and from below the stern quarter (vertical scale ×2), coloured by the axial velocity along them. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\render_streamlines.png)
- **Pressure coefficient on the hull with the computed wave profile**: Side view of the hull (vertical scale ×2) coloured by the pressure coefficient with the hydrostatic head removed, so only the flow's own pressure shows: on the wetted hull C_p reaches +0.64 at the stern and -0.18 in the afterbody (x/L = +0.40). The hull above the computed free surface is grey; the black line is the free surface on the hull, the dashed line the still waterline; its highest crest stands 14.5 mm above it at the stem. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\hull_cp.png)
- **Skin friction on the hull with limiting streamlines**: Side view (vertical scale ×2) coloured by the local skin-friction coefficient on the wetted hull; the dry hull above the computed free surface is grey. C_f is highest in the forebody (x/L = -0.44) and in the afterbody (x/L = +0.38) (0.0089 at the 99.5th percentile); its median over the wetted hull is 0.0079. White lines follow the wall-shear direction (limiting streamlines): the near-wall flow is nearly level (+0.2°) in the forebody and nearly level (+0.4°) in the afterbody. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\hull_friction.png)
- **Axial skin friction on the hull, side and bottom, with the reversed flow marked**: The axial skin friction on the wetted hull, from the side and from below; red is the flow going aft, blue against it. No reversed flow on the wetted hull (C_fx > 0 everywhere): the boundary layer stays attached. Reversed flow on a hull is where its boundary layer has separated or recirculates (behind a transom, a blunt run, a skeg). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\separation_map.png)
- **Pressure coefficient along the girth of the hull, station by station**: The pressure coefficient C_p along the wetted girth of the hull (keel 0, waterline 1) at 7 stations, the suction plotted upwards; right, the same sections. The lowest pressure is at x/L 0.95, 0.53 of the girth from the keel (C_p -0.165). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\girth_cp.png)
- **Pressure coefficient on the bottom of the hull, from below**: The pressure coefficient on the bottom of the hull, seen from below; the bottom is 43 % of the wetted surface. The side views show the bottom only edge-on. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\hull_bottom.png)
- **Wall y+ on the hull**: Side view (vertical scale ×2) coloured by the y+ of the first cell on the wetted hull; the dry hull above the computed free surface is grey. The area-weighted mean is 72.3, 97 % of the wetted area is in the target band 25 to 100; 1 % of the wetted mesh points lie in the buffer layer (5 < y+ < 30), where the wall treatment is least exact. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\hull_yplus.png)
- **Where the resistance comes from: distribution along the hull**: Resistance per metre of hull length for the whole ship, from the forces on every hull face: the hydrodynamic pressure (the still-water head removed), the friction and their sum, over the sectional-area curve (grey); below, the resistance accumulated from the bow. The pressure part is 8.108 N and the friction 10.010 N (Fluent: 8.107 N and 10.010 N); the static-pressure integral of the faces reproduces Fluent's pressure force to 0.0 % and the wall-shear integral its viscous force to 0.0 %. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\resistance_x.png)
- **Wave pattern with the hull waterline, the Kelvin wedge and the wave cuts**: Plan view of the free-surface elevation with the hull at its computed waterline (grey), the Kelvin wedge of 19.47° from the stem (dash-dot) and the three longitudinal wave cuts (dotted). Crests are red, troughs blue; the diverging and transverse waves stay inside the wedge. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\wave_plan.png)
- **Longitudinal wave cuts**: Free-surface elevation along three lines parallel to the centre plane (y/L = 0.1, 0.2, 0.3), the wave cuts a towing tank measures. The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\wave_cuts.png)
- **Flow around the hull at half draught**: Horizontal plane at z = -0.083 m (half the draught) coloured by the axial velocity u/V, with streamlines and the hull section (grey): u/V falls to 0.28 ahead of the stem, reaches 1.23 beside the hull, is as low as 0.87 in the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\flow_mid.png)
- **Axial velocity at the propeller plane with the hull section and the disk**: Axial velocity ratio u/V on the plane x = 1.537 m, looking forward, with the propeller disk (D = 0.108 m, dashed) and its hub and the free surface (blue line). The contours show how far the hull's boundary layer reaches into the disk. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\wake_plane.png)
- **Flow through transverse sections along the hull and in the wake**: Sections at 9 stations, looking forward (both sides): the axial velocity u/V in colour and the velocity in the plane of the section as arrows (the key gives 0.08 V); the free surface is the blue line, the hull section grey. Just behind the stern u/V falls to 0.98. The arrows show the flow going round the bilge and the secondary flow that feeds the wake. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\sections_flow.png)
- **Axial vorticity in the transverse sections**: The same sections coloured by the axial vorticity ωx L/V (red anticlockwise, blue clockwise, looking forward; the mirrored side has the opposite sign), with u/V contours at 0.6, 0.8 and 0.95 and the in-plane velocity as arrows. A concentrated patch at the bilge that travels aft and down is a bilge vortex. The velocities are smoothed over 30 mm (about one cell of the wake zone) before they are differentiated, and the band at the free surface is left out. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\sections_vorticity.png)
- **Flow on the centre plane**: The centre plane y = 0 (vertical scale ×6): top, the axial velocity u/V with streamlines of the flow in the plane; bottom, the pressure coefficient of the flow (Fluent's static pressure less the still-water head, over ½ρV²). The hull profile is grey, the free surface the blue line: the bow wave, the stagnation pressure at the stem and the boundary layer thickening along the keel to the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\centre_plane.png)
- **Flow around the hull at four depths**: Horizontal planes at four depths, coloured by the axial velocity u/V, with streamlines of the flow in the plane and the hull section (grey). Near the surface the flow follows the waterline; near the keel it shows how the water passes under and round the bilge, and the width and depth of the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\depth_planes.png)
- **Flow into the propeller disk**: The propeller plane looking forward: the axial velocity u/V with the in-plane velocity as arrows, the disk (dashed) and the hull section; then u/V and the tangential velocity u_t/V around the disk at four radii (tangential positive clockwise looking forward). This is the nominal wake: the hull without a working propeller. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\propeller_flow.png)
- **Boundary layer on the hull side**: Velocity along the wall against the distance from the hull, on the side at mid-draught, at four stations; the dotted lines mark δ₉₉, where the velocity reaches 99 % of its outer value. Each point is one cell the hull normal passes through, at its centre and its wall distance as Fluent stores them. Each profile starts at the centre of the first cell (3.20 mm from the wall): below it the wall function of the turbulence model applies, so the profile does not go to zero. Right: the thickness along the hull against a turbulent flat plate of the same length; a thicker layer towards the stern is the effect of the hull's afterbody shape. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\views\boundary_layer.png)

## Figures

- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\convergence_cd_cf.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\forces_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\force_shares.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\wall_time.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\attitude_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\wave_profile_hull.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\wave_pattern.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\free_surface_profile.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\fluent_wave_elevation_contour.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\mesh_hull_surface.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\mesh_midplane_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\mesh_midship_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\mesh_free_surface_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\yplus_histogram.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop\post\nominal_wake.png

## Coefficients averaged over the drag's oscillation

- R_T and the coefficients are the last iteration's: no whole swing of the drag was found; over the last 120 iterations (iterations 1 to 120) R_T ran from 18.12 N to 923.1 N, mean 46.66 N.
- C_T = 0.0366509 ± 969.73 % (iterative uncertainty: half the range over 120 iterations, no oscillation found: the last iterations); C_F = 0.00724519, C_P = 0.0294057
- over the last 120 iterations (iterations 1 to 120; no whole swing of the drag found): R_T min 18.12 N, mean 46.66 N, max 923.1 N; C_T min 0.01423, mean 0.03665, max 0.72506
- the final iteration stands -61.17 % from that mean
