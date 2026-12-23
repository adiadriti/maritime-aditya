# Still-water resistance — naval_dtmb5415_combatant_cpp

> **CHECK** — Plausible, with values to check: steady drag: the drag has not settled: over the last 70 iterations it varied by 1.82 % and drifted by 1.62 % (the steady-drag check allows 0.5 % and 0.125 %); the resistance given is not a settled value: continue the solve.

Speed 10.29 m/s (20 kn), Fn = 0.2757, Re = 1.229e+09, LWL = 142 m, T = 6.15 m, displacement 8646 t, WSA (full, static reference) = 2885.4 m², dynamic wetted area 2876 m²; full domain.

## Coefficients (full ship, wetted-surface based)

| Quantity | CFD (Fluent VOF/SST) | Empirical |
|---|---|---|
| C_T | 0.00333 | Holtrop-Mennen 0.00246 |
| C_F (CFD shear) | 0.00152 | ITTC-57 0.00149 |
| C_P (CFD pressure) | 0.00181 | — |
| C_R = C_T − C_F | 0.00181 | — |
| C_W ≈ C_T − (1+k)·C_F,ITTC | 0.00183 | Holtrop C_W = 0.00080 |
| (1+k) used | 1.0000 (Holtrop) | — |
| R_T [N] | 521120.8546 | 384922.0089 |
| P_E [W] | 5361754.5703 | 3960419.7803 |

## Fluent monitors (full domain, reference area = wetted area)

- C_d (drag report) = 0.003210998584788283
- C_f (friction expression) = 0.001519637380630806
- vertical force coefficient C_z = 0.5078293788153948, pitch moment coefficient C_m = 0.000995571504445242 (about x +1.917, y +0, z +1.4 m, CFD frame)
- reference area (model, static) = 2885.38 m²; force source: reduction

## Forces and moments about the centre of gravity (captive hull, whole ship)

- net vertical force (buoyancy at rest 8.482e+07 N removed) = -4.853e+06 N (up +)
- moments about the CG (x +1.931, y +0, z +1.4 m, CFD frame): pitch 2.334e+07 N·m (+ bow up) without the buoyancy at rest (total 2.333e+07 N·m), roll 7.032e+04 N·m, yaw -1.604e+05 N·m
- tow force at the height of the CG: moment about the CG 0 N·m; trimming moment 2.334e+07 N·m (+ bow up)
- free hull, linear hydrostatic response: sinkage at midship 233 mm, at the FP 265 mm, at the AP 202 mm (down +); trim 0.0254 deg (bow down +); heel -0.0238 deg (starboard down +)
- linear hydrostatic response of the free hull to the hydrodynamic force and moment of the captive run (the still-water pressure integrated over the CFD hull faces removed): the LCF sinks by the vertical force over rho g A_WP and the hull trims by the moment about the LCF over rho g V GM_L; heave and pitch are coupled through the moment reference (the CG); the tow or thrust force acts horizontally at the height of the CG. Sinkage down +, trim bow down +.

## Convergence marks

- numerical (all scaled residuals below 0.001): not reached; last maximum residual 6.73e-02 (continuity)
- engineering (cd_drag within 0.5 % over 70 iterations): not reached; band 1.82 % (limit 0.5 %), drift 0.85 % (limit 0.25 %), trend 1.62 % (limit 0.125 %)
- stop policy: engineering; a saved state taken before the configured count

What the checks say: The largest residual is continuity at 6.7e-02, 67.3 times the 0.001 target; it is falling (1.44 decades per 1000 iterations over the last 200), which would reach the target in about 1,300 more iterations. The drag coefficient varies by 1.82 % over the last 70 iterations (0.5 % allowed), has moved by 0.85 % between the two halves of that window (0.25 % allowed) and is still drifting (1.62 % over the last 70 iterations; 0.125 % allowed), so the steady-drag check is not yet held. Its mean over the window is 0.0031707. Iterative uncertainty of the drag coefficient: about ±0.91 % (half its range over the last 70 iterations). The solve stops early once the steady-drag check holds.

## Wall y+ on the hull

- area-weighted mean 6523.1, min 1.9e+02, max 9.04e+03, p5 1570.5, p50 3263.1, p95 8161.4
- target 300.0, band 150 .. 600: 0 % of the wetted area inside → poor

## Nominal wake at the propeller plane

- disk x = 65 m, z = -4.65 m, D = 6.15 m (hub 1.845 m)
- nominal wake fraction w_n = 0.0572 (mean u/V = 0.9428); r-weighted 0.0580; local range 0.016 .. 0.312

## Wave profile on the hull

- max elevation 3.102 m at x = -68.72 m; min -0.5986 m (199 points)

## Centre of gravity and stability (hydrostatics)

| Quantity | Value |
|---|---|
| Length on the waterline LWL | 142 m |
| Beam on the waterline BWL | 19.06 m |
| Draught T | 6.15 m |
| Displacement volume | 8427.1 m³ |
| Displacement mass | 8646.4 t |
| Wetted surface at rest | 2885.4 m² |
| Waterplane area A_WP | 2104.9 m² |
| Block coefficient C_B | 0.5063 |
| Prismatic C_P / midship C_M / waterplane C_WP | 0.618 / 0.8192 / 0.7777 |
| LCB from midship (+ fwd) | -1.917 m |
| KB (centre of buoyancy above keel) | 3.745 m |
| LCF from midship (+ fwd) | -9.129 m |
| BM_T / BM_L | 5.801 / 311.8 m |
| KM_T / KM_L | 9.546 / 315.5 m |
| LCG from midship (+ fwd) | -1.931 m (at the LCB of the CFD hull (floats level)) |
| KG (centre of gravity above keel) | 7.55 m (input) |
| TCG (+ starboard) | 0 m |
| GM_T (transverse metacentric height) | 1.996 m |
| GM_L (longitudinal) | 308 m |
| TPC (mass per cm immersion) | 21.6 t/cm |
| MCT 1 cm | 187.5 t·m/cm (with GM_L) |
| Trim at rest from LCG − LCB (bow down +) | 0 deg |
| Heel at rest from TCG (starboard down +) | 0 deg |
| Maximum GZ / at heel | 1.409 m / 50.4 deg |
| Deck-edge immersion | 34.8 deg |
| Area under GZ 0–30° / 0–40° / 30–40° | 0.2404 / 0.4314 / 0.191 m·rad |
| GM_T from the slope of the curve (check) | 1.968 m |
| IMO 2008 IS Code (Part A §2.2) | PASS |

Righting-arm curve at fixed trim (GZ in m; starboard down):

| heel [deg] | KN [m] | GZ [m] |
|---|---|---|
| 0 | -0.00000 | -0.00000 |
| 5 | 0.82200 | 0.16398 |
| 10 | 1.62565 | 0.31461 |
| 15 | 2.41356 | 0.45948 |
| 20 | 3.18659 | 0.60434 |
| 25 | 3.94517 | 0.75441 |
| 30 | 4.69045 | 0.91545 |
| 35 | 5.42571 | 1.09521 |
| 40 | 6.11918 | 1.26614 |
| 45 | 6.71057 | 1.37191 |
| 50 | 7.19200 | 1.40837 |
| 55 | 7.56696 | 1.38236 |
| 60 | 7.84419 | 1.30569 |
| 65 | 8.03119 | 1.18856 |
| 70 | 8.13454 | 1.03986 |
| 75 | 8.15895 | 0.86621 |
| 80 | 8.10071 | 0.66541 |
| 85 | 7.96409 | 0.44282 |
| 90 | 7.75720 | 0.20720 |


## CFD results on the geometry

- **The free surface around the hull (3-D)**: The free surface around the hull from the bow quarter (vertical scale ×3), coloured by its elevation. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\render_above.png)
- **Pressure coefficient on the hull (3-D)**: The hull from the bow quarter below the free surface (vertical scale ×2), coloured by the pressure coefficient on the wetted surface (the dry hull is grey), with the computed waterline (black). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\render_hull.png)
- **Streamlines around the hull (3-D)**: 58 streamlines from a rake just ahead of the bow and from just off the bilge, around the hull seen from below the bow quarter and from below the stern quarter (vertical scale ×2), coloured by the axial velocity along them. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\render_streamlines.png)
- **Pressure coefficient on the hull with the computed wave profile**: Side view of the hull (vertical scale ×2) coloured by the pressure coefficient with the hydrostatic head removed, so only the flow's own pressure shows: on the wetted hull C_p reaches +0.94 at the stem and -0.32 at the stern. The hull above the computed free surface is grey; the black line is the free surface on the hull, the dashed line the still waterline; its highest crest stands 3.1 m above it at the stem. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\hull_cp.png)
- **Skin friction on the hull with limiting streamlines**: Side view (vertical scale ×2) coloured by the local skin-friction coefficient on the wetted hull; the dry hull above the computed free surface is grey. C_f is highest at the stem (0.0024 at the 99.5th percentile); its median over the wetted hull is 0.0013. White lines follow the wall-shear direction (limiting streamlines): the near-wall flow is drawn down (-2.7° on average) in the forebody and drawn up (+1.8° on average) in the afterbody. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\hull_friction.png)
- **Axial skin friction on the hull, side and bottom, with the reversed flow marked**: The axial skin friction on the wetted hull, from the side and from below; red is the flow going aft, blue against it. Reversed flow (black dots, C_fx < 0) covers 0.03 % of the wetted surface, between x/L -0.00 and 1.00; 49 % of it on faces looking fore or aft (the transom); 0.01 % on the side and 0.00 % on the bottom. Reversed flow on a hull is where its boundary layer has separated or recirculates (behind a transom, a blunt run, a skeg). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\separation_map.png)
- **Pressure coefficient along the girth of the hull, station by station**: The pressure coefficient C_p along the wetted girth of the hull (keel 0, waterline 1) at 7 stations, the suction plotted upwards; right, the same sections. The lowest pressure is at x/L 0.50, 0.65 of the girth from the keel (C_p -0.095). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\girth_cp.png)
- **Pressure coefficient on the bottom of the hull, from below**: The pressure coefficient on the bottom of the hull, seen from below; the bottom is 58 % of the wetted surface (35 % of it faces straight down: a flat bottom). The side views show the bottom only edge-on. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\hull_bottom.png)
- **Wall y+ on the hull**: Side view (vertical scale ×2) coloured by the y+ of the first cell on the wetted hull; the dry hull above the computed free surface is grey. The area-weighted mean is 6523.1, 0 % of the wetted area is in the target band 150 to 600; 0 % of the wetted mesh points lie in the buffer layer (5 < y+ < 30), where the wall treatment is least exact. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\hull_yplus.png)
- **Where the resistance comes from: distribution along the hull**: Resistance per metre of hull length for the whole ship, from the forces on every hull face: the hydrodynamic pressure (the still-water head removed), the friction and their sum, over the sectional-area curve (grey); below, the resistance accumulated from the bow. The pressure part is 257092.562 N and the friction 238125.662 N (Fluent: 265034.614 N and 238125.662 N); the static-pressure integral of the faces reproduces Fluent's pressure force to 0.0 % and the wall-shear integral its viscous force to 0.0 %. The transom adds 17.96 kN at the stern (4 % of the resistance), the pressure deficit on its face, drawn as a bar because it acts at one station; transom Froude number 6.00: dry (the flow separates at the lower edge). (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\resistance_x.png)
- **Wave pattern with the hull waterline, the Kelvin wedge and the wave cuts**: Plan view of the free-surface elevation with the hull at its computed waterline (grey), the Kelvin wedge of 19.47° from the stem (dash-dot) and the three longitudinal wave cuts (dotted). Crests are red, troughs blue; the diverging and transverse waves stay inside the wedge. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\wave_plan.png)
- **Longitudinal wave cuts**: Free-surface elevation along three lines parallel to the centre plane (y/L = 0.1, 0.2, 0.3), the wave cuts a towing tank measures. The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\wave_cuts.png)
- **Flow around the hull at half draught**: Horizontal plane at z = -3.075 m (half the draught) coloured by the axial velocity u/V, with streamlines and the hull section (grey): u/V falls to 0.26 ahead of the stem, reaches 1.04 beside the hull, is as low as 0.90 in the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\flow_mid.png)
- **Axial velocity at the propeller plane with the hull section and the disk**: Axial velocity ratio u/V on the plane x = 65.000 m, looking forward, with the propeller disk (D = 6.150 m, dashed) and its hub, the hull section (grey) and the free surface (blue line). The contours show how far the hull's boundary layer reaches into the disk. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\wake_plane.png)
- **Flow through transverse sections along the hull and in the wake**: Sections at 9 stations, looking forward (both sides): the axial velocity u/V in colour and the velocity in the plane of the section as arrows (the key gives 0.12 V); the free surface is the blue line, the hull section grey. Just behind the stern u/V falls to 0.23. The arrows show the flow going round the bilge and the secondary flow that feeds the wake. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\sections_flow.png)
- **Axial vorticity in the transverse sections**: The same sections coloured by the axial vorticity ωx L/V (red anticlockwise, blue clockwise, looking forward; the mirrored side has the opposite sign), with u/V contours at 0.6, 0.8 and 0.95 and the in-plane velocity as arrows. A concentrated patch at the bilge that travels aft and down is a bilge vortex. The velocities are smoothed over 1791 mm (about one cell of the wake zone) before they are differentiated, and the band at the free surface is left out. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\sections_vorticity.png)
- **Flow on the centre plane**: The centre plane y = 0 (vertical scale ×7): top, the axial velocity u/V with streamlines of the flow in the plane; bottom, the pressure coefficient of the flow (Fluent's static pressure less the still-water head, over ½ρV²). The hull profile is grey, the free surface the blue line: the bow wave, the stagnation pressure at the stem and the boundary layer thickening along the keel to the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\centre_plane.png)
- **Flow around the hull at four depths**: Horizontal planes at four depths, coloured by the axial velocity u/V, with streamlines of the flow in the plane and the hull section (grey). Near the surface the flow follows the waterline; near the keel it shows how the water passes under and round the bilge, and the width and depth of the wake behind the stern. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\depth_planes.png)
- **Flow into the propeller disk**: The propeller plane looking forward: the axial velocity u/V with the in-plane velocity as arrows, the disk (dashed) and the hull section; then u/V and the tangential velocity u_t/V around the disk at four radii (tangential positive clockwise looking forward). Harmonic amplitudes of the axial wake at 0.7 R, orders 1 to 5: 0.009, 0.007, 0.005, 0.002, 0.001. This is the nominal wake: the hull without a working propeller. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\propeller_flow.png)
- **Boundary layer on the hull side**: Velocity along the wall against the distance from the hull, on the side at mid-draught, at four stations; the dotted lines mark δ₉₉, where the velocity reaches 99 % of its outer value. Each point is one cell the hull normal passes through, at its centre and its wall distance as Fluent stores them. Each profile starts at the centre of the first cell (95.56 mm from the wall): below it the wall function of the turbulence model applies, so the profile does not go to zero. Right: the thickness along the hull against a turbulent flat plate of the same length; a thicker layer towards the stern is the effect of the hull's afterbody shape. (C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\views\boundary_layer.png)

## Figures

- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\convergence_cd_cf.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\forces_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\force_shares.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\wall_time.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\attitude_history.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\wave_profile_hull.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\wave_pattern.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\free_surface_profile.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\fluent_wave_elevation_contour.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\mesh_hull_surface.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\mesh_midplane_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\mesh_midship_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\mesh_free_surface_cut.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\yplus_histogram.png
- C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo\post\nominal_wake.png

## Coefficients averaged over the drag's oscillation

- R_T and the coefficients are means over 1 whole period of 215 iterations (iterations 217 to 431): R_T runs from 4.941e+05 N to 5.528e+05 N over it (the last iteration 5.032e+05 N).
- C_T = 0.00332562 ± 5.63 % (iterative uncertainty: half the range over 215 iterations, 1 whole period of 215 iterations, between the drag's mean crossings); C_F = 0.00151988, C_P = 0.00180573
- over 1 whole period of 215 iterations (iterations 217 to 431): R_T min 4.941e+05 N, mean 5.211e+05 N, max 5.528e+05 N; C_T min 0.00315, mean 0.00333, max 0.00353
- the final iteration stands -3.45 % from that mean

## Transom

- The transom is partly wet: the water stands 186 mm above its lower edge (62 % of its immersion at rest). Transom Froude number Fn_T = 6.00.
