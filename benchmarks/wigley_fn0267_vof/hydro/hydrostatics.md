# Hydrostatics and parametric set-up (NAPA HYD-style)

| Quantity | Value |
|---|---|
| Waterline length LWL [m] | 3 |
| Beam at WL BWL [m] | 0.3 |
| Draft T [m] | 0.1875 |
| Length overall LOA [m] | 3 |
| Displacement volume VOLM [m³] | 0.0749755 |
| Displacement DISP [t] | 0.0748406 |
| Wetted surface WSA [m²] | 1.3389 |
| Waterplane area AWP [m²] | 0.599958 |
| Midship area AM [m²] | 0.0374904 |
| LCB from midship [m] (+fwd) | -0.000110968 |
| LCB [% LWL] | -0.00369892 |
| KB (VCB) [m] | 0.1172 |
| LCF from midship [m] | 2.12972e-17 |
| BMT [m] | 0.0411496 |
| BML [m] | 3.60076 |
| KMT [m] | 0.158349 |
| KML [m] | 3.71796 |
| TPC [t/cm] | 0.00598878 |
| MCT1cm [t·m/cm] | 0.000898276 |
| CB | 0.444299 |
| CP | 0.66662 |
| CM | 0.666495 |
| CWP | 0.66662 |
| Freeboard at WL [m] | 0.1875 |
| Speed [m/s] | 1.44805 |
| Speed [kn] | 2.81478 |
| Froude number Fn | 0.26697 |
| Reynolds number Re | 4.32768e+06 |
| ITTC-57 Cf | 0.00348921 |
| Holtrop-Mennen R_T [N] | 6.67816 |
| Holtrop-Mennen C_T | 0.004766 |
| Holtrop (1+k1) | 1.08999 |
| Holtrop P_E [W] | 9.67031 |

## Computational half domain (CFD frame, free surface at z = 0, midship at x = 0)

- x: -3.75 m (inflow) to 6 m (outflow)
- y: 0 (midplane/symmetry) to 2.7 m (side)
- z: -1.031 m (bottom) to 0.2812 m (top)

## Bodies of influence (CFD frame)

- boi_wake: box 10.3 x 1.2 x 0.431 m at (1.12, 0.45, -0.0281), yaw 0.0 deg; target size 0.0472 m

## Mesh sizes (metres)

- min_size: 0.0118
- max_size: 0.1062
- face_size_ship: 0.0118
- boi_size: 0.0472
- prism_first_height: 0.00126153
- prism_layers: 16
- prism_growth: 1.09
- growth_rate: 1.22
- curvature_normal_angle: 18.0
- size_factor: 1.18
- prism_band_thickness: 0.0416349
- hull_prisms_enabled: True
- hull_prism_first_height: 0.00149369
- hull_prism_layers: 8
- hull_prism_growth: 1.2
- hull_prism_target_yplus: 45.0
- working_unit: cm
- auto_size: True
- derivation: {'face_size_ship': 'L-scaled workshop value', 'boi_size': 'L-scaled workshop value (34 cells per wavelength at the speed the mesh is sized for)', 'min_size': 'L-scaled workshop value', 'prism_first_height': 'V_min^2/2g / 100 (low waves at the lowest speed)', 'prism_layers': 'configured layer count', 'hull_prisms': 'target y+ 45: configured value; 8 layers: configured'}
- cells_per_wavelength_lowest_speed: 28.463238382008313
- cells_per_wavelength_top_speed: 28.463238382008313
- wave_sizing_speed: 1.44805

## Hull prism layers (sized at V = 1.448 m/s for y+ = 45)

- first height 1.494 mm, 8 layers, growth 1.2, stack 24.64 mm (flat-plate boundary layer at the stern 52.25 mm)
- y+ at 1.448 m/s: 45.0

## Centre of gravity and stability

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

## What was found on the hull

- stern: pointed (no transom)
- bulbous bow: no
- flat bottom: 0 % of the wetted surface; parallel middle body: none
- scale: model (Re 4.33e+06, Fn 0.267); transverse wavelength 1.34 m at the lowest and 1.34 m at the highest speed

## How the set-up was sized

- hull face size: 11.8 mm — L-scaled workshop value
- smallest surface size: 11.8 mm — L-scaled workshop value
- wave-zone cell size: 47.2 mm — L-scaled workshop value (34 cells per wavelength at the speed the mesh is sized for)
- free-surface first cell height: 1.26 mm — V_min^2/2g / 100 (low waves at the lowest speed)
- free-surface band: 16 layers, 41.6 mm — configured layer count
- hull prism layers: 8 layers from 1.49 mm, target y+ 45 — target y+ 45: configured value; 8 layers: configured
- inflow at -3.75 m — 0.75 L ahead of the hull
- outflow at +6 m — 1.5 L behind the hull
- bottom at -1.031 m — 5.5 T below the free surface
- top at +0.2812 m — 1.5 T above the free surface
- refinement box boi_wake: 47.2 mm cells — the wave zone around the hull and its near wake
