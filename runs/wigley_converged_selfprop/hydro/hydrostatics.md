# Hydrostatics and parametric set-up (NAPA HYD-style)

| Quantity | Value |
|---|---|
| Waterline length LWL [m] | 3.014 |
| Beam at WL BWL [m] | 0.29677 |
| Draft T [m] | 0.165115 |
| Length overall LOA [m] | 3.014 |
| Displacement volume VOLM [m³] | 0.0619874 |
| Displacement DISP [t] | 0.0618758 |
| Wetted surface WSA [m²] | 1.20995 |
| Waterplane area AWP [m²] | 0.596137 |
| Midship area AM [m²] | 0.0308477 |
| LCB from midship [m] (+fwd) | -2.21845e-05 |
| LCB [% LWL] | -0.000736048 |
| KB (VCB) [m] | 0.104427 |
| LCF from midship [m] | 2.47448e-05 |
| BMT [m] | 0.0484025 |
| BML [m] | 4.36531 |
| KMT [m] | 0.152829 |
| KML [m] | 4.46974 |
| TPC [t/cm] | 0.00595063 |
| MCT1cm [t·m/cm] | 0.000896175 |
| CB | 0.419713 |
| CP | 0.66671 |
| CM | 0.629529 |
| CWP | 0.666472 |
| Freeboard at WL [m] | 0.211635 |
| Speed [m/s] | 1.452 |
| Speed [kn] | 2.82246 |
| Froude number Fn | 0.26703 |
| Reynolds number Re | 4.91445e+06 |
| ITTC-57 Cf | 0.00340755 |
| Holtrop-Mennen R_T [N] | 5.8619 |
| Holtrop-Mennen C_T | 0.00460414 |
| Holtrop (1+k1) | 1.08318 |
| Holtrop P_E [W] | 8.51148 |

## Computational full domain (CFD frame, free surface at z = 0, midship at x = 0)

- x: -6.028 m (inflow) to 9.042 m (outflow)
- y: -4.521 m (port side) to 4.521 m (starboard side)
- z: -0.9907 m (bottom) to 0.3302 m (top)

## Bodies of influence (CFD frame)

- boi_wake: box 7 x 1.3 x 0.32 m at (1.65, 0, -0.025), yaw 0.0 deg; target size 0.04 m
- boi_wedge_1: Kelvin wedge apex (-1.85, 0), half-angle 20.50 deg, length 7.5 m, z -0.095..0.095; target size 0.06 m
- boi_propdisk: cylinder r 0.07 m, h 0.102 m along x at (1.52, 0, -0.108); target size 0.001794 m

## Mesh sizes (metres)

- min_size: 0.00179367
- max_size: 0.15
- face_size_ship: 0.014
- boi_size: 0.04
- prism_first_height: 0.0025
- prism_layers: 10
- prism_growth: 1.18
- growth_rate: 1.2
- curvature_normal_angle: 16.0
- size_factor: 1.0
- prism_band_thickness: 0.0588033
- hull_prisms_enabled: True
- hull_prism_first_height: 0.00148581
- hull_prism_layers: 8
- hull_prism_growth: 1.22
- hull_prism_target_yplus: 50.0
- working_unit: mm
- auto_size: False
- derivation: {'face_size_ship': 'length-scaled workshop value (mesh.auto_size off)', 'boi_size': 'length-scaled workshop value (mesh.auto_size off)', 'min_size': "length-scaled workshop value (mesh.auto_size off); lowered from 0.009 m to the smallest refinement box (0.001794 m), which the mesh's minimum would otherwise override", 'prism_first_height': 'length-scaled workshop value (mesh.auto_size off)', 'prism_layers': 'configured layer count', 'hull_prisms': 'target y+ 50: exactly the value set (no change for the Reynolds number or the mesh quality); 8 layers: configured'}
- cells_per_wavelength_lowest_speed: 33.758574709143595
- cells_per_wavelength_top_speed: 33.758574709143595
- wave_sizing_speed: 1.452

## Hull prism layers (sized at V = 1.452 m/s for y+ = 50)

- first height 1.486 mm, 8 layers, growth 1.22, stack 26.39 mm (flat-plate boundary layer at the stern 51.17 mm)
- y+ at 1.452 m/s: 50.0

## Propeller plane (nominal wake)

- x = 1.534 m, y = 0 m, z = -0.1075 m, D = 0.1076 m, hub 0.01937 m

## Centre of gravity and stability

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
| LCG from midship (+ fwd) | -2.218e-05 m (at the LCB (floats level)) |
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

## What was found on the hull

- stern: pointed (no transom)
- bulbous bow: no
- flat bottom: 0 % of the wetted surface; parallel middle body: none
- scale: model (Re 4.91e+06, Fn 0.267); transverse wavelength 1.35 m at the lowest and 1.35 m at the highest speed
- propeller disk: x +1.534 m, z -0.1075 m, D 108 mm (the largest disk that fits the stern: D 0.1076 m, 0.25 D behind the hull's aft end, the tip 0.035 D above the base line; tip clearance 0.25 D (asked 0.25 D), 0.7 R clearance 0.25 D (asked 0.25 D), tip immersion 0.50 D; the shaft centre 0.05758 m above the base line, 0.02718 m aft of the aft end of the waterline; the diameter asked, 0.1238 m, did not fit)

## How the set-up was sized

- hull face size: 14 mm — length-scaled workshop value (mesh.auto_size off)
- smallest surface size: 1.79 mm — length-scaled workshop value (mesh.auto_size off); lowered from 0.009 m to the smallest refinement box (0.001794 m), which the mesh's minimum would otherwise override
- wave-zone cell size: 40 mm — length-scaled workshop value (mesh.auto_size off)
- free-surface first cell height: 2.5 mm — length-scaled workshop value (mesh.auto_size off)
- free-surface band: 10 layers, 58.8 mm — configured layer count
- hull prism layers: 8 layers from 1.49 mm, target y+ 50 — target y+ 50: exactly the value set (no change for the Reynolds number or the mesh quality); 8 layers: configured
- inflow at -6.028 m — 1.5 L ahead of the hull
- outflow at +9.042 m — 2.5 L behind the hull
- bottom at -0.9907 m — 6 T below the free surface
- top at +0.3302 m — 2 T above the free surface
- refinement box boi_wake: 40 mm cells — near-hull and near-wake wave refinement (34 cells/wavelength)
- refinement box boi_wedge_1: 60 mm cells — Kelvin 19.47 deg wave wedge
- refinement box boi_propdisk: 1.79 mm cells — the working propeller disk: three cells across its thickness, from the inflow plane to behind it
