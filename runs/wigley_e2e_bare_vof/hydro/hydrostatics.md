# Hydrostatics and parametric set-up (NAPA HYD-style)

| Quantity | Value |
|---|---|
| Waterline length LWL [m] | 3.014 |
| Beam at WL BWL [m] | 0.30137 |
| Draft T [m] | 0.188375 |
| Length overall LOA [m] | 3.014 |
| Displacement volume VOLM [m³] | 0.0759939 |
| Displacement DISP [t] | 0.0758572 |
| Wetted surface WSA [m²] | 1.35157 |
| Waterplane area AWP [m²] | 0.605036 |
| Midship area AM [m²] | 0.0378216 |
| LCB from midship [m] (+fwd) | -1.91218e-05 |
| LCB [% LWL] | -0.000634432 |
| KB (VCB) [m] | 0.117761 |
| LCF from midship [m] | -2.30332e-05 |
| BMT [m] | 0.0413129 |
| BML [m] | 3.61073 |
| KMT [m] | 0.159074 |
| KML [m] | 3.72849 |
| TPC [t/cm] | 0.00603947 |
| MCT1cm [t·m/cm] | 0.000908758 |
| CB | 0.444133 |
| CP | 0.666646 |
| CM | 0.66622 |
| CWP | 0.666098 |
| Freeboard at WL [m] | 0.188375 |
| Speed [m/s] | 1.452 |
| Speed [kn] | 2.82246 |
| Froude number Fn | 0.26703 |
| Reynolds number Re | 4.91445e+06 |
| ITTC-57 Cf | 0.00340755 |
| Holtrop-Mennen R_T [N] | 6.65222 |
| Holtrop-Mennen C_T | 0.00467743 |
| Holtrop (1+k1) | 1.08998 |
| Holtrop P_E [W] | 9.65903 |

## Computational full domain (CFD frame, free surface at z = 0, midship at x = 0)

- x: -6.028 m (inflow) to 9.042 m (outflow)
- y: -4.521 m (port side) to 4.521 m (starboard side)
- z: -1.13 m (bottom) to 0.3767 m (top)

## Bodies of influence (CFD frame)

- boi_wake: box 15.7 x 1.93 x 0.405 m at (1.51, 0, -0.033), yaw 0.0 deg; target size 0.04 m

## Mesh sizes (metres)

- min_size: 0.009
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
- hull_prism_first_height: 0.00133723
- hull_prism_layers: 6
- hull_prism_growth: 1.2
- hull_prism_target_yplus: 45.0
- working_unit: mm
- auto_size: False
- derivation: {'face_size_ship': 'length-scaled workshop value (mesh.auto_size off)', 'boi_size': 'length-scaled workshop value (mesh.auto_size off)', 'min_size': 'length-scaled workshop value (mesh.auto_size off)', 'prism_first_height': 'length-scaled workshop value (mesh.auto_size off)', 'prism_layers': 'configured layer count', 'hull_prisms': 'target y+ 45: exactly the value set (no change for the Reynolds number or the mesh quality); 6 layers: configured'}
- cells_per_wavelength_lowest_speed: 33.758574709143595
- cells_per_wavelength_top_speed: 33.758574709143595
- wave_sizing_speed: 1.452

## Hull prism layers (sized at V = 1.452 m/s for y+ = 45)

- first height 1.337 mm, 6 layers, growth 1.2, stack 13.28 mm (flat-plate boundary layer at the stern 51.17 mm)
- y+ at 1.452 m/s: 45.0

## Propeller plane (nominal wake)

- x = 1.539 m, y = 0 m, z = -0.1229 m, D = 0.1224 m, hub 0.02204 m

## Centre of gravity and stability

| Quantity | Value |
|---|---|
| Length on the waterline LWL | 3.014 m |
| Beam on the waterline BWL | 0.30137 m |
| Draught T | 0.18837 m |
| Displacement volume | 0.075994 m³ |
| Displacement mass | 75.857 kg |
| Wetted surface at rest | 1.3516 m² |
| Waterplane area A_WP | 0.60504 m² |
| Block coefficient C_B | 0.4441 |
| Prismatic C_P / midship C_M / waterplane C_WP | 0.6666 / 0.6662 / 0.6661 |
| LCB from midship (+ fwd) | -1.912e-05 m |
| KB (centre of buoyancy above keel) | 0.1178 m |
| LCF from midship (+ fwd) | -2.303e-05 m |
| BM_T / BM_L | 0.04131 / 3.611 m |
| KM_T / KM_L | 0.1591 / 3.728 m |
| LCG from midship (+ fwd) | -1.912e-05 m (at the LCB (floats level)) |
| KG (centre of gravity above keel) | 0.1 m (input) |
| TCG (+ starboard) | 0 m |
| GM_T (transverse metacentric height) | 0.05907 m |
| GM_L (longitudinal) | 3.628 m |
| TPC (mass per cm immersion) | 6.039 kg/cm |
| MCT 1 cm | 0.9132 kg·m/cm (with GM_L) |
| Trim at rest from LCG − LCB (bow down +) | 0 deg |
| Heel at rest from TCG (starboard down +) | 0 deg |
| Largest GZ computed | 0.1222 m at 90 deg (still rising: the end of the range) |
| Area under GZ 0–30° / 0–40° / 30–40° | 0.008122 / 0.01453 / 0.006404 m·rad |
| GM_T from the slope of the curve (check) | 0.05908 m |
| IMO 2008 IS Code (Part A §2.2) | FAIL (area_0_30, area_0_40, area_30_40, gz_30_plus, gm0) |

Righting-arm curve at fixed trim (GZ in m; starboard down):

| heel [deg] | KN [m] | GZ [m] |
|---|---|---|
| 0 | 0.00000 | 0.00000 |
| 5 | 0.01387 | 0.00516 |
| 10 | 0.02768 | 0.01031 |
| 15 | 0.04136 | 0.01548 |
| 20 | 0.05486 | 0.02066 |
| 25 | 0.06815 | 0.02589 |
| 30 | 0.08119 | 0.03119 |
| 35 | 0.09401 | 0.03665 |
| 40 | 0.10665 | 0.04237 |
| 45 | 0.11922 | 0.04851 |
| 50 | 0.13193 | 0.05533 |
| 55 | 0.14514 | 0.06322 |
| 60 | 0.15828 | 0.07168 |
| 65 | 0.17071 | 0.08008 |
| 70 | 0.18236 | 0.08839 |
| 75 | 0.19331 | 0.09672 |
| 80 | 0.20377 | 0.10529 |
| 85 | 0.21412 | 0.11450 |
| 90 | 0.22220 | 0.12220 |

## What was found on the hull

- stern: pointed (no transom)
- bulbous bow: no
- flat bottom: 0 % of the wetted surface; parallel middle body: none
- scale: model (Re 4.91e+06, Fn 0.267); transverse wavelength 1.35 m at the lowest and 1.35 m at the highest speed
- propeller disk: x +1.539 m, z -0.1229 m, D 122 mm (the largest disk that fits the stern: D 0.1224 m, 0.26 D behind the hull's aft end, the tip 0.035 D above the base line; tip clearance 0.26 D (asked 0.25 D), 0.7 R clearance 0.26 D (asked 0.25 D), tip immersion 0.50 D; the shaft centre 0.06551 m above the base line, 0.03179 m aft of the aft end of the waterline)

## How the set-up was sized

- hull face size: 14 mm — length-scaled workshop value (mesh.auto_size off)
- smallest surface size: 9 mm — length-scaled workshop value (mesh.auto_size off)
- wave-zone cell size: 40 mm — length-scaled workshop value (mesh.auto_size off)
- free-surface first cell height: 2.5 mm — length-scaled workshop value (mesh.auto_size off)
- free-surface band: 10 layers, 58.8 mm — configured layer count
- hull prism layers: 6 layers from 1.34 mm, target y+ 45 — target y+ 45: exactly the value set (no change for the Reynolds number or the mesh quality); 6 layers: configured
- inflow at -6.028 m — 1.5 L ahead of the hull
- outflow at +9.042 m — 2.5 L behind the hull
- bottom at -1.13 m — 6 T below the free surface
- top at +0.3767 m — 2 T above the free surface
- refinement box boi_wake: 40 mm cells — the wave zone around the hull and its near wake
