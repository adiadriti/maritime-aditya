# Hydrostatics and parametric set-up (NAPA HYD-style)

| Quantity | Value |
|---|---|
| Waterline length LWL [m] | 88 |
| Beam at WL BWL [m] | 13.2001 |
| Draft T [m] | 5.5 |
| Length overall LOA [m] | 88 |
| Displacement volume VOLM [m³] | 4436.37 |
| Displacement DISP [t] | 4551.81 |
| Wetted surface WSA [m²] | 1649.96 |
| Waterplane area AWP [m²] | 972.322 |
| Midship area AM [m²] | 67.0009 |
| LCB from midship [m] (+fwd) | -0.922299 |
| LCB [% LWL] | -1.04807 |
| KB (VCB) [m] | 3.08531 |
| LCF from midship [m] | -4.34409 |
| BMT [m] | 2.68655 |
| BML [m] | 109.554 |
| KMT [m] | 5.77186 |
| KML [m] | 112.639 |
| TPC [t/cm] | 9.97622 |
| MCT1cm [t·m/cm] | 56.667 |
| CB | 0.694393 |
| CP | 0.752428 |
| CM | 0.922869 |
| CWP | 0.837046 |
| Freeboard at WL [m] | 4.42177 |
| Speed [m/s] | 6.43056 |
| Speed [kn] | 12.5 |
| Froude number Fn | 0.218863 |
| Reynolds number Re | 4.75857e+08 |
| ITTC-57 Cf | 0.00168204 |
| Holtrop-Mennen R_T [N] | 140883 |
| Holtrop-Mennen C_T | 0.00402496 |
| Holtrop (1+k1) | 1.23835 |
| Holtrop P_E [W] | 905956 |

## Computational full domain (CFD frame, free surface at z = 0, midship at x = 0)

- x: -176 m (inflow) to 264 m (outflow)
- y: -132 m (port side) to 132 m (starboard side)
- z: -88 m (bottom) to 44 m (top)

## Bodies of influence (CFD frame)

- boi_wake: box 458 x 70.4 x 12.7 m at (44, 0, -0.825), yaw 0.0 deg; target size 0.8026 m
- boi_transom: box 14.1 x 15.2 x 3.5 m at (50.2, 0, -0.694), yaw 0.0 deg; target size 0.5839 m
- boi_propeller: box 2.74 x 3.56 x 3.56 m at (42.2, 0, -4.03), yaw 0.0 deg; target size 0.146 m

## Mesh sizes (metres)

- min_size: 0.145985
- max_size: 2.33577
- face_size_ship: 0.291971
- boi_size: 0.80259
- prism_first_height: 0.0210765
- prism_layers: 25
- prism_growth: 1.05
- growth_rate: 1.2
- curvature_normal_angle: 18.0
- size_factor: 1.0
- prism_band_thickness: 1.00592
- hull_prisms_enabled: True
- hull_prism_first_height: 0.00382608
- hull_prism_layers: 20
- hull_prism_growth: 1.2
- hull_prism_target_yplus: 300.0
- working_unit: m
- auto_size: True
- derivation: {'face_size_ship': 'L-scaled workshop value', 'boi_size': 'wavelength at the speed the mesh is sized for / 33 (the L-scaled value would give 23 cells per wavelength)', 'min_size': "transom immersion / 6; lowered from 0.2714 m to the smallest refinement box (0.146 m), which the mesh's minimum would otherwise override", 'prism_first_height': 'V_min^2/2g / 100 (low waves at the lowest speed)', 'prism_layers': 'configured layer count', 'hull_prisms': 'target y+ 300: scaled with the Reynolds number (4.8e+08): a wall-function first cell that the prism stack can still reach; 20 layers: automatic, because the configured 10 would end at 0.068 of the hull face size (an abrupt step into the core mesh)'}
- cells_per_wavelength_lowest_speed: 33.00001261390576
- cells_per_wavelength_top_speed: 33.00001261390576
- wave_sizing_speed: 6.430555555555555

## Hull prism layers (sized at V = 6.431 m/s for y+ = 300)

- first height 3.826 mm, 20 layers, growth 1.2, stack 714.3 mm (flat-plate boundary layer at the stern 598.7 mm)
- y+ at 6.431 m/s: 300.0

## Propeller plane (nominal wake)

- x = 42.17 m, y = 0 m, z = -4.035 m, D = 2.739 m, hub 0.493 m

## Centre of gravity and stability

| Quantity | Value |
|---|---|
| Length on the waterline LWL | 88 m |
| Beam on the waterline BWL | 13.2 m |
| Draught T | 5.5 m |
| Displacement volume | 4436.4 m³ |
| Displacement mass | 4551.8 t |
| Wetted surface at rest | 1650 m² |
| Waterplane area A_WP | 972.32 m² |
| Block coefficient C_B | 0.6944 |
| Prismatic C_P / midship C_M / waterplane C_WP | 0.7524 / 0.9229 / 0.837 |
| LCB from midship (+ fwd) | -0.9223 m |
| KB (centre of buoyancy above keel) | 3.085 m |
| LCF from midship (+ fwd) | -4.344 m |
| BM_T / BM_L | 2.687 / 109.6 m |
| KM_T / KM_L | 5.772 / 112.6 m |
| LCG from midship (+ fwd) | -0.9223 m (at the LCB (floats level)) |
| KG (centre of gravity above keel) | 0.1 m (input) |
| TCG (+ starboard) | 0 m |
| GM_T (transverse metacentric height) | 5.672 m |
| GM_L (longitudinal) | 112.5 m |
| TPC (mass per cm immersion) | 9.976 t/cm |
| MCT 1 cm | 58.21 t·m/cm (with GM_L) |
| Trim at rest from LCG − LCB (bow down +) | 0 deg |
| Heel at rest from TCG (starboard down +) | -8.83e-05 deg |
| Maximum GZ / at heel | 5.446 m / 75.6 deg |
| Area under GZ 0–30° / 0–40° / 30–40° | 0.7839 / 1.399 / 0.6151 m·rad |
| GM_T from the slope of the curve (check) | 5.673 m |
| IMO 2008 IS Code (Part A §2.2) | PASS |

Righting-arm curve at fixed trim (GZ in m; starboard down):

| heel [deg] | KN [m] | GZ [m] |
|---|---|---|
| 0 | 0.00001 | 0.00001 |
| 5 | 0.50395 | 0.49523 |
| 10 | 1.00927 | 0.99191 |
| 15 | 1.51734 | 1.49146 |
| 20 | 2.02921 | 1.99501 |
| 25 | 2.54532 | 2.50305 |
| 30 | 3.06561 | 3.01561 |
| 35 | 3.58851 | 3.53115 |
| 40 | 4.07194 | 4.00766 |
| 45 | 4.48130 | 4.41059 |
| 50 | 4.81613 | 4.73953 |
| 55 | 5.08153 | 4.99962 |
| 60 | 5.28255 | 5.19595 |
| 65 | 5.42375 | 5.33312 |
| 70 | 5.50909 | 5.41512 |
| 75 | 5.54209 | 5.44550 |
| 80 | 5.52598 | 5.42750 |
| 85 | 5.46396 | 5.36434 |
| 90 | 5.35926 | 5.25926 |

## What was found on the hull

- stern: transom, immersed 1.63 m, 9.9 m wide, Fn_T 1.61: wet (recirculating)
- bulbous bow: no
- flat bottom: 41 % of the wetted surface; parallel middle body: yes
- scale: full (Re 4.76e+08, Fn 0.219); transverse wavelength 26.5 m at the lowest and 26.5 m at the highest speed
- propeller disk: x +42.17 m, z -4.035 m, D 2.74 m (the largest disk that fits the stern: D 2.739 m, 1.83 m ahead of the transom (0.67 D ahead of the hull's aft end), the tip 0.035 D above the base line; tip clearance 0.25 D (asked 0.25 D), 0.7 R clearance 0.40 D (asked 0.27 D), tip immersion 0.97 D; the shaft centre 1.465 m above the base line, 1.825 m forward of the aft end of the waterline)

## How the set-up was sized

- hull face size: 292 mm — L-scaled workshop value
- smallest surface size: 146 mm — transom immersion / 6; lowered from 0.2714 m to the smallest refinement box (0.146 m), which the mesh's minimum would otherwise override
- wave-zone cell size: 0.803 m — wavelength at the speed the mesh is sized for / 33 (the L-scaled value would give 23 cells per wavelength)
- free-surface first cell height: 21.1 mm — V_min^2/2g / 100 (low waves at the lowest speed)
- free-surface band: 25 layers, 1.01 m — configured layer count
- hull prism layers: 20 layers from 3.83 mm, target y+ 300 — target y+ 300: scaled with the Reynolds number (4.8e+08): a wall-function first cell that the prism stack can still reach; 20 layers: automatic, because the configured 10 would end at 0.068 of the hull face size (an abrupt step into the core mesh)
- inflow at -176 m — 1.5 L ahead of the hull
- outflow at +264 m — 2.5 L behind the hull
- bottom at -88 m — 1 L below the free surface (ITTC deep water)
- top at +44 m — 0.5 L above the free surface (ITTC air clearance)
- refinement box boi_wake: 0.803 m cells — the wave zone around the hull and its near wake
- refinement box boi_transom: 0.584 m cells — behind the immersed transom: the hollow and the rooster tail
- refinement box boi_propeller: 146 mm cells — around the propeller disk under the run: the nominal wake needs about 20 cells over the diameter
