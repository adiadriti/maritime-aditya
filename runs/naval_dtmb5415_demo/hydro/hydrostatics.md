# Hydrostatics and parametric set-up (NAPA HYD-style)

| Quantity | Value |
|---|---|
| Waterline length LWL [m] | 142 |
| Beam at WL BWL [m] | 19.06 |
| Draft T [m] | 6.15 |
| Length overall LOA [m] | 146.65 |
| Displacement volume VOLM [m³] | 8427.12 |
| Displacement DISP [t] | 8646.4 |
| Wetted surface WSA [m²] | 2885.38 |
| Waterplane area AWP [m²] | 2104.88 |
| Midship area AM [m²] | 96.0274 |
| LCB from midship [m] (+fwd) | -1.91671 |
| LCB [% LWL] | -1.3498 |
| KB (VCB) [m] | 3.74485 |
| LCF from midship [m] | -9.12871 |
| BMT [m] | 5.80082 |
| BML [m] | 311.762 |
| KMT [m] | 9.54567 |
| KML [m] | 315.507 |
| TPC [t/cm] | 21.5965 |
| MCT1cm [t·m/cm] | 189.832 |
| CB | 0.506282 |
| CP | 0.61801 |
| CM | 0.819213 |
| CWP | 0.777706 |
| Freeboard at WL [m] | 8.65 |
| Speed [m/s] | 10.2889 |
| Speed [kn] | 20 |
| Froude number Fn | 0.27567 |
| Reynolds number Re | 1.22858e+09 |
| ITTC-57 Cf | 0.00149225 |
| Holtrop-Mennen R_T [N] | 384922 |
| Holtrop-Mennen C_T | 0.00245644 |
| Holtrop (1+k1) | 1.10867 |
| Holtrop P_E [W] | 3.96042e+06 |

## Computational full domain (CFD frame, free surface at z = 0, midship at x = 0)

- x: -288.7 m (inflow) to 426 m (outflow)
- y: -213 m (port side) to 213 m (starboard side)
- z: -110.7 m (bottom) to 36.9 m (top)

## Bodies of influence (CFD frame)

- boi_wake: box 743 x 122 x 16.3 m at (68.7, 0, -1.08), yaw 0.0 deg; target size 2.985 m
- boi_propdisk_stbd: cylinder r 3.34 m, h 4.88 m along x at (64.4, 4.65, -5.07); target size 0.2056 m
- boi_propdisk_port: cylinder r 3.34 m, h 4.88 m along x at (64.4, -4.65, -5.07); target size 0.2056 m

## Mesh sizes (metres)

- min_size: 0.2056
- max_size: 8.14121
- face_size_ship: 0.949808
- boi_size: 2.98511
- prism_first_height: 0.101765
- prism_layers: 8
- prism_growth: 1.25
- growth_rate: 1.2
- curvature_normal_angle: 20.0
- size_factor: 1.44
- prism_band_thickness: 2.01921
- hull_prisms_enabled: True
- hull_prism_first_height: 0.00253882
- hull_prism_layers: 8
- hull_prism_growth: 1.22
- hull_prism_target_yplus: 300.0
- working_unit: m
- auto_size: False
- derivation: {'face_size_ship': 'length-scaled workshop value (mesh.auto_size off)', 'boi_size': 'length-scaled workshop value (mesh.auto_size off)', 'min_size': "length-scaled workshop value (mesh.auto_size off); lowered from 0.3731 m to the smallest refinement box (0.2056 m), which the mesh's minimum would otherwise override", 'prism_first_height': 'length-scaled workshop value (mesh.auto_size off)', 'prism_layers': 'configured layer count', 'hull_prisms': 'target y+ 300: exactly the value set (no change for the Reynolds number or the mesh quality); 8 layers: configured'}
- cells_per_wavelength_lowest_speed: 22.7136785970749
- cells_per_wavelength_top_speed: 22.7136785970749
- wave_sizing_speed: 10.28888888888889

## Hull prism layers (sized at V = 10.29 m/s for y+ = 300)

- first height 2.539 mm, 8 layers, growth 1.22, stack 45.1 mm (flat-plate boundary layer at the stern 799.1 mm)
- y+ at 10.29 m/s: 300.0

## Propeller plane (nominal wake)

- x = 65 m, y = 4.651 m, z = -5.071 m, D = 5.14 m, hub 1.542 m

## Centre of gravity and stability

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
| LCG from midship (+ fwd) | -1.917 m (at the LCB (floats level)) |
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

## What was found on the hull

- stern: transom, immersed 300 mm, 14.2 m wide, Fn_T 6.00: dry (the flow separates at the lower edge)
- bulbous bow: yes, 5.35 m² at the FP
- flat bottom: 35 % of the wetted surface; parallel middle body: none
- scale: full (Re 1.23e+09, Fn 0.276); transverse wavelength 67.8 m at the lowest and 67.8 m at the highest speed
- propeller disk: x +65 m, z -5.071 m, D 5.14 m (position given in the configuration)

## How the set-up was sized

- hull face size: 0.95 m — length-scaled workshop value (mesh.auto_size off)
- smallest surface size: 206 mm — length-scaled workshop value (mesh.auto_size off); lowered from 0.3731 m to the smallest refinement box (0.2056 m), which the mesh's minimum would otherwise override
- wave-zone cell size: 2.99 m — length-scaled workshop value (mesh.auto_size off)
- free-surface first cell height: 102 mm — length-scaled workshop value (mesh.auto_size off)
- free-surface band: 8 layers, 2.02 m — configured layer count
- hull prism layers: 8 layers from 2.54 mm, target y+ 300 — target y+ 300: exactly the value set (no change for the Reynolds number or the mesh quality); 8 layers: configured
- inflow at -288.7 m — 1.5 L ahead of the hull
- outflow at +426 m — 2.5 L behind the hull
- bottom at -110.7 m — 18 T below the free surface
- top at +36.9 m — 6 T above the free surface
- refinement box boi_wake: 2.99 m cells — the wave zone around the hull and its near wake
- refinement box boi_propdisk_stbd: 206 mm cells — the working propeller disk: three cells across its thickness, from the inflow plane to behind it
- refinement box boi_propdisk_port: 206 mm cells — the working propeller disk: three cells across its thickness, from the inflow plane to behind it
