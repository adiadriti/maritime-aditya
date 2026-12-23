# Set-up checks

| Status | Area | Check | Detail | Fix |
|---|---|---|---|---|
| OK | geometry | Hull orientation | length 3.014 m along x, beam 0.301 m, height 0.377 m |  |
| OK | geometry | Hull watertight | closed surface, 26440 triangles, volume 0.1899 m³ |  |
| OK | geometry | Freeboard vs bow wave | freeboard 188 mm > 1.5 x stagnation rise 107 mm |  |
| OK | geometry | Draft | T = 0.1884 m = 50 % of the hull height; displacement 0.07586 t, CB 0.444 |  |
| INFO | geometry | Symmetry | half hull input, full domain (set to full) — a symmetric case runs twice as fast in a half domain |  |
| OK | domain | Domain upstream length | 1.5 L (workshop 0.5 L or more) |  |
| OK | domain | Domain downstream length | 2.5 L (workshop 1 L or more) |  |
| OK | domain | Domain half width | 1.5 L (workshop 1 L or more) |  |
| OK | domain | Domain depth vs wavelength | depth 1.13 m >= lambda/2 = 0.675 m |  |
| WARN | domain | Depth Froude number | Fnh = 0.436 (finite-depth wave effects start around Fnh ~ 0.30 per ITTC) | increase domain.depth_T / domain.min_depth_L unless shallow water is intended |
| OK | domain | Air height | 0.377 m above the free surface; bow wave rise 107 mm, freeboard 188 mm |  |
| OK | domain | Hull inside the domain | hull x [-1.51, 1.51] z [-0.188, 0.188] in domain x [-6.03, 9.04] z [-1.13, 0.377] |  |
| OK | domain | Blockage | midship area / water section = 0.37 % |  |
| OK | boi | BOI wake coverage | refinement reaches 2.60 L behind the stern (Kelvin wake) |  |
| WARN | boi | BOI Kelvin wedge width | BOI half width 0.964 m, Kelvin wedge at 1 L astern 1.22 m | widen the wake BOI (0.4 L in the workshop) or add a Kelvin wedge BOI |
| OK | boi | BOI vertical extent | z from -0.235 m to 0.17 m (draft 0.188 m, bow rise 107 mm) |  |
| OK | boi | BOI boi_wake resolves the waves | 34 cells per transverse wavelength (1.35 m at the lowest speed) at 40 mm |  |
| OK | sizing | Hull face size | 14 mm = L/215 (workshop L/300) |  |
| OK | sizing | Surface max size | 150 mm = L/20 |  |
| OK | sizing | Free-surface prism band | 10 layers x 2.5 mm = 58.8 mm each side; bow wave rise 107 mm at 1.45 m/s |  |
| OK | sizing | Hull prism layers / y+ | target y+ 45 -> first height 1.34 mm, 6 layers, growth 1.2, sized at 1.45 m/s |  |
| WARN | sizing | Prism stack transition | last layer / hull face size = 0.24 (stack 13.3 mm, boundary layer ~51.2 mm) | adjust mesh.hull_prisms.layers / growth so the last layer matches the surface size |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 50 (wall functions), first cell 1.49 mm, about 12 layers at 1.45 m/s. Why: Re 4.9e+06: the boundary layer is thick enough for wall functions (the first cell is 18 % of it at 0.1 L, its edge at y+ 614 there). Alternative: y+ 1 (wall resolved: SST resolves the viscous sublayer; about 33 layers instead of 12, so more cells and a slower solve), first cell 0.0297 mm. Set now: 45. |  |
| OK | sizing | Cell count estimate | ~1.79 M cells (BOIs 0.16 M, core 0.03 M, free-surface prisms 1.53 M, hull prisms 0.07 M); ~2.3 GB |  |
| OK | sizing | Cells per solver process | 112 k on 16 processes (24 CPUs seen) |  |
| INFO | sizing | Refinement study budget | fine level (x0.707) ~5.1 M cells, ~7 GB |  |
| OK | speed | Froude number | Fn = 0.2670 at 1.452 m/s (2.82 kn) |  |
| INFO | speed | Water | values as given: density 998.2000 kg/m³, viscosity 8.8890e-04 Pa s |  |
| OK | speed | Reynolds number | Re = 4.91e+06 |  |
| WARN | solver | Iterations | 800 pseudo-transient iterations, time-scale factor 0.15; the water passes the hull about 45 times (pseudo time step about 0.116 s, limited by gravity; an estimate from Fluent's automatic rule) | the workshop needed ~3000 iterations for the forces to settle |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| OK | propeller | Propeller disk submerged | disk top 62 mm below the waterline, centre z = -0.1229 m |  |
| OK | propeller | Propeller plane position | x = 1.539 m, -1.1 % L ahead of the stern |  |
| OK | propeller | Propeller disk clear of the hull | 0 of 144 disk sample points inside the hull solid |  |
| OK | propeller | Propeller tip clearance | 0.26 D to the hull (at 0 deg on the tip circle); the guidance asks 0.25 D (ABS 25 % D, DNV single screw 0.19 D for 5 blades) |  |
| OK | propeller | Propeller clearance at 0.7 R | 0.26 D from the 0.7 R circle to the hull; DNV asks (0.35 - 0.02 Z) D = 0.25 D |  |
| OK | propeller | Propeller baseline clearance | the tip is 0.035 D above the base line |  |
| OK | propeller | Propeller tip immersion | the tip is 0.50 D under the still waterline |  |
| OK | propeller | Propeller diameter over draught | D/T 0.650; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax |  |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_e2e_bare_vof (93 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
