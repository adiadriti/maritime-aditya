# Set-up checks

| Status | Area | Check | Detail | Fix |
|---|---|---|---|---|
| OK | geometry | Hull orientation | length 3.000 m along x, beam 0.300 m, height 0.375 m |  |
| OK | geometry | Hull watertight | closed surface, 23994 triangles, volume 0.1875 m³ |  |
| OK | geometry | Freeboard vs bow wave | freeboard 187 mm > 1.5 x stagnation rise 107 mm |  |
| OK | geometry | Draft | T = 0.1875 m = 50 % of the hull height; displacement 0.07484 t, CB 0.444 |  |
| OK | geometry | Symmetry | half hull input, half domain (set to half) |  |
| OK | domain | Domain upstream length | 0.75 L (workshop 0.5 L or more) |  |
| OK | domain | Domain downstream length | 1.5 L (workshop 1 L or more) |  |
| WARN | domain | Domain half width | 0.9 L (workshop 1 L or more) | increase domain.half_width_L so the boundaries do not reflect the wave system |
| OK | domain | Domain depth vs wavelength | depth 1.03 m >= lambda/2 = 0.672 m |  |
| WARN | domain | Depth Froude number | Fnh = 0.455 (finite-depth wave effects start around Fnh ~ 0.30 per ITTC) | increase domain.depth_T / domain.min_depth_L unless shallow water is intended |
| OK | domain | Air height | 0.281 m above the free surface; bow wave rise 107 mm, freeboard 187 mm |  |
| OK | domain | Hull inside the domain | hull x [-1.5, 1.5] z [-0.188, 0.187] in domain x [-3.75, 6] z [-1.03, 0.281] |  |
| OK | domain | Blockage | midship area / water section = 0.67 % |  |
| OK | boi | BOI wake coverage | refinement reaches 1.60 L behind the stern (Kelvin wake) |  |
| WARN | boi | BOI Kelvin wedge width | BOI half width 1.05 m, Kelvin wedge at 1 L astern 1.21 m | widen the wake BOI (0.4 L in the workshop) or add a Kelvin wedge BOI |
| OK | boi | BOI vertical extent | z from -0.244 m to 0.188 m (draft 0.188 m, bow rise 107 mm) |  |
| WARN | boi | BOI boi_wake resolves the waves | 28 cells per transverse wavelength (1.34 m at the lowest speed) at 47.2 mm | reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34) |
| OK | sizing | Hull face size | 11.8 mm = L/254 (workshop L/300) |  |
| OK | sizing | Surface max size | 106 mm = L/28 |  |
| WARN | sizing | Free-surface prism band | 16 layers x 1.26 mm = 41.6 mm each side; bow wave rise 107 mm at 1.45 m/s | enable mesh.adapt_prism_band_to_speed or add layers so the band covers the wave elevation |
| OK | sizing | Hull prism layers / y+ | target y+ 45 -> first height 1.49 mm, 8 layers, growth 1.2, sized at 1.45 m/s |  |
| OK | sizing | Prism stack transition | last layer / hull face size = 0.45 (stack 24.6 mm, boundary layer ~52.2 mm) |  |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 1 (wall resolved), first cell 0.0332 mm, about 32 layers at 1.45 m/s. Why: a first cell for y+ 50 (1.66 mm) would be 20 % of the boundary layer at 0.1 L (8.28 mm thick): too coarse for wall functions on this hull and speed. Alternative: y+ 50 (wall functions), first cell 1.66 mm. Set now: 45. |  |
| OK | sizing | Cell count estimate | ~0.46 M cells (BOIs 0.04 M, core 0.01 M, free-surface prisms 0.34 M, hull prisms 0.07 M); ~0.6 GB |  |
| OK | sizing | Cells per solver process | 38 k on 12 processes (24 CPUs seen) |  |
| OK | speed | Froude number | Fn = 0.2670 at 1.448 m/s (2.81 kn) |  |
| INFO | speed | Water | values as given: density 998.2000 kg/m³, viscosity 1.0020e-03 Pa s |  |
| OK | speed | Reynolds number | Re = 4.33e+06 |  |
| WARN | solver | Iterations | 320 pseudo-transient iterations, time-scale factor 0.14; the water passes the hull about 12 times (pseudo time step about 0.0807 s, limited by gravity; an estimate from Fluent's automatic rule) | the workshop needed ~3000 iterations for the forces to settle |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| INFO | propeller | Propeller plane | nominal wake extraction off (propeller.enabled false) |  |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\benchmarks\wigley_fn0267_vof (113 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
