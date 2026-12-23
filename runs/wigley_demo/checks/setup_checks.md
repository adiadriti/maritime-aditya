# Set-up checks

| Status | Area | Check | Detail | Fix |
|---|---|---|---|---|
| OK | geometry | Hull orientation | length 3.014 m along x, beam 0.301 m, height 0.377 m |  |
| OK | geometry | Hull watertight | closed surface, 26440 triangles, volume 0.1899 m³ |  |
| OK | geometry | Freeboard vs bow wave | freeboard 212 mm > 1.5 x stagnation rise 107 mm |  |
| OK | geometry | Draft | T = 0.1651 m = 44 % of the hull height; displacement 0.06188 t, CB 0.420 |  |
| INFO | geometry | Symmetry | half hull input, full domain (set to full) — a symmetric case runs twice as fast in a half domain |  |
| OK | domain | Domain upstream length | 1.5 L (workshop 0.5 L or more) |  |
| OK | domain | Domain downstream length | 2.5 L (workshop 1 L or more) |  |
| OK | domain | Domain half width | 1.5 L (workshop 1 L or more) |  |
| OK | domain | Domain depth vs wavelength | depth 0.991 m >= lambda/2 = 0.675 m |  |
| WARN | domain | Depth Froude number | Fnh = 0.466 (finite-depth wave effects start around Fnh ~ 0.30 per ITTC) | increase domain.depth_T / domain.min_depth_L unless shallow water is intended |
| OK | domain | Air height | 0.33 m above the free surface; bow wave rise 107 mm, freeboard 212 mm |  |
| OK | domain | Hull inside the domain | hull x [-1.51, 1.51] z [-0.165, 0.212] in domain x [-6.03, 9.04] z [-0.991, 0.33] |  |
| OK | domain | Blockage | midship area / water section = 0.34 % |  |
| OK | boi | BOI wake coverage | refinement reaches 1.37 L behind the stern (Kelvin wake) |  |
| OK | boi | BOI Kelvin wedge width | BOI half width 2.8 m, Kelvin wedge at 1 L astern 1.21 m |  |
| OK | boi | BOI vertical extent | z from -0.185 m to 0.135 m (draft 0.165 m, bow rise 107 mm) |  |
| OK | boi | BOI boi_wake resolves the waves | 34 cells per transverse wavelength (1.35 m at the lowest speed) at 40 mm |  |
| WARN | boi | BOI boi_wedge_1 resolves the waves | 23 cells per transverse wavelength (1.35 m at the lowest speed) at 60 mm | reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34) |
| OK | sizing | Hull face size | 14 mm = L/215 (workshop L/300) |  |
| OK | sizing | Surface max size | 150 mm = L/20 |  |
| OK | sizing | Free-surface prism band | 10 layers x 2.5 mm = 58.8 mm each side; bow wave rise 107 mm at 1.45 m/s |  |
| OK | sizing | Hull prism layers / y+ | target y+ 50 -> first height 1.49 mm, 8 layers, growth 1.22, sized at 1.45 m/s |  |
| OK | sizing | Prism stack transition | last layer / hull face size = 0.43 (stack 26.4 mm, boundary layer ~51.2 mm) |  |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 50 (wall functions), first cell 1.49 mm, about 12 layers at 1.45 m/s. Why: Re 4.9e+06: the boundary layer is thick enough for wall functions (the first cell is 18 % of it at 0.1 L, its edge at y+ 614 there). Alternative: y+ 1 (wall resolved: SST resolves the viscous sublayer; about 33 layers instead of 12, so more cells and a slower solve), first cell 0.0297 mm. Set now: 50. |  |
| OK | sizing | Cell count estimate | ~1.92 M cells (BOIs 0.28 M, core 0.02 M, free-surface prisms 1.53 M, hull prisms 0.09 M); ~2.5 GB |  |
| OK | sizing | Cells per solver process | 240 k on 8 processes (24 CPUs seen) |  |
| INFO | sizing | Refinement study budget | fine level (x0.707) ~5.4 M cells, ~7 GB |  |
| OK | speed | Froude number | Fn = 0.2670 at 1.452 m/s (2.82 kn) |  |
| INFO | speed | Water | values as given: density 998.2000 kg/m³, viscosity 8.8890e-04 Pa s |  |
| OK | speed | Reynolds number | Re = 4.91e+06 |  |
| OK | solver | Iterations | 3000 pseudo-transient iterations, time-scale factor 0.2; the water passes the hull about 219 times (pseudo time step about 0.152 s, limited by gravity; an estimate from Fluent's automatic rule) |  |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| OK | propeller | Propeller disk submerged | disk top 54 mm below the waterline, centre z = -0.1075 m |  |
| OK | propeller | Propeller plane position | x = 1.537 m, -1.0 % L ahead of the stern |  |
| INFO | propeller | Propeller choice | redesigned after the bare hull from its CFD resistance (Holtrop's w and t), before the disk is switched on |  |
| INFO | propeller | Propeller diameter | the smallest diameter within 1.0 % of the best efficiency, at most the largest that fits; the mesh is built around the largest that fits (0.1076 m at model scale), and any disk down to 0.6 of it runs on that mesh (a smaller one gets a new mesh, started from the bare hull) |  |
| INFO | propeller | Propeller before the run | B3-35, P/D 0.910, D 0.1055 m, 1244 rpm, eta_D 0.600 from Holtrop and Mennen's estimate (replaced by the CFD's after the bare hull). No shaft speed given: the recommended is about 1244 rpm at D 0.105 m; give propeller_design.shaft_rpm for a chosen engine and gearbox. |  |
| OK | propeller | Propeller disk clear of the hull | 0 of 144 disk sample points inside the hull solid |  |
| OK | propeller | Propeller tip clearance | 0.28 D to the hull (at 0 deg on the tip circle); the guidance asks 0.25 D (ABS 25 % D, DNV single screw 0.20 D for 4 blades) |  |
| OK | propeller | Propeller clearance at 0.7 R | 0.28 D from the 0.7 R circle to the hull; DNV asks (0.35 - 0.02 Z) D = 0.27 D |  |
| OK | propeller | Propeller baseline clearance | the tip is 0.035 D above the base line |  |
| INFO | propeller | Propeller tip immersion | the tip is 0.50 D under the still waterline; design practice keeps about 0.5 D so the propeller stays submerged in ballast with an aft trim (Schneekluth and Bertram) |  |
| INFO | propeller | Propeller diameter over draught | D/T 0.652; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax |  |
| OK | propeller | Working propeller: tip immersion | the tip is 54 mm under the still water (0.50 D) |  |
| OK | propeller | Working propeller: cells across the disk | 3.0 cells across the disk's 5.38 mm (cells of 1.79 mm) |  |
| OK | propeller | Open-water curve | B4-55, P/D 1: J 0 to 1.13, zero thrust at J 1.09 |  |
| OK | propeller | Bare-hull iterations | the bare hull runs at most 1500 iterations at 1.452 m/s: the water passes the hull about 110 times (an estimate); about 15 passes give a mean over whole swings of its drag (the live runs needed 7 to 12) |  |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_converged_selfprop (101 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
