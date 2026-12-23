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
| WARN | boi | BOI boi_wake resolves the waves | 27 cells per transverse wavelength (1.35 m at the lowest speed) at 50 mm | reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34) |
| WARN | boi | BOI boi_wedge_1 resolves the waves | 18 cells per transverse wavelength (1.35 m at the lowest speed) at 75 mm | reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34) |
| OK | sizing | Hull face size | 17.5 mm = L/172 (workshop L/300) |  |
| WARN | sizing | Surface max size | 188 mm = L/16 | reduce mesh.max_size |
| OK | sizing | Free-surface prism band | 16 layers x 3.12 mm = 228 mm each side; bow wave rise 107 mm at 1.45 m/s |  |
| OK | sizing | Hull prism layers / y+ | target y+ 50 -> first height 1.49 mm, 6 layers, growth 1.22, sized at 1.45 m/s |  |
| WARN | sizing | Prism stack transition | last layer / hull face size = 0.23 (stack 15.5 mm, boundary layer ~51.2 mm) | adjust mesh.hull_prisms.layers / growth so the last layer matches the surface size |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 50 (wall functions), first cell 1.49 mm, about 12 layers at 1.45 m/s. Why: Re 4.9e+06: the boundary layer is thick enough for wall functions (the first cell is 18 % of it at 0.1 L, its edge at y+ 614 there). Alternative: y+ 1 (wall resolved: SST resolves the viscous sublayer; about 33 layers instead of 12, so more cells and a slower solve), first cell 0.0297 mm. Set now: 50. |  |
| OK | sizing | Cell count estimate | ~1.66 M cells (BOIs 0.03 M, core 0.01 M, free-surface prisms 1.57 M, hull prisms 0.04 M); ~2.2 GB |  |
| OK | sizing | Cells per solver process | 104 k on 16 processes (24 CPUs seen) |  |
| INFO | sizing | Refinement study budget | fine level (x0.707) ~4.7 M cells, ~6 GB |  |
| OK | speed | Froude number | Fn = 0.2670 at 1.452 m/s (2.82 kn) |  |
| INFO | speed | Water | values as given: density 998.2000 kg/m³, viscosity 8.8890e-04 Pa s |  |
| OK | speed | Reynolds number | Re = 4.91e+06 |  |
| WARN | solver | Iterations | 360 pseudo-transient iterations, time-scale factor 0.2; the water passes the hull about 26 times (pseudo time step about 0.152 s, limited by gravity; an estimate from Fluent's automatic rule) | the workshop needed ~3000 iterations for the forces to settle |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| OK | propeller | Propeller disk submerged | disk top 54 mm below the waterline, centre z = -0.1075 m |  |
| OK | propeller | Propeller plane position | x = 1.537 m, -1.0 % L ahead of the stern |  |
| INFO | propeller | Propeller choice | the propeller given in the configuration (its curve and diameter) |  |
| OK | propeller | Propeller disk clear of the hull | 0 of 144 disk sample points inside the hull solid |  |
| OK | propeller | Propeller tip clearance | 0.28 D to the hull (at 0 deg on the tip circle); the guidance asks 0.25 D (ABS 25 % D, DNV single screw 0.19 D for 5 blades) |  |
| OK | propeller | Propeller clearance at 0.7 R | 0.28 D from the 0.7 R circle to the hull; DNV asks (0.35 - 0.02 Z) D = 0.25 D |  |
| OK | propeller | Propeller baseline clearance | the tip is 0.035 D above the base line |  |
| INFO | propeller | Propeller tip immersion | the tip is 0.50 D under the still waterline; design practice keeps about 0.5 D so the propeller stays submerged in ballast with an aft trim (Schneekluth and Bertram) |  |
| INFO | propeller | Propeller diameter over draught | D/T 0.652; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax |  |
| OK | propeller | Working propeller: tip immersion | the tip is 54 mm under the still water (0.50 D) |  |
| OK | propeller | Working propeller: 3D MRF rotor mesh | 3D rotating MRF cell zone (fluid_prop_mrf) with blade face size 1.51 mm, 5 rotor y+ prism layers, and conformal internal mrf_interface |  |
| OK | propeller | Open-water curve | table in the configuration: J 0 to 1.46, zero thrust at J 1.41 |  |
| WARN | propeller | Bare-hull iterations | the bare hull runs at most 120 iterations at 1.452 m/s: the water passes the hull about 9 times (an estimate). In the live runs its drag swung over 4 to 6 passes and a mean over a whole swing needed 7 to 12; with fewer than about 15, R_T0 may be the mean of the last iterations of a swing (10 to 60 % off there), and t, w_T and the powers with it | powering.bare_iterations about 250 (the bare hull still ends once its drag has settled) |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\wigley_behind_mrf_selfprop (104 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
