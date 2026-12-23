# Set-up checks

| Status | Area | Check | Detail | Fix |
|---|---|---|---|---|
| OK | geometry | Hull orientation | length 146.650 m along x, beam 20.585 m, height 14.800 m |  |
| OK | geometry | Hull watertight | closed surface, 46564 triangles, volume 2.377e+04 m³ |  |
| OK | geometry | Freeboard vs bow wave | freeboard 8.65 m > 1.5 x stagnation rise 5.4 m |  |
| OK | geometry | Draft | T = 6.1500 m = 42 % of the hull height; displacement 8646 t, CB 0.506 |  |
| INFO | geometry | Symmetry | full hull input, full domain (set to full) — a symmetric case runs twice as fast in a half domain |  |
| OK | domain | Domain upstream length | 1.5 L (workshop 0.5 L or more) |  |
| OK | domain | Domain downstream length | 2.5 L (workshop 1 L or more) |  |
| OK | domain | Domain half width | 1.5 L (workshop 1 L or more) |  |
| OK | domain | Domain depth vs wavelength | depth 111 m >= lambda/2 = 33.9 m |  |
| WARN | domain | Depth Froude number | Fnh = 0.312 (finite-depth wave effects start around Fnh ~ 0.30 per ITTC) | increase domain.depth_T / domain.min_depth_L unless shallow water is intended |
| OK | domain | Air height | 36.9 m above the free surface; bow wave rise 5.4 m, freeboard 8.65 m |  |
| OK | domain | Hull inside the domain | hull x [-75.7, 71] z [-6.15, 8.65] in domain x [-289, 426] z [-111, 36.9] |  |
| OK | domain | Blockage | midship area / water section = 0.20 % |  |
| OK | boi | BOI wake coverage | refinement reaches 2.60 L behind the stern (Kelvin wake) |  |
| OK | boi | BOI Kelvin wedge width | BOI half width 61.1 m, Kelvin wedge at 1 L astern 59.7 m |  |
| OK | boi | BOI vertical extent | z from -9.23 m to 7.07 m (draft 6.15 m, bow rise 5.4 m) |  |
| WARN | boi | BOI boi_wake resolves the waves | 23 cells per transverse wavelength (67.8 m at the lowest speed) at 2.99 m | reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34) |
| WARN | sizing | Hull face size | 0.95 m = L/150 (workshop L/300) | reduce mesh.face_size_ship; fewer than ~100 cells along the hull cannot carry the pressure distribution |
| WARN | sizing | Surface max size | 8.14 m = L/17 | reduce mesh.max_size |
| WARN | sizing | Free-surface prism band | 8 layers x 102 mm = 2.02 m each side; bow wave rise 5.4 m at 10.3 m/s | enable mesh.adapt_prism_band_to_speed or add layers so the band covers the wave elevation |
| OK | sizing | Hull prism layers / y+ | target y+ 300 -> first height 2.54 mm, 8 layers, growth 1.22, sized at 10.3 m/s |  |
| WARN | sizing | Prism stack transition | last layer / hull face size = 0.01 (stack 45.1 mm, boundary layer ~0.799 m) | adjust mesh.hull_prisms.layers / growth so the last layer matches the surface size |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 300 (wall functions), first cell 2.54 mm, about 23 layers at 10.3 m/s. Why: Re 1.2e+09: scaled with the Reynolds number (1.2e+09): a wall-function first cell that the prism stack can still reach; Re 1.2e+09: the boundary layer is thick enough for wall functions (the first cell is 2 % of it at 0.1 L, its edge at y+ 29273 there). Alternative: y+ 1 (wall resolved: SST resolves the viscous sublayer; better for the stern flow and the wake of an immersed transom; about 55 layers instead of 23, so more cells and a slower solve), first cell 0.00846 mm. Set now: 300. |  |
| OK | sizing | Cell count estimate | ~0.65 M cells (BOIs 0.08 M, core 0.04 M, free-surface prisms 0.49 M, hull prisms 0.04 M); ~0.8 GB |  |
| OK | sizing | Cells per solver process | 81 k on 8 processes (24 CPUs seen) |  |
| INFO | sizing | Refinement study budget | fine level (x0.707) ~1.8 M cells, ~2 GB |  |
| OK | speed | Froude number | Fn = 0.2757 at 10.29 m/s (20 kn) |  |
| INFO | speed | Water | sea water at 15 °C (ITTC 7.5-02-01-03 rev. 02 (2011)): density 1026.0210 kg/m³, viscosity 1.2201e-03 Pa s |  |
| OK | speed | Reynolds number | Re = 1.23e+09 |  |
| OK | solver | Iterations | 1200 pseudo-transient iterations, time-scale factor 0.08; the water passes the hull about 42 times (pseudo time step about 0.482 s, limited by gravity; an estimate from Fluent's automatic rule) |  |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| OK | propeller | Propeller disk submerged | disk top 2501 mm below the waterline, centre z = -5.071 m |  |
| OK | propeller | Propeller plane position | x = 65 m, 4.2 % L ahead of the stern |  |
| OK | propeller | Twin propellers: spacing | the tips are 0.81 D apart (shafts 9.301 m apart); asked at least 0.25 D, a project choice (no class rule for the spacing) |  |
| OK | propeller | Twin propellers: within the beam | the outer tip is 2.309 m inside the waterline beam (a project choice: no class rule) |  |
| OK | propeller | Twin propellers: under the hull | the hull lies above each disk across its width |  |
| OK | propeller | Twin propellers: arrangement | mirrored about the centre plane, outward-turning (starboard right-handed) |  |
| INFO | propeller | Propeller choice | not evaluated: 'synthesized_blade' |  |
| OK | propeller | Propeller disk clear of the hull | 0 of 144 disk sample points inside the hull solid |  |
| WARN | propeller | Propeller tip clearance | 0.27 D to the hull, less than the 0.28 D asked (ABS 25 % D; it meets DNV's 0.25 D): the pressure pulses on the hull grow as the clearance falls (about clearance^-1.5) | set propeller.placement: auto (the largest disk that meets the clearances), or a smaller diameter |
| OK | propeller | Propeller clearance at 0.7 R | 0.42 D from the 0.7 R circle to the hull; asked 0.25 D (twin screws: no propeller post, the tip figure) |  |
| OK | propeller | Propeller baseline clearance | the tip is 0.290 D below the base line |  |
| INFO | propeller | Propeller tip immersion | the tip is 0.49 D under the still waterline; design practice keeps about 0.5 D so the propeller stays submerged in ballast with an aft trim (Schneekluth and Bertram) |  |
| WARN | propeller | Propeller diameter over draught | D/T 0.836; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax |  |
| WARN | propeller | Working propeller: tip immersion | the tip is 2501 mm under the still water, less than half the dynamic head V^2/2g (5396 mm) the stern wave can draw down: watch the water fraction at the disk |  |
| OK | propeller | Working propeller: cells across the disk | 3.0 cells across the disk's 0.617 m (cells of 206 mm) |  |
| OK | propeller | Open-water curve | synthesized 3D blade: J 0 to 1.51, zero thrust at J 1.26 |  |
| OK | propeller | Bare-hull iterations | the bare hull runs at most 450 iterations at 10.29 m/s: the water passes the hull about 16 times (an estimate); about 15 passes give a mean over whole swings of its drag (the live runs needed 7 to 12) |  |
| INFO | geometry | Transom stern | immersed 300 mm, 14.2 m wide; Fn_T = 6.00: dry (the flow separates at the lower edge) |  |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\naval_dtmb5415_demo (57 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
