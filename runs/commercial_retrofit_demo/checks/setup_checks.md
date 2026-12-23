# Set-up checks

| Status | Area | Check | Detail | Fix |
|---|---|---|---|---|
| OK | geometry | Hull orientation | length 88.000 m along x, beam 13.200 m, height 9.922 m |  |
| OK | geometry | Hull watertight | closed surface, 181632 triangles, volume 8736 m³ |  |
| OK | geometry | Freeboard vs bow wave | freeboard 4.42 m > 1.5 x stagnation rise 2.11 m |  |
| OK | geometry | Draft | T = 5.5000 m = 55 % of the hull height; displacement 4552 t, CB 0.694 |  |
| INFO | geometry | Symmetry | full hull input, full domain (set to full) — a symmetric case runs twice as fast in a half domain |  |
| OK | domain | Domain upstream length | 1.5 L (workshop 0.5 L or more) |  |
| OK | domain | Domain downstream length | 2.5 L (workshop 1 L or more) |  |
| OK | domain | Domain half width | 1.5 L (workshop 1 L or more) |  |
| OK | domain | Domain depth vs wavelength | depth 88 m >= lambda/2 = 13.2 m |  |
| OK | domain | Depth Froude number | Fnh = 0.219 (deep water) |  |
| OK | domain | Air height | 44 m above the free surface; bow wave rise 2.11 m, freeboard 4.42 m |  |
| OK | domain | Hull inside the domain | hull x [-44, 44] z [-5.5, 4.42] in domain x [-176, 264] z [-88, 44] |  |
| OK | domain | Blockage | midship area / water section = 0.29 % |  |
| OK | boi | BOI wake coverage | refinement reaches 2.60 L behind the stern (Kelvin wake) |  |
| OK | boi | BOI Kelvin wedge width | BOI half width 35.2 m, Kelvin wedge at 1 L astern 37.7 m |  |
| OK | boi | BOI vertical extent | z from -7.15 m to 5.5 m (draft 5.5 m, bow rise 2.11 m) |  |
| OK | boi | BOI boi_wake resolves the waves | 33 cells per transverse wavelength (26.5 m at the lowest speed) at 0.803 m |  |
| OK | sizing | Hull face size | 292 mm = L/301 (workshop L/300) |  |
| OK | sizing | Surface max size | 2.34 m = L/38 |  |
| OK | sizing | Free-surface prism band | 25 layers x 21.1 mm = 1.01 m each side; bow wave rise 2.11 m at 6.43 m/s |  |
| OK | sizing | Hull prism layers / y+ | target y+ 300 -> first height 3.83 mm, 20 layers, growth 1.2, sized at 6.43 m/s |  |
| OK | sizing | Prism stack transition | last layer / hull face size = 0.42 (stack 0.714 m, boundary layer ~0.599 m) |  |
| INFO | sizing | Hull y+ recommended | Recommended for this hull: y+ 225 (wall functions), first cell 2.87 mm, about 21 layers at 6.43 m/s. Why: Re 4.8e+08: scaled with the Reynolds number (4.8e+08): a wall-function first cell that the prism stack can still reach; Re 4.8e+08: the boundary layer is thick enough for wall functions (the first cell is 3 % of it at 0.1 L, its edge at y+ 15070 there). Alternative: y+ 1 (wall resolved: SST resolves the viscous sublayer; better for the stern flow and the wake of an immersed transom; about 51 layers instead of 21, so more cells and a slower solve), first cell 0.0128 mm. Set now: 300. |  |
| OK | sizing | Cell count estimate | ~9.97 M cells (BOIs 0.66 M, core 0.53 M, free-surface prisms 8.11 M, hull prisms 0.67 M); ~13.0 GB |  |
| OK | sizing | Cells per solver process | 623 k on 16 processes (24 CPUs seen) |  |
| INFO | sizing | Refinement study budget | fine level (x0.707) ~28.2 M cells, ~37 GB |  |
| OK | speed | Froude number | Fn = 0.2189 at 6.431 m/s (12.5 kn) |  |
| INFO | speed | Water | sea water at 15 °C (ITTC 7.5-02-01-03 rev. 02 (2011)): density 1026.0210 kg/m³, viscosity 1.2201e-03 Pa s |  |
| OK | speed | Reynolds number | Re = 4.76e+08 |  |
| OK | solver | Iterations | 3000 pseudo-transient iterations, time-scale factor 0.1; the water passes the hull about 110 times (pseudo time step about 0.503 s, limited by gravity; an estimate from Fluent's automatic rule) |  |
| OK | solver | Boundary type inflow | pressure-inlet |  |
| OK | solver | Boundary type outflow | pressure-outlet |  |
| OK | solver | Boundary type ship | wall |  |
| OK | solver | Boundary type interface | internal |  |
| OK | solver | Turbulence model | sst |  |
| INFO | solver | Interface adaption | off (prism band alone resolves the free surface) |  |
| OK | propeller | Propeller disk submerged | disk top 2665 mm below the waterline, centre z = -4.035 m |  |
| OK | propeller | Propeller plane position | x = 42.17 m, 2.1 % L ahead of the stern |  |
| OK | propeller | Propeller disk clear of the hull | 0 of 144 disk sample points inside the hull solid |  |
| OK | propeller | Propeller tip clearance | 0.25 D to the hull (at 0 deg on the tip circle); the guidance asks 0.25 D (ABS 25 % D, DNV single screw 0.20 D for 4 blades) |  |
| OK | propeller | Propeller clearance at 0.7 R | 0.40 D from the 0.7 R circle to the hull; DNV asks (0.35 - 0.02 Z) D = 0.27 D |  |
| OK | propeller | Propeller baseline clearance | the tip is 0.035 D above the base line |  |
| OK | propeller | Propeller tip immersion | the tip is 0.97 D under the still waterline |  |
| OK | propeller | Propeller diameter over draught | D/T 0.498; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax |  |
| INFO | geometry | Transom stern | immersed 1.63 m, 9.9 m wide; Fn_T = 1.61: wet (recirculating); a wet or partly wet transom sheds an unsteady wake: expect an oscillating drag and judge the run by its period mean |  |
| OK | project | Work directory | C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent\runs\commercial_retrofit_demo (89 GB free) |  |
| WARN | project | Synced folder | the run folder or the run database lies in a cloud-synced folder (OneDrive) | Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox (e.g. %LOCALAPPDATA%\hullres\runs) |
