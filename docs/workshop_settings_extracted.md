# Ansys workshop "Free Surface Flow Around a Wigley Hull" (2023 R2) — settings extracted slide by slide

Every value below was read from the 44-page PDF and is mapped to the place in the
scripts where it is reproduced.  Values marked **param** are not hard-coded but
derived from the hull (LWL, T) and the speed so the same scripts work for a
different hull.

## Geometry and domain (slides 3, 4, 35–37)

| Item | Workshop | Script |
|---|---|---|
| Model | half hull, midplane symmetry | `geometry_pygeometry.build_domain` (full hulls are split on y = 0) |
| Upstream length | l/2 ahead of the bow | `domain.upstream_L = 0.5` **param** |
| Downstream length | l behind the stern | `domain.downstream_L = 1.0` **param** |
| Half width | 3/2 l | `domain.half_width_L = 1.5` **param** |
| Air above WL | d (draft) | `domain.air_height_T = 1.0` **param** |
| Water below WL | 5 d | `domain.depth_T = 5.0` **param** |
| Geometry file | `wigley_hull_split.dsco`, two fluid bodies (air / water) sharing the free-surface face | two extruded blocks `fluid_air`, `fluid_water` in one component with Share Topology; hull subtracted |
| Labels | bottom, inflow, interface, midplane, midplane_finer, outflow, ship, side, top, boi | identical named selections (`classify_faces`) |
| BOI | box covering slightly more than the hull height in z and the full domain length in x | `domain.boi.*` **param** (extended beyond the domain so it never shares topology) |
| Hull length / speed | l = 3.014 m, 1.452 m/s, Re = 4.4 × 10⁶ | `examples/wigley`, `config.yaml` |

Scrutiny notes: the slide-25 Reynolds number 4.4075 × 10⁶ corresponds to μ ≈ 9.9 × 10⁻⁴ Pa·s, not the 8.889 × 10⁻⁴ Pa·s set in the materials panel (slide 10) — with the panel value Re = 4.91 × 10⁶ and ITTC-57 C_f = 0.00341 instead of 0.00348. The scripts always compute Re from the material values actually used. The hull in the workshop extends to the top of the air region (freeboard = d), so the deck is cut by the top symmetry plane; a hull with a lower deck simply leaves a deck face inside the air block (it becomes part of `ship`).

## Boundary conditions (slides 4, 12, 13)

| Zone | Type | Settings | Script |
|---|---|---|---|
| inflow | pressure-inlet | open channel, inlet group 1, secondary phase water, *Free Surface Level and Velocity*: level 0 m, V = 1.452 m/s, bottom level −1000 m; density interpolation *From Neighboring Cell*; turbulence *Intensity and Length Scale* 4 % / 0.09042 m (3 % l) | `solver_pyfluent.setup_case` — bottom level defaults to the real domain bottom (`solver.bottom_level: null`), set `-1000` to copy the workshop |
| outflow | pressure-outlet | open channel, outlet group 1, *Free Surface Level* 0 m, bottom level −1000 m, density *From Neighboring Cell*; backflow direction *Normal to Boundary*, backflow pressure *Total Pressure*; same turbulence | same |
| ship | wall | no slip | discovered as `ship*` walls |
| side, midplane, midplane_finer, top, bottom | symmetry | — | `BOUNDARY_TYPE_BY_PREFIX` |
| interface | internal | fluid-fluid boundary converted from wall | `WallToInternal: Yes` in Describe Geometry |

## Meshing (slides 6, 7, 35–43)

| Task | Workshop | Script (`meshing_pyfluent`) |
|---|---|---|
| Import Geometry | CAD, single file, units mm | `LengthUnit` = mm for hulls < 10 m, else m; sizes converted |
| Add Local Sizing — facesize_1 | Face Size 10 mm, growth 1.2, labels midplane_finer + ship | `face_size_ship` **param** (L/301) |
| Add Local Sizing — boi_1 | Body Of Influence 40 mm, growth 1.2, label boi | `boi_size` **param** (L/75) |
| Generate the Surface Mesh | min 10 mm, max 80 mm, growth 1.2, Curvature & Proximity, normal angle 18°, 1 cell per gap, proximity to edges | `min_size`, `max_size` **param** (L/301, L/38) |
| Describe Geometry | only fluid regions, no voids; fluid-fluid wall → internal: Yes; share topology: No; multizone: No | identical |
| Update Boundaries | see table above | identical, resolved by label prefix |
| Update Regions | geom-wigley + geom-wigley1 both fluid (merged into one fluid domain) | regions forced to fluid |
| Add Boundary Layers — prism_layers | uniform, 25 layers, growth 1.05, first height 1 mm, add in fluid-regions, grow on selected-labels: interface | `prism_*` **param**; layers auto-increased when the band is thinner than 0.44 V²/2g |
| Generate the Volume Mesh | Fluent, poly-hexcore, global sizing, peel layers 1, min/max cell length 10/80 mm (auto), parallel | identical |
| Result | 926 168 cells, min orthogonal quality 0.35 (acceptable; 0.1 is the usual floor) | `mesh_manifest.json` records the cell count; quality printed by `get_cell_quality_limits` |

Scrutiny notes: the prism stack is 1 mm × 25 layers × 1.05 = 47.7 mm on each side of the free surface, i.e. ±0.44 V²/2g (bow stagnation rise 107 mm); the measured wave amplitude (±38 mm, slide 28) stays inside the stack, which is why the interface resolution is good. The scripts keep that ratio when the speed changes. `midplane_finer` is a separate face on the symmetry plane next to the hull (it only appears in the label list); the scripts recreate it by imprinting a line on the midplane at the BOI z-limits.

## Solver (slides 9–20)

| Panel | Workshop | Script |
|---|---|---|
| General | pressure-based, steady, 3D double precision, gravity Z = −9.81 | identical (`gravity` in config) |
| Viscous | k-ω SST, production limiter on (default) | identical |
| Materials | air: ideal-gas density, μ = 1.7894 × 10⁻⁵; water-liquid: ρ = 998.2, μ = 8.889 × 10⁻⁴ | config `fluids` |
| Multiphase | VOF, implicit, sharp, interfacial anti-diffusion, implicit body force, open channel flow, VF cutoff 1 × 10⁻⁸, air primary / water secondary | identical |
| Named expressions | density 998.2 [kg/m³]; velocity 1.452 [m/s]; wetted_area = Sum(VolumeFraction(phase='water'),['ship_1'],Weight='Area'); friction_coefficient = Sum(WallShearStressVector.x·FaceAreaMagnitude,['ship_1'])/(0.5·density·velocity²·wetted_area) | `rho_water`, `u_ship`, `ref_area`, `friction_coefficient`, plus `friction_force_x` — zone names taken from the mesh. **Fluent 2026 R1 does not accept a phase volume fraction in a named expression** (every spelling tested live is kept but marked invalid and blocks the initialisation), so the wetted area is not an expression: the friction coefficient is referenced to the static wetted surface of the hydrostatics and the dynamic wetted area is integrated from the face data (water fraction × face area) in the post stage |
| Reference values | area = wetted area 0.6757911 m² (evaluated), ρ = 998.2, V = 1.452, length 1, zone wigley | area = static wetted surface of the hydrostatics (0.67571 m², ITTC reference area); the wetted area of the initialised VOF field (0.67838 m² live) is logged as a cross-check together with the hydrostatic vertical force; length = LWL |
| Report definitions | cd_drag (Drag Coefficient on ship_1, force vector 1 0 0) with file + plot; cf_friction expression report with file + plot | identical (`cf_friction` as a `single_valued_expression` report, the 2026 R1 object), plus drag force, vertical-force coefficient, pitch-moment coefficient and the y+ surface reports; one report file `coefficients.out` |
| Methods | Coupled, pseudo time global time step, Green-Gauss node based, Modified Body Force Weighted pressure, second-order upwind density/momentum/k/ω, Compressive volume fraction, warped-face gradient correction on | identical (pressure scheme chosen from the allowed list; falls back to body-force-weighted/PRESTO!) |
| Controls | pseudo-time explicit relaxation: pressure 0.7, momentum 0.3, others default (density 1, body forces 1, volume fraction 0.5, k/ω 0.75, turbulent viscosity 1); energy equation deselected | identical |
| Initialisation | standard, compute from inflow_1, open channel initialisation *Flat*; initial values 1.452 m/s, k = 0.00506, ω = 8.74 | `compute_defaults` from the inlet + open channel flat init |
| Residuals | convergence criterion none; plot on | identical |
| Run | pseudo time automatic, time scale factor 0.1, length scale conservative, 3000 iterations, reporting interval 1 | identical (`solver.iterations`, `time_scale_factor`) |

## Results (slides 22–32)

| Item | Workshop | Script (`post_pyfluent`) |
|---|---|---|
| Convergence | residuals fall monotonically; C_d settles after ≈ 1800 iterations; C_f flat after ≈ 300 | `convergence_cd_cf.png` from the report file |
| Coefficients | C_d = 0.00488, C_f = 0.00371 vs ITTC-57 0.00348 (Re 4.4075 × 10⁶) | report definitions + pressure/viscous split (reduction API) → C_T, C_F, C_P, C_R, C_W |
| Free surface | iso-surface `water-vof=0.5` from zone wigley; contour of Z-Coordinate (node values, boundary values, draw mesh, smooth) — range −0.023 … 0.038 m | `free-surface` iso-surface, Fluent contour picture + matplotlib wave pattern |
| Wave profile | iso-surface `interface-line` on ship_1; XY plot of Z-Coordinate vs x (direction 1 0 0): crest +0.038 m near the bow (x ≈ −1.4 m), trough −0.019 m at x ≈ −0.85 m; agreement with Sarda (1986) | vertices of `interface-line` binned along x → `wave_profile_hull.csv/.png`; experimental overlay from a CSV |
| References | Zwart (CFX 11 validation), Sarda 1986 PhD, ITTC 1957 | README |
