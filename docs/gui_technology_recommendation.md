# GUI technology recommendation — hull resistance tool (WDB PoC)

*Adriti Techno Engineering · November 2026 · companion to `hull_resistance_pyfluent`*

## Bottom line

Build the GUI in **Python, end to end**: a **PySide6 (Qt 6) desktop application** with a **PyVista / VTK viewport** (through `pyvistaqt`), **pyqtgraph** for live monitors, the existing `hullres` pipeline as the backend running in worker threads, and **uv** as the installer / environment manager. Rust enters the stack only as `uv` itself (a single static binary) and, later, optionally as a **Tauri** shell if the tool is ever served as a web page.

This is not a paper recommendation: `hullres_gui/` in this package is a working implementation of exactly that stack, driven through every interaction you listed under a virtual display (screenshots in the README). It loads a STEP hull with its B-rep faces individually pickable, lets you drag the water plane or type a draft / displacement with the NAPA-style hydrostatics updating live, lets you add, select, resize, rotate and move several bodies of influence (box, cylinder, Kelvin wedge) with VTK widgets or by numbers, lets you click any domain or hull face to set its Fluent type or group it into a named selection (including "make this end face the inflow"), and runs the pipeline stages — single run, speed sweep, mesh refinement study, PDF report — in the background with a console, progress bar and result plots. Half or full hull body, the prism-layer calculator for the hull y+, the propeller disk for the nominal wake, steady interface adaption, the folded advanced Fluent settings, the built-in validation cases, the set-up checks and the run database were added in the second iteration on the same stack without touching the architecture. Everything the GUI does is written to the same `config.yaml` the command-line pipeline consumes, so a WDB engineer can reproduce any GUI session headless on a cluster.

## Why this stack and not the others

| Option | 3-D CAD interaction (face pick, box gizmo, plane drag) | Languages to maintain | Modern look | Licence | Fit for the Nov PoC |
|---|---|---|---|---|---|
| **PySide6 + PyVista/VTK (recommended)** | Native: VTK ships box / plane / affine widgets and cell pickers; 60 fps on the RTX PRO 6000 | Python only | Styled entirely from the Adriti Design System tokens through a Qt style sheet (what the prototype does); no third-party widget theme needed | LGPL (Qt), MIT (PyVista), BSD (VTK), MIT (pyqtgraph) | Best: shortest path, every requirement already demonstrated |
| **trame (Kitware)** — Vuetify web UI, same PyVista scene, remote rendering | Same VTK widgets, server side; latency over LAN is fine, local rendering (vtk.js / WASM) loses the widgets | Python only (Vue inside trame) | Material Design out of the box | Apache-2.0 / BSD-3 | Good second choice; pick it when WDB wants to open the tool from any laptop in a browser or run it on a central workstation / HPC |
| **Tauri 2 (Rust) + React/Vue + Three.js or vtk.js + FastAPI sidecar** | Must be built: raycast picking, transform gizmos, plane dragging, STEP tessellation server side | Rust + TypeScript + Python | Any design you want | MIT/Apache | Only when productising for many seats; 3× the surface area to maintain |
| **Pure Rust GUI (egui, iced, Slint)** | Nothing comparable to VTK: no CAD widgets, pickers, STEP tessellation or Fluent data path; everything would be written from scratch | Rust + Python (PyAnsys is Python) | Modern, but you build every widget | MIT/Apache/GPL (Slint) | Not recommended |
| **Streamlit / Dash / NiceGUI** | Display only or weak picking back into Python; no CAD gizmos | Python | Modern | Apache/MIT | Not recommended for an interactive CAD front-end |
| **Ansys Discovery / SpaceClaim scripting as the GUI** | Full CAD interaction, but it *is* Ansys' GUI, not a WDB tool | IronPython / Discovery script | Ansys look | Covered by the base licence | Useful for engineers, wrong product for WDB's "one interface" requirement |

The deciding facts behind the table:

* **The hard part is 3-D interaction, and VTK already has it.** PyVista exposes `add_box_widget` (drag handles to resize, drag a face to rotate), `add_plane_widget` locked to one axis (the water baseline), `add_affine_transform_widget` (translate / rotate gizmo), `vtkCellPicker` with pick lists, clipping and slicing — all used by the prototype with a few dozen lines each. Any non-VTK route re-implements this.
* **PyAnsys itself is built on PyVista.** `ansys-geometry-core` tessellates bodies per face (`body.tessellate(merge=False)`), `ansys-tools-visualization-interface` (the common PyAnsys visualizer) is PyVista with optional trame, and `ansys-fluent-visualization` renders Fluent fields through PyVista. Keeping the GUI on the same library means the Fluent mesh and the free-surface iso-surface land in the same viewport without conversion.
* **One language.** Your team writes Python (PyFluent, PyAnsys Geometry, the hydrostatics). Qt from Python is a mature, well-documented path; `pyvistaqt` 0.13 (September 2026) targets PySide6 6.x and is maintained by the PyVista organisation.
* **Licence hygiene for a government deliverable.** The recommended stack is LGPL/MIT/BSD. The one tempting add-on, PySide6-Fluent-Widgets, is GPLv3 for non-commercial use and needs a commercial licence otherwise; the prototype therefore styles plain Qt from the Adriti Design System tokens (navy / amber / white, Cambria + Calibri, hairlines, square corners) and needs no third-party theme.
* **Rust where it earns its keep.** `uv` (Rust) gives one-command, reproducible, idempotent environments — the "install only what is missing" behaviour you asked for. Tauri (Rust) is Kitware's documented way to wrap a trame app as a desktop binary, so the web path stays open without rewriting the UI.

## How each requirement is met

| Requirement | Mechanism in `hullres_gui` |
|---|---|
| Rotate / edit the body of influence through the UI | Selected box BOI = VTK box widget (sphere handles resize, dragging a face rotates, middle-drag translates); optional 3-D gizmo (arrows translate, rings rotate); cylinder / wedge BOIs use the gizmo plus numeric fields; every change is mirrored into centre / size / yaw spin boxes and vice versa |
| Select the inlet face where the flow happens | Click any face in the viewport; a click on the same pixel cycles through the faces behind it (translucent domain faces never hide one another); "Make this end face the inflow" turns the hull around if you picked the opposite end, so inflow is always the face the bow looks at |
| Select multiple BOI shapes | A list with enable/disable check boxes, add box / cylinder / Kelvin wedge, duplicate, remove, reset to the workshop default; each BOI has its own target cell size and growth rate and becomes one "Body Of Influence" local sizing in Fluent Meshing |
| Adjust the water baseline by mouse or data entry | Drag the cyan plane (implicit-plane widget locked to z), move the slider, or type waterline z / draft / displacement / static trim; hydrostatics (T, Δ, WSA, AWP, LCB, KB, BM, KM, TPC, MCT, CB/CP/CM/CWP) recompute in ~50 ms and the wet part of the hull recolours while dragging |
| Modern, user-friendly | The Adriti Design System applied to every widget (see the section below), step navigation (Geometry → Waterline → Domain & BOI → Boundaries → Mesh → Solve → Results → Validation → Runs → Checks), cards with hints, live status bar, pipeline console, Holtrop-Mennen resistance curve always available even before any CFD |
| Simple install, nothing re-installed | `launch.bat` → `uv sync` (creates `.venv` once, afterwards checks the lock file in milliseconds and installs only what is missing) → `uv run --no-sync hullres-gui`; the Checks page shows every package, the Ansys install, the licence server and the GPU driver, and its "Install missing" button runs the same `uv sync` |
| Base Ansys 2026 R1 licence | PyFluent (meshing + solver + field data) and PyAnsys Geometry talk to the local 2026 R1 install; the STEP faces in the GUI and the hull tessellation for the hydrostatics come from OpenCascade (cadquery), so **no Ansys licence is consumed until you press "Generate mesh"** |

## Install and connect on the ADRITI workstation (and at WDB)

The environment is described once in `pyproject.toml` and frozen in `uv.lock` (125 packages, resolved for Windows, Linux and macOS, Python 3.12/3.13). `launch.bat` installs `uv` if it is missing (one PowerShell line, no administrator rights), runs `uv sync --all-extras`, and starts the GUI through `uv run`. The second launch takes well under a second because `uv sync` only compares the lock file with `.venv` and touches nothing that is already there.

Connecting to Ansys needs nothing beyond the normal install: PyFluent finds Fluent through `AWP_ROOT261`, PyAnsys Geometry starts the Geometry Service from the same root, and both use the licence server already configured for Fluent (on ADRITI that is `1055@localhost`). The Checks page checks all of this, including a TCP probe of the licence port and PyFluent's launch command in dry-run mode, before any run.

Two version facts matter today. The project pins `ansys-fluent-core<0.43` because 0.42.2 is the release validated live against Fluent 2026 R1 (the settings-path validator shows 111/111 paths present for 2026 R1 with that version, and the mock tests cover the same calls); 0.43 has not been exercised against this pipeline. `ansys-geometry-core` 0.18 requires Python 3.12 or newer, so the project requires 3.12–3.13.

For an air-gapped WDB machine, `tools\make_wheelhouse.bat` on any online Windows PC exports the locked requirement list and downloads every wheel into `wheels\`; copy the project folder (with `wheels\` and the `uv` installer) to the offline machine and run `launch.bat --offline`. The Ansys products stay where they are; only the Python side travels.

## Architecture

```
hullres_gui/
  app.py          main window: toolbar, step navigation, viewport, pages, console, worker wiring
  state.py        Project — the single model: config dict, hull, waterline/trim, hydrostatics, BOIs, boundaries
  viewport.py     PyVista/VTK view: hull faces, water plane widget, domain faces, BOI widgets, click picking
  panels_setup.py Geometry · Waterline · Domain & BOI · Boundaries pages
  panels_run.py   Mesh · Solve · Results pages
  panels_extra.py Runs · Checks pages
  workers.py      pipeline stages in a QThread with line-by-line log streaming
  cad.py          STEP faces via cadquery/OpenCascade (or PyAnsys Geometry); STL via trimesh
  doctor.py       environment + Ansys checks, "install missing"
  theme.py        Adriti Design System tokens -> Qt palette, fonts and style sheet (Calibri/Cambria, Carlito/Caladea fallbacks)
hullres/          the pipeline (unchanged contract): hydrostatics → geometry → mesh → solve → post
  bois.py         BOI shapes shared by GUI, hydrostatics, geometry and meshing stages
  boundaries.py   boundary roles, Fluent types, hull face groups
```

Three rules keep it maintainable. The pipeline never imports Qt — the GUI calls the same stage functions as `run_hull_resistance.py` and reads the same JSON/CSV outputs. All Qt objects live in the main thread; stages run in `QThread` workers and report through signals (this is also why the optional `ansys-fluent-visualization` rendering is off by default: it opens its own Qt window and must not be called from a worker). The GUI's whole state round-trips through `config.yaml` (`domain.bois`, `boundaries.types`, `boundaries.hull_face_groups`, `waterline.draft`), so there is no hidden GUI-only setting.

## The Adriti Design System in Qt

The GUI is styled from the tokens of the Adriti Design System (the one published from the letterhead and the technical-report deck), so the tool looks like an Adriti report and not like a generic CAE package:

| Design-system rule | Where it appears in the GUI |
|---|---|
| Navy `#1B365D` is the structural colour; amber `#B45309` the only accent; white pages, flat fills, no shadows, square corners, 1 px `#D1D5DB` hairlines | 17 px navy spine on the left edge, navy panel headers and table headers, short amber rule above every title, amber step discs, hairline borders everywhere, radius 0 except the status pills |
| Cambria Bold for titles and big numbers, Calibri for everything else; caps labels at 9–12 px bold with 0.1 em tracking | Page and window titles in Cambria (Caladea when Cambria is missing), body in Calibri (Carlito fallback), every button / kicker / panel header upper-cased and tracked in code because Qt style sheets have no `letter-spacing` |
| Cards: 40 px solid header strip with a white caps label, alternating white and cream `#F4F1EC`, info panels in navy-50 `#EEF2F7` with a `#C8D2E0` border | `Card` (header strip + form body, alternating fills down each page) and `hint` (info panel) in `widgets.py` |
| Buttons: primary navy, secondary white with hairline, ghost; hover darkens or gains a navy-50 fill; inputs gain a 2 px navy edge on focus | `button()` variants and the `QPushButton` / input rules in `theme.py` |
| Tables: navy header row, bold first column, white / `#F9FAFB` zebra, hairline rows; status columns are solid-filled cells with white caps text | hydrostatics and results tables, the boundary tree, the checks tables (OK / WARN / FAIL cells), the run database |
| "Bottom line" navy bar with an amber caps label | the status bar across the foot of the window (STATUS + hydrostatics summary + run progress) |
| Kicker + small logo top-right, title top-left, hairline under the header | the window header: Adriti mark + wordmark, the kicker "ADRITI TECHNO ENGINEERING · PYANSYS PIPELINE · ANSYS 2026 R1" |
| Imagery: cool grey-blue CAD renders on white, charts in navy / navy-500 / amber / red / grey | white viewport, grey-blue hull with navy wet part and an amber waterline, amber BOI widget, white pyqtgraph plots with the chart palette |
| Content: sentence case, one-sentence subtitles that state the takeaway, no emoji, no exclamation marks, British spelling, middle dots as separators | all page titles, subtitles, hints and status text |

The brand fonts themselves are not redistributed: Calibri and Cambria are used when Windows has them (always, on the ADRITI workstation), and the SIL-OFL metric-compatible Carlito and Caladea shipped under `hullres_gui/assets/fonts` take over on any machine without them, so layouts do not shift.

## Where this goes next for the WDB tool

For the PoC, ship the desktop application as it is. When the full WDB design-tool suite takes shape with Vithi IT heading the architecture, the same `Project`/`hullres` layer serves either of two front-ends: keep PySide6 for an engineering workstation tool, or move the viewport and pages to **trame** (same PyVista scene, Vuetify pages, served from one workstation to browsers on the WDB LAN, wrapped with PyWebView or Tauri when a desktop icon is wanted). Nothing in the pipeline or the configuration contract changes for that move, which is the main reason to keep the GUI thin and the state in one place now.

## Risks and how the package handles them

Software OpenGL (no GPU driver, RDP sessions) makes VTK slow and is flagged by the Checks page; the fix is the NVIDIA driver, not code. PyFluent's settings API moves between releases; `tools/validate_api_paths.py` checks every path against the installed version and the solver stage carries release-specific fallbacks. The Geometry Service needs a geometry licence (Discovery/SpaceClaim); the GUI avoids it until the geometry stage, and cadquery covers the interactive part. Very large hulls (hundreds of CAD faces, millions of triangles) stay interactive because picking uses pick lists and the wet/dry colouring is a cell flag, not a re-mesh; the STEP tessellation tolerance is a parameter. A running Fluent iteration cannot be interrupted from outside PyFluent's blocking call; "Stop after stage" ends the run at the next stage boundary, and Fluent's autosave keeps the data.

## Sources

[PyVista plotting widgets](https://docs.pyvista.org/api/plotting/_autosummary/pyvista.plotter.add_box_widget) · [pyvistaqt 0.13 on PyPI](https://pypi.org/project/pyvistaqt/) · [PySide6 6.12 on PyPI](https://pypi.org/project/PySide6/) · [trame desktop deployment (PyWebView / Tauri)](https://kitware.github.io/trame/guide/deployment/desktop.html) · [trame-vtk remote/local rendering](https://github.com/Kitware/trame-vtk) · [ansys-tools-visualization-interface](https://github.com/ansys/ansys-tools-visualization-interface) · [PySide6-Fluent-Widgets licence](https://pypi.org/project/PySide6-Fluent-Widgets/) · [uv documentation](https://docs.astral.sh/uv/) · [PyFluent documentation](https://fluent.docs.pyansys.com/) · [PyAnsys Geometry](https://geometry.docs.pyansys.com/)
