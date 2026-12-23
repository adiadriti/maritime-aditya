"""
meshing_pyfluent.py — PyFluent meshing-mode stage (Watertight Geometry workflow).

Reproduces the appendix of the Ansys Wigley workshop, task by task:

    Import Geometry            CAD, single file, working unit mm (or m for big ships)
    Add Local Sizing           facesize (Face Size 10 mm on ship + midplane_finer, GR 1.2)
                               boi_1   (Body Of Influence 40 mm on label 'boi', GR 1.2)
    Generate the Surface Mesh  min 10 mm, max 80 mm, GR 1.2, Curvature & Proximity, 18 deg,
                               1 cell per gap, proximity scoped to edges
    Describe Geometry          only fluid regions, no voids (a half domain: the hull opens onto the centre
                               plane); fluid regions and voids (a full domain: the hull's inside is a closed
                               void, never meshed); wall -> internal: Yes; share topology: No (done in CAD);
                               multizone: No
    Update Boundaries          inflow pressure-inlet, outflow pressure-outlet, ship wall,
                               interface internal, side/midplane/midplane_finer/top/bottom symmetry
    Update Regions             fluid_air + fluid_water -> fluid; a void (dead region) stays dead
    Add Boundary Layers        uniform, 25 layers, GR 1.05, first height 1 mm,
                               add in fluid-regions, grow on selected-labels: interface
    Generate the Volume Mesh   poly-hexcore, global sizing, peel layers 1, parallel

All sizes come from ``hull_params.json`` (scaled with LWL), so the same script
meshes a 3 m model or a 100 m frigate.

The classic ``workflow.TaskObject[...]`` API is used on purpose: it is the
journal-compatible interface that is identical from Fluent 2022 R2 to 2026 R1,
so the script is portable to whatever Fluent release WDB has installed.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Dict, List, Optional

from . import progress
from . import boundaries as bnd

BOUNDARY_TYPE_BY_PREFIX = {
    "inflow": "pressure-inlet",
    "outflow": "pressure-outlet",
    "ship": "wall",
    "hull": "wall",
    "rotor_wall": "wall",
    "mrf_interface": "internal",
    "interface": "internal",
    "side": "symmetry",
    "midplane_finer": "symmetry",
    "midplane": "symmetry",
    "top": "symmetry",
    "bottom": "symmetry",
}


def launch_meshing(cfg: dict, cwd: Optional[Path] = None):
    import ansys.fluent.core as pyfluent
    from . import ansys_compat

    mcfg = cfg.get("mesh", {})
    scfg = cfg.get("solver", {})
    kw = dict(
        mode="meshing",
        precision="double",
        processor_count=int(mcfg.get("processor_count", 4)),
        ui_mode=str(scfg.get("ui_mode", "no_gui")),
        cleanup_on_exit=True,
    )
    if cwd is not None:
        cwd_resolved = Path(cwd).resolve()
        cwd_resolved.mkdir(parents=True, exist_ok=True)      # Fluent refuses to start in a folder that does not exist
        kw["cwd"] = str(cwd_resolved)
    session = ansys_compat.launch_fluent_compatible(
        pyfluent,
        requested_version=scfg.get("product_version"),
        log=print,
        **kw,
    )
    progress.register_session(session)
    return session


def _close_session(session) -> None:
    if session is None:
        return
    try:
        session.exit()
    except Exception as exc:
        print(f"[meshing] Fluent Meshing session not closed cleanly: {exc}")
        try:
            getattr(session, "force_exit", lambda: None)()
        except Exception:
            pass
    finally:
        try:
            getattr(progress, "unregister_session", lambda _s: None)(session)
        except Exception:
            pass


def _unit_factor(working_unit: str) -> float:
    return {"mm": 1000.0, "cm": 100.0, "m": 1.0, "in": 39.3700787}[working_unit]


def _labels_in_session(meshing) -> List[str]:
    """Labels known to Fluent Meshing after the CAD import (best effort)."""
    try:
        mu = meshing.meshing_utilities
        objs = mu.get_all_objects()
        labels: List[str] = []
        for o in objs:
            labels += list(mu.get_labels(object_name=o, label_name_pattern="*") or [])
        return sorted(set(labels))
    except Exception:
        return []


def _execute(task, name: str, log: List[str]) -> None:
    """Run a workflow task and fail loudly.  A task whose Execute() returns False or that
    reports errors leaves the next tasks working on stale data (the original code went on
    to write a mesh that was never generated)."""
    progress.report(task=f"meshing: {name}")
    result = task.Execute()
    errors, warnings = [], []
    for attr, sink in (("Errors", errors), ("Warnings", warnings)):
        try:
            sink.extend(str(x) for x in (getattr(task, attr)() or []))
        except Exception:
            pass
    for w in warnings:
        log.append(f"WARN : {name}: {w}")
    if result is False or errors:
        raise RuntimeError(f"Fluent Meshing task '{name}' failed" + (f": {'; '.join(errors)}" if errors else " (Execute returned False)"))


def _add_child(task, name: str, log: List[str]) -> None:
    result = task.AddChildAndUpdate()
    if result is False:
        raise RuntimeError(f"Fluent Meshing could not add the {name} control (AddChildAndUpdate returned False)")


def _match_labels(wanted: List[str], available: List[str]) -> List[str]:
    """Return the session labels that correspond to the wanted names (prefix match)."""
    if not available:
        return wanted
    out = []
    for w in wanted:
        hits = [a for a in available if a == w] or [a for a in available if a.startswith(w)]
        out += hits
    return sorted(set(out))


def replace_old_mesh(mesh_file: Path) -> None:
    """Remove an earlier run's mesh file before the new one is written.  Fluent Meshing's write asks before it replaces
    a file and, driven from a script, leaves the old one in place: a re-run in the same folder then solved on the earlier
    mesh.  A file that cannot be removed (open in another program) stops the stage with the reason."""
    if mesh_file.exists():
        try:
            mesh_file.unlink()
        except OSError as exc:
            raise RuntimeError(f"the earlier mesh {mesh_file} cannot be replaced ({exc}): close the program that has it "
                               f"open (a Fluent session?) and run the mesh stage again") from exc


def mesh_hull_domain(cfg: dict, params: dict, geometry_file: str | Path, out_dir: str | Path,
                     named_selections: Optional[Dict[str, int]] = None, meshing=None) -> dict:
    """Run the watertight workflow and write ``<project>_hull.msh.h5``.  A meshing session
    launched here is closed again whatever happens (a failed task must not leave a licensed
    Fluent Meshing process behind)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    own = meshing is None
    if own:
        meshing = launch_meshing(cfg, cwd=out_dir)
    try:
        return _mesh_hull_domain(cfg, params, geometry_file, out_dir, named_selections, meshing)
    finally:
        if own:
            _close_session(meshing)


def _mesh_hull_domain(cfg: dict, params: dict, geometry_file: str | Path, out_dir: Path,
                      named_selections: Optional[Dict[str, int]], meshing) -> dict:
    mcfg = cfg["mesh"]
    sizes = params["mesh_sizes"]
    unit = sizes.get("working_unit", "mm")
    f = _unit_factor(unit)
    print("[meshing] Fluent", meshing.get_fluent_version())
    log: List[str] = []

    # the transcript carries the volume-mesh statistics ("N cells were created", "minimum
    # Orthogonal Quality of: q"); they are kept for the manifest and the checks
    import re

    transcript_stats: Dict[str, float] = {}
    _rx_cells = re.compile(r"(\d[\d,]*)\s+cells were created")
    _rx_oq = re.compile(r"minimum Orthogonal Quality of:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")

    def _on_transcript(text: str, *_args, **_kw) -> None:
        for line in str(text).splitlines():
            m = _rx_cells.search(line)
            if m:
                transcript_stats["cell_count"] = int(m.group(1).replace(",", ""))
                progress.report(cells=transcript_stats["cell_count"])
            m = _rx_oq.search(line)
            if m:
                try:
                    transcript_stats["min_orthogonal_quality"] = float(m.group(1))
                except ValueError:
                    pass

    cb_id = None
    try:
        cb_id = meshing.transcript.register_callback(_on_transcript)
    except Exception:
        cb_id = None

    full_domain = str(params.get("domain", {}).get("symmetry", "half")) == "full"
    workflow = meshing.workflow
    workflow.InitializeWorkflow(WorkflowType="Watertight Geometry")
    tasks = workflow.TaskObject

    # ---- Import Geometry ------------------------------------------------------------------
    imp = tasks["Import Geometry"]
    imp.Arguments.set_state({
        "FileFormat": "CAD",
        "ImportType": "Single File",
        "LengthUnit": unit,
        "UseBodyLabels": "No",
        "FileName": str(Path(geometry_file).resolve()),
    })
    _execute(imp, "Import Geometry", log)
    labels = _labels_in_session(meshing)
    log.append(f"imported {geometry_file} (working unit {unit}); labels: {labels or 'n/a'}")
    single_phase_sub = bool((params.get("domain") or {}).get("single_phase_submerged", False))
    if labels:
        needed = ["ship", "inflow", "outflow"] + ([] if single_phase_sub else ["interface"]) + ([] if full_domain else ["midplane"])
        missing = [w for w in needed if not _match_labels([w], labels)]
        if missing:
            raise RuntimeError(f"the imported geometry carries no label(s) {missing}; labels found: {labels}. "
                               "The geometry stage names the boundaries inflow/outflow/side/top/bottom/interface/ship(/midplane)")
    else:
        log.append("WARN : Fluent Meshing reported no labels; the geometry-stage names are used unverified")

    # every hull label gets the hull face size: 'ship' and the GUI face groups 'ship_<group>'
    # (an exact 'ship' match alone would leave ship_transom etc. at the global sizes)
    ship_labels = sorted(set(_match_labels(["ship"], labels) + [lab for lab in labels if lab.startswith("ship_")]))
    rotor_labels = _match_labels(["rotor_wall"], labels)
    mrf_if_labels = _match_labels(["mrf_interface"], labels)
    want_finer = params.get("domain", {}).get("midplane_finer", mcfg.get("midplane_finer", True)) and params.get("domain", {}).get("symmetry", "half") != "full"
    finer_labels = _match_labels(["midplane_finer"], labels) if want_finer else []
    interface_labels = _match_labels(["interface"], labels)
    if named_selections:  # drop names the geometry stage did not create
        if not named_selections.get("midplane_finer"):
            finer_labels = []

    mrf_zones_meta: List[dict] = []
    gm_cand = Path(geometry_file).resolve().parent / "geometry_manifest.json"
    if gm_cand.is_file():
        try:
            mrf_zones_meta = list(json.loads(gm_cand.read_text(encoding="utf-8")).get("mrf_zones") or [])
        except Exception:
            mrf_zones_meta = []
    d_prop_ref = float(((params.get("propeller") or {}).get("diameter")) or 0.12)
    mrf_min_size_m = float(mrf_zones_meta[0]["min_size_rotor_m"]) if mrf_zones_meta else max(0.0045 * d_prop_ref, 0.00035)
    eff_min_size_m = min(float(sizes["min_size"]), mrf_min_size_m) if rotor_labels else float(sizes["min_size"])

    # ---- Add Local Sizing -----------------------------------------------------------------
    als = tasks["Add Local Sizing"]
    als.Arguments.set_state({
        "AddChild": "yes",
        "BOIControlName": "facesize_ship",
        "BOIExecution": "Face Size",
        "BOIZoneorLabel": "label",
        "BOIFaceLabelList": ship_labels + finer_labels,
        "BOISize": sizes["face_size_ship"] * f,
        "BOIGrowthRate": sizes.get("growth_rate", 1.2),
    })
    _add_child(als, "hull face-size", log)
    if rotor_labels:
        r_fsize = float(mrf_zones_meta[0]["face_size_rotor_m"]) if mrf_zones_meta else max(0.014 * d_prop_ref, 0.0008)
        als.Arguments.set_state({
            "AddChild": "yes",
            "BOIControlName": "facesize_rotor",
            "BOIExecution": "Face Size",
            "BOIZoneorLabel": "label",
            "BOIFaceLabelList": rotor_labels,
            "BOISize": r_fsize * f,
            "BOIGrowthRate": 1.20,
        })
        _add_child(als, "3D rotor blade face-size", log)
        log.append(f"3D MRF rotor face sizing: {r_fsize * f:.4g} {unit} on {rotor_labels}")
    if mrf_if_labels:
        m_fsize = float(mrf_zones_meta[0]["face_size_mrf_m"]) if mrf_zones_meta else max(0.042 * d_prop_ref, 0.0020)
        als.Arguments.set_state({
            "AddChild": "yes",
            "BOIControlName": "facesize_mrf_interface",
            "BOIExecution": "Face Size",
            "BOIZoneorLabel": "label",
            "BOIFaceLabelList": mrf_if_labels,
            "BOISize": m_fsize * f,
            "BOIGrowthRate": 1.20,
        })
        _add_child(als, "MRF interface face-size", log)
    bois = [b for b in (params["domain"].get("bois") or []) if b.get("enabled", True)]
    if not bois:  # params written by an older hydro stage: one box named 'boi*'
        bois = [{"name": "boi", "size_mesh": sizes["boi_size"], "growth_rate": sizes.get("growth_rate", 1.2)}]
    boi_summary = []
    for i, b in enumerate(bois, start=1):
        labs = _match_labels([b["name"]], labels)
        if not labs:
            boi_like = [lab for lab in labels if lab.startswith("boi")]
            if len(bois) == 1 and len(boi_like) == 1:   # geometry from an older stage: a single unnamed BOI label
                labs = boi_like
                log.append(f"BOI '{b['name']}' uses the only BOI label in the geometry, '{boi_like[0]}'")
            else:              # never fall back to another BOI's label: that would size the wrong body
                raise RuntimeError(f"BOI '{b['name']}' has no label in the imported geometry (labels: {labels}); "
                                   "the geometry stage creates one named selection per enabled body of influence")
        als.Arguments.set_state({
            "AddChild": "yes",
            "BOIControlName": f"boi_{i}_{b['name']}"[:40],
            "BOIExecution": "Body Of Influence",
            "BOIZoneorLabel": "label",
            "BOIFaceLabelList": labs,
            "BOISize": float(b["size_mesh"]) * f,
            "BOIGrowthRate": float(b.get("growth_rate", sizes.get("growth_rate", 1.2))),
        })
        _add_child(als, f"BOI {b['name']}", log)
        boi_summary.append(f"{b['name']}={float(b['size_mesh'])*f:.4g}{unit} on {labs}")
    log.append(f"local sizing: face {sizes['face_size_ship']*f:.4g} {unit} on {ship_labels + finer_labels}; BOIs: {', '.join(boi_summary)}")

    # ---- Generate the Surface Mesh --------------------------------------------------------
    gsm = tasks["Generate the Surface Mesh"]
    gsm.Arguments.set_state({
        "CFDSurfaceMeshControls": {
            "MinSize": eff_min_size_m * f,
            "MaxSize": sizes["max_size"] * f,
            "GrowthRate": sizes.get("growth_rate", 1.2),
            "SizeFunctions": "Curvature & Proximity",
            "CurvatureNormalAngle": 14 if rotor_labels else sizes.get("curvature_normal_angle", 18),
            "CellsPerGap": 1,
            "ScopeProximityTo": "edges",
        }
    })
    _execute(gsm, "Generate the Surface Mesh", log)
    if mcfg.get("improve_surface_mesh", True):
        gsm.InsertNextTask(CommandName="ImproveSurfaceMesh")
        ism = tasks["Improve Surface Mesh"]
        ism.Arguments.update_dict({"FaceQualityLimit": 0.4})
        _execute(ism, "Improve Surface Mesh", log)
    log.append(f"surface mesh: min {eff_min_size_m*f:.4g} max {sizes['max_size']*f:.4g} {unit}")

    # ---- Describe Geometry ----------------------------------------------------------------
    dg = tasks["Describe Geometry"]
    dg.UpdateChildTasks(SetupTypeChanged=False)
    # a full domain closes the hull's inside (void), and a 3D MRF rotor closes the propeller's inside (void)
    setup_type = ("The geometry consists of both fluid and solid regions and/or voids" if (full_domain or bool(rotor_labels)) else
                  "The geometry consists of only fluid regions with no voids")
    log.append(f"Describe Geometry: {setup_type}")
    dg.Arguments.set_state({
        "SetupType": setup_type,
        "CappingRequired": "No",
        "WallToInternal": "Yes",
        "InvokeShareTopology": "Yes" if mcfg.get("fluent_share_topology", False) else "No",
        "Multizone": "No",
    })
    dg.UpdateChildTasks(SetupTypeChanged=True)
    _execute(dg, "Describe Geometry", log)
    if mcfg.get("fluent_share_topology", False):
        # Describe Geometry with share topology inserts this task; it has to run, or the water
        # and air blocks stay disconnected
        try:
            _execute(tasks["Apply Share Topology"], "Apply Share Topology", log)
            log.append("share topology applied by Fluent Meshing")
        except Exception as exc:
            raise RuntimeError(f"mesh.fluent_share_topology is on but the 'Apply Share Topology' task failed: {exc}") from exc

    # ---- Update Boundaries ----------------------------------------------------------------
    ub = tasks["Update Boundaries"]
    current = {}
    try:
        state = ub.Arguments()
        cur_labels = list(state.get("BoundaryLabelList", []) or [])
        cur_types = list(state.get("BoundaryLabelTypeList", []) or [])
        current = dict(zip(cur_labels, cur_types))
    except Exception:
        pass
    if not current and labels:
        # The task arguments list no boundaries before the task has run (PyFluent returns only
        # explicitly set arguments), so the table is built from the geometry labels: every label
        # except the BOIs and the fluid bodies, previous type 'wall' (what Describe Geometry
        # assigns).  Update Boundaries re-types a label only when the Old* lists are present -
        # verified live: without them the mesh kept inflow/side/top as walls.
        current = {lab: "wall" for lab in labels if not lab.startswith("boi") and not lab.startswith("fluid_")
                   and bnd.type_for_label(lab, bnd.resolve_types(cfg)) is not None}
        log.append(f"Update Boundaries: typing the geometry labels {sorted(current)} (previous type taken as wall)")

    types = dict(BOUNDARY_TYPE_BY_PREFIX)
    types.update(params.get("boundaries", {}).get("types") or {})   # GUI / config overrides (hullres.boundaries)
    types.update(bnd.resolve_types(cfg))

    def wanted_type(label: str) -> Optional[str]:
        return bnd.type_for_label(label, types)   # longest matching prefix wins (midplane_finer before midplane)

    new_labels, new_types, old_types = [], [], []
    for lab, old in current.items():
        typ = wanted_type(lab)
        if typ:
            new_labels.append(lab)
            new_types.append(typ)
            old_types.append(old)
    if new_labels:
        args = {"SelectionType": "label", "BoundaryLabelList": new_labels, "BoundaryLabelTypeList": new_types}
        if all(old_types):
            args.update({"OldBoundaryLabelList": new_labels, "OldBoundaryLabelTypeList": old_types})
        ub.Arguments.set_state(args)
    _execute(ub, "Update Boundaries", log)
    log.append(f"boundaries: {dict(zip(new_labels, new_types))}")

    # ---- Update Regions -------------------------------------------------------------------
    ur = tasks["Update Regions"]
    region_names_all: List[str] = []
    try:
        rs = ur.Arguments()
        names = list(rs.get("RegionNameList", []) or [])
        region_names_all = list(names)
        if names:
            old = list(rs.get("RegionTypeList", ["fluid"] * len(names)))
            # the fluid bodies to fluid; a void (the hull's inside in a full domain) keeps its type: it is not meshed
            new = [t if (str(t).lower() in ("dead", "void", "solid") or str(n).lower().startswith("dead")) else "fluid"
                   for n, t in zip(names, old)]
            ur.Arguments.set_state({
                "RegionNameList": names,
                "RegionTypeList": new,
                "OldRegionNameList": names,
                "OldRegionTypeList": old,
            })
            log.append(f"regions: {dict(zip(names, new))}")
    except Exception:
        pass
    _execute(ur, "Update Regions", log)
    if not region_names_all:
        try:
            region_names_all = list((ur.Arguments() or {}).get("RegionNameList", []) or [])
        except Exception:
            region_names_all = []

    # ---- Add Boundary Layers (prisms around the free surface when interface exists) -------
    abl = tasks["Add Boundary Layers"]
    if interface_labels and not single_phase_sub:
        abl.Arguments.set_state({
            "AddChild": "yes",
            "BLControlName": "prism_free_surface",
            "OffsetMethodType": "uniform",
            "NumberOfLayers": int(sizes["prism_layers"]),
            "Rate": float(sizes["prism_growth"]),
            "FirstHeight": sizes["prism_first_height"] * f,
            "FaceScope": {"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
            "BlLabelList": interface_labels,
        })
        _add_child(abl, "free-surface prism layers", log)
        log.append(f"prism layers on {interface_labels}: {sizes['prism_layers']} x uniform, h1 {sizes['prism_first_height']*f:.4g} {unit}, GR {sizes['prism_growth']} (band {sizes['prism_band_thickness']*f:.4g} {unit} each side)")
    else:
        log.append("free-surface prism layers skipped (single-phase submerged domain)")

    # ---- hull boundary layers (auto smooth-transition on high-y+ full-scale hulls) --------
    hull_prisms = {"enabled": False}
    hp_cfg = mcfg.get("hull_prisms") or {}
    default_hp_method = "smooth-transition" if float(sizes.get("hull_prism_target_yplus") or 50.0) >= 150.0 else "uniform"
    hp_method = str(hp_cfg.get("offset_method") or default_hp_method).strip().lower()
    if sizes.get("hull_prisms_enabled") and (sizes.get("hull_prism_first_height") or hp_method == "smooth-transition"):
        hull_labels = [lab for lab in ship_labels if not str(lab).lower().endswith("_deck")] or list(ship_labels)
        if hp_method == "smooth-transition":
            tr_ratio = float(hp_cfg.get("transition_ratio", 0.272))
            abl.Arguments.set_state({
                "AddChild": "yes",
                "BLControlName": "prism_hull",
                "OffsetMethodType": "smooth-transition",
                "NumberOfLayers": int(sizes["hull_prism_layers"]),
                "TransitionRatio": tr_ratio,
                "Rate": float(sizes["hull_prism_growth"]),
                "FaceScope": {"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
                "BlLabelList": hull_labels,
            })
            _add_child(abl, "hull prism layers (smooth-transition)", log)
            hull_prisms = {"enabled": True, "offset_method": "smooth-transition", "labels": hull_labels,
                           "layers": int(sizes["hull_prism_layers"]), "growth": float(sizes["hull_prism_growth"]),
                           "transition_ratio": tr_ratio, "target_yplus": sizes.get("hull_prism_target_yplus")}
            log.append(f"hull prism layers on {hull_labels}: {hull_prisms['layers']} x smooth-transition (ratio {tr_ratio:g}, GR {hull_prisms['growth']})")
        else:
            cand_regs = region_names_all or [lab for lab in labels if str(lab).startswith("fluid_")]
            water_regs = [r for r in cand_regs if "water" in str(r).lower()]
            air_regs = [r for r in cand_regs if "air" in str(r).lower()]
            scoped_water_ok = False
            if water_regs and air_regs and bool(mcfg.get("hull_prisms_water_only", False)):
                try:
                    abl.Arguments.set_state({
                        "AddChild": "yes",
                        "BLControlName": "prism_hull",
                        "OffsetMethodType": "uniform",
                        "NumberOfLayers": int(sizes["hull_prism_layers"]),
                        "Rate": float(sizes["hull_prism_growth"]),
                        "FirstHeight": float(sizes["hull_prism_first_height"]) * f,
                        "FaceScope": {
                            "GrowOn": "selected-labels",
                            "RegionsType": "selected-regions",
                            "FluidRegionsList": water_regs,
                        },
                        "BlLabelList": hull_labels,
                    })
                    _add_child(abl, "hull prism layers (water region)", log)
                    scoped_water_ok = True
                except Exception as exc_wr:
                    log.append(f"water-only hull prism scope fallback to fluid-regions ({exc_wr})")
            if not scoped_water_ok:
                abl.Arguments.set_state({
                    "AddChild": "yes",
                    "BLControlName": "prism_hull",
                    "OffsetMethodType": "uniform",
                    "NumberOfLayers": int(sizes["hull_prism_layers"]),
                    "Rate": float(sizes["hull_prism_growth"]),
                    "FirstHeight": float(sizes["hull_prism_first_height"]) * f,
                    "FaceScope": {"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
                    "BlLabelList": hull_labels,
                })
                _add_child(abl, "hull prism layers", log)
            hull_prisms = {"enabled": True, "offset_method": "uniform", "labels": hull_labels, "layers": int(sizes["hull_prism_layers"]),
                           "growth": float(sizes["hull_prism_growth"]), "first_height_m": float(sizes["hull_prism_first_height"]),
                           "target_yplus": sizes.get("hull_prism_target_yplus"), "water_only": scoped_water_ok}
            log.append(f"hull prism layers on {hull_labels} ({'water region only' if scoped_water_ok else 'all fluid regions'}): "
                       f"{hull_prisms['layers']} x uniform, h1 {hull_prisms['first_height_m']*f:.4g} {unit}, "
                       f"GR {hull_prisms['growth']} (target y+ {hull_prisms['target_yplus']} at the sizing speed)")

    if rotor_labels:
        r_h1 = float(mrf_zones_meta[0]["prism_first_height_m"]) if mrf_zones_meta else max(0.0015 * d_prop_ref, 4.0e-5)
        r_nl = int(mrf_zones_meta[0].get("prism_layers", 5)) if mrf_zones_meta else 5
        r_gr = float(mrf_zones_meta[0].get("prism_growth", 1.20)) if mrf_zones_meta else 1.20
        abl.Arguments.set_state({
            "AddChild": "yes",
            "BLControlName": "prism_rotor",
            "OffsetMethodType": "uniform",
            "NumberOfLayers": r_nl,
            "Rate": r_gr,
            "FirstHeight": r_h1 * f,
            "FaceScope": {"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
            "BlLabelList": rotor_labels,
        })
        _add_child(abl, "3D MRF rotor prism layers", log)
        log.append(f"3D MRF rotor prism layers on {rotor_labels}: {r_nl} x uniform, h1 {r_h1 * f:.4g} {unit}, GR {r_gr}")

    # ---- Generate the Volume Mesh ---------------------------------------------------------
    gvm = tasks["Generate the Volume Mesh"]
    gvm.Arguments.set_state({
        "Solver": "Fluent",
        "VolumeFill": mcfg.get("volume_fill", "poly-hexcore"),
        "SizingMethod": "Global",
        "VolumeFillControls": {
            "HexMinCellLength": eff_min_size_m * f,
            "HexMaxCellLength": sizes["max_size"] * f,
            "PeelLayers": int(mcfg.get("peel_layers", 1)),
        },
        "ParallelMeshing": bool(mcfg.get("parallel_meshing", True)),
    })
    _execute(gvm, "Generate the Volume Mesh", log)
    if bool(mcfg.get("improve_volume_mesh", True)):
        try:
            qlim = float(mcfg.get("quality_limit", 0.15))
            iqlim = min(0.95, max(0.50, 1.0 - qlim)) if qlim < 0.5 else min(0.95, qlim)
            meshing.tui.mesh.modify.auto_node_move("*", "*", iqlim, 50, 120, "yes")
            log.append(f"volume mesh improved via auto-node-move (inverse orthogonal quality <= {iqlim:g}, OQ >= {1.0 - iqlim:g})")
        except Exception as exc_ivm:
            log.append(f"auto-node-move quality improvement skipped: {exc_ivm}")

    # ---- checks and output ---------------------------------------------------------------
    stats = {}
    try:
        meshing.tui.mesh.check_mesh()
    except Exception as exc:
        log.append(f"check_mesh: {exc}")
    try:
        mu = meshing.meshing_utilities
        stats["cell_count"] = int(mu.get_cell_zone_count(cell_zone_name_pattern="*"))
        quality = mu.get_cell_quality_limits(cell_zone_name_pattern="*", measure="Orthogonal Quality")
        stats["orthogonal_quality"] = quality if isinstance(quality, (int, float, dict, list)) else str(quality)[:400]
        if isinstance(quality, (list, tuple)) and len(quality) >= 2 and isinstance(quality[1], (int, float)):
            stats["min_orthogonal_quality"] = float(quality[1])
            if len(quality) >= 4 and isinstance(quality[3], (int, float)):
                stats["mean_orthogonal_quality"] = float(quality[3])
    except Exception as exc:
        log.append(f"mesh statistics unavailable: {exc}")
    if cb_id is not None:
        try:
            meshing.transcript.unregister_callback(cb_id)
        except Exception:
            pass
    if transcript_stats:
        if "min_orthogonal_quality" in stats:
            transcript_stats.pop("min_orthogonal_quality", None)
        stats.update(transcript_stats)
        stats.setdefault("cell_count", transcript_stats.get("cell_count"))
    if stats.get("cell_count") is not None:
        log.append(f"volume mesh: {stats.get('cell_count', '?')} cells, minimum orthogonal quality {stats.get('min_orthogonal_quality', '?')}")
        oq = stats.get("min_orthogonal_quality")
        if oq is not None and oq < 0.05:
            log.append(f"WARN : minimum orthogonal quality {oq:.3f} is below 0.05 - the solver may diverge; lower the growth rate or the size on the BOIs")
    mesh_file = (out_dir / f"{cfg.get('project_name', 'hull')}_hull.msh.h5").resolve()
    replace_old_mesh(mesh_file)
    meshing.tui.file.write_mesh(mesh_file.as_posix())
    if not mesh_file.is_file() or mesh_file.stat().st_size == 0:
        raise RuntimeError(f"Fluent Meshing did not write the mesh file {mesh_file}: the stage stops, so that no later "
                           f"stage solves on another mesh")
    log.append(f"mesh written: {mesh_file}")

    manifest = {"mesh_file": str(mesh_file), "working_unit": unit, "labels": labels, "boundaries": dict(zip(new_labels, new_types)),
                "stats": stats, "cell_count": stats.get("cell_count"), "hull_prisms": hull_prisms,
                "size_factor": sizes.get("size_factor", 1.0), "symmetry": params.get("domain", {}).get("symmetry", "half"),
                "sizing_speed": (params.get("speed") or {}).get("sizing_speed"),      # the speed this mesh was sized for (a sweep: its highest)
                "log": log}
    (out_dir / "mesh_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for line in log:
        print("[meshing]", line)
    return manifest


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Fluent Meshing watertight workflow for the hull domain")
    ap.add_argument("config")
    ap.add_argument("hull_params_json")
    ap.add_argument("geometry_file", help=".scdocx / .pmdb / .dsco from the geometry stage")
    ap.add_argument("--out", default="results/mesh")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(a.hull_params_json, encoding="utf-8") as fh:
        params = json.load(fh)
    mesh_hull_domain(cfg, params, a.geometry_file, a.out)
