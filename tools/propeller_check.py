"""Rebuild a reference domain, mesh it, or run a licensed Fluent verification.

Each stage leaves its evidence in a separate directory. The reference surfaces
use metres, the computational frame follows hullres.blade.frames.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hullres.blade.benchmark_domain import RIGS, export_domain


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def launch(args, mode):
    import ansys.fluent.core as fluent
    from hullres import ansys_compat

    ansys_compat.require_native_fluent(args.version)
    accelerator = {"gpu": True} if mode == "solver" and args.gpu else {}
    session = ansys_compat.launch_fluent_compatible(
        fluent,
        requested_version=args.version,
        mode=mode,
        precision="double",
        processor_count=1 if accelerator else args.ranks,
        ui_mode="no_gui",
        cleanup_on_exit=True,
        cwd=str(Path.cwd()),
        start_timeout=120,
        log=print,
        **accelerator,
    )
    try:
        if (
            ansys_compat.parse_version_spec(str(session.get_fluent_version())).code
            != ansys_compat.parse_version_spec(args.version).code
        ):
            raise RuntimeError("Unexpected Fluent version")
        print("Fluent", session.get_fluent_version(), mode, flush=True)
        yield session
    finally:
        session.exit()


def grid_scale(path, diameter):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as h:
        nodes = h["meshes/1/nodes/coords"]
        x0 = min(float(ds[:, 0].min()) for ds in nodes.values())
        x1 = max(float(ds[:, 0].max()) for ds in nodes.values())
    print("AXIAL EXTENTS", x0, x1, flush=True)
    for factor in (1,):
        if np.allclose([x0, x1], [-4 * diameter * factor, 8 * diameter * factor], rtol=1e-4):
            return factor
    raise ValueError("Unexpected grid scale")


def isolated_face_zones(path):
    """Return only stray one-triangle zones when all other patches form closed shells."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as h:
        faces = h["meshes/1/faces"]
        z = faces["zoneTopology"]
        names = z["name"][0].decode().split(";")
        groups = faces["nodes"]
        pieces = []
        isolated = []
        for k, zone, key in zip(sorted(groups, key=int), z["id"][:], names, strict=True):
            group = groups[k]
            if not np.all(group["nnodes"][:] == 3):
                raise ValueError("Expected triangular boundary faces")
            tri = group["nodes"][:].reshape(-1, 3)
            if len(tri) == 1 and key.startswith("blade_wall:"):
                isolated.append(int(zone))
            else:
                pieces.append(tri)
        tris = np.vstack(pieces)
        edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        if not np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2):
            raise ValueError("Surface has open or non-manifold edges")
        return isolated


def check_surface(session, checkpoint):
    ids = isolated_face_zones(checkpoint)
    if ids:
        mu = session.meshing_utilities
        print("Isolated faces", ids, flush=True)
        for zone in ids:
            selected = dict(face_zone_id_list=[zone])
            marked = mu.mark_free_faces(**selected)
            if marked != 1:
                raise ValueError(f"Expected one loose triangle in zone {zone}, marked {marked}")
            print("Removed", mu.delete_marked_faces_in_zones(**selected), flush=True)
            mu.delete_empty_face_zones(**selected)
        cleaned = checkpoint.with_name(f"checked-{time.time_ns()}.msh.h5")
        session.tui.file.write_mesh(cleaned.as_posix())
        if isolated_face_zones(cleaned):
            raise ValueError("Residual point contact after cleanup")
    return ids


def mesh(args, rig):
    source = Path("domain.stl").resolve()
    receipt = json.loads(Path("domain.json").read_text())
    if digest(source) != receipt["sha256"] or rig.code != receipt["rig"]["code"]:
        raise ValueError("Wrong reference surface")
    target = Path("grid.msh.h5").resolve()
    if target.exists():
        raise FileExistsError(target)
    D = rig.diameter
    scale = args.size
    ducted = rig.code == "ka470"
    t0 = time.perf_counter()
    transcript = []
    with launch(args, "meshing") as session:
        session.transcript.register_callback(lambda text, *a, **kw: transcript.append(str(text)))
        workflow = session.workflow
        tasks = workflow.TaskObject

        def execute(name, params=None, child=False):
            task = tasks[name]
            if params:
                task.Arguments.set_state(params)
            print(name, task.Arguments(), flush=True)
            ok = task.AddChildAndUpdate() if child else task.Execute()
            if ok is False:
                raise RuntimeError(name)

        if args.resume_surface:
            checkpoint = Path(args.resume_surface).resolve(strict=True)
            if checkpoint.parent != Path.cwd() or grid_scale(checkpoint, D) != 1:
                raise ValueError("Only local SI surface checkpoints can be resumed")
            session.tui.file.read_mesh(checkpoint.as_posix())
            tasks = workflow.TaskObject
            current = list(tasks.get_object_names())
            print("RESTORED", current, flush=True)
            if "Update Boundaries" not in current:
                stem = checkpoint.name.removesuffix(".msh.h5")
                wft = checkpoint.parent / (stem + "_workflow_files") / (stem + ".wft")
                workflow.LoadWorkflow(FilePath=str(wft))
                tasks = workflow.TaskObject
            walls = [key for key in receipt["triangles"] if key.endswith("_wall")]
            minimum = (0.0015 if ducted else 0.0025) * D * scale
            factor = 1
        else:
            workflow.InitializeWorkflow(WorkflowType="Watertight Geometry")
            tasks = workflow.TaskObject
            execute(
                "Import Geometry",
                dict(
                    FileFormat="Mesh",
                    MeshUnit="m",
                    LengthUnit="m",
                    FileName=str(source),
                    MeshFileName=str(source),
                ),
            )
            util = session.meshing_utilities
            preview = Path(f"preflight-{time.time_ns()}.msh.h5").resolve()
            session.tui.file.write_mesh(preview.as_posix())
            factor = grid_scale(preview, D)
            D *= factor
            print("MESH UNITS PER METRE", factor, flush=True)
            labels = sorted(
                {
                    lab
                    for ob in util.get_all_objects()
                    for lab in util.get_labels(object_name=ob, label_name_pattern="*")
                }
            )
            print("SURFACE LABELS", labels, flush=True)
            mapping = {
                label: next((z for z in receipt["triangles"] if z in label.lower()), None) for label in labels
            }
            if set(receipt["triangles"]) - set(mapping.values()):
                raise RuntimeError("Reference wall groups lost on import")
            walls = [lab for lab, z in mapping.items() if z and z.endswith("_wall")]
            for surface, size in [("blade_wall", 0.012), ("hub_wall", 0.018), ("nozzle_wall", 0.022)]:
                selected = [lab for lab, z in mapping.items() if z == surface]
                if selected:
                    execute(
                        "Add Local Sizing",
                        dict(
                            AddChild="yes",
                            BOIControlName="size_" + surface,
                            BOIExecution="Face Size",
                            BOIZoneorLabel="label",
                            BOIFaceLabelList=selected,
                            BOISize=size * D * scale,
                            BOIGrowthRate=1.2,
                        ),
                        True,
                    )
            minimum = (0.0015 if ducted else 0.0025) * D * scale
            # Automatic smoothing across a thin edge can open an otherwise closed
            # surface. Keep the free-node and volume checks active.
            execute(
                "Generate the Surface Mesh",
                dict(
                    SurfaceMeshPreferences={"FoldFaceLimit": 0},
                    CFDSurfaceMeshControls=dict(
                        MinSize=minimum,
                        MaxSize=0.38 * D,
                        GrowthRate=1.22,
                        SizeFunctions="Curvature & Proximity" if ducted else "Curvature",
                        CurvatureNormalAngle=14,
                        **(dict(CellsPerGap=2, ScopeProximityTo="faces-and-edges") if ducted else {}),
                    ),
                ),
            )
            dg = tasks["Describe Geometry"]
            dg.UpdateChildTasks(SetupTypeChanged=False)
            dg.Arguments.set_state(
                dict(
                    SetupType="The geometry consists of both fluid and solid regions and/or voids",
                    CappingRequired="No",
                    WallToInternal="Yes",
                    InvokeShareTopology="No",
                    Multizone="No",
                )
            )
            dg.UpdateChildTasks(SetupTypeChanged=True)
            execute("Describe Geometry")
            checkpoint = Path(f"surface-{time.time_ns()}.msh.h5").resolve()
            session.tui.file.write_mesh(checkpoint.as_posix())
        removed = check_surface(session, checkpoint)
        # STL labels can coincide with body names. Avoid renaming them.
        # Convert zone types on the solver side where names are unambiguous.
        execute("Update Boundaries")
        regions = tasks["Update Regions"].Arguments() or {}
        print("REGIONS", regions, flush=True)
        names = regions.get("RegionNameList", [])
        if names and sum("outer_slip" in n for n in names) == 1:
            tasks["Update Regions"].Arguments.set_state(
                dict(
                    OldRegionNameList=names,
                    RegionNameList=names,
                    OldRegionTypeList=regions["RegionTypeList"],
                    RegionTypeList=["fluid" if "outer_slip" in n else "dead" for n in names],
                )
            )
        execute("Update Regions")
        execute(
            "Add Boundary Layers",
            dict(
                AddChild="yes",
                BLControlName="sublayer",
                OffsetMethodType="uniform",
                NumberOfLayers=args.layers,
                Rate=1.23,
                FirstHeight=4.5e-6 * factor,
                FaceScope={"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
                BlLabelList=walls,
            ),
            True,
        )
        execute(
            "Generate the Volume Mesh",
            dict(
                Solver="Fluent",
                VolumeFill="poly-hexcore",
                SizingMethod="Global",
                VolumeFillControls=dict(
                    HexMinCellLength=0.004 * D * scale, HexMaxCellLength=0.38 * D, PeelLayers=1
                ),
                ParallelMeshing=True,
            ),
        )
        session.tui.file.write_mesh(target.as_posix())
    log = "".join(transcript)
    cell_counts = re.findall(r"([0-9,]+)\s+cells were created", log)
    quality = re.findall(r"minimum Orthogonal Quality of:\s*([0-9.eE+-]+)", log)
    if not quality:
        quality = re.findall(r"Overall Summary\s+none\s+[\d,]+\s+([0-9.eE+-]+)\s+[\d,]+", log)
    grid = dict(
        domain=receipt,
        removed_orphan_zones=removed,
        units_per_m=grid_scale(target, rig.diameter),
        sha256=digest(target),
        elapsed_s=time.perf_counter() - t0,
        scale=scale,
        layers=args.layers,
        first_layer_m=4.5e-6,
        min_size_m=minimum,
        cells=int(cell_counts[-1].replace(",", "")) if cell_counts else None,
        min_orthogonality=float(quality[-1]) if quality else None,
    )
    save(Path("grid.json"), grid)
    print("GRID", grid, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=RIGS)
    p.add_argument("action", choices=("domain", "mesh", "solve", "all", "inspect"))
    p.add_argument("directory", type=Path)
    p.add_argument("--version", default="26.1", choices=("26.1", "27.1"))
    p.add_argument("--size", default=1.0, type=float)
    p.add_argument("--layers", default=10, type=int)
    p.add_argument("--ranks", default=4, type=int)
    p.add_argument("--resume-surface")
    p.add_argument("--gpu", action="store_true")
    p.add_argument(
        "--until-steady",
        action="store_true",
        help="Allow early termination after 200 iterations with stable load histories and low residuals.",
    )
    p.add_argument(
        "--diagnostic-tet",
        action="store_true",
        help="Use the optional checked development tetrahedral mesh for a diagnostic solve only",
    )
    p.add_argument(
        "--independent",
        action="store_true",
        help="Initialize each speed independently and save its own field.",
    )
    p.add_argument(
        "--open-radial",
        action="store_true",
        help="Bollard only. Replace radial confinement with an ambient pressure opening.",
    )
    p.add_argument(
        "--continue-point",
        action="store_true",
        help="Continue only at the identical final operating point of the named restart.",
    )
    p.add_argument("--light-load-iterations",type=int,help="Independent iteration budget at P4119 J=1.100.")
    p.add_argument("--bollard-iterations", type=int, help="Separate iteration budget at J=0.")
    p.add_argument(
        "--carry-inflow",
        action="store_true",
        help="Diagnostic only. Retain the previous bulk flow at J=0 for a starting-field sensitivity check.",
    )
    p.add_argument(
        "--algebraic-transition",
        action="store_true",
        help="Cold-start SST with Fluent's algebraic transition option for model sensitivity.",
    )
    p.add_argument(
        "--transition-model",
        choices=("gamma-algebraic", "gamma-transport-eqn", "transition-sst", "none"),
        default=None,
        help="Optional explicit transition closure for isolated diagnostic trials.",
    )
    p.add_argument(
        "--inlet-viscosity-ratio",
        type=float,
        default=None,
        help="Optional inlet turbulent viscosity ratio override for isolated trials (default: 1.0).",
    )
    p.add_argument(
        "--inlet-turbulence-intensity",
        type=float,
        default=None,
        help="Optional inlet turbulent intensity fraction override for isolated trials (default: 0.01).",
    )
    p.add_argument("--iterations", default=260, type=int)
    p.add_argument("--j", nargs="+", type=float)
    p.add_argument("--label", default="verification")
    p.add_argument(
        "--restart", help="Use the named previous case and data from this grid as the initial field"
    )
    args = p.parse_args()
    rig = RIGS[args.code]
    if (args.algebraic_transition or args.transition_model) and args.restart:
        p.error("Restarts inherit the model. A change of closure requires a new solve.")
    if args.algebraic_transition and args.transition_model:
        p.error("Choose either --algebraic-transition or --transition-model, not both.")
    if args.inlet_viscosity_ratio is not None and (not math.isfinite(args.inlet_viscosity_ratio) or args.inlet_viscosity_ratio <= 0):
        p.error("Inlet turbulent viscosity ratio must be finite and positive.")
    if args.inlet_turbulence_intensity is not None and (
        not math.isfinite(args.inlet_turbulence_intensity) or not 0 < args.inlet_turbulence_intensity <= 0.5
    ):
        p.error("Inlet turbulent intensity fraction must lie in (0, 0.5].")
    if args.light_load_iterations is not None and (rig.code!="p4119" or (args.j and 1.1 not in args.j)):
        p.error("The light load budget requires P4119 at J = 1.100")
    if args.independent and (args.restart or args.carry_inflow):
        p.error("Independent points must start from a new grid solution")
    if args.open_radial and (args.code != "ka470" or args.j != [0.0]):
        p.error("Ambient radial opening applies only to Ka at zero speed")
    if args.continue_point and (not args.restart or not args.j or len(args.j) != 1 or args.carry_inflow):
        p.error("Continuation requires one matching point and a named restart")
    if args.restart and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.restart):
        p.error("Invalid restart name")
    if (
        args.iterations < 1
        or (args.light_load_iterations is not None and args.light_load_iterations < 1)
        or args.ranks < 1
        or (args.bollard_iterations is not None and args.bollard_iterations < 1)
    ):
        p.error("Iteration count and processor count must be positive")
    if args.j and (not set(args.j).issubset(rig.advance_ratios) or len(set(args.j)) != len(args.j)):
        p.error("Choose distinct reference operating points")
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label)
        or not 0.2 <= args.size <= 3
        or not 1 <= args.layers <= 30
    ):
        p.error("Invalid run label or mesh controls")
    if args.action in ("all", "domain"):
        args.directory.mkdir(parents=True, exist_ok=False)
    os.chdir(args.directory)
    if args.action == "inspect":
        from hullres.blade.benchmark_checkpoint import inspect_series

        metadata = json.loads(Path(args.label + ".json").read_text(encoding="utf-8"))
        if metadata["grid"]["domain"]["rig"]["code"] != rig.code:
            p.error("The saved run uses a different rig")
        report = inspect_series(Path(args.label))
        save(Path(args.label + ".walls"), report)
        print("CHECKPOINT", report, flush=True)
        return
    if args.action in ("all", "domain"):
        meta = export_domain(rig, Path("domain.stl"))
        save(Path("domain.json"), dict(rig=asdict(rig), **meta))
        print("DOMAIN", meta, flush=True)
    if args.action in ("all", "mesh"):
        mesh(args, rig)
    if args.action in ("all", "solve"):
        from hullres.blade.benchmark_solver import solve

        solve(args, rig, launch)


if __name__ == "__main__":
    main()
