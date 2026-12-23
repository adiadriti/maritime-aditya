"""Gate P2-4 Verification Suite: Legacy Propeller Reverse-Engineering Parametric Inverse Fitter."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

from hullres.blade import client_propeller
from propforge.cad_exchange.step_ap242 import export_propforge_step_ap242
from propforge.math_kernel.jit_session import JITRadialNurbsSession, PersistentJITBladeKernel
from propforge.reverse_engineering.fitter import (
    reverse_engineer_from_3d_cad,
    reverse_engineer_from_offsets_table,
)
from propforge.schema.presets import get_preset
from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly


def _make_model_scale_cst_propeller_spec(D_m: float = 0.250):
    """Build a `D = 0.250 m` model-scale 5-blade high-skew CST marine propeller ground truth."""
    spec = get_preset("high_skew_5blade_merchant")
    data = spec.model_dump(mode="python")
    data["D_m"] = float(D_m)
    data["Z"] = 5
    data["hand"] = "right"
    data["hub"]["hub_ratio"] = 0.18
    data["foil_family"]["family"] = "cst"
    data["foil_family"]["cst_thickness_weights"] = [0.19, 0.24, 0.21, 0.15]
    data["foil_family"]["cst_camber_weights"] = [0.13, 0.20, 0.18, 0.11]
    data["foil_family"]["t_te_over_c"] = 0.009
    data["foil_family"]["t_te_min_m"] = 0.00015
    data["foil_family"]["n_chord"] = 81
    data["foil_family"]["n_radial"] = 49
    # Scale operating point to model scale so validations remain physically consistent
    data["operating_point"]["V_s_ms"] = 2.5
    data["operating_point"]["thrust_req_N"] = 95.0
    data["operating_point"]["shaft_rpm"] = 900.0
    from propforge.schema.models import PropellerSpec

    return PropellerSpec.model_validate(data)


def test_reverse_engineer_3d_stl_scan_and_step_sub_010mm_rms(tmp_path: Path) -> None:
    """Verify `< 0.10 mm` 3D surface RMS on a `D = 0.250 m` model-scale 5-blade `.stl` scan & zero-OCP `.step` CAD."""
    gt_spec = _make_model_scale_cst_propeller_spec(D_m=0.250)

    # 1. Export watertight 3D Manifold mesh as an unstructured binary `.stl` rotated by an unknown +19.3 deg clocking
    asm = build_fast_cfd_TrackA_assembly(gt_spec, include_mrf_fluid=False, compute_scalars=False)
    verts = asm.vertices_m.copy()
    ang = math.radians(19.3)
    ca, sa = math.cos(ang), math.sin(ang)
    y_rot = verts[:, 1] * ca - verts[:, 2] * sa
    z_rot = verts[:, 1] * sa + verts[:, 2] * ca
    verts[:, 1] = y_rot
    verts[:, 2] = z_rot

    stl_path = tmp_path / "legacy_model_scan_250mm.stl"
    trimesh.Trimesh(vertices=verts, faces=asm.triangles, process=False).export(str(stl_path))

    re_stl = reverse_engineer_from_3d_cad(stl_path, hand="auto")
    print(
        f"[Gate P2-4] 3D STL Reverse-Engineering (D={re_stl.detected_D_m:.4f} m, Z={re_stl.detected_Z}, "
        f"hand={re_stl.detected_hand}): RMS = {re_stl.rms_error_mm:.4f} mm, P95 = {re_stl.p95_error_mm:.4f} mm"
    )
    assert re_stl.detected_Z == 5
    assert re_stl.detected_hand == "right"
    assert abs(re_stl.detected_D_m - 0.250) < 1.5e-3
    assert re_stl.rms_error_mm < 0.10, f"Expected < 0.10 mm model-scale RMS on 3D STL scan, got {re_stl.rms_error_mm:.4f} mm"

    # Confirm reconstructed `PropellerSpec` and `RadialNURBSParameters` twins are immediately live-JIT-draggable!
    jit_pf = PersistentJITBladeKernel(re_stl.propforge_spec, n_u=49, n_v=29)
    jit_pf.warmup()
    p_vec = re_stl.propforge_spec.pack_design_vector()
    p_vec[2] += 0.025
    drag_pf = jit_pf.evaluate_drag_frame(p_vec, active_param_idx=2)
    assert drag_pf["eval_time_ms"] < 25.0
    assert np.all(np.isfinite(drag_pf["blades_positions"]))

    jit_ms = JITRadialNurbsSession(Z=re_stl.detected_Z, hand=re_stl.detected_hand, n_u=49, n_v=29)
    drag_ms = jit_ms.evaluate_interactive(re_stl.radial_nurbs_params, active_law="pitch_ctrl", active_cp_idx=2)
    assert np.all(np.isfinite(drag_ms["blades_positions_cfd"]))

    # 2. Zero-OpenCASCADE analytical `.step` import through `hullres.blade.client_propeller.build_geometry_from_3d_cad`
    step_path = tmp_path / "legacy_vendor_propeller.step"
    export_propforge_step_ap242(gt_spec, step_path, n_u=65, n_v=37)
    geom_step, meta_step = client_propeller.build_geometry_from_3d_cad(step_path, hand="right")
    print(f"[Gate P2-4] Zero-OCP STEP Reverse-Engineering RMS = {meta_step['rms_error_mm']:.4f} mm")
    assert geom_step.Z == 5
    assert abs(geom_step.D_m - 0.250) < 1.5e-3
    assert float(meta_step["rms_error_mm"]) < 0.10
    assert "propforge_reverse_engineered" in geom_step.metadata


def test_reverse_engineer_iso484_offsets_csv_and_xlsx(tmp_path: Path) -> None:
    """Verify `< 0.10 mm` parametric twin reconstruction from ITTC / ISO 484 `.csv` and `.xlsx` offset tables."""
    csv_path = client_propeller.write_sample_client_offsets_csv(
        tmp_path / "iso484_offsets_250mm.csv", D_m=0.250, Z=4
    )
    re_csv = reverse_engineer_from_offsets_table(csv_path, Z=4, D_m=0.250, hand="right")
    print(f"[Gate P2-4] ISO 484 CSV Offsets Twin RMS = {re_csv.rms_error_mm:.5f} mm")
    assert re_csv.detected_Z == 4
    assert abs(re_csv.detected_D_m - 0.250) < 1.0e-6
    assert re_csv.rms_error_mm < 0.10

    # Also test `.xlsx` Excel offset workbook import (written via pure stdlib OOXML zipfile so zero openpyxl dependency is required)
    import zipfile

    rows_data = [
        line.split(",")
        for line in csv_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    sheet_rows_xml = []
    for r_idx, row_cells in enumerate(rows_data, start=1):
        c_xml = []
        for c_idx, tok in enumerate(row_cells):
            col_ltr = chr(ord("A") + c_idx)
            s_tok = tok.strip()
            try:
                fv = float(s_tok)
                c_xml.append(f'<c r="{col_ltr}{r_idx}"><v>{fv}</v></c>')
            except ValueError:
                c_xml.append(f'<c r="{col_ltr}{r_idx}" t="inlineStr"><is><t>{s_tok}</t></is></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(c_xml)}</row>')

    xlsx_path = tmp_path / "iso484_offsets_250mm.xlsx"
    with zipfile.ZipFile(str(xlsx_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Offsets" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
            "</workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
            "</worksheet>",
        )

    re_xlsx = reverse_engineer_from_offsets_table(xlsx_path, Z=4, D_m=0.250, hand="right")
    assert re_xlsx.detected_Z == 4
    assert re_xlsx.rms_error_mm < 0.10
