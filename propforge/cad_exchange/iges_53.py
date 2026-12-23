"""Pure-Python 80-Column IGES 5.3 Analytical Rational NURBS & MSBO Solid Exporter (Entities `186/514/510/508/504/502/128/126`, SI Metres).

Invariants:
- Zero OpenCASCADE (`OCP` / `cadquery`) and zero GPL dependencies.
- Strict 80-column fixed-record IGES 5.3 format (`S`, `G`, `D`, `P`, `T` sections) with `UnitFlag = 6` (`1HM`, SI Metres).
- Emits closed watertight Type `186` Manifold Solid B-Rep Objects (`MSBO`) backed by exact Type `128` Rational B-Spline
  Surfaces and Type `126` Rational B-Spline Curves across FPP monobloc rotors, Kort nozzles, and individual CNC-machined
  CPP blade + circular bolted palm flange solids in both Hot Running and `Unloaded CNC` (cold pre-twisted) states.
- Zero polygonal Copious Data (`Type 106`) facets.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .step_ap242 import (
    STEPAP242Builder,
    build_blade_geometry_step_builder,
    build_cpp_blade_palm_step_builder,
    build_propforge_step_builder,
)


def _hollerith(s: str) -> str:
    clean = str(s).replace("\n", " ").strip()
    return f"{len(clean)}H{clean}"


def _fmt_ig(v: float) -> str:
    val = 0.0 if abs(float(v)) < 1.0e-15 else float(v)
    return f"{val:.10G}"


class IGES53Writer:
    """80-column fixed-width IGES 5.3 analytical NURBS & MSBO solid writer (`UnitFlag=6` SI Metres)."""

    def __init__(self, model_name: str = "PropForge_Marine_Propulsor") -> None:
        self.model_name = str(model_name)
        self._de_lines: List[str] = []
        self._pd_lines: List[str] = []
        self.entity_counts: Dict[int, int] = {}

    def _append_entity(
        self,
        etype: int,
        params: Sequence[str],
        label: str = "",
        *,
        form: int = 0,
        status: str = "00000000",
    ) -> int:
        de_seq = len(self._de_lines) + 1
        pd_start = len(self._pd_lines) + 1

        raw_tokens = [str(etype), *[str(t) for t in params]]
        body_lines: List[str] = []
        cur = ""
        for idx, tok in enumerate(raw_tokens):
            sep = ";" if idx == len(raw_tokens) - 1 else ","
            piece = tok + sep
            if len(cur) + len(piece) > 64:
                body_lines.append(cur)
                cur = piece
            else:
                cur += piece
        if cur:
            body_lines.append(cur)

        pd_count = len(body_lines)
        for bl in body_lines:
            seq_p = len(self._pd_lines) + 1
            self._pd_lines.append(f"{bl:<64}{de_seq:>8}P{seq_p:>7}")

        lbl8 = str(label or f"E{etype}")[:8]
        st8 = str(status)[:8].rjust(8, "0")
        de1 = (
            f"{int(etype):>8}{pd_start:>8}{0:>8}{0:>8}{0:>8}"
            f"{0:>8}{0:>8}{0:>8}{st8:>8}D{de_seq:>7}"
        )
        de2 = (
            f"{int(etype):>8}{0:>8}{0:>8}{pd_count:>8}{int(form):>8}"
            f"{'':>8}{'':>8}{lbl8:>8}{0:>8}D{de_seq + 1:>7}"
        )
        self._de_lines.append(de1)
        self._de_lines.append(de2)
        self.entity_counts[int(etype)] = self.entity_counts.get(int(etype), 0) + 1
        return de_seq

    def add_nurbs_surface_128(
        self,
        nurbs_data: Dict[str, Any],
        label: str = "NURBSRF",
        *,
        subordinate: bool = False,
    ) -> int:
        """Emit IGES Entity `128` (Rational B-Spline Surface)."""
        P = np.asarray(nurbs_data["control_points"], dtype=np.float64)
        W = np.asarray(nurbs_data.get("weights", np.ones(P.shape[:2])), dtype=np.float64)
        nu, nv, _ = P.shape
        K1 = nu - 1
        K2 = nv - 1
        M1 = int(nurbs_data["degree_u"])
        M2 = int(nurbs_data["degree_v"])
        ku = np.asarray(nurbs_data["knots_u"], dtype=np.float64).ravel()
        kv = np.asarray(nurbs_data["knots_v"], dtype=np.float64).ravel()

        is_poly = 1 if bool(np.allclose(W, 1.0, atol=1.0e-13)) else 0
        params: List[str] = [
            str(K1),
            str(K2),
            str(M1),
            str(M2),
            "0",
            "0",
            str(is_poly),
            "0",
            "0",
        ]
        params.extend(_fmt_ig(x) for x in ku)
        params.extend(_fmt_ig(x) for x in kv)
        # IGES 128 stores u-fastest ordering: (i=0..K1) inside (j=0..K2)
        for j in range(nv):
            for i in range(nu):
                params.append(_fmt_ig(W[i, j]))
        for j in range(nv):
            for i in range(nu):
                params.append(_fmt_ig(P[i, j, 0]))
                params.append(_fmt_ig(P[i, j, 1]))
                params.append(_fmt_ig(P[i, j, 2]))
        params.extend([_fmt_ig(ku[0]), _fmt_ig(ku[-1]), _fmt_ig(kv[0]), _fmt_ig(kv[-1])])
        return self._append_entity(
            128,
            params,
            label=label,
            form=0,
            status="00010000" if subordinate else "00000000",
        )

    def add_nurbs_curve_126(
        self,
        ctrl_pts: np.ndarray,
        knots: Sequence[float],
        degree: int,
        *,
        weights: Optional[np.ndarray] = None,
        label: str = "NURBCRV",
        subordinate: bool = False,
    ) -> int:
        """Emit IGES Entity `126` (Rational B-Spline Curve)."""
        pts = np.asarray(ctrl_pts, dtype=np.float64)
        n = pts.shape[0]
        K = n - 1
        M = int(degree)
        w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        kv = np.asarray(knots, dtype=np.float64).ravel()
        is_poly = 1 if bool(np.allclose(w, 1.0, atol=1.0e-13)) else 0

        params: List[str] = [str(K), str(M), "0", "0", str(is_poly), "0"]
        params.extend(_fmt_ig(x) for x in kv)
        params.extend(_fmt_ig(x) for x in w)
        for i in range(n):
            params.extend([_fmt_ig(pts[i, 0]), _fmt_ig(pts[i, 1]), _fmt_ig(pts[i, 2])])
        params.extend(["0.0", "0.0", "0.0", _fmt_ig(kv[0]), _fmt_ig(kv[-1])])
        return self._append_entity(
            126,
            params,
            label=label,
            form=0,
            status="00010000" if subordinate else "00000000",
        )

    def add_msbo_from_step_builder(self, builder: STEPAP242Builder) -> List[int]:
        """Serialize all closed solids recorded in `builder` as IGES 5.3 Type `186` MSBO solids
        (`186 -> 514 -> 510 -> 508 -> 504 -> 502` + subordinate `128` surfaces and `126` 3D curves).
        """
        if not builder.brep_solids or not builder.brep_vertices or not builder.brep_edges:
            return []

        # 1. Vertex List (Type 502, Form 1, Physically Dependent 00010000)
        v_idx_map: Dict[int, int] = {}
        params_502: List[str] = [str(len(builder.brep_vertices))]
        for idx1, (step_vid, xyz) in enumerate(builder.brep_vertices, start=1):
            v_idx_map[int(step_vid)] = idx1
            params_502.extend([_fmt_ig(xyz[0]), _fmt_ig(xyz[1]), _fmt_ig(xyz[2])])
        vlist_de = self._append_entity(502, params_502, label="VERTLIST", form=1, status="00010000")

        # 2. 3D Edge Curves (Type 126, Subordinate) + Edge List (Type 504, Form 1)
        e_idx_map: Dict[int, int] = {}
        params_504: List[str] = [str(len(builder.brep_edges))]
        for idx1, erec in enumerate(builder.brep_edges, start=1):
            e_idx_map[int(erec["edge_curve_id"])] = idx1
            crv_de = self.add_nurbs_curve_126(
                erec["control_points"],
                erec["knots"],
                int(erec["degree"]),
                weights=erec["weights"],
                label=(erec["name"] or "EDGECRV")[:8],
                subordinate=True,
            )
            sv = v_idx_map[int(erec["v_start_id"])]
            ev = v_idx_map[int(erec["v_end_id"])]
            params_504.extend([str(crv_de), str(vlist_de), str(sv), str(vlist_de), str(ev)])
        elist_de = self._append_entity(504, params_504, label="EDGELIST", form=1, status="00010001")

        # 3. Underlying NURBS Surfaces (Type 128), Loops (Type 508), Faces (Type 510), Closed Shells (Type 514), MSBO Solids (Type 186)
        surf_de_map: Dict[int, int] = {}
        msbo_des: List[int] = []
        for s_idx, sol in enumerate(builder.brep_solids):
            params_514: List[str] = [str(len(sol["face_ids"]))]
            for fid in sol["face_ids"]:
                frec = builder.brep_faces[int(fid)]
                sid = int(frec["surf_id"])
                if sid not in surf_de_map:
                    srec = builder.brep_surfaces[sid]
                    surf_de_map[sid] = self.add_nurbs_surface_128(
                        srec["nurbs"],
                        label=(srec["name"] or "NURBSRF")[:8],
                        subordinate=True,
                    )
                loop_items = frec["oriented_loop"]
                params_508: List[str] = [str(len(loop_items))]
                for ec_id, sense in loop_items:
                    e_idx = e_idx_map[int(ec_id)]
                    oflag = "1" if sense else "0"
                    params_508.extend(["0", str(elist_de), str(e_idx), oflag, "0"])
                loop_de = self._append_entity(508, params_508, label="EDGELOOP", form=1, status="00010000")

                # IGES 510: [SURF_DE, N_LOOPS=1, OUTER_LOOP_FLAG=1, LOOP1_DE]
                face_de = self._append_entity(
                    510,
                    [str(surf_de_map[sid]), "1", "1", str(loop_de)],
                    label=(frec["name"] or "BREPFACE")[:8],
                    form=1,
                    status="00010000",
                )
                # IGES 514 stores the face orientation flag relative to underlying surface normal S_u x S_v
                face_oflag = "1" if bool(frec["same_sense"]) else "0"
                params_514.extend([str(face_de), face_oflag])

            shell_de = self._append_entity(
                514,
                params_514,
                label=f"SHELL_{s_idx + 1}"[:8],
                form=1,
                status="00010000",
            )
            msbo_de = self._append_entity(
                186,
                [str(shell_de), "1", "0"],
                label=(sol["name"] or f"SOLID_{s_idx + 1}")[:8],
                form=0,
                status="00000000",
            )
            msbo_des.append(msbo_de)
        return msbo_des

    def serialize(self) -> str:
        s_lines = [
            f"{'PropForge True Analytical Untessellated IGES 5.3 MSBO Solid (SI Metres)':<72}S{1:>7}",
        ]
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d.%H%M%S")
        # 25 IGES 5.3 Global Parameters (Parameter 14: UnitFlag=6 -> Metres, Parameter 15: '1HM', Parameter 23: 11 -> IGES 5.3)
        g_params = [
            _hollerith(","),
            _hollerith(";"),
            _hollerith(self.model_name),
            _hollerith(f"{self.model_name}.igs"),
            _hollerith("Adriti Maritime Studio PropForge"),
            _hollerith("PropForge IGES 5.3"),
            "32",
            "38",
            "6",
            "308",
            "15",
            _hollerith(self.model_name),
            "1.0",
            "6",
            _hollerith("M"),
            "1",
            "0.01",
            _hollerith(ts),
            "1.0E-06",
            "1000.0",
            _hollerith("Adriti Techno Engineering"),
            _hollerith("Adriti Maritime Studio"),
            "11",
            "0",
            _hollerith(ts),
        ]
        # Pack Global tokens directly by index (never split on ',' because param 1 is '1H,' and param 2 is '1H;'!)
        g_lines: List[str] = []
        cur = ""
        for idx, tok in enumerate(g_params):
            sep = ";" if idx == len(g_params) - 1 else ","
            piece = f"{tok}{sep}"
            if len(cur) + len(piece) > 72:
                g_lines.append(f"{cur:<72}G{len(g_lines) + 1:>7}")
                cur = piece
            else:
                cur += piece
        if cur:
            g_lines.append(f"{cur:<72}G{len(g_lines) + 1:>7}")

        t_line_body = f"S{len(s_lines):>7}G{len(g_lines):>7}D{len(self._de_lines):>7}P{len(self._pd_lines):>7}"
        t_line = f"{t_line_body:<72}T{1:>7}"
        return "\n".join([*s_lines, *g_lines, *self._de_lines, *self._pd_lines, t_line, ""])


def export_propforge_iges53(
    spec: Any,
    out_path: Union[str, Path],
    *,
    n_u: int = 49,
    n_v: int = 33,
    xi_min: float = -0.06,
    convention: str = "maritime_studio",
    unloaded: bool = False,
    pretwist_result: Optional[Dict[str, Any]] = None,
    s_blade_override: Optional[np.ndarray] = None,
    monobloc_solid: bool = True,
) -> Dict[str, Any]:
    """Export a PropForge `PropellerSpec` to an untessellated IGES 5.3 closed MSBO solid (`Type 186`) in SI metres."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    step_builder, _ = build_propforge_step_builder(
        spec,
        n_u=n_u,
        n_v=n_v,
        xi_min=xi_min,
        convention=convention,
        periodic_single_blade=False,
        unloaded=unloaded,
        pretwist_result=pretwist_result,
        s_blade_override=s_blade_override,
        monobloc_solid=monobloc_solid,
    )
    writer = IGES53Writer(model_name=step_builder.product_name)
    writer.add_msbo_from_step_builder(step_builder)

    p.write_text(writer.serialize(), encoding="utf-8")
    return {
        "path": str(p),
        "format": "IGES_5.3",
        "size_bytes": p.stat().st_size,
        "type_186_manifold_solids": writer.entity_counts.get(186, 0),
        "type_514_closed_shells": writer.entity_counts.get(514, 0),
        "type_510_brep_faces": writer.entity_counts.get(510, 0),
        "type_128_nurbs_surfaces": writer.entity_counts.get(128, 0),
        "type_126_nurbs_curves": writer.entity_counts.get(126, 0),
        "polygonal_copious_106": 0,
        "unloaded": bool(unloaded or pretwist_result is not None or s_blade_override is not None),
        "pure_analytical_untessellated": True,
    }


def export_blade_geometry_iges53(
    geom: Any,
    out_path: Union[str, Path],
    *,
    nozzle_spec: Optional[Any] = None,
    monobloc_solid: bool = True,
) -> Dict[str, Any]:
    """Export an Adriti Maritime Studio `BladeGeometry` to untessellated IGES 5.3 closed MSBO solid(s) in SI metres."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    step_builder = build_blade_geometry_step_builder(
        geom,
        periodic_single_blade=False,
        nozzle_spec=nozzle_spec,
        monobloc_solid=monobloc_solid,
    )
    writer = IGES53Writer(model_name="Adriti_Marine_Propulsor")
    writer.add_msbo_from_step_builder(step_builder)

    p.write_text(writer.serialize(), encoding="utf-8")
    return {
        "path": str(p),
        "format": "IGES_5.3",
        "size_bytes": p.stat().st_size,
        "type_186_manifold_solids": writer.entity_counts.get(186, 0),
        "type_514_closed_shells": writer.entity_counts.get(514, 0),
        "type_510_brep_faces": writer.entity_counts.get(510, 0),
        "type_128_nurbs_surfaces": writer.entity_counts.get(128, 0),
        "type_126_nurbs_curves": writer.entity_counts.get(126, 0),
        "polygonal_copious_106": 0,
        "pure_analytical_untessellated": True,
    }


def export_cpp_blade_palm_iges53(
    spec_or_geom: Any,
    out_path: Union[str, Path],
    *,
    blade_idx: int = 0,
    delta_phi_deg: float = 0.0,
    x_spindle_m: float = 0.02,
    tilt_deg: float = 4.0,
    unloaded: bool = False,
    pretwist_result: Optional[Dict[str, Any]] = None,
    s_grid_override: Optional[np.ndarray] = None,
    n_u: int = 65,
    n_v: int = 33,
) -> Dict[str, Any]:
    """Export an individual CNC-machined CPP blade + circular bolted palm flange + palm-root collar fillet
    as a single closed untessellated IGES 5.3 Type `186` MSBO solid in SI metres.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    step_builder, meta = build_cpp_blade_palm_step_builder(
        spec_or_geom,
        blade_idx=blade_idx,
        delta_phi_deg=delta_phi_deg,
        x_spindle_m=x_spindle_m,
        tilt_deg=tilt_deg,
        unloaded=unloaded,
        pretwist_result=pretwist_result,
        s_grid_override=s_grid_override,
        n_u=n_u,
        n_v=n_v,
    )
    writer = IGES53Writer(model_name=step_builder.product_name)
    writer.add_msbo_from_step_builder(step_builder)
    p.write_text(writer.serialize(), encoding="utf-8")
    return {
        "path": str(p),
        "format": "IGES_5.3",
        "size_bytes": p.stat().st_size,
        "type_186_manifold_solids": writer.entity_counts.get(186, 0),
        "type_514_closed_shells": writer.entity_counts.get(514, 0),
        "type_510_brep_faces": writer.entity_counts.get(510, 0),
        "type_128_nurbs_surfaces": writer.entity_counts.get(128, 0),
        "type_126_nurbs_curves": writer.entity_counts.get(126, 0),
        "polygonal_copious_106": 0,
        "pure_analytical_untessellated": True,
        **meta,
    }
