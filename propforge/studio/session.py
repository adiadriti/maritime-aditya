"""Session-isolated state, DAG orchestrator, and background Pareto optimization runner for PropForge Studio.

Designed with zero global mutable singletons so `PropForgeStudioSession` and `create_propforge_router`
can be instantiated standalone or mounted directly inside Adriti Maritime Studio (`hullres_api/server.py`).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from propforge.dag import DAGRunReport, build_propforge_pipeline_dag
from propforge.gates_and_physics import (
    compute_patch_areas_m2,
    encode_assembly_hrbs,
    export_named_multisolid_stl,
    export_wavefront_obj,
)
from propforge.optimization import OptimizationConfig, run_multiobjective_optimization
from propforge.schema import PropellerSpec, get_preset, list_presets, sanitize_json_meta, to_hullres_dict
from propforge.topology import FastCFDAssemblyResult, export_nurbs_3dm


class PropForgeStudioSession:
    """Thread-safe parametric CAD/CSG/BEMT/Optimization session backing PropForge Studio."""

    def __init__(self, initial_preset: str = "high_skew_5blade_merchant") -> None:
        self._lock = threading.RLock()
        self._dag = build_propforge_pipeline_dag(compute_scalars=True, prefer_fidget=True)
        self._spec: PropellerSpec = self._prepare_interactive_spec(get_preset(initial_preset))
        self._last_report: Optional[DAGRunReport] = None
        self._last_hrbs: Optional[bytes] = None
        self._active_dv_index: int = 0
        self._revision: int = 0

        # Background optimization state
        self._opt_lock = threading.Lock()
        self._opt_thread: Optional[threading.Thread] = None
        self._opt_state: Dict[str, Any] = {
            "running": False,
            "algorithm": "nsga2",
            "completed_evals": 0,
            "total_evals": 0,
            "n_crashes": 0,
            "elapsed_s": 0.0,
            "all_candidates": [],
            "pareto_front": [],
            "error": None,
        }

        # Initial warm evaluation
        self.evaluate_current()

    @staticmethod
    def _prepare_interactive_spec(spec: PropellerSpec) -> PropellerSpec:
        """Balance chord/radial mesh resolution for crisp interactive 3D Class-A inspection (~150-220ms rebuild)."""
        s = spec.model_copy(deep=True)
        s.foil_family.n_chord = min(max(int(s.foil_family.n_chord), 41), 49)
        s.foil_family.n_radial = min(max(int(s.foil_family.n_radial), 27), 33)
        return s

    @property
    def spec(self) -> PropellerSpec:
        with self._lock:
            return self._spec.model_copy(deep=True)

    def evaluate_current(self) -> Dict[str, Any]:
        """Evaluate the 9-node DAG on the current `PropellerSpec` and refresh the cached `HRBS` 3D mesh bundle."""
        with self._lock:
            report = self._dag.evaluate(self._spec)
            assembly: FastCFDAssemblyResult = report.outputs["manifold_solid_assembly"]
            self._last_report = report
            self._last_hrbs = encode_assembly_hrbs(self._spec, assembly)
            self._revision += 1
            return self._build_state_payload_unlocked()

    def load_preset(self, preset_id: str) -> Dict[str, Any]:
        with self._lock:
            self._spec = self._prepare_interactive_spec(get_preset(preset_id))
            self._active_dv_index = 0
            return self.evaluate_current()

    def load_spec_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            parsed = PropellerSpec.model_validate(data)
            self._spec = self._prepare_interactive_spec(parsed)
            return self.evaluate_current()

    def update_control_point(
        self,
        *,
        law_name: str,
        cp_index: int,
        value: Optional[float] = None,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        locked: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update a single radial law control point, preserving upstream/sibling DAG node caches."""
        with self._lock:
            data = self._spec.model_dump(mode="python")
            if law_name not in data["radial_laws"]:
                raise KeyError(f"Unknown radial law '{law_name}'")
            cps = data["radial_laws"][law_name]["control_points"]
            if not (0 <= int(cp_index) < len(cps)):
                raise IndexError(f"cp_index {cp_index} out of range for '{law_name}'")
            cp = cps[int(cp_index)]

            if min_val is not None:
                cp["min_val"] = float(min_val)
            if max_val is not None:
                cp["max_val"] = float(max_val)
            if value is not None:
                fv = float(value)
                cp["min_val"] = min(float(cp["min_val"]), fv)
                cp["max_val"] = max(float(cp["max_val"]), fv)
                cp["value"] = fv
            if locked is not None:
                cp["locked"] = bool(locked)

            self._spec = PropellerSpec.model_validate(data)
            # Focus active sensitivity index on this (law_name, cp_index) if unlocked
            for dv in self._spec.get_design_variables(include_locked=False):
                if dv.law_name == law_name and dv.cp_index == int(cp_index):
                    self._active_dv_index = dv.index
                    break
            return self.evaluate_current()

    def update_operating_or_top_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update Operating Point, MRF toggle, or global rotor parameters selectively."""
        with self._lock:
            data = self._spec.model_dump(mode="python")
            for k in ("Z", "D_m", "hand", "include_mrf_domain"):
                if k in updates and updates[k] is not None:
                    data[k] = updates[k]
            if isinstance(updates.get("operating_point"), dict):
                for ok, ov in updates["operating_point"].items():
                    if ok in data["operating_point"] and ov is not None:
                        data["operating_point"][ok] = ov
            if "material_preset" in updates:
                from propforge.schema import MaterialSpec

                mp = str(updates["material_preset"]).lower()
                mat = MaterialSpec.cfrp() if "cfrp" in mp else MaterialSpec.cu3_nab()
                data["operating_point"]["material"] = mat.model_dump(mode="python")

            self._spec = self._prepare_interactive_spec(PropellerSpec.model_validate(data))
            return self.evaluate_current()

    def get_hrbs_bytes(self) -> bytes:
        with self._lock:
            if self._last_hrbs is None:
                self.evaluate_current()
            assert self._last_hrbs is not None
            return self._last_hrbs

    def get_state_payload(self) -> Dict[str, Any]:
        with self._lock:
            if self._last_report is None:
                return self.evaluate_current()
            return self._build_state_payload_unlocked()

    def _build_state_payload_unlocked(self) -> Dict[str, Any]:
        assert self._last_report is not None
        rep = self._last_report
        assembly: FastCFDAssemblyResult = rep.outputs["manifold_solid_assembly"]
        gates = rep.outputs["class_and_hydro_gates"]
        hydro = gates["hydro"]
        rules = gates["class_rules"]
        wt = assembly.watertight_report
        dvs = self._spec.get_design_variables(include_locked=False)
        all_dvs = self._spec.get_design_variables(include_locked=True)

        kpis = {
            "K_T": round(float(hydro["K_T_design"]), 4),
            "ten_K_Q": round(float(hydro["ten_K_Q_design"]), 4),
            "eta_0": round(float(hydro["eta_0_design"]), 4),
            "thrust_kN": round(float(hydro["thrust_kN"]), 2),
            "torque_kNm": round(float(hydro["torque_kNm"]), 2),
            "cavitation_margin_pct": round(float(hydro["cavitation_margin_pct"]), 2),
            "dnv_abs_root_margin_pct": round(float(rules["station_025R"]["margin_governing_pct"]), 2),
            "dnv_abs_min_margin_pct": round(float(rules["min_governing_margin_pct"]), 2),
            "dnv_abs_passed": bool(rules["passed"]),
            "blade_mass_kg": round(float(rules["mass_single_blade_kg"]), 2),
            "rotor_mass_kg": round(float(rules["mass_rotor_total_kg"]), 2),
            "polar_inertia_Ixx_kgm2": round(float(rules["polar_inertia_Ixx_total_kgm2"]), 2),
            "watertight_2manifold": bool(wt["is_watertight_2manifold"]),
            "open_boundary_edges": int(wt["open_boundary_edges"]),
            "euler_characteristic": int(wt["euler_characteristic"]),
            "n_triangles": int(wt["n_triangles"]),
            "volume_m3": round(float(wt["volume_m3"]), 5),
            "c2_fairness": round(float(rep.outputs["radial_laws"]["fairness_total"]), 4),
        }

        return sanitize_json_meta(
            {
                "revision": self._revision,
                "active_dv_index": self._active_dv_index,
                "presets": list_presets(),
                "spec": self._spec.model_dump(mode="json"),
                "dag_tree": rep.as_tree_list(),
                "dag_total_ms": rep.total_ms,
                "kpis": kpis,
                "radial_laws_plot": rep.outputs["radial_laws"],
                "foil_stack_plot": rep.outputs["hydrofoil_family"],
                "hydro_plot": hydro,
                "class_rules": rules,
                "patch_areas_m2": compute_patch_areas_m2(assembly),
                "patch_triangle_counts": assembly.patch_triangle_counts,
                "design_variables": [
                    {
                        "index": dv.index,
                        "key": dv.key,
                        "law_name": dv.law_name,
                        "cp_index": dv.cp_index,
                        "value": dv.value,
                        "min_val": dv.min_val,
                        "max_val": dv.max_val,
                    }
                    for dv in dvs
                ],
                "all_control_points": [
                    {
                        "key": dv.key,
                        "law_name": dv.law_name,
                        "cp_index": dv.cp_index,
                        "value": dv.value,
                        "min_val": dv.min_val,
                        "max_val": dv.max_val,
                        "locked": dv.locked,
                    }
                    for dv in all_dvs
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Exports (.3dm NURBS, Multi-Solid Named .stl, .obj, Maritime Studio dict)
    # -------------------------------------------------------------------------

    def export_3dm_to_path(self, out_path: Union[str, Path]) -> Dict[str, Any]:
        spec_copy = self.spec
        return export_nurbs_3dm(spec_copy, out_path, n_u=45, n_v=31)

    def export_stl_to_path(self, out_path: Union[str, Path]) -> Dict[str, Any]:
        with self._lock:
            if self._last_report is None:
                self.evaluate_current()
            assert self._last_report is not None
            assembly: FastCFDAssemblyResult = self._last_report.outputs["manifold_solid_assembly"]
        return export_named_multisolid_stl(assembly, out_path)

    def export_obj_to_path(self, out_path: Union[str, Path]) -> Dict[str, Any]:
        with self._lock:
            if self._last_report is None:
                self.evaluate_current()
            assert self._last_report is not None
            assembly: FastCFDAssemblyResult = self._last_report.outputs["manifold_solid_assembly"]
        return export_wavefront_obj(assembly, out_path)

    def export_hullres_dict(self) -> Dict[str, Any]:
        return to_hullres_dict(self.spec)

    # -------------------------------------------------------------------------
    # Non-Blocking Background Pareto Optimization
    # -------------------------------------------------------------------------

    def start_background_optimization(
        self,
        *,
        algorithm: str = "nsga2",
        n_evaluations: int = 12,
        pop_size: int = 6,
    ) -> Dict[str, Any]:
        with self._opt_lock:
            if self._opt_state["running"]:
                return dict(self._opt_state)
            base_spec = self.spec
            algo_clean = "nsga3" if str(algorithm).lower() == "nsga3" else "nsga2"
            n_ev = max(int(n_evaluations), 4)
            p_sz = min(max(int(pop_size), 4), n_ev)
            self._opt_state = {
                "running": True,
                "algorithm": algo_clean,
                "completed_evals": 0,
                "total_evals": n_ev,
                "n_crashes": 0,
                "elapsed_s": 0.0,
                "all_candidates": [],
                "pareto_front": [],
                "error": None,
            }

        t_start = time.perf_counter()

        def _worker() -> None:
            try:
                cfg = OptimizationConfig(
                    algorithm=algo_clean,  # type: ignore[arg-type]
                    n_evaluations=n_ev,
                    pop_size=p_sz,
                    verify_3d_manifold=True,
                    opt_n_chord=33,
                    opt_n_radial=21,
                )

                def _progress(msg: Dict[str, Any]) -> None:
                    cand = msg["candidate"]
                    with self._opt_lock:
                        self._opt_state["completed_evals"] = int(msg["eval_id"]) + 1
                        self._opt_state["elapsed_s"] = round(time.perf_counter() - t_start, 2)
                        self._opt_state["all_candidates"].append(cand)
                        if cand.get("crashed"):
                            self._opt_state["n_crashes"] += 1

                res = run_multiobjective_optimization(base_spec, cfg, progress_callback=_progress)
                with self._opt_lock:
                    self._opt_state["running"] = False
                    self._opt_state["completed_evals"] = res.n_evaluations
                    self._opt_state["n_crashes"] = res.n_crashes
                    self._opt_state["elapsed_s"] = round(res.elapsed_s, 2)
                    self._opt_state["all_candidates"] = res.all_candidates
                    self._opt_state["pareto_front"] = res.pareto_front
            except Exception as exc:
                with self._opt_lock:
                    self._opt_state["running"] = False
                    self._opt_state["error"] = str(exc)

        th = threading.Thread(target=_worker, name="propforge-pareto-worker", daemon=True)
        with self._opt_lock:
            self._opt_thread = th
        th.start()
        return self.get_optimization_status()

    def get_optimization_status(self) -> Dict[str, Any]:
        with self._opt_lock:
            # Strip heavy full `spec` dicts from list polling summaries except eval_id & metrics to keep polling <5KB
            cands_slim: List[Dict[str, Any]] = []
            for c in self._opt_state["all_candidates"]:
                cands_slim.append({k: v for k, v in c.items() if k != "spec"})
            pareto_slim: List[Dict[str, Any]] = []
            for p in self._opt_state["pareto_front"]:
                pareto_slim.append({k: v for k, v in p.items() if k != "spec"})
            return sanitize_json_meta(
                {
                    "running": self._opt_state["running"],
                    "algorithm": self._opt_state["algorithm"],
                    "completed_evals": self._opt_state["completed_evals"],
                    "total_evals": self._opt_state["total_evals"],
                    "n_crashes": self._opt_state["n_crashes"],
                    "elapsed_s": self._opt_state["elapsed_s"],
                    "n_pareto": len(pareto_slim),
                    "all_candidates": cands_slim,
                    "pareto_front": pareto_slim,
                    "error": self._opt_state["error"],
                }
            )

    def load_optimization_candidate(self, eval_id: int) -> Dict[str, Any]:
        """Load any evaluated candidate or Pareto point directly into the active 3D Studio session."""
        target_spec_dict: Optional[Dict[str, Any]] = None
        with self._opt_lock:
            for rec in self._opt_state["all_candidates"]:
                if int(rec["eval_id"]) == int(eval_id):
                    target_spec_dict = rec.get("spec")
                    break
        if target_spec_dict is None:
            raise KeyError(f"Optimization candidate eval_id={eval_id} not found")
        return self.load_spec_dict(target_spec_dict)
