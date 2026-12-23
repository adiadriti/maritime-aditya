import { decodeHRBS, DecodedHRBS } from "./hrbs";
import { validationWorkspace } from "../features.json";
import {
  AutoAssignFacesSummary,
  AutoSynthesizeRequest,
  AutoSynthesizeResponse,
  DynamicsRemediationSummary,
  HelpCatalogResponse,
  ProjectInspectionInfo,
  StudioState,
  ValidationFieldError,
} from "../types";

export class ApiError extends Error {
  status: number;
  errors: ValidationFieldError[];
  payload?: any;

  constructor(message: string, status: number, errors: ValidationFieldError[] = [], payload?: any) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errors = errors;
    this.payload = payload;
  }
}

declare global {
  interface Window {
    __ADRITI_API_BASE__?: string;
    __TAURI_INTERNALS__?: any;
  }
}

export function getApiBase(): string {
  if (window.__ADRITI_API_BASE__) {
    return window.__ADRITI_API_BASE__.replace(/\/$/, "");
  }
  const params = new URLSearchParams(window.location.search);
  const qPort = params.get("apiPort");
  if (qPort) {
    return `http://127.0.0.1:${qPort}`;
  }
  if (window.location.protocol === "tauri:" || window.location.hostname === "tauri.localhost") {
    return "http://127.0.0.1:8765";
  }
  return "";
}

export function setApiBasePort(port: number): void {
  window.__ADRITI_API_BASE__ = `http://127.0.0.1:${port}`;
}

export function getWsUrl(): string {
  const base = getApiBase();
  if (base) {
    return base.replace(/^http/, "ws") + "/ws/events";
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/events`;
}

export function getFilePreviewUrl(path: string): string {
  return `${getApiBase()}/api/file_preview?path=${encodeURIComponent(path)}`;
}

export function getFileDownloadUrl(path: string): string {
  return `${getApiBase()}/api/files/download?path=${encodeURIComponent(path)}`;
}

export function getReportsZipDownloadUrl(scope: string = "all"): string {
  return `${getApiBase()}/api/reports/download_zip?scope=${encodeURIComponent(scope)}`;
}

export async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${getApiBase()}${path}`;
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    let errors: ValidationFieldError[] = [];
    let payload: any = undefined;
    try {
      const err = await res.json();
      payload = err;
      if (Array.isArray(err?.errors)) {
        errors = err.errors as ValidationFieldError[];
      } else if (err?.detail && typeof err.detail === "object" && !Array.isArray(err.detail) && Array.isArray(err.detail.errors)) {
        errors = err.detail.errors as ValidationFieldError[];
      }
      if (Array.isArray(err?.detail)) {
        detail = err.detail.map((e: any) => (e.loc?.slice(1).join(".") || "") + " " + (e.msg || "")).join(", ");
      } else if (err?.detail && typeof err.detail === "object") {
        detail = String(err.detail.detail || err.detail.message || detail);
      } else if (err?.detail) {
        detail = String(err.detail);
      }
    } catch {
      // ignore
    }
    throw new ApiError(detail, res.status, errors, payload);
  }
  return res.json() as Promise<T>;
}

async function requestHRBS<TMeta = Record<string, any>>(path: string, signal?: AbortSignal): Promise<DecodedHRBS<TMeta>> {
  const url = `${getApiBase()}${path}`;
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(`Binary mesh fetch failed (${res.status})`);
  }
  const buf = await res.arrayBuffer();
  return decodeHRBS<TMeta>(buf);
}

export const api = {
  health: () => requestJson<{ status: string; version: string }>("/api/health"),
  doctor: (refresh: boolean = false) =>
    requestJson<Record<string, any>>(refresh ? "/api/doctor?refresh=true" : "/api/doctor"),
  getHelp: () => requestJson<HelpCatalogResponse>("/api/help"),
  provision: (opts?: { offline?: boolean; upgrade_latest?: boolean; refresh_wheelhouse?: boolean }) =>
    requestJson<Record<string, any>>("/api/doctor/provision", {
      method: "POST",
      body: JSON.stringify(opts || {}),
    }),
  pickFile: (
    kind:
      | "open_hull"
      | "open_hulls_multi"
      | "open_csv"
      | "open_project"
      | "save_project"
      | "save_project_archive"
      | "save_csv"
      | "open_blade_cad"
      | "open_blade_offsets"
      | "save_blade_offsets_template"
      | "folder"
  ) =>
    requestJson<{ selected: string | null }>("/api/dialog/file", {
      method: "POST",
      body: JSON.stringify({ kind }),
    }),
  getState: () => requestJson<StudioState>("/api/state"),
  setScaleRegime: (payload: { mode: "model" | "full_scale"; design_scale_ratio?: number; cad_drawn_at?: string }) =>
    requestJson<StudioState>("/api/scale/regime", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateCommercial: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/commercial/update", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  evaluateFossen: (payload: Record<string, any>) =>
    requestJson<StudioState>("/api/fossen/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runFossenCrashStop: (payload: {
    machinery_mode?: string;
    astern_rpm_ratio?: number;
    rudder_hold_deg?: number;
    cpp_slew_time_s?: number;
    cpp_ahead_pitch_deg?: number;
    cpp_astern_pitch_deg?: number;
  }) =>
    requestJson<StudioState>("/api/fossen/crash_stop", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runFossenAutopilot: (payload: {
    mission_id?: string;
    waypoints_over_L?: Array<[number, number]>;
    current_speed_kn?: number;
    current_dir_deg?: number;
    wind_speed_kn?: number;
    wind_dir_deg?: number;
    cpp_mode?: string;
    twin_diff_rpm_pct?: number;
    rudder_jam_deg?: number;
  }) =>
    requestJson<StudioState>("/api/fossen/autopilot", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runFossenSeakeeping: (payload: {
    criteria_id?: string;
    Hs_m?: number;
    Tp_s?: number;
    active_heading_deg?: number;
    polar_target?: "vessel" | "shol";
    polar_mode?: "hull_stanag" | "shol_flight_deck" | string;
    shol_enabled?: boolean;
    bridge_x_over_L?: number;
    helideck_xyz?: number[];
    bilge_keels_enabled?: boolean;
    fin_stabilizer_enabled?: boolean;
    fin_stabilizer_factor?: number;
    seakeeping_solver_tier?: string;
  }) =>
    requestJson<StudioState>("/api/fossen/seakeeping", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateAppendages: async (patch: Record<string, any>) => {
    try {
      return await requestJson<StudioState>("/api/appendages", {
        method: "POST",
        body: JSON.stringify(patch),
      });
    } catch {
      return await requestJson<StudioState>("/api/hydro/update", {
        method: "POST",
        body: JSON.stringify({ appendages: patch }),
      });
    }
  },
  runTwoPassSpiral: (mode: "surrogate_fast" | "fluent_cfd" = "surrogate_fast") =>
    requestJson<StudioState | {started:true;job:{id:string;title:string}}>("/api/spiral/run_two_pass", {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  exportFossen: (payload: {
    format: "python" | "matlab" | "npz" | "json" | "yaml" | "bundle";
    scale_mode?: string;
    dest_path?: string;
    workspace_only?: boolean;
    open_after?: boolean;
  }) =>
    requestJson<{
      ok: boolean;
      canceled?: boolean;
      saved_path?: string;
      filename?: string;
      files?: Record<string, string>;
    }>("/api/fossen/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  createFossenManeuveringStudy: (mode: "combined" | "drift" | "rotating_arm" = "combined") =>
    requestJson<{
      ok: boolean;
      study_path: string;
      study_name: string;
      n_designs: number;
      state: StudioState;
    }>("/api/fossen/create_maneuvering_study", {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  importClientBlade: (payload: Record<string, any>) =>
    requestJson<Record<string, any>>("/api/blade/import_client", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  pinClientBaseline: (opts?: { clear?: boolean; label?: string }) =>
    requestJson<StudioState>("/api/blade/pin_baseline", {
      method: "POST",
      body: JSON.stringify(opts || {}),
    }),
  saveSampleOffsetsCsv: (dest_path?: string) =>
    requestJson<{ ok: boolean; canceled?: boolean; saved_path?: string }>("/api/blade/sample_offsets_csv", {
      method: "POST",
      body: JSON.stringify(dest_path ? { dest_path } : {}),
    }),
  getConfigYaml: () => requestJson<{ yaml: string }>("/api/config/yaml"),
  applyConfigYaml: (yaml: string, opts?: { mark_dirty?: boolean }) =>
    requestJson<StudioState>("/api/config/yaml", {
      method: "POST",
      body: JSON.stringify({ yaml, ...(opts?.mark_dirty !== undefined ? { mark_dirty: opts.mark_dirty } : {}) }),
    }),
  projectNew: () => requestJson<StudioState>("/api/project/new", { method: "POST" }),
  projectDemo: () => requestJson<StudioState>("/api/project/demo", { method: "POST" }),
  autoSynthesizeProject: (opts?: AutoSynthesizeRequest) =>
    requestJson<AutoSynthesizeResponse>("/api/project/auto_synthesize", {
      method: "POST",
      body: JSON.stringify(opts || {}),
    }),
  applyBladeUpgrade: async (apply_patch?: Record<string, any>, resynthesize: boolean = true) => {
    try {
      return await requestJson<{ ok?: boolean; state?: StudioState; [key: string]: any }>("/api/blade/apply_upgrade", {
        method: "POST",
        body: JSON.stringify({ ...(apply_patch ? { apply_patch } : {}), resynthesize }),
      });
    } catch {
      if (apply_patch) {
        await requestJson("/api/blade/synthesize", {
          method: "POST",
          body: JSON.stringify(apply_patch),
        });
      }
      return { ok: true, state: await requestJson<StudioState>("/api/state") };
    }
  },
  remediateFossen: async (opts?: { re_certify_powering?: boolean; [key: string]: any }) => {
    try {
      const res = await requestJson<{ ok?: boolean; remediation_summary?: DynamicsRemediationSummary; state?: StudioState } | StudioState>(
        "/api/fossen/auto_remediate",
        {
          method: "POST",
          body: JSON.stringify({ re_certify_powering: true, ...(opts || {}) }),
        }
      );
      if (res && typeof res === "object" && "state" in res && res.state) {
        return res.state;
      }
      return res as StudioState;
    } catch {
      return await requestJson<StudioState>("/api/fossen/evaluate", {
        method: "POST",
        body: JSON.stringify({ auto_remediate: true, ...(opts || {}) }),
      });
    }
  },
  projectInspect: (path: string) =>
    requestJson<ProjectInspectionInfo>("/api/project/inspect", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  projectOpen: (path: string, include_results: boolean = true) =>
    requestJson<StudioState>("/api/project/open", {
      method: "POST",
      body: JSON.stringify({ path, include_results }),
    }),
  projectSave: (
    path?: string,
    opts?: { include_results?: boolean; include_raw_fluent_h5?: boolean }
  ) =>
    requestJson<{ saved_path: string; format: string; include_results: boolean; file_size_bytes: number; state: StudioState }>(
      "/api/project/save",
      {
        method: "POST",
        body: JSON.stringify({
          ...(path ? { path } : {}),
          include_results: opts?.include_results ?? true,
          include_raw_fluent_h5: opts?.include_raw_fluent_h5 ?? false,
        }),
      }
    ),
  projectClearResults: () => requestJson<StudioState>("/api/project/clear_results", { method: "POST" }),
  projectClearRecent: () => requestJson<StudioState>("/api/project/clear_recent", { method: "POST" }),
  loadBenchmark: (path: string, include_results: boolean = true) =>
    requestJson<StudioState>(validationWorkspace ? "/api/project/load_benchmark" : "/api/project/load_demo", {
      method: "POST",
      body: JSON.stringify({ path, include_results }),
    }),
  applyTemplate: (id: string) =>
    requestJson<StudioState>("/api/project/template", {
      method: "POST",
      body: JSON.stringify({ id }),
    }),
  loadHull: (payload: {
    path: string;
    units_scale?: number;
    cad_units_scale?: number;
    length_axis?: string;
    up_axis?: string;
  }) =>
    requestJson<StudioState>("/api/hull/load", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  checkHull: () => requestJson<{ ok: boolean; summary: string; state: StudioState }>("/api/hull/check", { method: "POST" }),
  reloadHull: (patch: Record<string, any> = {}) =>
    requestJson<StudioState>("/api/hull/reload", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  flipHullAxis: () => requestJson<StudioState>("/api/hull/flip_axis", { method: "POST" }),
  autoAssignFacesDetailed: () =>
    requestJson<{ ok: boolean; summary: AutoAssignFacesSummary; state: StudioState }>("/api/hull/auto_faces", {
      method: "POST",
    }),
  autoAssignFaces: async (): Promise<StudioState> => {
    const res = await requestJson<any>("/api/hull/auto_faces", { method: "POST" });
    return (res && res.state ? res.state : res) as StudioState;
  },
  setFaceGroup: (face_index: number, group: string) =>
    requestJson<StudioState>("/api/hull/face_group", {
      method: "POST",
      body: JSON.stringify({ face_index, group }),
    }),
  updateBoundaries: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/boundaries/update", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  updateHydro: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/hydro/update", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  updateDomain: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/domain/update", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  updateCfdConfig: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/cfd/config", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  runSetupChecks: () => requestJson<{ ok: boolean; checks: Array<Record<string, any>> }>("/api/cfd/checks", { method: "POST" }),
  startCfdRun: (payload: { stages?: string[]; dry_run?: boolean; iterations?: number }) =>
    requestJson<Record<string, any>>("/api/cfd/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getJobs: () => requestJson<StudioState["jobs"]>("/api/jobs"),
  stopJob: (mode: string = "save", job_id?: string) =>
    requestJson<Record<string, any>>("/api/cfd/stop", {
      method: "POST",
      body: JSON.stringify(job_id ? { mode, job_id } : { mode }),
    }),
  getLiveTelemetry: () => requestJson<Record<string, any>>("/api/cfd/live_telemetry"),
  buildCfdReports: () => requestJson<Record<string, any>>("/api/cfd/reports", { method: "POST" }),
  queueAction: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/queue/action", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  populateBlade: (patch?: Record<string, any>) =>
    requestJson<StudioState>("/api/blade/populate", {
      method: "POST",
      body: JSON.stringify(patch || {}),
    }),
  synthesizeBlade: (inputs: Record<string, any>, confirmLiveMF = false) =>
    requestJson<Record<string, any>>("/api/blade/synthesize" + (confirmLiveMF ? "?confirm_live_mf=true" : ""), {
      method: "POST",
      body: JSON.stringify(inputs),
    }),
  buildBladeCfdDomain: (mode: "periodic" | "full_mrf" = "periodic") =>
    requestJson<{ ok: boolean; path: string; state: StudioState }>("/api/blade/cfd_domain", {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  previewParetoCandidate: (candidate_id: string | null, params?: Record<string, any>) =>
    requestJson<{ active_candidate_id: string; restored: boolean; state?: StudioState }>("/api/blade/pareto_preview", {
      method: "POST",
      body: JSON.stringify({ candidate_id, params }),
    }),
  getBladeNurbs: () => requestJson<Record<string, any>>("/api/blade/nurbs_curves"),
  updateBladeNurbs: (patch: Record<string, any>) =>
    requestJson<{ reset: boolean; nurbs: Record<string, any>; sdf_audit: Record<string, any>; state: StudioState }>(
      "/api/blade/nurbs_curves",
      {
        method: "POST",
        body: JSON.stringify(patch),
      }
    ),
  jitDragBladeNurbs: async (payload: Record<string, any>, signal?: AbortSignal): Promise<DecodedHRBS<Record<string, any>>> => {
    const url = `${getApiBase()}/api/blade/jit_drag`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      throw new Error(`JIT drag failed (${res.status})`);
    }
    const buf = await res.arrayBuffer();
    return decodeHRBS<Record<string, any>>(buf);
  },
  getParametricCurves: () => requestJson<Record<string, any>>("/api/blade/parametric_curves"),
  updateParametricCurves: (patch: Record<string, any>) =>
    requestJson<{
      ok: boolean;
      converged?: boolean;
      post_bem_immutable_sha256?: string;
      parametric_curves?: Record<string, any>;
      design_procedure_stages?: Array<Record<string, any>>;
      pumpjet_stator?: Record<string, any>;
      design_checks?: Record<string, any>;
      state: StudioState;
    }>("/api/blade/parametric_curves", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  optimizeParametricCurves: (payload?: {
    include_tip_rake?: boolean;
    objective_focus?: "balanced" | "min_power" | "cavitation_stealth" | string;
    n_candidates?: number;
  }) =>
    requestJson<{
      ok: boolean;
      converged?: boolean;
      hard_gates_passed?: boolean;
      engine?: string;
      post_bem_immutable_sha256?: string;
      parametric_curve_optimization?: Record<string, any>;
      parametric_curves?: Record<string, any>;
      design_procedure_stages?: Array<Record<string, any>>;
      pumpjet_stator?: Record<string, any>;
      design_checks?: Record<string, any>;
      state?: StudioState;
    }>("/api/blade/parametric_curves/optimize", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  exportBladeCad: () =>
    requestJson<{ ok: boolean; cad_info: Record<string, any>; state: StudioState }>("/api/blade/export_cad", {
      method: "POST",
    }),
  exportOpenUsdStern: (opts?: { helm_deg?: number; pitch_deg?: number; include_hull?: boolean }) =>
    requestJson<{ ok: boolean; manifest: Record<string, any>; state: StudioState }>("/api/blade/openusd_stern", {
      method: "POST",
      body: JSON.stringify(opts || {}),
    }),
  injectBladeVof: () => requestJson<StudioState>("/api/blade/inject_vof", { method: "POST" }),
  startBladeRansSignoff: (
    opts?: boolean | { use_gpu?: boolean; mrf_mode?: string; multi_j_curve?: boolean; iterations_per_J?: number }
  ) =>
    requestJson<Record<string, any>>("/api/blade/rans_signoff", {
      method: "POST",
      body: JSON.stringify(typeof opts === "boolean" ? { use_gpu: opts } : opts || {}),
    }),
  createStudy: (payload: Record<string, any>) =>
    requestJson<StudioState>("/api/studies/create", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  selectStudy: (path: string) =>
    requestJson<StudioState>("/api/studies/select", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  studiesAction: (patch: Record<string, any>) =>
    requestJson<StudioState>("/api/studies/action", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  buildStudyReport: () => requestJson<{ ok: boolean; files: Record<string, string>; state?: StudioState }>("/api/studies/report", { method: "POST" }),
  buildBladeDossier: () => requestJson<{ ok: boolean; files: Record<string, string>; state: StudioState }>("/api/blade/build_dossier", { method: "POST" }),
  buildUnifiedReport: () => requestJson<{ ok: boolean; files: Record<string, string>; state: StudioState }>("/api/reports/build_unified", { method: "POST" }),
  exportSingleReport: (payload: { source_path: string; suggested_name?: string; dest_path?: string }) =>
    requestJson<{
      ok: boolean;
      canceled?: boolean;
      saved_path?: string;
      folder?: string;
      filename?: string;
      size_bytes?: number;
    }>("/api/reports/export_single", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportReportsBundle: (payload: {
    mode: "folder" | "zip" | "workspace_hub";
    scope?: string;
    dest_path?: string;
    open_after?: boolean;
  }) =>
    requestJson<{
      ok: boolean;
      canceled?: boolean;
      exported_dir?: string;
      saved_path?: string;
      folder?: string;
      portal_html?: string | null;
      count?: number;
      size_bytes?: number;
      total_bytes?: number;
      state?: StudioState;
    }>("/api/reports/export_bundle", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  openLocalPath: (path: string) =>
    requestJson<{ opened: string }>("/api/open_path", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  fetchHullMesh: (signal?: AbortSignal) => requestHRBS("/api/mesh/hull", signal),
  fetchRotorMesh: (
    opts: {
      pitch_deg?: number;
      helm_deg?: number;
      unloaded?: boolean;
      cavity?: boolean;
      vortices?: boolean;
      nozzle?: boolean;
    },
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams({
      pitch_deg: String(opts.pitch_deg ?? 0),
      helm_deg: String(opts.helm_deg ?? 0),
      unloaded: String(Boolean(opts.unloaded)),
      cavity: String(opts.cavity !== false),
      vortices: String(opts.vortices !== false),
      nozzle: String(opts.nozzle !== false),
    });
    return requestHRBS(`/api/mesh/rotor?${q.toString()}`, signal);
  },
  fetchBaselineRotorMesh: (
    opts: {
      pitch_deg?: number;
      helm_deg?: number;
      cavity?: boolean;
      vortices?: boolean;
      nozzle?: boolean;
    } = {},
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams({
      pitch_deg: String(opts.pitch_deg ?? 0),
      helm_deg: String(opts.helm_deg ?? 0),
      cavity: String(opts.cavity !== false),
      vortices: String(opts.vortices !== false),
      nozzle: String(opts.nozzle !== false),
    });
    return requestHRBS(`/api/mesh/rotor_baseline?${q.toString()}`, signal);
  },
  fetchCfdPostMesh: (signal?: AbortSignal) => requestHRBS("/api/mesh/cfd_post", signal),
  fetchCfdFlowfieldMesh: (
    opts: {
      mode?: string;
      section_pos?: number | null;
      depth_idx?: number;
      mirror?: boolean;
      only?: "all" | "section" | "depth" | "isosurface" | "vortex" | "suction";
      vortex_criterion?: "q" | "lambda2";
      vortex_level?: number | null;
      suction_level?: number | null;
    } = {},
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams({
      mode: String(opts.mode || "auto"),
      depth_idx: String(opts.depth_idx ?? 1),
      mirror: String(opts.mirror !== false),
      only: String(opts.only || "all"),
    });
    if (opts.section_pos !== undefined && opts.section_pos !== null && Number.isFinite(opts.section_pos)) {
      q.set("section_pos", String(opts.section_pos));
    }
    if (opts.vortex_criterion) {
      q.set("vortex_criterion", opts.vortex_criterion);
    }
    if (opts.vortex_level !== undefined && opts.vortex_level !== null && Number.isFinite(opts.vortex_level)) {
      q.set("vortex_level", String(opts.vortex_level));
    }
    if (opts.suction_level !== undefined && opts.suction_level !== null && Number.isFinite(opts.suction_level)) {
      q.set("suction_level", String(opts.suction_level));
    }
    return requestHRBS(`/api/mesh/cfd_flowfield?${q.toString()}`, signal);
  },
  fetchFluentMeshPreview: (
    groups: string[] = ["hull", "centre", "water"],
    cuts?: { x?: number | null; y?: number | null; z?: number | null },
    sourceMode: "auto" | "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf" = "auto",
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams({
      groups: groups.join(","),
      source_mode: sourceMode,
    });
    if (cuts?.x !== undefined && cuts.x !== null && Number.isFinite(cuts.x)) q.set("cut_x", String(cuts.x));
    if (cuts?.y !== undefined && cuts.y !== null && Number.isFinite(cuts.y)) q.set("cut_y", String(cuts.y));
    if (cuts?.z !== undefined && cuts.z !== null && Number.isFinite(cuts.z)) q.set("cut_z", String(cuts.z));
    return requestHRBS(`/api/mesh/fluent_preview?${q.toString()}`, signal);
  },
};
