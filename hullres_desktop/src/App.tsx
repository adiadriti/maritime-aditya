import React, { useCallback, useEffect, useRef, useState } from "react";
import { Anchor, ChevronLeft, ChevronRight, Database, FileText, Loader2, ShieldCheck } from "lucide-react";
import { ApiError, api, getWsUrl, setApiBasePort } from "./api/client";
import { bladeSearch } from "./api/bladeSearch";
import { confirmFluent } from "./components/Assurance";
import { DecodedHRBS } from "./api/hrbs";
import {
  AsyncActionState,
  AutoPilotLiveProgress,
  AutoSynthesizeRequest,
  AutoSynthesizeResponse,
  HelpCatalogResponse,
  InspectorDetailMode,
  InspectorSubjectId,
  LiveCfdTelemetry,
  ParetoCandidate,
  PendingEditEntry,
  ProjectInspectionInfo,
  ProjectMenuAction,
  ReportsSubTabId,
  SeaTrialReplayPayload,
  StudioId,
  StudioState,
  UiComplexityTier,
  ValidationFieldError,
  WorkTabId,
  WorkspaceLayoutMode,
} from "./types";
import { PathChip, ProvenanceBadge, resolveEffectiveScaleInfo, resolveStageProvenance, syncHelpEvent, syncHelpPanel } from "./components/ui/Primitives";
import { DEFAULT_SUBJECT_BY_STAGE, SUBJECT_HELP_TOPIC, SUBJECT_STAGE_MAP } from "./navigation";
import { Workbench } from "./components/Workbench";
import { TopBar } from "./components/TopBar";
import { Viewport3D } from "./components/Viewport3D";
import { BeforeAfter3DComparator } from "./components/BeforeAfter3DComparator";
import { HelpSidebar } from "./components/HelpSidebar";
import {
  AutoPilotClosedLoopModal,
  BottomStatusDrawer,
  CommandPaletteModal,
  ConfigYamlModal,
  DoctorModal,
  ProjectSaveLoadModal,
  UnsavedChangesModal,
} from "./components/BottomBarAndModals";
import { HullDomainAnalytics, HullDomainInspector } from "./components/studios/HullDomainStudio";
import { TowTankCfdAnalytics, TowTankCfdInspector } from "./components/studios/TowTankCfdStudio";
import { PropulsorAnalytics, PropulsorInspector } from "./components/studios/PropulsorStudio";
import { FossenDynamicsInspector, FossenDynamicsPanel } from "./components/studios/FossenDynamicsPanel";
import { StudiesAnalytics, StudiesInspector } from "./components/studios/StudiesStudio";
import { ReportsStudio } from "./components/studios/ReportsStudio";

const OFFLINE_CFD_STAGES = new Set(["hydro", "check", "geometry", "post", "report"]);

const SUBJECT_ALIASES: Record<string, InspectorSubjectId> = {
  propeller_plane: "propeller",
  cfd_speed_waves: "speed_waves",
  cfd_wake_sweep: "speed_waves",
  cfd_solver_mesh: "solver_physics",
  cfd_results: "resistance_results",
  prop_setup: "propulsor",
  prop_shape: "parametric_curves",
  prop_material_search: "propulsor",
  prop_analytics: "propulsor_verification",
  sp_balance: "self_propulsion",
  sp_coupled_cfd: "self_propulsion",
  dyn_maneuvering: "maneuvering_turning",
  dyn_seakeeping: "seakeeping",
  dyn_autopilot: "autopilot",
  dyn_exports: "maneuvering_turning",
  rep_dossier: "report_unified",
  rep_studies: "report_studies",
  rep_ledger: "report_studies",
};

export function normalizeSubjectId(
  raw?: string | null,
  fallbackStage?: StudioId | string
): InspectorSubjectId | null {
  if (!raw) {
    if (fallbackStage && fallbackStage in DEFAULT_SUBJECT_BY_STAGE) {
      return DEFAULT_SUBJECT_BY_STAGE[fallbackStage as StudioId] ?? null;
    }
    return null;
  }
  const mapped = SUBJECT_ALIASES[raw] || raw;
  if (mapped in SUBJECT_STAGE_MAP) {
    return mapped as InspectorSubjectId;
  }
  if (fallbackStage && fallbackStage in DEFAULT_SUBJECT_BY_STAGE) {
    return DEFAULT_SUBJECT_BY_STAGE[fallbackStage as StudioId] ?? null;
  }
  return null;
}

function stagesUseFluent(stages?: string[]): boolean {
  if (!stages || stages.length === 0) return true;
  return stages.some((s) => !OFFLINE_CFD_STAGES.has(s));
}

class ViewportErrorBoundary extends React.Component<
  { resetKey?: string; children: React.ReactNode },
  { error: Error | null; reloadSeq: number }
> {
  state: { error: Error | null; reloadSeq: number } = { error: null, reloadSeq: 0 };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidUpdate(prevProps: { resetKey?: string }) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div
          role="alert"
          className="w-full h-full min-h-[220px] flex flex-col items-center justify-center gap-3 p-6 text-center bg-[var(--bg-card)] text-[var(--text-primary)]"
        >
          <div className="text-[13.5px] font-bold">3D Viewport encountered a rendering error</div>
          <div className="text-[11.5px] text-[var(--text-secondary)] max-w-md font-mono break-words">
            {this.state.error.message || "WebGL / geometry buffer fault"}
          </div>
          <button
            type="button"
            onClick={() => this.setState((prev) => ({ error: null, reloadSeq: prev.reloadSeq + 1 }))}
            className="px-3.5 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white text-[12px] font-semibold shadow-sm"
          >
            Reload 3D Viewport
          </button>
        </div>
      );
    }
    return <React.Fragment key={this.state.reloadSeq}>{this.props.children}</React.Fragment>;
  }
}

export const App: React.FC = () => {
  const [state, setState] = useState<StudioState | null>(null);
  const [bootMessage, setBootMessage] = useState<string>("Connecting to Adriti Maritime Studio Engine…");
  const [bootFailed, setBootFailed] = useState(false);
  const [bootSteps, setBootSteps] = useState<string[]>([]);

  // Daylight Maritime Light Mode by default, with 1-click Deep Ocean Dark Studio toggle
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem("studio.theme")==="dark");
  const [uiTier, setUiTierState] = useState<UiComplexityTier>(() => {
    try {
      const saved = window.localStorage?.getItem("adriti_ui_tier");
      if (saved === "guided" || saved === "standard" || saved === "expert") return saved;
    } catch {
      // ignore
    }
    return "standard";
  });
  const setUiTier = useCallback((next: UiComplexityTier) => {
    setUiTierState(next);
    try {
      window.localStorage?.setItem("adriti_ui_tier", next);
    } catch {
      // ignore
    }
  }, []);
  const expertMode = uiTier === "expert";
  useEffect(() => {
    try {
      window.localStorage?.removeItem("adriti_wizard_open");
    } catch {
      // ignore
    }
  }, []);
  const [compare3DOpen, setCompare3DOpen] = useState<boolean>(false);
  const [seaTrialReplay, setSeaTrialReplay] = useState<SeaTrialReplayPayload | null>(null);
  const [baselineRotorScene, setBaselineRotorScene] = useState<DecodedHRBS | null>(null);
  const [loadingBaseline, setLoadingBaseline] = useState<boolean>(false);
  const [activeStudio, setActiveStudioState] = useState<StudioId>("hull");
  const [selectedSubject, setSelectedSubjectState] = useState<InspectorSubjectId | null>(null);
  const [detailMode, setDetailMode] = useState<InspectorDetailMode>("essential");
  const [workTab, setWorkTab] = useState<WorkTabId>("Design");
  const [validationErrors, setValidationErrors] = useState<ValidationFieldError[]>([]);
  const [pendingEdits, setPendingEdits] = useState<Record<string, PendingEditEntry>>({});
  const [asyncAction, setAsyncAction] = useState<AsyncActionState>({ status: "idle" });
  const [asyncStartedAt, setAsyncStartedAt] = useState<number | null>(null);
  const [undoStack, setUndoStack] = useState<
    Array<{
      label: string;
      cfgJson: string;
      bladeInputs: Record<string, any>;
      wasDirty: boolean;
      prevDraft?: number;
      prevSpeedKn?: number;
    }>
  >([]);
  const [undoEpoch, setUndoEpoch] = useState<number>(0);
  const [navSeq, setNavSeq] = useState<number>(0);
  const [dossiersSubMode, setDossiersSubMode] = useState<"dossiers" | "studies">("dossiers");
  const [reportsTab, setReportsTab] = useState<ReportsSubTabId>("unified");
  const [layoutMode, setLayoutMode] = useState<WorkspaceLayoutMode>("split");
  const [meshPreviewLoading, setMeshPreviewLoading] = useState<boolean>(false);

  const setActiveStudio = useCallback((next: StudioId) => {
    setNavSeq((s) => s + 1);
    if (next === "studies") {
      setDossiersSubMode("studies");
      setActiveStudioState("reports");
    } else {
      if (next === "reports") {
        setDossiersSubMode("dossiers");
      }
      setActiveStudioState(next);
    }
    setSelectedSubjectState((prev) => {
      if (prev && SUBJECT_STAGE_MAP[prev] === next) return prev;
      return next === "hull" ? null : DEFAULT_SUBJECT_BY_STAGE[next] || null;
    });
  }, []);

  const handleSelectSubject = useCallback(
    (subject: InspectorSubjectId | null) => {
      if (subject === null) {
        setSelectedSubjectState(null);
        return;
      }
      const norm = normalizeSubjectId(subject);
      if (!norm) {
        setSelectedSubjectState(null);
        return;
      }
      setSelectedSubjectState(norm);
      const targetStage = SUBJECT_STAGE_MAP[norm];
      if (norm === "explorer") {
        setWorkTab("Explorer");
      } else if (targetStage === "reports" || targetStage === "studies") {
        if (norm === "report_unified") setReportsTab("unified");
        else if (norm === "report_cfd") setReportsTab("cfd");
        else if (norm === "report_propulsor") setReportsTab("propulsor");
        else if (norm === "report_studies") setReportsTab("studies");
        else if (norm === "report_validation") setReportsTab("validation");
        setDossiersSubMode("dossiers");
        setActiveStudioState("reports");
        setWorkTab("Review");
      } else if (targetStage) {
        setActiveStudioState(targetStage);
      }
      const helpTopic = SUBJECT_HELP_TOPIC[norm];
      if (helpTopic) {
        syncHelpPanel(helpTopic, norm.replaceAll("_", " "));
      }
      window.dispatchEvent(new CustomEvent("studio-focus-subject", { detail: norm }));
    },
    []
  );

  const handleNavigateStage = useCallback(
    (stage: StudioId, subject?: InspectorSubjectId) => {
      if (subject) {
        handleSelectSubject(subject);
        return;
      }
      setActiveStudio(stage);
    },
    [handleSelectSubject, setActiveStudio]
  );

  const handlePendingEdit = useCallback((key: string, entry: PendingEditEntry | null) => {
    setPendingEdits((prev) => {
      if (entry === null) {
        if (!(key in prev)) return prev;
        const copy = { ...prev };
        delete copy[key];
        return copy;
      }
      return { ...prev, [key]: entry };
    });
  }, []);

  const handleStartSeaTrialReplay = useCallback((rep: SeaTrialReplayPayload) => {
    setCompare3DOpen(false);
    setSeaTrialReplay(rep);
    setLayoutMode((prev) => (prev === "quad_analytics" ? "split" : prev));
  }, []);

  useEffect(() => {
    if (activeStudio !== "dynamics" && activeStudio !== "cfd" && activeStudio !== "selfprop" && activeStudio !== "studies") {
      setSeaTrialReplay(null);
    }
  }, [activeStudio]);

  const openReportsHub = useCallback((tab?: ReportsSubTabId) => {
    setNavSeq((s) => s + 1);
    if (tab) setReportsTab(tab);
    setDossiersSubMode("dossiers");
    setActiveStudioState("reports");
  }, []);

  // Closed-Loop Stage 1 -> 6 Autonomous Designer Modal & Live WS State
  const [autoPilotOpen, setAutoPilotOpen] = useState<boolean>(false);
  const [autoPilotBusy, setAutoPilotBusy] = useState<boolean>(false);
  const [autoPilotProgress, setAutoPilotProgress] = useState<AutoPilotLiveProgress | null>(null);
  const [autoPilotResult, setAutoPilotResult] = useState<AutoSynthesizeResponse | null>(null);
  const [autoPilotError, setAutoPilotError] = useState<string | null>(null);

  const handleUpdateCommercial = useCallback(async (patch: Record<string, any>) => {
    const st = await api.updateCommercial(patch);
    setState(st);
  }, []);

  // Live waterline override while scrubbing Draft / z_wl slider
  const [liveZwlOverride, setLiveZwlOverride] = useState<number | null>(null);

  // 3D Binary Scene Buffers
  const [hullScene, setHullScene] = useState<DecodedHRBS | null>(null);
  const [rotorScene, setRotorScene] = useState<DecodedHRBS | null>(null);
  const [cfdScene, setCfdScene] = useState<DecodedHRBS | null>(null);
  const [cfdFlowfieldScene, setCfdFlowfieldScene] = useState<DecodedHRBS | null>(null);
  const [cfdFlowMode, setCfdFlowMode] = useState<"auto" | "bare" | "selfprop">("auto");
  const [cfdSectionPos, setCfdSectionPos] = useState<number | null>(null);
  const [cfdDepthIdx, setCfdDepthIdx] = useState<number>(1);
  const [cfdVortexCriterion, setCfdVortexCriterion] = useState<"q" | "lambda2">("q");
  const [cfdVortexLevel, setCfdVortexLevel] = useState<number | null>(null);
  const [cfdSuctionLevel, setCfdSuctionLevel] = useState<number | null>(null);
  const [liveTelemetry, setLiveTelemetry] = useState<LiveCfdTelemetry | null>(null);
  const [fluentMeshScene, setFluentMeshScene] = useState<DecodedHRBS | null>(null);
  const [meshPreviewOpen, setMeshPreviewOpen] = useState<boolean>(false);
  const [meshPreviewSourceMode, setMeshPreviewSourceMode] = useState<
    "auto" | "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf"
  >("pre_mesh");
  const [meshPreviewGroups, setMeshPreviewGroups] = useState<Record<string, boolean>>({
    hull: true,
    centre: true,
    water: true,
    station_x: true,
    stations_rake: false,
    boi_zones: true,
    prop_disk: false,
    outer: false,
  });
  const [meshCutOffsets, setMeshCutOffsets] = useState<{ x: number | null; y: number | null; z: number | null }>({
    x: null,
    y: null,
    z: null,
  });
  const [toast, setToast] = useState<{
    text: string;
    tone: "ok" | "warn";
    actionLabel?: string;
    onAction?: () => void;
  } | null>(null);
  const toastTimerRef = useRef<any>(null);
  const showToast = useCallback(
    (
      text: string,
      tone: "ok" | "warn" = "ok",
      action?: { label: string; onClick: () => void }
    ) => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      setToast({ text, tone, actionLabel: action?.label, onAction: action?.onClick });
      toastTimerRef.current = setTimeout(() => setToast(null), action ? 6500 : 3800);
    },
    []
  );

  // Contextual 3D Rotor & Helm Controls
  const [scalarMode, setScalarMode] = useState<string>("solid_bronze");
  const [pitchDeg, setPitchDeg] = useState<number>(0.0);
  const [helmDeg, setHelmDeg] = useState<number>(0.0);
  const [unloadedCam, setUnloadedCam] = useState<boolean>(false);

  // Blade Studio Editable Form State
  const [bladeInputs, setBladeInputs] = useState<Record<string, any>>({});
  const bladeInputsInit = useRef(false);

  // Modals & Telemetry
  const [logs, setLogs] = useState<string[]>([]);
  const [checks, setChecks] = useState<Array<Record<string, any>> | null>(null);
  const [doctorOpen, setDoctorOpen] = useState(false);
  const [doctorReport, setDoctorReport] = useState<Record<string, any> | null>(null);
  const [provisioning, setProvisioning] = useState(false);
  const [provisionLogs, setProvisionLogs] = useState<string[]>([]);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [yamlOpen, setYamlOpen] = useState(false);
  const [yamlText, setYamlText] = useState("");
  const [helpOpen, setHelpOpen] = useState(false);
  const [helpCatalog, setHelpCatalog] = useState<HelpCatalogResponse | null>(null);
  const [helpReqTopic, setHelpReqTopic] = useState<string | null>(null);
  const [helpReqCard, setHelpReqCard] = useState<string | null>(null);
  const [helpReqSeq, setHelpReqSeq] = useState<number>(0);
  const [syncedPanelTopic, setSyncedPanelTopic] = useState<string | null>("s1_hull_cad");
  const [syncedPanelLabel, setSyncedPanelLabel] = useState<string | null>("1 · Hull CAD & Orientation");
  const [helpSyncSeq, setHelpSyncSeq] = useState<number>(1);

  // Save / Load Project (With & Without Results) Modal State
  const [prjModalOpen, setPrjModalOpen] = useState(false);
  const [prjModalMode, setPrjModalMode] = useState<"save" | "load">("save");
  const [prjInspected, setPrjInspected] = useState<ProjectInspectionInfo | null>(null);
  const [prjBusy, setPrjBusy] = useState(false);
  const [prjStatus, setPrjStatus] = useState<string | null>(null);
  const [prjError, setPrjError] = useState<string | null>(null);

  // Unsaved Changes Recovery Modal State
  const [unsavedPrompt, setUnsavedPrompt] = useState<{
    actionLabel: string;
    run: () => Promise<void>;
  } | null>(null);
  const [unsavedBusy, setUnsavedBusy] = useState(false);
  const [unsavedError, setUnsavedError] = useState<string | null>(null);

  const stateRef = useRef(state);
  stateRef.current = state;
  const bladeInputsRef = useRef(bladeInputs);
  bladeInputsRef.current = bladeInputs;

  const pushUndoSnapshot = useCallback((label: string) => {
    const curState = stateRef.current;
    if (!curState?.project?.cfg) return;
    const cfgClone =
      typeof structuredClone === "function" ? structuredClone(curState.project.cfg) : curState.project.cfg;
    const cfgJson = JSON.stringify(cfgClone);
    const wasDirty = Boolean(curState.project.dirty);
    const prevDraft = curState.hydro?.draft;
    const prevSpeedKn = curState.hydro?.speed_kn;
    const curBladeInputs = { ...bladeInputsRef.current };
    setUndoStack((prev) => {
      if (prev.length > 0 && prev[0].cfgJson === cfgJson) return prev;
      return [
        { label, cfgJson, bladeInputs: curBladeInputs, wasDirty, prevDraft, prevSpeedKn },
        ...prev,
      ].slice(0, 10);
    });
  }, []);

  const runTrackedAsync = useCallback(
    async (label: string, fn: () => Promise<StudioState | void>) => {
      setAsyncAction({ status: "running", label });
      setAsyncStartedAt(Date.now());
      setValidationErrors([]);
      try {
        const res = await fn();
        if (res && typeof res === "object" && "project" in res) {
          setState(res);
        }
        setAsyncAction({ status: "done", label });
      } catch (err: any) {
        if (err instanceof ApiError && err.errors?.length) {
          setValidationErrors(err.errors);
        }
        const msg = err?.message || String(err);
        setAsyncAction({ status: "error", label, error: msg });
        showToast(msg, "warn");
        throw err;
      } finally {
        setAsyncStartedAt(null);
      }
    },
    [showToast]
  );

  // Project epoch & per-stream sequence/abort guards (prevents cross-project HRBS overwrites)
  const projectEpochRef = useRef<number>(0);
  const rotorFetchInFlight = useRef(false);
  const rotorSequence = useRef(0);
  const rotorAbortRef = useRef<AbortController | null>(null);
  const rotorQueuedArgs = useRef<{ pDeg: number; hDeg: number; unl: boolean; epoch: number } | null>(null);
  const baselineRotorSequence = useRef(0);
  const baselineRotorAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    localStorage.setItem("studio.theme",darkMode ? "dark" : "light");
  }, [darkMode]);

  const hullSequence = useRef(0);
  const hullAbortRef = useRef<AbortController | null>(null);
  const refreshHullMesh = useCallback(async () => {
    const epoch = projectEpochRef.current;
    const seq = ++hullSequence.current;
    hullAbortRef.current?.abort();
    const ctrl = new AbortController();
    hullAbortRef.current = ctrl;
    try {
      const hm = await api.fetchHullMesh(ctrl.signal);
      if (!ctrl.signal.aborted && epoch === projectEpochRef.current && seq === hullSequence.current) {
        setHullScene(hm);
      }
    } catch {
      // ignore aborted or transient
    }
  }, []);

  const refreshRotorMesh = useCallback(
    async (pDeg = pitchDeg, unl = unloadedCam, hDeg = helmDeg) => {
      rotorQueuedArgs.current = { pDeg, hDeg, unl, epoch: projectEpochRef.current };
      if (rotorFetchInFlight.current) return;
      rotorFetchInFlight.current = true;
      try {
        while (rotorQueuedArgs.current !== null) {
          const next = rotorQueuedArgs.current;
          rotorQueuedArgs.current = null;
          if (next.epoch !== projectEpochRef.current) continue;
          const seq = ++rotorSequence.current;
          const ctrl = new AbortController();
          rotorAbortRef.current = ctrl;
          try {
            const rm = await api.fetchRotorMesh(
              { pitch_deg: next.pDeg, helm_deg: next.hDeg, unloaded: next.unl },
              ctrl.signal
            );
            if (!ctrl.signal.aborted && next.epoch === projectEpochRef.current && seq === rotorSequence.current) {
              setRotorScene(rm);
            }
          } catch {
            // ignore aborted or transient
          }
        }
      } finally {
        rotorFetchInFlight.current = false;
      }
    },
    [pitchDeg, helmDeg, unloadedCam]
  );

  const refreshBaselineRotorMesh = useCallback(
    async (pDeg = pitchDeg, hDeg = helmDeg) => {
      const epoch = projectEpochRef.current;
      const seq = ++baselineRotorSequence.current;
      baselineRotorAbortRef.current?.abort();
      const ctrl = new AbortController();
      baselineRotorAbortRef.current = ctrl;
      setLoadingBaseline(true);
      try {
        const bm = await api.fetchBaselineRotorMesh({ pitch_deg: pDeg, helm_deg: hDeg }, ctrl.signal);
        if (!ctrl.signal.aborted && epoch === projectEpochRef.current && seq === baselineRotorSequence.current) {
          setBaselineRotorScene(bm);
        }
      } catch {
        // ignore aborted or transient
      } finally {
        if (seq === baselineRotorSequence.current) {
          setLoadingBaseline(false);
        }
      }
    },
    [pitchDeg, helmDeg]
  );

  const flowFetchInFlight = useRef(false);
  const flowSequence = useRef(0);
  const flowAbortRef = useRef<AbortController | null>(null);
  const flowQueuedArgs = useRef<{
    mode: "auto" | "bare" | "selfprop";
    section_pos: number | null;
    depth_idx: number;
    vortex_criterion: "q" | "lambda2";
    vortex_level: number | null;
    suction_level: number | null;
    only: "all" | "section" | "depth" | "isosurface" | "vortex" | "suction";
    epoch: number;
  } | null>(null);

  const refreshCfdFlowfield = useCallback(
    async (opts?: {
      mode?: "auto" | "bare" | "selfprop";
      section_pos?: number | null;
      depth_idx?: number;
      vortex_criterion?: "q" | "lambda2";
      vortex_level?: number | null;
      suction_level?: number | null;
      only?: "all" | "section" | "depth" | "isosurface" | "vortex" | "suction";
    }) => {
      const curEpoch = projectEpochRef.current;
      const nextReq = {
        mode: opts?.mode ?? cfdFlowMode,
        section_pos: opts?.section_pos !== undefined ? opts.section_pos : cfdSectionPos,
        depth_idx: opts?.depth_idx ?? cfdDepthIdx,
        vortex_criterion: opts?.vortex_criterion ?? cfdVortexCriterion,
        vortex_level: opts?.vortex_level !== undefined ? opts.vortex_level : cfdVortexLevel,
        suction_level: opts?.suction_level !== undefined ? opts.suction_level : cfdSuctionLevel,
        only: opts?.only ?? "all",
        epoch: curEpoch,
      };
      // If a full reload was already queued in the same epoch, don't downgrade it to a partial update
      if (
        flowQueuedArgs.current &&
        flowQueuedArgs.current.epoch === curEpoch &&
        flowQueuedArgs.current.only === "all" &&
        nextReq.only !== "all"
      ) {
        nextReq.only = "all";
      } else if (
        flowQueuedArgs.current &&
        flowQueuedArgs.current.epoch === curEpoch &&
        flowQueuedArgs.current.only !== nextReq.only &&
        (flowQueuedArgs.current.only === "vortex" || flowQueuedArgs.current.only === "suction") &&
        (nextReq.only === "vortex" || nextReq.only === "suction")
      ) {
        nextReq.only = "isosurface";
      }
      flowQueuedArgs.current = nextReq;
      if (flowFetchInFlight.current) return;
      flowFetchInFlight.current = true;
      try {
        while (flowQueuedArgs.current !== null) {
          const req = flowQueuedArgs.current;
          flowQueuedArgs.current = null;
          if (req.epoch !== projectEpochRef.current) continue;
          const seq = ++flowSequence.current;
          const ctrl = new AbortController();
          flowAbortRef.current = ctrl;
          try {
            const fm = await api.fetchCfdFlowfieldMesh(req, ctrl.signal);
            if (ctrl.signal.aborted || req.epoch !== projectEpochRef.current || seq !== flowSequence.current) {
              continue;
            }
            if (req.only === "section") {
              setCfdFlowfieldScene((prev) => {
                if (!prev) return fm;
                const nextBufs = { ...prev.buffers };
                for (const k of Object.keys(nextBufs)) {
                  if (k.startsWith("sec_")) delete nextBufs[k];
                }
                Object.assign(nextBufs, fm.buffers);
                return {
                  meta: {
                    ...prev.meta,
                    section_pos: fm.meta.section_pos,
                    section_x_cfd: fm.meta.section_x_cfd,
                    section_x_model: fm.meta.section_x_model,
                    section_label: fm.meta.section_label,
                    layers: { ...prev.meta.layers, section_plane: fm.meta.layers?.section_plane },
                  },
                  buffers: nextBufs,
                };
              });
            } else if (req.only === "depth") {
              setCfdFlowfieldScene((prev) => {
                if (!prev) return fm;
                const nextBufs = { ...prev.buffers };
                for (const k of Object.keys(nextBufs)) {
                  if (k.startsWith("dep_")) delete nextBufs[k];
                }
                Object.assign(nextBufs, fm.buffers);
                return {
                  meta: {
                    ...prev.meta,
                    depth_idx: fm.meta.depth_idx,
                    depths: fm.meta.depths || prev.meta.depths,
                    layers: { ...prev.meta.layers, depth_plane: fm.meta.layers?.depth_plane },
                  },
                  buffers: nextBufs,
                };
              });
            } else if (req.only === "vortex" || req.only === "suction" || req.only === "isosurface") {
              setCfdFlowfieldScene((prev) => {
                if (!prev) return fm;
                const nextBufs = { ...prev.buffers };
                const clearVort = req.only === "vortex" || req.only === "isosurface";
                const clearSuct = req.only === "suction" || req.only === "isosurface";
                for (const k of Object.keys(nextBufs)) {
                  if (clearVort && k.startsWith("vort_")) delete nextBufs[k];
                  if (clearSuct && k.startsWith("suct_")) delete nextBufs[k];
                }
                Object.assign(nextBufs, fm.buffers);
                return {
                  meta: {
                    ...prev.meta,
                    isosurface_ranges: fm.meta.isosurface_ranges || prev.meta.isosurface_ranges,
                    vortex_criterion: fm.meta.vortex_criterion ?? prev.meta.vortex_criterion,
                    vortex_level: fm.meta.vortex_level ?? prev.meta.vortex_level,
                    suction_level: fm.meta.suction_level ?? prev.meta.suction_level,
                    layers: {
                      ...prev.meta.layers,
                      ...(clearVort ? { vortex_isosurface: fm.meta.layers?.vortex_isosurface } : {}),
                      ...(clearSuct ? { suction_isosurface: fm.meta.layers?.suction_isosurface } : {}),
                    },
                  },
                  buffers: nextBufs,
                };
              });
            } else {
              setCfdFlowfieldScene(fm);
            }
          } catch {
            // ignore aborted or transient
          }
        }
      } finally {
        flowFetchInFlight.current = false;
      }
    },
    [cfdFlowMode, cfdSectionPos, cfdDepthIdx, cfdVortexCriterion, cfdVortexLevel, cfdSuctionLevel]
  );

  const postSequence = useRef(0);
  const postAbortRef = useRef<AbortController | null>(null);
  const refreshCfdPostMesh = useCallback(async () => {
    const epoch = projectEpochRef.current;
    const seq = ++postSequence.current;
    postAbortRef.current?.abort();
    const ctrl = new AbortController();
    postAbortRef.current = ctrl;
    try {
      const [cm, fm] = await Promise.all([
        api.fetchCfdPostMesh(ctrl.signal),
        api.fetchCfdFlowfieldMesh({ mode: "auto", depth_idx: 1, only: "all" }, ctrl.signal),
      ]);
      if (ctrl.signal.aborted || epoch !== projectEpochRef.current || seq !== postSequence.current) return;
      setCfdScene(cm);
      setCfdFlowfieldScene(fm);
      if (fm?.meta?.active_mode === "bare" || fm?.meta?.active_mode === "selfprop") {
        setCfdFlowMode(fm.meta.active_mode);
      }
      if (typeof fm?.meta?.section_pos === "number") {
        setCfdSectionPos(fm.meta.section_pos);
      }
    } catch {
      // ignore
    }
  }, []);

  // Coalesced mesh-cut slice fetcher (keeps X/Y/Z volume slice slider & pre-mesh sizing scrubbing responsive at 60fps)
  const meshFetchInFlight = useRef(false);
  const meshPreviewSequence = useRef(0);
  const meshPreviewAbortRef = useRef<AbortController | null>(null);
  const meshQueuedArgs = useRef<{
    grpMap: Record<string, boolean>;
    cuts: { x: number | null; y: number | null; z: number | null };
    srcMode: "auto" | "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf";
    epoch: number;
  } | null>(null);

  const refreshFluentMeshPreview = useCallback(
    async (grpMap = meshPreviewGroups, cuts = meshCutOffsets, srcMode = meshPreviewSourceMode) => {
      const activeGrps = Object.entries(grpMap)
        .filter(([, on]) => on)
        .map(([k]) => k);
      if (activeGrps.length === 0) {
        meshQueuedArgs.current = null;
        meshPreviewSequence.current += 1;
        meshPreviewAbortRef.current?.abort();
        setFluentMeshScene(null);
        return;
      }
      meshQueuedArgs.current = { grpMap, cuts, srcMode, epoch: projectEpochRef.current };
      if (meshFetchInFlight.current) return;
          meshFetchInFlight.current = true;
      setMeshPreviewLoading(true);
      try {
        while (meshQueuedArgs.current !== null) {
          const next = meshQueuedArgs.current;
          meshQueuedArgs.current = null;
          if (next.epoch !== projectEpochRef.current) continue;
          const nextGrps = Object.entries(next.grpMap)
            .filter(([, on]) => on)
            .map(([k]) => k);
          if (nextGrps.length === 0) {
            setFluentMeshScene(null);
            continue;
          }
          const seq = ++meshPreviewSequence.current;
          const ctrl = new AbortController();
          meshPreviewAbortRef.current = ctrl;
          try {
            const fm = await api.fetchFluentMeshPreview(nextGrps, next.cuts, next.srcMode, ctrl.signal);
            if (!ctrl.signal.aborted && next.epoch === projectEpochRef.current && seq === meshPreviewSequence.current) {
              setFluentMeshScene(fm);
            }
          } catch {
            // ignore aborted or transient
          }
        }
      } finally {
        meshFetchInFlight.current = false;
        setMeshPreviewLoading(false);
      }
    },
    [meshPreviewGroups, meshCutOffsets, meshPreviewSourceMode]
  );

  const invalidateInFlightMeshes = useCallback(() => {
    projectEpochRef.current += 1;
    hullSequence.current += 1;
    postSequence.current += 1;
    rotorSequence.current += 1;
    baselineRotorSequence.current += 1;
    flowSequence.current += 1;
    meshPreviewSequence.current += 1;
    rotorQueuedArgs.current = null;
    flowQueuedArgs.current = null;
    meshQueuedArgs.current = null;
    hullAbortRef.current?.abort();
    postAbortRef.current?.abort();
    rotorAbortRef.current?.abort();
    baselineRotorAbortRef.current?.abort();
    flowAbortRef.current?.abort();
    meshPreviewAbortRef.current?.abort();
  }, []);

  const handleTogglePreMeshPreview = useCallback(() => {
    if (!meshPreviewOpen) {
      setMeshPreviewSourceMode("pre_mesh");
      setMeshPreviewOpen(true);
    } else {
      setMeshPreviewOpen(false);
    }
  }, [meshPreviewOpen]);

  const preMeshConfigSig = JSON.stringify({
    bois: state?.scene_overlays?.bois,
    dom: state?.scene_overlays?.domain_model,
    disks: state?.scene_overlays?.propeller_disks,
    prism: state?.hydro?.prism,
    mesh: state?.project?.cfg?.mesh,
  });

  useEffect(() => {
    if (meshPreviewOpen && (state?.project?.hull_loaded || meshPreviewSourceMode === "openwater_mrf")) {
      refreshFluentMeshPreview(meshPreviewGroups, meshCutOffsets, meshPreviewSourceMode);
    }
  }, [
    meshPreviewOpen,
    meshPreviewGroups,
    meshCutOffsets,
    meshPreviewSourceMode,
    state?.project?.hull_loaded,
    state?.scene_overlays?.symmetry_is_half,
    state?.hydro?.z_wl,
    state?.mesh_details?.size_factor,
    state?.mesh_details?.quality,
    preMeshConfigSig,
    refreshFluentMeshPreview,
  ]);

  // Auto-sync 3D CFD flowfield mode ONLY when navigating across stages (never fight manual Towed Wake vs Self-Prop toggles)
  const prevStudioForFlowRef = useRef<StudioId>(activeStudio);
  useEffect(() => {
    const studioChanged = prevStudioForFlowRef.current !== activeStudio;
    prevStudioForFlowRef.current = activeStudio;
    if (!studioChanged) return;
    const availModes = cfdFlowfieldScene?.meta?.available_modes;
    if (!Array.isArray(availModes)) return;
    const curActive = cfdFlowfieldScene?.meta?.active_mode;
    if (activeStudio === "cfd" && availModes.includes("bare") && curActive !== "bare") {
      setCfdFlowMode("bare");
      refreshCfdFlowfield({ mode: "bare", only: "all" });
    } else if (activeStudio === "selfprop" && availModes.includes("selfprop") && curActive !== "selfprop") {
      setCfdFlowMode("selfprop");
      refreshCfdFlowfield({ mode: "selfprop", only: "all" });
    }
  }, [activeStudio, cfdFlowfieldScene?.meta?.available_modes, cfdFlowfieldScene?.meta?.active_mode, refreshCfdFlowfield]);

  const refreshLiveTelemetry = useCallback(async () => {
    try {
      const tel = await api.getLiveTelemetry();
      setLiveTelemetry(tel as unknown as LiveCfdTelemetry);
    } catch {
      // ignore transient
    }
  }, []);

  const refreshAll = useCallback(async () => {
    const st = await api.getState();
    setState(st);
    setLiveZwlOverride(null);
    setLogs(st.jobs.logs || []);
    if (!bladeInputsInit.current && st.blade?.inputs) {
      setBladeInputs(st.blade.inputs);
      bladeInputsInit.current = true;
    }
    await Promise.all([refreshHullMesh(), refreshLiveTelemetry()]);
    if (st.blade?.has_result) {
      await refreshRotorMesh();
    } else {
      setRotorScene(null);
      setBaselineRotorScene(null);
    }
    if (st.cfd_results?.available && !resolveStageProvenance(st,"cfd").stale) {
      setCfdVortexLevel(null);
      setCfdSuctionLevel(null);
      await refreshCfdPostMesh();
    } else {
      setCfdScene(null);
      setCfdFlowfieldScene(null);
    }
  }, [refreshHullMesh, refreshRotorMesh, refreshCfdPostMesh, refreshLiveTelemetry]);

  const live = useRef({refreshAll, refreshRotorMesh, refreshBaselineRotorMesh, refreshCfdPostMesh, compare3DOpen});
  live.current = {refreshAll, refreshRotorMesh, refreshBaselineRotorMesh, refreshCfdPostMesh, compare3DOpen};
  // First-Run Tauri Bootstrapper Listener + Sidecar Connection Loop
  useEffect(() => {
    let cancelled = false;
    let unlistenTauri: (() => void) | undefined;

    async function boot() {
      if (window.__TAURI_INTERNALS__) {
        try {
          const { invoke } = await import("@tauri-apps/api/core");
          const { listen } = await import("@tauri-apps/api/event");
          const unl = await listen<string>("bootstrap-progress", (ev) => {
            if (!cancelled && ev.payload) {
              setBootMessage(ev.payload);
              setBootSteps((prev) => [...prev.slice(-10), ev.payload]);
            }
          });
          unlistenTauri = unl;
          const port = await invoke<number>("ensure_sidecar_ready");
          if (port && port > 0) {
            setApiBasePort(port);
          }
        } catch (err: any) {
          if(cancelled) return;
          setBootFailed(true);
          setBootMessage("The desktop engine could not start.");
          setBootSteps((prev) => [...prev, `Desktop runtime note: ${err?.message || String(err)}`]);
          return;
        }
      }

      for (let attempt = 0; attempt < 180 && !cancelled; attempt++) {
        try {
          await api.health();
          if (cancelled) return;
          await live.current.refreshAll();
          refreshHelpCatalog();
          return;
        } catch (err) {
          if (attempt === 179) {setBootFailed(true);setBootMessage(String(err));return;}
          setBootMessage(
            attempt < 3
              ? "Starting Local Solver Service…"
              : "Provisioning & warming scientific Python environment (first launch may take a moment)…"
          );
          await new Promise((r) => setTimeout(r, 600));
        }
      }
    }

    boot();
    return () => {
      cancelled = true;
      if (unlistenTauri) unlistenTauri();
    };
  }, []);

  // Real-time WebSocket Telemetry Connection
  useEffect(() => {
    if (!state) return;
    let ws: WebSocket | null = null;
    let timer: any = null;
    let closed = false;

    let reconnect = false;
    let wsStateSeq = 0;
    let wsJobChain: Promise<void> = Promise.resolve();
    const connect = () => {
      if (closed) return;
      ws = new WebSocket(getWsUrl());
      ws.onopen = () => {
        if (reconnect) void live.current.refreshAll().catch(() => showToast("Reconnection failed", "warn"));
        reconnect = true;
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "log" && msg.line) {
            setLogs((prev) => [...prev.slice(-250), msg.line]);
          } else if (msg.type === "blade_progress" && msg.message) {
            setLogs((prev) => [...prev.slice(-250), `[blade] ${msg.message}`]);
          } else if (msg.type === "provision_progress" && msg.message) {
            setProvisionLogs((prev) => [...prev, msg.message]);
          } else if (msg.type === "rans_sample" && msg.sample) {
            setState((prev) =>
              prev ? { ...prev, jobs: { ...prev.jobs, rans_live: [...(prev.jobs.rans_live || []).slice(-149), msg.sample] } } : prev
            );
          } else if (msg.type === "progress" && msg.progress) {
            setState((prev) =>
              prev ? { ...prev, jobs: { ...prev.jobs, progress: msg.progress } } : prev
            );
          } else if (msg.type === "autopilot_progress") {
            setAutoPilotProgress({
              stage: Number(msg.stage || 1),
              stage_id: String(msg.stage_id || ""),
              title: String(msg.title || "Running Closed-Loop Auto-Pilot…"),
              detail: String(msg.detail || ""),
              pct: Number(msg.pct ?? 0),
              pass_num: msg.pass_num !== undefined ? Number(msg.pass_num) : undefined,
            });
            if (msg.title) {
              setLogs((prev) => [
                ...prev.slice(-250),
                `[autopilot ${msg.stage || ""}/6] ${msg.title}${msg.detail ? ` — ${msg.detail}` : ""}`,
              ]);
            }
          } else if (msg.type === "cfd_telemetry" && msg.telemetry) {
            setLiveTelemetry(msg.telemetry as LiveCfdTelemetry);
          } else if (msg.type === "stop_requested") {
            setState((prev) =>
              prev ? { ...prev, jobs: { ...prev.jobs, stop_requested: msg.mode || "save" } } : prev
            );
            setLiveTelemetry((prev) =>
              prev ? { ...prev, latest: { ...prev.latest, stop_requested: msg.mode || "save" } } : prev
            );
          } else if (msg.type === "job_started" || msg.type === "job_done") {
            const isDone = msg.type === "job_done";
            if (isDone) {
              showToast(
                msg.stopped ? "Job stopped" : msg.ok ? "Job completed" : String(msg.error || "Job failed"),
                msg.ok && !msg.stopped ? "ok" : "warn"
              );
            }
            const frameSeq = ++wsStateSeq;
            wsJobChain = wsJobChain
              .then(async () => {
                if (closed) return;
                if (!isDone && frameSeq < wsStateSeq) return;
                const epoch = projectEpochRef.current;
                const st = await api.getState();
                if (closed || epoch !== projectEpochRef.current || frameSeq < wsStateSeq) return;
                setState(st);
                if (isDone) {
                  if (st.blade?.inputs) setBladeInputs(st.blade.inputs);
                  if (st.blade?.has_result) {
                    await live.current.refreshRotorMesh();
                    if (live.current.compare3DOpen) await live.current.refreshBaselineRotorMesh();
                  }
                  if (st.cfd_results?.available) await live.current.refreshCfdPostMesh();
                }
                await refreshLiveTelemetry();
              })
              .catch(() => {
                // ignore transient ws state refresh error
              });
          }
        } catch {
          // ignore malformed ws frame
        }
      };
      ws.onclose = () => {
        if (!closed) timer = setTimeout(connect, 2000);
      };
    };
    connect();
    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      ws?.close();
    };
  }, [Boolean(state)]);

  // Fetch baseline 3D rotor ONLY when a client blade comparison is active and Before/After 3D Comparator is opened
  const hasClientComparison = Boolean(state?.commercial?.propeller_benchmark?.has_client_comparison);

  useEffect(() => {
    if (compare3DOpen && (activeStudio !== "propulsor" || !hasClientComparison)) {
      setCompare3DOpen(false);
    }
  }, [activeStudio, compare3DOpen, hasClientComparison]);

  useEffect(() => {
    if (compare3DOpen && hasClientComparison && state?.blade?.has_result) {
      refreshBaselineRotorMesh(pitchDeg, helmDeg);
    }
  }, [
    compare3DOpen,
    hasClientComparison,
    state?.blade?.has_result,
    state?.commercial?.propeller_benchmark?.their_specs,
    pitchDeg,
    helmDeg,
    refreshBaselineRotorMesh,
  ]);

  // Coalesced rotor mesh refresh when CPP pitch preview, ±35° Helm preview, or Unloaded CNC toggle changes
  useEffect(() => {
    if (state?.blade?.has_result) {
      refreshRotorMesh(pitchDeg, unloadedCam, helmDeg);
    }
  }, [pitchDeg, helmDeg, unloadedCam, state?.blade?.has_result, refreshRotorMesh]);

  const refreshHelpCatalog = useCallback(async () => {
    try {
      const cat = await api.getHelp();
      setHelpCatalog(cat);
    } catch {
      // ignore transient
    }
  }, []);

  useEffect(() => {
    if (helpOpen && !helpCatalog) {
      refreshHelpCatalog();
    }
  }, [helpOpen, Boolean(helpCatalog), refreshHelpCatalog]);

  useEffect(() => {
    const defaults: Record<StudioId, [string, string]> = {
      hull: ["s1_hull_cad", "1 · Hull, Appendages & Stability"],
      cfd: ["s2_speed_motion_waves", "2 · Towed Resistance, Squat & 3D Wake"],
      propulsor: ["s3_operating_point", "3 · Propulsor, CPP & Rudder Studio"],
      selfprop: ["s4_coupled_selfprop_spiral", "4 · Coupled Self-Propulsion & 2-Pass Spiral"],
      dynamics: ["s5_stanag_shol_twin_mmg", "5 · 6-DOF Maneuvering & STANAG / SHOL Seakeeping"],
      studies: ["s4_active_study", "6 · Parametric Studies & Run Ledger"],
      reports: ["s5_reports_hub", "6 · Master Dossiers, Studies & Run Ledger"],
    };
    const [tid, lbl] = defaults[activeStudio];
    setSyncedPanelTopic(tid);
    setSyncedPanelLabel(lbl);
    setHelpSyncSeq((s) => s + 1);
  }, [activeStudio]);

  useEffect(() => {
    const onSyncHelp = (ev: Event) => {
      const detail = (ev as CustomEvent<{ topicId?: string | null; panelLabel?: string | null }>).detail;
      setSyncedPanelTopic(detail?.topicId || null);
      if (detail?.panelLabel) setSyncedPanelLabel(detail.panelLabel);
      setHelpSyncSeq((s) => s + 1);
    };
    const onCardHelp = (ev: Event) => {
      const detail = (ev as CustomEvent<{ topicId?: string | null; cardTitle?: string | null; panelLabel?: string | null }>).detail;
      setSyncedPanelTopic(detail?.topicId || null);
      if (detail?.panelLabel || detail?.cardTitle) setSyncedPanelLabel(detail.panelLabel || detail.cardTitle || null);
      setHelpReqTopic(detail?.topicId || null);
      setHelpReqCard(detail?.cardTitle || null);
      setHelpReqSeq((s) => s + 1);
      setHelpOpen(true);
    };
    window.addEventListener("adriti-sync-help", onSyncHelp);
    window.addEventListener("adriti-open-help", onCardHelp);

    // Delegated fallback: clicking or focusing any element inside a [data-help-id] container
    // smoothly updates HelpSidebar (F1) even if no inline React handler fired first.
    const onDelegatedHelp = (ev: Event) => {
      if ((ev as any).__adritiHelpHandled) return;
      const target = ev.target as HTMLElement | null;
      if (!target || typeof target.closest !== "function") return;
      if (target.closest("[data-help-sidebar-ignore='true']")) return;
      const holder = target.closest("[data-help-id]") as HTMLElement | null;
      if (!holder) return;
      const tid = holder.getAttribute("data-help-id");
      const lbl = holder.getAttribute("data-help-label");
      if (tid) {
        syncHelpEvent(ev, tid, lbl);
      }
    };
    window.addEventListener("pointerdown", onDelegatedHelp);
    window.addEventListener("focusin", onDelegatedHelp);

    return () => {
      window.removeEventListener("adriti-sync-help", onSyncHelp);
      window.removeEventListener("adriti-open-help", onCardHelp);
      window.removeEventListener("pointerdown", onDelegatedHelp);
      window.removeEventListener("focusin", onDelegatedHelp);
    };
  }, []);

  // Global Keyboard Shortcuts: F1 Help, Escape Modals, Ctrl+1..4 Studios, Ctrl+K Command Palette, Ctrl+S Save, Ctrl+O Open
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "F1") {
        e.preventDefault();
        setHelpOpen((v) => !v);
      } else if (e.key === "Escape") {
        setCmdOpen(false);
        setYamlOpen(false);
        setDoctorOpen(false);
        setPrjModalOpen(false);
        setAutoPilotOpen(false);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        setPrjModalMode("save");
        setPrjStatus(null);
        setPrjError(null);
        setPrjModalOpen(true);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
        e.preventDefault();
        setPrjModalMode("load");
        setPrjStatus(null);
        setPrjError(null);
        setPrjModalOpen(true);
      } else if (e.ctrlKey && e.key === "1") {
        e.preventDefault();
        setActiveStudio("hull");
      } else if (e.ctrlKey && e.key === "2") {
        e.preventDefault();
        setActiveStudio("cfd");
      } else if (e.ctrlKey && e.key === "3") {
        e.preventDefault();
        setActiveStudio("propulsor");
      } else if (e.ctrlKey && e.key === "4") {
        e.preventDefault();
        setActiveStudio("selfprop");
      } else if (e.ctrlKey && e.key === "5") {
        e.preventDefault();
        setActiveStudio("dynamics");
      } else if (e.ctrlKey && e.key === "6") {
        e.preventDefault();
        setActiveStudio("reports");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const openDoctor = async () => {
    setDoctorOpen(true);
    try {
      const rep = await api.doctor();
      setDoctorReport(rep);
    } catch {
      // ignore
    }
  };

  const openYamlModal = async () => {
    try {
      const res = await api.getConfigYaml();
      setYamlText(res.yaml);
      setYamlOpen(true);
    } catch {
      // ignore
    }
  };

  const handleProvision = async (opts?: { offline?: boolean; upgrade_latest?: boolean; refresh_wheelhouse?: boolean }) => {
    setProvisioning(true);
    setProvisionLogs([
      opts?.upgrade_latest
        ? "Connecting online to PyPI to download & upgrade latest Studio, CAD & PyAnsys packages…"
        : "Starting workstation package verification (offline wheelhouse first if present)…",
    ]);
    try {
      const rep = await api.provision(opts);
      setDoctorReport(rep);
    } catch (err: any) {
      setProvisionLogs((prev) => [...prev, `Error: ${err?.message || String(err)}`]);
    } finally {
      setProvisioning(false);
    }
  };

  const pickAndInspectProject = async (knownPath?: string) => {
    setPrjError(null);
    setPrjStatus(null);
    const chosen = knownPath || (await api.pickFile("open_project")).selected;
    if (!chosen) return;
    try {
      setPrjBusy(true);
      const info = await api.projectInspect(chosen);
      setPrjInspected(info);
    } catch (err: any) {
      setPrjError(err?.message || String(err));
    } finally {
      setPrjBusy(false);
    }
  };

  const syncDerivedScenesFromState = useCallback(
    async (
      st: StudioState,
      opts?: {
        syncBladeInputs?: boolean;
        refreshHull?: boolean;
        refreshRotor?: boolean;
        refreshCfd?: boolean;
      }
    ) => {
      setState(st);
      if (opts?.syncBladeInputs !== false && st.blade?.inputs) {
        setBladeInputs((prev) => ({
          ...(prev.realistic_envelope_mode ? { realistic_envelope_mode: prev.realistic_envelope_mode } : {}),
          ...st.blade.inputs,
        }));
        bladeInputsInit.current = true;
      }
      if (opts?.refreshHull !== false) {
        if (st.project?.hull_loaded) {
          await refreshHullMesh();
        } else {
          setHullScene(null);
        }
      }
      if (opts?.refreshRotor !== false) {
        if (st.blade?.has_result) {
          await refreshRotorMesh();
          if (compare3DOpen) await refreshBaselineRotorMesh();
        } else {
          setRotorScene(null);
          setBaselineRotorScene(null);
        }
      }
      if (opts?.refreshCfd) {
        if (st.cfd_results?.available) {
          await refreshCfdPostMesh();
        } else {
          setCfdScene(null);
          setCfdFlowfieldScene(null);
        }
      }
    },
    [compare3DOpen, refreshHullMesh, refreshRotorMesh, refreshBaselineRotorMesh, refreshCfdPostMesh]
  );

  const handleChangeScaleRegime = useCallback(
    async (payload: { mode: "model" | "full_scale"; design_scale_ratio?: number; cad_drawn_at?: string }) => {
      pushUndoSnapshot(`Scale regime (${payload.mode})`);
      const st = await api.setScaleRegime(payload);
      setLiveZwlOverride(null);
      await syncDerivedScenesFromState(st, {
        syncBladeInputs: true,
        refreshHull: true,
        refreshRotor: true,
        refreshCfd: Boolean(st.cfd_results?.available),
      });
      showToast(`Switched simulation regime to ${st.commercial?.scale_regime?.mode_label || payload.mode}.`);
    },
    [pushUndoSnapshot, syncDerivedScenesFromState, showToast]
  );

  const handleUpdateAppendages = useCallback(
    async (patch: Record<string, any>) => {
      pushUndoSnapshot("Appendages");
      const st = await api.updateAppendages(patch);
      setState(st);
      if (st.blade?.inputs) {
        setBladeInputs((prev) => ({ ...prev, ...st.blade.inputs }));
      }
      if (st.project?.hull_loaded) {
        await refreshHullMesh();
      }
    },
    [pushUndoSnapshot, refreshHullMesh]
  );

  const handleUndo = useCallback(async () => {
    if (undoStack.length === 0) return;
    const [top, ...rest] = undoStack;
    const draftBeforeUndo = stateRef.current?.hydro?.draft;
    const speedBeforeUndo = stateRef.current?.hydro?.speed_kn;
    setUndoStack(rest);
    try {
      await runTrackedAsync(`Undoing ${top.label}`, async () => {
        const st = await api.applyConfigYaml(top.cfgJson, { mark_dirty: top.wasDirty });
        setPendingEdits({});
        setLiveZwlOverride(null);
        await syncDerivedScenesFromState(st, {
          syncBladeInputs: false,
          refreshHull: true,
          refreshRotor: Boolean(st.blade?.has_result),
          refreshCfd: Boolean(st.cfd_results?.available && !resolveStageProvenance(st, "cfd").stale),
        });
        setBladeInputs(top.bladeInputs);
        setUndoEpoch((e) => e + 1);
        const restoredParts: string[] = [];
        if (
          Number.isFinite(st.hydro?.draft) &&
          ((draftBeforeUndo !== undefined && Math.abs(st.hydro.draft - draftBeforeUndo) > 1e-5) ||
            (top.prevDraft !== undefined && Math.abs(st.hydro.draft - top.prevDraft) <= 1e-5 && /hydro|draft/i.test(top.label)))
        ) {
          restoredParts.push(`Draft ${st.hydro.draft.toFixed(3)} m`);
        }
        if (
          Number.isFinite(st.hydro?.speed_kn) &&
          speedBeforeUndo !== undefined &&
          Math.abs(st.hydro.speed_kn - speedBeforeUndo) > 1e-4
        ) {
          restoredParts.push(`Speed ${st.hydro.speed_kn.toFixed(2)} kn`);
        }
        const suffix = restoredParts.length > 0 ? ` · Restored ${restoredParts.join(", ")}` : "";
        showToast(`Undid: ${top.label}${suffix}`);
        return st;
      });
    } catch {
      // handled by runTrackedAsync
    }
  }, [undoStack, runTrackedAsync, syncDerivedScenesFromState, showToast]);

  const handleOpenHelpTopic = useCallback((topicId?: string | null, label?: string | null) => {
    if (topicId || label) {
      setSyncedPanelTopic(topicId || null);
      if (label) setSyncedPanelLabel(label);
      setHelpReqTopic(topicId || null);
      setHelpReqCard(label || null);
      setHelpReqSeq((s) => s + 1);
    }
    setHelpOpen(true);
  }, []);

  const applyLoadedProjectState = async (st: StudioState) => {
    invalidateInFlightMeshes();
    setCfdScene(null); setCfdFlowfieldScene(null); setHullScene(null); setRotorScene(null);
    setMeshPreviewOpen(false);setFluentMeshScene(null);
    setState(st);
    setPendingEdits({});
    setUndoStack([]);
    setValidationErrors([]);
    setLiveZwlOverride(null);
    setChecks(null);
    setSeaTrialReplay(null);
    setLogs(st.jobs.logs || []);
    if (st.blade?.inputs) {
      setBladeInputs(st.blade.inputs);
      bladeInputsInit.current = true;
    } else {
      setBladeInputs({});
    }
    if (st.project?.hull_loaded) {
      await refreshHullMesh();
    } else {
      setHullScene(null);
    }
    if (st.blade?.has_result) {
      await refreshRotorMesh();
      if (compare3DOpen) await refreshBaselineRotorMesh();
    } else {
      setRotorScene(null);
      setBaselineRotorScene(null);
    }
    if (st.cfd_results?.available) {
      await refreshCfdPostMesh();
    } else {
      setCfdScene(null);
      setCfdFlowfieldScene(null);
    }
  };

  const executeProjectActionDirect = async (act: ProjectMenuAction, recentPath?: string) => {
    if (act === "new") {
      const st = await api.projectNew();
      invalidateInFlightMeshes();
      setState(st);
      setPendingEdits({});
      setUndoStack([]);
      setValidationErrors([]);
      setBladeInputs(
        st.blade?.inputs && Object.keys(st.blade.inputs).length > 0
          ? st.blade.inputs
          : {
              kind: "fpp",
              arrangement: "single",
              n_propellers: 1,
              nozzle_profile: "none",
              Z: 0,
              engine_mode: "free_rpm",
              realistic_envelope_mode: "auto",
              lock_user_diameter: false,
            }
      );
      setHullScene(null);
      setRotorScene(null);
      setBaselineRotorScene(null);
      setCfdScene(null);
      setCfdFlowfieldScene(null);
      setFluentMeshScene(null);
      setMeshPreviewOpen(false);
      setCompare3DOpen(false);
      setSeaTrialReplay(null);
      setLiveZwlOverride(null);
      setPitchDeg(0);
      setHelmDeg(0);
      setUnloadedCam(false);
      setChecks(null);
      setAutoPilotResult(null);
      setAutoPilotProgress(null);
      setAutoPilotError(null);
      setActiveStudioState("hull");
      setSelectedSubjectState("hull_surface");
      setWorkTab("Design");
    } else if (act === "demo") {
      const st = await api.projectDemo();
      await applyLoadedProjectState(st);
      setActiveStudioState("hull");
      setSelectedSubjectState("hull_surface");
      setWorkTab("Design");
    } else if (act === "demo_transom") {
      const st = await api.loadHull({ path: "examples/transom/transom_full.step" });
      await applyLoadedProjectState(st);
      setActiveStudioState("hull");
      setSelectedSubjectState("hull_surface");
      setWorkTab("Design");
    } else if (act === "open_hull") {
      const res = await api.pickFile("open_hull");
      if (res.selected) {
        await runTrackedAsync("Importing CAD & Running Hydrostatics", async () => {
          const st = await api.loadHull({ path: res.selected! });
          await applyLoadedProjectState(st);
          setActiveStudioState("hull");
          setSelectedSubjectState("hull_surface");
          setWorkTab("Design");
          return st;
        });
      }
    } else if (act === "open_modal") {
      setPrjModalMode("load");
      setPrjStatus(null);
      setPrjError(null);
      setPrjModalOpen(true);
      await pickAndInspectProject(recentPath);
    } else if (act === "open_with_results" || act === "open_without_results") {
      const pick = await api.pickFile("open_project");
      if (pick.selected) {
        const st = await api.projectOpen(pick.selected, act === "open_with_results");
        await applyLoadedProjectState(st);
        setActiveStudioState("hull");
        setSelectedSubjectState("hull_surface");
        setWorkTab("Design");
      }
    } else if (act === "save_modal") {
      setPrjModalMode("save");
      setPrjStatus(null);
      setPrjError(null);
      setPrjModalOpen(true);
    } else if (act === "save_with_results" || act === "save_without_results") {
      const incRes = act === "save_with_results";
      const pick = await api.pickFile("save_project_archive");
      if (pick.selected) {
        const res = await api.projectSave(pick.selected, { include_results: incRes });
        setState(res.state);
        setPendingEdits({});
      }
    } else if (act === "clear_results") {
      const st = await api.projectClearResults();
      await applyLoadedProjectState(st);
    } else if (act === "clear_recent") {
      const st = await api.projectClearRecent();
      setState(st);
      showToast("Cleared recent projects list.");
    }
  };

  const isProjectDirty = Boolean(state?.project?.dirty || Object.keys(pendingEdits).length > 0);

  const confirmBeforeDestructive = useCallback(
    (actionLabel: string, run: () => Promise<void>) => {
      if (!isProjectDirty) {
        return run();
      }
      setUnsavedError(null);
      setUnsavedPrompt({ actionLabel, run });
      return Promise.resolve();
    },
    [isProjectDirty]
  );

  const handleProjectAction = async (act: ProjectMenuAction, recentPath?: string) => {
    const destructiveLabels: Partial<Record<ProjectMenuAction, string>> = {
      new: "creating a new empty project",
      open_modal: "opening another saved project",
      open_with_results: "opening another saved project",
      open_without_results: "opening another saved project",
      demo: "loading the Wigley demonstration",
      demo_transom: "loading the Transom demonstration",
      ...(state?.project?.hull_loaded ? { open_hull: "importing a new hull CAD" } : {}),
    };
    const label = destructiveLabels[act];
    if (label && isProjectDirty) {
      await confirmBeforeDestructive(label, () => executeProjectActionDirect(act, recentPath));
      return;
    }
    await executeProjectActionDirect(act, recentPath);
  };

  const loadBenchmarkSafely = async (bmPath: string, incRes = true) => {
    const execLoad = async () => {
      setPitchDeg(0);
      setCompare3DOpen(false);
      const st = await api.loadBenchmark(bmPath, incRes);
      await applyLoadedProjectState(st);
      if (/00_naval|dtmb5415/i.test(bmPath)) {
        setActiveStudio("hull");
        showToast("Loaded 142 m DTMB 5415 Naval Surface Combatant (1:1 Ship · Twin Z=5 Stealth CPP · STANAG 4154).");
      } else if (bmPath.includes("04_commercial")) {
        setActiveStudio("propulsor");
        setCompare3DOpen(true);
        showToast("Loaded 88 m Full-Scale Commercial Ship Retrofit (Client 4-Blade vs. Adriti 5-Blade + PBCF).");
      } else if (st.blade?.has_result && !st.cfd_results?.available) {
        setActiveStudio("propulsor");
      } else if (st.cfd_results?.available) {
        setActiveStudio("cfd");
      }
    };
    if (isProjectDirty) {
      await confirmBeforeDestructive("loading a demonstration project", execLoad);
      return;
    }
    await execLoad();
  };

  const handleSynthesizeBlade = async () => {
    setActiveStudio("propulsor");
    const search = bladeSearch(bladeInputs);
    if (search.blocked) {
      showToast(search.reason, "warn");
      return;
    }
    const request = { ...bladeInputs, ...search.patch };
    if (search.live && !await confirmFluent(
      "Start multi-fidelity search?",
      "After " + search.samples + " BEM samples, the optimiser can run up to " + search.runs +
      " Fluent evaluations (4 initial + " + search.infill + " adaptive). This may take several hours.",
      "Start Fluent search",
    )) return;
    try {
      await api.synthesizeBlade(request, search.live);
      showToast("Propulsor design submitted.");
      setState(await api.getState());
    } catch (e: any) {
      showToast(e?.message || String(e), "warn");
    }
  };

  const handleRunAutoPilot = useCallback(
    async (opts?: AutoSynthesizeRequest) => {
      setAutoPilotOpen(true);
      setAutoPilotBusy(true);
      setAutoPilotError(null);
      setAutoPilotProgress({
        stage: 1,
        stage_id: "cad_normalize",
        title: "Stage 1 · Normalizing Hull CAD & Operating Envelope…",
        detail: "Inferring units, axes, transverse symmetry, vessel topology, draft T & service speed V_S.",
        pct: 8,
      });
      try {
        const res = await api.autoSynthesizeProject(opts);
        setAutoPilotResult(res);
        setAutoPilotProgress({
          stage: 6,
          stage_id: "unified_dossier",
          title: "Completed Closed-Loop Stage 1 → 6 Synthesis",
          detail: res.summary || "",
          pct: 100,
        });
        if (res.state) {
          await applyLoadedProjectState(res.state);
        }
        showToast(
          res.overall_verdict === "UPGRADE_RECOMMENDED"
            ? "Auto-Pilot complete — review recommended minimum constraint relaxation."
            : "Auto-Pilot completed. Review the design constraints and verification results.",
          res.overall_verdict === "UPGRADE_RECOMMENDED" ? "warn" : "ok"
        );
      } catch (err: any) {
        setAutoPilotError(err?.message || String(err));
        showToast(`Auto-Pilot error: ${err?.message || String(err)}`, "warn");
      } finally {
        setAutoPilotBusy(false);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [showToast, compare3DOpen, refreshHullMesh, refreshRotorMesh, refreshBaselineRotorMesh, refreshCfdPostMesh]
  );

  const handleApplySystemUpgrade = useCallback(
    async (patch?: Record<string, any>) => {
      try {
        if (patch) {
          setBladeInputs((prev) => ({ ...prev, ...patch }));
        }
        const res = await api.applyBladeUpgrade(patch, true);
        const st = res.state || (await api.getState());
        await syncDerivedScenesFromState(st, {
          syncBladeInputs: true,
          refreshHull: true,
          refreshRotor: true,
          refreshCfd: false,
        });
        setActiveStudio("propulsor");
        showToast("Applied propulsor architecture / system upgrade & re-synthesized 3D rotor.");
      } catch (err: any) {
        showToast(`Upgrade error: ${err?.message || String(err)}`, "warn");
      }
    },
    [syncDerivedScenesFromState, setActiveStudio, showToast]
  );

  const handleAutoRemediateDynamics = useCallback(async () => {
    try {
      const st = await api.remediateFossen({ re_certify_powering: true });
      await syncDerivedScenesFromState(st, {
        syncBladeInputs: true,
        refreshHull: false,
        refreshRotor: Boolean(st.blade?.has_result),
        refreshCfd: false,
      });
      showToast(
        st.fossen?.remediation_summary?.all_gates_passed !== false
          ? "Stage 5 completed. Review the manoeuvring and seakeeping checks."
          : "Stage 5 auto-remediation evaluated — review parameter summary.",
        st.fossen?.remediation_summary?.all_gates_passed === false ? "warn" : "ok"
      );
    } catch (err: any) {
      showToast(`Auto-remediation error: ${err?.message || String(err)}`, "warn");
    }
  }, [syncDerivedScenesFromState, showToast]);

  const handleRunRansSignoff = useCallback(async () => {
    const mrfMode = String(bladeInputs.mrf_mode || "full_mrf");
    const multiJ = bladeInputs.mrf_multi_j !== false;
    if (
      !(await confirmFluent(
        "Start 3D Open-Water MRF RANS sign-off?",
        `Run PyFluent (${state?.hardware?.active_fluent_label || "Ansys Fluent"}) ${
          mrfMode === "periodic" ? "1/Z periodic sector" : "360° full-wheel"
        } open-water MRF mesh and viscous solver${multiJ ? " across the multi-J curve" : " at design J"}.`,
        "Start Fluent MRF"
      ))
    ) {
      return;
    }
    try {
      await api.startBladeRansSignoff({
        use_gpu: Boolean(bladeInputs.rans_gpu),
        mrf_mode: mrfMode,
        multi_j_curve: multiJ,
      });
      setState(await api.getState());
      showToast("Started PyFluent 3D Open-Water MRF simulation.");
    } catch (err: any) {
      showToast(err?.message || String(err), "warn");
    }
  }, [bladeInputs.mrf_mode, bladeInputs.mrf_multi_j, bladeInputs.rans_gpu, state?.hardware?.active_fluent_label, showToast]);

  const handleRunTwoPassSpiral = useCallback(
    async (mode: "surrogate_fast" | "fluent_cfd" = "surrogate_fast") => {
      if (
        mode === "fluent_cfd" &&
        !(await confirmFluent(
          "Start 2-Pass Coupled Self-Propulsion CFD?",
          `Run ${state?.hardware?.active_fluent_label || "Ansys Fluent"} coupled self-propulsion spiral for ${
            state?.project?.name || "this project"
          }.`,
          "Start Fluent spiral"
        ))
      ) {
        return;
      }
      try {
        const st = await api.runTwoPassSpiral(mode);
        if ("started" in st) {
          showToast("Fluent job accepted · " + st.job.id);
          setState(await api.getState());
          return;
        }
        setState(st);
        if (st.blade?.inputs) setBladeInputs(st.blade.inputs);
        if (st.cfd_results?.available) await refreshCfdPostMesh();
        if (st.blade?.has_result) await refreshRotorMesh();
        showToast(
          st.spiral?.converged ? "Estimated coupling converged." : "Coupling estimate complete. Convergence unconfirmed.",
          st.spiral?.converged ? "ok" : "warn"
        );
      } catch (err: any) {
        showToast(err?.message || String(err), "warn");
      }
    },
    [refreshRotorMesh, refreshCfdPostMesh, showToast, state?.hardware?.active_fluent_label, state?.project?.name]
  );

  const handlePrimaryAction = async () => {
    try {
      if (activeStudio === "hull") {
        const c = await api.runSetupChecks();
        setChecks(c.checks || []);
        showToast(`Preflight verification complete: ${(c.checks || []).length} checks evaluated.`);
      } else if (activeStudio === "cfd") {
        await api.startCfdRun({ stages: ["hydro", "geometry", "mesh", "solve", "post", "report"], dry_run: false });
        setState(await api.getState());
        showToast("Started Stage 2 Towed Resistance & Nominal Wake pipeline.");
      } else if (activeStudio === "propulsor") {
        await handleSynthesizeBlade();
      } else if (activeStudio === "selfprop") {
        await handleRunTwoPassSpiral("surrogate_fast");
      } else if (activeStudio === "dynamics") {
        const st = await api.evaluateFossen({});
        setState(st);
        showToast("Evaluated Stage 5 6-DOF Twin-MMG Maneuvering & STANAG/SHOL Seakeeping.", "ok", {
          label: "View Dynamics Results →",
          onClick: () => {
            setActiveStudio("dynamics");
            setWorkTab("Review");
          },
        });
      } else if (activeStudio === "studies" || (activeStudio === "reports" && dossiersSubMode === "studies")) {
        const rep = await api.buildStudyReport();
        setState(rep.state || (await api.getState()));
        showToast(rep?.ok ? "Built parametric study dossier." : "Updated study dossier.");
      } else {
        const rep = await api.buildUnifiedReport();
        setState(rep.state);
        setReportsTab("unified");
        showToast("Built Unified Ship–Propulsor Executive Dossier (HTML + PDF).");
      }
    } catch (err: any) {
      if (err instanceof ApiError && err.errors?.length) {
        setValidationErrors(err.errors);
      }
      throw err;
    }
  };

  const handleSelectParetoCandidate = async (cand: ParetoCandidate) => {
    const res = await api.previewParetoCandidate(cand.id, cand.params);
    if (res.state) {
      setState(res.state);
    } else {
      setState((prev) =>
        prev ? { ...prev, blade: { ...prev.blade, active_candidate_id: cand.id } } : prev
      );
    }
    await refreshRotorMesh();
    showToast(`Previewing Pareto candidate ${cand.id} (Z=${cand.Z}, P/D=${cand.P_D_07R.toFixed(3)})`);
  };

  const handleRestoreWinner = async () => {
    const res = await api.previewParetoCandidate("CERTIFIED_WINNER");
    if (res.state) {
      setState(res.state);
    } else {
      setState((prev) =>
        prev ? { ...prev, blade: { ...prev.blade, active_candidate_id: "CERTIFIED_WINNER" } } : prev
      );
    }
    await refreshRotorMesh();
    showToast("Restored selected rotor.");
  };

  if (!state) {
    return (
      <div className="h-screen w-screen bg-slate-950 text-white flex flex-col items-center justify-center p-6">
        <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900/90 p-6 shadow-2xl space-y-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-sky-500 flex items-center justify-center">
              <Anchor className="w-6 h-6 text-slate-950 stroke-[2.5]" />
            </div>
            <div>
              <div className="text-[16px] font-bold tracking-tight">Adriti Maritime Studio</div>
              <div className="text-[11.5px] text-sky-300/80">
                Hull Resistance, Sea-State VOF &amp; 3D Propulsor Suite
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5 text-[12.5px] text-slate-200 bg-slate-950/70 p-3 rounded-lg border border-slate-800">
            <Loader2 className="w-4 h-4 text-sky-400 animate-spin shrink-0" />
            <span>{bootMessage}</span>
          </div>

          {bootFailed && <button type="button" className="bg-sky-700 px-4 py-2 rounded" onClick={()=>location.reload()}>Retry connection</button>}
          {bootSteps.length > 0 && (
            <div className="p-2.5 rounded-lg bg-slate-950 font-mono text-[10.5px] text-emerald-300/90 max-h-36 overflow-y-auto space-y-0.5">
              {bootSteps.map((s, idx) => (
                <div key={idx}>{s}</div>
              ))}
            </div>
          )}

          <div className="flex items-center justify-between text-[10.5px] text-slate-400 pt-1">
            <span className="flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" /> Desktop First-Run Bootstrapper
            </span>
            <span>Windows · Local session</span>
          </div>
        </div>
      </div>
    );
  }

  const effectiveZwl = liveZwlOverride !== null ? liveZwlOverride : state.hydro.z_wl;
  const studioWorkTab: "Design" | "Solve" | "Review" | "Explorer" =
    workTab === "Validation" ? "Review" : workTab;
  const sharedStudioProps = {
    activeSubject: selectedSubject,
    onSelectSubject: handleSelectSubject,
    detailMode,
    onDetailModeChange: setDetailMode,
    workTab: studioWorkTab,
    validationErrors,
    pendingEdits,
    onPendingEdit: handlePendingEdit,
    onUndo: handleUndo,
    canUndo: undoStack.length > 0,
    onOpenHelp: handleOpenHelpTopic,
    onNavigateStage: handleNavigateStage,
  };

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)]">
      <div className="flex-1 flex overflow-hidden min-h-0">
        <Workbench
          state={state} stage={activeStudio} navSeq={navSeq} select={setActiveStudio} dark={darkMode}
          selectedSubject={selectedSubject}
          onSelectSubject={handleSelectSubject}
          detailMode={detailMode}
          onDetailModeChange={setDetailMode}
          workTab={workTab}
          onWorkTabChange={setWorkTab}
          validationErrors={validationErrors}
          onClearValidationErrors={() => setValidationErrors([])}
          pendingEdits={pendingEdits}
          onPendingEdit={handlePendingEdit}
          asyncAction={asyncAction}
          asyncStartedAt={asyncStartedAt}
          onRunAsync={runTrackedAsync}
          onUndo={handleUndo}
          canUndo={undoStack.length > 0}
          undoLabel={undoStack[0]?.label}
          undoEpoch={undoEpoch}
          pushUndoSnapshot={pushUndoSnapshot}
          theme={() => setDarkMode(v=>!v)} help={()=>setHelpOpen(v=>!v)}
          project={handleProjectAction} run={handlePrimaryAction}
          load={(path)=>loadBenchmarkSafely(path,true)}
          update={async(st,geometry=false)=>{setLiveZwlOverride(null);await syncDerivedScenesFromState(st,{refreshHull:geometry,refreshRotor:geometry,refreshCfd:false})}}
          layoutMode={layoutMode} replay={Boolean(seaTrialReplay)} compareBlades={compare3DOpen} notify={showToast} preview={setLiveZwlOverride} logs={logs} checks={checks} onCheck={setChecks}
          palette={()=>setCmdOpen(true)} doctor={openDoctor} settings={openYamlModal}
          autopilot={()=>setAutoPilotOpen(true)}
          mesh={meshPreviewOpen} toggleMesh={handleTogglePreMeshPreview}
          detailBar={(      <TopBar
        state={state}
        activeStudio={activeStudio}
        onSelectStudio={setActiveStudio}
        layoutMode={layoutMode}
        onChangeLayout={setLayoutMode}
        uiTier={uiTier}
        onChangeUiTier={(next) => {
          setUiTier(next);
          if (next === "guided" && layoutMode === "quad_analytics") {
            setLayoutMode("split");
          }
        }}
        onChangeScaleMode={(mode) => handleChangeScaleRegime({ mode })}
        onOpenYamlModal={openYamlModal}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((d) => !d)}
        helpOpen={helpOpen}
        onToggleHelp={() => setHelpOpen((v) => !v)}
        onOpenCommandPalette={() => setCmdOpen(true)}
        onOpenDoctor={openDoctor}
        onProjectAction={handleProjectAction}
        onLoadBenchmark={loadBenchmarkSafely}
        onOpenExternalPath={(p) => api.openLocalPath(p)}
        onApplyTemplate={async (id) => {
          const st = await api.applyTemplate(id);
          await syncDerivedScenesFromState(st, {
            syncBladeInputs: true,
            refreshHull: true,
            refreshRotor: true,
            refreshCfd: Boolean(st.cfd_results?.available),
          });
        }}
        autoPilotBusy={autoPilotBusy}
        onOpenAutoPilot={() => setAutoPilotOpen(true)}
        onPrimaryAction={handlePrimaryAction}
        onStopJob={async () => {
          await api.stopJob("save");
        }}
      />

)}
          inspector={<>          {activeStudio === "hull" && (
            <HullDomainInspector
              {...sharedStudioProps}
              state={state}
              expertMode={expertMode}
              uiTier={uiTier}
              onChangeScaleRegime={handleChangeScaleRegime}
              meshPreviewOpen={meshPreviewOpen}
              meshPreviewSourceMode={meshPreviewSourceMode}
              meshPreviewGroups={meshPreviewGroups}
              meshCutOffsets={meshCutOffsets}
              meshPreviewMeta={fluentMeshScene?.meta || null}
              onToggleMeshPreview={() => setMeshPreviewOpen((v) => !v)}
              onPreviewPreMesh={handleTogglePreMeshPreview}
              onChangeMeshSourceMode={(m) => {
                setMeshPreviewSourceMode(m);
                setMeshPreviewOpen(true);
              }}
              onChangeMeshPreviewGroups={setMeshPreviewGroups}
              onChangeMeshCutOffsets={setMeshCutOffsets}
              onLiveDraftScrub={(draftVal) => setLiveZwlOverride(state.hydro.keel_z + draftVal)}
              onOpenHullDialog={() => handleProjectAction("open_hull")}
              onCheckHull={async () => {
                const r = await api.checkHull();
                setState(r.state);
                showToast(r.summary || "Hull geometry checked.", r.ok ? "ok" : "warn");
              }}
              onReloadHull={async (patch) => {
                pushUndoSnapshot("Reload hull CAD");
                const st = await api.reloadHull(patch);
                setLiveZwlOverride(null);
                await syncDerivedScenesFromState(st, {
                  syncBladeInputs: true,
                  refreshHull: true,
                  refreshRotor: true,
                });
              }}
              onFlipAxis={async () => {
                pushUndoSnapshot("Flip bow axis");
                const st = await api.flipHullAxis();
                setLiveZwlOverride(null);
                await syncDerivedScenesFromState(st, {
                  syncBladeInputs: true,
                  refreshHull: true,
                  refreshRotor: true,
                });
              }}
              onAutoFaces={async () => {
                pushUndoSnapshot("Auto-assign faces");
                setState(await api.autoAssignFaces());
                await refreshHullMesh();
              }}
              onUpdateBoundaries={async (patch) => {
                pushUndoSnapshot("Boundary faces");
                const st = await api.updateBoundaries(patch);
                setState(st);
                if (patch.action !== "set_domain_type" && patch.action !== "reset_types") {
                  await refreshHullMesh();
                }
              }}
              onUpdateHydro={async (patch) => {
                pushUndoSnapshot("Hydrostatics");
                try {
                  const st = await api.updateHydro(patch);
                  const needsHullMesh =
                    "trim_deg" in patch ||
                    "draft_ap" in patch ||
                    "heel_deg" in patch ||
                    "drift_deg" in patch ||
                    "scale_ratio" in patch ||
                    "units_scale" in patch ||
                    "cad_units_scale" in patch ||
                    "length_axis" in patch ||
                    "up_axis" in patch;
                  await syncDerivedScenesFromState(st, {
                    syncBladeInputs: true,
                    refreshHull: needsHullMesh,
                    refreshRotor: Boolean(st.blade?.has_result),
                  });
                } catch (err: any) {
                  showToast(err?.message || String(err), "warn");
                  throw err;
                } finally {
                  setLiveZwlOverride(null);
                }
              }}
              onUpdateAppendages={handleUpdateAppendages}
              onUpdateCfd={async (patch) => {
                const isUnitOnlySpeed =
                  Object.keys(patch || {}).length === 1 &&
                  patch.speed &&
                  "unit" in patch.speed &&
                  !("value" in patch.speed) &&
                  !("at_scale" in patch.speed);
                if (!isUnitOnlySpeed) {
                  pushUndoSnapshot("Flow direction / speed");
                }
                const st = await api.updateCfdConfig(patch);
                setState(st);
                if (st.blade?.inputs && "speed" in patch && !isUnitOnlySpeed) {
                  setBladeInputs((prev) => ({ ...prev, ...st.blade.inputs }));
                }
              }}
              onUpdateDomain={async (patch) => {
                pushUndoSnapshot("Flow domain / mesh");
                const st = await api.updateDomain(patch);
                setState(st);
                const propArr = patch?.propeller?.arrangement;
                const propCount = patch?.propeller?.n_propellers;
                if (propArr || propCount) {
                  const mappedArr =
                    propArr === "twin"
                      ? "twin_outward"
                      : propArr === "triple"
                      ? "triple"
                      : propArr === "quad"
                      ? "quad"
                      : propArr === "single"
                      ? "single"
                      : undefined;
                  const mappedN =
                    propCount ||
                    (propArr === "quad" ? 4 : propArr === "triple" ? 3 : propArr === "twin" ? 2 : propArr === "single" ? 1 : undefined);
                  setBladeInputs((prev) => ({
                    ...prev,
                    ...(mappedArr ? { arrangement: mappedArr } : {}),
                    ...(mappedN ? { n_propellers: mappedN } : {}),
                  }));
                }
              }}
              onOpenAutoPilot={() => setAutoPilotOpen(true)}
              onRunAutoPilotNow={() => handleRunAutoPilot()}
              onNavigateStudio={setActiveStudio}
              onRunStages={async (stages) => {
                const includesMesh = stages.includes("mesh");
                const cb = state.mesh_details?.cell_budget;
                const cellsText = cb?.total ? `${(cb.total / 1e6).toFixed(2)}M cells` : "Cell count from sizing";
                const ramText = cb?.memory_gb ? `~${cb.memory_gb.toFixed(1)} GB RAM` : "Workstation RAM";
                const vramText = cb?.vram_dp_gb ? ` / ~${cb.vram_dp_gb.toFixed(1)} GB VRAM` : "";
                const meshFile = `${(state.project.work_dir || ".").replace(/[/\\]+$/, "")}/mesh/${(state.project.name || "hull").replace(/[^A-Za-z0-9._-]+/g, "_")}.msh.h5`;
                if (
                  stagesUseFluent(stages) &&
                  !(await confirmFluent(
                    includesMesh ? "Generate Fluent Poly-Hexcore mesh?" : "Launch Fluent pipeline stages?",
                    `Run [${stages.join(" → ")}] for ${state.project.name || "this project"} using ${
                      state.hardware?.active_fluent_label || "Ansys Fluent"
                    }.`,
                    includesMesh ? "Create Fluent mesh" : "Start Fluent stages",
                    includesMesh
                      ? {
                          resources: `${cellsText} · ${ramText}${vramText}`,
                          outputPath: meshFile,
                          overwriteNotice: state.mesh_details?.mesh_file_exists
                            ? "An existing .msh.h5 mesh in this work folder will be overwritten."
                            : "Creates a new .msh.h5 mesh file in the active work folder.",
                          stopBehavior: "Use Stop & Save, Finish Stage, or Force Kill from the Jobs dock.",
                        }
                      : undefined
                  ))
                ) {
                  return;
                }
                try {
                  await api.startCfdRun({ stages, dry_run: false });
                  setState(await api.getState());
                } catch (err: any) {
                  showToast(err?.message || String(err), "warn");
                }
              }}
              onEstimateChecks={async () => {
                const c = await api.runSetupChecks();
                setChecks(c.checks || []);
                const fresh = await api.getState();
                setState(fresh);
                const totCells = fresh.mesh_details?.cell_budget?.total;
                showToast(
                  totCells
                    ? `Estimated ~${(totCells / 1e3).toFixed(0)}k poly-hexcore cells · ${(c.checks || []).length} preflight checks evaluated.`
                    : `Mesh & ITTC preflight check: ${(c.checks || []).length} items verified.`
                );
              }}
            />
          )}

          {(activeStudio === "cfd" || activeStudio === "selfprop") && (
            <TowTankCfdInspector
              {...sharedStudioProps}
              state={state}
              expertMode={expertMode}
              uiTier={uiTier}
              stageMode={activeStudio === "selfprop" ? "selfprop" : "resistance"}
              meshPreviewOpen={meshPreviewOpen}
              onPreviewPreMesh={handleTogglePreMeshPreview}
              onUpdateCfd={async (patch) => {
                const isUnitOnlySpeed =
                  Object.keys(patch || {}).length === 1 &&
                  patch.speed &&
                  "unit" in patch.speed &&
                  !("value" in patch.speed) &&
                  !("at_scale" in patch.speed);
                if (!isUnitOnlySpeed) {
                  pushUndoSnapshot("Resistance / CFD config");
                }
                const st = await api.updateCfdConfig(patch);
                setState(st);
                if (st.blade?.inputs && "speed" in patch && !isUnitOnlySpeed) {
                  setBladeInputs((prev) => ({ ...prev, ...st.blade.inputs }));
                }
              }}
              onUpdateDomain={async (patch) => {
                const st = await api.updateDomain(patch);
                setState(st);
                const propArr = patch?.propeller?.arrangement;
                const propCount = patch?.propeller?.n_propellers;
                if (propArr || propCount) {
                  const mappedArr =
                    propArr === "twin"
                      ? "twin_outward"
                      : propArr === "triple"
                      ? "triple"
                      : propArr === "quad"
                      ? "quad"
                      : propArr === "single"
                      ? "single"
                      : undefined;
                  const mappedN =
                    propCount ||
                    (propArr === "quad" ? 4 : propArr === "triple" ? 3 : propArr === "twin" ? 2 : propArr === "single" ? 1 : undefined);
                  setBladeInputs((prev) => ({
                    ...prev,
                    ...(mappedArr ? { arrangement: mappedArr } : {}),
                    ...(mappedN ? { n_propellers: mappedN } : {}),
                  }));
                }
              }}
              onOpenAutoPilot={() => setAutoPilotOpen(true)}
              onPickCsv={async () => {
                const r = await api.pickFile("open_csv");
                if (r.selected) {
                  setState(
                    await api.updateDomain({
                      propeller: { open_water: { ...(state.project.cfg?.propeller?.open_water || {}), source: "file", file: r.selected } },
                    })
                  );
                }
              }}
              onQueueAction={async (patch) => setState(await api.queueAction(patch))}
              onStopJob={async (mode) => {
                await api.stopJob(mode);
              }}
              onRunChecks={async () => {
                const c = await api.runSetupChecks();
                setChecks(c.checks || []);
                showToast(`Preflight verification complete: ${(c.checks || []).length} checks evaluated.`);
              }}
              onBuildReports={async () => {
                const r = await api.buildCfdReports();
                if (r.state) setState(r.state);
              }}
              onRunSpiral={handleRunTwoPassSpiral}
              onNavigateStudio={setActiveStudio}
              onRunCfd={async (opts) => {
                if (
                  !opts.dry_run &&
                  stagesUseFluent(opts.stages) &&
                  !(await confirmFluent(
                    "Launch Fluent CFD simulation?",
                    `Run ${
                      opts.stages && opts.stages.length > 0 ? `[${opts.stages.join(" → ")}]` : "full CFD pipeline"
                    } for ${state.project.name || "this project"} using ${
                      state.hardware?.active_fluent_label || "Ansys Fluent"
                    }.`,
                    "Start Fluent run"
                  ))
                ) {
                  return;
                }
                try {
                  await api.startCfdRun(opts);
                  setState(await api.getState());
                } catch (err: any) {
                  showToast(err?.message || String(err), "warn");
                }
              }}
            />
          )}

          {activeStudio === "propulsor" && (
            <PropulsorInspector
              {...sharedStudioProps}
              state={state}
              expertMode={expertMode}
              uiTier={uiTier}
              inputs={bladeInputs}
              onChangeInput={async (patch) => {
                pushUndoSnapshot("Propulsor input");
                setBladeInputs((prev) => ({ ...prev, ...patch }));
                const isArrangementChange = "arrangement" in patch || "n_propellers" in patch;
                const isEnvelopeMetaChange =
                  "realistic_envelope_mode" in patch || "lock_user_diameter" in patch || isArrangementChange;
                const is3dActorChange =
                  state.blade?.has_result &&
                  (isArrangementChange ||
                    "y_shaft_m" in patch ||
                    "nozzle_profile" in patch ||
                    "pbcf_enabled" in patch ||
                    "pss_enabled" in patch ||
                    "rudder_mode" in patch ||
                    "costa_bulb" in patch ||
                    "rudder_span_over_D" in patch ||
                    "rudder_chord_over_D" in patch);
                if (isArrangementChange) {
                  const nextArr = String(patch.arrangement ?? bladeInputs.arrangement ?? "single");
                  const nextN = Number(
                    patch.n_propellers ??
                      (nextArr === "quad" ? 4 : nextArr === "triple" ? 3 : nextArr.startsWith("twin") ? 2 : 1)
                  );
                  const domArr =
                    nextN >= 4 ? "quad" : nextN === 3 ? "triple" : nextN === 2 ? "twin" : "single";
                  try {
                    const domSt = await api.updateDomain({
                      propeller: {
                        ...(state.project.cfg?.propeller || {}),
                        arrangement: domArr,
                        n_propellers: nextN,
                      },
                    });
                    setState(domSt);
                  } catch {
                    // ignore transient
                  }
                }
                if (isEnvelopeMetaChange || is3dActorChange) {
                  try {
                    const st = await api.populateBlade({ ...patch, _live_preview_only: true });
                    setState(st);
                    if (is3dActorChange) {
                      await refreshRotorMesh();
                    }
                  } catch {
                    // ignore transient
                  }
                }
              }}
              onPopulateFromHull={async () => {
                const prevEnvMode = bladeInputs.realistic_envelope_mode;
                const prevLockD = bladeInputs.lock_user_diameter;
                const st = await api.populateBlade(bladeInputs);
                setState(st);
                setBladeInputs({
                  ...(prevEnvMode ? { realistic_envelope_mode: prevEnvMode } : {}),
                  ...(prevLockD !== undefined ? { lock_user_diameter: prevLockD } : {}),
                  ...(st.blade?.inputs || {}),
                });
              }}
              onSynthesize={handleSynthesizeBlade}
              onApplyParametricCurves={async (patch) => {
                try {
                  showToast(
                    patch.reset
                      ? "Restoring baseline wake-adapted parametric radial law…"
                      : "Re-synthesizing 3D blade from parametric radial curves (BEM + Cav/URN + Tet10 FEM)…"
                  );
                  const res = await api.updateParametricCurves(patch);
                  if (res?.state) {
                    setState(res.state);
                  } else {
                    setState(await api.getState());
                  }
                  await refreshRotorMesh();
                  showToast("Updated blade from radial curves.");
                } catch (err: any) {
                  showToast(`Parametric curve update error: ${err?.message || String(err)}`, "warn");
                }
              }}
              onOptimizeParametricCurves={async (opts) => {
                try {
                  showToast(
                    "Auto-optimizing all 7 parametric radial curves & tip-rake (Sobol DoE → 3D Morino BEM + Cav/URN + Tet10 FEM + 5-Gate Audit)…"
                  );
                  const res = await api.optimizeParametricCurves(opts);
                  if (res?.state) {
                    setState(res.state);
                  } else {
                    setState(await api.getState());
                  }
                  await refreshRotorMesh();
                  showToast("Selected radial curve candidate. Review the individual checks.");
                  return res;
                } catch (err: any) {
                  showToast(`7-curve auto-optimization error: ${err?.message || String(err)}`, "warn");
                  throw err;
                }
              }}
              onImportClientBlade={async (payload) => {
                await api.importClientBlade(payload);
                setState(await api.getState());
                showToast("Importing & evaluating client propeller (3D BEM + FEM + CAD)…");
              }}
              onPickBladeFile={async (kind) => {
                const r = await api.pickFile(kind);
                return r.selected;
              }}
              onSaveOffsetsTemplate={async () => {
                const r = await api.saveSampleOffsetsCsv();
                if (r.ok && r.saved_path) {
                  showToast(`Saved sample client offsets CSV: ${r.saved_path.split(/[/\\]/).pop()}`);
                }
              }}
              onBuildCfdDomain={async (mode) => {
                const r = await api.buildBladeCfdDomain(mode);
                setState(r.state);
              }}
              onInjectVof={async () => {
                setState(await api.injectBladeVof());
              }}
              onRunRansSignoff={handleRunRansSignoff}
              onInspectMrfMesh={() => {
                setMeshCutOffsets({ x: null, y: null, z: null });
                setMeshPreviewGroups((prev) => ({
                  ...prev,
                  hull: true,
                  centre: true,
                  water: true,
                  station_x: true,
                }));
                setMeshPreviewSourceMode("openwater_mrf");
                setMeshPreviewOpen(true);
                if (layoutMode === "quad_analytics") setLayoutMode("split");
              }}
              onOpenPath={(p) => {
                api.openLocalPath(p);
                showToast(`Opened ${p.split(/[/\\]/).pop()}`);
              }}
              onOpenReportsHub={openReportsHub}
              onNavigateStudio={setActiveStudio}
              onOpenAutoPilot={() => setAutoPilotOpen(true)}
              onApplyUpgradePatch={handleApplySystemUpgrade}
            />
          )}

          {activeStudio === "dynamics" && (
            <FossenDynamicsInspector
              {...sharedStudioProps}
              state={state}
              onStateChange={setState}
              onShowToast={showToast}
              onOpenStudiesTab={() => setActiveStudio("studies")}
              onNavigateStudio={setActiveStudio}
              activeReplay={seaTrialReplay}
              onStartSeaTrialReplay={handleStartSeaTrialReplay}
              onStopSeaTrialReplay={() => setSeaTrialReplay(null)}
              onAutoRemediate={handleAutoRemediateDynamics}
            />
          )}
</>}
          viewer={
            <ViewportErrorBoundary resetKey={`${state.project.name}:${state.project.work_dir}:${activeStudio}`}>
              {activeStudio === "propulsor" && compare3DOpen && hasClientComparison && state.blade?.has_result ? (
              <BeforeAfter3DComparator
                state={state}
                hullScene={hullScene}
                afterRotorScene={rotorScene}
                beforeRotorScene={baselineRotorScene}
                shaftLayout={state.blade?.shaft_layout || null}
                loadingBaseline={loadingBaseline}
                scalarMode={scalarMode}
                onChangeScalarMode={setScalarMode}
                zWl={effectiveZwl}
                darkMode={darkMode}
                onClose={() => setCompare3DOpen(false)}
                onSynthesizeUpgrade={handleSynthesizeBlade}
              />
            ) : (
            <Viewport3D
              activeStudio={activeStudio}
              activeSubject={selectedSubject}
              onSelectSubject={handleSelectSubject}
              onNotify={showToast}
              pendingResynth={Boolean(state.blade?.pending_resynth)}
              propellerEnabled={Boolean(state.project?.cfg?.propeller?.enabled || state.blade?.has_result)}
              axesConfig={
                state.project?.cfg?.hull
                  ? {
                      length_axis: state.project.cfg.hull.length_axis,
                      up_axis: state.project.cfg.hull.up_axis,
                    }
                  : null
              }
              meshPreviewLoading={meshPreviewLoading}
              cfdViewportMeta={{
                projectName: state.project?.name || state.project?.hull_name || "Active Workspace",
                runLabel:
                  (state.studies as any)?.loaded_run_meta?.run_id != null
                    ? `Run #${(state.studies as any).loaded_run_meta.run_id}`
                    : state.project?.work_dir
                    ? state.project.work_dir.split(/[/\\]/).filter(Boolean).pop() || state.project.name
                    : state.project?.name,
                requestedFlowMode: cfdFlowMode,
                stale: resolveStageProvenance(state, activeStudio === "selfprop" ? "selfprop" : "cfd").stale,
                staleReason: resolveStageProvenance(state, activeStudio === "selfprop" ? "selfprop" : "cfd").staleReason,
              }}
              hullScene={hullScene}
              sceneOverlays={state.scene_overlays}
              wavesPreview={state.waves_preview}
              flowInfo={{
                speedMs: Number(state.hydro?.speed_ms || 0),
                speedKn: Number(state.hydro?.speed_kn || 0),
                froude: Number(state.hydro?.froude || 0),
                isFullScale: resolveEffectiveScaleInfo(state).isFullScaleShip,
                wakeEff: Number(bladeInputs.wake_fraction_eff ?? 0.2),
              }}
              propulsorKind={String(bladeInputs.kind || "fpp")}
              shaftLayout={state.blade?.shaft_layout || null}
              rotorScene={rotorScene}
              cfdScene={resolveStageProvenance(state,"cfd").stale ? null : cfdScene}
              cfdFlowfieldScene={resolveStageProvenance(state,"cfd").stale ? null : cfdFlowfieldScene}
              onChangeCfdFlowMode={(m) => {
                setCfdFlowMode(m);
                setCfdVortexLevel(null);
                setCfdSuctionLevel(null);
                refreshCfdFlowfield({
                  mode: m,
                  section_pos: cfdSectionPos,
                  depth_idx: cfdDepthIdx,
                  vortex_criterion: cfdVortexCriterion,
                  vortex_level: null,
                  suction_level: null,
                  only: "all",
                });
              }}
              onScrubCfdSectionPos={(pos) => {
                setCfdSectionPos(pos);
                refreshCfdFlowfield({ mode: cfdFlowMode, section_pos: pos, depth_idx: cfdDepthIdx, only: "section" });
              }}
              onChangeCfdDepthIdx={(idx) => {
                setCfdDepthIdx(idx);
                refreshCfdFlowfield({ mode: cfdFlowMode, section_pos: cfdSectionPos, depth_idx: idx, only: "depth" });
              }}
              onChangeVortexIso={({ criterion, level }) => {
                const nextCrit = criterion ?? cfdVortexCriterion;
                const nextLvl = level !== undefined ? level : cfdVortexLevel;
                setCfdVortexCriterion(nextCrit);
                setCfdVortexLevel(nextLvl);
                refreshCfdFlowfield({
                  mode: cfdFlowMode,
                  vortex_criterion: nextCrit,
                  vortex_level: nextLvl,
                  only: "vortex",
                });
              }}
              onChangeSuctionLevel={(lvl) => {
                setCfdSuctionLevel(lvl);
                refreshCfdFlowfield({
                  mode: cfdFlowMode,
                  suction_level: lvl,
                  only: "suction",
                });
              }}
              fluentMeshScene={fluentMeshScene}
              hasOpenWaterMrf={Boolean(
                state.blade?.open_water?.rans_point?.has_mrf_mesh ||
                  (state.blade as any)?.rans_signoff?.available ||
                  fluentMeshScene?.meta?.has_openwater_mrf_h5
              )}
              meshPreviewOpen={meshPreviewOpen}
              meshPreviewSourceMode={meshPreviewSourceMode}
              meshPreviewGroups={meshPreviewGroups}
              meshCutOffsets={meshCutOffsets}
              onToggleMeshPreview={() => setMeshPreviewOpen((v) => !v)}
              onPreviewPreMesh={handleTogglePreMeshPreview}
              onChangeMeshSourceMode={(m) => {
                setMeshPreviewSourceMode(m);
                setMeshPreviewOpen(true);
              }}
              onCreateMeshNow={async () => {
                const cb = state.mesh_details?.cell_budget;
                const cellsText = cb?.total ? `${(cb.total / 1e6).toFixed(2)}M cells` : "Cell count from sizing";
                const ramText = cb?.memory_gb ? `~${cb.memory_gb.toFixed(1)} GB RAM` : "Workstation RAM";
                const vramText = cb?.vram_dp_gb ? ` / ~${cb.vram_dp_gb.toFixed(1)} GB VRAM` : "";
                const meshFile = `${(state.project.work_dir || ".").replace(/[/\\]+$/, "")}/mesh/${(state.project.name || "hull").replace(/[^A-Za-z0-9._-]+/g, "_")}.msh.h5`;
                if (
                  !(await confirmFluent(
                    "Generate Fluent Poly-Hexcore mesh?",
                    `Run hydrostatics, checks, geometry, and ${
                      state.hardware?.active_fluent_label || "Ansys Fluent"
                    } meshing for ${state.project.name || "this project"}.`,
                    "Create Fluent mesh",
                    {
                      resources: `${cellsText} · ${ramText}${vramText}`,
                      outputPath: meshFile,
                      overwriteNotice: state.mesh_details?.mesh_file_exists
                        ? "An existing .msh.h5 mesh in this work folder will be overwritten."
                        : "Creates a new .msh.h5 mesh file in the active work folder.",
                      stopBehavior: "Use Stop & Save, Finish Stage, or Force Kill from the Jobs dock.",
                    }
                  ))
                ) {
                  return;
                }
                try {
                  await api.startCfdRun({ stages: ["hydro", "check", "geometry", "mesh"], dry_run: false });
                  setState(await api.getState());
                  showToast("Started Fluent Poly-Hexcore Meshing (hydro → geometry → mesh).");
                } catch (err: any) {
                  showToast(err?.message || String(err), "warn");
                }
              }}
              onChangeMeshPreviewGroups={setMeshPreviewGroups}
              onChangeMeshCutOffsets={setMeshCutOffsets}
              zWl={effectiveZwl}
              darkMode={darkMode}
              scalarMode={scalarMode}
              onChangeScalarMode={setScalarMode}
              pitchDeg={pitchDeg}
              onChangePitchDeg={setPitchDeg}
              helmDeg={helmDeg}
              onChangeHelmDeg={setHelmDeg}
              unloadedCam={unloadedCam}
              onToggleUnloadedCam={setUnloadedCam}
              onAssignFaceGroup={async (faceIdx, grp) => {
                setState(await api.setFaceGroup(faceIdx, grp));
                await refreshHullMesh();
              }}
              onSelectBoi={async (name) => {
                setState(await api.updateDomain({ boi_action: "select", name }));
              }}
              onUpdateDomain={async (patch) => {
                setState(await api.updateDomain(patch));
              }}
              onOpenCompare3D={activeStudio === "propulsor" && hasClientComparison ? () => setCompare3DOpen(true) : undefined}
              seaTrialReplay={seaTrialReplay}
              onExitSeaTrialReplay={() => setSeaTrialReplay(null)}
            />
            )}
            </ViewportErrorBoundary>
          }
          analytics={<>            {activeStudio === "hull" && (
              <HullDomainAnalytics
                {...sharedStudioProps}
                state={state}
                expertMode={expertMode}
                uiTier={uiTier}
                onUpdateCommercial={handleUpdateCommercial}
                layoutMode={layoutMode}
                checks={checks}
                onNavigateStudio={setActiveStudio}
                onOpenAutoPilot={() => setAutoPilotOpen(true)}
              />
            )}
            {(activeStudio === "cfd" || activeStudio === "selfprop") && (
              <TowTankCfdAnalytics
                {...sharedStudioProps}
                state={state}
                uiTier={uiTier}
                stageMode={activeStudio === "selfprop" ? "selfprop" : "resistance"}
                onUpdateCommercial={handleUpdateCommercial}
                layoutMode={layoutMode}
                checks={checks}
                liveTelemetry={liveTelemetry}
                wakePolar2D={cfdFlowfieldScene?.meta?.wake_polar_2d || null}
                availableFlowModes={cfdFlowfieldScene?.meta?.available_modes || []}
                onChangeFlowMode={(m) => {
                  setCfdFlowMode(m);
                  setCfdVortexLevel(null);
                  setCfdSuctionLevel(null);
                  refreshCfdFlowfield({
                    mode: m,
                    section_pos: cfdSectionPos,
                    depth_idx: cfdDepthIdx,
                    vortex_criterion: cfdVortexCriterion,
                    vortex_level: null,
                    suction_level: null,
                    only: "all",
                  });
                }}
                onStopJob={async (mode) => {
                  const r = await api.stopJob(mode);
                  showToast(String(r?.description || `Stop requested (${mode})`), mode.startsWith("terminate") ? "warn" : "ok");
                }}
                onOpenPath={(p) => {
                  api.openLocalPath(p);
                  showToast(`Opened ${p.split(/[/\\]/).pop()}`);
                }}
                onQueueAction={async (patch) => {
                  const st = await api.queueAction(patch);
                  setState(st);
                  if (patch.action === "load") await refreshHullMesh();
                }}
                onOpenReportsHub={openReportsHub}
                onNavigateStudio={setActiveStudio}
                onRunSpiral={handleRunTwoPassSpiral}
                onStateChange={setState}
                onShowToast={showToast}
                onOpenStudiesTab={() => setActiveStudio("studies")}
                onStartSeaTrialReplay={handleStartSeaTrialReplay}
                onOpenAutoPilot={() => setAutoPilotOpen(true)}
              />
            )}
            {activeStudio === "propulsor" && (
              <PropulsorAnalytics
                {...sharedStudioProps}
                state={state}
                inputs={bladeInputs}
                uiTier={uiTier}
                layoutMode={layoutMode}
                helmDeg={helmDeg}
                pitchDeg={pitchDeg}
                onChangePitchDeg={setPitchDeg}
                onSelectParetoCandidate={handleSelectParetoCandidate}
                onRestoreWinner={handleRestoreWinner}
                onOpenPath={(p) => {
                  api.openLocalPath(p);
                  showToast(`Opened ${p.split(/[/\\]/).pop()}`);
                }}
                onUpdateNurbs={async (patch) => {
                  const res = await api.updateBladeNurbs(patch);
                  setState(res.state);
                  await refreshRotorMesh();
                }}
                onJitDragNurbs={async (patch) => {
                  const t0 = performance.now();
                  const jitScene = await api.jitDragBladeNurbs({ ...patch, pitch_deg: pitchDeg });
                  const rttMs = performance.now() - t0;
                  setRotorScene((prev) => ({
                    meta: {
                      ...(prev?.meta || {}),
                      ...jitScene.meta,
                      parts: {
                        ...(prev?.meta?.parts || {}),
                        ...(jitScene.meta?.parts || {}),
                      },
                    },
                    buffers: {
                      ...(prev?.buffers || {}),
                      ...jitScene.buffers,
                    },
                  }));
                  return {
                    evalMs: Number(jitScene.meta?.eval_time_ms ?? rttMs),
                    roundtripMs: rttMs,
                    nurbs: jitScene.meta?.nurbs,
                  };
                }}
                onExportCad={async () => {
                  showToast("Generating STEP AP242 & IGES 5.3 NURBS CAD…");
                  const res = await api.exportBladeCad();
                  setState(res.state);
                  showToast("Exported STEP AP242 & IGES 5.3 NURBS CAD solids.");
                }}
                onBuildFluentPeriodicDomain={async () => {
                  showToast("Building Helical 1/Z Periodic Ansys Fluent CFD Domain (STEP AP242 + Named STL + .jou)…");
                  const res = await api.buildBladeCfdDomain("periodic");
                  setState(res.state);
                  showToast("Exported Turnkey 1/Z Periodic Ansys Fluent CFD Deck.");
                }}
                onBuildFullMrfDomain={async () => {
                  showToast("Building 360° Full-Wheel Rotor MRF Ansys Fluent Domain…");
                  const res = await api.buildBladeCfdDomain("full_mrf");
                  setState(res.state);
                  showToast("Exported 360° Full-Wheel Rotor MRF CAD & Fluent Deck.");
                }}
                onRunRansSignoff={handleRunRansSignoff}
                onInspectMrfMesh={() => {
                  setMeshCutOffsets({ x: null, y: null, z: null });
                  setMeshPreviewGroups((prev) => ({
                    ...prev,
                    hull: true,
                    centre: true,
                    water: true,
                    station_x: true,
                  }));
                  setMeshPreviewSourceMode("openwater_mrf");
                  setMeshPreviewOpen(true);
                  if (layoutMode === "quad_analytics") setLayoutMode("split");
                }}
                onOpenReportsHub={openReportsHub}
                onBuildBladeDossier={async () => {
                  const r = await api.buildBladeDossier();
                  setState(r.state);
                  showToast("Rebuilt 3D propulsor report (HTML + PDF).");
                }}
                onApplyUpgradePatch={handleApplySystemUpgrade}
                onOpenAutoPilot={() => setAutoPilotOpen(true)}
                onSynthesizeAdritiUpgrade={handleSynthesizeBlade}
                onPinOrClearBaseline={async (clear) => {
                  const st = await api.pinClientBaseline({ clear });
                  setState(st);
                  if (clear) setCompare3DOpen(false);
                  else if (compare3DOpen) await refreshBaselineRotorMesh();
                  showToast(clear ? "Cleared imported client blade comparison." : "Pinned blade for comparison.");
                }}
                onOpenCompare3D={
                  hasClientComparison
                    ? () => {
                        setCompare3DOpen(true);
                        if (layoutMode === "quad_analytics") setLayoutMode("split");
                      }
                    : undefined
                }
                onNavigateStudio={setActiveStudio}
                rightExpanded={true}
              />
            )}
            {activeStudio === "dynamics" && (
              <FossenDynamicsPanel
                {...sharedStudioProps}
                state={state}
                onStateChange={setState}
                onShowToast={showToast}
                onOpenStudiesTab={() => setActiveStudio("studies")}
                onNavigateStudio={setActiveStudio}
                activeReplay={seaTrialReplay}
                onStartSeaTrialReplay={handleStartSeaTrialReplay}
                onStopSeaTrialReplay={() => setSeaTrialReplay(null)}
                onAutoRemediate={handleAutoRemediateDynamics}
                onOpenAutoPilot={() => setAutoPilotOpen(true)}
              />
            )}
</>}
          reports={<>          <div className="flex-1 flex flex-col overflow-hidden min-w-0">
            {/* Stage 6 Segmented Switcher: Master Dossiers vs Parametric Studies & Run Ledger */}
            <div className="px-3 py-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-wrap items-center justify-between gap-2 shrink-0">
              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[11px] font-bold">
                  <button
                    type="button"
                    onClick={() => setDossiersSubMode("dossiers")}
                    className={`px-2.5 py-1 rounded flex items-center gap-1.5 transition-colors ${
                      dossiersSubMode === "dossiers"
                        ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <FileText className="w-3.5 h-3.5" />
                    <span>Master &amp; Discipline Dossiers</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setDossiersSubMode("studies")}
                    className={`px-2.5 py-1 rounded flex items-center gap-1.5 transition-colors ${
                      dossiersSubMode === "studies"
                        ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <Database className="w-3.5 h-3.5" />
                    <span>Parametric Studies &amp; Run Ledger ({state.studies?.run_history?.length || 0})</span>
                  </button>
                </div>
                <ProvenanceBadge
                  info={resolveStageProvenance(state, dossiersSubMode === "studies" ? "studies" : "reports")}
                  scopeLabel={dossiersSubMode === "studies" ? "Studies & Ledger" : "Dossiers"}
                />
                {state.project?.work_dir && (
                  <PathChip
                    path={state.project.work_dir}
                    label="WorkDir"
                    compact
                    onOpen={(p) => api.openLocalPath(p)}
                  />
                )}
              </div>
              {state.provenance?.overall_label && (
                <span className="text-[10.5px] font-mono text-[var(--text-muted)]">
                  Pipeline Provenance: <strong className="text-[var(--text-primary)]">{state.provenance.overall_label}</strong>
                </span>
              )}
            </div>

            {dossiersSubMode === "dossiers" ? (
              <div className="flex-1 flex overflow-hidden min-h-0">
                <ReportsStudio
                  {...sharedStudioProps}
                  state={state}
                  activeTab={reportsTab}
                  onSelectTab={setReportsTab}
                  onNavigateStudio={setActiveStudio}
                  onOpenPath={(p) => {
                    api.openLocalPath(p);
                    showToast(`Opened ${p.split(/[/\\]/).pop()}`);
                  }}
                  onStateChange={(st) => setState(st)}
                  onNotify={(msg, tone) => showToast(msg, tone || "ok")}
                  onBuildUnified={async () => {
                    const r = await api.buildUnifiedReport();
                    setState(r.state);
                    showToast("Generated Unified Ship–Propulsor Dossier (HTML + PDF).");
                  }}
                  onBuildCfdReport={async () => {
                    const r = await api.buildCfdReports();
                    if (r.state) setState(r.state);
                    showToast("Rebuilt Tow-Tank CFD Engineering Reports.");
                  }}
                  onBuildBladeDossier={async () => {
                    const r = await api.buildBladeDossier();
                    setState(r.state);
                    showToast("Rebuilt 3D propulsor report (HTML + PDF).");
                  }}
                  onBuildStudyReport={async () => {
                    const r = await api.buildStudyReport();
                    setState(r.state || (await api.getState()));
                    showToast("Rebuilt Parametric Study Dossier.");
                  }}
                />
              </div>
            ) : (
              <div className="flex-1 flex overflow-hidden min-h-0">
                <aside className="w-[356px] shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-card)]/70 overflow-y-auto p-2.5 studio-pane">
                  <StudiesInspector
                    {...sharedStudioProps}
                    state={state}
                    expertMode={expertMode}
                    onCreateStudy={async (payload) => setState(await api.createStudy(payload))}
                    onSelectStudy={async (path) => setState(await api.selectStudy(path))}
                    onStudiesAction={async (patch) => {
                      const st = await api.studiesAction(patch);
                      if (patch.action === "load_design" || patch.action === "rundb_load_cfg") {
                        await syncDerivedScenesFromState(st, {
                          syncBladeInputs: true,
                          refreshHull: true,
                          refreshRotor: true,
                          refreshCfd: Boolean(st.cfd_results?.available),
                        });
                      } else {
                        setState(st);
                      }
                    }}
                    onPickMultiHulls={async () => {
                      const r = await api.pickFile("open_hulls_multi");
                      return r.selected ? r.selected.split("|").filter(Boolean) : [];
                    }}
                    onBuildStudyReport={async () => {
                      await api.buildStudyReport();
                      setState(await api.getState());
                    }}
                    onStateChange={setState}
                    onShowToast={showToast}
                  />
                </aside>
                <section className="flex-1 bg-[var(--bg-app)] overflow-hidden studio-pane">
                  <StudiesAnalytics
                    {...sharedStudioProps}
                    state={state}
                    layoutMode={layoutMode}
                    onOpenPath={(p) => {
                      api.openLocalPath(p);
                      showToast(`Opened ${p.split(/[/\\]/).pop()}`);
                    }}
                    onStudiesAction={async (patch) => {
                      const st = await api.studiesAction(patch);
                      if (patch.action === "load_design" || patch.action === "rundb_load_cfg") {
                        await syncDerivedScenesFromState(st, {
                          syncBladeInputs: true,
                          refreshHull: true,
                          refreshRotor: true,
                          refreshCfd: Boolean(st.cfd_results?.available),
                        });
                      } else {
                        setState(st);
                      }
                    }}
                    onOpenReportsHub={openReportsHub}
                    onStateChange={setState}
                    onShowToast={showToast}
                    onStartSeaTrialReplay={handleStartSeaTrialReplay}
                  />
                </section>
              </div>
            )}
          </div>
</>}
        />
        {/* Zone 4: Docked Live-Synced Studio Help, Panel Control Dictionary & Workstation Requirements (F1) */}
        <HelpSidebar
          open={helpOpen}
          catalog={helpCatalog}
          activeStudio={activeStudio}
          syncedTopicId={syncedPanelTopic}
          syncedPanelLabel={syncedPanelLabel}
          syncSeq={helpSyncSeq}
          requestedTopicId={helpReqTopic}
          requestedCardTitle={helpReqCard}
          reqSeq={helpReqSeq}
          onClose={() => setHelpOpen(false)}
          onRefreshRequirements={refreshHelpCatalog}
          onOpenDoctor={openDoctor}
        />
      </div>

      {toast && (
        <div
          role="status"
          className={`fixed bottom-9 right-4 z-[60] px-3.5 py-2 rounded-lg shadow-xl border text-[12px] font-semibold flex items-center gap-2.5 ${
            toast.onAction ? "pointer-events-auto" : "pointer-events-none"
          } ${
            toast.tone === "warn"
              ? "bg-amber-500 text-slate-950 border-amber-600"
              : "bg-slate-900 text-emerald-300 border-emerald-500/40"
          }`}
        >
          <span>{toast.text}</span>
          {toast.onAction && toast.actionLabel && (
            <button
              type="button"
              onClick={() => {
                const fn = toast.onAction;
                setToast(null);
                fn?.();
              }}
              className="px-2 py-0.5 rounded bg-white/15 hover:bg-white/25 text-white underline text-[11.5px] font-bold"
            >
              {toast.actionLabel}
            </button>
          )}
        </div>
      )}



      <UnsavedChangesModal
        open={Boolean(unsavedPrompt)}
        projectName={state.project.name || "Untitled"}
        actionLabel={unsavedPrompt?.actionLabel || "continuing"}
        pendingCount={Object.keys(pendingEdits).length}
        busy={unsavedBusy}
        errorMessage={unsavedError}
        onCancel={() => {
          setUnsavedError(null);
          setUnsavedPrompt(null);
        }}
        onDiscardAndContinue={async () => {
          const queued = unsavedPrompt;
          if (!queued) return;
          setUnsavedBusy(true);
          setUnsavedError(null);
          try {
            setPendingEdits({});
            setUndoStack([]);
            setValidationErrors([]);
            setUnsavedPrompt(null);
            const runLabel = /demonstration/i.test(queued.actionLabel)
              ? "Opening demonstration"
              : `Running ${queued.actionLabel}`;
            await runTrackedAsync(runLabel, async () => {
              await queued.run();
            });
          } catch (err: any) {
            setUnsavedError(err?.message || String(err));
          } finally {
            setUnsavedBusy(false);
          }
        }}
        onSaveAndContinue={async () => {
          const queued = unsavedPrompt;
          if (!queued) return;
          setUnsavedBusy(true);
          setUnsavedError(null);
          try {
            const hasExistingPath = Boolean(state.project.archive_path || state.project.config_path);
            let targetPath: string | undefined = undefined;
            if (!hasExistingPath) {
              const pick = await api.pickFile("save_project_archive");
              if (!pick.selected) {
                setUnsavedBusy(false);
                return;
              }
              targetPath = pick.selected;
            }
            const res = await api.projectSave(targetPath, {
              include_results: Boolean(state.project.has_any_results),
            });
            setState(res.state);
            setPendingEdits({});
            setUnsavedPrompt(null);
            await queued.run();
          } catch (err: any) {
            setUnsavedError(err?.message || String(err));
          } finally {
            setUnsavedBusy(false);
          }
        }}
      />

      <ConfigYamlModal
        open={yamlOpen}
        initialYaml={yamlText}
        onClose={() => setYamlOpen(false)}
        onReload={async () => {
          const r = await api.getConfigYaml();
          return r.yaml;
        }}
        onApply={async (txt) => {
          const st = await api.applyConfigYaml(txt);
          setLiveZwlOverride(null);
          await syncDerivedScenesFromState(st, {
            syncBladeInputs: true,
            refreshHull: true,
            refreshRotor: true,
            refreshCfd: Boolean(st.cfd_results?.available),
          });
        }}
        onSaveProject={async () => {
          await handleProjectAction("save_modal");
        }}
      />

      <ProjectSaveLoadModal
        open={prjModalOpen}
        mode={prjModalMode}
        state={state}
        inspected={prjInspected}
        busy={prjBusy}
        statusMessage={prjStatus}
        errorMessage={prjError}
        onClose={() => setPrjModalOpen(false)}
        onSwitchMode={(m) => {
          setPrjModalMode(m);
          setPrjStatus(null);
          setPrjError(null);
        }}
        onPickLoadFile={(directPath) => pickAndInspectProject(directPath)}
        onExecuteSave={async (opts) => {
          setPrjError(null);
          setPrjStatus(null);
          let targetPath: string | undefined = undefined;
          if (!opts.overwrite_current) {
            const pick = await api.pickFile(opts.format === "amsproj" ? "save_project_archive" : "save_project");
            if (!pick.selected) return;
            targetPath = pick.selected;
            if (opts.format === "amsproj" && !/\.(amsproj|zip)$/i.test(targetPath)) {
              targetPath = `${targetPath.replace(/\.(yaml|yml)$/i, "")}.amsproj`;
            } else if (opts.format === "yaml" && !/\.(yaml|yml)$/i.test(targetPath)) {
              targetPath = `${targetPath.replace(/\.(amsproj|zip)$/i, "")}.yaml`;
            }
          }
          try {
            setPrjBusy(true);
            const res = await api.projectSave(targetPath, {
              include_results: opts.include_results,
              include_raw_fluent_h5: opts.include_raw_fluent_h5,
            });
            setState(res.state);
            const kb = (res.file_size_bytes / 1024).toFixed(1);
            setPrjStatus(
              `Saved ${res.saved_path.split(/[/\\]/).pop()} (${opts.include_results ? "With Results" : "Setup Only · Without Results"}, ${kb} KB)`
            );
          } catch (err: any) {
            setPrjError(err?.message || String(err));
          } finally {
            setPrjBusy(false);
          }
        }}
        onExecuteLoad={async (opts) => {
          setPrjError(null);
          setPrjStatus(null);
          try {
            setPrjBusy(true);
            const st = await api.projectOpen(opts.path, opts.include_results);
            await applyLoadedProjectState(st);
            setPrjModalOpen(false);
          } catch (err: any) {
            setPrjError(err?.message || String(err));
          } finally {
            setPrjBusy(false);
          }
        }}
      />

      <DoctorModal
        open={doctorOpen}
        report={doctorReport}
        fallbackHardware={state.hardware}
        provisioning={provisioning}
        provisionLogs={provisionLogs}
        onClose={() => setDoctorOpen(false)}
        onRefresh={async () => {
          const rep = await api.doctor(true);
          setDoctorReport(rep);
        }}
        onProvision={handleProvision}
      />

      <AutoPilotClosedLoopModal
        open={autoPilotOpen}
        busy={autoPilotBusy}
        state={state}
        progress={autoPilotProgress}
        result={autoPilotResult}
        errorMessage={autoPilotError}
        onClose={() => setAutoPilotOpen(false)}
        onRunAutoPilot={handleRunAutoPilot}
        onOpenHullAndRun={async (opts) => {
          const res = await api.pickFile("open_hull");
          if (res.selected) {
            const st = await api.loadHull({ path: res.selected });
            await applyLoadedProjectState(st);
            await handleRunAutoPilot(opts);
          }
        }}
        onNavigateStudio={setActiveStudio}
        onOpenPath={(p) => {
          api.openLocalPath(p);
          showToast(`Opened ${p.split(/[/\\]/).pop()}`);
        }}
        onApplyUpgrade={handleApplySystemUpgrade}
      />

      <CommandPaletteModal
        open={cmdOpen}
        onClose={() => setCmdOpen(false)}
        onSelectStudio={setActiveStudio}
        onToggleDark={() => setDarkMode((d) => !d)}
        onAction={(id) => {
          if (id === "autopilot") setAutoPilotOpen(true);
          else if (id === "synthesize") handleSynthesizeBlade();
          else if (id === "expert") setUiTier(uiTier === "guided" ? "standard" : uiTier === "standard" ? "expert" : "guided");
          else if (id === "yaml") openYamlModal();
          else if (id === "save_modal") handleProjectAction("save_modal");
          else if (id === "open_modal") handleProjectAction("open_modal");
          else if (id === "save_without_results") handleProjectAction("save_without_results");
          else if (id === "clear_results") handleProjectAction("clear_results");
          else if (id === "open_hull") handleProjectAction("open_hull");
          else if (id === "demo") handleProjectAction("demo");
          else if (id === "quad") {
            setLayoutMode((m) => (m === "quad_analytics" ? "split" : "quad_analytics"));
          } else if (id === "doctor") openDoctor();
          else if (id === "help") setHelpOpen((v) => !v);
        }}
      />
    </div>
  );
};
