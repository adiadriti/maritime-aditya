import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  FileText,
  FolderOpen,
  Link2,
  ListPlus,
  Maximize2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { getFileDownloadUrl, getFilePreviewUrl } from "../../api/client";
import {
  InspectorDetailMode,
  InspectorSubjectId,
  LiveCfdTelemetry,
  PendingEditEntry,
  ScorecardTile,
  SeaTrialReplayPayload,
  StudioId,
  StudioState,
  UiComplexityTier,
  ValidationFieldError,
  WorkspaceLayoutMode,
} from "../../types";
import { HullCommercialQualificationCard } from "./CommercialCards";
import {
  AccordionSection,
  ExpertDrawer,
  HelpIconButton,
  LinkedParamSummary,
  MicroNumberInput,
  MicroSelect,
  MicroToggle,
  Option3ProvisionsDrawer,
  ProvenanceBadge,
  ScorecardGrid,
  StatusBadge,
  resolveEffectiveScaleInfo,
  resolveStageProvenance,
  syncHelpEvent,
  syncHelpPanel,
} from "../ui/Primitives";

function switchWorkbenchTab(tabName: "Design" | "Solve" | "Review" | "Explorer"): void {
  const nav = document.querySelector('.ms-header nav[aria-label="Work modes"]');
  if (!nav) return;
  const btn = Array.from(nav.querySelectorAll("button")).find(
    (b) => (b.textContent || "").trim() === tabName
  );
  if (btn) {
    (btn as HTMLButtonElement).click();
  }
}
import { InteractiveTraceChart, MultiCurveChart, PolarWakeDiskChart } from "../charts/EngineeringCharts";

const CFD_SUBJECTS: InspectorSubjectId[] = [
  "speed_waves",
  "solver_physics",
  "resistance_results",
  "empirical_bench",
  "self_propulsion",
];

const CFD_SUBJECT_META: Record<string, { title: string; subtitle: string; helpTopicId: string }> = {
  speed_waves: {
    title: "Speed, Attitude & Sea State",
    subtitle: "Design speed (m/s | kn | Fn), squat/2-DOF motion, waves, wake disk & sweep",
    helpTopicId: "s2_speed_motion_waves",
  },
  solver_physics: {
    title: "Ansys Fluent Solver & Physics",
    subtitle: "Release target, CPU/GPU CUDA resources, turbulence/VOF numerics & queue",
    helpTopicId: "s2_solver_numerics_queue",
  },
  resistance_results: {
    title: "CFD Forces & Wake",
    subtitle: "Saved/live VOF force balance, wake disk & diagnostic figures",
    helpTopicId: "s2_analytics_results",
  },
  empirical_bench: {
    title: "Empirical Resistance Estimate",
    subtitle: "Holtrop–Mennen (1984) baseline curve & ITTC appendage screening",
    helpTopicId: "th_hydro_holtrop",
  },
  self_propulsion: {
    title: "Coupled Self-Propulsion",
    subtitle: "T2 Fast Powering screening vs T3 3D CFD actuator/sector/MRF coupling",
    helpTopicId: "s4_coupled_selfprop_spiral",
  },
};

function downloadCsvTemplate() {
  const csv = [
    "J,KT,KQ",
    "0.10,0.445,0.0645",
    "0.30,0.352,0.0528",
    "0.50,0.251,0.0398",
    "0.70,0.142,0.0254",
    "0.85,0.055,0.0138",
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "open_water_template.csv";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

const DiagnosticFigureCard: React.FC<{
  title: string;
  path: string;
  contextCaption?: string;
  onOpenPath: (p: string) => void;
}> = ({ title, path, contextCaption, onOpenPath }) => {
  const [imgState, setImgState] = useState<"loading" | "loaded" | "error">("loading");
  const [retrySeq, setRetrySeq] = useState(0);

  useEffect(() => {
    setImgState("loading");
  }, [path, retrySeq]);

  const src = `${getFilePreviewUrl(path)}&r=${retrySeq}`;

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-[12px] font-bold text-[var(--text-primary)]">{title}</span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setRetrySeq((s) => s + 1)}
            className="text-[10.5px] px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold flex items-center gap-1"
          >
            <RefreshCw className="w-3 h-3" /> Retry
          </button>
          <button
            type="button"
            onClick={() => onOpenPath(path)}
            className="text-[11px] text-sky-600 dark:text-sky-400 font-semibold flex items-center gap-1"
          >
            <ExternalLink className="w-3 h-3" /> Open Externally
          </button>
        </div>
      </div>
      {contextCaption && (
        <div className="text-[10px] font-mono tabular-nums text-[var(--text-secondary)]">
          {contextCaption}
        </div>
      )}
      <div className="text-[9.5px] font-mono text-[var(--text-muted)] truncate" title={path}>
        Source: {path}
      </div>

      {imgState === "loading" && (
        <div className="px-2 py-1 text-[10px] font-mono text-sky-700 dark:text-sky-300">
          Loading image preview…
        </div>
      )}

      {imgState === "error" ? (
        <div
          data-testid="figure-load-error"
          className="rounded border border-rose-500/40 bg-rose-500/10 p-3 space-y-2 text-[11px]"
        >
          <div className="font-bold text-rose-600 dark:text-rose-400">
            Could not load figure preview from local server.
          </div>
          <div className="text-[10px] font-mono text-[var(--text-secondary)] break-all">
            Path: {path}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setRetrySeq((s) => s + 1)}
              className="px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-[10.5px] font-bold flex items-center gap-1"
            >
              <RefreshCw className="w-3 h-3" /> Retry Preview
            </button>
            <button
              type="button"
              onClick={() => onOpenPath(path)}
              className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
            >
              <ExternalLink className="w-3 h-3" /> Open Externally
            </button>
            <button
              type="button"
              onClick={() => {
                const folderPath = path.replace(/[\\/]+$/, "").replace(/[\\/][^\\/]+$/, "") || path;
                onOpenPath(folderPath);
              }}
              className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
            >
              <FolderOpen className="w-3 h-3" /> Relink / Inspect Folder
            </button>
          </div>
        </div>
      ) : (
        <img
          src={src}
          alt={title}
          onLoad={() => setImgState("loaded")}
          onError={() => setImgState("error")}
          className="w-full rounded border border-[var(--border-subtle)]"
        />
      )}
    </div>
  );
};

export const TowTankCfdInspector: React.FC<{
  state: StudioState;
  expertMode: boolean;
  uiTier?: UiComplexityTier;
  stageMode?: "resistance" | "selfprop";
  activeSubject?: InspectorSubjectId | null;
  onSelectSubject?: (subject: InspectorSubjectId | null) => void;
  detailMode?: InspectorDetailMode;
  onDetailModeChange?: (mode: InspectorDetailMode) => void;
  workTab?: string;
  validationErrors?: ValidationFieldError[];
  pendingEdits?: Record<string, PendingEditEntry>;
  onPendingEdit?: (key: string, entry: PendingEditEntry | null) => void;
  onUndo?: () => void;
  canUndo?: boolean;
  onOpenHelp?: (topicId?: string | null, label?: string | null) => void;
  onNavigateStage?: (stage: StudioId, subject?: InspectorSubjectId) => void;
  meshPreviewOpen?: boolean;
  onPreviewPreMesh?: () => void;
  onUpdateCfd: (patch: Record<string, any>) => Promise<any> | void;
  onUpdateDomain: (patch: Record<string, any>) => Promise<any> | void;
  onPickCsv: () => void;
  onQueueAction: (patch: Record<string, any>) => void;
  onStopJob: (mode: string) => void;
  onRunCfd: (opts: { stages: string[]; dry_run: boolean; iterations?: number }) => void;
  onRunSpiral?: (mode: "surrogate_fast" | "fluent_cfd") => Promise<void>;
  onNavigateStudio?: (s: StudioId) => void;
  onOpenAutoPilot?: () => void;
  onRunChecks: () => void;
  onBuildReports: () => void;
}> = ({
  state,
  expertMode,
  uiTier = expertMode ? "expert" : "standard",
  stageMode = "resistance",
  activeSubject,
  onSelectSubject,
  detailMode,
  onDetailModeChange,
  workTab,
  validationErrors = [],
  pendingEdits = {},
  onNavigateStage,
  meshPreviewOpen = false,
  onPreviewPreMesh,
  onUpdateCfd,
  onUpdateDomain,
  onPickCsv,
  onQueueAction,
  onStopJob,
  onRunCfd,
  onRunSpiral,
  onNavigateStudio,
  onRunChecks,
  onBuildReports,
}) => {
  const cfg = state.project.cfg || {};
  const spCfg = cfg.speed || {};
  const wCfg = cfg.waves || {};
  const swCfg = cfg.sweep || {};
  const seqCfg = cfg.sequence || {};
  const pCfg = cfg.propeller || {};
  const pdCfg = cfg.propeller_design || {};
  const pwCfg = cfg.powering || {};
  const solCfg = cfg.solver || {};
  const cvCfg = solCfg.convergence || {};
  const turbIn = solCfg.inlet_turbulence || {};
  const hw = state.hardware;
  const wp = state.waves_preview;
  const extras = state.cfd_extras;

  const [showAllSections, setShowAllSections] = useState(false);
  const [dryRun, setDryRun] = useState(false);
  const [swMode, setSwMode] = useState<"range" | "list">((swCfg.speeds || []).length > 0 ? "list" : "range");
  const [swListStr, setSwListStr] = useState<string>((swCfg.speeds || []).join(", "));
  const [qKind, setQKind] = useState("single");
  const [qLabel, setQLabel] = useState("");
  const [cfdTxError, setCfdTxError] = useState<string | null>(null);
  const [cfdPendingMsg, setCfdPendingMsg] = useState<string | null>(null);
  const [dependentPosNote, setDependentPosNote] = useState<string | null>(null);
  const [selectedStages, setSelectedStages] = useState<Record<string, boolean>>({
    hydro: true,
    geometry: true,
    mesh: true,
    solve: true,
    post: true,
    report: true,
  });

  useEffect(() => {
    setShowAllSections(false);
  }, [activeSubject]);

  useEffect(() => {
    if (Array.isArray(swCfg.speeds) && swCfg.speeds.length > 0) {
      setSwListStr(swCfg.speeds.join(", "));
    }
  }, [swCfg.speeds]);

  const ansysOptions = [
    { value: "", label: `Auto (${hw.active_fluent_label || "Newest Installed"})` },
    ...hw.ansys_installations.map((inst) => ({
      value: String(inst.code),
      label: `${inst.label} (${inst.dotted})`,
    })),
    { value: "27.1", label: "Ansys 2027 R1 · needs native installation" },
    { value: "26.2", label: "Ansys 2026 R2 (26.2 Forward-Compat)" },
  ];

  const speedUnit = extras?.speed_unit || "m/s";
  const speedGiven = extras?.speed_given ?? state.hydro.speed_ms;
  const owCfg = pCfg.open_water || {};
  const owSource = String(owCfg.source || "bseries");
  const isSelfPropStage = stageMode === "selfprop" || activeSubject === "self_propulsion";
  const isQuickMode = (detailMode || (expertMode ? "all" : "essential")) === "essential" && !expertMode;
  const isAdvancedMode = !isQuickMode;
  const [spiralBusy, setSpiralBusy] = useState(false);
  const [waveDrawerOpen, setWaveDrawerOpen] = useState<boolean>(Boolean(wCfg.enabled));

  useEffect(() => {
    if (wCfg.enabled) setWaveDrawerOpen(true);
  }, [wCfg.enabled]);

  // R2 FIX: Normalize both canonical ("quasi_static_fs", "dfbi_2dof") and legacy ("quasi_static", "dfbi") values!
  const rawMotion = String(
    cfg.attitude_mode ||
      solCfg.attitude_mode ||
      (extras as any)?.raw_attitude_mode ||
      extras?.attitude_mode ||
      solCfg.motion ||
      "captive"
  ).toLowerCase();
  const attitudeMode =
    rawMotion === "quasi_static" || rawMotion === "quasi_static_fs"
      ? "quasi_static_fs"
      : rawMotion === "dfbi" || rawMotion === "dfbi_2dof"
      ? "dfbi_2dof"
      : rawMotion === "overset_6dof_urans"
      ? "overset_6dof_urans"
      : "captive";

  // R3 FIX: Read canonical backend path cfg.post.ittc78_extrapolation.form_factor_mode & extras.form_factor_mode!
  const formFactorMode = String(
    extras?.form_factor_mode ||
      cfg.post?.ittc78_extrapolation?.form_factor_mode ||
      cfg.form_factor_mode ||
      solCfg.form_factor_mode ||
      "auto"
  );

  const allowCaptiveWaves = Boolean(cfg.allow_captive_waves ?? solCfg.allow_captive_waves ?? wCfg.allow_captive_waves ?? false);
  const waveDfbiGuardTriggered = Boolean(wCfg.enabled) && attitudeMode === "captive" && !allowCaptiveWaves;
  const spiral = state.spiral;
  const cfdProv = resolveStageProvenance(state, "cfd");
  const spProv = resolveStageProvenance(state, "selfprop");

  const safeUpdateCfd = async (patch: Record<string, any>, label?: string) => {
    setCfdTxError(null);
    if (label) setCfdPendingMsg(label);
    try {
      await onUpdateCfd(patch);
    } catch (err: any) {
      setCfdTxError(err?.message || String(err));
    } finally {
      setCfdPendingMsg(null);
    }
  };

  const triggerSpiral = async (mode: "surrogate_fast" | "fluent_cfd") => {
    if (!onRunSpiral || spiralBusy) return;
    setSpiralBusy(true);
    try {
      await onRunSpiral(mode);
    } finally {
      setSpiralBusy(false);
    }
  };

  const jumpToStage = (stage: StudioId, subject?: InspectorSubjectId) => {
    if (onNavigateStage) onNavigateStage(stage, subject);
    else if (onNavigateStudio) onNavigateStudio(stage);
  };

  // Sweep bounds & live parsed preview (R3)
  const sweepUnit = String(swCfg.unit || speedUnit);
  const refSpeedInUnit =
    sweepUnit === "Fn"
      ? Math.max(0.05, Number(state.hydro.froude || 0.25))
      : sweepUnit === "kn"
      ? Math.max(0.5, Number(state.hydro.speed_kn || 10))
      : Math.max(0.2, Number(state.hydro.speed_ms || 1.5));
  const rawSwMin = swCfg.speed_min != null ? Number(swCfg.speed_min) : Number((refSpeedInUnit * 0.6).toFixed(3));
  const rawSwMax = swCfg.speed_max != null ? Number(swCfg.speed_max) : Number((refSpeedInUnit * 1.3).toFixed(3));
  const sweepOutOfScale =
    Boolean(extras?.sweep_guard_warning) ||
    rawSwMax > Math.max(4.5 * refSpeedInUnit, 45) ||
    rawSwMin > Math.max(3.5 * refSpeedInUnit, 35) ||
    rawSwMin <= 0 ||
    rawSwMax <= rawSwMin;

  const nSweepPts = Math.max(2, Math.min(20, Number(swCfg.n_speeds ?? 5)));
  const parsedSweepPoints: Array<{ idx: number; val: number; unit: string }> =
    swMode === "list"
      ? swListStr
          .split(/[,;]+/)
          .map((s) => parseFloat(s.trim()))
          .filter((v) => Number.isFinite(v) && v > 0)
          .map((v, i) => ({ idx: i + 1, val: v, unit: sweepUnit }))
      : Array.from({ length: nSweepPts }, (_, i) => {
          const frac = nSweepPts > 1 ? i / (nSweepPts - 1) : 0;
          return {
            idx: i + 1,
            val: Number((rawSwMin + frac * Math.max(0.01, rawSwMax - rawSwMin)).toFixed(3)),
            unit: sweepUnit,
          };
        });

  const fieldError = (fieldKey: string) =>
    validationErrors.find((e) => e.field === fieldKey || e.field?.endsWith(`.${fieldKey}`))?.message || null;

  const isScoped = activeSubject !== undefined && !showAllSections;
  if (isScoped && activeSubject === null) {
    return (
      <div className="space-y-3 p-1">
        <div className="rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 text-center space-y-2.5">
          <div className="text-[12.5px] font-bold text-[var(--text-primary)]">No Resistance / Powering Subject Selected</div>
          <p className="text-[11px] text-[var(--text-secondary)]">
            Select a subject in the left browser (Speed &amp; waves, Solver physics, CFD forces &amp; wake, Empirical estimate, or Self-propulsion).
          </p>
          <div className="flex flex-wrap justify-center gap-1.5">
            {CFD_SUBJECTS.map((sub) => (
              <button
                key={sub}
                type="button"
                onClick={() => onSelectSubject?.(sub)}
                className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
              >
                {CFD_SUBJECT_META[sub]?.title}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const scopedSubject = isScoped && activeSubject && CFD_SUBJECTS.includes(activeSubject) ? activeSubject : null;
  const showSpeedWavesSection = !scopedSubject || scopedSubject === "speed_waves";
  const showWakeSweepSection = !scopedSubject || scopedSubject === "speed_waves" || scopedSubject === "self_propulsion";
  const showSolverSection = !scopedSubject || scopedSubject === "solver_physics" || scopedSubject === "self_propulsion";
  const showSelfPropSection = isSelfPropStage && (!scopedSubject || scopedSubject === "self_propulsion");

  // External CSV validation (SP1)
  const csvPathStr = String(owCfg.file || "").trim();
  const csvMissingOrInvalid = owSource === "file" && (!csvPathStr || !/\.csv$/i.test(csvPathStr));

  // Speed error (P1 validation)
  const speedFieldErr = fieldError("speed") || fieldError("speed_ms");
  const scaleInfo = resolveEffectiveScaleInfo(state);
  const [preflightBusy, setPreflightBusy] = useState(false);
  const [preflightDoneAt, setPreflightDoneAt] = useState<string | null>(null);

  const handleRunPreflightClick = async () => {
    setPreflightBusy(true);
    try {
      await Promise.resolve(onRunChecks());
      setPreflightDoneAt(new Date().toLocaleTimeString());
    } finally {
      setPreflightBusy(false);
    }
  };

  const triggerEmpiricalEstimateRoute = () => {
    if (workTab === "Solve") {
      const estBtn = Array.from(document.querySelectorAll<HTMLButtonElement>(".ms-tools button")).find((b) =>
        /Estimate resistance/i.test(b.textContent || "")
      );
      if (estBtn && !estBtn.disabled) {
        estBtn.click();
        return;
      }
    }
    jumpToStage("cfd", "speed_waves");
    switchWorkbenchTab("Solve");
  };

  return (
    <div className="space-y-2.5">
      {scopedSubject && (
        <div className="rounded-lg border border-sky-500/35 bg-[var(--bg-panel)] p-2.5 space-y-1 shadow-xs">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                  {CFD_SUBJECT_META[scopedSubject]?.title || scopedSubject}
                </span>
                <ProvenanceBadge info={isSelfPropStage ? spProv : cfdProv} compact />
              </div>
              <div className="text-[10.5px] text-[var(--text-secondary)]">
                {CFD_SUBJECT_META[scopedSubject]?.subtitle}
              </div>
            </div>
            <HelpIconButton
              topicId={CFD_SUBJECT_META[scopedSubject]?.helpTopicId || "s2_speed_motion_waves"}
              label={CFD_SUBJECT_META[scopedSubject]?.title || "Resistance"}
            />
          </div>
          <div className="flex justify-end pt-1 border-t border-[var(--border-subtle)]/50">
            <button
              type="button"
              onClick={() => setShowAllSections(true)}
              className="text-[10.5px] font-semibold text-sky-600 dark:text-sky-400 hover:underline"
            >
              Show all Resistance &amp; Powering sections
            </button>
          </div>
        </div>
      )}

      {showAllSections && activeSubject && (
        <div className="px-2.5 py-1.5 rounded-md border border-sky-500/35 bg-sky-500/10 flex items-center justify-between text-[10.5px]">
          <span className="font-semibold text-sky-800 dark:text-sky-300">Showing all Resistance &amp; Powering sections</span>
          <button
            type="button"
            onClick={() => setShowAllSections(false)}
            className="font-bold text-sky-700 dark:text-sky-300 hover:underline"
          >
            Back to {CFD_SUBJECT_META[activeSubject]?.title || activeSubject}
          </button>
        </div>
      )}

      {(cfdPendingMsg || cfdTxError || Object.keys(pendingEdits).length > 0) && (
        <div className="space-y-1">
          {cfdPendingMsg && (
            <div className="px-2.5 py-1 rounded border border-sky-500/35 bg-sky-500/10 text-[10.5px] font-mono text-sky-800 dark:text-sky-300 flex items-center gap-1.5">
              <RefreshCw className="w-3 h-3 animate-spin" /> {cfdPendingMsg}
            </div>
          )}
          {cfdTxError && (
            <div role="alert" className="px-2.5 py-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-[10.5px] text-rose-600 dark:text-rose-400">
              {cfdTxError}
            </div>
          )}
        </div>
      )}

      {/* Results/Empirical quick-focus inspector cards when user clicks resistance_results or empirical_bench */}
      {(scopedSubject === "resistance_results" || scopedSubject === "empirical_bench") && (() => {
        const isEmp = scopedSubject === "empirical_bench";
        const hc = state.hydro.holtrop_curve || [];
        const empPt =
          hc.length > 0
            ? hc.reduce(
                (best, pt) =>
                  Math.abs(pt.speed_kn - state.hydro.speed_kn) < Math.abs(best.speed_kn - state.hydro.speed_kn) ? pt : best,
                hc[0]
              )
            : null;
        const hl = state.cfd_results?.headline;
        const empProv = {
          tier: "T1_EMPIRICAL",
          tierLabel: "T1 Empirical (Offline)",
          stale: false,
          staleReason: null,
          hash: cfdProv.hash,
        };
        const scaleLabel = scaleInfo.isFullScaleShip
          ? "Ship 1:1"
          : `Model 1:${Number(state.project.scale_ratio || 1).toFixed(2)}`;
        const fmtF = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(2)} kN` : `${n.toFixed(2)} N`);
        return (
          <div
            data-testid={isEmp ? "inspector-empirical-bench-card" : "inspector-resistance-results-card"}
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="font-bold text-[var(--text-primary)]">
                {isEmp ? "T1 Empirical Baseline (Holtrop–Mennen / ITTC-78)" : "T3 3D VOF CFD Results & Wake"}
              </span>
              <ProvenanceBadge info={isEmp ? empProv : cfdProv} compact />
            </div>
            <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono tabular-nums text-[var(--text-secondary)]">
              Case: {state.project.hull_name || "Workspace"} · {scaleLabel} · T = {Number(state.hydro.draft || 0).toFixed(3)} m · Rev {cfdProv.hash || "live"} ·{" "}
              {isEmp ? "Offline Pre-CFD (No Auto-Sync)" : cfdProv.stale ? "STALE (Saved Disk Visualization)" : hl ? "Saved Disk Visualization (Not Live Solver)" : "No Solved CFD Run"}
            </div>
            <div className="text-[9.5px] font-semibold text-sky-700 dark:text-sky-300 px-0.5">
              Focused single view (Quick &amp; Advanced share this summary; open Review for full charts &amp; tables).
            </div>
            {isEmp ? (
              <div className="rounded border border-emerald-500/35 bg-emerald-500/8 p-2 space-y-1 text-[10.5px]">
                <div className="font-bold text-emerald-800 dark:text-emerald-300">
                  Not CFD/RANS · 3D CFD Wake Overlay Hidden
                </div>
                <div className="font-mono tabular-nums text-[var(--text-primary)]">
                  {empPt
                    ? `Holtrop R_T = ${fmtF(Number(empPt.R_T_N))} · P_E = ${(Number(empPt.P_E_W) / 1000).toFixed(1)} kW @ ${Number(empPt.speed_kn).toFixed(2)} kn (Fn ${Number(empPt.Fn).toFixed(3)})`
                    : "Load hull & positive speed to evaluate Holtrop–Mennen baseline."}
                </div>
                <div className="text-[10px] text-[var(--text-secondary)]">
                  Holtrop–Mennen (1984) + ITTC 1+k₂ appendage screening runs offline (~0.2 s) and never overwrites or auto-syncs into 3D Fluent CFD.
                </div>
              </div>
            ) : (
              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1 text-[10.5px]">
                <div className="font-bold text-[var(--text-primary)]">
                  {hl
                    ? cfdProv.stale
                      ? "Saved CFD Visualization (STALE vs. Active Inputs)"
                      : "Saved 3D VOF CFD Result (Not Live Solver)"
                    : "No Saved 3D CFD Run on Disk"}
                </div>
                <div className="font-mono tabular-nums text-[var(--text-secondary)]">
                  {hl?.R_T_N != null
                    ? `Saved R_T = ${fmtF(Number(hl.R_T_N))} · C_T = ${Number(hl.C_T || 0).toFixed(5)} · y+ = ${Number(hl.yplus_mean || 0).toFixed(1)}`
                    : "Run Fluent in Solve or inspect T1 Empirical baseline while un-solved."}
                </div>
              </div>
            )}
            <div className="space-y-1.5">
              {isEmp && (
                <button
                  type="button"
                  onClick={triggerEmpiricalEstimateRoute}
                  className="w-full py-1.5 px-2.5 rounded-md ms-cta-execute flex items-center justify-center gap-1.5 text-[11px]"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{workTab === "Solve" && state.hydro.speed_ms > 0 ? "Estimate Resistance (T1 Empirical)" : "Go to Solve → Estimate Resistance"}</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  jumpToStage("cfd", scopedSubject);
                  switchWorkbenchTab("Review");
                }}
                className="w-full py-1.5 px-2.5 rounded-md ms-cta-nav is-primary-nav flex items-center justify-center gap-1.5 text-[11px]"
              >
                <span>{isEmp ? "Inspect Empirical Estimate in Review →" : "Inspect CFD Forces & Wake in Review →"}</span>
              </button>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={preflightBusy}
                onClick={handleRunPreflightClick}
                className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-60 text-[11px] font-semibold flex items-center justify-center gap-1"
              >
                {preflightBusy ? <RefreshCw className="w-3 h-3 animate-spin" /> : null}
                <span>{preflightBusy ? "Checking…" : "Run Preflight Checks"}</span>
              </button>
              <button
                type="button"
                onClick={() => onSelectSubject?.("speed_waves")}
                className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold"
              >
                Edit Speed &amp; Waves
              </button>
            </div>
          </div>
        );
      })()}

      {/* STAGE 4 ONLY: Step 1 — Clean Hull–Propeller Powering Balance (SP1) */}
      {showSelfPropSection && (() => {
        const hasSpiralSolved = Boolean(
          spiral &&
            spiral.available !== false &&
            String(spiral.status || "").toLowerCase() !== "idle" &&
            (spiral.converged || Number(spiral.rpm_pass2 ?? 0) > 0)
        );
        const activeSpMode = String(pCfg.model || "").toLowerCase();
        const isSpCfdFlowOnDisk = Boolean(
          state.cfd_results?.headline?.self_propulsion?.settled && !spProv.stale
        );
        return (
        <AccordionSection
          step="1"
          title="Hull–Propeller Powering Balance"
          summary={
            hasSpiralSolved
              ? `Last Eq: ${spiral?.converged ? "Yes" : "Run"} (${spProv.stale ? "Stale" : "Current"} · ${Number(spiral?.rpm_pass2 ?? 0).toFixed(0)} RPM)`
              : "Pass 1 → 2: Idle (Not Run)"
          }
          helpTopicId="s4_coupled_selfprop_spiral"
          helpText="Couple towed hull wake and resistance with the 3D propeller to compute balanced shaft speed, propulsive efficiency η_D, calm-water delivered power P_D, and service engine power P_B."
          defaultOpen
        >
          <div className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/10 flex flex-wrap items-center justify-between gap-1 text-[10px]">
            <span className="font-bold text-sky-800 dark:text-sky-300">T2 Surrogate / Screening (Fast Powering — NOT 3D CFD)</span>
            <span className="font-mono tabular-nums text-[var(--text-muted)]">
              Rev: {spProv.hash || "live"} · {spProv.stale ? "STALE" : "Current"}
            </span>
          </div>

          <div className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[10px] text-[var(--text-secondary)] space-y-0.5">
            <div>
              <strong className="text-[var(--text-primary)]">3D Flowfield Source:</strong>{" "}
              {isSpCfdFlowOnDisk
                ? "Coupled Self-Prop VOF (flowfield_selfprop.npz)"
                : state.cfd_results?.available
                ? "Towed-wake fallback (flowfield.npz — nominal bare-hull wake; no coupled self-prop VOF on disk)"
                : "No 3D VOF flowfield on disk (T2 analytical wake screening)"}
            </div>
            <div className="text-[9.5px] text-[var(--text-muted)]">
              Coupling mode: <span className="font-mono">{activeSpMode || "disk"}</span> · Saved 3D visualization is not a live solver run.
            </div>
          </div>

          <div className="text-[10px] text-[var(--text-secondary)] leading-snug px-1">
            <b>T2 Fast Powering</b> iterates 2-pass wake/thrust coupling analytically (~3 s, no Fluent). For <b>T3 3D VOF CFD</b>, use either the 2-Pass Spiral or Pipeline Stages under Step 3.
          </div>

          <button
            type="button"
            disabled={spiralBusy}
            onClick={() => triggerSpiral("surrogate_fast")}
            data-testid="selfprop-run-fast-powering-btn"
            className="w-full py-2 px-2.5 rounded-md ms-cta-execute font-bold text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
          >
            {spiralBusy ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>Run Fast Powering (~3 s · T2 Estimate)</span>
          </button>

          <div className="grid grid-cols-2 gap-2 pt-0.5">
            <MicroNumberInput
              label="Sea Margin [%]"
              value={Number((100 * Number(pdCfg.sea_margin ?? 0.15)).toFixed(1))}
              step={1}
              min={0}
              max={50}
              onChange={(v) =>
                onUpdateDomain({ propeller_design: { sea_margin: Number((Math.max(0, v) / 100).toFixed(4)) } })
              }
            />
            <MicroNumberInput
              label="Shaft Eff. η_S [%]"
              value={Number((100 * Number(pdCfg.shaft_efficiency ?? 0.98)).toFixed(1))}
              step={0.5}
              min={85}
              max={100}
              onChange={(v) =>
                onUpdateDomain({
                  propeller_design: { shaft_efficiency: Number((Math.min(100, Math.max(80, v)) / 100).toFixed(4)) },
                })
              }
            />
          </div>

          {spiral && (
            <div className={`rounded-md border p-2 space-y-1 text-[10.5px] font-mono tabular-nums ${
              !hasSpiralSolved
                ? "border-[var(--border-subtle)] bg-[var(--bg-card)]/70"
                : spProv.stale
                ? "border-amber-500/45 bg-amber-500/8"
                : "border-emerald-500/35 bg-[var(--bg-card)]/70"
            }`}>
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span className="font-sans font-bold text-[var(--text-primary)]">
                  Pass 1 → Pass 2 Balance (T2 Screening)
                </span>
                <span
                  className={`px-1.5 py-0.2 rounded text-[9.5px] font-bold ${
                    !hasSpiralSolved
                      ? "bg-slate-500/15 text-[var(--text-secondary)]"
                      : spProv.stale
                      ? "bg-amber-500/20 text-amber-900 dark:text-amber-300"
                      : spiral.converged
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                  }`}
                >
                  {!hasSpiralSolved
                    ? "Idle · Not Run Yet"
                    : spiral.converged
                    ? spProv.stale
                      ? "Last Equilibrium: Yes (Stale — re-run required)"
                      : "Equilibrium: Yes (Current)"
                    : spiral.status || "Evaluated"}
                </span>
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)] font-sans">
                Rev: <span className="font-mono">{spProv.hash || "live"}</span> ·{" "}
                {!hasSpiralSolved
                  ? "Pass 1 → Pass 2 has not been executed in this workspace (any Stage 4 'Matched' badge reflects commercial/analytical powering until Fast Powering or 2-Pass CFD runs)."
                  : spProv.stale
                  ? spProv.staleReason || "Hull, speed, or propulsor inputs changed since last equilibrium; re-run required."
                  : "Matches current hull, speed & propulsor revision."}
              </div>
              <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[10px]">
                <div className="flex justify-between">
                  <span className="text-[var(--text-muted)] font-sans">Wake w_TS</span>
                  <strong>{hasSpiralSolved ? Number(spiral.w_eff_pass2 ?? 0).toFixed(3) : "—"}</strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-muted)] font-sans">Thrust Ded. t</span>
                  <strong>{hasSpiralSolved ? Number(spiral.t_pass2 ?? 0).toFixed(3) : "—"}</strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-muted)] font-sans">Shaft Speed</span>
                  <strong>{hasSpiralSolved ? `${Number(spiral.rpm_pass2 ?? 0).toFixed(1)} RPM` : "—"}</strong>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-muted)] font-sans">ΔRPM</span>
                  <span className={hasSpiralSolved ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}>
                    {hasSpiralSolved ? `${Number(spiral.delta_rpm_pct ?? 0).toFixed(2)}%` : "—"}
                  </span>
                </div>
              </div>
            </div>
          )}

          {onNavigateStudio && (
            <button
              type="button"
              onClick={() => jumpToStage("dynamics", "maneuvering_turning")}
              className="w-full py-1.5 px-2.5 rounded-md ms-cta-nav text-[11px] flex items-center justify-center gap-1.5"
            >
              <span>Continue to 5 · Ship Dynamics (Sea Trials)</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </AccordionSection>
        );
      })()}

      {/* STAGE 2 ONLY: Clean Speed, Attitude & Sea-State Setup */}
      {!isSelfPropStage && showSpeedWavesSection && (() => {
        const srLam = Math.max(1, Number(scaleInfo.activeScaleRatio || state.project.scale_ratio || 1));
        const shipVKn = Number(state.commercial?.scale_regime?.ship?.V_kn ?? (scaleInfo.isFullScaleShip ? state.hydro.speed_kn : state.hydro.speed_kn * Math.sqrt(srLam)));
        const modelVMs = Number(state.hydro.speed_ms || 0);
        const modelVKn = Number(state.hydro.speed_kn || 0);
        const draftDisplay = `${state.hydro.draft.toFixed(3)} m`;
        const draftExactTitle = `Exact draft: ${state.hydro.draft} m`;
        return (
        <AccordionSection
          step="1"
          title={isQuickMode ? "Operating Point & Sea-State" : "Speed, Squat & Sea State"}
          summary={
            Number(state.hydro.speed_ms || 0) <= 0.005
              ? "0.0 kn Bollard"
              : wCfg.enabled
              ? `Waves · ${state.hydro.speed_kn.toFixed(1)} kn`
              : `Calm · ${state.hydro.speed_kn.toFixed(1)} kn`
          }
          helpTopicId="s2_speed_motion_waves"
          helpText="Specify speed in m/s, knots, or Froude number Fn (set 0 for static bollard pull); select single-mesh hydrostatic squat or 2-DOF DFBI heave/pitch; and toggle Open-Channel Stokes-5 or JONSWAP waves."
          defaultOpen
        >
          <LinkedParamSummary
            label={scaleInfo.isFullScaleShip ? "Ship Speed & Scale (1:1)" : `Shared Speed & Scale (1:${srLam.toFixed(0)})`}
            value={
              scaleInfo.isFullScaleShip
                ? `${scaleInfo.speedLabel} ${modelVMs.toFixed(3)} m/s (${shipVKn.toFixed(2)} kn) · Fn ${state.hydro.froude.toFixed(3)} · T=${draftDisplay} (Trim ${Number(state.hydro.trim_deg || 0).toFixed(2)}°)`
                : `Model ${modelVMs.toFixed(3)} m/s (${modelVKn.toFixed(3)} kn) ↔ Ship ${shipVKn.toFixed(2)} kn · Fn ${state.hydro.froude.toFixed(3)} · T=${draftDisplay} (Trim ${Number(state.hydro.trim_deg || 0).toFixed(2)}°)`
            }
            sourceLabel="Hull → Flow direction"
            helpText={`Shared cfg.speed (${scaleInfo.operatingPointNote}). ${draftExactTitle}.`}
            onJumpToOwner={() => jumpToStage("hull", "flow_direction")}
          />

          <div className="auto-grid-inputs-compact">
            <MicroNumberInput
              fieldId="speed.value"
              label="Speed (0=Bollard)"
              value={Number(Number(speedGiven).toFixed(4))}
              step={speedUnit === "Fn" ? 0.02 : 0.2}
              min={0}
              error={speedFieldErr}
              boundsHint={`${scaleInfo.speedLabel} (${scaleInfo.givenScaleTag})`}
              onChange={(v) => safeUpdateCfd({ speed: { value: v, unit: speedUnit } }, "Updating speed…")}
            />
            <MicroSelect
              label="Unit"
              value={speedUnit}
              options={[
                { value: "m/s", label: "m/s" },
                { value: "kn", label: "Knots [kn]" },
                { value: "Fn", label: "Froude [Fn]" },
              ]}
              onChange={(u) => safeUpdateCfd({ speed: { unit: u } }, "Converting speed unit…")}
            />
            <MicroSelect
              label="Given For"
              value={scaleInfo.effectiveAtScale}
              disabled={speedUnit === "Fn" || scaleInfo.isFullScaleShip}
              options={[
                { value: "model", label: "Model" },
                { value: "ship", label: "Ship" },
              ]}
              onChange={(v) => safeUpdateCfd({ speed: { at_scale: v } })}
            />
          </div>
          <div className="text-[9.5px] text-[var(--text-muted)] px-0.5 leading-snug" title={draftExactTitle}>
            Active input: <strong className="text-[var(--text-secondary)]">{scaleInfo.speedLabel}</strong> ({scaleInfo.givenScaleTag}) · Draft <span className="font-mono">{draftDisplay}</span>. Changing Unit converts display only; changing physical Speed marks Resistance &amp; Self-propulsion STALE.
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[10px]">
              <span className="text-[var(--text-muted)]">Persisted Motion Mode:</span>
              <span className="font-mono font-bold text-sky-700 dark:text-sky-300">{attitudeMode}</span>
            </div>
            <MicroSelect
              label="Hull Squat & Motion"
              value={attitudeMode}
              options={[
                { value: "quasi_static_fs", label: "Quasi-Static Sinkage & Trim (Squat)" },
                { value: "dfbi_2dof", label: "2-DOF Free Heave & Pitch (DFBI)" },
                { value: "captive", label: "Captive (Fixed Attitude)" },
                { value: "overset_6dof_urans", label: "6-DOF Overset URANS" },
              ]}
              onChange={(v) =>
                safeUpdateCfd(
                  {
                    attitude_mode: v,
                    solver: {
                      motion: v,
                    },
                  },
                  `Setting motion mode to ${v}…`
                )
              }
            />
          </div>

          {/* Incident Sea-State Waves Toggle + Conditional Wave Controls (R2) */}
          <div
            onPointerDown={(e) =>
              syncHelpEvent(e, "s2_open_channel_waves", "Studio 2 · Open-Channel Incident Waves & WMO Sea States")
            }
            className="rounded-md border border-sky-500/25 bg-[var(--bg-card)]/45 p-2 space-y-2"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5 px-1">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                Wave Condition Summary
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold ${
                    wCfg.enabled
                      ? "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "bg-slate-500/12 text-[var(--text-secondary)]"
                  }`}
                >
                  {wCfg.enabled
                    ? `Waves ON · H=${Number(wCfg.wave_height_m ?? 0.06).toFixed(2)} m, T=${Number(wCfg.wave_period_s ?? 1.25).toFixed(2)} s`
                    : "Calm Water (No Incident Waves)"}
                </span>
                <button
                  type="button"
                  onClick={() => setWaveDrawerOpen((v) => !v)}
                  className="text-[10px] font-semibold text-sky-600 dark:text-sky-400 hover:underline"
                >
                  {waveDrawerOpen ? "Compact" : "Wave Presets ▾"}
                </button>
              </div>
            </div>
            <div className="flex items-start justify-between gap-1.5">
              <div className="flex-1 min-w-0">
                <MicroToggle
                  label="Sea-State Waves"
                  sub={wCfg.enabled ? "Stokes-5 / JONSWAP active" : "Calm water (toggle for incident waves)"}
                  checked={Boolean(wCfg.enabled)}
                  onChange={(on) => safeUpdateCfd({ waves: { enabled: on } })}
                />
              </div>
              <HelpIconButton topicId="s2_open_channel_waves" label="Open-Channel Incident Waves & WMO Presets" />
            </div>

            {(waveDrawerOpen || wCfg.enabled) && (
              <div className="flex flex-wrap gap-1">
                {[
                  { id: "ss3_slight", label: "SS 3" },
                  { id: "ss4_moderate", label: "SS 4" },
                  { id: "ss5_rough", label: "SS 5" },
                  { id: "ss6_very_rough", label: "SS 6" },
                  { id: "reg_res_10L", label: "λ=1.0L" },
                ].map((prBtn) => {
                  const activePr = Boolean(wCfg.enabled) && String(wCfg.preset_id || "") === prBtn.id;
                  return (
                    <button
                      key={prBtn.id}
                      type="button"
                      onClick={() => safeUpdateCfd({ waves: { enabled: true, preset_id: prBtn.id } })}
                      className={`px-2 py-0.5 rounded border text-[10px] font-bold transition-colors ${
                        activePr
                          ? "bg-sky-600 text-white border-sky-500 shadow-xs"
                          : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
                      }`}
                    >
                      {prBtn.label}
                    </button>
                  );
                })}
                {wCfg.enabled && (
                  <button
                    type="button"
                    onClick={() => safeUpdateCfd({ waves: { enabled: false } })}
                    className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-muted)]"
                  >
                    Calm
                  </button>
                )}
              </div>
            )}

            {waveDfbiGuardTriggered && (
              <div className="p-2 rounded bg-amber-500/15 border border-amber-500/45 text-[10.5px] space-y-1.5">
                <div className="font-bold text-amber-800 dark:text-amber-200 flex items-center gap-1">
                  <ShieldAlert className="w-3.5 h-3.5 shrink-0 text-amber-500" />
                  <span>ITTC Wave-DFBI Guard</span>
                </div>
                <div className="text-[var(--text-secondary)] leading-snug">
                  Enable 2-DOF Free Heave &amp; Pitch for accurate added wave resistance R_AW.
                </div>
                <button
                  type="button"
                  onClick={() =>
                    safeUpdateCfd(
                      {
                        attitude_mode: "dfbi_2dof",
                        solver: { motion: "dfbi_2dof" },
                      },
                      "Enabling 2-DOF Heave & Pitch…"
                    )
                  }
                  className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10px]"
                >
                  Enable 2-DOF Heave &amp; Pitch
                </button>
              </div>
            )}

            {wCfg.enabled && (
              <div className="space-y-2 pt-1.5 border-t border-[var(--border-subtle)]/60">
                <MicroSelect
                  label="Wave Spectrum"
                  value={String(wCfg.spectrum || "regular_stokes5")}
                  options={[
                    { value: "regular_stokes5", label: "5th-Order Stokes Regular" },
                    { value: "irregular_jonswap", label: "JONSWAP Irregular" },
                    { value: "irregular_pm", label: "Pierson–Moskowitz" },
                  ]}
                  onChange={(v) => safeUpdateCfd({ waves: { spectrum: v } })}
                />
                <div className="grid grid-cols-2 gap-2">
                  <MicroNumberInput
                    label={wCfg.spectrum === "regular_stokes5" ? "Wave Height H [m]" : "Sig. Height H_s [m]"}
                    value={Number(wCfg.wave_height_m ?? 0.06)}
                    step={0.02}
                    min={0.001}
                    onChange={(v) => safeUpdateCfd({ waves: { wave_height_m: v } })}
                  />
                  <MicroNumberInput
                    label={wCfg.spectrum === "regular_stokes5" ? "Wave Period T [s]" : "Peak Period T_p [s]"}
                    value={Number(wCfg.wave_period_s ?? 1.25)}
                    step={0.1}
                    min={0.1}
                    onChange={(v) => safeUpdateCfd({ waves: { wave_period_s: v } })}
                  />
                </div>
                {wp.wavelength_m !== undefined && (
                  <div className="px-2 py-1.5 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] space-y-0.5">
                    <div className="flex flex-wrap items-center justify-between gap-1">
                      <span className="font-bold text-sky-800 dark:text-sky-300">
                        Incident-Wave Screening Estimate (STAWAVE-2, not VOF CFD)
                      </span>
                      {cfdProv.stale && (
                        <span className="px-1 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono font-bold text-[9px]">
                          STALE CFD
                        </span>
                      )}
                    </div>
                    <div className="font-mono text-[var(--text-secondary)]">
                      λ = {wp.wavelength_m} m ({wp.wavelength_over_L}×L) · Est. R_AW ≈{" "}
                      <strong>{wp.added_resistance_est_N} N</strong>
                    </div>
                    <div className="text-[9.5px] text-[var(--text-muted)]">
                      Limits: head-seas strip approximation (β_w=180°); steepness H/λ &gt; 1/7 risks wave breaking.
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Progressive Disclosure: Empirical Assumptions (1+k, Appendages), Bollard & Sequence (R3) */}
          <details className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 text-[11px]" open={formFactorMode === "prohaska" || isAdvancedMode}>
            <summary className="cursor-pointer list-none px-2.5 py-1.5 font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center justify-between select-none">
              <span>+ Empirical Assumptions · Form Factor (1+k): {formFactorMode}</span>
              <span className="text-[10px] font-mono text-[var(--text-muted)]">▾</span>
            </summary>
            <div className="p-2.5 pt-1.5 border-t border-[var(--border-subtle)]/60 space-y-2">
              <MicroSelect
                label="ITTC Form Factor (1+k) Method"
                value={formFactorMode}
                options={[
                  { value: "auto", label: "Auto (Naval Transom Guard / Holtrop)" },
                  { value: "prohaska", label: "Prohaska Low-Fn Regression" },
                  { value: "double_body_cfd", label: "3D Double-Body Viscous CFD" },
                  { value: "naval_transom_k0", label: "Naval Wetted-Transom Guard (k = 0)" },
                  { value: "holtrop", label: "Holtrop–Mennen 1984" },
                ]}
                onChange={(v) => safeUpdateCfd({ form_factor_mode: v }, `Setting form factor mode to ${v}…`)}
              />
              {formFactorMode === "prohaska" && (
                <div className="px-2 py-1 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] text-[var(--text-secondary)]">
                  Prohaska active: requires <strong>≥ 2 low-Fn sweep points in Fn 0.10–0.22</strong> to regress C_T / C_F0 vs Fn⁴ / C_F0.
                </div>
              )}
              <LinkedParamSummary
                label="Appendage Drag Basis"
                value={
                  state.appendages?.enabled
                    ? `ITTC 1+k2 Appendage Suite ON (${state.appendages?.rudder_enabled ? "Rudders" : "No Rudders"})`
                    : "Bare Hull (Empirical Appendages OFF)"
                }
                sourceLabel="Hull → Appendages"
                helpText="Empirical ITTC (1+k2) appendage drag applies to T1 Holtrop/extrapolation estimates; 3D Fluent CFD meshes only geometry present in the hull CAD (no auto-sync)."
                onJumpToOwner={() => jumpToStage("hull", "appendages")}
              />
              <MicroToggle
                label="Coarse-to-Fine Mesh Sequence"
                checked={Boolean(seqCfg.enabled)}
                disabled={Boolean(swCfg.enabled)}
                onChange={(on) => safeUpdateCfd({ sequence: { enabled: on } })}
              />
              <div className="pt-1 border-t border-[var(--border-subtle)]/50">
                <button
                  type="button"
                  onClick={() => safeUpdateCfd({ speed: { value: 0, unit: speedUnit } })}
                  className={`w-full py-1 px-2 rounded border font-mono text-[10.5px] font-semibold ${
                    Number(speedGiven) <= 1e-4
                      ? "bg-teal-600 text-white border-teal-500"
                      : "bg-[var(--bg-panel)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  Set 0 kn Static Bollard (J = 0)
                </button>
              </div>
            </div>
          </details>

          <button
            type="button"
            onClick={() => onRunCfd({ stages: ["hydro", "geometry", "mesh", "solve", "post", "report"], dry_run: dryRun })}
            className="w-full py-2 px-2.5 rounded-md ms-cta-execute text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>Run Towed Resistance &amp; Wake (T3 Fluent CFD)</span>
          </button>

          {onNavigateStudio && (
            <button
              type="button"
              onClick={() => jumpToStage("propulsor", "propulsor")}
              className="w-full py-1.5 px-2.5 rounded-md ms-cta-nav text-[11px] flex items-center justify-center gap-1.5"
            >
              <span>Continue to 3 · Propulsor</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </AccordionSection>
        );
      })()}

      {/* 2. Stage 2 Nominal Wake Disk & Sweep OR Stage 4 Rotor Position & Coupling Model */}
      {showWakeSweepSection && (
        <AccordionSection
          step="2"
          title={isSelfPropStage ? "Rotor & Coupling" : "Wake Disk & Sweep"}
          summary={
            pCfg.enabled && (pCfg.model === "mrf_blade" || pCfg.model === "mrf")
              ? "3D Blade MRF"
              : pCfg.enabled &&
                (pCfg.model === "azimuthal_rans_bem" ||
                  (pCfg.model === "disk" && pCfg.coupling_scheme === "azimuthal_rans_bem"))
              ? "RANS–BEM"
              : pCfg.enabled && pCfg.model === "disk"
              ? "SFC Disk"
              : pCfg.enabled
              ? "Wake Disk"
              : "Bare Hull"
          }
          helpTopicId={isSelfPropStage ? "s4_coupled_selfprop_spiral" : "s2_selfprop_sweep"}
          helpText={
            isSelfPropStage
              ? "Choose Self-Propelled VOF Actuator Disk (ITTC SFC point), 2-Way Azimuthal RANS–BEM Sector Disk, or Full 3D Blade-Behind-Hull MRF VOF to compute w_TS, t, η_H, η_R, η_D, P_D, and P_B."
              : "Sample the 3-component tilted stern nominal wake field (u_x, u_t, u_r) on the propeller plane during Pass-1 towed VOF, and configure multi-speed resistance sweeps."
          }
          defaultOpen={scopedSubject === "self_propulsion"}
        >
          {/* Anchored container so toggling bare_towed never shifts surrounding controls (R3) */}
          <div className="min-h-[56px]">
            <MicroSelect
              label={isSelfPropStage ? "Coupled Self-Propulsion Model" : "Pass-1 Wake Sampling Mode"}
              value={
                pCfg.enabled && (pCfg.model === "mrf_blade" || pCfg.model === "mrf")
                  ? isSelfPropStage
                    ? "mrf_blade"
                    : "wake_only"
                  : pCfg.enabled &&
                    (pCfg.model === "azimuthal_rans_bem" ||
                      (pCfg.model === "disk" && pCfg.coupling_scheme === "azimuthal_rans_bem"))
                  ? isSelfPropStage
                    ? "azimuthal_rans_bem"
                    : "wake_only"
                  : pCfg.enabled && pCfg.model === "disk"
                  ? isSelfPropStage
                    ? "self_propelled"
                    : "wake_only"
                  : pCfg.enabled
                  ? "wake_only"
                  : "bare_towed"
              }
              options={
                isSelfPropStage
                  ? [
                      { value: "self_propelled", label: "Self-Propelled VOF Actuator Disk (ITTC SFC Point)" },
                      { value: "azimuthal_rans_bem", label: "2-Way Azimuthal RANS–BEM Sector Disk (θ, r)" },
                      { value: "mrf_blade", label: "Full 3D Blade-Behind-Hull MRF VOF (Rotating Rotor)" },
                      { value: "wake_only", label: "Nominal Wake Sampling Disk Only" },
                    ]
                  : [
                      { value: "wake_only", label: "Towed Hull + 3-Comp Nominal Wake Disk (u_x, u_t, u_r)" },
                      { value: "bare_towed", label: "Bare-Hull Towed Resistance Only (No Wake Disk)" },
                    ]
              }
              onChange={(mode) => {
                if (mode === "bare_towed") {
                  onUpdateDomain({ propeller: { enabled: false, model: "none", coupling_scheme: null } });
                } else if (mode === "wake_only") {
                  onUpdateDomain({ propeller: { enabled: true, model: "none", coupling_scheme: null } });
                } else if (mode === "azimuthal_rans_bem") {
                  const isSingle = !["twin", "quad"].includes(String(pCfg.arrangement || "single"));
                  const curSym = String(state.project.cfg?.domain?.symmetry || "half");
                  onUpdateDomain({
                    propeller: { enabled: true, model: "disk", coupling_scheme: "azimuthal_rans_bem" },
                    ...(isSingle && curSym === "half" ? { symmetry: "full" } : {}),
                  });
                } else if (mode === "mrf_blade") {
                  const isSingle = !["twin", "quad"].includes(String(pCfg.arrangement || "single"));
                  const curSym = String(state.project.cfg?.domain?.symmetry || "half");
                  onUpdateDomain({
                    propeller: { enabled: true, model: "mrf_blade", coupling_scheme: null },
                    ...(isSingle && curSym === "half" ? { symmetry: "full" } : {}),
                  });
                } else {
                  const isSingle = !["twin", "quad"].includes(String(pCfg.arrangement || "single"));
                  const curSym = String(state.project.cfg?.domain?.symmetry || "half");
                  onUpdateDomain({
                    propeller: { enabled: true, model: "disk", coupling_scheme: "sfc_disk" },
                    ...(isSingle && curSym === "half" ? { symmetry: "full" } : {}),
                  });
                }
              }}
            />
          </div>

          {/* SP1 Fidelity Comparison Table */}
          {isSelfPropStage && (
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1 text-[9.5px]">
              <div className="font-bold text-[var(--text-primary)]">Coupling Model Fidelity Comparison</div>
              <div className="grid grid-cols-4 gap-1 font-mono text-[var(--text-muted)] border-b border-[var(--border-subtle)] pb-0.5">
                <span>Model</span>
                <span>Inputs</span>
                <span>Outputs</span>
                <span>Runtime</span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                <span className="font-semibold">SFC Disk</span>
                <span>OW curve</span>
                <span>w, t, η_D</span>
                <span>~20–40 min</span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                <span className="font-semibold">RANS–BEM</span>
                <span>Blade G(r)</span>
                <span>3D θ-wake</span>
                <span>~45–90 min</span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                <span className="font-semibold">Full 3D MRF</span>
                <span>Blade CAD</span>
                <span>Blade Q/T/η_R</span>
                <span>~2–5 hr</span>
              </div>
            </div>
          )}

          {!isSelfPropStage && onNavigateStudio && (
            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)]/70 p-2 space-y-1.5">
              <div className="text-[10px] text-[var(--text-secondary)] leading-snug">
                <b>Wake Transfer:</b> Sends Pass-1 towed 3D nominal wake <span className="font-mono">(u_x, u_t, u_r)</span> at the stern disk plane to Stage 3 propulsor design.
              </div>
              <button
                type="button"
                onClick={() => jumpToStage("propulsor", "propulsor")}
                className="w-full py-1.5 px-2.5 rounded-md ms-cta-nav text-[11px] flex items-center justify-center gap-1.5"
              >
                <span>Send Nominal Wake to 3 · Propulsor</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {isSelfPropStage && (
            <LinkedParamSummary
              label="Self-Prop Disk vs. Nominal Wake Disk"
              value={
                pCfg.enabled && (pCfg.model === "disk" || pCfg.model === "mrf_blade" || pCfg.model === "mrf")
                  ? `Self-Prop Disk Active (${pCfg.model === "mrf_blade" || pCfg.model === "mrf" ? "3D MRF Rotor" : pCfg.coupling_scheme || "SFC Disk"}) — solves propeller thrust induction & thrust deduction t`
                  : "Nominal Wake Disk Only (towed hull without thrust induction — yields w_n)"
              }
              sourceLabel="Resistance → Wake Disk"
              helpText="Pass-1 Nominal Wake samples undisturbed towed flow (w_n) behind the bare hull; Pass-2 Self-Prop Disk injects active thrust/torque or 3D MRF rotation to determine w_TS, t, and η_R."
              onJumpToOwner={() => jumpToStage("cfd", "speed_waves")}
            />
          )}

          {/* SP1 FIX: "Configured" instead of "Active" */}
          {pCfg.enabled && (pCfg.model === "mrf_blade" || pCfg.model === "mrf") && (
            <div className="px-2.5 py-1.5 rounded-md bg-sky-500/12 border border-sky-500/35 text-[10.5px] leading-snug text-[var(--text-secondary)]">
              <span className="font-bold text-sky-700 dark:text-sky-300">
                Full 3D Blade-Behind-Hull MRF Configured (not running):
              </span>{" "}
              Embeds the watertight 3D propeller solid + conformal MRF cell zone (<span className="font-mono">fluid_prop_mrf</span> &amp;{" "}
              <span className="font-mono">rotor_wall</span>) at the stern, driving shaft <span className="font-mono">ω = 2πn</span> when Fluent CFD is launched.
            </div>
          )}

          {/* Stern Propeller Plane Position (x, y, z), Diameter D (R1 Cross-linked) */}
          {pCfg.enabled && (() => {
            const ps = extras?.propeller_summary;
            const dOverlay = state.scene_overlays?.propeller_disks?.[0];
            const px = Number(ps?.x_cfd ?? dOverlay?.cfd?.[0] ?? pCfg.x ?? 0);
            const py = Number(ps?.y_cfd ?? Math.abs(Number(dOverlay?.cfd?.[1] ?? pCfg.y ?? 0)));
            const pz = Number(ps?.z_cfd ?? dOverlay?.cfd?.[2] ?? pCfg.z ?? -0.08);
            const pDiam = Number(ps?.diameter_m ?? dOverlay?.diameter ?? pCfg.diameter ?? 0.13);
            const pHubR = Number(ps?.hub_ratio ?? pCfg.hub_ratio ?? 0.18);
            const immM = Number(ps?.immersion_m ?? -pz);
            const tipSubMm = Number(ps?.tip_submergence_m ?? immM - 0.5 * pDiam) * 1000;
            const rawDiskArr = String(pCfg.arrangement || ps?.arrangement || "single");
            const isTwinDisk = rawDiskArr === "twin" || rawDiskArr === "triple" || rawDiskArr === "quad";
            const lamScale = Math.max(1, Number(state.project.scale_ratio || 1));
            const isFullScaleMode = state.commercial?.scale_regime?.mode === "full_scale";
            return (
              <div className="rounded-md border border-amber-500/40 bg-amber-500/6 p-2.5 space-y-2">
                <LinkedParamSummary
                  label="Physical Wake Disk & Propeller Plane"
                  value={
                    lamScale > 1.02
                      ? `Model D=${(isFullScaleMode ? pDiam / lamScale : pDiam).toFixed(3)} m · Ship D=${(isFullScaleMode ? pDiam : pDiam * lamScale).toFixed(3)} m (λ=${lamScale.toFixed(2)})`
                      : `D=${pDiam.toFixed(3)} m · h=${immM.toFixed(3)} m (1:1)`
                  }
                  sourceLabel="Hull → Propeller & Flow direction"
                  helpText="Physical coordinates (+x Aft, z=0 WL) align with Hull → Flow direction and Hull → Propeller."
                  onJumpToOwner={() => jumpToStage("hull", "propeller")}
                />
                <div className="ms-ref-stack">
                  <span className="text-[11px] font-bold text-[var(--text-primary)]">
                    Stern Propeller Position (+x Aft, z = 0 WL)
                  </span>
                  <div className="ms-ref-stack-actions">
                    <button
                      type="button"
                      onClick={() => jumpToStage("hull", "propeller")}
                      className="px-1.5 py-0.5 rounded border border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300 text-[9.5px] font-semibold flex items-center gap-0.5"
                      title="Open shared Propeller definition in 1 · Hull"
                    >
                      <Link2 className="w-2.5 h-2.5" /> Hull → Propeller
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setDependentPosNote("Auto Stern reset x, y, z and D to hull-aperture fit.");
                        onUpdateDomain({ propeller: { reset_auto: true } });
                      }}
                      title="Reset stern disk center (x, y, z) and diameter D to automatic hull-aperture fit"
                      className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold flex items-center gap-1"
                    >
                      <RotateCcw className="w-2.5 h-2.5" /> Auto Stern
                    </button>
                  </div>
                </div>

                <div className="text-[9.5px] font-semibold text-sky-700 dark:text-sky-300">
                  Shared with 1 · Hull → Propeller &amp; 4 · Self-Propulsion Rotor
                </div>

                {dependentPosNote && (
                  <div className="px-2 py-1 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] text-sky-800 dark:text-sky-300">
                    {dependentPosNote}
                  </div>
                )}

                <div className="px-2 py-1.5 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] font-mono text-[10.5px] space-y-0.5">
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span className="text-[var(--text-secondary)]">
                      CFD (x, y, z):{" "}
                      <strong className="text-[var(--text-primary)]">
                        ({px >= 0 ? `+${px.toFixed(3)}` : px.toFixed(3)}, {isTwinDisk ? `±${py.toFixed(3)}` : py.toFixed(3)}, {pz.toFixed(3)}) m
                      </strong>
                    </span>
                    <span
                      className={`px-1.5 py-0.2 rounded text-[9.5px] font-bold ${
                        tipSubMm >= 0
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                      }`}
                    >
                      {tipSubMm >= 0 ? `Tip +${tipSubMm.toFixed(1)} mm below WL` : `Tip ${tipSubMm.toFixed(1)} mm (Pierces WL!)`}
                    </span>
                  </div>
                  <div className="text-[10px] text-[var(--text-muted)]">
                    D = {pDiam.toFixed(3)} m · Immersion h = {immM.toFixed(3)} m
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <MicroSelect
                    label="Shaft Arrangement"
                    value={rawDiskArr}
                    options={[
                      { value: "single", label: "Single Centerline (1)" },
                      { value: "twin", label: "Twin Mirrored (2)" },
                      { value: "triple", label: "Triple Center + Wings (3)" },
                      { value: "quad", label: "Quad Inner + Outer (4)" },
                    ]}
                    onChange={(v) =>
                      onUpdateDomain({
                        propeller: {
                          arrangement: v,
                          n_propellers: v === "quad" ? 4 : v === "triple" ? 3 : v === "twin" ? 2 : 1,
                        },
                      })
                    }
                  />
                  <MicroNumberInput
                    label="Hub Ratio d_h/D"
                    value={Number(pHubR.toFixed(3))}
                    step={0.01}
                    min={0.05}
                    max={0.5}
                    onChange={(v) => onUpdateDomain({ propeller: { hub_ratio: v } })}
                  />
                </div>

                <div className="auto-grid-inputs-compact">
                  <MicroNumberInput
                    label="x Aft [m]"
                    value={Number(px.toFixed(4))}
                    step={0.02}
                    onChange={(v) => {
                      setDependentPosNote(
                        "Moving x in stern aperture can auto-fit dependent z immersion & max clearance D when placement='auto'."
                      );
                      onUpdateDomain({ propeller: { x: v } });
                    }}
                  />
                  <MicroNumberInput
                    label="y Offset [m]"
                    value={Number(py.toFixed(4))}
                    step={0.02}
                    disabled={!isTwinDisk}
                    onChange={(v) => onUpdateDomain({ propeller: { y: v } })}
                  />
                  <MicroNumberInput
                    label="z WL [m]"
                    value={Number(pz.toFixed(4))}
                    step={0.01}
                    onChange={(v) => onUpdateDomain({ propeller: { z: v } })}
                  />
                  <MicroNumberInput
                    label="Diam. D [m]"
                    value={Number(pDiam.toFixed(4))}
                    step={0.01}
                    min={0.01}
                    onChange={(v) => onUpdateDomain({ propeller: { diameter: v } })}
                  />
                </div>
              </div>
            );
          })()}

          {isSelfPropStage && pCfg.enabled && (pCfg.model === "disk" || pCfg.model === "mrf_blade" || pCfg.model === "mrf") && (
            <div className="space-y-2">
              <MicroSelect
                label="Open-Water Curve Source"
                value={owSource}
                options={[
                  { value: "synthesized_blade", label: "Synthesized 3D Blade (Custom Radial G(r))" },
                  { value: "bseries", label: "Wageningen B-Series Polynomial" },
                  { value: "file", label: "External J, KT, KQ CSV File" },
                ]}
                onChange={(v) =>
                  onUpdateDomain({
                    propeller: { open_water: { ...owCfg, source: v } },
                  })
                }
              />
              {owSource === "synthesized_blade" && (
                <div className="space-y-1">
                  <MicroToggle
                    label="Auto-Run Open-Water 3D MRF After Blade Synthesis"
                    sub="Calibrate K_T(J), K_Q(J) via PyFluent 3D MRF before hull self-propulsion"
                    checked={Boolean(pdCfg.auto_openwater_mrf ?? false)}
                    onChange={(on) => onUpdateDomain({ propeller_design: { auto_openwater_mrf: on } })}
                  />
                  <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] text-[var(--text-muted)]">
                    {pdCfg.auto_openwater_mrf
                      ? "Consequence: Re-synthesizing Stage 3 blade will automatically launch a licensed Fluent 3D MRF open-water sweep before Pass-2 powering."
                      : "Manual MRF: Uses Stage 3 BEM open-water curves until you explicitly trigger Fluent 3D MRF in Propulsor → Open-water & MRF."}
                  </div>
                </div>
              )}

              {owSource === "file" && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      readOnly
                      value={csvPathStr}
                      placeholder="Choose J, KT, KQ CSV…"
                      className="flex-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1 text-[11px] font-mono truncate"
                    />
                    <button
                      type="button"
                      onClick={onPickCsv}
                      title="Browse CSV file"
                      className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px]"
                    >
                      <FolderOpen className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={downloadCsvTemplate}
                      title="Download sample J, KT, KQ CSV template"
                      className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                    >
                      <Download className="w-3 h-3 text-sky-500" /> Template
                    </button>
                  </div>
                  {csvMissingOrInvalid && (
                    <div className="px-2 py-1 rounded border border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-800 dark:text-amber-300">
                      Select a valid <code>.csv</code> file with columns <code>J, KT, KQ</code> before running CFD or powering.
                    </div>
                  )}
                </div>
              )}

              <ExpertDrawer title="B-Series Parameters & Powering Margins" helpTopicId="s2_selfprop_sweep" expertMode={expertMode}>
                <div className="grid grid-cols-3 gap-1.5">
                  <MicroNumberInput
                    label="Blades Z"
                    value={Number(owCfg.Z ?? 4)}
                    step={1}
                    min={2}
                    max={7}
                    onChange={(v) => onUpdateDomain({ tpl_keys: { "propeller.open_water.Z": Math.round(v) } })}
                  />
                  <MicroNumberInput
                    label="AE / A0"
                    value={Number(owCfg.AE_A0 ?? 0.55)}
                    step={0.02}
                    min={0.3}
                    max={1.05}
                    onChange={(v) => onUpdateDomain({ tpl_keys: { "propeller.open_water.AE_A0": v } })}
                  />
                  <MicroNumberInput
                    label="P / D"
                    value={Number(owCfg.P_D ?? 0.95)}
                    step={0.02}
                    min={0.5}
                    max={1.4}
                    onChange={(v) => onUpdateDomain({ tpl_keys: { "propeller.open_water.P_D": v } })}
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <MicroSelect
                    label="Propeller Update Policy"
                    value={String(pwCfg.propeller_update || "after_bare_hull")}
                    options={[
                      { value: "synthesized_blade", label: "Synthesized 3D Blade" },
                      { value: "after_bare_hull", label: "Auto B-Series After Bare Hull" },
                      { value: "given", label: "Keep Configured OW Curve" },
                    ]}
                    onChange={(v) => onUpdateDomain({ powering: { propeller_update: v } })}
                  />
                  <MicroSelect
                    label="Cavitation Criterion"
                    value={String(pdCfg.cavitation_line || "burrill_merchant")}
                    options={[
                      { value: "burrill_merchant", label: "Burrill Merchant (5%)" },
                      { value: "burrill_naval", label: "Burrill Naval/Patrol" },
                      { value: "keller", label: "Keller Minimum Area" },
                    ]}
                    onChange={(v) => onUpdateDomain({ propeller_design: { cavitation_line: v } })}
                  />
                </div>
              </ExpertDrawer>
            </div>
          )}

          {/* Speed Sweep (Range + Custom Comma List) with Bounds Guard & Preview (R3) */}
          {!isSelfPropStage && (
            <div className="pt-1 border-t border-[var(--border-subtle)]/60 space-y-2">
              <MicroToggle
                label="Multi-Speed Resistance Sweep"
                sub="Solve full resistance curve on one top-speed mesh"
                checked={Boolean(swCfg.enabled)}
                onChange={(on) => safeUpdateCfd({ sweep: { enabled: on } })}
              />
              {swCfg.enabled && (
                <>
                  <div className="px-2 py-1.5 rounded border border-sky-500/30 bg-sky-500/8 text-[10px] text-[var(--text-secondary)] space-y-0.5">
                    <div>
                      <strong className="text-[var(--text-primary)]">Sweep Cost &amp; Prereqs:</strong>{" "}
                      Solves {parsedSweepPoints.length} speeds sequentially on 1 shared top-speed mesh (~{parsedSweepPoints.length}× single-speed solve time; skips remeshing).
                    </div>
                    <div className="text-[9.5px] text-[var(--text-muted)]">
                      Prereq: bounds must bracket design speed; Prohaska 1+k requires ≥ 2 points in Fn 0.10–0.22.
                    </div>
                  </div>
                  {(extras?.sweep_guard_warning || sweepOutOfScale) && (
                    <div className="rounded border border-amber-500/45 bg-amber-500/12 p-2 space-y-1 text-[10px]">
                      <div className="font-bold text-amber-800 dark:text-amber-300 flex items-center gap-1">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        <span>Sweep Bounds Scale Check</span>
                      </div>
                      <div className="text-[var(--text-secondary)]">
                        {extras?.sweep_guard_warning ||
                          `Bounds (${rawSwMin}–${rawSwMax} ${sweepUnit}) appear out of scale relative to design speed (${refSpeedInUnit.toFixed(2)} ${sweepUnit}).`}
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          safeUpdateCfd({
                            sweep: {
                              speed_min: Number((refSpeedInUnit * 0.6).toFixed(3)),
                              speed_max: Number((refSpeedInUnit * 1.25).toFixed(3)),
                              n_speeds: 5,
                              speeds: [],
                            },
                          })
                        }
                        className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold"
                      >
                        Reset Sweep Around Design Speed
                      </button>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <MicroSelect
                      label="Sweep Unit"
                      value={sweepUnit}
                      options={[
                        { value: "m/s", label: "m/s" },
                        { value: "kn", label: "Knots [kn]" },
                        { value: "Fn", label: "Froude [Fn]" },
                      ]}
                      onChange={(v) => safeUpdateCfd({ sweep: { unit: v } })}
                    />
                    <MicroSelect
                      label="Definition"
                      value={swMode}
                      options={[
                        { value: "range", label: "Min / Max / Points" },
                        { value: "list", label: "Custom Speed List" },
                      ]}
                      onChange={(v) => {
                        const nextM = v as "range" | "list";
                        setSwMode(nextM);
                        if (nextM === "range") safeUpdateCfd({ sweep: { speeds: [] } });
                      }}
                    />
                  </div>

                  {swMode === "range" ? (
                    <div className="grid grid-cols-3 gap-1.5">
                      <MicroNumberInput
                        label="V_min"
                        value={rawSwMin}
                        step={0.1}
                        min={0.01}
                        max={60}
                        onChange={(v) => safeUpdateCfd({ sweep: { speed_min: v, speeds: [] } })}
                      />
                      <MicroNumberInput
                        label="V_max"
                        value={rawSwMax}
                        step={0.1}
                        min={0.02}
                        max={60}
                        onChange={(v) => safeUpdateCfd({ sweep: { speed_max: v, speeds: [] } })}
                      />
                      <MicroNumberInput
                        label="Points"
                        value={Number(swCfg.n_speeds ?? 5)}
                        step={1}
                        min={2}
                        max={40}
                        onChange={(v) => safeUpdateCfd({ sweep: { n_speeds: Math.round(v), speeds: [] } })}
                      />
                    </div>
                  ) : (
                    <label className="flex flex-col gap-1">
                      <span className="text-[11px] text-[var(--text-muted)]">Comma-Separated Speeds [{sweepUnit}]</span>
                      <input
                        type="text"
                        value={swListStr}
                        placeholder="e.g. 1.0, 1.2, 1.452, 1.6"
                        onChange={(e) => setSwListStr(e.target.value)}
                        onBlur={() => safeUpdateCfd({ sweep: { speeds_str: swListStr } })}
                        onKeyDown={(e) => e.key === "Enter" && safeUpdateCfd({ sweep: { speeds_str: swListStr } })}
                        className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1 text-[11.5px] font-mono outline-none"
                      />
                    </label>
                  )}

                  {/* Live Parsed Sweep Preview */}
                  {parsedSweepPoints.length > 0 && (
                    <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono text-[var(--text-secondary)]">
                      Preview ({parsedSweepPoints.length} pts):{" "}
                      {parsedSweepPoints.map((pt) => pt.val).join(", ")} {sweepUnit}
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <MicroNumberInput
                      label="Iters / Speed (0=Default)"
                      value={Number(swCfg.iterations_per_speed ?? 0)}
                      step={100}
                      min={0}
                      onChange={(v) => safeUpdateCfd({ sweep: { iterations_per_speed: v > 0 ? Math.round(v) : null } })}
                    />
                    <div className="flex items-end">
                      <button
                        type="button"
                        disabled={sweepOutOfScale}
                        onClick={() => onRunCfd({ stages: ["sweep", "report"], dry_run: dryRun })}
                        className="w-full py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold"
                      >
                        Sweep Existing Mesh
                      </button>
                    </div>
                  </div>
                  <MicroToggle
                    label="Include Exact Design Speed in Sweep"
                    checked={swCfg.include_design_speed !== false}
                    onChange={(on) => safeUpdateCfd({ sweep: { include_design_speed: on } })}
                  />
                </>
              )}
            </div>
          )}
        </AccordionSection>
      )}

      {/* 3. Solver, GPU Info, Campaign/Checkpoint Clarity & Queue */}
      {showSolverSection && (
        <AccordionSection
          step="3"
          title={isSelfPropStage ? "Full Ansys Fluent Self-Propulsion CFD" : "Ansys Fluent Solver & Queue"}
          summary={`${solCfg.gpu && hw.gpu.available ? "GPU" : `${solCfg.processor_count ?? 4} CPU`} · ${solCfg.iterations ?? 3000} it`}
          helpTopicId="s2_solver_numerics_queue"
          helpText="Full Fluent VOF solver controls, turbulence/discretization/URF numerics, convergence auto-stop criteria, Continue Solve, and the overnight multi-run batch queue."
          defaultOpen={Boolean(state.jobs.active) || scopedSubject === "solver_physics"}
          forceOpen={state.jobs.active ? true : undefined}
        >
          {/* Tier Distinction & Resource Sharing Clarity */}
          <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/70 p-2 space-y-1 text-[10px]">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span className="font-bold text-[var(--text-primary)]">
                {isSelfPropStage ? "T2 Surrogate vs. T3 Coupled Fluent CFD" : "T1 Empirical vs. T3 3D VOF CFD"}
              </span>
              <span className="font-mono text-[9.5px] text-sky-700 dark:text-sky-300 font-semibold">
                {isQuickMode ? "Quick View" : "Advanced Numerics"}
              </span>
            </div>
            <div className="text-[var(--text-secondary)] leading-snug">
              {isSelfPropStage ? (
                <>
                  <b>Shared Resources:</b> CPU MPI cores, Ansys release &amp; GPU settings are shared with <b>2 · Resistance</b>.{" "}
                  <b>Independent Run Scope:</b> Pass-2 coupled runs execute in <span className="font-mono">{state.project.work_dir.split(/[/\\]/).pop()}</span> and require matching hull/propulsor revision checkpoints.
                </>
              ) : (
                <>
                  <b>T1 Empirical (Toolbar: Estimate resistance):</b> Offline Holtrop–Mennen + ITTC (~0.2 s, no license).{" "}
                  <b>T3 3D VOF CFD (Run Fluent):</b> Licensed Ansys Fluent poly-hexcore RANS + free-surface VOF &amp; wake disk.
                </>
              )}
            </div>
          </div>

          {isSelfPropStage && (
            <div className="space-y-1.5 rounded border border-emerald-500/35 bg-emerald-500/10 p-2">
              <div className="text-[10px]">
                <strong className="text-emerald-700 dark:text-emerald-300">Scope 1 · Automated 2-Pass Spiral (Fluent):</strong>{" "}
                Runs Pass-1 nominal bare-hull wake, re-synthesizes propulsor, then runs Pass-2 coupled self-propulsion in <span className="font-mono break-all">{state.project.work_dir}</span>.
              </div>
              <button
                type="button"
                disabled={spiralBusy || csvMissingOrInvalid}
                onClick={() => triggerSpiral("fluent_cfd")}
                className="w-full py-1.5 px-2.5 rounded-md ms-cta-execute is-secondary-exec text-[11px] flex items-center justify-center gap-1.5"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>Run 3D CFD Self-Propulsion (2-Pass Fluent)</span>
              </button>
            </div>
          )}

          {/* Requested vs Effective GPU/CPU Resources */}
          <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-2 space-y-1.5">
            <div className="space-y-0.5 text-[10px] px-1">
              <div className="font-semibold text-[var(--text-secondary)] whitespace-normal break-words">
                Requested: <span className="font-mono text-[var(--text-primary)]">{solCfg.gpu ? "CUDA GPU" : `${solCfg.processor_count ?? 4} CPU MPI`}</span>
              </div>
              <div className="font-semibold text-[var(--text-secondary)] whitespace-normal break-words">
                Effective:{" "}
                <span className="font-mono text-sky-700 dark:text-sky-300 whitespace-normal break-words" title={hw.gpu.label || undefined}>
                  {solCfg.gpu && hw.gpu.available
                    ? `GPU (${hw.gpu.label})`
                    : `${solCfg.processor_count ?? 4} / ${hw.cpu_count} CPU Cores${solCfg.gpu && !hw.gpu.available ? " (GPU Fallback)" : ""}`}
                </span>
              </div>
            </div>
            <MicroToggle
              label="NVIDIA CUDA / RTX GPU Acceleration"
              sub={
                hw.gpu.available
                  ? `${(Number(hw.gpu.vram_mib || 0) / 1024).toFixed(1)} GB VRAM · Auto CPU fallback if exceeded`
                  : "No CUDA GPU detected — auto CPU MPI fallback"
              }
              checked={Boolean(solCfg.gpu)}
              disabled={!hw.gpu.available && !solCfg.gpu}
              onChange={(on) => safeUpdateCfd({ solver: { gpu: on } })}
            />
            {hw.gpu.available && hw.gpu.label && (
              <div className="text-[10px] font-mono text-[var(--text-primary)] px-1 whitespace-normal break-words leading-snug">
                Device: {hw.gpu.label} ({(Number(hw.gpu.vram_mib || 0) / 1024).toFixed(1)} GB VRAM)
              </div>
            )}
            <div className="text-[9.5px] text-[var(--text-muted)] px-1 whitespace-normal break-words leading-snug">
              {hw.gpu.available
                ? "Requires Ansys Fluent GPU Solver license & native VOF/poly-hexcore compatibility; automatically falls back to CPU MPI if unsupported or VRAM exceeded."
                : "GPU acceleration disabled: no compatible NVIDIA CUDA device reported by workstation diagnostics (CPU MPI fallback active)."}
            </div>
          </div>

          {isQuickMode && (
            <div className="rounded border border-sky-500/25 bg-sky-500/8 px-2.5 py-1.5 ms-ref-stack text-[10px]">
              <div className="text-[var(--text-secondary)] space-y-0.5 whitespace-normal break-words">
                <div>
                  <b>Numerics:</b> {String(solCfg.turbulence_model || "sst").toUpperCase()} · VOF {String(solCfg.vof_scheme || "compressive")} · {solCfg.processor_count ?? 4} MPI · {solCfg.iterations ?? 3000} it
                </div>
                <div>
                  <b>Auto-Stop:</b> {String(cvCfg.stop_on || "engineering")} · Band ≤ {Number(cvCfg.tolerance_pct ?? 0.5)}% ({Number(cvCfg.window ?? 250)} it, min {Number(cvCfg.min_iterations ?? 400)}) · Res ≤ {Number(cvCfg.residual_target ?? 0.001)}
                </div>
              </div>
              {onDetailModeChange && (
                <div className="ms-ref-stack-actions">
                  <button
                    type="button"
                    onClick={() => onDetailModeChange("all")}
                    className="text-sky-700 dark:text-sky-300 font-bold hover:underline"
                  >
                    Customize Numerics &amp; Auto-Stop in Advanced →
                  </button>
                </div>
              )}
            </div>
          )}

          {isAdvancedMode && uiTier !== "guided" && (
            <>
              <MicroSelect
                label="Ansys Release Target (2024 .. 2027+)"
                value={String(solCfg.product_version || "")}
                options={ansysOptions}
                onChange={(v) => safeUpdateCfd({ solver: { product_version: v || null } })}
              />

              <div className="auto-grid-inputs">
                <MicroNumberInput
                  label="Solver MPI Cores"
                  value={Number(solCfg.processor_count ?? 4)}
                  step={2}
                  min={1}
                  max={512}
                  onChange={(v) => safeUpdateCfd({ solver: { processor_count: Math.round(v) } })}
                />
                <MicroNumberInput
                  label="Max Iterations"
                  value={Number(solCfg.iterations ?? 3000)}
                  step={250}
                  min={10}
                  max={200000}
                  onChange={(v) => safeUpdateCfd({ solver: { iterations: Math.round(v) } })}
                />
              </div>

              <MicroToggle
                label="Dry-Run Pipeline Verification"
                sub="Validate hydrostatics, geometry & script generation (no Fluent license checkout)"
                checked={dryRun}
                onChange={setDryRun}
              />

              <div className="flex flex-wrap gap-1 pt-0.5">
                {["hydro", "geometry", "mesh", "solve", "post", "report"].map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setSelectedStages((prev) => ({ ...prev, [st]: !prev[st] }))}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono capitalize border ${
                      selectedStages[st]
                        ? "bg-adriti-navy text-white border-adriti-navy dark:bg-sky-600 dark:border-sky-500"
                        : "bg-[var(--bg-card)] text-[var(--text-muted)] border-[var(--border-subtle)]"
                    }`}
                  >
                    {st}
                  </button>
                ))}
              </div>
            </>
          )}

          <div className="grid grid-cols-3 gap-1.5 pt-0.5">
            {onPreviewPreMesh && (
              <button
                type="button"
                onClick={onPreviewPreMesh}
                title="Preview 3D Poly-Hexcore, BOI & y+ Prism mesh sizing before launching Fluent Meshing (no license used)"
                className={`py-1.5 px-2 rounded-md border text-[11px] font-bold flex items-center justify-center gap-1 transition-colors ${
                  meshPreviewOpen
                    ? "bg-sky-600 text-white border-sky-500"
                    : "border-sky-500/50 bg-sky-500/12 hover:bg-sky-500/20 text-sky-800 dark:text-sky-300"
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>{meshPreviewOpen ? "Hide Mesh" : "Preview Mesh"}</span>
              </button>
            )}
            <button
              type="button"
              disabled={preflightBusy}
              aria-busy={preflightBusy}
              onClick={handleRunPreflightClick}
              title="Run non-Fluent ITTC & domain preflight checks"
              className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-60 text-[11px] font-semibold flex items-center justify-center gap-1"
            >
              {preflightBusy ? <RefreshCw className="w-3 h-3 animate-spin" /> : null}
              <span>{preflightBusy ? "Checking…" : "Preflight"}</span>
            </button>
            <button
              type="button"
              disabled={!state.cfd_results.available}
              title={
                state.cfd_results.available
                  ? "Rebuild HTML, PDF & Word engineering reports from solved CFD data"
                  : "Solve or load a CFD run first to build reports"
              }
              onClick={onBuildReports}
              className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[11px] font-semibold flex items-center justify-center gap-1"
            >
              <FileText className="w-3.5 h-3.5 text-amber-500" /> Reports
            </button>
          </div>

          {preflightBusy ? (
            <div
              role="status"
              data-testid="solver-preflight-running"
              className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/12 text-sky-800 dark:text-sky-300 font-mono text-[10px] flex items-center gap-1.5"
            >
              <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
              <span>Evaluating preflight suite (hydrostatics, domain, mesh &amp; solver checks)…</span>
            </div>
          ) : preflightDoneAt ? (
            <div
              role="status"
              data-testid="solver-preflight-complete"
              className="px-2 py-1 rounded border border-emerald-500/35 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300 font-mono text-[10px] flex items-center justify-between gap-1.5"
            >
              <span>Preflight checks completed ({preflightDoneAt}) — inspect bottom Checks dock.</span>
            </div>
          ) : null}

          {Boolean(swCfg.enabled) && sweepOutOfScale && (
            <div className="px-2 py-1 rounded border border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-800 dark:text-amber-300">
              Launch blocked: Multi-Speed Sweep bounds ({rawSwMin}–{rawSwMax} {sweepUnit}) are out of scale for this vessel. Click &ldquo;Reset Sweep Around Design Speed&rdquo; above first.
            </div>
          )}

          {isSelfPropStage && (
            <div className="text-[9.5px] text-[var(--text-muted)] px-0.5 leading-snug">
              <strong>Scope 2 · Direct Pipeline Stages:</strong> Executes the selected stages (
              <span className="font-mono">
                {Object.entries(selectedStages).filter(([, on]) => on).map(([k]) => k).join(" → ")}
              </span>
              ) using your configured coupling model and solver numerics{dryRun ? " (dry-run)" : ""}.
            </div>
          )}
          <button
            type="button"
            disabled={csvMissingOrInvalid || (Boolean(swCfg.enabled) && sweepOutOfScale)}
            onClick={() => {
              const stages = Object.entries(selectedStages)
                .filter(([, on]) => on)
                .map(([k]) => k);
              if (swCfg.enabled && stages.includes("solve") && !stages.includes("sweep")) {
                stages.splice(stages.indexOf("solve"), 1, "sweep");
              } else if (seqCfg.enabled && !swCfg.enabled && stages.includes("solve")) {
                onRunCfd({ stages: ["hydro", "check", "sequence", "report"], dry_run: dryRun });
                return;
              }
              onRunCfd({ stages, dry_run: dryRun });
            }}
            className="w-full py-2 rounded-md ms-cta-execute text-[12px] flex items-center justify-center gap-1.5 shadow-sm"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>
              {dryRun
                ? "Run Dry-Run Pipeline (No Fluent)"
                : isSelfPropStage
                ? "Launch Coupled Self-Propulsion Run (Fluent)"
                : "Launch Towed Resistance & Wake Run (Fluent)"}
            </span>
          </button>

          {state.jobs.active && (
            <div className="rounded-md border border-amber-500/45 bg-amber-500/8 p-2 space-y-1.5">
              <div className="flex items-center justify-between text-[10.5px]">
                <span className="font-bold text-amber-700 dark:text-amber-300 flex items-center gap-1 truncate">
                  <Activity className="w-3 h-3 animate-pulse shrink-0" />
                  <span className="truncate">
                    {state.jobs.stop_requested
                      ? `Stop Queued (${state.jobs.stop_requested})…`
                      : `Active: ${state.jobs.active.title}`}
                  </span>
                </span>
                {state.jobs.progress?.iteration && (
                  <span className="font-mono text-[10px] text-[var(--text-secondary)] shrink-0">
                    Iter {state.jobs.progress.iteration}
                    {state.jobs.progress.iterations ? `/${state.jobs.progress.iterations}` : ""}
                  </span>
                )}
              </div>
              <button
                type="button"
                disabled={state.jobs.stop_requested === "save"}
                onClick={() => onStopJob("save")}
                title="Interrupt Fluent cleanly at end of current iteration, write .cas.h5/.dat.h5, and run 3D Post-Processing + Reports"
                className="w-full py-1.5 px-2 rounded bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-[11.5px] font-bold flex items-center justify-center gap-1.5 shadow-xs"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>
                  {state.jobs.stop_requested === "save"
                    ? "Finishing Iteration → Saving & Post…"
                    : `Stop & Save (${state.jobs.active.title})`}
                </span>
              </button>
              <div className="grid grid-cols-3 gap-1">
                <button
                  type="button"
                  onClick={() => onStopJob("stage")}
                  className="py-1 px-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold"
                >
                  Finish Stage
                </button>
                <button
                  type="button"
                  onClick={() => onStopJob("discard")}
                  className="py-1 px-1.5 rounded border border-amber-500/40 bg-amber-500/10 hover:bg-amber-500/20 text-amber-800 dark:text-amber-300 text-[10px] font-semibold"
                >
                  Stop &amp; Discard
                </button>
                <button
                  type="button"
                  onClick={() => onStopJob("terminate_discard")}
                  className="py-1 px-1.5 rounded bg-red-600 hover:bg-red-500 text-white text-[10px] font-bold"
                >
                  Force Kill
                </button>
              </div>
            </div>
          )}

          {/* Checkpoint & Resume identity clarity (SP1) */}
          <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-2 space-y-1.5 text-[10px]">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[var(--text-primary)]">Solver Checkpoint Resume</span>
              <span className="font-mono text-[var(--text-muted)]">
                {extras?.continue_available ? `Ready in ${state.project.work_dir.split(/[/\\]/).pop()}` : "No .cas.h5/.dat.h5 checkpoint"}
              </span>
            </div>
            {isSelfPropStage ? (
              <div className="grid grid-cols-2 gap-1.5 items-end">
                <MicroNumberInput
                  label="Continue Solve (+Iters)"
                  value={Number(solCfg.continue_iterations ?? 500)}
                  step={100}
                  min={50}
                  onChange={(v) => safeUpdateCfd({ solver: { continue_iterations: Math.round(v) } })}
                />
                <button
                  type="button"
                  disabled={!extras?.continue_available}
                  onClick={() => onRunCfd({ stages: ["continue", "post", "report"], dry_run: dryRun })}
                  className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold"
                >
                  Resume Checkpoint
                </button>
              </div>
            ) : (
              <p className="text-[10.5px] text-[var(--text-secondary)]">
                Open <b>Jobs</b> below the viewport to verify a resistance checkpoint and resume from it.
              </p>
            )}
          </div>

          <ExpertDrawer
            title="Advanced Fluent Turbulence, VOF & URFs"
            helpTopicId="s2_solver_advanced_numerics"
            expertMode={expertMode || isAdvancedMode}
            summary={String(solCfg.turbulence_model || "sst").toUpperCase()}
          >
            <div className="auto-grid-inputs">
              <MicroNumberInput
                label="Pseudo Time-Scale"
                value={Number(solCfg.time_scale_factor ?? 1.0)}
                step={0.1}
                min={0.01}
                max={10}
                onChange={(v) => safeUpdateCfd({ solver: { time_scale_factor: v } })}
              />
              <MicroSelect
                label="Solver Precision"
                value={String(solCfg.precision || "double")}
                options={[
                  { value: "double", label: "Double Precision" },
                  { value: "single", label: "Single Precision" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { precision: v } })}
              />
              <MicroNumberInput
                label="Autosave Every (0=Off)"
                value={Number(solCfg.autosave_every ?? 0)}
                step={100}
                min={0}
                onChange={(v) => safeUpdateCfd({ solver: { autosave_every: Math.round(v) } })}
              />
              <MicroSelect
                label="Turbulence Model"
                value={String(solCfg.turbulence_model || "sst")}
                options={[
                  { value: "sst", label: "k-ω SST" },
                  { value: "k-omega-geko", label: "k-ω GEKO" },
                  { value: "k-omega-bsl", label: "k-ω BSL" },
                  { value: "k-epsilon-realizable", label: "Realizable k-ε" },
                  { value: "spalart-allmaras", label: "Spalart–Allmaras" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { turbulence_model: v } })}
              />
              <MicroSelect
                label="Wall Treatment"
                value={String(solCfg.wall_treatment || "default")}
                options={[
                  { value: "default", label: "Default" },
                  { value: "enhanced-wall-treatment", label: "Enhanced Wall" },
                  { value: "scalable-wall-functions", label: "Scalable Wall Fn" },
                  { value: "menter-lechner", label: "Menter–Lechner" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { wall_treatment: v } })}
              />
              <MicroSelect
                label="VOF Scheme"
                value={String(solCfg.vof_scheme || "compressive")}
                options={[
                  { value: "compressive", label: "Compressive" },
                  { value: "modified-hric", label: "Modified HRIC" },
                  { value: "hric", label: "HRIC" },
                  { value: "second-order-upwind", label: "2nd-Order Upwind" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { vof_scheme: v } })}
              />
              <MicroSelect
                label="Interface Modeling"
                value={String(solCfg.interface_type || "sharp")}
                options={[
                  { value: "sharp", label: "Sharp" },
                  { value: "sharp/dispersed", label: "Sharp / Dispersed" },
                  { value: "dispersed", label: "Dispersed" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { interface_type: v } })}
              />
              <MicroSelect
                label="Pressure Scheme"
                value={String(solCfg.pressure_scheme || "modified-body-force-weighted")}
                options={[
                  { value: "modified-body-force-weighted", label: "Mod. Body-Force" },
                  { value: "body-force-weighted", label: "Body-Force Weighted" },
                  { value: "presto!", label: "PRESTO!" },
                  { value: "second-order", label: "Second-Order" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { pressure_scheme: v } })}
              />
              <MicroSelect
                label="Momentum Scheme"
                value={String(solCfg.momentum_scheme || "second-order-upwind")}
                options={[
                  { value: "second-order-upwind", label: "2nd-Order Upwind" },
                  { value: "bounded-central-differencing", label: "Bounded Central" },
                  { value: "quick", label: "QUICK" },
                  { value: "first-order-upwind", label: "1st-Order Upwind" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { momentum_scheme: v } })}
              />
              <MicroSelect
                label="Gradient Scheme"
                value={String(solCfg.gradient_scheme || "least-square-cell-based")}
                options={[
                  { value: "least-square-cell-based", label: "Least-Squares Cell" },
                  { value: "green-gauss-node-based", label: "Green–Gauss Node" },
                  { value: "green-gauss-cell-based", label: "Green–Gauss Cell" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { gradient_scheme: v } })}
              />
            </div>

            <MicroToggle
              label="Show Fluent Window While Running (GUI)"
              checked={String(solCfg.ui_mode || "") === "gui"}
              onChange={(on) => safeUpdateCfd({ solver: { ui_mode: on ? "gui" : "hidden" } })}
            />
            <MicroToggle
              label="Auto-Retry Blow-Up at 0.5× Time-Scale"
              checked={solCfg.retry_on_blowup !== false}
              onChange={(on) => safeUpdateCfd({ solver: { retry_on_blowup: on } })}
            />
            <MicroToggle
              label="Interfacial Anti-Diffusion"
              checked={solCfg.anti_diffusion !== false}
              onChange={(on) => safeUpdateCfd({ solver: { anti_diffusion: on } })}
            />
            <MicroToggle
              label="Free-Surface Turbulence Damping"
              checked={solCfg.turbulence_damping !== false}
              onChange={(on) => safeUpdateCfd({ solver: { turbulence_damping: on } })}
            />
            <MicroToggle
              label="Curvature Correction"
              checked={Boolean(solCfg.curvature_correction)}
              onChange={(on) => safeUpdateCfd({ solver: { curvature_correction: on } })}
            />

            <div className="grid grid-cols-3 gap-1.5">
              <MicroNumberInput
                label="URF Pressure"
                value={Number(solCfg.urf_pressure ?? 0.5)}
                step={0.05}
                min={0.05}
                max={1.0}
                onChange={(v) => safeUpdateCfd({ solver: { urf_pressure: v } })}
              />
              <MicroNumberInput
                label="URF Momentum"
                value={Number(solCfg.urf_momentum ?? 0.5)}
                step={0.05}
                min={0.05}
                max={1.0}
                onChange={(v) => safeUpdateCfd({ solver: { urf_momentum: v } })}
              />
              <MicroNumberInput
                label="URF VOF"
                value={Number(solCfg.urf_volume_fraction ?? 0.5)}
                step={0.05}
                min={0.05}
                max={1.0}
                onChange={(v) => safeUpdateCfd({ solver: { urf_volume_fraction: v } })}
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <MicroNumberInput
                label="Inlet Turb. Intensity"
                value={Number(turbIn.intensity ?? 0.02)}
                step={0.005}
                min={0.001}
                max={0.5}
                onChange={(v) => safeUpdateCfd({ solver: { inlet_turbulence: { intensity: v } } })}
              />
              <MicroNumberInput
                label="Turb. Length [×L]"
                value={Number(turbIn.length_scale_L ?? 0.01)}
                step={0.005}
                min={0.001}
                max={1.0}
                onChange={(v) => safeUpdateCfd({ solver: { inlet_turbulence: { length_scale_L: v } } })}
              />
            </div>

            <button
              type="button"
              onClick={() => safeUpdateCfd({ solver: { reset_advanced: true } })}
              className="w-full py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[11px] font-medium flex items-center justify-center gap-1"
            >
              <RotateCcw className="w-3 h-3" /> Reset Fluent Workshop Defaults
            </button>
          </ExpertDrawer>

          <ExpertDrawer
            title="Convergence Marks & Auto-Stop"
            helpTopicId="s2_solver_advanced_numerics"
            expertMode={expertMode || isAdvancedMode}
            summary={String(cvCfg.stop_on || "engineering")}
          >
            <MicroSelect
              label="Auto-Stop Policy"
              value={String(cvCfg.stop_on || "engineering")}
              options={[
                { value: "both", label: "Stop When Both Num + Eng Converged" },
                { value: "engineering", label: "Stop on Engineering Drag Band" },
                { value: "numerical", label: "Stop on Scaled Residuals" },
                { value: "never", label: "Run Full Max Iterations" },
              ]}
              onChange={(v) => safeUpdateCfd({ solver: { convergence: { stop_on: v } } })}
            />
            <div className="grid grid-cols-2 gap-2">
              <MicroNumberInput
                label="Residual Target"
                value={Number(cvCfg.residual_target ?? 0.001)}
                step={0.0005}
                min={1e-8}
                onChange={(v) => safeUpdateCfd({ solver: { convergence: { residual_target: v } } })}
              />
              <MicroSelect
                label="Eng. Quantity"
                value={String(cvCfg.quantity || "cd_drag")}
                options={[
                  { value: "cd_drag", label: "C_D Total Drag" },
                  { value: "rt_drag_force", label: "R_T Drag Force" },
                  { value: "cf_friction", label: "C_F Friction" },
                  { value: "cz_vertical", label: "C_Z Heave" },
                  { value: "cm_pitch", label: "C_M Pitch" },
                ]}
                onChange={(v) => safeUpdateCfd({ solver: { convergence: { quantity: v } } })}
              />
              <MicroNumberInput
                label="Window [Iters]"
                value={Number(cvCfg.window ?? 250)}
                step={50}
                min={10}
                onChange={(v) => safeUpdateCfd({ solver: { convergence: { window: Math.round(v) } } })}
              />
              <MicroNumberInput
                label="Band Tolerance"
                value={Number(cvCfg.tolerance_pct ?? 0.5)}
                step={0.1}
                min={0.01}
                unit="%"
                onChange={(v) => safeUpdateCfd({ solver: { convergence: { tolerance_pct: v } } })}
              />
              <MicroNumberInput
                label="Not Before Iteration"
                value={Number(cvCfg.min_iterations ?? 400)}
                step={50}
                min={1}
                onChange={(v) => safeUpdateCfd({ solver: { convergence: { min_iterations: Math.round(v) } } })}
              />
            </div>
          </ExpertDrawer>

          <ExpertDrawer
            title="Overnight Batch Run Queue"
            helpTopicId="s2_analytics_queue_gallery"
            expertMode={expertMode || isAdvancedMode}
            summary={`${extras?.run_queue?.jobs?.length || 0} queued`}
          >
            <MicroSelect
              label="Queue Job Kind"
              value={qKind}
              options={[
                { value: "single", label: "Single Speed (Mesh + Solve + Report)" },
                { value: "sweep", label: "Speed Sweep (Resistance Curve)" },
                { value: "refine", label: "3-Level GCI Mesh Refinement" },
                { value: "sequence", label: "Coarse-to-Fine Mesh Sequence" },
              ]}
              onChange={setQKind}
            />
            <input
              type="text"
              value={qLabel}
              placeholder="Optional label (e.g. 'Design draft 14 kn')"
              onChange={(e) => setQLabel(e.target.value)}
              className="w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1 text-[11.5px] outline-none"
            />
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => {
                  onQueueAction({ action: "add", kind: qKind, label: qLabel });
                  setQLabel("");
                }}
                className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
              >
                <ListPlus className="w-3.5 h-3.5 text-sky-500" /> Add to Queue
              </button>
              <button
                type="button"
                onClick={() => onQueueAction({ action: "start" })}
                className="py-1.5 px-2 rounded bg-adriti-navy text-white dark:bg-sky-600 text-[11px] font-bold flex items-center justify-center gap-1"
              >
                <Play className="w-3 h-3 fill-current" /> Start Queue
              </button>
            </div>
          </ExpertDrawer>
        </AccordionSection>
      )}
    </div>
  );
};

export const TowTankCfdAnalytics: React.FC<{
  state: StudioState;
  uiTier?: UiComplexityTier;
  stageMode?: "resistance" | "selfprop";
  activeSubject?: InspectorSubjectId | null;
  onSelectSubject?: (subject: InspectorSubjectId | null) => void;
  detailMode?: InspectorDetailMode;
  onDetailModeChange?: (mode: InspectorDetailMode) => void;
  workTab?: string;
  validationErrors?: ValidationFieldError[];
  pendingEdits?: Record<string, PendingEditEntry>;
  onPendingEdit?: (key: string, entry: PendingEditEntry | null) => void;
  onUndo?: () => void;
  canUndo?: boolean;
  onOpenHelp?: (topicId?: string | null, label?: string | null) => void;
  onNavigateStage?: (stage: StudioId, subject?: InspectorSubjectId) => void;
  onUpdateCommercial?: (patch: Record<string, any>) => Promise<void>;
  layoutMode?: WorkspaceLayoutMode;
  checks: Array<Record<string, any>> | null;
  liveTelemetry?: LiveCfdTelemetry | null;
  wakePolar2D?: Record<string, any> | null;
  availableFlowModes?: string[];
  onChangeFlowMode?: (mode: "bare" | "selfprop") => void;
  onStopJob?: (mode: string) => void;
  onOpenPath: (p: string) => void;
  onQueueAction: (patch: Record<string, any>) => void;
  onOpenReportsHub?: (tab?: "unified" | "cfd" | "propulsor" | "studies" | "validation") => void;
  onNavigateStudio?: (s: StudioId) => void;
  onRunSpiral?: (mode: "surrogate_fast" | "fluent_cfd") => Promise<void>;
  onStateChange?: (st: StudioState) => void;
  onShowToast?: (msg: string, tone?: "ok" | "warn") => void;
  onOpenStudiesTab?: () => void;
  onStartSeaTrialReplay?: (replay: SeaTrialReplayPayload) => void;
  onOpenAutoPilot?: () => void;
}> = ({
  state,
  uiTier = "standard",
  stageMode = "resistance",
  activeSubject,
  onSelectSubject,
  detailMode,
  onDetailModeChange,
  onUpdateCommercial,
  layoutMode = "split",
  checks,
  liveTelemetry = null,
  wakePolar2D = null,
  availableFlowModes = [],
  onChangeFlowMode,
  onStopJob,
  onOpenPath,
  onQueueAction,
  onOpenReportsHub,
  onNavigateStudio,
  onNavigateStage,
  onRunSpiral,
  onOpenStudiesTab,
}) => {
  const isSelfPropStage = stageMode === "selfprop" || activeSubject === "self_propulsion";
  const isEmpiricalBench = !isSelfPropStage && activeSubject === "empirical_bench";
  const ic = state.cfd_results.interactive_charts || {};
  const [subTab, setSubTab] = useState<"results" | "telemetry" | "interactive" | "queue" | "gallery">("results");
  const [plotView, setPlotView] = useState<"wake" | "curve" | "waves" | "figures">(isEmpiricalBench ? "curve" : "wake");
  const [expandedPlot, setExpandedPlot] = useState<"wake" | "curve" | "waves" | null>(null);
  const [spiralRunning, setSpiralRunning] = useState(false);
  const res = state.cfd_results;
  const hl = res.headline;
  const prog = state.jobs.progress || {};
  const activeJob = state.jobs.active;

  useEffect(() => {
    if (activeJob && activeJob.kind === "cfd_pipeline") {
      setSubTab("telemetry");
    }
  }, [Boolean(activeJob), activeJob?.kind]);

  useEffect(() => {
    if (activeSubject === "empirical_bench") {
      setSubTab("results");
      setPlotView("curve");
    } else if (activeSubject === "resistance_results") {
      setPlotView("wake");
    }
  }, [activeSubject]);

  const extras = state.cfd_extras;
  const qJobs = extras?.run_queue?.jobs || [];
  const swPrev = extras?.sweep_preview || [];
  const pics = extras?.post_pictures || [];
  const thGroups = res.theory_groups || [];

  const spiral = state.spiral;
  const hasSpiralSolved = Boolean(
    spiral &&
      spiral.available !== false &&
      String(spiral.status || "").toLowerCase() !== "idle" &&
      (spiral.converged || Number(spiral.rpm_pass2 ?? 0) > 0)
  );
  const activeSpiral = hasSpiralSolved ? spiral : null;
  const spData = hl?.self_propulsion || {};
  const hq = state.commercial?.hull_qualification;
  const pwrPillar = hq?.pillars?.service_powering;
  const coefficient = (v: unknown, digits: number, units = "") =>
    v != null && v !== "" && Number.isFinite(Number(v)) ? Number(v).toFixed(digits) + units : "—";
  const wTsVal = Number(activeSpiral?.w_eff_pass2 ?? spData.w_T ?? NaN);
  const tDedVal = Number(activeSpiral?.t_pass2 ?? spData.t ?? NaN);
  const etaHVal = Number(spData.eta_H ?? (1 - tDedVal) / (1 - wTsVal));
  const etaDPct = 100 * Number(activeSpiral?.eta_D ?? spData.eta_D ?? NaN);
  const eta0Val = Number(spData.eta_0 ?? NaN);
  const etaRVal = Number(spData.eta_R ?? NaN);
  const pdCalmKw = Number(activeSpiral?.P_D_trial_kW ?? pwrPillar?.P_D_calm_kW ?? Number(spData.P_D ?? NaN) / 1000);
  const pbServiceKw = Number(activeSpiral?.P_B_service_kW ?? pwrPillar?.P_B_service_kW ?? NaN);
  const rpmBalanced = Number(activeSpiral?.rpm_pass2 ?? spData.rpm ?? NaN);
  const seaMargin = coefficient(hq?.commercial_settings?.sea_margin_pct, 1, "%");

  const cfdProv = resolveStageProvenance(state, "cfd");
  const spProv = resolveStageProvenance(state, "selfprop");
  const scaleInfo = resolveEffectiveScaleInfo(state);
  const loadedRunMeta = state.loaded_run_meta;
  const activeCaseName = loadedRunMeta
    ? `Run #${loadedRunMeta.run_id} (${loadedRunMeta.label})`
    : state.project.hull_name || state.project.name || "Workspace";
  const srMode = state.commercial?.scale_regime?.mode;
  const activeScaleLabel = scaleInfo.isFullScaleShip
    ? "Ship 1:1"
    : `Model 1:${Number(state.project.scale_ratio || 1).toFixed(2)}`;
  const activeDraftM = scaleInfo.isFullScaleShip
    ? Number(state.commercial?.scale_regime?.ship?.T_m ?? state.hydro.draft ?? 0)
    : Number(state.hydro.draft ?? 0);
  const activeRevStr = (isSelfPropStage ? spProv.hash : cfdProv.hash) || "live";
  const isActiveContextStale = isSelfPropStage ? spProv.stale : cfdProv.stale;
  const activeContextStrip = isActiveContextStale
    ? `STALE (prior run; live workspace ${activeCaseName} · ${activeScaleLabel} · T = ${activeDraftM.toFixed(3)} m · Rev ${activeRevStr})`
    : `Case: ${activeCaseName} · ${activeScaleLabel} · Draft T = ${activeDraftM.toFixed(3)} m · Rev ${activeRevStr}`;
  const empProv = {
    tier: "T1_EMPIRICAL",
    tierLabel: "T1 Empirical (Offline)",
    stale: false,
    staleReason: null,
    hash: cfdProv.hash,
  };
  const activeWakeFlowMode = String(wakePolar2D?.mode || "").toLowerCase();
  const hasCoupledSelfPropVof = Boolean(
    (spData.settled && !spProv.stale) ||
      availableFlowModes.includes("selfprop") ||
      activeWakeFlowMode === "selfprop"
  );
  const hasTowedWakeOnDisk = Boolean(
    wakePolar2D || hl || availableFlowModes.includes("bare") || res.available
  );
  const wakeProvenanceLabel = hasCoupledSelfPropVof
    ? "Coupled Self-Prop VOF (flowfield_selfprop.npz)"
    : hasTowedWakeOnDisk
    ? "Towed-Wake Fallback (flowfield.npz — nominal bare-hull wake)"
    : "No 3D VOF Flowfield on Disk (T2 analytical wake only)";
  const nPropShafts = Math.max(
    1,
    Number(
      state.project.cfg?.propeller?.n_propellers ??
        state.blade?.inputs?.n_propellers ??
        (String(state.project.cfg?.propeller?.arrangement || "single") === "twin" ? 2 : 1)
    )
  );
  const jumpToStage = (stage: StudioId, subject?: InspectorSubjectId) => {
    if (onNavigateStage) onNavigateStage(stage, subject);
    else if (onNavigateStudio) onNavigateStudio(stage);
  };

  const selfPropTiles: ScorecardTile[] = [
    {
      id: "sp_wake_t",
      label: "Wake w_TS & Thrust Ded. t",
      value: `w_TS ${coefficient(wTsVal, 3)}`,
      sub: `t = ${coefficient(tDedVal, 3)} · η_H = ${coefficient(etaHVal, 3)}`,
      tone: Number.isFinite(wTsVal) && Number.isFinite(tDedVal) ? "good" : "warn",
    },
    {
      id: "sp_eta_d",
      label: "Propulsive Efficiency η_D",
      value: coefficient(etaDPct, 1, "%"),
      sub: `η_R = ${coefficient(etaRVal, 3)} · η_0 = ${coefficient(eta0Val, 3)}`,
      tone: Number.isFinite(etaDPct) ? "good" : "warn",
    },
    {
      id: "sp_pd_pb",
      label: "Calm P_D / Service P_B",
      value: `${coefficient(pdCalmKw, 1)} / ${coefficient(pbServiceKw, 1)} kW`,
      sub: `n₀ = ${coefficient(rpmBalanced, 1, " RPM")} · Sea Margin ${seaMargin}`,
      tone: pdCalmKw > 0 && pbServiceKw > 0 ? "good" : "warn",
    },
  ];

  const tiles: ScorecardTile[] = isSelfPropStage
    ? selfPropTiles
    : hl
    ? [
        {
          id: "rt",
          label: "Total Resistance R_T",
          value: `${coefficient(hl.R_T_N, 2)} N`,
          sub: `C_T = ${coefficient(hl.C_T, 5)}`,
          tone: "good",
        },
        {
          id: "rf",
          label: "Frictional / Pressure Split",
          value: `R_F ${coefficient(hl.R_F_N, 2)} N`,
          sub: `R_P = ${coefficient(hl.R_P_N, 2)} N`,
          tone: "good",
        },
        {
          id: "pe",
          label: "Effective Power P_E",
          value: `${coefficient(hl.P_E_W, 1)} W`,
          sub: `Wall y+ mean = ${coefficient(hl.yplus_mean, 1)}`,
          tone: "good",
        },
      ]
    : [
        {
          id: "solver_ready",
          label: "Solver Engine",
          value: state.hardware.active_fluent_label.replace("Ansys ", ""),
          sub: state.hardware.gpu.available ? `GPU Ready: ${state.hardware.gpu.name}` : `${state.hardware.cpu_count} CPU Cores`,
          tone: "good",
        },
        {
          id: "condition",
          label: "Tow-Tank Operating Point",
          value: `${state.hydro.speed_kn.toFixed(2)} kn`,
          sub: `Fn ${state.hydro.froude.toFixed(3)} · T ${state.hydro.draft.toFixed(3)} m`,
          tone: "good",
        },
        {
          id: "prop_mode",
          label: "Propulsion Coupling",
          value:
            state.project.cfg?.propeller?.model === "mrf_blade" || state.project.cfg?.propeller?.model === "mrf"
              ? "3D Blade MRF VOF"
              : state.project.cfg?.propeller?.model === "disk"
              ? "Self-Propelled VOF"
              : "Bare Hull Towed",
          sub: `Source: ${state.project.cfg?.propeller?.open_water?.source || "bseries"}`,
          tone: "good",
        },
      ];

  if (layoutMode === "quad_analytics") {
    return (
      <div className="h-full overflow-y-auto p-3 space-y-3">
        <ScorecardGrid tiles={tiles} />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div className="h-[265px]">
            {state.hydro.holtrop_curve.length > 1 ? (
              <MultiCurveChart
                title="Tow-Tank Resistance vs Speed Reference"
                xLabel="Ship / Model Speed [knots]"
                yLabel="Resistance R_T [N]"
                xValues={state.hydro.holtrop_curve.map((p) => p.speed_kn)}
                series={[
                  {
                    name: "Holtrop Baseline R_T [N] (T1 Empirical)",
                    values: state.hydro.holtrop_curve.map((p) => p.R_T_N),
                    color: "#0284c7",
                    dashed: Boolean(hl),
                  },
                ]}
                markerPoint={
                  hl?.R_T_N
                    ? {
                        x: state.hydro.speed_kn,
                        y: Number(hl.R_T_N),
                        label: `CFD ${Number(hl.R_T_N).toFixed(2)} N`,
                      }
                    : null
                }
              />
            ) : null}
          </div>
          <div className="h-[265px]">
            {ic.wave_profile ? (
              <InteractiveTraceChart
                title="CFD Wave Profile Along Hull ζ(x/L)"
                xLabel="Normalized Station x / L"
                yLabel="Wave Elevation ζ [m]"
                traces={ic.wave_profile.traces}
              />
            ) : ic.wave_cuts ? (
              <InteractiveTraceChart
                title="Longitudinal Kelvin Wave Cuts"
                xLabel="x / L"
                yLabel="ζ / L"
                traces={ic.wave_cuts.traces}
              />
            ) : (
              <div className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] flex items-center justify-center text-[12px] text-[var(--text-muted)]">
                Open a solved project or run VOF to inspect interactive wave cuts
              </div>
            )}
          </div>
          <div className="h-[265px]">
            {ic.yplus_hist ? (
              <InteractiveTraceChart
                title="Wetted Hull Wall y+ Area Distribution"
                xLabel="Wall y+"
                yLabel="Area Share"
                traces={ic.yplus_hist.traces}
              />
            ) : (
              <div className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] flex items-center justify-center text-[12px] text-[var(--text-muted)]">
                Wall y+ histogram populates after CFD post-processing
              </div>
            )}
          </div>
          <div className="h-[265px]">
            {ic.mon_force ? (
              <InteractiveTraceChart
                title="Solver Force Convergence History"
                xLabel="Iteration"
                yLabel="Force [N]"
                traces={ic.mon_force.traces}
              />
            ) : ic.residuals ? (
              <InteractiveTraceChart
                title="Scaled Solver Residuals (Log10)"
                xLabel="Iteration"
                yLabel="Residual"
                logY
                traces={ic.residuals.traces}
              />
            ) : (
              <div className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] flex items-center justify-center text-[12px] text-[var(--text-muted)]">
                No solver iteration history stored in run folder (offline summary)
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }

  const s2TabHelp: Record<"results" | "telemetry" | "interactive" | "queue" | "gallery", [string, string]> = {
    results: [
      isSelfPropStage ? "s4_coupled_selfprop_spiral" : "s2_analytics_results",
      isSelfPropStage ? "Right Dock · Coupled Self-Propulsion & Sign-Off" : "Right Dock · Towed Resistance & 3D Wake",
    ],
    telemetry: ["s2_live_telemetry", "Right Dock · Live Telemetry & Mid-Run Stop"],
    interactive: ["s2_analytics_interactive", "Right Dock · Interactive CFD"],
    queue: ["s2_analytics_queue_gallery", "Right Dock · Sweep & Queue"],
    gallery: ["s2_analytics_queue_gallery", "Right Dock · Flow Plots"],
  };

  return (
    <div
      data-help-id={s2TabHelp[subTab][0]}
      data-help-label={s2TabHelp[subTab][1]}
      onPointerDown={(e) => {
        const [tid, lbl] = s2TabHelp[subTab];
        syncHelpEvent(e, tid, lbl);
      }}
      className="h-full flex flex-col overflow-hidden studio-pane"
    >
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] space-y-1.5 shrink-0">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11.5px] font-bold text-[var(--text-secondary)]">
              {isSelfPropStage
                ? "Hull–Propeller Powering"
                : isEmpiricalBench
                ? "Empirical Resistance Estimate (Holtrop / ITTC-78)"
                : "Towed Resistance & Wake"}
            </span>
            <ProvenanceBadge info={isSelfPropStage ? spProv : isEmpiricalBench ? empProv : cfdProv} compact />
          </div>
          <HelpIconButton topicId={s2TabHelp[subTab][0]} label={s2TabHelp[subTab][1]} />
        </div>
        <div className="flex items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[10.5px] font-semibold">
          {(
            [
              { id: "results", label: "Summary" },
              { id: "interactive", label: "Flow Plots" },
              { id: "telemetry", label: activeJob ? "● Live Run" : liveTelemetry?.available ? "Saved Solver History" : "Run History" },
              { id: "queue", label: "Batch & Files" },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onPointerDown={(e) => {
                const [tid, lbl] = s2TabHelp[t.id];
                syncHelpEvent(e, tid, lbl);
              }}
              onClick={(e) => {
                e.stopPropagation();
                setSubTab(t.id);
                const [tid, lbl] = s2TabHelp[t.id];
                syncHelpPanel(tid, lbl);
              }}
              className={`flex-1 text-center px-1.5 py-0.5 rounded whitespace-nowrap ${
                subTab === t.id
                  ? "bg-adriti-navy text-white dark:bg-sky-600"
                  : t.id === "telemetry" && activeJob
                  ? "text-emerald-600 dark:text-emerald-400 font-bold"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {/* STAGE 4: Focused 4-Card Powering Summary */}
        {isSelfPropStage && subTab === "results" && (() => {
          const imoPillar: Record<string, any> = hq?.pillars?.imo_regulatory || {};
          const fleetPillar: Record<string, any> = hq?.pillars?.hydro_fleet || {};
          const lamScale = Math.max(1, Number(scaleInfo.activeScaleRatio || state.project.scale_ratio || 1));
          const modelSpdMs = Number(state.hydro.speed_ms || 0);
          const modelSpdKn = Number(state.hydro.speed_kn || 0);
          const shipSpdKn = Number(
            state.commercial?.scale_regime?.ship?.V_kn ??
              (scaleInfo.isFullScaleShip ? modelSpdKn : modelSpdKn * Math.sqrt(lamScale))
          );
          const fuelTPerDay = pwrPillar?.fuel_t_per_day;
          const ciiGrade = imoPillar.cii_rating ?? (shipSpdKn > 0 ? "Not assessed" : "N/A");
          const eediOk = imoPillar.eedi_compliant === true;
          const warnCount = (checks || []).filter((c) => {
            const lvl = String(c.level || c.status || "ok").toLowerCase();
            return lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
          }).length;
          const isCfdSp = Boolean(spData.settled && !spProv.stale);

          return (
            <div className="space-y-3" data-testid="selfprop-clean-summary">
              {loadedRunMeta && (
                <div
                  data-testid="selfprop-loaded-run-reconciliation"
                  className="rounded-xl border border-sky-500/40 bg-sky-500/10 p-2.5 space-y-1 text-[10.5px]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-bold text-sky-900 dark:text-sky-200">
                      Loaded Ledger Run #{loadedRunMeta.run_id}: {loadedRunMeta.label} ({loadedRunMeta.kind})
                    </span>
                    {(onOpenStudiesTab || onNavigateStage) && (
                      <button
                        type="button"
                        onClick={() => (onOpenStudiesTab ? onOpenStudiesTab() : onNavigateStage?.("studies", "explorer"))}
                        className="px-2 py-0.5 rounded bg-sky-600 hover:bg-sky-500 text-white text-[10px] font-bold"
                      >
                        Ledger #{loadedRunMeta.run_id} →
                      </button>
                    )}
                  </div>
                  {loadedRunMeta.note && (
                    <div className="text-[var(--text-secondary)] leading-snug">{loadedRunMeta.note}</div>
                  )}
                </div>
              )}

              <div
                data-help-id="s4_coupled_selfprop_spiral"
                data-help-label="Stage 4 · Coupled Powering Summary"
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                        Ship Powering Balance ({shipSpdKn.toFixed(1)} kn Ship
                        {!scaleInfo.isFullScaleShip && lamScale > 1.02
                          ? ` · from ${modelSpdKn.toFixed(3)} kn Model`
                          : ""}
                        )
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                          isCfdSp
                            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                        }`}
                      >
                        {isCfdSp ? "T3 3D CFD ✓" : hasSpiralSolved ? "T2 ESTIMATE (NOT CFD)" : "T2 COMMERCIAL ESTIMATE (SPIRAL IDLE)"}
                      </span>
                      {spProv.stale && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
                          STALE
                        </span>
                      )}
                    </div>
                    <div className="text-[10.5px] text-[var(--text-secondary)]">
                      {isCfdSp
                        ? "Matched behind-hull CFD self-propulsion (saved on disk)"
                        : hasSpiralSolved
                        ? "T2 Fast Coupled Surrogate Equilibrium"
                        : pwrPillar?.eta_D_source ?? "Commercial powering estimate (2-Pass Spiral Idle)"}{" "}
                      · Source: <span className="font-mono">{loadedRunMeta ? `Run #${loadedRunMeta.run_id}` : "Live Workspace"}</span> · Rev{" "}
                      <span className="font-mono">{spProv.hash || "live"}</span> · {spProv.stale ? "STALE" : "Current"} · Sea margin {seaMargin}
                    </div>
                    <div className="text-[10px] font-mono tabular-nums text-[var(--text-muted)]">
                      {scaleInfo.isFullScaleShip
                        ? `Scale: 1:1 Full Ship (${shipSpdKn.toFixed(2)} kn = ${modelSpdMs.toFixed(3)} m/s, Fn ${state.hydro.froude.toFixed(3)})`
                        : `Conversion: Model ${modelSpdMs.toFixed(3)} m/s (${modelSpdKn.toFixed(3)} kn) × √${lamScale.toFixed(2)} → Ship ${shipSpdKn.toFixed(2)} kn (1:${lamScale.toFixed(2)})`}
                    </div>
                    <div className="text-[10px] text-[var(--text-secondary)]">
                      <strong>3D Flowfield Provenance:</strong>{" "}
                      <span className={hasCoupledSelfPropVof ? "text-emerald-700 dark:text-emerald-300 font-semibold" : "text-amber-800 dark:text-amber-300 font-semibold"}>
                        {wakeProvenanceLabel}
                      </span>
                      {" · "}Saved 3D visualization is not a live solver run.
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    {onRunSpiral && (
                      <button
                        type="button"
                        disabled={spiralRunning}
                        onClick={async () => {
                          setSpiralRunning(true);
                          try {
                            await onRunSpiral("surrogate_fast");
                          } finally {
                            setSpiralRunning(false);
                          }
                        }}
                        className="px-2.5 py-1 rounded-md border border-amber-500/45 bg-amber-500/15 hover:bg-amber-500/25 disabled:opacity-60 text-amber-800 dark:text-amber-300 font-bold text-[10.5px] flex items-center gap-1"
                      >
                        {spiralRunning ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
                        <span>Update Balance (T2)</span>
                      </button>
                    )}
                    {onNavigateStudio && (
                      <button
                        type="button"
                        onClick={() => onNavigateStudio("dynamics")}
                        data-testid="selfprop-next-stage-btn"
                        className="px-2.5 py-1 rounded-md ms-cta-nav is-primary-nav text-[10.5px] flex items-center gap-1 shadow-xs"
                      >
                        <span>5 · Ship Dynamics (Sea Trials)</span>
                        <ArrowRight className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                </div>
                {spProv.stale && spProv.staleReason && (
                  <div className="px-2 py-1 rounded bg-amber-500/10 border border-amber-500/30 text-[10px] text-amber-800 dark:text-amber-300">
                    {spProv.staleReason}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Calm-Water Power (P_D · Total)
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                      {isCfdSp ? "T3 CFD" : "T2 EST"}
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono tabular-nums text-[var(--text-primary)]">
                    {!(pdCalmKw > 0) ? "—" : pdCalmKw >= 1000 ? `${(pdCalmKw / 1000).toFixed(2)} MW` : `${pdCalmKw.toFixed(1)} kW`}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)] tabular-nums">
                    {pdCalmKw > 0
                      ? nPropShafts > 1
                        ? `Total (${nPropShafts} × ${(pdCalmKw / nPropShafts).toFixed(1)} kW/shaft)`
                        : "Single-shaft total delivered at propeller"
                      : "Power unavailable"}
                    {fleetPillar.R_TS_kN ? ` · R_TS ${fleetPillar.R_TS_kN} kN` : ""}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Engine Brake Power (P_B · Total)
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                      {seaMargin} SEA
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono tabular-nums text-[var(--text-primary)]">
                    {!(pbServiceKw > 0) ? "—" : pbServiceKw >= 1000 ? `${(pbServiceKw / 1000).toFixed(2)} MW` : `${pbServiceKw.toFixed(1)} kW`}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)] tabular-nums">
                    {pbServiceKw > 0
                      ? nPropShafts > 1
                        ? `Total service (${nPropShafts} × ${(pbServiceKw / nPropShafts).toFixed(1)} kW/shaft)`
                        : "Continuous service · includes shaft losses"
                      : "Power unavailable"}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Shaft Speed &amp; Efficiency
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                      η_D {Number.isFinite(etaDPct) ? `${etaDPct.toFixed(1)}%` : "—"}
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                    {coefficient(rpmBalanced, 1, " RPM")}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                    Wake w_TS {coefficient(wTsVal, 3)} · Ded. t {coefficient(tDedVal, 3)} · η_H {coefficient(etaHVal, 3)}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Fuel Rate &amp; IMO Carbon
                    </span>
                    <span
                      className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                        eediOk
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      CII {ciiGrade}
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                    {fuelTPerDay != null ? `${fuelTPerDay} t/day` : "Unavailable"}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)]">
                    {imoPillar.eedi_attained != null
                      ? `EEDI ${imoPillar.eedi_attained} vs ${imoPillar.eedi_required} gCO₂/t·nm`
                      : imoPillar.reason ?? "Estimated service fuel"}
                  </div>
                  <div className="text-[9.5px] text-amber-800 dark:text-amber-300 leading-snug pt-0.5">
                    Design power alone does not establish EEDI or an operational CII rating.
                  </div>
                </div>
              </div>

              <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                  <span>Propulsive Factors &amp; Self-Prop Disk vs. Nominal Wake</span>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    η_H {coefficient(etaHVal, 3)} · η_0 {coefficient(eta0Val, 3)} ▾
                  </span>
                </summary>
                <div className="px-3 pb-3 pt-1 border-t border-[var(--border-subtle)]/70 space-y-2 text-[11px]">
                  <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] text-[var(--text-secondary)]">
                    <strong>Self-Prop Disk vs. Nominal Wake:</strong> Nominal wake <span className="font-mono">w_n</span> is sampled behind the towed bare hull (Stage 2 Pass-1); Self-Prop Disk applies active thrust induction to solve effective wake <span className="font-mono">w_TS</span> and thrust deduction <span className="font-mono">t</span>. {activeContextStrip}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 font-mono text-[10.5px]">
                    <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                      <div className="font-sans text-[9.5px] text-[var(--text-muted)]">Wake w_TS</div>
                      <div className="font-bold">{coefficient(wTsVal, 4)}</div>
                    </div>
                    <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                      <div className="font-sans text-[9.5px] text-[var(--text-muted)]">Thrust Ded. t</div>
                      <div className="font-bold">{coefficient(tDedVal, 4)}</div>
                    </div>
                    <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                      <div className="font-sans text-[9.5px] text-[var(--text-muted)]">Hull Eff. η_H</div>
                      <div className="font-bold">{coefficient(etaHVal, 3)}</div>
                    </div>
                    <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                      <div className="font-sans text-[9.5px] text-[var(--text-muted)]">Rotative η_R</div>
                      <div className="font-bold">{coefficient(etaRVal, 3)}</div>
                    </div>
                  </div>
                </div>
              </details>

              {onUpdateCommercial && (
                <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                  <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                    <span>Powering, fuel and emissions estimates</span>
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                      {hq?.grade_label ?? "View basis"} ▾
                    </span>
                  </summary>
                  <div className="p-2.5 border-t border-[var(--border-subtle)]/70 space-y-2.5">
                    <HullCommercialQualificationCard
                      state={state}
                      uiTier={uiTier}
                      stageScope="coupled_signoff"
                      onUpdateCommercial={onUpdateCommercial}
                    />
                    <Option3ProvisionsDrawer state={state} />
                  </div>
                </details>
              )}

              {checks && checks.length > 0 && (
                <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                  <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                    <span>ITTC &amp; Solver Preflight Checks ({checks.length})</span>
                    <span
                      className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                        warnCount === 0
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {warnCount === 0 ? "All Passed ✓ ▾" : `${warnCount} Advisory ▾`}
                    </span>
                  </summary>
                  <div className="px-3 pb-3 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-1 max-h-48 overflow-y-auto">
                    {checks.map((c, idx) => {
                      const lvl = String(c.level || c.status || "ok").toLowerCase();
                      const isWarn = lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
                      return (
                        <div key={idx} className="flex items-start gap-2 p-1.5 rounded bg-[var(--bg-card)] text-[11px]">
                          {isWarn ? (
                            <ShieldAlert className="w-3.5 h-3.5 text-amber-500 shrink-0 mt-0.5" />
                          ) : (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500 shrink-0 mt-0.5" />
                          )}
                          <div>
                            <span className="font-semibold">{c.title || c.name}: </span>
                            <span className="text-[var(--text-secondary)]">{c.detail || c.message}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </details>
              )}
            </div>
          );
        })()}

        {/* STAGE 2: Focused 4-Card Resistance & Wake Summary + Explicit Provenance & Empirical Bench Separation */}
        {!isSelfPropStage && subTab === "results" && (() => {
          const fleetPillar: Record<string, any> = hq?.pillars?.hydro_fleet || {};
          const hc = state.hydro.holtrop_curve || [];
          const refPt =
            hc.length > 0
              ? hc.reduce(
                  (best, p) =>
                    Math.abs(p.speed_kn - state.hydro.speed_kn) < Math.abs(best.speed_kn - state.hydro.speed_kn) ? p : best,
                  hc[0]
                )
              : null;
          const cfdRtN = hl?.R_T_N != null ? Number(hl.R_T_N) : null;
          const empRtN = refPt?.R_T_N != null ? Number(refPt.R_T_N) : null;
          const rtN = isEmpiricalBench ? (empRtN ?? 0) : (cfdRtN ?? empRtN ?? 0);
          const empPeW = Number(refPt?.P_E_W ?? (empRtN != null ? empRtN * Number(state.hydro.speed_ms || 0) : 0));
          const peW = isEmpiricalBench
            ? empPeW
            : Number(hl?.P_E_W ?? refPt?.P_E_W ?? rtN * Number(state.hydro.speed_ms || 0));
          const rfN = hl?.R_F_N != null ? Number(hl.R_F_N) : null;
          const rpN = hl?.R_P_N != null ? Number(hl.R_P_N) : null;
          const wnVal =
            hl?.nominal_wake?.w_nominal != null
              ? Number(hl.nominal_wake.w_nominal)
              : wakePolar2D?.w_mean != null
              ? Number(wakePolar2D.w_mean)
              : null;
          const yplusMean = hl?.yplus_mean != null ? Number(hl.yplus_mean) : state.hydro.prism?.target_yplus ?? null;
          const warnCount = (checks || []).filter((c) => {
            const lvl = String(c.level || c.status || "ok").toLowerCase();
            return lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
          }).length;

          const fmtForce = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(2)} kN` : `${n.toFixed(2)} N`);
          const fmtPower = (w: number) =>
            w >= 1_000_000 ? `${(w / 1_000_000).toFixed(2)} MW` : w >= 1000 ? `${(w / 1000).toFixed(1)} kW` : `${w.toFixed(1)} W`;
          const appInfo = state.appendages;
          const triggerEmpiricalSolveRoute = () => {
            if (onNavigateStage) onNavigateStage("cfd", "speed_waves");
            switchWorkbenchTab("Solve");
          };

          if (isEmpiricalBench) {
            return (
              <div className="space-y-3" data-testid="empirical-clean-summary">
                <div className="rounded-xl border border-emerald-500/40 bg-[var(--bg-panel)] p-3 shadow-xs space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                          Holtrop–Mennen &amp; ITTC-78 Empirical Baseline ({state.hydro.speed_kn.toFixed(2)} kn)
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                          T1 EMPIRICAL (OFFLINE PRE-CFD)
                        </span>
                      </div>
                      <div className="text-[10.5px] text-[var(--text-secondary)] font-mono tabular-nums">
                        Case: {activeCaseName} · {activeScaleLabel} · T = {activeDraftM.toFixed(3)} m · Fn {state.hydro.froude.toFixed(3)} · Rev {cfdProv.hash || "live"}
                      </div>
                      <div className="text-[10px] text-[var(--text-secondary)]">
                        Offline analytical screening (~0.2 s, no Fluent license, no auto-sync into 3D CFD). <strong>3D CFD wake overlay is hidden</strong> in this view.
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={triggerEmpiricalSolveRoute}
                        className="px-2.5 py-1 rounded-md ms-cta-execute text-[10.5px] font-bold flex items-center gap-1 shadow-xs"
                      >
                        <Sparkles className="w-3 h-3" />
                        <span>Estimate Resistance (Solve)</span>
                      </button>
                      {onSelectSubject && (
                        <button
                          type="button"
                          onClick={() => onSelectSubject("resistance_results")}
                          className="px-2.5 py-1 rounded-md ms-cta-nav text-[10.5px]"
                        >
                          CFD Forces &amp; Wake →
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                <div data-testid="empirical-plain-kpi-grid" className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <div className="rounded-xl border border-sky-500/35 bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                        Holtrop Bare-Hull R_T (T1)
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                        T1 EMPIRICAL
                      </span>
                    </div>
                    <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                      {empRtN != null ? fmtForce(empRtN) : "Unavailable"}
                    </div>
                    <div className="text-[10px] text-[var(--text-secondary)] font-mono">
                      {refPt?.C_T != null ? `C_T = ${Number(refPt.C_T).toFixed(5)} · Fn ${Number(refPt.Fn).toFixed(3)}` : "Load hull + positive speed"}
                    </div>
                  </div>

                  <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                        Empirical Effective Power (P_E)
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                        R_T × V
                      </span>
                    </div>
                    <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                      {empRtN != null ? fmtPower(empPeW) : "—"}
                    </div>
                    <div className="text-[10px] text-[var(--text-secondary)]">
                      Method: Holtrop–Mennen (1984) · {fleetPillar.R_TS_kN ? `Full-Ship ref ${fleetPillar.R_TS_kN} kN` : `${state.hydro.speed_kn.toFixed(2)} kn`}
                    </div>
                  </div>

                  <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                        ITTC-78 Appendage Drag Budget
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-slate-500/15 text-[var(--text-secondary)] font-mono text-[9.5px] font-bold">
                        {appInfo?.enabled ? "1+k₂ ON" : "BARE HULL"}
                      </span>
                    </div>
                    <div className="text-[16px] font-black font-mono text-[var(--text-primary)]">
                      {appInfo?.enabled && appInfo.R_app_kN != null ? `+${Number(appInfo.R_app_kN).toFixed(2)} kN` : "0.00 kN (OFF)"}
                    </div>
                    <div className="text-[10px] text-[var(--text-secondary)]">
                      {appInfo?.enabled
                        ? `Equiv. (1+k₂)=${Number(appInfo.equiv_one_plus_k2 ?? 1).toFixed(2)} · S_app=${Number(appInfo.S_app_m2 ?? 0).toFixed(2)} m²`
                        : "Scalar empirical allowance only (no 3D CAD added)"}
                    </div>
                  </div>

                  <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                        Saved 3D VOF CFD Status
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                          hl
                            ? cfdProv.stale
                              ? "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                              : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            : "bg-slate-500/15 text-[var(--text-secondary)]"
                        }`}
                      >
                        {hl ? (cfdProv.stale ? "STALE CFD" : "SAVED T3") : "NOT RUN"}
                      </span>
                    </div>
                    <div className="text-[16px] font-black font-mono text-[var(--text-primary)]">
                      {cfdRtN != null ? fmtForce(cfdRtN) : "No CFD Run"}
                    </div>
                    <div className="text-[10px] text-[var(--text-secondary)]">
                      {hl
                        ? "Reference only; select CFD Forces & Wake for 3D VOF contours."
                        : "T1 Empirical estimate is independent of Fluent."}
                    </div>
                  </div>
                </div>

                {hc.length > 1 && (
                  <div className="h-[275px]">
                    <MultiCurveChart
                      title="T1 Holtrop–Mennen Speed–Resistance Baseline Curve"
                      xLabel="Speed [knots]"
                      yLabel="Resistance R_T [N]"
                      xValues={hc.map((p) => p.speed_kn)}
                      series={[
                        {
                          name: "Holtrop Baseline R_T [N] (T1 Empirical)",
                          values: hc.map((p) => p.R_T_N),
                          color: "#0284c7",
                        },
                      ]}
                      markerPoint={
                        refPt
                          ? {
                              x: refPt.speed_kn,
                              y: Number(refPt.R_T_N),
                              label: `T1 ${Number(refPt.R_T_N).toFixed(1)} N`,
                            }
                          : null
                      }
                    />
                  </div>
                )}
              </div>
            );
          }

          return (
            <div className="space-y-3" data-testid="resistance-clean-summary">
              {/* Showcase 3 / Loaded Run #11 Provenance & Reconciliation Card */}
              {loadedRunMeta && (
                <div
                  data-testid="cfd-loaded-run-reconciliation"
                  className="rounded-xl border border-sky-500/40 bg-sky-500/10 p-2.5 space-y-1 text-[10.5px]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-bold text-sky-900 dark:text-sky-200">
                      Loaded Run #{loadedRunMeta.run_id}: {loadedRunMeta.label} ({loadedRunMeta.kind})
                    </span>
                    {(onOpenStudiesTab || onNavigateStage) && (
                      <button
                        type="button"
                        onClick={() => (onOpenStudiesTab ? onOpenStudiesTab() : onNavigateStage?.("studies", "explorer"))}
                        className="px-2 py-0.5 rounded bg-sky-600 hover:bg-sky-500 text-white text-[10px] font-bold"
                      >
                        Ledger #{loadedRunMeta.run_id} →
                      </button>
                    )}
                  </div>
                  <div className="text-[var(--text-secondary)] leading-snug">{loadedRunMeta.note}</div>
                  {loadedRunMeta.diff_keys && loadedRunMeta.diff_keys.length > 0 && (
                    <div className="font-mono text-[9.5px] text-amber-800 dark:text-amber-300">
                      Modified config sections vs previous: {loadedRunMeta.diff_keys.join(", ")}
                    </div>
                  )}
                </div>
              )}

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                        Towed Hull Drag &amp; Wake ({state.hydro.speed_kn.toFixed(1)} kn)
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                          activeJob
                            ? "bg-sky-500/20 text-sky-700 dark:text-sky-300"
                            : hl
                            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                        }`}
                      >
                        {activeJob ? "LIVE SOLVER RUNNING" : hl ? "SAVED T3 3D VOF CFD (NOT LIVE)" : "T1 EMPIRICAL BASELINE (NO CFD)"}
                      </span>
                      {cfdProv.stale && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
                          STALE
                        </span>
                      )}
                    </div>
                    <div className="text-[10.5px] text-[var(--text-secondary)] font-mono tabular-nums">
                      {activeContextStrip} · Fn {state.hydro.froude.toFixed(3)} · {state.project.cfg?.waves?.enabled ? "Waves" : "Calm VOF"}
                    </div>
                    {hl && !activeJob && (
                      <div className="text-[10px] text-[var(--text-muted)]">
                        Displaying saved 3D VOF visualization &amp; disk JSON from <span className="font-mono">{state.project.work_dir.split(/[/\\]/).pop()}</span> (not a live Fluent solver session).
                      </div>
                    )}
                  </div>
                  {onNavigateStudio && (
                    <button
                      type="button"
                      onClick={() => jumpToStage("propulsor", "propulsor")}
                      className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10.5px] flex items-center gap-1 shadow-xs shrink-0"
                    >
                      <span>3 · Propulsor</span>
                      <ArrowRight className="w-3 h-3" />
                    </button>
                  )}
                </div>
                {cfdProv.stale && cfdProv.staleReason && (
                  <div className="px-2 py-1 rounded bg-amber-500/10 border border-amber-500/30 text-[10px] text-amber-800 dark:text-amber-300">
                    {cfdProv.staleReason}
                  </div>
                )}
              </div>

              {/* Visually separated T3 3D VOF CFD vs T1 Empirical Cards */}
              <div data-testid="resistance-plain-kpi-grid" className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div className="rounded-xl border border-emerald-500/35 bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      {cfdRtN != null ? "3D VOF CFD Drag (R_T)" : "Total Drag (R_T)"}
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                      {cfdRtN != null ? "T3 3D VOF" : "T1 ESTIMATE"}
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">{fmtForce(rtN)}</div>
                  <div className="text-[10px] text-[var(--text-secondary)] font-mono">
                    {hl?.C_T ? `C_T = ${Number(hl.C_T).toFixed(5)}` : fleetPillar.R_TS_kN ? `Full-Ship R_TS ${fleetPillar.R_TS_kN} kN` : "Calm-water resistance"}
                    {empRtN != null && cfdRtN != null ? ` · T1 Holtrop ref: ${fmtForce(empRtN)}` : ""}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Effective Tow Power (P_E)
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                      R_T × V
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">{fmtPower(peW)}</div>
                  <div className="text-[10.5px] text-[var(--text-secondary)]">
                    Method: {hl ? "3D VOF RANS" : "T1 Holtrop–Mennen (1984)"} · {state.hydro.speed_kn.toFixed(1)} kn
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Friction vs. Wave Split
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                      {rfN != null && rtN > 0 ? `${Math.round((100 * rfN) / rtN)}% SKIN` : "VISCOUS"}
                    </span>
                  </div>
                  <div className="text-[16px] font-black font-mono text-[var(--text-primary)]">
                    {rfN != null && rpN != null ? `${fmtForce(rfN)} / ${fmtForce(rpN)}` : "Pending CFD"}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)]">
                    {rfN != null ? "Skin friction R_F / Pressure & wave R_P" : "Run Ansys Fluent VOF to decompose R_F & R_P"}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                      Stern Wake &amp; Wall y+
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                      {yplusMean != null ? `y+ ${Number(yplusMean).toFixed(0)}` : "WAKE"}
                    </span>
                  </div>
                  <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                    {wnVal != null ? `w_n ${wnVal.toFixed(3)}` : "Disk Ready"}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)]">
                    {wnVal != null ? "3-component stern inflow ready for Stage 3" : "Nominal propeller inflow plane"}
                  </div>
                </div>
              </div>

              {(thGroups.length > 0 || extras?.propeller_summary?.enabled) && (
                <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                  <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                    <span>Theory (T1) vs. 3D CFD (T3) &amp; Stern Disk</span>
                    <span className="font-mono text-[10px] text-[var(--text-muted)] shrink-0 whitespace-nowrap">Details ▾</span>
                  </summary>
                  <div className="p-3 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-2.5">
                    {extras?.propeller_summary?.enabled && (
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[10.5px]">
                        <div className="flex justify-between">
                          <span className="font-sans text-[var(--text-muted)]">Disk Center [CFD]</span>
                          <span>
                            ({extras.propeller_summary.x_cfd}, {extras.propeller_summary.y_cfd}, {extras.propeller_summary.z_cfd}) m
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="font-sans text-[var(--text-muted)]">Diameter D &amp; Immersion</span>
                          <span>
                            {extras.propeller_summary.diameter_m} m · h = {extras.propeller_summary.immersion_m} m
                          </span>
                        </div>
                      </div>
                    )}
                    {thGroups.length > 0 && (
                      <div className="overflow-x-auto">
                        <table className="w-full text-[11px] font-mono tabular-nums">
                          <thead className="bg-[var(--bg-card)] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                            <tr>
                              <th className="px-2 py-1 text-left font-sans">Quantity</th>
                              <th className="px-2 py-1 text-right">Theory (T1)</th>
                              <th className="px-2 py-1 text-right">3D CFD (T3)</th>
                              <th className="px-2 py-1 text-right">Compare</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-subtle)]/50">
                            {(thGroups[0].rows || []).slice(0, 10).map((r, idx) => (
                              <tr key={idx}>
                                <td className="px-2 py-1 font-sans text-[var(--text-primary)]">{r.quantity}</td>
                                <td className="px-2 py-1 text-right text-[var(--text-secondary)]">{r.theory}</td>
                                <td className="px-2 py-1 text-right font-semibold">{r.cfd}</td>
                                <td className="px-2 py-1 text-right text-emerald-600 dark:text-emerald-400">{r.compare || "—"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </details>
              )}

              {onUpdateCommercial && (
                <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                  <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                    <span>Resistance and stability basis</span>
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                      {hq?.grade_label ?? "View basis"} ▾
                    </span>
                  </summary>
                  <div className="p-2.5 border-t border-[var(--border-subtle)]/70">
                    <HullCommercialQualificationCard
                      state={state}
                      uiTier={uiTier}
                      stageScope="bare_hull"
                      onNavigateSelfProp={onNavigateStudio ? () => onNavigateStudio("selfprop") : undefined}
                      onUpdateCommercial={onUpdateCommercial}
                    />
                  </div>
                </details>
              )}

              {checks && checks.length > 0 && (
                <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                  <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                    <span>ITTC &amp; Solver Preflight Checks ({checks.length})</span>
                    <span
                      className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                        warnCount === 0
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {warnCount === 0 ? "All Passed ✓ ▾" : `${warnCount} Advisory ▾`}
                    </span>
                  </summary>
                  <div className="px-3 pb-3 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-1 max-h-48 overflow-y-auto">
                    {checks.map((c, idx) => {
                      const lvl = String(c.level || c.status || "ok").toLowerCase();
                      const isWarn = lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
                      return (
                        <div key={idx} className="flex items-start gap-2 p-1.5 rounded bg-[var(--bg-card)] text-[11px]">
                          {isWarn ? (
                            <ShieldAlert className="w-3.5 h-3.5 text-amber-500 shrink-0 mt-0.5" />
                          ) : (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500 shrink-0 mt-0.5" />
                          )}
                          <div>
                            <span className="font-semibold">{c.title || c.name}: </span>
                            <span className="text-[var(--text-secondary)]">{c.detail || c.message}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </details>
              )}
            </div>
          );
        })()}

        {(activeJob || prog.iteration) && subTab !== "telemetry" && (
          <div className="rounded-lg border border-sky-500/40 bg-[var(--bg-panel)] p-3 shadow-sm space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className={`w-4 h-4 text-sky-500 ${activeJob ? "animate-spin" : ""}`} />
                <span className="text-[12.5px] font-bold">{activeJob?.title || "Last Solver Telemetry"}</span>
              </div>
              <div className="flex items-center gap-1.5">
                {activeJob && onStopJob && (
                  <button
                    type="button"
                    onClick={() => onStopJob("save")}
                    className="px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[10.5px] font-bold flex items-center gap-1"
                  >
                    <Square className="w-2.5 h-2.5 fill-current" /> Stop &amp; Post-Process
                  </button>
                )}
                <StatusBadge text={prog.numerical_converged ? "NUM ✓" : "NUM …"} tone={prog.numerical_converged ? "good" : "info"} />
                <StatusBadge text={prog.engineering_converged ? "ENG ✓" : "ENG …"} tone={prog.engineering_converged ? "good" : "warn"} />
              </div>
            </div>
            {prog.task && <div className="text-[11.5px] font-mono text-[var(--text-secondary)]">{String(prog.task)}</div>}
          </div>
        )}

        {subTab === "telemetry" && (() => {
          const tel = liveTelemetry;
          const lat = tel?.latest || {};
          const its = tel?.iterations || [];
          const stopReq = state.jobs.stop_requested || lat.stop_requested;
          const curIter = lat.iteration ?? prog.iteration ?? (its.length ? its[its.length - 1] : 0);
          const maxIter = lat.max_iterations ?? prog.iterations ?? state.project.cfg?.solver?.iterations ?? 0;
          const pctVal =
            activeJob && typeof prog.percent === "number"
              ? prog.percent
              : maxIter > 0 && curIter > 0
              ? Math.min(100, (100 * curIter) / maxIter)
              : 0;

          const pairSeries = (xs: number[], ys?: Array<number | null>) => {
            if (!ys || !xs.length) return null;
            const ox: number[] = [];
            const oy: number[] = [];
            const n = Math.min(xs.length, ys.length);
            for (let i = 0; i < n; i++) {
              const v = ys[i];
              if (typeof v === "number" && Number.isFinite(v)) {
                ox.push(xs[i]);
                oy.push(v);
              }
            }
            return ox.length >= 2 ? { x: ox, y: oy } : null;
          };

          const forceTraces: Array<{ name: string; x: number[]; y: number[] }> = [];
          const pRt = pairSeries(its, tel?.forces?.R_T_N);
          const pRtM = pairSeries(its, tel?.forces?.R_T_mean_N);
          const pRf = pairSeries(its, tel?.forces?.R_F_N);
          const pRp = pairSeries(its, tel?.forces?.R_P_N);
          if (pRt) forceTraces.push({ name: "R_T Instant [N]", ...pRt });
          if (pRtM) forceTraces.push({ name: "R_T 100-it Mean [N]", ...pRtM });
          if (pRf) forceTraces.push({ name: "R_F Friction [N]", ...pRf });
          if (pRp) forceTraces.push({ name: "R_P Pressure [N]", ...pRp });

          const spRows = tel?.selfprop || [];
          const spThrustTraces: Array<{ name: string; x: number[]; y: number[] }> =
            spRows.length >= 2
              ? [
                  { name: "Propeller Thrust T [N]", x: spRows.map((r) => r.iteration), y: spRows.map((r) => r.T_N) },
                  { name: "Required R_T(SP) − F_D [N]", x: spRows.map((r) => r.iteration), y: spRows.map((r) => r.T_req_N) },
                ]
              : [];
          const spRpmTraces: Array<{ name: string; x: number[]; y: number[] }> =
            spRows.length >= 2
              ? [{ name: "Shaft Speed [RPM]", x: spRows.map((r) => r.iteration), y: spRows.map((r) => r.rpm) }]
              : [];

          const resXs = tel?.residual_iterations?.length ? tel.residual_iterations : its;
          const resTraces: Array<{ name: string; x: number[]; y: number[] }> = [];
          for (const [rk, rv] of Object.entries(tel?.residuals || {})) {
            const pr = pairSeries(resXs, rv);
            if (pr) resTraces.push({ name: rk, ...pr });
          }

          const robTraces: Array<{ name: string; x: number[]; y: number[] }> = [];
          const pYp = pairSeries(its, tel?.forces?.yplus_avg);
          const pVm = pairSeries(its, tel?.forces?.v_max);
          if (pYp) robTraces.push({ name: "Mean Hull Wall y+", ...pYp });
          if (pVm) robTraces.push({ name: "Peak Domain Velocity V_max [m/s]", ...pVm });

          return (
            <div className="space-y-3">
              <div className="rounded-lg border border-sky-500/40 bg-[var(--bg-panel)] p-3 shadow-sm space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Activity className={`w-4 h-4 ${activeJob ? "text-emerald-500 animate-pulse" : "text-sky-500"}`} />
                    <div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[12.5px] font-bold">
                          {activeJob
                            ? `Live Run: ${activeJob.title}`
                            : tel?.available
                            ? tel.source === "live_stream"
                              ? "Live Run Stream"
                              : "Saved Solver History (Completed / Offline)"
                            : "Saved Solver History & Mid-Run Stop"}
                        </span>
                        <span
                          className={`px-1.5 py-0.2 rounded font-mono text-[9px] font-bold ${
                            activeJob
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : "bg-slate-500/15 text-[var(--text-secondary)]"
                          }`}
                        >
                          {activeJob ? "ACTIVE LIVE RUN" : "SAVED HISTORY (NOT RUNNING)"}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono text-[var(--text-secondary)]">
                        {stopReq
                          ? `Graceful Stop Requested (${stopReq}) — Waiting for iteration boundary…`
                          : String(
                              lat.task ||
                                prog.task ||
                                (tel?.available
                                  ? `${activeContextStrip} · Completed ${curIter} iterations`
                                  : `${activeContextStrip} · No solver iteration history stored in run folder (offline summary)`)
                            )}
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {curIter > 0 && (
                      <span className="px-2 py-0.5 rounded bg-sky-500/12 text-sky-700 dark:text-sky-300 font-mono text-[10.5px] font-bold">
                        Iter {curIter.toLocaleString()}
                        {maxIter ? ` / ${Number(maxIter).toLocaleString()}` : ""}
                      </span>
                    )}
                    <StatusBadge
                      text={lat.numerical_converged ? "NUM ✓" : "NUM …"}
                      tone={lat.numerical_converged ? "good" : "info"}
                    />
                    <StatusBadge
                      text={
                        lat.engineering_converged
                          ? `ENG ✓${typeof lat.band_pct === "number" ? ` (${lat.band_pct.toFixed(2)}%)` : ""}`
                          : `ENG …${typeof lat.band_pct === "number" ? ` (${lat.band_pct.toFixed(2)}%)` : ""}`
                      }
                      tone={lat.engineering_converged ? "good" : "warn"}
                    />
                  </div>
                </div>

                {(activeJob || pctVal > 0) && (
                  <div className="w-full h-1.5 rounded-full bg-[var(--bg-card)] overflow-hidden">
                    <div
                      className={`h-full transition-all duration-300 ${
                        stopReq ? "bg-amber-500" : activeJob ? "bg-emerald-500" : "bg-sky-500"
                      }`}
                      style={{ width: `${Math.max(3, Math.min(100, pctVal))}%` }}
                    />
                  </div>
                )}

                {onStopJob && (
                  <div className="space-y-1.5 pt-1 border-t border-[var(--border-subtle)]/70">
                    <div className="text-[10px] font-medium text-[var(--text-muted)]">
                      {activeJob
                        ? "Stop Controls Available — Fluent saves .cas.h5/.dat.h5 and runs post-processing at iteration boundary."
                        : "Stop Controls Inactive — Inspecting saved solver history (no Fluent solver job currently running)."}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        disabled={!activeJob || stopReq === "save"}
                        onClick={() => onStopJob("save")}
                        className="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 disabled:opacity-45 text-white text-[11px] font-bold flex items-center gap-1.5 shadow-xs"
                      >
                        <Square className="w-3 h-3 fill-current" />
                        <span>{stopReq === "save" ? "Saving & Post-Processing…" : "Stop & Post-Process Now"}</span>
                      </button>
                      <button
                        type="button"
                        disabled={!activeJob}
                        onClick={() => onStopJob("stage")}
                        className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold"
                      >
                        Finish Stage
                      </button>
                      <button
                        type="button"
                        disabled={!activeJob}
                        onClick={() => onStopJob("discard")}
                        className="px-2 py-1 rounded border border-amber-500/40 bg-amber-500/10 hover:bg-amber-500/20 disabled:opacity-45 text-amber-800 dark:text-amber-300 text-[10.5px] font-semibold"
                      >
                        Stop &amp; Discard
                      </button>
                      <button
                        type="button"
                        disabled={!activeJob}
                        onClick={() => onStopJob("terminate_discard")}
                        className="px-2 py-1 rounded bg-red-600 hover:bg-red-500 disabled:opacity-45 text-white text-[10.5px] font-bold"
                      >
                        Force Kill
                      </button>
                    </div>
                  </div>
                  </div>
                )}

                {tel?.available && (
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 pt-1 text-[11px]">
                    <div className="rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] px-2.5 py-1.5">
                      <div className="text-[9.5px] uppercase font-bold text-[var(--text-muted)]">Live R_T (100-it Mean)</div>
                      <div className="font-mono font-bold text-[12.5px] text-sky-600 dark:text-sky-400">
                        {lat.R_T_mean_N != null ? `${Number(lat.R_T_mean_N).toFixed(3)} N` : "—"}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--text-secondary)]">
                        Instant: {lat.R_T_N != null ? `${Number(lat.R_T_N).toFixed(3)} N` : "—"}
                      </div>
                    </div>
                    <div className="rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] px-2.5 py-1.5">
                      <div className="text-[9.5px] uppercase font-bold text-[var(--text-muted)]">Live Drag Split (R_F / R_P)</div>
                      <div className="font-mono font-bold text-[12px]">
                        {lat.R_F_N != null ? `${Number(lat.R_F_N).toFixed(2)} N` : "—"} /{" "}
                        {lat.R_P_N != null ? `${Number(lat.R_P_N).toFixed(2)} N` : "—"}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--text-secondary)]">
                        Band: {lat.band_pct != null ? `±${Number(lat.band_pct).toFixed(2)}%` : "computing…"}
                      </div>
                    </div>
                    <div className="rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] px-2.5 py-1.5">
                      <div className="text-[9.5px] uppercase font-bold text-[var(--text-muted)]">
                        Wall <span className="normal-case">y+</span> &amp; Peak V_<span className="normal-case">max</span>
                      </div>
                      <div className="font-mono font-bold text-[12px]">
                        y+ = {lat.yplus_avg != null ? Number(lat.yplus_avg).toFixed(1) : "—"}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--text-secondary)]">
                        V_max = {lat.v_max != null ? `${Number(lat.v_max).toFixed(2)} m/s` : "—"}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {forceTraces.length > 0 ? (
                <div className="h-[240px]">
                  <InteractiveTraceChart
                    title={
                      tel?.phase1_end
                        ? `Live Resistance Convergence (Bare Phase 1 ≤ Iter ${tel.phase1_end} → Self-Prop Phase 2)`
                        : "Live Resistance Convergence — R_T, 100-it Moving Mean, R_F & R_P [N]"
                    }
                    xLabel="Iteration [-]"
                    yLabel="Full-Ship Force [N]"
                    helpTopicId="s2_live_telemetry"
                    traces={forceTraces}
                  />
                </div>
              ) : (
                <div
                  data-testid="no-iteration-history-banner"
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]"
                >
                  No solver iteration history stored in run folder (offline summary). Launch PyFluent to stream per-iteration forces and residuals.
                </div>
              )}

              {spThrustTraces.length > 0 && (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
                  <div className="h-[225px]">
                    <InteractiveTraceChart
                      title="Self-Propulsion Loop — Thrust T vs R_T(SP) − F_D [N]"
                      xLabel="Iteration"
                      yLabel="Force [N]"
                      traces={spThrustTraces}
                    />
                  </div>
                  <div className="h-[225px]">
                    <InteractiveTraceChart
                      title="Self-Propulsion Loop — Shaft Speed [RPM]"
                      xLabel="Iteration"
                      yLabel="Shaft Speed [RPM]"
                      traces={spRpmTraces}
                    />
                  </div>
                </div>
              )}

              {resTraces.length > 0 && (
                <div className="h-[235px]">
                  <InteractiveTraceChart
                    title="Scaled Solver Equations Residuals (Log10)"
                    xLabel="Iteration [-]"
                    yLabel="Scaled Residual [-]"
                    helpTopicId="s2_live_telemetry"
                    logY
                    traces={resTraces}
                  />
                </div>
              )}

              {robTraces.length > 0 && (
                <div className="h-[215px]">
                  <InteractiveTraceChart
                    title="Mesh & Solver Robustness — Mean Hull Wall y+ & Peak Domain V_max [m/s]"
                    xLabel="Iteration"
                    yLabel="Monitor Value"
                    traces={robTraces}
                  />
                </div>
              )}
            </div>
          );
        })()}

        {/* Single-Chart Switcher Tab: Flow & Wake Plots with Responsive Size + Full-Size Modal */}
        {subTab === "interactive" && (
          <div className="space-y-3">
            <div className="px-2.5 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[10px] font-mono tabular-nums text-[var(--text-secondary)] flex flex-wrap items-center justify-between gap-1">
              <span>{activeContextStrip}</span>
              <span className="font-bold text-[var(--text-primary)]">
                {isSelfPropStage
                  ? `Wake Source: ${wakeProvenanceLabel}`
                  : isEmpiricalBench
                  ? "Tier: T1 Empirical Baseline (3D CFD wake overlay hidden)"
                  : hl
                  ? "Tier: T3 3D VOF CFD + T1 Holtrop Ref"
                  : "Tier: T1 Empirical Baseline"}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[11px] font-semibold">
              {(
                [
                  { id: "wake", label: "Stern Wake Disk" },
                  { id: "curve", label: "Speed–Drag Curve" },
                  { id: "waves", label: "Wave Profile" },
                  { id: "figures", label: "Wall y+ & Figures" },
                ] as const
              ).map((pv) => (
                <button
                  key={pv.id}
                  type="button"
                  onClick={() => setPlotView(pv.id)}
                  className={`flex-1 py-1 px-1.5 rounded transition-colors whitespace-nowrap ${
                    plotView === pv.id
                      ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {pv.label}
                </button>
              ))}
            </div>

            {plotView === "wake" &&
              (isEmpiricalBench ? (
                <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/8 p-4 text-center space-y-2 text-[11.5px]">
                  <div className="font-bold text-[var(--text-primary)]">
                    3D CFD Wake Disk Hidden on Empirical Estimate View
                  </div>
                  <p className="text-[11px] text-[var(--text-secondary)]">
                    Holtrop–Mennen (1984) is an empirical T1 speed–resistance curve and does not compute a 3D stern wake field.
                  </p>
                  <div className="flex flex-wrap justify-center gap-2">
                    <button
                      type="button"
                      onClick={() => setPlotView("curve")}
                      className="px-2.5 py-1 rounded ms-cta-execute text-[10.5px]"
                    >
                      View Speed–Drag Curve
                    </button>
                    {onSelectSubject && (
                      <button
                        type="button"
                        onClick={() => onSelectSubject("resistance_results")}
                        className="px-2.5 py-1 rounded ms-cta-nav text-[10.5px]"
                      >
                        Switch to CFD Forces &amp; Wake →
                      </button>
                    )}
                  </div>
                </div>
              ) : wakePolar2D ? (
                <div className="space-y-1.5">
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => setExpandedPlot("wake")}
                      className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                    >
                      <Maximize2 className="w-3 h-3" /> Full-Size View
                    </button>
                  </div>
                  <div className="min-h-[340px]">
                    <PolarWakeDiskChart
                      wakePolar={wakePolar2D}
                      availableModes={availableFlowModes}
                      onChangeMode={onChangeFlowMode}
                    />
                  </div>
                </div>
              ) : (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                  Open a solved project or run Ansys Fluent VOF to inspect 2D stern polar wake contours and harmonics.
                </div>
              ))}

            {plotView === "curve" && (
              <div className="space-y-3">
                {state.hydro.holtrop_curve.length > 1 ? (
                  <div className="space-y-1">
                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={() => setExpandedPlot("curve")}
                        className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                      >
                        <Maximize2 className="w-3 h-3" /> Full-Size View
                      </button>
                    </div>
                    <div className="h-[340px]">
                      <MultiCurveChart
                        title="Ship Resistance & Speed Reference Curve"
                        xLabel="Ship / Model Speed [knots]"
                        yLabel="Resistance R_T [N]"
                        xValues={state.hydro.holtrop_curve.map((p) => p.speed_kn)}
                        series={[
                          {
                            name: "Holtrop Baseline R_T [N] (T1 Empirical)",
                            values: state.hydro.holtrop_curve.map((p) => p.R_T_N),
                            color: "#0284c7",
                            dashed: Boolean(hl),
                          },
                        ]}
                        markerPoint={
                          hl?.R_T_N
                            ? {
                                x: state.hydro.speed_kn,
                                y: Number(hl.R_T_N),
                                label: `CFD ${Number(hl.R_T_N).toFixed(2)} N`,
                              }
                            : null
                        }
                      />
                    </div>
                  </div>
                ) : (
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                    Load a hull geometry to compute the speed–resistance curve.
                  </div>
                )}

                {state.waves_preview?.enabled && state.waves_preview.spectral && (() => {
                  const spw = state.waves_preview.spectral;
                  const sMax = Math.max(...spw.S_m2s, 1e-12);
                  const rMax = Math.max(...spw.rao_kN_per_m2, 1e-12);
                  return (
                    <div className="h-[260px]">
                      <MultiCurveChart
                        title={`Incident Wave Spectrum (STAWAVE-2 Screening) — Est. R_AW ≈ ${state.waves_preview.added_resistance_est_N} N`}
                        xLabel="Wave Frequency ω [rad/s]"
                        yLabel="Normalized S_ζ(ω) & RAO [-]"
                        xValues={spw.omega_rad_s}
                        series={[
                          {
                            name: "Wave Energy S_ζ / S_max",
                            values: spw.S_m2s.map((v) => Number((v / sMax).toFixed(4))),
                            color: "#0284c7",
                          },
                          {
                            name: "Hull STAWAVE-2 RAO / RAO_max",
                            values: spw.rao_kN_per_m2.map((v) => Number((v / rMax).toFixed(4))),
                            color: "#d97706",
                            dashed: true,
                          },
                        ]}
                      />
                    </div>
                  );
                })()}
              </div>
            )}

            {plotView === "waves" && (
              <div className="space-y-3">
                {(ic.wave_profile || ic.wave_cuts) && (
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => setExpandedPlot("waves")}
                      className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                    >
                      <Maximize2 className="w-3 h-3" /> Full-Size View
                    </button>
                  </div>
                )}
                {ic.wave_profile ? (
                  <div className="h-[340px]">
                    <InteractiveTraceChart
                      title="Hull Wave Elevation Profile ζ(x/L)"
                      xLabel="Normalized Hull Station x / L"
                      yLabel="Wave Elevation ζ [m]"
                      traces={ic.wave_profile.traces}
                    />
                  </div>
                ) : ic.wave_cuts ? (
                  <div className="h-[340px]">
                    <InteractiveTraceChart
                      title="Longitudinal Kelvin Wave Cuts (y/L Transsects)"
                      xLabel="x / L"
                      yLabel="Wave Elevation ζ / L"
                      traces={ic.wave_cuts.traces}
                    />
                  </div>
                ) : (
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                    Run VOF post-processing to inspect longitudinal wave profile and Kelvin wave cuts.
                  </div>
                )}
                {ic.resistance_x && (
                  <div className="h-[270px]">
                    <InteractiveTraceChart
                      title="Longitudinal Drag Accumulation Along Hull"
                      xLabel="Normalized Station x / L"
                      yLabel="dR/dx [N/m]"
                      traces={ic.resistance_x.traces}
                    />
                  </div>
                )}
              </div>
            )}

            {plotView === "figures" && (
              <div className="space-y-3">
                {ic.yplus_hist && (
                  <div className="h-[260px]">
                    <InteractiveTraceChart
                      title="Wetted Hull Wall y+ Area Histogram"
                      xLabel="Wall y+"
                      yLabel="Wetted Area Fraction"
                      traces={ic.yplus_hist.traces}
                    />
                  </div>
                )}
                {pics.length > 0 ? (
                  <div className="space-y-2.5">
                    {pics.map((p) => (
                      <DiagnosticFigureCard
                        key={p.key}
                        title={p.title}
                        path={p.path}
                        contextCaption={activeContextStrip}
                        onOpenPath={onOpenPath}
                      />
                    ))}
                  </div>
                ) : !ic.yplus_hist ? (
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                    Run Post-Processing to populate wall y+ histograms and diagnostic figures.
                  </div>
                ) : null}
              </div>
            )}
          </div>
        )}

        {subTab === "queue" && (
          <div className="space-y-3">
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-[12px] font-bold">
                  {isSelfPropStage ? "Powering & CFD Engineering Reports" : "Resistance & Wake Engineering Reports"}
                </div>
                <div className="text-[10.5px] text-[var(--text-muted)]">
                  Download standalone CFD reports or open Stage 6 Master Dossiers
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {Object.entries(res.reports || {}).map(([kind, path]) => (
                  <div
                    key={kind}
                    className="inline-flex items-center rounded bg-adriti-navy text-white dark:bg-sky-600 text-[11px] font-semibold uppercase overflow-hidden"
                  >
                    <a
                      href={getFileDownloadUrl(path)}
                      download
                      title={`Download ${kind.toUpperCase()} report`}
                      className="flex items-center gap-1 px-2.5 py-1 hover:bg-white/10"
                    >
                      <Download className="w-3 h-3" /> {kind}
                    </a>
                    <button
                      type="button"
                      onClick={() => onOpenPath(path)}
                      title="Open locally"
                      className="px-1.5 py-1 border-l border-white/20 hover:bg-white/15"
                    >
                      <ExternalLink className="w-3 h-3" />
                    </button>
                  </div>
                ))}
                {onOpenReportsHub && (
                  <button
                    type="button"
                    onClick={() => onOpenReportsHub("cfd")}
                    className="px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-bold"
                  >
                    6 · Dossiers →
                  </button>
                )}
              </div>
            </div>

            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-[12px] font-bold">Overnight Batch Run Queue</div>
                  <div className="text-[11px] text-[var(--text-muted)]">{extras?.run_queue?.describe}</div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onQueueAction({ action: "start" })}
                    disabled={!qJobs.length}
                    className="px-2.5 py-1 rounded bg-amber-500 text-slate-950 font-bold text-[11px] disabled:opacity-40"
                  >
                    Start Queue
                  </button>
                  <button
                    type="button"
                    onClick={() => onQueueAction({ action: "clear", finished_only: true })}
                    disabled={!qJobs.length}
                    className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[11px] disabled:opacity-40"
                  >
                    Clear Finished
                  </button>
                </div>
              </div>

              {qJobs.length > 0 ? (
                <div className="divide-y divide-[var(--border-subtle)]/50 text-[11px] font-mono">
                  {qJobs.map((j) => (
                    <div key={j.id} className="py-1.5 flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="font-bold truncate">
                          #{j.id} {j.label} <span className="opacity-70">[{j.kind} · {j.state}]</span>
                        </div>
                        {j.summary && <div className="text-[10.5px] text-[var(--text-muted)] truncate">{j.summary}</div>}
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => onQueueAction({ action: "load", id: j.id })}
                          className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                        >
                          Load
                        </button>
                        <button
                          type="button"
                          onClick={() => onQueueAction({ action: "requeue", id: j.id })}
                          className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                        >
                          Requeue
                        </button>
                        {j.work_dir && (
                          <button
                            type="button"
                            onClick={() => onOpenPath(j.work_dir)}
                            className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]"
                          >
                            Folder
                          </button>
                        )}
                        <button
                          type="button"
                          aria-label={`Remove queued job #${j.id}`}
                          title={`Remove queued job #${j.id}`}
                          onClick={() => onQueueAction({ action: "remove", id: j.id })}
                          className="p-0.5 text-red-500"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[11.5px] text-[var(--text-muted)] py-3 text-center">
                  No jobs queued yet — open &ldquo;Overnight Batch Run Queue&rdquo; on the left to line up multiple draughts, speeds, or hulls.
                </div>
              )}
            </div>

            {swPrev.length > 0 && (
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-[12px] font-bold">Planned Speed Sweep Points &amp; Wall y+ Preview</div>
                </div>
                <table className="w-full text-[11px] font-mono tabular-nums">
                  <thead className="bg-[var(--bg-card)] text-[var(--text-muted)]">
                    <tr>
                      <th className="px-2 py-1 text-left">#</th>
                      <th className="px-2 py-1 text-right">V [m/s]</th>
                      <th className="px-2 py-1 text-right">V [kn]</th>
                      <th className="px-2 py-1 text-right">Fn</th>
                      <th className="px-2 py-1 text-right">Est. Hull y+</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]/50">
                    {swPrev.map((r) => (
                      <tr key={r.idx}>
                        <td className="px-2 py-1">{r.idx}</td>
                        <td className="px-2 py-1 text-right">{r.V_ms}</td>
                        <td className="px-2 py-1 text-right">{r.V_kn}</td>
                        <td className="px-2 py-1 text-right">{r.Fn}</td>
                        <td className="px-2 py-1 text-right">{r.yplus_est ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {subTab === "gallery" && (
          <div className="space-y-3">
            {pics.length > 0 ? (
              pics.map((p) => (
                <DiagnosticFigureCard
                  key={p.key}
                  title={p.title}
                  path={p.path}
                  contextCaption={activeContextStrip}
                  onOpenPath={onOpenPath}
                />
              ))
            ) : (
              <div className="text-[12px] text-[var(--text-muted)] py-8 text-center">
                Run the Hydrostatics or Post-Processing stage to populate wave-profile, convergence, and wall-y+ diagnostic figures here.
              </div>
            )}
          </div>
        )}
      </div>

      {/* Expand / Full-Size Plot Modal */}
      {expandedPlot && (
        <div
          className="fixed inset-0 z-80 bg-black/65 flex items-center justify-center p-4"
          onClick={() => setExpandedPlot(null)}
        >
          <div
            className="w-full max-w-4xl h-[78vh] rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 flex flex-col gap-2 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2">
              <span className="text-[13px] font-bold text-[var(--text-primary)]">
                {expandedPlot === "wake"
                  ? "Stern Nominal Wake Disk (Full Size)"
                  : expandedPlot === "curve"
                  ? "Ship Resistance & Speed Curve (Full Size)"
                  : "Hull Wave Elevation Profile (Full Size)"}
              </span>
              <button
                type="button"
                aria-label="Close full-size plot"
                onClick={() => setExpandedPlot(null)}
                className="p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 min-h-0">
              {expandedPlot === "wake" && wakePolar2D && (
                <PolarWakeDiskChart
                  wakePolar={wakePolar2D}
                  availableModes={availableFlowModes}
                  onChangeMode={onChangeFlowMode}
                />
              )}
              {expandedPlot === "curve" && state.hydro.holtrop_curve.length > 1 && (
                <MultiCurveChart
                  title="Ship Resistance & Speed Reference Curve"
                  xLabel="Ship / Model Speed [knots]"
                  yLabel="Resistance R_T [N]"
                  xValues={state.hydro.holtrop_curve.map((p) => p.speed_kn)}
                  series={[
                    {
                      name: "Holtrop Baseline R_T [N] (T1 Empirical)",
                      values: state.hydro.holtrop_curve.map((p) => p.R_T_N),
                      color: "#0284c7",
                      dashed: Boolean(hl),
                    },
                  ]}
                  markerPoint={
                    hl?.R_T_N
                      ? {
                          x: state.hydro.speed_kn,
                          y: Number(hl.R_T_N),
                          label: `CFD ${Number(hl.R_T_N).toFixed(2)} N`,
                        }
                      : null
                  }
                />
              )}
              {expandedPlot === "waves" && (ic.wave_profile || ic.wave_cuts) && (
                <InteractiveTraceChart
                  title={ic.wave_profile ? "Hull Wave Elevation Profile ζ(x/L)" : "Longitudinal Kelvin Wave Cuts"}
                  xLabel="Normalized Hull Station x / L"
                  yLabel="Wave Elevation ζ [m]"
                  traces={(ic.wave_profile || ic.wave_cuts)!.traces}
                />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
