import { JobPanel, RefinementPlanner, useRecovery } from "./Assurance";
import React, { useEffect, useState, useRef } from "react";
import {
  Activity,
  Aperture,
  ArrowLeft,
  ArrowRight,
  ArrowLeftRight,
  Box,
  Boxes,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  ClipboardCheck,
  Clock,
  Compass,
  Download,
  Eye,
  EyeOff,
  Files,
  FolderOpen,
  Gauge,
  Grid3X3,
  History,
  Layers,
  Maximize,
  Menu,
  Minimize,
  Moon,
  PanelLeft,
  PanelRight,
  Play,
  Plus,
  RotateCcw,
  Save,
  Search,
  Settings2,
  Ship,
  SlidersHorizontal,
  Square,
  Sun,
  Undo2,
  Upload,
  Waves,
  X,
  Workflow,
  ChartNoAxesCombined,
  ScanLine,
  TriangleAlert,
  Database,
} from "lucide-react";
import type {
  AsyncActionState,
  InspectorDetailMode,
  InspectorSubjectId,
  PendingEditEntry,
  PipelineStageStatus,
  ProjectMenuAction,
  StudioId,
  StudioState,
  ValidationFieldError,
  WorkTabId,
} from "../types";
import { validationWorkspace } from "../features.json";
import {
  DEFAULT_SUBJECT_BY_STAGE,
  PIPELINE_TREE_SPEC,
  PipelineStageSpec,
  PipelineSubjectNode,
  SUBJECT_STAGE_MAP,
  getPreferredSetupTabForSubject,
  isReviewCapableSubject,
  projectExamples,
} from "../navigation";
import { ApiError, api, requestJson } from "../api/client";
import { Explorer, Validation, Chart, exportCsv, fmt } from "./Research";
import { PathChip, ProvenanceBadge, resolveEffectiveScaleInfo, resolveStageProvenance } from "./ui/Primitives";
import { normalizeSubjectId } from "../App";

const tabs = [
  ["Design", Box],
  ["Solve", Play],
  ["Review", ChartNoAxesCombined],
  ["Explorer", Compass],
  ...(validationWorkspace ? [["Validation", ClipboardCheck] as const] : []),
] as const;
type Tab = WorkTabId;

interface Props {
  layoutMode: "3d_focus" | "split" | "quad_analytics";
  replay: boolean;
  compareBlades: boolean;
  state: StudioState;
  stage: StudioId;
  navSeq?: number;
  select: (v: StudioId) => void;
  selectedSubject?: InspectorSubjectId | null;
  onSelectSubject?: (subject: InspectorSubjectId | null) => void;
  detailMode?: InspectorDetailMode;
  onDetailModeChange?: (mode: InspectorDetailMode) => void;
  workTab?: Tab;
  onWorkTabChange?: (tab: Tab) => void;
  validationErrors?: ValidationFieldError[];
  onClearValidationErrors?: () => void;
  pendingEdits?: Record<string, PendingEditEntry>;
  onPendingEdit?: (key: string, entry: PendingEditEntry | null) => void;
  asyncAction?: AsyncActionState;
  asyncStartedAt?: number | null;
  onRunAsync?: (label: string, fn: () => Promise<StudioState | void>) => Promise<void>;
  onUndo?: () => Promise<void> | void;
  canUndo?: boolean;
  undoLabel?: string;
  undoEpoch?: number;
  pushUndoSnapshot?: (label: string) => void;
  dark: boolean;
  project: (act: ProjectMenuAction) => Promise<void>;
  load: (path: string) => Promise<void>;
  theme: () => void;
  help: () => void;
  palette: () => void;
  doctor: () => void;
  settings: () => void;
  autopilot: () => void;
  run: () => Promise<void>;
  toggleMesh: () => void;
  mesh: boolean;
  update: (s: StudioState, geometry?: boolean) => Promise<void>;
  preview: (n: number | null) => void;
  notify: (text: string, tone?: "ok" | "warn") => void;
  logs: string[];
  onCheck: (r: Record<string, any>[]) => void;
  checks: Record<string, any>[] | null;
  viewer: React.ReactNode;
  inspector: React.ReactNode;
  analytics: React.ReactNode;
  reports: React.ReactNode;
  detailBar: React.ReactNode;
}

const stages = [
  ["hull", "Geometry Setup", Ship],
  ["cfd", "Resistance", Waves],
  ["propulsor", "Propulsor", Aperture],
  ["selfprop", "Self-propulsion", Workflow],
  ["dynamics", "Ship dynamics", Activity],
  ["reports", "Reports & studies", Files],
] as const;

const runText: Record<StudioId, string> = {
  hull: "Run checks",
  cfd: "Run Fluent",
  propulsor: "Design propeller",
  selfprop: "Estimate coupling",
  dynamics: "Evaluate dynamics",
  reports: "Build report",
  studies: "Build study",
};

const WORKFLOW_ORDER: StudioId[] = ["hull", "cfd", "propulsor", "selfprop", "dynamics", "reports"];

const STAGE_NEXT_LABEL: Record<StudioId, string> = {
  hull: "Next: 2 · Resistance",
  cfd: "Next: 3 · Propulsor",
  propulsor: "Next: 4 · Self-propulsion",
  selfprop: "Next: 5 · Ship dynamics",
  dynamics: "Next: 6 · Reports & studies",
  reports: "Review Master Dossier",
  studies: "Review Master Dossier",
};

const SUBJECT_ICON_MAP: Partial<Record<InspectorSubjectId, typeof Box>> = {
  hull_surface: Box,
  waterplane: Waves,
  appendages: SlidersHorizontal,
  propeller: Aperture,
  flow_domain: Boxes,
  refinements: Grid3X3,
  flow_direction: ArrowRight,
  hull_checks: ClipboardCheck,
  speed_waves: Waves,
  solver_physics: Gauge,
  resistance_results: ChartNoAxesCombined,
  empirical_bench: Activity,
  propulsor: Aperture,
  blade_sections: Layers,
  parametric_curves: SlidersHorizontal,
  propulsor_verification: CheckCircle2,
  self_propulsion: Workflow,
  maneuvering_turning: Compass,
  maneuvering_zigzag: Activity,
  crash_stop: Square,
  autopilot: Workflow,
  seakeeping: Waves,
  report_unified: Files,
  report_cfd: Files,
  report_propulsor: Files,
  report_studies: Database,
  report_validation: ClipboardCheck,
};

const SUBJECT_EYE_LAYERS: Partial<Record<InspectorSubjectId, string[]>> = {
  hull_surface: ["hull"],
  waterplane: ["waterline"],
  appendages: ["rudder"],
  propeller: ["propeller"],
  flow_domain: ["domain"],
  refinements: ["bois"],
  flow_direction: ["flow_arrow"],
  propulsor: ["rotor"],
};

interface Point {
  model?: string;
  warnings?: string[];
  speed: number;
  force: number;
  power: number;
  fn: number;
}

interface Case {
  hull: string;
  projectKey: string;
  id: string;
  method: string;
  point: Point;
  points: Point[];
  warnings: string[];
  draft: number;
  trim: number;
  rho: number;
  time: string;
}

const sendView = (detail: string) => window.dispatchEvent(new CustomEvent("studio-view", { detail }));

function Value({ label, n, unit }: { label: string; n: React.ReactNode; unit?: string }) {
  return (
    <div className="ms-value">
      <span>{label}</span>
      <b>
        {n ?? "—"} <small>{unit}</small>
      </b>
    </div>
  );
}

function Field({
  label,
  unit,
  value,
  undoEpoch,
  min,
  max,
  step,
  commit,
  preview,
  reset,
  unitSelector,
}: {
  label: string;
  unit: string;
  value: number;
  undoEpoch?: number;
  min: number;
  max: number;
  step: number;
  commit: (v: number) => void;
  preview?: (v: number) => void;
  reset?: () => void;
  unitSelector?: React.ReactNode;
}) {
  const [v, set] = useState(String(+value.toFixed(6)));
  const [fieldErr, setFieldErr] = useState("");
  useEffect(() => {
    set(String(+value.toFixed(6)));
    setFieldErr("");
  }, [value, undoEpoch]);
  const apply = (raw: string) => {
    const num = Number(raw);
    if (raw.trim() === "" || !Number.isFinite(num)) {
      setFieldErr(`Enter a valid number for ${label}.`);
      set(String(+value.toFixed(6)));
      reset?.();
      return;
    }
    if (num < min || num > max) {
      setFieldErr(`${label} must be between ${+min.toFixed(4)} and ${+max.toFixed(4)} ${unit}.`);
      set(String(+value.toFixed(6)));
      reset?.();
      return;
    }
    setFieldErr("");
    if (num !== +value.toFixed(6)) commit(num);
    else reset?.();
  };
  return (
    <label className="ms-field">
      <span>{label}</span>
      <span className="ms-field-inputs">
        <span className="ms-field-box">
          <input
            aria-label={label}
            type="number"
            value={v}
            min={min}
            max={max}
            step="any"
            data-step={step}
            onChange={(e) => {
              set(e.target.value);
              const n = Number(e.target.value);
              if (e.target.value.trim() === "" || !Number.isFinite(n)) {
                setFieldErr(`Enter a valid number.`);
              } else if (n < min || n > max) {
                setFieldErr(`Range: ${+min.toFixed(4)}–${+max.toFixed(4)} ${unit}`);
              } else {
                setFieldErr("");
              }
            }}
            onBlur={(e) => apply(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
              if (e.key === "Escape") {
                e.currentTarget.value = String(+value.toFixed(6));
                set(e.currentTarget.value);
                setFieldErr("");
                reset?.();
              }
            }}
          />
          {!unitSelector && <small>{unit}</small>}
        </span>
        {unitSelector}
      </span>
      {fieldErr && <span className="ms-field-err" role="alert">{fieldErr}</span>}
      {preview && (
        <input
          type="range"
          aria-label={label + " preview"}
          min={min}
          max={max}
          step={step}
          value={Number.isFinite(Number(v)) ? v : value}
          onChange={(e) => {
            set(e.target.value);
            preview(+e.target.value);
          }}
          onPointerUp={(e) => apply(e.currentTarget.value)}
          onKeyUp={(e) => apply(e.currentTarget.value)}
          onPointerCancel={() => {
            set(String(value));
            reset?.();
          }}
        />
      )}
    </label>
  );
}

function Quick({
  started,
  busy,
  p,
  execute,
  advanced,
  solving,
}: {
  p: Props;
  execute: (fn: () => Promise<any>, label?: string) => void;
  advanced: () => void;
  solving: boolean;
  started: () => Promise<void>;
  busy: boolean;
}) {
  const { state: s } = p,
    h = s.hydro,
    m = s.mesh_details,
    one = (v: any) => p.update(v);
  const hydro = (patch: any) =>
    execute(async () => {
      p.pushUndoSnapshot?.("Hydrostatics update");
      try {
        await p.update(await api.updateHydro(patch), "trim_deg" in patch);
      } finally {
        p.preview(null);
      }
    });
  const mesh = (patch: any) =>
    execute(async () => {
      p.pushUndoSnapshot?.("Mesh sizing update");
      await one(await api.updateDomain({ mesh: patch }));
    });
  const H = Math.max(0.01, h.top_z - h.keel_z);
  const scaleInfo = resolveEffectiveScaleInfo(s);
  const speedAtScale = scaleInfo.effectiveAtScale;
  const scaleLambda = Math.max(1, Number(s.project.scale_ratio || 1));
  const rawCfgUnit = String(s.cfd_extras?.speed_unit || s.project.cfg?.speed?.unit || "m/s").toLowerCase();
  const initialUnit: "m/s" | "kn" | "Fn" = rawCfgUnit === "kn" ? "kn" : rawCfgUnit === "fn" ? "Fn" : "m/s";
  const [speedUnit, setSpeedUnit] = useState<"m/s" | "kn" | "Fn">(initialUnit);
  useEffect(() => {
    setSpeedUnit(initialUnit);
  }, [initialUnit]);

  const speedDisplayMs = speedAtScale === "ship" ? h.speed_ms * Math.sqrt(scaleLambda) : h.speed_ms;
  const speedDisplayKn = speedAtScale === "ship" ? h.speed_kn * Math.sqrt(scaleLambda) : h.speed_kn;
  const speedVal = speedUnit === "kn" ? speedDisplayKn : speedUnit === "Fn" ? h.froude : speedDisplayMs;
  const speedMax = speedUnit === "Fn" ? 5 : speedUnit === "kn" ? 120 : 150;
  const speedStep = speedUnit === "Fn" ? 0.01 : 0.1;

  return (
    <div className="ms-quick">
      <h4>
        <SlidersHorizontal />
        Operating point
      </h4>
      {!s.project.hull_loaded ? (
        <div className="ms-inline-empty">
          <p>Import geometry or open a demonstration to configure Draft, Trim, and Speed.</p>
          <button type="button" className="ms-primary" onClick={() => void p.project("open_hull")}>
            <Upload />
            Import hull CAD…
          </button>
        </div>
      ) : (
        <>
          <Field
            label="Draft"
            unit="m"
            min={H / 1000}
            max={H * 0.999}
            value={h.draft}
            undoEpoch={p.undoEpoch}
            step={H > 2 ? 0.01 : 0.0001}
            preview={(v) => p.preview(v + h.keel_z)}
            reset={() => p.preview(null)}
            commit={(draft) => hydro({ draft, waterline_mode: "draft" })}
          />
          <Field
            label="Trim"
            unit="°"
            value={h.trim_deg}
            undoEpoch={p.undoEpoch}
            min={-45}
            max={45}
            step={0.1}
            commit={(trim_deg) => hydro({ trim_deg })}
          />
          <Field
            label={scaleInfo.speedLabel}
            unit={speedUnit}
            value={speedVal}
            undoEpoch={p.undoEpoch}
            min={0}
            max={speedMax}
            step={speedStep}
            unitSelector={
              <select
                aria-label="Speed units"
                className="ms-unit-select"
                value={speedUnit}
                onChange={(e) => {
                  const nextU = e.target.value as "m/s" | "kn" | "Fn";
                  setSpeedUnit(nextU);
                  void execute(async () => {
                    await one(
                      await api.updateCfdConfig({
                        speed: { unit: nextU },
                      })
                    );
                  }, "Updating speed unit");
                }}
              >
                <option value="m/s">m/s</option>
                <option value="kn">kn</option>
                <option value="Fn">Fn</option>
              </select>
            }
            commit={(value) =>
              execute(async () => {
                p.pushUndoSnapshot?.("Speed update");
                await one(await api.updateCfdConfig({ speed: { value, unit: speedUnit, at_scale: speedAtScale } }));
              })
            }
          />
          {h.speed_ms <= 0 && (
            <div className="ms-caution" role="alert">
              <TriangleAlert />
              <span>Speed is 0 {speedUnit}. Set a positive speed (&gt; 0) before running resistance or powering.</span>
            </div>
          )}
          <Value label="Froude number" n={fmt(h.froude)} />
          <Value label="Water density" n={fmt(h.rho)} unit="kg/m³" />
        </>
      )}
      {s.project.hull_loaded && (s.project.hull_path || s.project.hull_name) && (
        <div className="mt-2 space-y-1">
          <PathChip path={s.project.hull_path || s.project.hull_name || ""} label="CAD" compact />
          <div className="text-[11.5px] text-[var(--muted)] leading-snug">
            {scaleInfo.operatingPointNote}
          </div>
        </div>
      )}
      {s.hull_details?.warnings && s.hull_details.warnings.length > 0 && (
        <div className="ms-caution mt-2" role="status">
          <TriangleAlert />
          <span>{s.hull_details.warnings[0]}</span>
        </div>
      )}
      <h4>
        <Grid3X3 />
        Mesh controls
      </h4>
      <div className="ms-segment">
        {["coarse", "medium", "fine"].map((q) => (
          <button key={q} aria-pressed={m?.quality === q} onClick={() => mesh({ quality: q })}>
            {q}
          </button>
        ))}
      </div>
      <Field
        label="Size factor"
        unit="×"
        min={0.5}
        max={2}
        step={0.05}
        value={m?.size_factor ?? 1}
        undoEpoch={p.undoEpoch}
        commit={(size_factor) => mesh({ size_factor })}
      />
      <Value label="Target y⁺" n={h.prism?.target_yplus} />
      <Value label="First layer" n={fmt(h.prism?.first_height_mm)} unit="mm" />
      {m?.cell_budget?.total != null && (
        <Value label="Estimated cells" n={m.cell_budget.total.toLocaleString("en-US")} />
      )}
      <button className="ms-outline" aria-pressed={p.mesh} onClick={p.toggleMesh}>
        <ScanLine />
        {p.mesh ? "Hide" : "Preview"} mesh sizing
      </button>
      {solving && (
        <>
          {s.project.hull_loaded && (
            <RefinementPlanner
              key={JSON.stringify([s.project.work_dir, s.project.hull_path, h.draft, h.trim_deg, m?.quality, m?.size_factor])}
              state={s}
              execute={execute}
              update={p.update}
              started={started}
              busy={busy}
            />
          )}
          <h4>
            <Gauge />
            Solver
          </h4>
          <Value label="Fluent" n={s.hardware.active_fluent_label || "Undetected"} />
          <Value label="CPU threads" n={s.hardware.cpu_count} />
        </>
      )}
      <button className="ms-link" onClick={advanced}>
        <Settings2 />
        All {solving ? "solver" : "geometry"} settings
        <ChevronRight />
      </button>
    </div>
  );
}

function SolveGate({
  p,
  execute,
  advanced,
  started,
  busy,
  canEstimateResistance,
  estimateBlocker,
  fluentAvailable,
  onEstimate,
  onLaunchFluent,
  onSwitchTab,
  onJumpToFix,
  onOpenChecks,
  onRunChecks,
  checksBusy = false,
  rawChecks,
  checkCounts,
}: {
  p: Props;
  execute: (fn: () => Promise<any>, label?: string) => void;
  advanced: () => void;
  started: () => Promise<void>;
  busy: boolean;
  canEstimateResistance: boolean;
  estimateBlocker: ValidationFieldError | null;
  fluentAvailable: boolean;
  onEstimate: () => void;
  onLaunchFluent: () => void;
  onSwitchTab: (tab: Tab) => void;
  onJumpToFix: (stage?: StudioId | string, subject?: InspectorSubjectId | string) => void;
  onOpenChecks: (filter?: "all" | "fail" | "warn" | "pass") => void;
  onRunChecks: () => void;
  checksBusy?: boolean;
  rawChecks: Record<string, any>[];
  checkCounts: { fail: number; warn: number; pass: number };
}) {
  const s = p.state;
  const h = s.hydro;
  const m = s.mesh_details;
  const pr = s.project;
  const job = s.jobs.active;
  const scaleInfo = resolveEffectiveScaleInfo(s);
  const scaleMode = scaleInfo.isFullScaleShip ? "1:1 Full Ship" : `1:${pr.scale_ratio || 1} ${scaleInfo.scaleBadgeRole}`;
  const hasCfd = Boolean(s.cfd_results?.available);
  const cfdProv = resolveStageProvenance(s, "cfd");

  return (
    <div className="ms-solve-gate" data-testid="solve-readiness-gate">
      <div className="ms-solve-card">
        <div className="ms-solve-card-title">
          <span>Solve Readiness Gate</span>
          <ProvenanceBadge info={cfdProv} scopeLabel="Resistance" compact />
        </div>
        <div className="ms-solve-prereq-list">
          <div className="ms-solve-prereq-item">
            <div className="ms-solve-prereq-main">
              {pr.hull_loaded ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" aria-hidden="true" />
              ) : (
                <TriangleAlert className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0" aria-hidden="true" />
              )}
              <span>{pr.hull_loaded ? `Hull CAD: ${pr.hull_name}` : "Hull CAD missing"}</span>
            </div>
            {!pr.hull_loaded && (
              <button type="button" className="ms-link" onClick={() => void p.project("open_hull")}>
                Import →
              </button>
            )}
          </div>

          <div className="ms-solve-prereq-item">
            <div className="ms-solve-prereq-main">
              {h.speed_ms > 0 ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" aria-hidden="true" />
              ) : (
                <TriangleAlert className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0" aria-hidden="true" />
              )}
              <span>
                {h.speed_ms > 0
                  ? `Speed: ${fmt(h.speed_ms)} m/s (${fmt(h.speed_kn)} kn · Fn ${fmt(h.froude)})`
                  : "Speed must be > 0 before solving"}
              </span>
            </div>
            {h.speed_ms <= 0 && (
              <button type="button" className="ms-link" onClick={() => onJumpToFix("cfd", "speed_waves")}>
                Set speed →
              </button>
            )}
          </div>

          <div className="ms-solve-prereq-item">
            <div className="ms-solve-prereq-main">
              {checksBusy ? (
                <Clock className="w-3.5 h-3.5 text-sky-600 dark:text-sky-400 shrink-0 animate-spin" aria-hidden="true" />
              ) : rawChecks.length === 0 ? (
                <Clock className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" aria-hidden="true" />
              ) : checkCounts.fail > 0 ? (
                <TriangleAlert className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0" aria-hidden="true" />
              ) : checkCounts.warn > 0 ? (
                <TriangleAlert className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" aria-hidden="true" />
              )}
              <span className="flex items-center gap-1.5 flex-wrap">
                {checksBusy ? (
                  <span>Setup checks: Running preflight verification…</span>
                ) : rawChecks.length === 0 ? (
                  <>
                    <span>Setup checks: Not Run</span>
                    <span className="ms-tag REVIEW">Not Run</span>
                  </>
                ) : (
                  <>
                    <span>
                      {checkCounts.fail > 0
                        ? `${checkCounts.pass} passed · ${checkCounts.warn} warnings · ${checkCounts.fail} failed`
                        : `${checkCounts.pass} passed · ${checkCounts.warn} warnings`}
                    </span>
                    <span
                      className={`ms-tag ${
                        checkCounts.fail > 0 ? "FAIL" : checkCounts.warn > 0 ? "REVIEW" : "PASS"
                      }`}
                    >
                      {checkCounts.fail > 0
                        ? `${checkCounts.fail} Fail`
                        : checkCounts.warn > 0
                          ? `${checkCounts.warn} Warn`
                          : "Pass"}
                    </span>
                  </>
                )}
              </span>
            </div>
            {checksBusy ? null : rawChecks.length === 0 ? (
              <button type="button" className="ms-link" onClick={onRunChecks}>
                Run checks →
              </button>
            ) : (
              <button
                type="button"
                className="ms-link"
                onClick={() => onOpenChecks(checkCounts.fail > 0 ? "fail" : checkCounts.warn > 0 ? "warn" : "all")}
              >
                {checkCounts.fail > 0
                  ? `Review ${checkCounts.fail} fail →`
                  : checkCounts.warn > 0
                    ? `Review ${checkCounts.warn} warn →`
                    : "Inspect →"}
              </button>
            )}
          </div>

          <div className="ms-solve-prereq-item">
            <div className="ms-solve-prereq-main">
              {fluentAvailable ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" aria-hidden="true" />
              ) : (
                <TriangleAlert className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" aria-hidden="true" />
              )}
              <span>
                {fluentAvailable
                  ? `${s.hardware.active_fluent_label} · ${s.hardware.cpu_count} threads`
                  : "Fluent license undetected (Empirical remains ready)"}
              </span>
            </div>
            {!fluentAvailable && (
              <button type="button" className="ms-link" onClick={p.doctor}>
                Env Doctor →
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="ms-solve-card">
        <div className="ms-solve-card-title">
          <span>Active Target Condition</span>
          <button
            type="button"
            className="ms-link"
            onClick={() => {
              onSwitchTab("Design");
              onJumpToFix("hull", "hull_surface");
            }}
          >
            Edit in Design →
          </button>
        </div>
        <div className="ms-solve-gate-grid">
          <div className="ms-solve-metric">
            <span>Scale / LWL</span>
            <b>{scaleMode} · {fmt(h.summary?.["LWL [m]"])} m</b>
          </div>
          <div className="ms-solve-metric">
            <span>Draft T / Trim</span>
            <b>{fmt(h.draft)} m · {fmt(h.trim_deg)}°</b>
          </div>
          <div className="ms-solve-metric">
            <span>Speed / Fn</span>
            <b>{fmt(h.speed_kn)} kn · {fmt(h.froude)}</b>
          </div>
          <div className="ms-solve-metric">
            <span>Reynolds Re</span>
            <b>{Number.isFinite(h.reynolds) ? h.reynolds.toExponential(2) : "—"}</b>
          </div>
          <div className="ms-solve-metric">
            <span>Mesh Quality</span>
            <b>{m?.quality || "medium"} ({fmt(m?.size_factor ?? 1)}×)</b>
          </div>
          <div className="ms-solve-metric">
            <span>Target y⁺ / Cells</span>
            <b>
              {h.prism?.target_yplus ?? "—"} ·{" "}
              {m?.cell_budget?.total != null ? `${(m.cell_budget.total / 1e6).toFixed(2)}M` : "—"}
            </b>
          </div>
        </div>
      </div>

      <div className="ms-solve-card">
        <div className="ms-solve-card-title">
          <span>Execution Actions</span>
          <span className="text-[10px] font-normal normal-case tracking-normal text-[var(--muted)]">
            {job ? "Job running" : "Choose fidelity tier"}
          </span>
        </div>
        <div className="ms-solve-actions">
          <button
            type="button"
            className="ms-cta-execute"
            disabled={busy || !!job || !canEstimateResistance}
            title={estimateBlocker?.message || "Run rapid empirical resistance estimate (no Fluent license)"}
            onClick={onEstimate}
          >
            <ChartNoAxesCombined />
            <span>Run Empirical Estimate (No License)</span>
          </button>
          <button
            type="button"
            className="ms-cta-execute is-secondary-exec"
            disabled={busy || !!job || !canEstimateResistance || !fluentAvailable}
            title={
              estimateBlocker?.message ||
              (!fluentAvailable ? "No licensed Ansys Fluent installation detected" : "Configure and launch licensed Ansys Fluent VOF CFD")
            }
            onClick={onLaunchFluent}
          >
            <Play />
            <span>Launch Fluent CFD Pipeline</span>
          </button>
        </div>
      </div>

      {pr.hull_loaded && (
        <RefinementPlanner
          key={JSON.stringify([pr.work_dir, pr.hull_path, h.draft, h.trim_deg, m?.quality, m?.size_factor])}
          state={s}
          execute={execute}
          update={p.update}
          started={started}
          busy={busy}
        />
      )}

      <div className="flex flex-col gap-1.5">
        {hasCfd && (
          <button type="button" className="ms-cta-nav" onClick={() => onSwitchTab("Review")}>
            <ChartNoAxesCombined />
            <span>Inspect Results in Review →</span>
          </button>
        )}
        <button type="button" className="ms-link" onClick={advanced}>
          <Settings2 />
          <span>All solver settings</span>
          <ChevronRight />
        </button>
      </div>
    </div>
  );
}

function Results({
  cases,
  activeProjectKey,
  activeProjectName,
  clear,
}: {
  cases: Case[];
  activeProjectKey: string;
  activeProjectName: string;
  clear: () => void;
}) {
  const [index, setIndex] = useState(0);
  const [checked, check] = useState<string[] | null>(null);
  const [currentProjectOnly, setCurrentProjectOnly] = useState(true);

  const visibleCases = currentProjectOnly
    ? cases.filter((c) => c.projectKey === activeProjectKey)
    : cases;
  const selected = visibleCases[Math.min(index, Math.max(0, visibleCases.length - 1))];
  const baseline = visibleCases[visibleCases.length - 1];
  const displayed =
    checked !== null ? visibleCases.filter((c) => checked.includes(c.id)) : visibleCases.slice(0, 4);

  if (!cases.length) return <p>Run an estimate in Solve to compare operating points.</p>;

  return (
    <div className="ms-paper ms-results">
      <div className="ms-row">
        <div>
          <small>RESISTANCE / COMPARISON · {currentProjectOnly ? `PROJECT: ${activeProjectName}` : "ALL SESSION PROJECTS"}</small>
          <h2>Operating points</h2>
        </div>
        <label className="ms-filter-check">
          <input
            type="checkbox"
            checked={currentProjectOnly}
            onChange={(e) => {
              setCurrentProjectOnly(e.target.checked);
              setIndex(0);
              check(null);
            }}
          />
          <span>Current project only ({cases.filter((c) => c.projectKey === activeProjectKey).length}/{cases.length})</span>
        </label>
        <button
          className="ms-outline"
          onClick={() => {
            check(null);
            setIndex(0);
            clear();
          }}
        >
          <RotateCcw />
          Clear session
        </button>
        <button
          className="ms-primary"
          disabled={!visibleCases.length}
          onClick={() =>
            exportCsv("resistance.csv", [
              [
                "Run",
                "Method",
                "Hull",
                "Draft m",
                "Trim deg",
                "Density kg/m3",
                "Speed m/s",
                "Fn",
                "Resistance N",
                "Effective power W",
                "Design point",
                "Model",
                "Warnings",
                "Input ID",
                "UTC",
              ],
              ...visibleCases.flatMap((c, i) =>
                c.points.map((r) => [
                  visibleCases.length - i,
                  c.method,
                  c.hull,
                  c.draft,
                  c.trim,
                  c.rho,
                  r.speed,
                  r.fn,
                  r.force,
                  r.power,
                  r.speed === c.point.speed,
                  r.model || c.method,
                  (r.warnings || c.warnings).join(" | "),
                  c.id,
                  c.time,
                ]),
              ),
            ])
          }
        >
          <Download />
          Export CSV
        </button>
      </div>
      {!selected ? (
        <div className="ms-caution" role="note">
          <TriangleAlert />
          <span>
            No session estimates recorded for <b>{activeProjectName}</b> yet.{" "}
            {cases.length > 0 && "Uncheck \"Current project only\" to inspect runs from earlier projects in this session."}
          </span>
        </div>
      ) : (
        <>
          <Chart
            series={displayed.map((c) => ({
              name: "Run " + (visibleCases.length - visibleCases.indexOf(c)) + " · " + c.method,
              points: c.points.map((r) => [r.speed, r.force]),
            }))}
            x="Speed · m/s"
            y="Resistance · N"
          />
          <p>
            Select runs to overlay. Δ compares operating points with run 1, including changes to speed or
            geometry.
          </p>
          <table>
            <thead>
              <tr>
                {["Plot", "Run", "Hull", "Source", "Draft (m)", "m/s", "Force (N)", "Power (W)", "Δ force"].map(
                  (a) => (
                    <th key={a}>{a}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {visibleCases.map((c, i) => (
                <tr key={c.id} className={selected === c ? "chosen" : ""} onClick={() => setIndex(i)}>
                  <td>
                    <input
                      aria-label={"Plot run " + (visibleCases.length - i)}
                      type="checkbox"
                      checked={displayed.includes(c)}
                      onChange={(e) =>
                        check(
                          e.target.checked
                            ? [...displayed.filter((r) => r.id !== c.id).map((r) => r.id), c.id]
                            : displayed.filter((r) => r.id !== c.id).map((r) => r.id),
                        )
                      }
                    />
                  </td>
                  <td>
                    {visibleCases.length - i}
                    {i === 0 && c.projectKey === activeProjectKey && (
                      <span className="ms-tag PASS" style={{ marginLeft: 6 }}>Current Run</span>
                    )}
                  </td>
                  <td>{c.hull}</td>
                  <td>{c.method}</td>
                  <td>{fmt(c.draft)}</td>
                  <td>{fmt(c.point.speed)}</td>
                  <td>{fmt(c.point.force)}</td>
                  <td>{fmt(c.point.power)}</td>
                  <td>
                    {Math.abs(baseline.point.force) > 1e-12 && Number.isFinite(c.point.force / baseline.point.force)
                      ? `${((c.point.force / baseline.point.force - 1) * 100).toFixed(2)}%`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            {selected.point.model?.replaceAll("_", " ")} ·{" "}
            {selected.time ? new Date(selected.time).toLocaleString() : "Run time unavailable"} ·{" "}
            {selected.id.slice(0, 12)} · Trim {fmt(selected.trim)}° · ρ {fmt(selected.rho)} kg/m³
          </p>
          {selected.warnings.map((w, i) => (
            <div key={i} className="ms-caution">
              <TriangleAlert />
              {w}
            </div>
          ))}
        </>
      )}
    </div>
  );
}

function Grip({
  start,
  change,
  sign = 1,
  min,
  max,
  vertical = false,
}: {
  start: number;
  change: (v: number) => void;
  sign?: number;
  min: number;
  max: number;
  vertical?: boolean;
}) {
  return (
    <div
      role="separator"
      className={"ms-grip " + (vertical ? "vertical" : "")}
      onPointerDown={(e) => {
        const p = vertical ? e.clientY : e.clientX;
        const move = (ev: PointerEvent) =>
          change(Math.max(min, Math.min(max, start + sign * ((vertical ? ev.clientY : ev.clientX) - p))));
        window.addEventListener("pointermove", move);
        const done = () => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", done);
          window.removeEventListener("pointercancel", done);
        };
        window.addEventListener("pointerup", done);
        window.addEventListener("pointercancel", done);
      }}
    />
  );
}

function statusMeta(
  s: StudioState,
  stageId: StudioId,
  hasPendingEdits: boolean,
  checks?: Record<string, any>[] | null
): { status: PipelineStageStatus | "needs_input"; label: string; reason: string } {
  const pf = (s.preflight as any)?.[stageId];
  const prov = resolveStageProvenance(s, stageId as any);
  const job = s.jobs.active;
  if (job && job.stage === stageId) {
    return { status: "running", label: "Running", reason: job.phase || job.title };
  }
  if (pf) {
    if (pf.status === "blocked" || (Array.isArray(pf.blockers) && pf.blockers.length > 0)) {
      return {
        status: "needs_input",
        label: "Needs input",
        reason: pf.blockers[0]?.message || "Missing required inputs",
      };
    }
    if (hasPendingEdits || pf.status === "stale" || prov.stale) {
      return {
        status: "stale",
        label: "Stale",
        reason: hasPendingEdits ? "Unapplied edits pending" : prov.staleReason || "Inputs changed since last run",
      };
    }
    if (pf.status === "done") {
      if (stageId === "hull") {
        const hasChecked = Array.isArray(checks) && checks.length > 0;
        const anyFail = hasChecked && checks.some((c) => String(c.level || c.status || c.ok).toLowerCase() === "fail" || c.ok === false);
        if (anyFail) {
          return { status: "needs_input", label: "Check Fail", reason: "Setup checks reported failures — open Checks dock" };
        }
        return {
          status: hasChecked ? "done" : "ready",
          label: hasChecked ? "Geom Checked" : "Geom Ready",
          reason: hasChecked
            ? "Hull geometry loaded & setup checks passed"
            : "Hull geometry loaded (setup checks not run yet)",
        };
      }
      if (stageId === "cfd") {
        const isRans = prov.tier.includes("T3") || prov.tier.includes("RANS");
        return {
          status: "done",
          label: isRans ? "CFD Current" : "Est. Current",
          reason: isRans ? "3D VOF RANS CFD results match current setup" : "Empirical resistance estimate current",
        };
      }
      if (stageId === "propulsor") {
        const isRans = prov.tier.includes("T3") || prov.tier.includes("RANS");
        return {
          status: "done",
          label: isRans ? "RANS Signed" : "BEM Current",
          reason: isRans ? "3D Open-Water MRF RANS sign-off current" : "BEM+FEM propulsor synthesis current",
        };
      }
      if (stageId === "selfprop") {
        return { status: "done", label: "Matched", reason: "Self-propulsion equilibrium current" };
      }
      if (stageId === "dynamics") {
        return { status: "done", label: "Evaluated", reason: "6-DOF MMG maneuvering & seakeeping current" };
      }
      if (stageId === "reports" || stageId === "studies") {
        const hub = s.reports_hub?.unified;
        const missing = hub?.missing_requirements?.length || 0;
        if (missing > 0 || s.provenance?.any_stale) {
          return {
            status: "stale",
            label: "Partial",
            reason: "Report artifact exists, but upstream stages are missing or stale",
          };
        }
        return { status: "done", label: "Current", reason: "Dossier matches current stage outputs" };
      }
      return { status: "done", label: "Current", reason: "Verified stage results available" };
    }
    return { status: "ready", label: "Ready", reason: pf.warnings?.[0] || "Prerequisites met — ready to run" };
  }
  if (hasPendingEdits || prov.stale) {
    return { status: "stale", label: "Stale", reason: prov.staleReason || "Inputs changed" };
  }
  return { status: "ready", label: "Ready", reason: "Ready" };
}

function StatusPillIcon({ status }: { status: PipelineStageStatus | "needs_input" }) {
  if (status === "done") return <CheckCircle2 aria-hidden="true" />;
  if (status === "running") return <Clock aria-hidden="true" />;
  if (status === "stale" || status === "needs_input" || status === "blocked") {
    return <TriangleAlert aria-hidden="true" />;
  }
  return <Play aria-hidden="true" />;
}

export function Workbench(p: Props) {
  const { state: s, stage } = p,
    h = s.hydro,
    pr = s.project;
  const [localTab, setLocalTab] = useState<Tab>("Design");
  const tab: Tab = p.workTab ?? localTab;
  const tabTo = (next: Tab) => {
    setLocalTab(next);
    p.onWorkTabChange?.(next);
  };
  const [menu, toggleMenu] = useState("");
  const [localDetailMode, setLocalDetailMode] = useState<InspectorDetailMode>("essential");
  const detailMode: InspectorDetailMode = p.detailMode ?? localDetailMode;
  const setDetailMode = (next: InspectorDetailMode) => {
    setLocalDetailMode(next);
    p.onDetailModeChange?.(next);
  };
  const [stageSummaryMode, setStageSummaryMode] = useState<boolean>(true);
  const detail = detailMode === "all";

  const [localSubject, setLocalSubject] = useState<InspectorSubjectId | null>("hull_surface");
  const selectedSubject = p.selectedSubject !== undefined ? p.selectedSubject : localSubject;
  const setSelectedSubject = (sub: InspectorSubjectId | null) => {
    setLocalSubject(sub);
    p.onSelectSubject?.(sub);
  };

  const [left, showLeft] = useState(true),
    [right, showRight] = useState(true),
    [focus, setFocus] = useState(false);
  const [lw, leftSize] = useState(232),
    [rw, rightSize] = useState(318),
    [bh, bottomSize] = useState(168);
  const [openDock, dock] = useState("Properties"),
    [busy, mark] = useState(""),
    [compare, showCompare] = useState(false);
  const [cases, setCases] = useState<Case[]>([]),
    [error, fail] = useState(""),
    [layers, visibility] = useState<Record<string, boolean>>({
      hull: true,
      waterline: true,
      rudder: true,
      rotor: true,
      disks: false,
      domain: false,
      bois: false,
      flow_arrow: false,
    });
  const [checkFilter, setCheckFilter] = useState<"all" | "fail" | "warn" | "pass">("all");
  const [inspectedCheck, setInspectedCheck] = useState<{
    title: string;
    detail: string;
    level: "fail" | "warn" | "pass";
    subject: InspectorSubjectId | null;
    field?: string | null;
  } | null>(null);
  const [rpm, setRpm] = useState("");
  const [elapsedTicker, setElapsedTicker] = useState(0);
  const rating = s.blade?.rating,
    imported = stage === "propulsor" && s.blade?.is_imported;
  const [tools, showTools] = useState(false),
    guard = useRef(false);
  const inspectorScrollRef = useRef<HTMLDivElement | null>(null);
  const analyticsScrollRef = useRef<HTMLDivElement | null>(null);
  const preReplayRef = useRef<{
    tab: Tab;
    left: boolean;
    right: boolean;
    focus: boolean;
    openDock: string;
    detailMode: InspectorDetailMode;
    selectedSubject: InspectorSubjectId | null;
    scrollTop: number;
    analyticsScrollTop: number;
  } | null>(null);
  const wasReplayActiveRef = useRef(false);

  const selected = stages.find((a) => a[0] === stage) || stages[5];
  const isHull = stage === "hull" || stage === "cfd",
    job = s.jobs.active;
  const recovery = useRecovery(s);
  const activeProjectKey = pr.work_dir || pr.hull_path || pr.name || "default";
  const pendingCount = Object.keys(p.pendingEdits || {}).length;
  const isProjectDirty = Boolean(pr.dirty || pendingCount > 0);
  const hasPendingEdits = pendingCount > 0;
  const visibleProjectCases = cases.filter((c) => c.projectKey === activeProjectKey);

  useEffect(() => {
    const startMs = p.asyncStartedAt || (busy ? Date.now() : null);
    if (!startMs && p.asyncAction?.status !== "running" && !busy) {
      setElapsedTicker(0);
      return;
    }
    const base = startMs || Date.now();
    const id = window.setInterval(() => {
      setElapsedTicker((Date.now() - base) / 1000);
    }, 200);
    return () => window.clearInterval(id);
  }, [p.asyncStartedAt, p.asyncAction?.status, busy]);

  const started = async () => {
    dock("Jobs");
    bottomSize((height) => Math.max(height, 220));
    p.notify("Job status updated.");
    await p.update(await api.getState());
  };

  useEffect(() => {
    if (p.layoutMode === "quad_analytics") {
      tabTo("Review");
      showCompare(false);
    } else if (p.layoutMode === "3d_focus") {
      tabTo("Design");
      setFocus(true);
    } else {
      setFocus(false);
      showLeft(true);
      showRight(true);
      tabTo("Design");
    }
  }, [p.layoutMode]);

  const switchTab = (t: Tab) => {
    setFocus(false);
    tabTo(t);
    toggleMenu("");
    if ((t === "Design" || t === "Solve") && (stage === "reports" || stage === "studies")) {
      p.select("hull");
      if (selectedSubject && SUBJECT_STAGE_MAP[selectedSubject] === "reports") {
        setSelectedSubject("hull_surface");
      }
    }
    if (t === "Review" && visibleProjectCases.length && isHull) showCompare(true);
  };

  const go = (id: StudioId) => {
    p.select(id);
    if (id === "reports" || id === "studies") {
      tabTo("Review");
    } else if (tab === "Explorer" || tab === "Validation") {
      tabTo(id === "cfd" || id === "selfprop" ? "Solve" : "Design");
    }
    showCompare(false);
    setFocus(false);
    showRight(true);
  };

  const selectSubItem = (sub: PipelineSubjectNode) => {
    setStageSummaryMode(false);
    showRight(true);
    setFocus(false);
    showCompare(false);
    setSelectedSubject(sub.id);
    if (sub.id === "explorer") {
      tabTo("Explorer");
    } else if (sub.studio === "reports" || sub.studio === "studies") {
      tabTo("Review");
    } else if (tab === "Explorer" || tab === "Validation") {
      tabTo(sub.studio === "cfd" || sub.studio === "selfprop" ? "Solve" : "Design");
    }
  };

  const jumpToFix = (fixStage?: StudioId | string, fixSubject?: InspectorSubjectId | string) => {
    const normSub = normalizeSubjectId(fixSubject, fixStage);
    const targetStage = (normSub ? SUBJECT_STAGE_MAP[normSub] : (fixStage as StudioId)) || "hull";
    setStageSummaryMode(false);
    showRight(true);
    if (normSub) {
      setSelectedSubject(normSub);
    } else if (targetStage in DEFAULT_SUBJECT_BY_STAGE) {
      setSelectedSubject(DEFAULT_SUBJECT_BY_STAGE[targetStage] ?? null);
    }
    if (targetStage === "reports" || targetStage === "studies") {
      tabTo("Review");
    } else if (targetStage === "cfd" || targetStage === "selfprop") {
      tabTo("Solve");
    } else {
      tabTo("Design");
    }
  };

  const inspectCheckItem = (c: Record<string, any>) => {
    const sev = normCheckLevel(c);
    const normSub = normalizeSubjectId(c.subject, c.stage);
    const fieldKey = c.field ? String(c.field) : null;
    const title = String(c.name || c.label || c.title || "Check");
    const detail = String(c.message || c.detail || c.value || "");
    const needsAdv =
      Boolean(c.requires_advanced) ||
      Boolean(fieldKey && (fieldKey.startsWith("domain.") || fieldKey.startsWith("mesh.") || fieldKey.startsWith("stability.")));
    setDetailMode("all");
    setStageSummaryMode(false);
    jumpToFix(c.stage, c.subject);
    if (needsAdv) {
      tabTo("Design");
    }
    setInspectedCheck({
      title,
      detail,
      level: sev,
      subject: normSub,
      field: fieldKey,
    });
    const eventDetail = { field: fieldKey, subject: normSub, title, detail, level: sev };
    window.dispatchEvent(new CustomEvent("studio-inspect-check", { detail: eventDetail }));
    window.setTimeout(() => {
      window.dispatchEvent(new CustomEvent("studio-inspect-check", { detail: eventDetail }));
    }, 40);
    if (fieldKey) {
      const tryHighlight = (attempt: number) => {
        const root = inspectorScrollRef.current;
        const el =
          (root || document).querySelector<HTMLElement>(`[data-check-field="${fieldKey}"]`) ||
          document.querySelector<HTMLElement>(`[data-check-field="${fieldKey}"]`);
        if (el) {
          document.querySelectorAll(".ms-check-highlight").forEach((n) => {
            n.classList.remove("ms-check-highlight");
            n.removeAttribute("data-check-badge");
          });
          el.classList.add("ms-check-highlight");
          el.setAttribute("data-check-badge", sev.toUpperCase());
          el.scrollIntoView({ behavior: "smooth", block: "center" });
          const input = el.querySelector<HTMLElement>("input, select, button");
          input?.focus({ preventScroll: true });
          return;
        }
        if (attempt < 5) {
          if (attempt < 3) {
            window.requestAnimationFrame(() => tryHighlight(attempt + 1));
          } else {
            window.setTimeout(() => tryHighlight(attempt + 1), attempt === 3 ? 50 : 180);
          }
        }
      };
      window.requestAnimationFrame(() => tryHighlight(0));
    }
  };

  const toggleSubjectVisibility = (subjectId: InspectorSubjectId) => {
    const keys = SUBJECT_EYE_LAYERS[subjectId];
    if (!keys || !keys.length) return;
    for (const k of keys) {
      sendView("toggle-" + k);
    }
  };

  const isSubjectVisible = (subjectId: InspectorSubjectId): boolean => {
    if (subjectId === "propeller") {
      return layers.rotor !== false || layers.disks !== false;
    }
    const keys = SUBJECT_EYE_LAYERS[subjectId];
    if (!keys || !keys.length) return true;
    return keys.some((k) => layers[k] !== false);
  };

  const execute = async (fn: () => Promise<any>, label = "Updating") => {
    if (guard.current) {
      p.notify("An update is underway. Wait for it to finish before the next change.", "warn");
      return;
    }
    guard.current = true;
    mark(label);
    toggleMenu("");
    fail("");
    p.onClearValidationErrors?.();
    try {
      if (p.onRunAsync) {
        await p.onRunAsync(label, fn);
      } else {
        await fn();
      }
    } catch (e: any) {
      if (e instanceof ApiError && e.errors?.length) {
        fail(e.errors.map((er) => er.message).join(" · "));
      } else {
        fail(e?.message || String(e));
      }
    } finally {
      guard.current = false;
      mark("");
    }
  };

  const rate = () =>
    execute(async () => {
      if (rpm !== "" && (!Number.isFinite(+rpm) || +rpm <= 0))
        throw new Error("Use a positive shaft speed, or clear the field to match thrust.");
      await requestJson("/api/blade/rerate", {
        method: "POST",
        body: JSON.stringify({ rpm: rpm === "" ? null : +rpm, auto_inject_vof: false }),
      });
      dock("Jobs");
      p.notify("Fixed propeller rating submitted.");
    }, "Rating");

  const getProject = (a: ProjectMenuAction) =>
    execute(
      () => p.project(a),
      a === "open_hull" ? "Importing CAD & Running Geometry & Hydrostatics" : "Project"
    );

  const preflight = (s.preflight as any) || {};
  const stagePf = preflight[stage] || {};
  const stageBlockers: ValidationFieldError[] = Array.isArray(stagePf.blockers) ? stagePf.blockers : [];
  const fluentAvailable = Boolean(s.hardware?.ansys_installations?.some((i) => i.fluent_ok));
  const cfdBlockers: ValidationFieldError[] = Array.isArray(preflight.cfd?.blockers) ? preflight.cfd.blockers : [];
  const canEstimateResistance = Boolean(pr.hull_loaded && h.speed_ms > 0 && cfdBlockers.length === 0);
  const estimateBlocker = !pr.hull_loaded
    ? { message: "Import a hull geometry before estimating resistance.", fix_stage: "hull" as StudioId, fix_subject: "hull_surface" as InspectorSubjectId }
    : h.speed_ms <= 0
      ? { message: "Set a positive speed (> 0 m/s) before estimating resistance.", fix_stage: "cfd" as StudioId, fix_subject: "speed_waves" as InspectorSubjectId }
      : cfdBlockers[0] || null;

  const fluentBlocker = estimateBlocker
    ? estimateBlocker
    : !fluentAvailable
      ? { message: "No licensed Ansys Fluent installation detected (open System Diagnostics or use Estimate resistance).", fix_stage: stage, fix_subject: undefined }
      : null;

  const primaryActionBlocker: ValidationFieldError | null =
    stage === "hull"
      ? null
      : stage === "cfd"
        ? (fluentBlocker as ValidationFieldError | null)
        : stage === "propulsor"
          ? (preflight.propulsor?.blockers?.[0] || null)
          : stage === "selfprop"
            ? (preflight.selfprop?.blockers?.[0] || null)
            : stage === "dynamics"
              ? (preflight.dynamics?.blockers?.[0] || null)
              : (preflight.reports?.blockers?.[0] || null);

  const estimate = () =>
    execute(async () => {
      const r = await requestJson<Case>("/api/studio/resistance", { method: "POST" });
      const tagged: Case = { ...r, projectKey: activeProjectKey };
      const cfd = s.cfd_results?.headline;
      const initial: Case[] = [];
      if (
        !visibleProjectCases.length &&
        s.cfd_results?.available &&
        cfd &&
        cfd.R_T_N > 0 &&
        cfd?.P_E_W > 0 &&
        resolveStageProvenance(s, "cfd").tier.includes("RANS") &&
        !resolveStageProvenance(s, "cfd").stale &&
        Math.abs(cfd.P_E_W / cfd.R_T_N - h.speed_ms) < 0.001
      ) {
        const point = { speed: h.speed_ms, force: cfd.R_T_N, power: cfd.P_E_W, fn: h.froude };
        initial.push({
          ...tagged,
          point,
          points: [point],
          method: "Saved CFD",
          warnings: ["Saved CFD point. Check mesh, configuration and convergence in discipline results."],
          id: resolveStageProvenance(s, "cfd").hash || "saved-" + r.id,
          time: "",
        });
      }
      setCases((old) => [tagged, ...old.filter((c) => c.id !== tagged.id), ...initial]);
      showCompare(true);
      tabTo("Review");
    }, "Estimating resistance");

  useEffect(() => {
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        toggleMenu("");
        setFocus(false);
        showTools(false);
      }
      if (e.key === "F11") {
        e.preventDefault();
        setFocus((x) => !x);
      }
    };
    const onLayers = (e: Event) => visibility((e as CustomEvent).detail);
    window.addEventListener("keydown", handle);
    window.addEventListener("studio-layers", onLayers);
    return () => {
      window.removeEventListener("keydown", handle);
      window.removeEventListener("studio-layers", onLayers);
    };
  }, []);

  useEffect(() => {
    const onOpenDock = (e: Event) => {
      const detailPayload = (e as CustomEvent).detail;
      const targetDock =
        typeof detailPayload === "string"
          ? detailPayload
          : detailPayload && typeof detailPayload.dock === "string"
            ? detailPayload.dock
            : "Jobs";
      dock(targetDock);
      bottomSize((height) => Math.max(height, 220));
      setFocus(false);
      showCompare(false);
      if (tab === "Review" || tab === "Explorer" || tab === "Validation" || stage === "reports" || stage === "studies") {
        if (stage === "reports" || stage === "studies") {
          p.select("cfd");
        }
        tabTo("Solve");
      }
    };
    window.addEventListener("adriti-open-dock", onOpenDock);
    return () => window.removeEventListener("adriti-open-dock", onOpenDock);
  }, [tab, stage]);

  // Preserve detailMode across navSeq / stage changes — only sync tab on stage change if needed
  useEffect(() => {
    if (stage === "reports") {
      tabTo("Review");
      showCompare(false);
    }
  }, [stage, p.navSeq]);

  // Replay / CompareBlades layout & scroll restoration
  useEffect(() => {
    const isReplayActive = Boolean(p.replay || p.compareBlades);
    if (isReplayActive && !wasReplayActiveRef.current) {
      preReplayRef.current = {
        tab,
        left,
        right,
        focus,
        openDock,
        detailMode,
        selectedSubject,
        scrollTop: inspectorScrollRef.current?.scrollTop ?? 0,
        analyticsScrollTop: analyticsScrollRef.current?.scrollTop ?? 0,
      };
      wasReplayActiveRef.current = true;
      setFocus(false);
      tabTo("Design");
      showRight(false);
    } else if (!isReplayActive && wasReplayActiveRef.current) {
      wasReplayActiveRef.current = false;
      const saved = preReplayRef.current;
      preReplayRef.current = null;
      if (saved) {
        setFocus(saved.focus);
        showCompare(false);
        tabTo(saved.tab);
        showLeft(saved.left);
        showRight(saved.right);
        dock(saved.openDock);
        setDetailMode(saved.detailMode);
        setSelectedSubject(saved.selectedSubject);
        window.requestAnimationFrame(() => {
          window.requestAnimationFrame(() => {
            if (inspectorScrollRef.current) {
              inspectorScrollRef.current.scrollTop = saved.scrollTop;
            }
            if (analyticsScrollRef.current) {
              analyticsScrollRef.current.scrollTop = saved.analyticsScrollTop;
            }
          });
        });
      }
    }
  }, [p.replay, p.compareBlades]);

  useEffect(() => {
    setRpm("");
  }, [pr.hull_path, pr.work_dir]);

  useEffect(() => {
    if (!job && !isProjectDirty) return;
    const close = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = true;
    };
    window.addEventListener("beforeunload", close);
    return () => window.removeEventListener("beforeunload", close);
  }, [job, isProjectDirty]);

  const action = (fn: () => void) => () => {
    toggleMenu("");
    fn();
  };
  const view = tab === "Review" && !focus;
  const special = tab === "Explorer" || (validationWorkspace && tab === "Validation");
  const scaleInfo = resolveEffectiveScaleInfo(s);
  const subjectTitleMap = React.useMemo(() => {
    const map: Record<string, string> = {};
    for (const stSpec of PIPELINE_TREE_SPEC) {
      for (const sub of stSpec.subjects) {
        map[sub.id] = sub.label;
      }
    }
    return map;
  }, []);

  const primary = () =>
    execute(async () => {
      if (stage === "hull") dock("Checks");
      await p.run();
    }, runText[stage]);

  const btn = (I: typeof Menu, title: string, fn: () => void, pressed?: boolean) => (
    <button type="button" title={title} aria-label={title} onClick={fn} aria-pressed={pressed}>
      <I />
    </button>
  );

  // Organize pipeline stages with explicit Propulsion visual group (3 Propulsor + 4 Self-propulsion)
  const hullSpec = PIPELINE_TREE_SPEC.find((x) => x.id === "hull_domain");
  const cfdSpec = PIPELINE_TREE_SPEC.find((x) => x.id === "resistance");
  const propSpec = PIPELINE_TREE_SPEC.find((x) => x.id === "propulsion");
  const dynSpec = PIPELINE_TREE_SPEC.find((x) => x.id === "dynamics");
  const repSpec = PIPELINE_TREE_SPEC.find((x) => x.id === "reports");

  const propulsorSubNodes = (propSpec?.subjects || []).filter((n) => n.studio === "propulsor");
  const selfPropSubNodes = (propSpec?.subjects || []).filter((n) => n.studio === "selfprop");

  const renderSubItems = (items: PipelineSubjectNode[]) => (
    <div className="ms-subtree">
      {items
        .filter((sub) => !sub.expertOnly || validationWorkspace)
        .map((sub) => {
          const Icon = SUBJECT_ICON_MAP[sub.id] || Box;
          const isSelected = selectedSubject === sub.id;
          const hasEye = Boolean(SUBJECT_EYE_LAYERS[sub.id]);
          const isVis = isSubjectVisible(sub.id);
          return (
            <div key={sub.id} className={"ms-subrow " + (isSelected ? "is-selected" : "")}>
              <button
                type="button"
                className="ms-subselect"
                aria-current={isSelected ? "page" : undefined}
                onClick={() => selectSubItem(sub)}
                title={`Inspect ${sub.label}`}
              >
                <Icon />
                <span>{sub.label}</span>
              </button>
              {hasEye && (
                <button
                  type="button"
                  className="ms-eye-btn"
                  aria-label={`Toggle ${sub.label} visibility`}
                  aria-pressed={isVis}
                  title={`${isVis ? "Hide" : "Show"} ${sub.label} in 3D viewport`}
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleSubjectVisibility(sub.id);
                  }}
                >
                  {isVis ? <Eye /> : <EyeOff />}
                </button>
              )}
            </div>
          );
        })}
    </div>
  );

  const renderStageNode = (
    stageKey: StudioId,
    stepNum: string,
    title: string,
    Icon: typeof Ship,
    subNodes: PipelineSubjectNode[],
    alwaysShowSubs = false
  ) => {
    const stMeta = statusMeta(s, stageKey, hasPendingEdits, p.checks);
    const active = stage === stageKey;
    return (
      <React.Fragment key={`${stageKey}-${stepNum}`}>
        <button
          type="button"
          className="ms-node"
          aria-label={title}
          title={`${stepNum} ${title} · ${stMeta.label}: ${stMeta.reason}`}
          aria-pressed={active}
          onClick={() => {
            go(stageKey);
            if (!selectedSubject || SUBJECT_STAGE_MAP[selectedSubject] !== stageKey) {
              setSelectedSubject(DEFAULT_SUBJECT_BY_STAGE[stageKey] ?? null);
            }
            if ((stageKey === "hull" || stageKey === "cfd") && detailMode === "essential") {
              setStageSummaryMode(true);
            }
          }}
        >
          <span className="ms-step-num">{stepNum}</span>
          <Icon />
          <span className="ms-node-label">{title}</span>
          <span className={`ms-stage-pill ${stMeta.status}`} title={stMeta.reason}>
            <StatusPillIcon status={stMeta.status} />
            {stMeta.label}
          </span>
        </button>
        {(active || alwaysShowSubs) && subNodes.length > 0 && renderSubItems(subNodes)}
      </React.Fragment>
    );
  };

  // Checks severity counts & filtering
  const rawChecks = p.checks || [];
  const normCheckLevel = (c: Record<string, any>): "fail" | "warn" | "pass" => {
    const lv = String(c.level || c.status || (c.ok === true ? "pass" : c.ok === false ? "fail" : "info")).toLowerCase();
    if (lv === "fail" || lv === "error" || lv === "false") return "fail";
    if (lv === "warn" || lv === "warning") return "warn";
    return "pass";
  };
  const checkCounts = {
    fail: rawChecks.filter((c) => normCheckLevel(c) === "fail").length,
    warn: rawChecks.filter((c) => normCheckLevel(c) === "warn").length,
    pass: rawChecks.filter((c) => normCheckLevel(c) === "pass").length,
  };
  const filteredChecks = rawChecks.filter((c) => checkFilter === "all" || normCheckLevel(c) === checkFilter);

  // Back / Next workflow helpers
  const curOrderIdx = WORKFLOW_ORDER.indexOf(stage === "studies" ? "reports" : stage);
  const prevStage = curOrderIdx > 0 ? WORKFLOW_ORDER[curOrderIdx - 1] : null;
  const nextStage = curOrderIdx >= 0 && curOrderIdx < WORKFLOW_ORDER.length - 1 ? WORKFLOW_ORDER[curOrderIdx + 1] : null;
  const continueBlocked = !pr.hull_loaded || preflight.hull?.ready === false;
  const continuePrereqText = !pr.hull_loaded
    ? "Prerequisite: Import a hull CAD before solving"
    : preflight.hull?.blockers?.[0]?.message || "Ready to solve resistance & mesh";

  const showQuickSummary =
    isHull &&
    !detail &&
    stageSummaryMode &&
    (selectedSubject === "speed_waves" || selectedSubject === null);
  const showInspectorPane = !special && right && !view;

  const isImportingCad =
    Boolean(busy && /import|cad|hull/i.test(busy)) ||
    Boolean(p.asyncAction?.status === "running" && /import|cad|hull/i.test(p.asyncAction.label || ""));
  const isTransitionLoading =
    Boolean(busy && /demonstration|project|open/i.test(busy)) ||
    Boolean(p.asyncAction?.status === "running" && /demonstration|project|open|undo/i.test(p.asyncAction.label || ""));
  const isChecksBusy =
    Boolean(busy && /check/i.test(busy)) ||
    Boolean(p.asyncAction?.status === "running" && /check/i.test(p.asyncAction.label || ""));

  return (
    <div className="ms-shell">
      {!focus && (
        <>
          <header className="ms-header">
            <button type="button" className="ms-brand" title="Project menu" onClick={() => toggleMenu("project")}>
              <svg viewBox="0 0 32 32" fill="none">
                <path
                  d="M3 23L9 7L16 17L23 7L29 23L16 28Z"
                  stroke="#8dc7ff"
                  strokeWidth="2.4"
                  strokeLinejoin="round"
                />
                <path d="M4 19L16 23L28 19" stroke="white" strokeWidth="2.4" />
              </svg>
              Adriti Maritime Studio
              <ChevronDown />
            </button>
            <nav aria-label="Work modes">
              {tabs.map(([t, I]) => (
                <button key={t} type="button" aria-pressed={t === tab} onClick={() => switchTab(t)}>
                  <I />
                  {t}
                </button>
              ))}
            </nav>
            <div className="ms-end">
              {btn(Search, "Command palette", p.palette)}
              {btn(p.dark ? Sun : Moon, "Switch theme", p.theme)}
              {btn(CircleHelp, "Help · F1", p.help)}
              {btn(Menu, "More tools", () => toggleMenu("tools"))}
            </div>
          </header>
          <div className="ms-tools">
            {btn(FolderOpen, "Open project", () => getProject("open_modal"))}
            {btn(Save, "Save project", () => getProject("save_modal"))}
            <button type="button" onClick={() => getProject("open_hull")}>
              <Upload />
              Import hull
            </button>
            <button type="button" onClick={() => toggleMenu("demos")}>
              <Database />
              Demos
              <ChevronDown />
            </button>
            <i />
            <button type="button" onClick={() => toggleMenu("project")} className="ms-filename" title={pr.work_dir}>
              {pr.name || "Untitled"}
              {isProjectDirty && (
                <span className="ms-unsaved-pill" title="Project has unsaved changes">
                  * Unsaved
                </span>
              )}
            </button>
            <div className="ms-end">
              {!special && (
                <>
                  {btn(PanelLeft, "Model tree", () => showLeft(!left), left)}
                  {stage !== "reports" && (
                    <>
                      {!view && btn(PanelRight, "Inspector", () => showRight(!right), right)}
                      {btn(Maximize, "Presentation · F11", () => setFocus(true))}
                    </>
                  )}
                  <i />
                  {view && isHull && cases.length > 0 && (
                    <button type="button" aria-pressed={compare} onClick={() => showCompare(!compare)}>
                      <ArrowLeftRight />
                      {compare ? "Discipline results" : "Compare runs"}
                    </button>
                  )}
                  {isHull && tab === "Solve" && (
                    <button
                      type="button"
                      className="ms-primary ms-cta-execute"
                      disabled={!!busy || !!job || !canEstimateResistance}
                      title={estimateBlocker?.message || "Run rapid empirical resistance estimate (no Fluent license)"}
                      onClick={estimate}
                    >
                      <ChartNoAxesCombined />
                      Estimate resistance
                    </button>
                  )}
                  {imported && !job && (
                    <button type="button" className="ms-outline" disabled={!!busy} onClick={() => toggleMenu("rating")}>
                      <Gauge />
                      Rate fixed propeller
                    </button>
                  )}
                  {job ? (
                    <button type="button" className="ms-danger" onClick={() => execute(() => api.stopJob("save", job.id))}>
                      <Square />
                      Stop &amp; save
                    </button>
                  ) : (
                    <button
                      type="button"
                      className={isHull && tab === "Solve" ? "ms-secondary ms-cta-execute is-secondary-exec" : "ms-primary ms-cta-execute"}
                      disabled={!!busy || Boolean(primaryActionBlocker)}
                      title={primaryActionBlocker?.message || runText[stage]}
                      onClick={() => (stage === "cfd" ? toggleMenu("fluent") : primary())}
                    >
                      <Play />
                      {runText[stage]}
                    </button>
                  )}
                </>
              )}
            </div>
          </div>
          {/* Compact Workspace Context Strip */}
          <div className="ms-context-strip" role="status" aria-label="Workspace context">
            <span className="ms-ctx-item">
              <b>{pr.name || "Untitled"}</b>
              <span className={isProjectDirty ? "ms-tag REVIEW" : "ms-tag PASS"}>
                {isProjectDirty ? "Unsaved changes" : "Saved"}
              </span>
            </span>
            {s.loaded_run_meta && (
              <span className="ms-ctx-item" title={s.loaded_run_meta.note || `Loaded Ledger Run #${s.loaded_run_meta.run_id}`}>
                <span className="ms-tag">
                  Loaded Run #{s.loaded_run_meta.run_id}
                </span>
              </span>
            )}
            <span className="ms-ctx-item">
              Scale <b>1∶{pr.scale_ratio || 1}</b> ({scaleInfo.scaleBadgeRole})
            </span>
            <span className="ms-ctx-item">
              Units <b>{String(pr.cfg?.hull?.cad_units || "m")}</b>
            </span>
            <span className="ms-ctx-item">
              Draft <b>{pr.hull_loaded ? `${fmt(h.draft)} m` : "—"}</b>
            </span>
            <span className="ms-ctx-item">
              Speed <b>{pr.hull_loaded ? `${fmt(h.speed_ms)} m/s (${fmt(h.speed_kn)} kn · Fn ${fmt(h.froude)})` : "—"}</b>
            </span>
            <span className="ms-ctx-item">
              Mode <b>{tab}</b>
            </span>
            <div className="ms-end">
              {pendingCount > 0 && (
                <span className="ms-tag REVIEW" title="Pending unapplied edits">
                  {pendingCount} pending
                </span>
              )}
              {(busy || p.asyncAction?.status === "running") && (
                <span className="ms-tag" title="Async operation in progress">
                  <Clock /> {busy || p.asyncAction?.label || "Working"} ({elapsedTicker.toFixed(1)}s)
                </span>
              )}
              <button
                type="button"
                className="ms-ctx-undo"
                disabled={!p.canUndo || Boolean(busy) || p.asyncAction?.status === "running"}
                title={
                  p.undoLabel
                    ? `Undo: ${p.undoLabel}`
                    : "Undo unavailable (only configuration edits are YAML-undoable; solver runs and file imports are not)"
                }
                onClick={() => {
                  if (p.onUndo) {
                    execute(async () => {
                      await p.onUndo?.();
                    }, "Undoing last change");
                  }
                }}
              >
                <Undo2 />
                Undo
              </button>
            </div>
          </div>
        </>
      )}
      {tools && !focus && (
        <div className="ms-more">
          {p.detailBar}
          <button type="button" className="ms-outline" onClick={() => showTools(false)}>
            Close extended toolbar
          </button>
        </div>
      )}
      {menu && (
        <div className="ms-shade" onClick={() => toggleMenu("")}>
          <section className={"ms-menu " + menu} onClick={(e) => e.stopPropagation()}>
            {menu === "project" && (
              <>
                <h4>Project</h4>
                <button type="button" onClick={() => getProject("new")}>
                  <Plus />
                  New project
                </button>
                <button type="button" onClick={() => getProject("open_modal")}>
                  <FolderOpen />
                  Open project
                </button>
                <button type="button" onClick={() => getProject("save_modal")}>
                  <Save />
                  Save project as…
                </button>
                <button type="button" onClick={() => getProject("open_hull")}>
                  <Upload />
                  Import hull
                </button>
                <button type="button" onClick={() => toggleMenu("demos")}>
                  <Database />
                  Offline demonstrations
                </button>
                <button type="button" onClick={action(p.settings)}>
                  <Settings2 />
                  Project YAML
                </button>
              </>
            )}
            {menu === "tools" && (
              <>
                <button type="button" onClick={action(p.doctor)}>
                  <Activity />
                  System diagnostics
                </button>
                <button type="button" onClick={action(p.autopilot)}>
                  <Workflow />
                  Closed-loop designer
                </button>
                <button type="button" onClick={action(p.settings)}>
                  <Settings2 />
                  Project YAML
                </button>
                <button type="button" onClick={action(() => showTools(true))}>
                  <SlidersHorizontal />
                  Extended toolbar
                </button>
              </>
            )}
            {menu === "demos" && (
              <>
                <h4>Offline demonstrations</h4>
                <button type="button" onClick={() => getProject("demo")}>Wigley hull</button>
                <button type="button" onClick={() => getProject("demo_transom")}>Transom hull</button>
                {projectExamples(pr).map((d) => (
                  <button
                    type="button"
                    key={d.path}
                    onClick={() =>
                      execute(async () => {
                        await p.load(d.path);
                        go(/4119|4-70/i.test(d.name) ? "propulsor" : "hull");
                      }, "Opening demonstration")
                    }
                  >
                    {d.name.replace(/^★ /, "")}
                  </button>
                ))}
              </>
            )}
            {menu === "rating" && (
              <>
                <h4>Fixed geometry · per shaft</h4>
                <p>
                  Use the imported curve or fixed blade geometry. Leave speed blank to solve for thrust
                  balance.
                </p>
                <label className="ms-field">
                  Shaft speed
                  <span>
                    <input
                      type="number"
                      aria-label="Fixed RPM"
                      placeholder="Match thrust"
                      min="0"
                      step="any"
                      value={rpm}
                      onChange={(e) => setRpm(e.target.value)}
                    />
                    <small>rpm</small>
                  </span>
                </label>
                {rating && (
                  <p>
                    {rating.source} · {fmt(rating.rpm)} rpm · {fmt(rating.thrust_N)} N ·{" "}
                    {fmt(rating.delivered_power_W)} W
                  </p>
                )}
                <button type="button" className="ms-primary" onClick={rate}>
                  Rate without redesign
                </button>
              </>
            )}
            {menu === "fluent" && (
              <>
                <h4>Licensed computation</h4>
                <p>
                  Run geometry, mesh, solve, post-processing and reporting for {pr.name} using{" "}
                  {s.hardware.active_fluent_label || "Fluent"}. This can occupy a license and update the
                  active run directory ({pr.work_dir}).
                </p>
                {s.mesh_details?.cell_budget?.total != null && (
                  <p>
                    Estimated mesh: <b>{s.mesh_details.cell_budget.total.toLocaleString("en-US")} cells</b>
                    {s.mesh_details.cell_budget.memory_gb != null ? ` (~${s.mesh_details.cell_budget.memory_gb.toFixed(1)} GB RAM)` : ""}
                  </p>
                )}
                <button type="button" className="ms-primary" disabled={!canEstimateResistance || !fluentAvailable} onClick={primary}>
                  <Play />
                  Start Fluent pipeline
                </button>
                <button type="button" onClick={() => toggleMenu("")}>Cancel</button>
              </>
            )}
          </section>
        </div>
      )}
      {error && (
        <div className="ms-error" role="alert">
          <TriangleAlert />
          <span>{error}</span>
          <button type="button" aria-label="Dismiss error" onClick={() => fail("")}>
            <X />
          </button>
        </div>
      )}
      <div className="ms-split">
        {!special && left && !focus && (
          <>
            <aside className="ms-tree" style={{ width: lw }} aria-label="Project browser">
              <div className="ms-title">
                <Layers />
                Project browser
              </div>
              <div className="ms-tree-body">
                <h4>Workflow</h4>
                {renderStageNode("hull", "1", "Geometry Setup", Ship, hullSpec?.subjects || [], true)}
                {renderStageNode("cfd", "2", "Resistance", Waves, cfdSpec?.subjects || [])}
                <div className="ms-tree-group">Propulsion</div>
                {renderStageNode("propulsor", "3", "Propulsor", Aperture, propulsorSubNodes)}
                {renderStageNode("selfprop", "4", "Self-propulsion", Workflow, selfPropSubNodes)}
                {renderStageNode("dynamics", "5", "Ship dynamics", Activity, dynSpec?.subjects || [])}
                {renderStageNode("reports", "6", "Reports & studies", Files, repSpec?.subjects || [])}

                <h4>Project data</h4>
                <button type="button" className="ms-node" aria-pressed={stage === "studies"} onClick={() => go("studies")}>
                  <History />
                  <span className="ms-node-label">Run ledger</span>
                </button>
                <button type="button" className="ms-node" onClick={() => switchTab("Explorer")}>
                  <Compass />
                  <span className="ms-node-label">Experiments</span>
                </button>
                <button type="button" className="ms-node" onClick={() => execute(() => api.openLocalPath(pr.work_dir))}>
                  <FolderOpen />
                  <span className="ms-node-label">Working folder</span>
                </button>
              </div>
              <div className="ms-model">
                <small>
                  {scaleInfo.treeHeaderLabel} · 1∶{pr.scale_ratio || 1}
                </small>
                <b title={pr.hull_path || ""}>{pr.hull_name || "No geometry"}</b>
                <span>
                  {pr.hull_loaded
                    ? pr.n_faces.toLocaleString("en-US") +
                      " faces · " +
                      (pr.watertight ? "Closed" : "Open surface")
                    : "Import STEP, IGES or mesh"}
                </span>
              </div>
            </aside>
            <Grip start={lw} min={196} max={340} change={leftSize} />
          </>
        )}
        <div className="ms-main">
          {special ? (
            validationWorkspace && tab === "Validation" ? (
              <Validation onError={fail} />
            ) : (
              <Explorer key={pr.work_dir} state={s} onError={fail} />
            )
          ) : stage === "reports" ? (
            p.reports
          ) : view ? (
            <>
              <div className="ms-review-provenance" data-testid="review-provenance-bar">
                <div className="ms-review-provenance-left">
                  <ProvenanceBadge
                    info={resolveStageProvenance(s, stage)}
                    scopeLabel={selected[1]}
                    compact
                  />
                  {s.loaded_run_meta ? (
                    <span
                      className="ms-tag REVIEW"
                      title={s.loaded_run_meta.note || `Loaded from Run Ledger #${s.loaded_run_meta.run_id}`}
                    >
                      Loaded Ledger Run #{s.loaded_run_meta.run_id} · {s.loaded_run_meta.label}
                      {s.loaded_run_meta.timestamp ? ` (${s.loaded_run_meta.timestamp})` : ""}
                    </span>
                  ) : (
                    <span className="ms-tag" title="Showing active live workspace outputs">
                      Live Workspace
                    </span>
                  )}
                  {pr.work_dir && (
                    <PathChip
                      path={pr.work_dir}
                      label="WorkDir"
                      compact
                      onOpen={(dir) => void execute(() => api.openLocalPath(dir))}
                    />
                  )}
                </div>
                <div className="ms-review-provenance-actions">
                  <button
                    type="button"
                    className="ms-cta-nav"
                    onClick={() => switchTab("Design")}
                  >
                    Edit Inputs in Design →
                  </button>
                  <button
                    type="button"
                    className="ms-cta-nav"
                    onClick={() => switchTab("Solve")}
                  >
                    Re-run in Solve →
                  </button>
                </div>
              </div>
              {selectedSubject && !isReviewCapableSubject(selectedSubject) && (
                <div className="ms-phase-banner" role="note" data-testid="review-phase-context-banner">
                  <span>
                    Viewing <b>{selected[1]}</b> results in Review ·{" "}
                    <span className="text-[var(--muted)]">
                      “{selectedSubject.replaceAll("_", " ")}” is a configuration section
                    </span>
                  </span>
                  <button
                    type="button"
                    className="ms-cta-nav is-primary-nav"
                    onClick={() => switchTab(getPreferredSetupTabForSubject(selectedSubject))}
                  >
                    Open in {getPreferredSetupTabForSubject(selectedSubject)} →
                  </button>
                </div>
              )}
              {compare && isHull && cases.length ? (
                <Results
                  cases={cases}
                  activeProjectKey={activeProjectKey}
                  activeProjectName={pr.name || "Untitled"}
                  clear={() => {
                    setCases([]);
                    showCompare(false);
                  }}
                />
              ) : (
                <div className="ms-analytics studio-pane" ref={analyticsScrollRef}>{p.analytics}</div>
              )}
            </>
          ) : (
            <>
              <div className="ms-view">
                {p.viewer}
                {(resolveStageProvenance(s, stage).stale || hasPendingEdits) && !p.mesh && !p.replay && (
                  <div className="ms-stale" title={resolveStageProvenance(s, stage).staleReason || ""}>
                    {hasPendingEdits ? "Pending edits · results stale until applied" : "Inputs changed · review saved results"}
                  </div>
                )}
                {focus && (
                  <button type="button" className="ms-exit ms-outline" onClick={() => setFocus(false)}>
                    <Minimize />
                    Exit presentation
                  </button>
                )}
                {isTransitionLoading && (pr.hull_loaded || s.blade?.has_result) && (
                  <div
                    className="ms-start ms-import-card"
                    role="status"
                    aria-live="polite"
                    data-testid="workspace-transition-loading"
                  >
                    <Clock />
                    <div>
                      <b>{busy || p.asyncAction?.label || "Updating workspace"}…</b>
                      <span>Elapsed: {elapsedTicker.toFixed(1)} s · Loading geometry, hydrostatics &amp; provenance</span>
                    </div>
                  </div>
                )}
                {!pr.hull_loaded && !s.blade?.has_result && (
                  isImportingCad ? (
                    <div className="ms-start ms-import-card" role="status" aria-live="polite">
                      <Clock />
                      <div>
                        <b>Importing CAD / Running Geometry &amp; Hydrostatics…</b>
                        <span>Elapsed: {elapsedTicker.toFixed(1)} s · Tessellating &amp; computing hydrostatics</span>
                      </div>
                    </div>
                  ) : (
                    <button type="button" className="ms-start ms-primary" onClick={() => getProject("open_hull")}>
                      <Upload />
                      Import hull
                    </button>
                  )
                )}
              </div>
              {!focus && (
                <>
                  <Grip vertical start={bh} min={96} max={365} sign={-1} change={bottomSize} />
                  <div className="ms-dock" style={{ height: openDock ? bh : 34 }}>
                    <div className="ms-docktabs">
                      {["Properties", "Checks", "Jobs", "Console"].map((t) => (
                        <button
                          type="button"
                          key={t}
                          aria-pressed={openDock === t}
                          onClick={() => dock(t === openDock ? "" : t)}
                        >
                          {t}
                          {t === "Jobs" && (recovery.data?.can_resume || recovery.data?.status === "interrupted") &&
                            <TriangleAlert className="ms-warning" aria-label="Check recovery" />}
                          {t === "Checks" && p.checks ? (
                            <span className="ms-checks-badge">
                              {checkCounts.fail > 0 ? ` · ${checkCounts.fail}F` : ""}
                              {checkCounts.warn > 0 ? ` · ${checkCounts.warn}W` : ""}
                              {` · ${p.checks.length}`}
                            </span>
                          ) : ""}
                        </button>
                      ))}
                      <button
                        type="button"
                        aria-label={openDock ? "Collapse bottom dock" : "Expand bottom dock"}
                        title="Collapse dock"
                        onClick={() => dock(openDock ? "" : "Properties")}
                      >
                        <ChevronDown />
                      </button>
                    </div>
                    {openDock && (
                      <div className="ms-readout">
                        {openDock === "Properties" ? (
                          <div className="ms-values">
                            {stage === "propulsor" && rating ? (
                              <>
                                {[
                                  ["Shaft speed", "rpm", "rpm"],
                                  ["Thrust / shaft", "thrust_N", "N"],
                                  ["Torque / shaft", "torque_Nm", "N m"],
                                  ["Power / shaft", "delivered_power_W", "W"],
                                  ["Advance J", "J", ""],
                                  ["Efficiency", "eta_0", ""],
                                  ["Thrust error", "thrust_error_pct", "%"],
                                ].map(([n, k, u]) => (
                                  <Value label={n} key={k} n={fmt(rating[k])} unit={u} />
                                ))}
                                <Value label="Source" n={rating.source} />
                              </>
                            ) : (
                              [
                                "LWL [m]",
                                "BWL [m]",
                                "WSA [m²]",
                                "Volume [m³]",
                                "Displacement [t]",
                                "CB",
                                "CP",
                                "KMT [m]",
                              ].map((k, i) => (
                                <Value
                                  key={k}
                                  label={
                                    [
                                      "Waterline length",
                                      "Waterline beam",
                                      "Wetted area",
                                      "Volume",
                                      "Displacement",
                                      "Block coeff.",
                                      "Prismatic coeff.",
                                      "KM transverse",
                                    ][i]
                                  }
                                  n={fmt(h.summary[k])}
                                  unit={k.match(/\[(.*)\]/)?.[1]}
                                />
                              ))
                            )}
                          </div>
                        ) : openDock === "Checks" ? (
                          <div className="ms-checks-dock">
                            <div className="ms-checks-toolbar">
                              {rawChecks.length === 0 && (
                                <span className="ms-tag REVIEW" title="Setup checks have not been evaluated in this session">
                                  <Clock className="w-3 h-3 inline mr-1" aria-hidden="true" />
                                  Not Run
                                </span>
                              )}
                              <span className="ms-tag PASS">Pass: {checkCounts.pass}</span>
                              <span className="ms-tag REVIEW">Warn: {checkCounts.warn}</span>
                              <span className="ms-tag FAIL">Fail: {checkCounts.fail}</span>
                              <div className="ms-checks-filters" role="group" aria-label="Filter setup checks by severity">
                                {(["all", "fail", "warn", "pass"] as const).map((lv) => (
                                  <button
                                    key={lv}
                                    type="button"
                                    aria-pressed={checkFilter === lv}
                                    onClick={() => setCheckFilter(lv)}
                                  >
                                    {lv}
                                  </button>
                                ))}
                              </div>
                              <button
                                type="button"
                                className="ms-link"
                                onClick={() =>
                                  execute(async () => {
                                    const r = await api.runSetupChecks();
                                    p.notify(
                                      r.ok ? "Checks passed" : "Review setup warnings",
                                      r.ok ? "ok" : "warn",
                                    );
                                    p.onCheck(r.checks);
                                  }, "Running setup checks")
                                }
                              >
                                Check setup
                              </button>
                            </div>
                            <div className="ms-checks-list">
                              {filteredChecks.length === 0 ? (
                                <p>
                                  {rawChecks.length === 0
                                    ? "Click \"Check setup\" to evaluate geometry, hydrostatics, mesh, and solver checks."
                                    : "No checks match the selected severity filter."}
                                </p>
                              ) : (
                                filteredChecks.map((c, i) => {
                                  const sev = normCheckLevel(c);
                                  const hasLink = Boolean(c.stage || c.subject);
                                  return (
                                    <div key={i} className="ms-check-row">
                                      <span className={`ms-tag ${sev === "fail" ? "FAIL" : sev === "warn" ? "REVIEW" : "PASS"}`}>
                                        {sev.toUpperCase()}
                                      </span>
                                      <span className="ms-check-text">
                                        <b>{c.name || c.label || c.title}</b>{" "}
                                        {c.message || c.detail || c.value}
                                      </span>
                                      {hasLink && (
                                        <button
                                          type="button"
                                          className="ms-link"
                                          onClick={() => inspectCheckItem(c)}
                                        >
                                          Inspect →
                                        </button>
                                      )}
                                    </div>
                                  );
                                })
                              )}
                            </div>
                          </div>
                        ) : openDock === "Jobs" ? (
                          <JobPanel
                            key={pr.work_dir}
                            audit={recovery}
                            state={s}
                            busy={!!busy}
                            execute={execute}
                            started={started}
                            onOpenResult={(st, sub) => jumpToFix(st, sub)}
                          />
                        ) : (
                          <pre>{p.logs.slice(-150).reverse().join("\n") || "Waiting for messages"}</pre>
                        )}
                      </div>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </div>
        {!focus && stage !== "reports" && (
          <>
            {showInspectorPane && <Grip start={rw} min={270} max={580} sign={-1} change={rightSize} />}
            <aside
              className="ms-inspector"
              hidden={!showInspectorPane}
              style={{ width: detail || !isHull ? Math.max(368, rw) : rw }}
              aria-label="Inspector"
            >
              <div className="ms-title">
                <Settings2 />
                <span className="truncate">
                  {selectedSubject ? subjectTitleMap[selectedSubject] || selectedSubject.replaceAll("_", " ") : selected[1]}
                </span>
                <div className="ms-mode-switch" role="group" aria-label="Inspector detail mode">
                  <button
                    type="button"
                    aria-pressed={detailMode === "essential"}
                    onClick={() => {
                      setDetailMode("essential");
                      if (
                        isHull &&
                        (selectedSubject === "hull_surface" ||
                          selectedSubject === "speed_waves" ||
                          selectedSubject === null)
                      ) {
                        setStageSummaryMode(true);
                      }
                    }}
                  >
                    Quick
                  </button>
                  <button
                    type="button"
                    aria-pressed={detailMode === "all"}
                    onClick={() => {
                      setDetailMode("all");
                      setStageSummaryMode(false);
                    }}
                  >
                    Advanced
                  </button>
                </div>
                {selectedSubject !== null && (
                  <button
                    type="button"
                    className="ms-clear-sel"
                    aria-label="Clear selection"
                    title="Deselect current item"
                    onClick={() => setSelectedSubject(null)}
                  >
                    <X />
                  </button>
                )}
              </div>

              {/* Distinct Design vs Solve Mode Purpose & Preflight Readiness Bar */}
              {(() => {
                const activeMeta = statusMeta(s, stage, hasPendingEdits, p.checks);
                return (
                  <div className={`ms-mode-bar ${tab === "Solve" ? "is-solve" : "is-design"}`}>
                    <div className="ms-mode-head">
                      <b>{tab === "Solve" ? "SOLVE MODE · Preflight & Execution" : "DESIGN MODE · Setup & Synthesis"}</b>
                      <span className={`ms-stage-pill ${activeMeta.status}`} title={activeMeta.reason}>
                        <StatusPillIcon status={activeMeta.status} />
                        {selected[1]}: {activeMeta.label}
                      </span>
                    </div>
                    <div className="ms-mode-desc">
                      {tab === "Solve"
                        ? "Run empirical screening, poly-hexcore meshing, or licensed Fluent CFD. Blocked actions explain missing prerequisites below."
                        : "Configure hull CAD, hydrostatics, propulsor geometry, and domain sizing without launching solvers."}
                    </div>
                    {stageBlockers.length > 0 && (
                      <div className="ms-preflight-blockers" role="status">
                        {stageBlockers.map((b, i) => (
                          <div key={i} className="ms-blocker-row">
                            <TriangleAlert />
                            <span>{b.message}</span>
                            {(b.fix_stage || b.fix_subject) && (
                              <button type="button" className="ms-link" onClick={() => jumpToFix(b.fix_stage, b.fix_subject)}>
                                Fix →
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                    {tab === "Solve" && isHull && !fluentAvailable && (
                      <div className="ms-blocker-row">
                        <TriangleAlert />
                        <span>Licensed Fluent unavailable — Empirical Estimate remains ready.</span>
                        <button type="button" className="ms-link" onClick={p.doctor}>
                          Env Doctor →
                        </button>
                      </div>
                    )}
                  </div>
                );
              })()}

              {p.validationErrors && p.validationErrors.length > 0 && (
                <div className="ms-val-banner" role="alert">
                  <div className="ms-val-head">
                    <b>Validation errors ({p.validationErrors.length})</b>
                    <button type="button" aria-label="Dismiss validation errors" onClick={() => p.onClearValidationErrors?.()}>
                      <X />
                    </button>
                  </div>
                  {p.validationErrors.map((ve, idx) => (
                    <div key={idx} className="ms-blocker-row">
                      <TriangleAlert />
                      <span>
                        <code>{ve.field}</code>: {ve.message}
                      </span>
                      {(ve.fix_stage || ve.fix_subject) && (
                        <button type="button" className="ms-link" onClick={() => jumpToFix(ve.fix_stage, ve.fix_subject)}>
                          Fix →
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {inspectedCheck && (!inspectedCheck.subject || inspectedCheck.subject === selectedSubject) && (
                <div
                  className="mx-3 mt-2 px-2.5 py-2 rounded-md border border-amber-500/45 bg-amber-500/10 text-[11.5px] ms-ref-stack"
                  role="status"
                  data-testid="inspected-check-banner"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-amber-900 dark:text-amber-200 flex items-center gap-1.5">
                      <TriangleAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>Inspected Check: {inspectedCheck.title}</span>
                    </span>
                    <button
                      type="button"
                      aria-label="Dismiss inspected check notice"
                      className="text-[11px] px-1.5 py-0.5 rounded hover:bg-amber-500/20 text-amber-900 dark:text-amber-200"
                      onClick={() => {
                        setInspectedCheck(null);
                        document.querySelectorAll(".ms-check-highlight").forEach((n) => {
                          n.classList.remove("ms-check-highlight");
                          n.removeAttribute("data-check-badge");
                        });
                      }}
                    >
                      Dismiss
                    </button>
                  </div>
                  <div className="text-[11px] text-amber-900/90 dark:text-amber-100/90 leading-snug">
                    {inspectedCheck.detail}
                  </div>
                </div>
              )}

              {selectedSubject === null ? (
                <div className="ms-empty-inspector">
                  <Layers />
                  <b>Select an item from the Project browser</b>
                  <p>Choose any stage or component on the left to inspect and edit its settings.</p>
                  <div className="ms-empty-actions">
                    <button type="button" className="ms-outline" onClick={() => jumpToFix("hull", "hull_surface")}>
                      Hull surface
                    </button>
                    <button type="button" className="ms-outline" onClick={() => jumpToFix("cfd", "speed_waves")}>
                      Speed &amp; waves
                    </button>
                    <button type="button" className="ms-outline" onClick={() => jumpToFix("propulsor", "propulsor")}>
                      Propulsor
                    </button>
                  </div>
                </div>
              ) : showQuickSummary ? (
                tab === "Solve" ? (
                  <SolveGate
                    p={p}
                    execute={execute}
                    started={started}
                    busy={!!busy}
                    advanced={() => {
                      setDetailMode("all");
                      setStageSummaryMode(false);
                    }}
                    canEstimateResistance={canEstimateResistance}
                    estimateBlocker={estimateBlocker as ValidationFieldError | null}
                    fluentAvailable={fluentAvailable}
                    onEstimate={estimate}
                    onLaunchFluent={() => toggleMenu("fluent")}
                    onSwitchTab={switchTab}
                    onJumpToFix={jumpToFix}
                    onOpenChecks={(flt) => {
                      if (flt) setCheckFilter(flt);
                      dock("Checks");
                      bottomSize((height) => Math.max(height, 220));
                    }}
                    onRunChecks={() => {
                      dock("Checks");
                      bottomSize((height) => Math.max(height, 220));
                      void execute(async () => {
                        const r = await api.runSetupChecks();
                        p.notify(r.ok ? "Checks passed" : "Review setup warnings", r.ok ? "ok" : "warn");
                        p.onCheck(r.checks);
                      }, "Running setup checks");
                    }}
                    checksBusy={isChecksBusy}
                    rawChecks={rawChecks}
                    checkCounts={checkCounts}
                  />
                ) : (
                  <Quick
                    p={p}
                    execute={execute}
                    started={started}
                    busy={!!busy}
                    advanced={() => {
                      setDetailMode("all");
                      setStageSummaryMode(false);
                    }}
                    solving={false}
                  />
                )
              ) : (
                <div className={"ms-detail studio-pane " + stage} ref={inspectorScrollRef}>
                  {p.inspector}
                </div>
              )}

              {/* Anchored Step Navigation Footer (Back + Primary Next with Prerequisite) */}
              <div className="ms-step-footer">
                {tab === "Design" && isHull ? (
                  <div className="ms-step-footer-inner">
                    {prevStage && (
                      <button type="button" className="ms-outline ms-cta-nav" onClick={() => jumpToFix(prevStage)}>
                        <ArrowLeft />
                        Back
                      </button>
                    )}
                    <button
                      type="button"
                      className="ms-next ms-primary ms-cta-nav is-primary-nav"
                      disabled={continueBlocked}
                      title={continuePrereqText}
                      onClick={() => switchTab("Solve")}
                    >
                      Continue to Solve
                      <ArrowRight />
                    </button>
                  </div>
                ) : (
                  <div className="ms-step-footer-inner">
                    <button
                      type="button"
                      className="ms-outline ms-cta-nav"
                      disabled={!prevStage}
                      onClick={() => prevStage && jumpToFix(prevStage)}
                    >
                      <ArrowLeft />
                      Back
                    </button>
                    <button
                      type="button"
                      className="ms-next ms-primary ms-cta-nav is-primary-nav"
                      disabled={!nextStage}
                      onClick={() => nextStage && jumpToFix(nextStage)}
                    >
                      {STAGE_NEXT_LABEL[stage]}
                      <ArrowRight />
                    </button>
                  </div>
                )}
                {tab === "Design" && isHull && continueBlocked && (
                  <div className="ms-step-prereq">
                    <span>{continuePrereqText}</span>
                    <button type="button" className="ms-link" onClick={() => jumpToFix("hull", "hull_surface")}>
                      Go to Hull →
                    </button>
                  </div>
                )}
              </div>
            </aside>
          </>
        )}
      </div>
      {!focus && (
        <footer className="ms-footer">
          <span className={job || busy ? "working" : ""} />
          {busy ? `${busy} (${elapsedTicker.toFixed(1)}s)` : job?.title || "Ready"}
          <i />
          {selected[1]}
          <i />
          {isProjectDirty ? "Unsaved changes" : "Local session"}
          <div className="ms-end">
            {!view && !special && (
              <>
                Orbit · drag &nbsp; Pan · right drag &nbsp; Fit · F<i />
              </>
            )}
            SI units
            <i />
            <button type="button" onClick={p.doctor}>
              <Activity />
              System
            </button>
          </div>
        </footer>
      )}
    </div>
  );
}
