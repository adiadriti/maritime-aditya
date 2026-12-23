import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Compass,
  Database,
  Download,
  ExternalLink,
  FileSpreadsheet,
  FolderOpen,
  FolderPlus,
  Info,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { api } from "../../api/client";
import {
  InspectorDetailMode,
  InspectorSubjectId,
  PendingEditEntry,
  SeaTrialReplayPayload,
  StudioId,
  StudioState,
  ValidationFieldError,
} from "../../types";
import {
  AccordionSection,
  HelpIconButton,
  MicroSelect,
  PathChip,
  ProvenanceBadge,
  resolveStageProvenance,
  syncHelpEvent,
} from "../ui/Primitives";
import { MultiCurveChart } from "../charts/EngineeringCharts";

function formatLedgerDate(raw: unknown): string {
  if (!raw) return "—";
  const s = String(raw).trim();
  if (!s) return "—";
  const d = new Date(s);
  if (!Number.isNaN(d.getTime())) {
    const yyyy = d.getFullYear();
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const min = String(d.getMinutes()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd} ${hh}:${min}`;
  }
  return s.slice(0, 16);
}

function formatLedgerMethod(rh: Record<string, any>): string {
  if (rh.method) return String(rh.method);
  const sym = rh.symmetry ? String(rh.symmetry) : "";
  const cells = Number(rh.cells);
  const mf = Number(rh.mesh_factor);
  const cellsTxt = Number.isFinite(cells) && cells > 0 ? `${(cells / 1e6).toFixed(2)}M cells` : "";
  const mfTxt = Number.isFinite(mf) && mf > 0 && Math.abs(mf - 1.0) > 0.01 ? `×${mf.toFixed(2)} mesh` : "";
  const solverPart = sym ? `VOF RANS (${sym})` : "VOF RANS";
  return [solverPart, cellsTxt || mfTxt].filter(Boolean).join(" · ");
}

interface ConditionRow {
  label: string;
  speed: string;
  draft: string;
  trim_deg: string;
  displacement_t: string;
}

export const StudiesInspector: React.FC<{
  state: StudioState;
  expertMode: boolean;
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
  onCreateStudy: (payload: Record<string, any>) => void;
  onSelectStudy: (path: string) => void;
  onStudiesAction: (patch: Record<string, any>) => Promise<any> | void;
  onPickMultiHulls: () => Promise<string[]>;
  onBuildStudyReport: () => void;
  onStateChange?: (st: StudioState) => void;
  onShowToast?: (msg: string, tone?: "ok" | "warn") => void;
}> = ({
  state,
  activeSubject,
  onSelectSubject,
  onNavigateStage,
  onCreateStudy,
  onSelectStudy,
  onStudiesAction,
  onPickMultiHulls,
  onBuildStudyReport,
  onStateChange,
  onShowToast,
}) => {
  const st = state.studies;
  const isModelScale =
    state.commercial?.scale_regime?.mode === "model" ||
    (Number(state.project.scale_ratio || 1) <= 1.5 && Number(state.hydro.summary["LWL [m]"] || 3) < 12);
  const baseDraft = Math.max(0.01, Number(state.hydro.draft || 0.156));
  const baseSpeed = isModelScale
    ? Math.max(0.2, Number(state.hydro.speed_ms || 1.45))
    : Math.max(2.0, Number(state.hydro.speed_kn || 14.0));
  const buildDefaultSpeeds = (modelMode: boolean, vRef: number) => {
    const mults = [0.75, 0.88, 1.0, 1.1, 1.2];
    return mults
      .map((m) => (modelMode ? (vRef * m).toFixed(3) : (vRef * m).toFixed(1)))
      .join(", ");
  };
  const buildDefaultCondRows = (modelMode: boolean, vRef: number, tRef: number): ConditionRow[] => [
    {
      label: "Ballast",
      speed: modelMode ? (vRef * 0.85).toFixed(2) : (vRef * 0.85).toFixed(1),
      draft: (tRef * 0.85).toFixed(3),
      trim_deg: "0.5",
      displacement_t: "",
    },
    {
      label: "Design",
      speed: modelMode ? vRef.toFixed(2) : vRef.toFixed(1),
      draft: tRef.toFixed(3),
      trim_deg: "0.0",
      displacement_t: "",
    },
    {
      label: "Scantling",
      speed: modelMode ? vRef.toFixed(2) : vRef.toFixed(1),
      draft: (tRef * 1.1).toFixed(3),
      trim_deg: "0.0",
      displacement_t: "",
    },
  ];
  const [name, setName] = useState("Speed Matrix at Design Draft");
  const [kind, setKind] = useState<"speeds" | "table" | "hulls">("speeds");
  const [runMode, setRunMode] = useState<"single" | "sweep" | "sequence">("single");
  const [unit, setUnit] = useState(isModelScale ? "m/s" : "kn");
  const [speedsTxt, setSpeedsTxt] = useState(() => buildDefaultSpeeds(isModelScale, baseSpeed));
  const [hullList, setHullList] = useState<string[]>([]);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [condRows, setCondRows] = useState<ConditionRow[]>(() => buildDefaultCondRows(isModelScale, baseSpeed, baseDraft));
  const [showAllSections, setShowAllSections] = useState(false);
  const seedSigRef = useRef<string>(`${state.project.hull_path || state.project.name}|${isModelScale ? "model" : "ship"}`);

  useEffect(() => {
    setShowAllSections(false);
  }, [activeSubject]);

  useEffect(() => {
    const nextSig = `${state.project.hull_path || state.project.name}|${isModelScale ? "model" : "ship"}`;
    if (seedSigRef.current !== nextSig) {
      seedSigRef.current = nextSig;
      setUnit(isModelScale ? "m/s" : "kn");
      setSpeedsTxt(buildDefaultSpeeds(isModelScale, baseSpeed));
      setCondRows(buildDefaultCondRows(isModelScale, baseSpeed, baseDraft));
    }
  }, [state.project.hull_path, state.project.name, isModelScale, baseSpeed, baseDraft]);

  const parsedSpeedCount = speedsTxt
    .split(/[,;]+/)
    .map((x) => parseFloat(x.trim()))
    .filter((v) => Number.isFinite(v) && v >= 0).length;
  const plannedPoints =
    kind === "speeds" ? parsedSpeedCount : kind === "table" ? condRows.length : hullList.length;
  const activeDesignCount = Number(st.active_study?.designs?.length ?? st.rows.length ?? 0);
  const trimmedDraftName = name.trim().toLowerCase();
  const collidingStudy = trimmedDraftName
    ? st.studies.find((s) => s.name.trim().toLowerCase() === trimmedDraftName)
    : undefined;

  if (activeSubject === null) {
    return (
      <div
        data-testid="studies-empty-selection"
        className="rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-4 text-center space-y-2.5"
      >
        <Compass className="w-6 h-6 text-sky-500 mx-auto opacity-80" />
        <div className="text-[12px] font-bold text-[var(--text-primary)]">
          No study or ledger subject selected
        </div>
        <div className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
          Select <strong>DOE &amp; Run DB</strong> to manage parametric speed/condition studies or load archived CFD runs.
        </div>
        {onSelectSubject && (
          <button
            type="button"
            onClick={() => onSelectSubject("explorer")}
            className="px-3 py-1.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11px] font-semibold"
          >
            Select DOE &amp; Run DB →
          </button>
        )}
      </div>
    );
  }

  const subKey = activeSubject ? String(activeSubject) : "";
  const isLedgerOnly = !showAllSections && subKey === "rep_ledger";

  const openExplorerTab = () => {
    if (onNavigateStage) onNavigateStage("studies", "explorer");
    else onSelectSubject?.("explorer");
  };

  return (
    <div className="space-y-2.5">
      {/* Studies CFD Queue vs Explorer Offline Surrogate Distinction */}
      <div
        data-testid="studies-vs-explorer-card"
        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-1.5 text-[10.5px]"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="font-bold text-[11px] text-[var(--text-primary)]">
            Parametric CFD Study Builder (Fluent Queue)
          </span>
          <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold shrink-0">
            RANS CFD
          </span>
        </div>
        <p className="text-[var(--text-secondary)] leading-snug">
          Queues licensed 3D Fluent VOF runs (speeds, drafts/trim, multi-hull CAD, captive maneuvering). For fast local screening without launching Fluent, use <strong>Explorer</strong>.
        </p>
        <div className="flex items-center justify-between gap-2 pt-0.5">
          <span className="text-[10px] font-mono text-[var(--text-muted)]">
            Explorer = Offline Surrogate Screening (Not CFD)
          </span>
          <button
            type="button"
            onClick={openExplorerTab}
            className="ms-cta-nav text-[10.5px] px-2 py-0.5 rounded inline-flex items-center gap-1 shrink-0"
          >
            <span>Open Explorer</span>
            <ArrowRight className="w-3 h-3" aria-hidden="true" />
          </button>
        </div>
      </div>

      {activeSubject && (
        <div className="px-2.5 py-1.5 rounded-md border border-sky-500/35 bg-sky-500/10 flex items-center justify-between gap-2 text-[10.5px]">
          <span className="font-semibold text-sky-800 dark:text-sky-300">
            Scope:{" "}
            {subKey === "rep_ledger"
              ? "Simulation Run Ledger"
              : subKey === "rep_studies" || subKey === "report_studies"
              ? "Parametric Study Matrix"
              : "CFD Study Queue & Run DB"}
          </span>
          {isLedgerOnly && (
            <button
              type="button"
              onClick={() => setShowAllSections(true)}
              className="font-bold text-sky-700 dark:text-sky-300 hover:underline"
            >
              Show Study Builder
            </button>
          )}
        </div>
      )}
      {!isLedgerOnly && (
      <AccordionSection
        step="1"
        title="Active Parametric Study"
        summary={st.active_study?.name ? `ACTIVE · ${st.active_study.name}` : `${st.studies.length} studies`}
        helpTopicId="s4_active_study"
        helpText="Manage Speed Curves, Multi-Condition Loading Tables (draft/trim/displacement/speed), and Multi-Hull CAD Variant studies. Enqueue designs, re-run failed points, export CSV/Excel, and build PDF/HTML/PPTX comparison dossiers."
        defaultOpen
      >
        <div className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/10 flex items-center justify-between gap-2 text-[10px]">
          <span className="font-bold uppercase tracking-wide text-sky-800 dark:text-sky-300">Active Study (On Disk)</span>
          <span className="font-mono text-[var(--text-secondary)] truncate">{st.active_study?.name || "None selected"}</span>
        </div>
        {st.studies.length > 0 ? (
          <MicroSelect
            label="Select Study"
            value={st.active_path || ""}
            options={st.studies.map((s) => ({
              value: s.path,
              label: `${s.name} (${s.kind} · ${s.n_designs} designs)`,
            }))}
            onChange={onSelectStudy}
          />
        ) : (
          <div className="text-[11.5px] text-[var(--text-muted)] py-1">
            No parametric study in this workspace yet. Create one below.
          </div>
        )}

        {st.active_path && (
          <div className="space-y-1.5">
            <PathChip path={st.active_path} label="Study Dir" compact />
            <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono text-[var(--text-secondary)] flex items-center justify-between tabular-nums">
              <span>Planned Points: <strong>{activeDesignCount}</strong></span>
              <span>Licensed Fluent CFD (~15–45 min/pt)</span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onStudiesAction({ action: "run_study" })}
                className="py-1.5 px-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11.5px] flex items-center justify-center gap-1"
              >
                <Play className="w-3 h-3 fill-current" /> Run Study ({activeDesignCount} pts)
              </button>
              <button
                type="button"
                onClick={() => onStudiesAction({ action: "rerun_failed" })}
                className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
              >
                <RotateCcw className="w-3 h-3" /> Re-run Failed
              </button>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                onClick={() => onStudiesAction({ action: "export_csv" })}
                className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
              >
                <Download className="w-3 h-3 text-emerald-500" /> CSV/XLSX
              </button>
              <button
                type="button"
                onClick={onBuildStudyReport}
                className="py-1.5 px-2 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11px] font-semibold flex items-center justify-center gap-1"
              >
                <FileSpreadsheet className="w-3 h-3" /> Dossier
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!confirmDelete) {
                    setConfirmDelete(true);
                    setTimeout(() => setConfirmDelete(false), 3500);
                    return;
                  }
                  setConfirmDelete(false);
                  onStudiesAction({ action: "delete_study", path: st.active_path });
                }}
                title="Delete active parametric study"
                className={`py-1.5 px-2 rounded-md border text-[11px] font-semibold flex items-center justify-center gap-1 ${
                  confirmDelete
                    ? "bg-red-600 text-white border-red-500 font-bold"
                    : "border-red-500/35 bg-red-500/10 hover:bg-red-500/20 text-red-600 dark:text-red-400"
                }`}
              >
                <Trash2 className="w-3 h-3" /> {confirmDelete ? "Confirm?" : "Delete"}
              </button>
            </div>
          </div>
        )}
      </AccordionSection>
      )}

      {!isLedgerOnly && (
      <AccordionSection
        step="2"
        title="Create New Parametric Study"
        summary={`DRAFT · ${kind} · ${plannedPoints} pts`}
        helpTopicId="s4_create_study"
        helpText="Choose whether the study varies Speeds, an arbitrary Condition Table (Label, Speed, Draught, Trim, Displacement), or multiple Hull CAD files."
        defaultOpen
      >
        <div className="px-2 py-1 rounded border border-dashed border-amber-500/45 bg-amber-500/10 flex items-center justify-between gap-2 text-[10px]">
          <span className="font-bold uppercase tracking-wide text-amber-800 dark:text-amber-300">New Study Draft (Unsaved)</span>
          <span className="font-mono text-[var(--text-secondary)]">Separate from Active Study</span>
        </div>
        <label className="flex flex-col gap-1">
          <span className="text-[11px] font-medium text-[var(--text-muted)]">Study Name</span>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1.5 text-[12px] text-[var(--text-primary)] outline-none"
          />
        </label>
        {collidingStudy && (
          <div
            role="alert"
            data-testid="study-name-collision-warning"
            className="px-2 py-1.5 rounded border border-amber-500/50 bg-amber-500/15 text-amber-950 dark:text-amber-200 text-[10.5px] flex items-start gap-1.5"
          >
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Name collision: study <strong>&ldquo;{collidingStudy.name}&rdquo;</strong> already exists ({collidingStudy.n_designs} designs). Rename this draft to create a new study without colliding.
            </span>
          </div>
        )}

        <div className="auto-grid-inputs">
          <MicroSelect
            label="Study Varies"
            value={kind}
            options={[
              { value: "speeds", label: "Speed Series" },
              { value: "table", label: "Condition Table" },
              { value: "hulls", label: "Multiple Hull Files" },
            ]}
            onChange={(v) => {
              const k = v as "speeds" | "table" | "hulls";
              setKind(k);
              if (k !== "speeds" && runMode === "sweep") setRunMode("single");
            }}
          />
          <MicroSelect
            label="Each Design Runs"
            value={runMode}
            options={[
              { value: "single", label: "Own Mesh + Solve" },
              ...(kind === "speeds" ? [{ value: "sweep", label: "Shared One-Mesh Sweep" }] : []),
              { value: "sequence", label: "Mesh Sequence" },
            ]}
            onChange={(v) => setRunMode(v as any)}
          />
        </div>

        {kind !== "hulls" && (
          <MicroSelect
            label="Speed Unit"
            value={unit}
            options={[
              { value: "kn", label: "Knots [kn]" },
              { value: "m/s", label: "Metres/sec [m/s]" },
              { value: "Fn", label: "Froude Number [Fn]" },
            ]}
            onChange={setUnit}
          />
        )}

        {kind === "speeds" && (
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-[var(--text-muted)]">Speed List (comma-separated)</span>
            <input
              type="text"
              value={speedsTxt}
              onChange={(e) => setSpeedsTxt(e.target.value)}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1.5 text-[12px] font-mono text-[var(--text-primary)] outline-none"
            />
          </label>
        )}

        {kind === "table" && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-[var(--text-muted)]">Loading Conditions ({condRows.length})</span>
              <button
                type="button"
                onClick={() =>
                  setCondRows((prev) => [
                    ...prev,
                    { label: `Cond ${prev.length + 1}`, speed: "12", draft: String(state.hydro.draft.toFixed(3)), trim_deg: "0", displacement_t: "" },
                  ])
                }
                className="px-2 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] flex items-center gap-1"
              >
                <Plus className="w-3 h-3" /> Row
              </button>
            </div>
            <div className="space-y-1.5 max-h-48 overflow-y-auto">
              {condRows.map((cr, idx) => (
                <div key={idx} className="p-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-1 text-[11px]">
                  <div className="flex items-center justify-between gap-1">
                    <input
                      type="text"
                      value={cr.label}
                      placeholder="Label"
                      onChange={(e) =>
                        setCondRows((prev) => prev.map((r, i) => (i === idx ? { ...r, label: e.target.value } : r)))
                      }
                      className="flex-1 bg-[var(--bg-input)] rounded px-1.5 py-0.5 font-semibold outline-none"
                    />
                    {condRows.length > 1 && (
                      <button
                        type="button"
                        onClick={() => setCondRows((prev) => prev.filter((_, i) => i !== idx))}
                        aria-label={`Remove condition row ${cr.label || idx + 1}`}
                        title={`Remove condition row ${cr.label || idx + 1}`}
                        className="text-red-500 p-0.5"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                  <div className="grid grid-cols-4 gap-1 font-mono text-[10.5px]">
                    <label className="flex flex-col gap-0.5">
                      <span className="text-[9px] font-sans text-[var(--text-muted)]">V [{unit}]</span>
                      <input
                        type="text"
                        value={cr.speed}
                        placeholder="V"
                        onChange={(e) =>
                          setCondRows((prev) => prev.map((r, i) => (i === idx ? { ...r, speed: e.target.value } : r)))
                        }
                        className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 outline-none"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span className="text-[9px] font-sans text-[var(--text-muted)]">Draft [m]</span>
                      <input
                        type="text"
                        value={cr.draft}
                        placeholder="T [m]"
                        onChange={(e) =>
                          setCondRows((prev) => prev.map((r, i) => (i === idx ? { ...r, draft: e.target.value } : r)))
                        }
                        className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 outline-none"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span className="text-[9px] font-sans text-[var(--text-muted)]">Trim [°]</span>
                      <input
                        type="text"
                        value={cr.trim_deg}
                        placeholder="0.0"
                        onChange={(e) =>
                          setCondRows((prev) => prev.map((r, i) => (i === idx ? { ...r, trim_deg: e.target.value } : r)))
                        }
                        className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 outline-none"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span className="text-[9px] font-sans text-[var(--text-muted)]">Δ [t] (opt)</span>
                      <input
                        type="text"
                        value={cr.displacement_t}
                        placeholder="Auto"
                        onChange={(e) =>
                          setCondRows((prev) => prev.map((r, i) => (i === idx ? { ...r, displacement_t: e.target.value } : r)))
                        }
                        className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 outline-none"
                      />
                    </label>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {kind === "hulls" && (
          <div className="space-y-1.5">
            <button
              type="button"
              onClick={async () => {
                const picked = await onPickMultiHulls();
                if (picked.length) setHullList((prev) => [...prev, ...picked]);
              }}
              className="w-full py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
            >
              <FolderOpen className="w-3.5 h-3.5 text-amber-500" /> Add Hull CAD Files…
            </button>
            <div className="space-y-1 max-h-32 overflow-y-auto text-[11px] font-mono">
              {hullList.map((hp, idx) => (
                <div key={idx} className="flex items-center justify-between px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                  <span className="truncate">{hp.split(/[\\/]/).pop()}</span>
                  <button
                    type="button"
                    onClick={() => setHullList((prev) => prev.filter((_, i) => i !== idx))}
                    aria-label={`Remove hull file ${hp.split(/[\\/]/).pop()}`}
                    title={`Remove hull file ${hp}`}
                    className="text-red-500 ml-1"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Pre-create planned point count & cost estimate */}
        <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono text-[var(--text-secondary)]">
          Planned: <strong>{plannedPoints} point(s)</strong> · Mode: {runMode} · Creating study writes config only (no Fluent launch until Run Study).
        </div>

        <button
          type="button"
          onClick={() => {
            if (kind === "speeds") {
              onCreateStudy({ name, kind, run: runMode, unit, speeds: speedsTxt });
            } else if (kind === "hulls") {
              onCreateStudy({ name, kind, run: runMode, hulls: hullList });
            } else {
              const rows = condRows.map((r) => ({
                label: r.label || null,
                speed: r.speed ? parseFloat(r.speed) : null,
                draft: r.draft ? parseFloat(r.draft) : null,
                trim_deg: r.trim_deg ? parseFloat(r.trim_deg) : null,
                displacement_t: r.displacement_t ? parseFloat(r.displacement_t) : null,
              }));
              onCreateStudy({ name, kind, run: runMode, unit, rows });
            }
          }}
          className="w-full py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[12px] flex items-center justify-center gap-1.5"
        >
          <FolderPlus className="w-3.5 h-3.5" /> Create Parametric Study ({plannedPoints} pts)
        </button>
      </AccordionSection>
      )}

      {isLedgerOnly && (
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-3 text-[11px] text-[var(--text-secondary)] space-y-2">
          <div className="font-bold text-[var(--text-primary)]">Simulation Run Ledger Focused</div>
          <p className="leading-relaxed">
            Use the Simulation Run Database in the main workspace to load archived CFD runs, compare <span className="font-mono">C_T</span> curves, or export CSV.
          </p>
          <button
            type="button"
            onClick={() => setShowAllSections(true)}
            className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
          >
            Show Study Builder Sections
          </button>
        </div>
      )}

      {!isLedgerOnly && (
      <AccordionSection
        step="3"
        title="Steady Captive Maneuvering CFD"
        summary="Fossen β + MRF r'"
        helpTopicId="s2_fossen_maneuvering"
        helpText="Create captive Full-Domain Static-Drift (β) and Steady Rotating-Arm MRF (r') studies to calibrate Fossen Y'_v, N'_v, Y'_r, N'_r maneuvering derivatives."
        defaultOpen
      >
        <div className="text-[11px] text-[var(--text-muted)] leading-relaxed">
          Calibrate viscous Fossen sway/yaw derivatives (<span className="font-mono">Y&apos;_v, N&apos;_v, Y&apos;_r, N&apos;_r</span>) using{" "}
          <strong>captive steady</strong> Full-Domain RANS runs:
        </div>
        <div className="space-y-1.5">
          <button
            type="button"
            onClick={async () => {
              const r = await api.createFossenManeuveringStudy("combined");
              onStateChange?.(r.state);
              onShowToast?.(`Created ${r.study_name} (${r.n_designs} steady Full-Domain runs).`, "ok");
            }}
            className="w-full py-1.5 px-2.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white font-bold text-[11.5px] flex items-center justify-center gap-1.5"
          >
            <Compass className="w-3.5 h-3.5" /> Create Steady Drift + Rotating-Arm MRF (8 pts)
          </button>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={async () => {
                const r = await api.createFossenManeuveringStudy("drift");
                onStateChange?.(r.state);
                onShowToast?.(`Created ${r.study_name} (β = 0°..12°).`, "ok");
              }}
              className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
            >
              Static Drift β (5 pts)
            </button>
            <button
              type="button"
              onClick={async () => {
                const r = await api.createFossenManeuveringStudy("rotating_arm");
                onStateChange?.(r.state);
                onShowToast?.(`Created ${r.study_name} (MRF r' = 0.12..0.35).`, "ok");
              }}
              className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
            >
              Rotating-Arm MRF (3 pts)
            </button>
          </div>
        </div>
      </AccordionSection>
      )}
    </div>
  );
};

export const StudiesAnalytics: React.FC<{
  state: StudioState;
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
  layoutMode?: "split" | "3d_focus" | "quad_analytics";
  onOpenPath: (path: string) => void;
  onStudiesAction: (patch: Record<string, any>) => Promise<any> | void;
  onOpenReportsHub?: (tab?: "unified" | "cfd" | "propulsor" | "studies" | "validation") => void;
  onStateChange?: (st: StudioState) => void;
  onShowToast?: (msg: string, tone?: "ok" | "warn") => void;
  onStartSeaTrialReplay?: (replay: SeaTrialReplayPayload) => void;
}> = ({ state, activeSubject, onSelectSubject, onNavigateStage, layoutMode = "split", onOpenPath, onStudiesAction, onOpenReportsHub }) => {
  const st = state.studies;
  const stReps = st.reports || state.reports_hub?.studies || {};
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [loadingRunId, setLoadingRunId] = useState<number | null>(null);
  const [showAllAnalytics, setShowAllAnalytics] = useState<boolean>(false);
  const runRowRefs = useRef<Record<number, HTMLTableRowElement | null>>({});

  useEffect(() => {
    setShowAllAnalytics(false);
  }, [activeSubject]);

  const hasManeuverCols = st.rows.some((r) => r.drift_deg != null || r.yaw_rate_r_prime != null);
  const doneStudyRows = st.rows.filter((r) => r.R_T_N !== null && r.R_T_N !== undefined);
  const selRuns = st.run_history.filter((rh) => selectedIds.includes(Number(rh.id)));
  const compareRuns = (selRuns.length > 0 ? selRuns : st.run_history.slice(0, 8)).filter(
    (r) => r.Fn !== null && r.Fn !== undefined && r.C_T !== null && r.C_T !== undefined
  );

  const loadedMeta = state.loaded_run_meta;
  const activeJob = state.jobs.active;
  const completedCfdCount = st.run_history.length;
  const subKey = activeSubject ? String(activeSubject) : null;
  const scopedLedgerOnly = !showAllAnalytics && subKey === "rep_ledger";
  const scopedStudiesOnly = !showAllAnalytics && (subKey === "rep_studies" || subKey === "report_studies");
  const showStudyMatrix = !scopedLedgerOnly;
  const showRunDatabase = !scopedStudiesOnly;

  const handleLoadRun = async (rid: number) => {
    setLoadingRunId(rid);
    try {
      await onStudiesAction({ action: "rundb_load_cfg", id: rid });
    } finally {
      setLoadingRunId(null);
    }
  };

  if (activeSubject === null) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div
          data-testid="studies-analytics-empty-selection"
          className="max-w-md rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-6 text-center space-y-3"
        >
          <Database className="w-7 h-7 text-sky-500 mx-auto opacity-80" />
          <div className="text-[13px] font-bold text-[var(--text-primary)]">
            No study or ledger subject selected
          </div>
          <div className="text-[11.5px] text-[var(--text-secondary)] leading-relaxed">
            Choose <strong>DOE &amp; Run DB</strong> in the Study Explorer to inspect the parametric study matrix, uncertainty verification, or archived CFD runs.
          </div>
          {onSelectSubject && (
            <button
              type="button"
              onClick={() => onSelectSubject("explorer")}
              className="px-3.5 py-1.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11.5px] font-semibold"
            >
              Open DOE &amp; Run DB →
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11.5px] font-bold text-[var(--text-secondary)]">
            {scopedLedgerOnly
              ? "Project Simulation Run Ledger"
              : scopedStudiesOnly
              ? "Parametric Study Matrix & Verification Uncertainty"
              : "Parametric Study Matrix, Verification Uncertainty & Project Run Ledger"}
          </span>
          {(scopedLedgerOnly || scopedStudiesOnly) && (
            <button
              type="button"
              onClick={() => setShowAllAnalytics(true)}
              className="text-[10.5px] font-bold text-sky-600 dark:text-sky-400 hover:underline"
            >
              Show Study Matrix + Run Ledger
            </button>
          )}
          <ProvenanceBadge info={resolveStageProvenance(state, "studies")} compact scopeLabel="Fluent Queue" />
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => (onNavigateStage ? onNavigateStage("studies", "explorer") : onSelectSubject?.("explorer"))}
            title="Switch to Explorer for fast offline analytical/GP surrogate screening (not CFD)"
            className="ms-cta-nav text-[10.5px] px-2 py-0.5 rounded inline-flex items-center gap-1"
          >
            <span>Explorer (Offline Surrogate)</span>
            <ArrowRight className="w-3 h-3" aria-hidden="true" />
          </button>
          <HelpIconButton topicId="s4_analytics_matrix" label="Parametric Study Matrix & Run Ledger" />
        </div>
      </div>

      <div className={`flex-1 overflow-y-auto p-3 ${layoutMode === "quad_analytics" ? "grid grid-cols-1 lg:grid-cols-2 gap-3 items-start" : "space-y-3"}`}>
        {/* Active Job Link Banner (P2 - STUDIES AND REVIEW) */}
        {activeJob && (
          <div
            data-testid="studies-active-job-banner"
            className="rounded-lg border border-amber-500/45 bg-amber-500/12 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11.5px]"
          >
            <div className="flex items-center gap-2 min-w-0">
              <Activity className="w-4 h-4 text-amber-600 dark:text-amber-400 animate-pulse shrink-0" />
              <span className="text-[var(--text-primary)] font-semibold truncate">
                {completedCfdCount} completed CFD runs · Active job running: <strong>{activeJob.title}</strong>
              </span>
            </div>
            <button
              type="button"
              onClick={() => window.dispatchEvent(new CustomEvent("adriti-open-dock", { detail: "Jobs" }))}
              className="px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10.5px] shrink-0"
            >
              View in Jobs →
            </button>
          </div>
        )}

        {/* Loading Run Transition Banner */}
        {loadingRunId !== null && (
          <div className="rounded-lg border border-sky-500/45 bg-sky-500/12 px-3 py-2 flex items-center gap-2 text-[11.5px] font-semibold text-sky-800 dark:text-sky-200">
            <RefreshCw className="w-4 h-4 animate-spin shrink-0" />
            <span>Loading Run #{loadingRunId} configuration, hull geometry &amp; work directory…</span>
          </div>
        )}

        {/* Persistent Loaded Run Confirmation Banner (Showcase 3 #11) */}
        {loadedMeta && (
          <div
            data-testid="loaded-run-confirmation-banner"
            className="rounded-lg border border-emerald-500/45 bg-emerald-500/10 p-3 space-y-1.5 text-[11px]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-bold text-emerald-800 dark:text-emerald-300">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>
                  Loaded Run #{loadedMeta.run_id}: {loadedMeta.label}
                </span>
              </div>
              <button
                type="button"
                onClick={() => runRowRefs.current[loadedMeta.run_id]?.scrollIntoView({ behavior: "smooth", block: "center" })}
                className="px-2 py-0.5 rounded border border-emerald-500/40 bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-bold"
              >
                Jump to Ledger #{loadedMeta.run_id}
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 font-mono text-[10px] text-[var(--text-secondary)] tabular-nums">
              <span>Method: <strong>{loadedMeta.kind}{loadedMeta.mesh_factor ? ` (×${loadedMeta.mesh_factor})` : ""}</strong></span>
              <span>
                Ledger R_T: <strong>{loadedMeta.R_T_N != null ? `${Number(loadedMeta.R_T_N).toFixed(4)} N` : "—"}</strong>
                {loadedMeta.work_dir_R_T_N != null ? ` · WorkDir ${Number(loadedMeta.work_dir_R_T_N).toFixed(4)} N` : ""}
              </span>
              <span>Timestamp: <strong>{loadedMeta.timestamp || "Saved"}</strong></span>
            </div>
            <PathChip
              path={loadedMeta.work_dir || state.project.work_dir || state.project.name}
              label="WorkDir"
              compact
              onOpen={loadedMeta.work_dir ? onOpenPath : undefined}
            />
            <div className="text-[10.5px] text-[var(--text-secondary)]">{loadedMeta.note}</div>
            {loadedMeta.diff_keys && loadedMeta.diff_keys.length > 0 && (
              <div className="text-[10px] font-mono text-[var(--text-muted)]">
                Restored/modified config sections: {loadedMeta.diff_keys.join(", ")}
              </div>
            )}
          </div>
        )}

        {/* Study Design Matrix Table */}
        {showStudyMatrix && (
        <div
          data-help-id="s4_analytics_matrix"
          data-help-label="Right Dock · Parametric Study Design Matrix"
          onPointerDown={(e) => syncHelpEvent(e, "s4_analytics_matrix", "Right Dock · Parametric Study Design Matrix")}
          className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm space-y-2"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-[12.5px] font-bold text-[var(--text-primary)]">
              {st.active_study?.name || "Parametric Study Design Matrix"}
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {(stReps as any)?.pdf && (
                <button
                  type="button"
                  onClick={() => onOpenPath((stReps as any).pdf)}
                  className="px-2 py-0.5 rounded bg-adriti-navy text-white dark:bg-sky-600 text-[10.5px] font-semibold flex items-center gap-1"
                >
                  <ExternalLink className="w-3 h-3" /> PDF
                </button>
              )}
              {(stReps as any)?.html && (
                <button
                  type="button"
                  onClick={() => onOpenPath((stReps as any).html)}
                  className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                >
                  <ExternalLink className="w-3 h-3 text-sky-500" /> HTML
                </button>
              )}
              {(stReps as any)?.pptx && (
                <button
                  type="button"
                  onClick={() => onOpenPath((stReps as any).pptx)}
                  className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 border border-amber-500/40 text-[10.5px] font-bold flex items-center gap-1"
                >
                  <ExternalLink className="w-3 h-3" /> PPTX
                </button>
              )}
              {onOpenReportsHub && (
                <button
                  type="button"
                  onClick={() => onOpenReportsHub("studies")}
                  className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-[10.5px] font-bold"
                >
                  Master Dossiers →
                </button>
              )}
              {st.active_path && (
                <div className="max-w-[260px] min-w-0">
                  <PathChip path={st.active_path} label="Study Dir" compact onOpen={onOpenPath} />
                </div>
              )}
              <HelpIconButton topicId="s4_analytics_matrix" label="Parametric Study Design Matrix" />
            </div>
          </div>

          {st.rows.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] font-mono tabular-nums">
                <thead className="bg-[var(--bg-card)] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                  <tr>
                    <th className="px-2 py-1.5 text-left">#</th>
                    <th className="px-2 py-1.5 text-left">Label</th>
                    <th className="px-2 py-1.5 text-left">State</th>
                    <th className="px-2 py-1.5 text-right">Speed</th>
                    {hasManeuverCols ? (
                      <>
                        <th className="px-2 py-1.5 text-right">β [deg]</th>
                        <th className="px-2 py-1.5 text-right">r&apos; [-]</th>
                      </>
                    ) : (
                      <th className="px-2 py-1.5 text-right">Draft [m]</th>
                    )}
                    <th className="px-2 py-1.5 text-right">R_T [N]</th>
                    {hasManeuverCols ? (
                      <>
                        <th className="px-2 py-1.5 text-right">F_y [N]</th>
                        <th className="px-2 py-1.5 text-right">M_z [N·m]</th>
                      </>
                    ) : (
                      <th className="px-2 py-1.5 text-right">C_T [-]</th>
                    )}
                    <th className="px-2 py-1.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]/50">
                  {st.rows.map((r, i) => (
                    <tr key={i} className="hover:bg-[var(--bg-hover)]">
                      <td className="px-2 py-1">{r.n ?? i + 1}</td>
                      <td className="px-2 py-1 font-sans font-medium">{r.label || `Design ${i + 1}`}</td>
                      <td className="px-2 py-1">{r.state || "ready"}</td>
                      <td className="px-2 py-1 text-right">{r.speed ?? "—"}</td>
                      {hasManeuverCols ? (
                        <>
                          <td className="px-2 py-1 text-right">{r.drift_deg ?? 0}</td>
                          <td className="px-2 py-1 text-right">{r.yaw_rate_r_prime ?? 0}</td>
                        </>
                      ) : (
                        <td className="px-2 py-1 text-right">{r.draft ?? state.hydro.draft.toFixed(3)}</td>
                      )}
                      <td className="px-2 py-1 text-right">
                        {r.R_T_N != null && Number.isFinite(Number(r.R_T_N)) ? Number(r.R_T_N).toFixed(2) : "—"}
                      </td>
                      {hasManeuverCols ? (
                        <>
                          <td className="px-2 py-1 text-right">{r.Fy_N != null && Number.isFinite(Number(r.Fy_N)) ? Number(r.Fy_N).toFixed(2) : "—"}</td>
                          <td className="px-2 py-1 text-right">{r.Mz_Nm != null && Number.isFinite(Number(r.Mz_Nm)) ? Number(r.Mz_Nm).toFixed(2) : "—"}</td>
                        </>
                      ) : (
                        <td className="px-2 py-1 text-right">
                          {r.C_T != null && Number.isFinite(Number(r.C_T)) ? Number(r.C_T).toFixed(5) : "—"}
                        </td>
                      )}
                      <td className="px-2 py-1 text-right">
                        <button
                          type="button"
                          onClick={() => onStudiesAction({ action: "load_design", design_n: r.n ?? i + 1 })}
                          className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[10px]"
                        >
                          Load
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-[12px] text-[var(--text-muted)] py-5 text-center">
              Create a Speed, Condition-Table, or Multi-Hull study on the left to populate design rows.
            </div>
          )}

          {doneStudyRows.length > 1 && (
            <div className="min-h-[220px] h-auto pt-2 flex flex-col">
              <MultiCurveChart
                title="Study Total Resistance R_T Across Designs"
                xLabel="Design / Speed"
                yLabel="R_T [N]"
                xValues={doneStudyRows.map((r, idx) => Number(r.speed ?? r.n ?? idx + 1))}
                series={[
                  {
                    name: "R_T [N]",
                    values: doneStudyRows.map((r) => Number(r.R_T_N)),
                    color: "#0284c7",
                  },
                ]}
              />
            </div>
          )}
        </div>
        )}

        {/* Simulation Run Database Manager */}
        {showRunDatabase && (
        <div
          data-help-id="s4_analytics_rundb"
          data-help-label="Right Dock · Simulation Run Database"
          onPointerDown={(e) => syncHelpEvent(e, "s4_analytics_rundb", "Right Dock · Simulation Run Database")}
          className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm space-y-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[12.5px] font-bold text-[var(--text-primary)]">
              <Database className="w-4 h-4 text-amber-500" /> Simulation Run Database ({st.run_history.length})
            </div>
            <div className="flex items-center gap-1.5">
              <HelpIconButton topicId="s4_analytics_rundb" label="Simulation Run Database" />
              <select
                value={st.rundb_filter || "all"}
                onChange={(e) => onStudiesAction({ action: "rundb_filter", filter: e.target.value })}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-0.5 text-[11px]"
              >
                {["all", "single", "sweep", "sweep-point", "refine", "refine-level"].map((f) => (
                  <option key={f} value={f}>
                    Show: {f}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => onStudiesAction({ action: "rundb_export_csv" })}
                className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold"
              >
                Export CSV
              </button>
            </div>
          </div>

          {compareRuns.length > 1 && (() => {
            const sortedCmp = compareRuns.slice().sort((a, b) => Number(a.Fn) - Number(b.Fn));
            const fnVals = sortedCmp.map((r) => Number(r.Fn));
            const ctVals = sortedCmp.map((r) => Number(r.C_T));
            const sameFn = Math.max(...fnVals) - Math.min(...fnVals) < 1e-6;
            const sameCt = Math.max(...ctVals) - Math.min(...ctVals) < 1e-7;
            const runIdsTxt = sortedCmp.map((r) => `#${r.id}`).join(", ");
            const cmpCaption = sameFn
              ? sameCt
                ? `Coincident operating points (${runIdsTxt}): identical Fn = ${fnVals[0].toFixed(3)} and C_T = ${ctVals[0].toFixed(5)} — markers separated slightly so every selected run is visible.`
                : `Single-Fn comparison (${runIdsTxt}) at Fn = ${fnVals[0].toFixed(3)} — ΔC_T = ${(Math.max(...ctVals) - Math.min(...ctVals)).toFixed(5)}.`
              : undefined;
            return (
              <div className="space-y-1.5">
                <div className="min-h-[255px] h-auto pt-1 flex flex-col" data-testid="ledger-comparison-chart">
                  <MultiCurveChart
                    title="Selected Runs Comparison: C_T vs Froude Number Fn"
                    xLabel="Froude Number Fn"
                    yLabel="Total Drag Coefficient C_T"
                    xValues={fnVals}
                    pointLabels={sortedCmp.map((r) => `#${r.id}`)}
                    metaCaption={cmpCaption}
                    series={[
                      {
                        name: "C_T",
                        values: ctVals,
                        color: "#d97706",
                      },
                    ]}
                  />
                </div>
                <div
                  data-testid="ledger-comparison-points-summary"
                  aria-label="Compared run values"
                  className="flex flex-wrap items-center gap-1.5 px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/75 text-[10px] font-mono tabular-nums text-[var(--text-secondary)]"
                >
                  <span className="font-sans font-bold text-[var(--text-primary)]">Compared Runs:</span>
                  {sortedCmp.map((r) => (
                    <span
                      key={String(r.id)}
                      className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)]"
                    >
                      <strong>#{r.id}</strong> Fn={Number(r.Fn).toFixed(3)} · C_T={Number(r.C_T).toFixed(5)}
                      {r.R_T_N != null ? ` · R_T=${Number(r.R_T_N).toFixed(2)} N` : ""}
                    </span>
                  ))}
                </div>
              </div>
            );
          })()}

          {st.rundb_path && (
            <PathChip path={st.rundb_path} label="Ledger DB" compact />
          )}

          <div className="px-2.5 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/75 flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-[var(--text-secondary)]">
            <span className="flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5 text-sky-500 shrink-0" aria-hidden="true" />
              <span>
                {selRuns.length > 0
                  ? `${selRuns.length} run(s) selected via Cmp for C_T(Fn) comparison above.`
                  : "Tick Cmp checkboxes on 2+ runs to plot & compare their C_T vs Fn curves above."}
              </span>
            </span>
            <span className="text-[10px] font-mono text-[var(--text-muted)]">
              Load = restore config &amp; work_dir · Dir = open run folder · Delete = remove from ledger
            </span>
          </div>

          {st.run_history.length > 0 ? (
            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-[11px] font-mono tabular-nums">
                <thead className="bg-[var(--bg-card)] text-[var(--text-muted)] border-b border-[var(--border-subtle)] sticky top-0">
                  <tr>
                    <th className="px-1.5 py-1 text-left" title="Select 2+ runs to compare C_T vs Fn">Cmp</th>
                    <th className="px-1.5 py-1 text-left">ID</th>
                    <th className="px-1.5 py-1 text-left">Date</th>
                    <th className="px-1.5 py-1 text-left">Project</th>
                    <th className="px-1.5 py-1 text-left">Method</th>
                    <th className="px-1.5 py-1 text-left">Kind</th>
                    <th className="px-1.5 py-1 text-right">Fn</th>
                    <th className="px-1.5 py-1 text-right">C_T</th>
                    <th className="px-1.5 py-1 text-right">R_T [N]</th>
                    <th className="px-1.5 py-1 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]/50">
                  {st.run_history.map((rh, idx) => {
                    const rid = Number(rh.id ?? idx);
                    const checked = selectedIds.includes(rid);
                    const isLoadedRow = loadedMeta?.run_id === rid;
                    const isLoadingThis = loadingRunId === rid;
                    const rawDate = rh.created || rh.timestamp || rh.date;
                    const dateTxt = formatLedgerDate(rawDate);
                    const methodTxt = formatLedgerMethod(rh);
                    const methodTitle = [
                      rh.symmetry ? `Symmetry: ${rh.symmetry}` : null,
                      rh.cells ? `Cells: ${Number(rh.cells).toLocaleString()}` : null,
                      rh.iterations ? `Iterations: ${rh.iterations}` : null,
                      rh.yplus_mean != null ? `y+: ${Number(rh.yplus_mean).toFixed(1)}` : null,
                      rh.V_ms != null ? `V: ${Number(rh.V_ms).toFixed(3)} m/s` : null,
                      rh.T != null ? `T: ${Number(rh.T).toFixed(3)} m` : null,
                    ]
                      .filter(Boolean)
                      .join(" · ");
                    return (
                      <tr
                        key={rid}
                        ref={(el) => {
                          runRowRefs.current[rid] = el;
                        }}
                        className={`hover:bg-[var(--bg-hover)] ${isLoadedRow ? "bg-emerald-500/10" : ""}`}
                      >
                        <td className="px-1.5 py-1">
                          <input
                            type="checkbox"
                            aria-label={`Compare run #${rid}`}
                            title={`Include run #${rid} in C_T vs Fn comparison chart`}
                            checked={checked}
                            onChange={(e) =>
                              setSelectedIds((prev) => (e.target.checked ? [...prev, rid] : prev.filter((x) => x !== rid)))
                            }
                            className="accent-amber-500"
                          />
                        </td>
                        <td className="px-1.5 py-1 whitespace-nowrap">
                          <span>#{rid}</span>
                          {isLoadedRow && (
                            <span className="ml-1 px-1 py-0.2 rounded bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 text-[9px] font-bold">
                              Loaded
                            </span>
                          )}
                        </td>
                        <td className="px-1.5 py-1 whitespace-nowrap text-[10.5px] text-[var(--text-secondary)]" title={String(rawDate || "")}>
                          {dateTxt}
                        </td>
                        <td className="px-1.5 py-1 truncate max-w-[130px]" title={String(rh.label || rh.project || "")}>
                          {rh.label || rh.project || rh.project_name || "hull"}
                        </td>
                        <td className="px-1.5 py-1 whitespace-nowrap text-[10.5px] text-[var(--text-secondary)]" title={methodTitle || methodTxt}>
                          {methodTxt}
                        </td>
                        <td className="px-1.5 py-1">{rh.kind || "single"}</td>
                        <td className="px-1.5 py-1 text-right">{rh.Fn != null && Number.isFinite(Number(rh.Fn)) ? Number(rh.Fn).toFixed(3) : "—"}</td>
                        <td className="px-1.5 py-1 text-right">{rh.C_T != null && Number.isFinite(Number(rh.C_T)) ? Number(rh.C_T).toFixed(5) : "—"}</td>
                        <td className="px-1.5 py-1 text-right">{rh.R_T_N != null && Number.isFinite(Number(rh.R_T_N)) ? Number(rh.R_T_N).toFixed(2) : "—"}</td>
                        <td className="px-1.5 py-1 text-right">
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              disabled={loadingRunId !== null}
                              onClick={() => handleLoadRun(rid)}
                              title={`Load Run #${rid} config YAML, hull & work_dir into active workspace`}
                              className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] disabled:opacity-50 text-[10px]"
                            >
                              {isLoadingThis ? "Loading…" : "Load"}
                            </button>
                            {rh.work_dir && (
                              <button
                                type="button"
                                onClick={() => onOpenPath(rh.work_dir)}
                                title={`Open archived run directory: ${rh.work_dir}`}
                                className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[10px]"
                              >
                                Dir
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => onStudiesAction({ action: "rundb_delete", id: rid })}
                              aria-label={`Delete run #${rid} from ledger`}
                              title={`Delete Run #${rid} from index.sqlite ledger`}
                              className="text-red-500 p-0.5 hover:bg-red-500/10 rounded"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-[11.5px] text-[var(--text-muted)] leading-relaxed">
              Completed CFD runs, speed sweeps, and GCI studies are automatically archived in the project run database.
            </div>
          )}
        </div>
        )}
      </div>
    </div>
  );
};
