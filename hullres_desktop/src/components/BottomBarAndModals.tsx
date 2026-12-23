import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  ExternalLink,
  FileCode2,
  FileText,
  FolderOpen,
  Loader2,
  Play,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Terminal,
  X,
} from "lucide-react";
import {
  AutoPilotLiveProgress,
  AutoSynthesizeRequest,
  AutoSynthesizeResponse,
  AutoSynthesizeStageStep,
  ProjectInspectionInfo,
  StudioId,
  StudioState,
} from "../types";
import { PathChip, fmtNum, syncHelpEvent } from "./ui/Primitives";

export const BottomStatusDrawer: React.FC<{
  state: StudioState | null;
  logs: string[];
  onClearLogs?: () => void;
  onOpenDoctor: () => void;
}> = ({ state, logs, onClearLogs, onOpenDoctor }) => {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerHeight, setDrawerHeight] = useState(184);
  const [draggingH, setDraggingH] = useState(false);
  const [logFilter, setLogFilter] = useState("");
  const [copied, setCopied] = useState(false);
  const logContainerRef = useRef<HTMLDivElement | null>(null);
  const hyd = state?.hydro;
  const s = hyd?.summary || {};
  const activeJob = state?.jobs?.active;
  const filteredLogs = logFilter.trim()
    ? logs.filter((ln) => ln.toLowerCase().includes(logFilter.trim().toLowerCase()))
    : logs;

  useEffect(() => {
    if (drawerOpen && logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [drawerOpen, filteredLogs.length]);

  return (
    <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-panel)] shrink-0 z-20">
      {drawerOpen && (
        <>
          <div
            title="Drag to resize Console Drawer (double-click to reset)"
            onDoubleClick={() => setDrawerHeight(184)}
            onPointerDown={(e) => {
              e.preventDefault();
              const startY = e.clientY;
              const startH = drawerHeight;
              setDraggingH(true);
              const onMove = (ev: PointerEvent) => {
                const nextH = Math.min(460, Math.max(116, startH + (startY - ev.clientY)));
                setDrawerHeight(nextH);
              };
              const onUp = () => {
                setDraggingH(false);
                window.removeEventListener("pointermove", onMove);
                window.removeEventListener("pointerup", onUp);
              };
              window.addEventListener("pointermove", onMove);
              window.addEventListener("pointerup", onUp);
            }}
            className={`pane-splitter-h ${draggingH ? "dragging" : ""}`}
          />
          <div className="bg-slate-900 border-b border-slate-800 px-3 py-1 flex items-center justify-between gap-2 text-[11px] text-slate-300">
            <div className="flex items-center gap-1.5 flex-1 max-w-xs bg-slate-950 border border-slate-800 rounded px-2 py-0.5">
              <Search className="w-3 h-3 text-slate-400 shrink-0" />
              <input
                type="text"
                value={logFilter}
                onChange={(e) => setLogFilter(e.target.value)}
                placeholder="Filter telemetry logs…"
                className="bg-transparent text-slate-200 placeholder-slate-500 text-[11px] font-mono outline-none w-full"
              />
              {logFilter && (
                <button type="button" aria-label="Clear log filter" onClick={() => setLogFilter("")} className="text-slate-400 hover:text-white">
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[10.5px]">
              <span className="text-slate-400">
                {filteredLogs.length}/{logs.length} lines
              </span>
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(filteredLogs.join("\n"));
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                }}
                className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
              >
                {copied ? "Copied ✓" : "Copy"}
              </button>
              {onClearLogs && (
                <button
                  type="button"
                  onClick={onClearLogs}
                  className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                aria-label="Close console drawer"
                onClick={() => setDrawerOpen(false)}
                className="p-0.5 rounded hover:bg-slate-800 text-slate-400 hover:text-white"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div
            ref={logContainerRef}
            style={{ height: `${drawerHeight}px` }}
            className="border-b border-[var(--border-subtle)] bg-slate-950 text-slate-200 p-2.5 font-mono text-[11px] overflow-y-auto space-y-0.5"
          >
            {filteredLogs.length === 0 ? (
              <div className="text-slate-500">
                {logs.length === 0 ? "Studio telemetry stream connected. Ready." : "No log lines match current filter."}
              </div>
            ) : (
              filteredLogs.map((ln, idx) => {
                const low = ln.toLowerCase();
                const colClass =
                  low.includes("error") || low.includes("traceback") || low.includes("failed")
                    ? "text-rose-400 font-semibold"
                    : low.includes("warn")
                    ? "text-amber-300"
                    : low.includes("[blade]") || low.includes("certified") || low.includes("complete")
                    ? "text-emerald-300"
                    : "text-slate-200";
                return (
                  <div key={idx} className={`leading-relaxed whitespace-pre-wrap break-all ${colClass}`}>
                    {ln}
                  </div>
                );
              })
            )}
          </div>
        </>
      )}

      <div className="h-7 px-3 flex items-center justify-between gap-3 text-[11px] font-mono tabular-nums">
        <div className="flex items-center gap-3 min-w-0">
          <span className="flex items-center gap-1.5 font-sans font-bold text-[var(--text-primary)] shrink-0">
            <span
              className={`w-2 h-2 rounded-full ${
                activeJob ? "bg-amber-500 animate-ping" : "bg-emerald-500"
              }`}
            />
            {activeJob ? activeJob.title : state?.blade?.has_result ? state.blade.status_pill : "READY"}
          </span>

          {hyd && (
            <span className="text-[var(--text-muted)] truncate hidden sm:inline">
              LWL {fmtNum(s["LWL [m]"], 3, "0.000")} m · Δ {fmtNum(s["Displacement [t]"], 3, "0.000")} t · T {fmtNum(hyd.draft, 3, "0.000")} m · Fn {fmtNum(hyd.froude, 3, "0.000")}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            data-help-id="ws_topbar_projects"
            data-help-label="Bottom Bar · Solver & Mesher Telemetry Console"
            onPointerDown={(e) => syncHelpEvent(e, "ws_topbar_projects", "Bottom Bar · Solver & Mesher Telemetry Console")}
            onClick={() => setDrawerOpen((v) => !v)}
            className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
          >
            <Terminal className="w-3 h-3 text-sky-500" />
            <span>Console ({logs.length})</span>
            {drawerOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
          </button>

          <button
            type="button"
            data-help-id="req_overview"
            data-help-label="Bottom Bar · Workstation & Ansys Environment Doctor"
            onPointerDown={(e) => syncHelpEvent(e, "req_overview", "Bottom Bar · Workstation & Ansys Environment Doctor")}
            onClick={onOpenDoctor}
            className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-[var(--bg-hover)] text-emerald-600 dark:text-emerald-400 font-semibold"
          >
            <ShieldCheck className="w-3 h-3" />
            <span>Env Doctor</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export const ConfigYamlModal: React.FC<{
  open: boolean;
  initialYaml: string;
  onClose: () => void;
  onReload: () => Promise<string>;
  onApply: (yamlText: string) => Promise<void>;
  onSaveProject: () => Promise<void>;
}> = ({ open, initialYaml, onClose, onReload, onApply, onSaveProject }) => {
  const [text, setText] = useState(initialYaml);
  const [err, setErr] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);

  useEffect(() => {
    setText(initialYaml);
    setErr(null);
    setStatus(null);
  }, [initialYaml, open]);

  if (!open) return null;

  return (
    <div role="dialog" aria-modal="true" aria-label="Project YAML editor" className="fixed inset-0 z-[85] bg-slate-950/75 flex items-center justify-center p-4">
      <div className="w-full max-w-3xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden flex flex-col h-[82vh]">
        <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between bg-adriti-navy text-white shrink-0">
          <div className="flex items-center gap-2">
            <FileCode2 className="w-5 h-5 text-sky-300" />
            <div>
              <div className="text-[13.5px] font-bold">Live Project Configuration YAML Inspector &amp; Editor</div>
              <div className="text-[11px] text-sky-200/80">
                Edit the hull, mesh, boundaries, solver, wave and propulsion configuration
              </div>
            </div>
          </div>
          <button type="button" aria-label="Close YAML editor" onClick={onClose} className="p-1 rounded hover:bg-white/10">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 p-3 flex flex-col gap-2 min-h-0">
          {err && (
            <div className="px-3 py-2 rounded bg-red-500/15 border border-red-500/40 text-red-600 dark:text-red-300 text-[11.5px] font-mono">
              {err}
            </div>
          )}
          {status && (
            <div className="px-3 py-1.5 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-700 dark:text-emerald-300 text-[11.5px] font-semibold">
              {status}
            </div>
          )}
          <textarea
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setStatus(null);
            }}
            spellCheck={false}
            className="flex-1 w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 text-slate-100 p-3 font-mono text-[11.5px] leading-relaxed outline-none focus:border-sky-500 resize-none"
          />
        </div>

        <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-card)] flex items-center justify-between gap-2 shrink-0">
          <button
            type="button"
            onClick={async () => {
              const fresh = await onReload();
              setText(fresh);
              setErr(null);
              setStatus("Reloaded live project state.");
            }}
            className="px-3 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[12px] font-medium flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Reload from Studio
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={async () => {
                try {
                  setErr(null);
                  await onApply(text);
                  setStatus("Configuration applied to active Studio session.");
                } catch (e: any) {
                  setErr(e?.message || String(e));
                }
              }}
              className="px-3.5 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-[12px] font-bold"
            >
              Apply YAML to Studio
            </button>
            <button
              type="button"
              onClick={async () => {
                try {
                  setErr(null);
                  await onApply(text);
                  await onSaveProject();
                  setStatus("Applied & saved project YAML to disk.");
                } catch (e: any) {
                  setErr(e?.message || String(e));
                }
              }}
              className="px-3.5 py-1.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[12px] font-bold flex items-center gap-1.5"
            >
              <Save className="w-3.5 h-3.5" /> Apply &amp; Save File
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export const DoctorModal: React.FC<{
  open: boolean;
  report: Record<string, any> | null;
  fallbackHardware?: StudioState["hardware"] | null;
  provisioning: boolean;
  provisionLogs: string[];
  onClose: () => void;
  onRefresh?: () => void;
  onProvision: (opts?: { offline?: boolean; upgrade_latest?: boolean; refresh_wheelhouse?: boolean }) => void;
}> = ({ open, report, fallbackHardware, provisioning, provisionLogs, onClose, onRefresh, onProvision }) => {
  const [refreshWheelsOnUpgrade, setRefreshWheelsOnUpgrade] = useState(true);
  if (!open) return null;

  const ansys = report?.ansys || {
    active_label: fallbackHardware?.active_fluent_label,
    installations: fallbackHardware?.ansys_installations || [],
    compatibility_mode: "native_schema",
  };
  const gpu = report?.gpu || fallbackHardware?.gpu || {};
  const wheelhouse = report?.offline_wheelhouse || {};
  const sysPrereqs = report?.system_prereqs || null;
  const pkgs: Array<Record<string, any>> = report?.packages || [];
  const loadingReport = report === null;

  return (
    <div role="dialog" aria-modal="true" aria-label="Workstation environment doctor" className="fixed inset-0 z-[85] bg-slate-950/75 flex items-center justify-center p-4">
      <div className="w-full max-w-2xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden flex flex-col max-h-[85vh]">
        <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between bg-adriti-navy text-white">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-emerald-400" />
            <div>
              <div className="text-[13.5px] font-bold">Workstation Environment &amp; Ansys Multi-Version Doctor</div>
              <div className="text-[11px] text-sky-200/80">
                Desktop dependencies, solver installations and version checks
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1">
            {onRefresh && (
              <button
                type="button"
                aria-label="Refresh environment checks"
                onClick={onRefresh}
                title="Re-scan workstation hardware, system prerequisites, and installed packages"
                className="p-1.5 rounded hover:bg-white/10 text-sky-200"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            )}
            <button type="button" aria-label="Close environment doctor" onClick={onClose} className="p-1 rounded hover:bg-white/10">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 overflow-y-auto space-y-3 text-[12px]">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <div className="p-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)]">
              <div className="text-[10.5px] uppercase font-bold text-[var(--text-muted)]">Python &amp; GPU Runtime</div>
              <div className="font-mono font-bold mt-1">
                Python {report?.python_version || "3.12"} · {report?.cpu_count || fallbackHardware?.cpu_count || 8} CPUs
              </div>
              <div className="text-[11px] text-[var(--text-secondary)] mt-0.5 flex items-center gap-1">
                <Cpu className="w-3.5 h-3.5 text-amber-500 shrink-0" />
                <span className="truncate">{gpu.label || (gpu.name ? `${gpu.name} (${gpu.vram_mib} MiB)` : "CPU MPI Mode")}</span>
              </div>
            </div>

            <div className="p-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)]">
              <div className="text-[10.5px] uppercase font-bold text-[var(--text-muted)]">Ansys Solver Discovery</div>
              <div className="font-mono font-bold mt-1">{ansys.active_label || "Hydro + 3D Blade Standalone Mode"}</div>
              <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Schema Bridge: <span className="font-mono font-semibold">{ansys.compatibility_mode || "auto"}</span>
              </div>
            </div>

            <div className="p-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] sm:col-span-2">
              <div className="text-[10.5px] uppercase font-bold text-[var(--text-muted)]">
                Air-Gapped Offline Bundle &amp; Online PyPI Updater
              </div>
              <div className="font-mono font-bold mt-1">
                {wheelhouse.ready
                  ? `Offline Wheelhouse Active (${wheelhouse.wheel_count} local wheels${wheelhouse.portable_python_bundled ? " + Portable Python 3.12" : ""})`
                  : "Hybrid Mode: Ready for Offline Wheelhouse (./wheels) or Direct Online PyPI Sync"}
              </div>
              <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Offline Python setup uses the wheels in <span className="font-mono">.\wheels</span>. Install the Windows prerequisites on the workstation before disconnecting it.
                {sysPrereqs && (
                  <span className="block mt-1 font-mono text-[10.5px] text-emerald-700 dark:text-emerald-300">
                    Windows Runtimes: VC++ x64 {sysPrereqs.vc_runtime_ok ? "READY ✓" : "MISSING"} · Edge WebView2{" "}
                    {sysPrereqs.webview2_ok ? `READY ✓ (${sysPrereqs.webview2_version || "Evergreen"})` : "MISSING"}
                  </span>
                )}
              </div>
            </div>
          </div>

          {ansys.installations && ansys.installations.length > 0 && (
            <div className="p-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
              <div className="text-[11px] font-bold">Detected Ansys Installations on Workstation</div>
                {ansys.installations.map((inst: any) => (
                <div key={inst.code} className="flex items-center justify-between gap-2 text-[11px] font-mono">
                  <span className="shrink-0">
                    {inst.label} ({inst.env_var})
                  </span>
                  <PathChip path={inst.root_path} compact className="max-w-[300px]" />
                </div>
              ))}
            </div>
          )}

          {/* Package Matrix + Dual Offline Repair / Download Latest Online Controls */}
          <div className="rounded-lg border border-[var(--border-subtle)] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-bold text-[12px]">
                Verified Studio, CAD &amp; PyAnsys Packages ({loadingReport ? "scanning…" : pkgs.length})
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={provisioning}
                  onClick={() => onProvision({ upgrade_latest: false })}
                  title="Install/verify from local ./wheels air-gapped bundle if present, else locked uv.lock"
                  className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-bold text-[11.5px]"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${provisioning ? "animate-spin" : ""}`} />
                  <span>{provisioning ? "Working…" : "Verify / Repair (Offline-First)"}</span>
                </button>
                <button
                  type="button"
                  disabled={provisioning}
                  onClick={() =>
                    onProvision({
                      offline: false,
                      upgrade_latest: true,
                      refresh_wheelhouse: Boolean(wheelhouse.ready && refreshWheelsOnUpgrade),
                    })
                  }
                  title="Bypass offline wheelhouse and download the newest compatible PyPI & PyAnsys packages online"
                  className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-bold text-[11.5px]"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Latest Packages (Online)</span>
                </button>
              </div>
            </div>

            {wheelhouse.ready && (
              <label className="flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={refreshWheelsOnUpgrade}
                  onChange={(e) => setRefreshWheelsOnUpgrade(e.target.checked)}
                  className="accent-sky-600"
                />
                <span>Also refresh local <code className="font-mono">.\wheels</code> air-gapped cache when downloading latest packages</span>
              </label>
            )}

            {provisionLogs.length > 0 && (
              <div className="mb-2 p-2 rounded bg-slate-950 text-emerald-300 font-mono text-[10.5px] max-h-28 overflow-y-auto">
                {provisionLogs.map((l, i) => (
                  <div key={i}>{l}</div>
                ))}
              </div>
            )}

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 max-h-48 overflow-y-auto text-[11px] font-mono">
              {pkgs.map((p) => (
                <div
                  key={p.name}
                  className="flex items-center justify-between px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]"
                >
                  <span className="truncate">{p.name}</span>
                  <span className={p.installed ? "text-emerald-600 dark:text-emerald-400" : "text-amber-500"}>
                    {p.installed ? <CheckCircle2 className="w-3.5 h-3.5 inline" /> : "missing"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const CommandPaletteModal: React.FC<{
  open: boolean;
  onClose: () => void;
  onSelectStudio: (s: StudioId) => void;
  onToggleDark: () => void;
  onAction: (id: string) => void;
}> = ({ open, onClose, onSelectStudio, onToggleDark, onAction }) => {
  const [query, setQuery] = useState("");
  const [selIndex, setSelIndex] = useState(0);

  useEffect(() => {
    if (open) {
      setQuery("");
      setSelIndex(0);
    }
  }, [open]);

  if (!open) return null;

  const items = [
    {
      id: "autopilot",
      label: "Auto-Design Best Propulsion System (Closed-Loop Stage 1 → 6 Auto-Pilot)",
      run: () => onAction("autopilot"),
    },
    { id: "s1", label: "Go to 1 · Hull, Appendages & Stability (Ctrl+1)", run: () => onSelectStudio("hull") },
    { id: "s2", label: "Go to 2 · Towed Resistance, Squat & 3D Wake (Ctrl+2)", run: () => onSelectStudio("cfd") },
    { id: "s3", label: "Go to 3 · Propulsor, CPP & Rudder Studio (Ctrl+3)", run: () => onSelectStudio("propulsor") },
    { id: "s4", label: "Go to 4 · Coupled Self-Propulsion & 2-Pass Spiral (Ctrl+4)", run: () => onSelectStudio("selfprop") },
    { id: "s5", label: "Go to 5 · 6-DOF Maneuvering & STANAG / SHOL Seakeeping (Ctrl+5)", run: () => onSelectStudio("dynamics") },
    { id: "s6", label: "Go to 6 · Master Dossiers, Studies & Run Ledger (Ctrl+6)", run: () => onSelectStudio("reports") },
    { id: "help", label: "Open Engineering Help, Theory & Workstation Requirements (F1)", run: () => onAction("help") },
    { id: "save_modal", label: "Save Project… (Choose With or Without Results)", run: () => onAction("save_modal") },
    { id: "open_modal", label: "Open Saved Project… (Choose With or Without Results)", run: () => onAction("open_modal") },
    { id: "save_no_res", label: "Quick Save Project Setup Only (Without Results)", run: () => onAction("save_without_results") },
    { id: "clear_res", label: "Clear Loaded CFD & Propulsor Results (Keep Setup)", run: () => onAction("clear_results") },
    { id: "expert", label: "Toggle Standard / Full Expert CAE Controls Mode", run: () => onAction("expert") },
    { id: "yaml", label: "Open Live Raw config.yaml Editor", run: () => onAction("yaml") },
    { id: "synth", label: "Synthesize & Optimize 3D Wake-Adapted Propeller", run: () => onAction("synthesize") },
    { id: "open_hull", label: "Open Hull CAD / Mesh File…", run: () => onAction("open_hull") },
    { id: "demo", label: "Load Bundled Wigley Hull Demo", run: () => onAction("demo") },
    { id: "quad", label: "Switch to Quad 2×2 Simultaneous Engineering Plots", run: () => onAction("quad") },
    { id: "theme", label: "Toggle Daylight Maritime / Deep Ocean Dark Theme", run: onToggleDark },
    { id: "doctor", label: "Open Environment & Ansys Version Doctor", run: () => onAction("doctor") },
  ].filter((i) => i.label.toLowerCase().includes(query.toLowerCase()));

  const clampedIdx = items.length ? Math.min(Math.max(0, selIndex), items.length - 1) : 0;

  return (
    <div role="dialog" aria-modal="true" aria-label="Command palette" className="fixed inset-0 z-[85] bg-slate-950/50 backdrop-blur-xs flex items-start justify-center pt-20 p-4" onClick={onClose}>
      <div
        className="w-full max-w-lg rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 px-3 py-2.5 border-b border-[var(--border-subtle)]">
          <Search className="w-4 h-4 text-[var(--text-muted)]" />
          <input
            autoFocus
            type="text"
            value={query}
            placeholder="Type a studio command or action… (↑/↓/Enter, Esc)"
            onChange={(e) => {
              setQuery(e.target.value);
              setSelIndex(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              } else if (e.key === "ArrowDown") {
                e.preventDefault();
                setSelIndex((i) => (items.length ? (i + 1) % items.length : 0));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSelIndex((i) => (items.length ? (i - 1 + items.length) % items.length : 0));
              } else if (e.key === "Enter" && items[clampedIdx]) {
                e.preventDefault();
                items[clampedIdx].run();
                onClose();
              }
            }}
            className="w-full bg-transparent text-[13px] text-[var(--text-primary)] outline-none"
          />
        </div>
        <div className="max-h-72 overflow-y-auto py-1">
          {items.map((it, idx) => (
            <button
              key={it.id}
              type="button"
              onMouseEnter={() => setSelIndex(idx)}
              onClick={() => {
                it.run();
                onClose();
              }}
              className={`w-full px-3.5 py-2 text-left text-[12.5px] text-[var(--text-primary)] flex items-center justify-between ${
                idx === clampedIdx ? "bg-[var(--bg-hover)] font-semibold" : "hover:bg-[var(--bg-hover)]"
              }`}
            >
              <span>{it.label}</span>
              <span className="text-[10.5px] font-mono text-[var(--text-muted)]">↵</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};

export const ProjectSaveLoadModal: React.FC<{
  open: boolean;
  mode: "save" | "load";
  state: StudioState | null;
  inspected: ProjectInspectionInfo | null;
  busy: boolean;
  statusMessage: string | null;
  errorMessage: string | null;
  onClose: () => void;
  onSwitchMode: (m: "save" | "load") => void;
  onPickLoadFile: (directPath?: string) => Promise<void>;
  onExecuteSave: (opts: {
    include_results: boolean;
    format: "amsproj" | "yaml";
    include_raw_fluent_h5: boolean;
    overwrite_current: boolean;
  }) => Promise<void>;
  onExecuteLoad: (opts: { path: string; include_results: boolean }) => Promise<void>;
}> = ({
  open,
  mode,
  state,
  inspected,
  busy,
  statusMessage,
  errorMessage,
  onClose,
  onSwitchMode,
  onPickLoadFile,
  onExecuteSave,
  onExecuteLoad,
}) => {
  const [includeResults, setIncludeResults] = useState<boolean>(true);
  const [saveFormat, setSaveFormat] = useState<"amsproj" | "yaml">("amsproj");
  const [includeFluentH5, setIncludeFluentH5] = useState<boolean>(false);

  useEffect(() => {
    if (!open) return;
    if (mode === "load" && inspected) {
      setIncludeResults(Boolean(inspected.has_any_results));
    } else if (mode === "save") {
      setIncludeResults(Boolean(state?.project?.has_any_results ?? true));
    }
  }, [open, mode, inspected, state?.project?.has_any_results]);

  if (!open) return null;

  const prj = state?.project;
  const currentTarget = prj?.archive_path || prj?.config_path || null;
  const nStudies = state?.studies?.studies?.length || 0;

  return (
    <div role="dialog" aria-modal="true" aria-label="Save or load project" className="fixed inset-0 z-[85] bg-slate-950/60 backdrop-blur-sm flex items-center justify-center p-4" onClick={onClose}>
      <div
        className="w-full max-w-2xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden flex flex-col max-h-[88vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header + Save/Load Mode Tabs */}
        <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between bg-adriti-navy text-white shrink-0">
          <div className="flex items-center gap-2.5">
            {mode === "save" ? (
              <Archive className="w-5 h-5 text-amber-400" />
            ) : (
              <FolderOpen className="w-5 h-5 text-emerald-400" />
            )}
            <div>
              <div className="text-[13.5px] font-bold">
                {mode === "save"
                  ? "Save Project — Setup Only or Full Archive With Results"
                  : "Load Saved Project — With or Without Simulation Results"}
              </div>
              <div className="text-[11px] text-sky-200/85">
                Portable self-contained <code className="font-mono">.amsproj</code> bundles &amp; lightweight <code className="font-mono">.yaml</code> configurations
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex bg-slate-950/40 p-0.5 rounded-md border border-white/15 text-[11px] font-semibold">
              <button
                type="button"
                onClick={() => onSwitchMode("save")}
                className={`px-2.5 py-1 rounded ${mode === "save" ? "bg-amber-500 text-slate-950 font-bold" : "text-slate-200 hover:text-white"}`}
              >
                Save Project
              </button>
              <button
                type="button"
                onClick={() => onSwitchMode("load")}
                className={`px-2.5 py-1 rounded ${mode === "load" ? "bg-emerald-500 text-slate-950 font-bold" : "text-slate-200 hover:text-white"}`}
              >
                Load Project
              </button>
            </div>
            <button type="button" aria-label="Close project modal" onClick={onClose} className="p-1 rounded hover:bg-white/10">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 overflow-y-auto space-y-3.5 text-[12.5px]">
          {errorMessage && (
            <div className="px-3 py-2 rounded-lg bg-red-500/15 border border-red-500/40 text-red-600 dark:text-red-300 text-[11.5px] font-mono">
              {errorMessage}
            </div>
          )}
          {statusMessage && (
            <div className="px-3 py-2 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-emerald-700 dark:text-emerald-300 text-[11.5px] font-semibold">
              {statusMessage}
            </div>
          )}

          {mode === "save" ? (
            <>
              {/* Current Workspace Inventory */}
              <div className="p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-2">
                <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                  Active Workspace Inventory ({prj?.name || "wigley_demo"})
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11.5px]">
                  <div className="p-2 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)]">
                    <div className="text-[10px] uppercase text-[var(--text-muted)] font-semibold">Hull CAD</div>
                    <div className="font-bold truncate mt-0.5">{prj?.hull_name || "None"}</div>
                  </div>
                  <div className="p-2 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)]">
                    <div className="text-[10px] uppercase text-[var(--text-muted)] font-semibold">Tow-Tank CFD</div>
                    <div className={`font-bold mt-0.5 ${prj?.has_cfd_results ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}`}>
                      {prj?.has_cfd_results ? "Results Available" : "Setup Only"}
                    </div>
                  </div>
                  <div className="p-2 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)]">
                    <div className="text-[10px] uppercase text-[var(--text-muted)] font-semibold">3D Propulsor</div>
                    <div className={`font-bold mt-0.5 ${prj?.has_blade_results ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}`}>
                      {prj?.has_blade_results ? "Blade results" : "Inputs Only"}
                    </div>
                  </div>
                  <div className="p-2 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)]">
                    <div className="text-[10px] uppercase text-[var(--text-muted)] font-semibold">Studies</div>
                    <div className="font-bold mt-0.5">{nStudies} {nStudies === 1 ? "Study" : "Studies"}</div>
                  </div>
                </div>
              </div>

              {/* With vs Without Results Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => setIncludeResults(true)}
                  className={`p-3 rounded-lg border text-left transition-all ${
                    includeResults
                      ? "border-amber-500 bg-amber-500/10 ring-1 ring-amber-500/40"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-[12.5px] text-[var(--text-primary)]">
                      Save Full Project (With Results)
                    </span>
                    <input type="radio" readOnly checked={includeResults} className="accent-amber-600" />
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)] leading-relaxed">
                    Bundles Hull CAD, all 4 Studio settings, Tow-Tank CFD results &amp; 3D wave/wake surfaces, synthesized 3D Propulsor rotor + HTML/PDF dossiers, and Parametric Studies.
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setIncludeResults(false)}
                  className={`p-3 rounded-lg border text-left transition-all ${
                    !includeResults
                      ? "border-sky-500 bg-sky-500/10 ring-1 ring-sky-500/40"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-[12.5px] text-[var(--text-primary)]">
                      Save Setup Only (Without Results)
                    </span>
                    <input type="radio" readOnly checked={!includeResults} className="accent-sky-600" />
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)] leading-relaxed">
                    Saves lightweight Hull CAD, waterline/hydrostatics, BOIs, mesh &amp; solver parameters, and Propulsor inputs—excluding all CFD and blade outputs for clean sharing or fresh re-runs.
                  </p>
                </button>
              </div>

              {/* Format & Raw H5 Options */}
              <div className="p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-2.5">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <span className="text-[11.5px] font-semibold text-[var(--text-primary)]">Project File Format:</span>
                  <div className="flex items-center gap-2 text-[11.5px]">
                    <button
                      type="button"
                      onClick={() => setSaveFormat("amsproj")}
                      className={`px-2.5 py-1 rounded border font-semibold ${
                        saveFormat === "amsproj"
                          ? "bg-adriti-navy text-white border-adriti-navy"
                          : "bg-[var(--bg-panel)] border-[var(--border-subtle)] text-[var(--text-secondary)]"
                      }`}
                    >
                      Portable Archive (.amsproj) — Recommended
                    </button>
                    <button
                      type="button"
                      onClick={() => setSaveFormat("yaml")}
                      className={`px-2.5 py-1 rounded border font-semibold ${
                        saveFormat === "yaml"
                          ? "bg-adriti-navy text-white border-adriti-navy"
                          : "bg-[var(--bg-panel)] border-[var(--border-subtle)] text-[var(--text-secondary)]"
                      }`}
                    >
                      YAML Config (.yaml)
                    </button>
                  </div>
                </div>

                {includeResults && saveFormat === "amsproj" && (
                  <label className="flex items-center gap-2 text-[11px] text-[var(--text-secondary)] cursor-pointer pt-1 border-t border-[var(--border-subtle)]">
                    <input
                      type="checkbox"
                      checked={includeFluentH5}
                      onChange={(e) => setIncludeFluentH5(e.target.checked)}
                      className="accent-amber-600"
                    />
                    <span>
                      Also bundle heavy raw Fluent <code className="font-mono">.msh.h5 / .cas.h5 / .dat.h5</code> volume files (post-processed 3D surfaces, curves &amp; HTML/PDF reports are always included)
                    </span>
                  </label>
                )}
              </div>

              {/* Action Buttons */}
              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold"
                >
                  Cancel
                </button>
                {currentTarget && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      onExecuteSave({
                        include_results: includeResults,
                        format: saveFormat,
                        include_raw_fluent_h5: includeFluentH5,
                        overwrite_current: true,
                      })
                    }
                    className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold disabled:opacity-50"
                  >
                    Overwrite Current ({currentTarget.split(/[/\\]/).pop()})
                  </button>
                )}
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    onExecuteSave({
                      include_results: includeResults,
                      format: saveFormat,
                      include_raw_fluent_h5: includeFluentH5,
                      overwrite_current: false,
                    })
                  }
                  className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[12px] shadow-sm disabled:opacity-50"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>{busy ? "Saving Project…" : "Choose File & Save Project…"}</span>
                </button>
              </div>
            </>
          ) : (
            <>
              {/* Load Mode: Selected Project Inspector Card */}
              <div className="p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      Selected Project File
                    </div>
                    {inspected ? (
                      <div className="font-bold text-[13.5px] text-[var(--text-primary)] mt-0.5 flex items-center gap-2 flex-wrap">
                        <span>{inspected.filename}</span>
                        <span className="px-1.5 py-0.5 rounded bg-adriti-navy text-white font-mono text-[10px] uppercase">
                          .{inspected.format}
                        </span>
                        <span className="text-[11px] font-mono text-[var(--text-muted)]">
                          {(inspected.file_size_bytes / 1024).toFixed(1)} KB
                        </span>
                      </div>
                    ) : (
                      <div className="text-[12px] text-[var(--text-muted)] mt-0.5">
                        Choose a saved <code className="font-mono">.amsproj</code> archive or <code className="font-mono">.yaml</code> project to inspect its contents.
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onPickLoadFile()}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] font-semibold text-[11.5px] shrink-0"
                  >
                    <FolderOpen className="w-3.5 h-3.5 text-emerald-500" />
                    <span>Browse Project…</span>
                  </button>
                </div>

                <div className="flex items-center gap-1.5 pt-1">
                  <input
                    type="text"
                    placeholder="Paste the path to a saved project and press Enter…"
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        const v = (e.currentTarget.value || "").trim();
                        if (v) onPickLoadFile(v);
                      }
                    }}
                    className="flex-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1 text-[11px] font-mono outline-none"
                  />
                </div>

                {inspected && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1.5 border-t border-[var(--border-subtle)] text-[11px]">
                    <div>
                      <span className="text-[var(--text-muted)] block">Hull Geometry</span>
                      <span className="font-bold truncate block">{inspected.hull_name || (inspected.has_hull_cad ? "Bundled" : "External")}</span>
                    </div>
                    <div>
                      <span className="text-[var(--text-muted)] block">Tow-Tank CFD</span>
                      <span className={`font-bold ${inspected.has_cfd_results ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}`}>
                        {inspected.has_cfd_results ? "Saved in Project" : "Not Included"}
                      </span>
                    </div>
                    <div>
                      <span className="text-[var(--text-muted)] block">3D Propulsor</span>
                      <span className={`font-bold ${inspected.has_blade_results ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}`}>
                        {inspected.has_blade_results
                          ? `Saved (Z=${inspected.summary?.blade_Z ?? "?"}, D=${inspected.summary?.blade_D_m ?? "?"}m)`
                          : "Setup Only"}
                      </span>
                    </div>
                    <div>
                      <span className="text-[var(--text-muted)] block">Parametric Studies</span>
                      <span className="font-bold">{inspected.has_studies ? "Included" : "None"}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Load Mode Choice: With Results vs Without Results */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => setIncludeResults(true)}
                  className={`p-3 rounded-lg border text-left transition-all ${
                    includeResults
                      ? "border-emerald-500 bg-emerald-500/10 ring-1 ring-emerald-500/40"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-[12.5px] text-[var(--text-primary)]">
                      Load Project With Results
                    </span>
                    <input type="radio" readOnly checked={includeResults} className="accent-emerald-600" />
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)] leading-relaxed">
                    Restores Hull CAD, all Studio parameters, and all saved Tow-Tank CFD 3D/2D fields, synthesized 3D Propulsor rotor/Pareto/URN/Campbell plots, and Studies.
                  </p>
                  {inspected && !inspected.has_any_results && (
                    <div className="mt-1.5 text-[10.5px] font-semibold text-amber-600 dark:text-amber-400">
                      Note: This file was saved without simulation results (setup will be loaded).
                    </div>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => setIncludeResults(false)}
                  className={`p-3 rounded-lg border text-left transition-all ${
                    !includeResults
                      ? "border-sky-500 bg-sky-500/10 ring-1 ring-sky-500/40"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-[12.5px] text-[var(--text-primary)]">
                      Load Setup Only (Without Results)
                    </span>
                    <input type="radio" readOnly checked={!includeResults} className="accent-sky-600" />
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)] leading-relaxed">
                    Loads Hull CAD, waterline/hydrostatics, BOIs, mesh/solver setup, and Propulsor inputs into a clean result-free workspace—leaving saved run files untouched.
                  </p>
                </button>
              </div>

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={busy || !inspected}
                  onClick={() => inspected && onExecuteLoad({ path: inspected.path, include_results: includeResults })}
                  className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-[12px] shadow-sm disabled:opacity-50"
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  <span>
                    {busy
                      ? "Loading Project…"
                      : includeResults
                      ? "Load Project With Results"
                      : "Load Setup Only (No Results)"}
                  </span>
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

const AUTOPILOT_STAGES: Array<{ stage: number; id: string; label: string; desc: string }> = [
  {
    stage: 1,
    id: "cad_normalize",
    label: "1 · CAD Normalization & Operating Envelope",
    desc: "Auto-detects units, bow/up axes, transverse symmetry, vessel topology, design draft T & service speed V_S.",
  },
  {
    stage: 2,
    id: "hydro_resistance",
    label: "2 · Regime-Adaptive Resistance & Appendages",
    desc: "Evaluates displacement, multihull, planing, bluff-barge, submerged or static-bollard resistance & wake.",
  },
  {
    stage: 3,
    id: "architecture_tournament",
    label: "3 · Multi-Architecture Propulsor Tournament",
    desc: "Ranks 1–4 shafts, FPP vs CPP, Open vs Kort 19A/37/Pumpjet/Waterjet, Z = 3–7, (RPM, D) & ESDs, then synthesizes 3D rotor.",
  },
  {
    stage: 4,
    id: "selfprop_spiral",
    label: "4 · Coupled Self-Propulsion Spiral",
    desc: "Iterates coupled wake/thrust equilibrium; re-synthesizes Stage 3 automatically if (w, t, RPM) shifts or gates tighten.",
  },
  {
    stage: 5,
    id: "dynamics_remediation",
    label: "5 · 6-DOF IMO & Seakeeping Auto-Remediation",
    desc: "Verifies IMO MSC.137(76) turning, zig-zag, crash-stop & STANAG/NORDFORSK seakeeping; auto-sizes rudder, slew & stabilizers.",
  },
  {
    stage: 6,
    id: "unified_dossier",
    label: "6 · Master Ship–propulsor report",
    desc: "Compiles synchronized HTML & PDF engineering sign-off dossier with zero stale stage provenance.",
  },
];

export const AutoPilotClosedLoopModal: React.FC<{
  open: boolean;
  busy: boolean;
  state: StudioState | null;
  progress: AutoPilotLiveProgress | null;
  result: AutoSynthesizeResponse | null;
  errorMessage: string | null;
  onClose: () => void;
  onRunAutoPilot: (opts: AutoSynthesizeRequest) => Promise<void>;
  onOpenHullAndRun?: (opts: AutoSynthesizeRequest) => Promise<void>;
  onNavigateStudio: (studio: StudioId) => void;
  onOpenPath?: (path: string) => void;
  onApplyUpgrade?: (patch?: Record<string, any>) => Promise<void>;
}> = ({
  open,
  busy,
  state,
  progress,
  result,
  errorMessage,
  onClose,
  onRunAutoPilot,
  onOpenHullAndRun,
  onNavigateStudio,
  onOpenPath,
  onApplyUpgrade,
}) => {
  const [runCfdSignoff, setRunCfdSignoff] = useState(false);
  const [useGpu, setUseGpu] = useState(Boolean(state?.hardware?.gpu?.available));
  const [lockDraft, setLockDraft] = useState(false);
  const [lockSpeed, setLockSpeed] = useState(false);
  const [lockScale, setLockScale] = useState(false);
  const [lockArrangement, setLockArrangement] = useState(false);
  const [lockDiameter, setLockDiameter] = useState(false);

  if (!open) return null;

  const optsPayload: AutoSynthesizeRequest = {
    run_cfd_signoff: runCfdSignoff,
    use_gpu: useGpu,
    lock_draft: lockDraft,
    lock_speed: lockSpeed,
    lock_scale_regime: lockScale,
    lock_arrangement: lockArrangement,
    lock_diameter: lockDiameter,
    max_spiral_passes: 3,
    auto_remediate_dynamics: true,
    build_unified_dossier: true,
  };

  const stageLogMap = new Map<number, AutoSynthesizeStageStep>();
  (result?.stage_log || []).forEach((item, idx) => {
    if (typeof item === "string") {
      stageLogMap.set(idx + 1, { stage: idx + 1, summary: item, status: "pass" });
    } else if (item && typeof item === "object") {
      const stNum = Number(item.stage || idx + 1);
      stageLogMap.set(stNum, item);
    }
  });

  const tournament = result?.architecture_tournament || state?.blade?.architecture_tournament || null;
  const upgrade = result?.recommended_system_upgrade || state?.blade?.recommended_system_upgrade || null;
  const dossierHtml = result?.unified_dossier?.html || state?.reports_hub?.unified?.html || null;
  const dossierPdf = result?.unified_dossier?.pdf || state?.reports_hub?.unified?.pdf || null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Closed-loop auto-pilot"
      className="fixed inset-0 z-[85] bg-slate-950/65 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={() => {
        if (!busy) onClose();
      }}
    >
      <div
        data-help-id="ws_autopilot_closed_loop"
        data-help-label="Closed-Loop Stage 1 → 6 Autonomous Propulsion Designer"
        onPointerDown={(e) =>
          syncHelpEvent(e, "ws_autopilot_closed_loop", "Closed-Loop Stage 1 → 6 Autonomous Propulsion Designer")
        }
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-3xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
      >
        <div className="px-4 py-3 bg-adriti-navy text-white border-b border-slate-800 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-emerald-400 text-slate-950 flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4 stroke-[2.5]" />
            </div>
            <div>
              <div className="text-[13.5px] font-bold tracking-tight">
                Auto-Design Optimal Ship &amp; Propulsion System (Closed-Loop Stage 1 → 6)
              </div>
              <div className="text-[11px] text-sky-200/90">
                Active Hull: <strong className="font-mono">{state?.project?.hull_name || state?.project?.name || "None"}</strong> · Autonomous multi-architecture tournament, self-propulsion spiral &amp; 6-DOF gate certification
              </div>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close Auto-Pilot modal"
            disabled={busy}
            onClick={onClose}
            className="p-1 rounded hover:bg-white/10 disabled:opacity-40"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 overflow-y-auto space-y-3.5 text-[12px]">
          {errorMessage && (
            <div className="px-3 py-2 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-700 dark:text-rose-300 text-[11.5px] font-mono">
              {errorMessage}
            </div>
          )}

          {/* Live Progress Bar */}
          {busy && (
            <div className="p-3 rounded-lg bg-sky-500/10 border border-sky-500/35 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-sky-800 dark:text-sky-300 flex items-center gap-1.5">
                  <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                  <span>
                    {progress?.title || "Executing Closed-Loop Stage 1 → 6 Synthesis…"}
                    {progress?.pass_num ? ` (Spiral Pass ${progress.pass_num})` : ""}
                  </span>
                </span>
                <span className="font-mono text-[11px] font-bold text-sky-700 dark:text-sky-300">
                  {Math.max(5, Math.min(100, Math.round(progress?.pct ?? 15)))}%
                </span>
              </div>
              {progress?.detail && (
                <div className="text-[11px] text-[var(--text-secondary)] font-mono">{progress.detail}</div>
              )}
              <div className="h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-emerald-500 transition-all duration-300"
                  style={{ width: `${Math.max(6, Math.min(100, progress?.pct ?? 18))}%` }}
                />
              </div>
            </div>
          )}

          {/* Post-Run Verdict Banner */}
          {!busy && result && (
            <div
              className={`p-3 rounded-lg border flex flex-wrap items-center justify-between gap-2 ${
                result.overall_verdict === "UPGRADE_RECOMMENDED" || result.converged === false
                  ? "bg-amber-500/12 border-amber-500/40"
                  : "bg-emerald-500/12 border-emerald-500/40"
              }`}
            >
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5 font-bold text-[12.5px]">
                  {result.overall_verdict === "UPGRADE_RECOMMENDED" || result.converged === false ? (
                    <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0" />
                  )}
                  <span>
                    {result.overall_verdict === "UPGRADE_RECOMMENDED"
                      ? "Completed with Minimum System Upgrade Advisory (User Constraint Lock Active)"
                      : "Workflow complete · check each stage"}
                  </span>
                  {typeof result.elapsed_s === "number" && (
                    <span className="font-mono text-[10.5px] text-[var(--text-muted)]">
                      · {fmtNum(result.elapsed_s, 1)} s · {result.spiral_passes || 1} spiral pass(es)
                    </span>
                  )}
                </div>
                {tournament?.winner_label || tournament?.selection_rationale ? (
                  <div className="text-[11px] text-[var(--text-secondary)]">
                    Selected Architecture:{" "}
                    <strong className="text-[var(--text-primary)]">
                      {tournament.winner_label ||
                        tournament.candidates?.find((c) => c.is_winner)?.label ||
                        "Selected design"}
                    </strong>
                    {tournament.selection_rationale ? ` — ${tournament.selection_rationale}` : ""}
                  </div>
                ) : result.summary ? (
                  <div className="text-[11px] text-[var(--text-secondary)]">{result.summary}</div>
                ) : null}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {upgrade && (upgrade.available || upgrade.needed) && onApplyUpgrade && (
                  <button
                    type="button"
                    onClick={() => onApplyUpgrade(upgrade.apply_patch)}
                    className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px]"
                  >
                    Apply Minimum Upgrade
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    onNavigateStudio("propulsor");
                    onClose();
                  }}
                  className="px-2.5 py-1 rounded-md bg-adriti-navy text-white dark:bg-sky-600 font-bold text-[11px]"
                >
                  Stage 3 Matrix
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onNavigateStudio("dynamics");
                    onClose();
                  }}
                  className="px-2.5 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold text-[11px]"
                >
                  Stage 5 Dynamics
                </button>
                {(dossierHtml || dossierPdf) && onOpenPath && (
                  <button
                    type="button"
                    onClick={() => onOpenPath((dossierHtml || dossierPdf)!)}
                    className="px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[11px] flex items-center gap-1"
                  >
                    <FileText className="w-3 h-3" /> Open Dossier <ExternalLink className="w-2.5 h-2.5" />
                  </button>
                )}
              </div>
            </div>
          )}

          {/* 6-Stage Closed-Loop Pipeline Checklist */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
            {AUTOPILOT_STAGES.map((st) => {
              const logItem = stageLogMap.get(st.stage);
              const isCurrent = busy && progress?.stage === st.stage;
              const isDone =
                (busy && (progress?.stage || 0) > st.stage) || (!busy && Boolean(logItem || result?.ok));
              const status = logItem?.status || (isDone ? "pass" : "pending");
              return (
                <div
                  key={st.id}
                  className={`p-2.5 rounded-lg border transition-colors ${
                    isCurrent
                      ? "border-sky-500 bg-sky-500/10 ring-1 ring-sky-500/30"
                      : status === "warn"
                      ? "border-amber-500/45 bg-amber-500/8"
                      : status === "remediated"
                      ? "border-emerald-500/45 bg-emerald-500/8"
                      : isDone
                      ? "border-emerald-500/35 bg-emerald-500/5"
                      : "border-[var(--border-subtle)] bg-[var(--bg-card)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-bold text-[11.5px] text-[var(--text-primary)]">{st.label}</span>
                    {isCurrent ? (
                      <span className="px-1.5 py-0.5 rounded bg-sky-500 text-white font-mono text-[9.5px] font-bold">
                        RUNNING
                      </span>
                    ) : isDone ? (
                      <span
                        className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold uppercase ${
                          status === "warn"
                            ? "bg-amber-500/20 text-amber-700 dark:text-amber-300"
                            : status === "remediated"
                            ? "bg-emerald-600 text-white"
                            : "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300"
                        }`}
                      >
                        {status === "remediated" ? "AUTO-REMEDIATED" : status.toUpperCase()}
                      </span>
                    ) : (
                      <span className="px-1.5 py-0.5 rounded bg-[var(--bg-hover)] text-[var(--text-muted)] font-mono text-[9.5px]">
                        QUEUED
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[10.5px] text-[var(--text-secondary)] leading-snug">
                    {logItem?.summary || logItem?.detail || st.desc}
                  </p>
                </div>
              );
            })}
          </div>

          {/* Optional Parameter Locks & High-Fidelity CFD Toggle */}
          <div className="p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                Optional User Locks (Leave Unchecked for Full Autonomous Global Optimization)
              </span>
              <label className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-sky-700 dark:text-sky-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={runCfdSignoff}
                  disabled={busy}
                  onChange={(e) => setRunCfdSignoff(e.target.checked)}
                  className="accent-sky-600"
                />
                <span>Include 3D Free-Surface RANS CFD Sign-Off</span>
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px]">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={lockDraft} disabled={busy} onChange={(e) => setLockDraft(e.target.checked)} />
                <span>Lock Draft T ({fmtNum(state?.hydro?.draft, 3)} m)</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={lockSpeed} disabled={busy} onChange={(e) => setLockSpeed(e.target.checked)} />
                <span>Lock Speed V_S ({fmtNum(state?.hydro?.speed_kn, 2)} kn)</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={lockScale} disabled={busy} onChange={(e) => setLockScale(e.target.checked)} />
                <span>Lock Scale ({state?.commercial?.scale_regime?.mode === "full_scale" ? "1:1 Ship" : `1:${state?.commercial?.scale_regime?.design_scale_ratio || 25}`})</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={lockArrangement}
                  disabled={busy}
                  onChange={(e) => setLockArrangement(e.target.checked)}
                />
                <span>Lock Shaft Count</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={lockDiameter}
                  disabled={busy}
                  onChange={(e) => setLockDiameter(e.target.checked)}
                />
                <span>Lock Rotor Diameter D</span>
              </label>
              {runCfdSignoff && (
                <label className="inline-flex items-center gap-1.5 text-amber-700 dark:text-amber-300 font-semibold cursor-pointer">
                  <input type="checkbox" checked={useGpu} disabled={busy} onChange={(e) => setUseGpu(e.target.checked)} />
                  <span>Accelerate RANS on Native GPU</span>
                </label>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            {onOpenHullAndRun ? (
              <button
                type="button"
                disabled={busy}
                onClick={() => onOpenHullAndRun(optsPayload)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11.5px] font-semibold disabled:opacity-50"
              >
                <FolderOpen className="w-3.5 h-3.5 text-amber-500" />
                <span>Open New Hull CAD &amp; Auto-Design…</span>
              </button>
            ) : (
              <div />
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={onClose}
                className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold disabled:opacity-50"
              >
                Close
              </button>
              <button
                type="button"
                disabled={busy || !state?.project?.hull_loaded}
                onClick={() => onRunAutoPilot(optsPayload)}
                className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-[12px] shadow-sm disabled:opacity-50"
              >
                {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                <span>{busy ? "Running Stage 1 → 6…" : "Run Closed-Loop Auto-Pilot"}</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const UnsavedChangesModal: React.FC<{
  open: boolean;
  projectName: string;
  actionLabel: string;
  pendingCount?: number;
  busy?: boolean;
  errorMessage?: string | null;
  onSaveAndContinue: () => Promise<void> | void;
  onDiscardAndContinue: () => Promise<void> | void;
  onCancel: () => void;
}> = ({
  open,
  projectName,
  actionLabel,
  pendingCount = 0,
  busy = false,
  errorMessage = null,
  onSaveAndContinue,
  onDiscardAndContinue,
  onCancel,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        e.preventDefault();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, busy, onCancel]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="unsaved-modal-title"
      className="fixed inset-0 z-[88] bg-slate-950/70 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={() => {
        if (!busy) onCancel();
      }}
    >
      <div
        className="w-full max-w-md rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-2xl overflow-hidden text-[var(--text-primary)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between bg-amber-500/15">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-5 h-5 text-amber-600 dark:text-amber-400 shrink-0" />
            <div>
              <div id="unsaved-modal-title" className="text-[13.5px] font-bold">
                Unsaved changes in {projectName || "Untitled project"}
              </div>
              <div className="text-[11px] text-[var(--text-secondary)]">
                Before {actionLabel || "switching projects"}, choose what to do with your current edits.
              </div>
            </div>
          </div>
          <button
            type="button"
            aria-label="Cancel and keep current project"
            disabled={busy}
            onClick={onCancel}
            className="p-1 rounded hover:bg-[var(--bg-hover)] disabled:opacity-40"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 text-[12px]">
          <p className="text-[var(--text-secondary)] leading-relaxed">
            Your workspace has unsaved project changes
            {pendingCount > 0 ? ` (${pendingCount} unapplied edit${pendingCount === 1 ? "" : "s"})` : ""}.
            Discarding will permanently clear uncommitted modifications from the current session.
          </p>

          {errorMessage && (
            <div role="alert" className="px-3 py-2 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-700 dark:text-rose-300 text-[11.5px] font-mono">
              {errorMessage}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            <button
              type="button"
              disabled={busy}
              onClick={onCancel}
              className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void onDiscardAndContinue()}
              className="px-3 py-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 text-[12px] font-semibold disabled:opacity-50"
            >
              Discard Changes
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void onSaveAndContinue()}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[12px] shadow-sm disabled:opacity-50"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              <span>{busy ? "Saving…" : "Save & Continue"}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
