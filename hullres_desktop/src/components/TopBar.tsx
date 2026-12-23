import React, { useState } from "react";
import {
  Anchor,
  Archive,
  ChevronDown,
  Command,
  Compass,
  Cpu,
  Eraser,
  FileCode2,
  FolderOpen,
  HelpCircle,
  Layers,
  LayoutGrid,
  Maximize2,
  Moon,
  Play,
  Plus,
  Save,
  SlidersHorizontal,
  Sparkles,
  SplitSquareHorizontal,
  Square,
  Sun,
} from "lucide-react";
import { ProjectMenuAction, StudioId, StudioState, UiComplexityTier, WorkspaceLayoutMode } from "../types";
import { validationWorkspace } from "../features.json";
import { projectExamples } from "../navigation";
import { syncHelpEvent, syncHelpPanel } from "./ui/Primitives";

const STUDIOS: Array<{ id: StudioId; num: string; label: string; fullLabel: string; shortcut: string; helpId: string }> = [
  { id: "hull", num: "1", label: "Geometry", fullLabel: "1 · Geometry Setup, Naval Appendages & Intact Stability", shortcut: "Ctrl+1", helpId: "s1_hull_cad" },
  { id: "cfd", num: "2", label: "Resistance", fullLabel: "2 · Towed Resistance, Squat, Form Factor & 3D Wake", shortcut: "Ctrl+2", helpId: "s2_speed_motion_waves" },
  { id: "propulsor", num: "3", label: "Propulsor", fullLabel: "3 · Wake-Adapted Propulsor, CPP, Rudder & URN", shortcut: "Ctrl+3", helpId: "s3_operating_point" },
  { id: "selfprop", num: "4", label: "Self-Prop", fullLabel: "4 · Coupled Self-Propulsion, 2-Pass Spiral & Sign-Off", shortcut: "Ctrl+4", helpId: "s4_coupled_selfprop_spiral" },
  { id: "dynamics", num: "5", label: "Dynamics", fullLabel: "5 · 6-DOF Twin-MMG Maneuvering & STANAG / SHOL Seakeeping", shortcut: "Ctrl+5", helpId: "s5_stanag_shol_twin_mmg" },
  { id: "reports", num: "6", label: "Dossiers", fullLabel: "6 · Master Dossiers, Parametric Studies & Run Ledger", shortcut: "Ctrl+6", helpId: "s5_reports_hub" },
];

export const TopBar: React.FC<{
  state: StudioState | null;
  activeStudio: StudioId;
  onSelectStudio: (id: StudioId) => void;
  layoutMode: WorkspaceLayoutMode;
  onChangeLayout: (m: WorkspaceLayoutMode) => void;
  uiTier: UiComplexityTier;
  onChangeUiTier: (tier: UiComplexityTier) => void;
  onChangeScaleMode?: (mode: "model" | "full_scale") => void;
  onOpenYamlModal: () => void;
  darkMode: boolean;
  onToggleDark: () => void;
  helpOpen?: boolean;
  onToggleHelp?: () => void;
  onOpenCommandPalette: () => void;
  onOpenDoctor: () => void;
  onProjectAction: (act: ProjectMenuAction, recentPath?: string) => void;
  onLoadBenchmark?: (path: string, includeResults?: boolean) => void;
  onOpenExternalPath?: (path: string) => void;
  onApplyTemplate: (id: string) => void;
  autoPilotBusy?: boolean;
  onOpenAutoPilot?: () => void;
  onPrimaryAction: () => void;
  onStopJob: () => void;
}> = ({
  state,
  activeStudio,
  onSelectStudio,
  layoutMode,
  onChangeLayout,
  uiTier,
  onChangeUiTier,
  onChangeScaleMode,
  onOpenYamlModal,
  darkMode,
  onToggleDark,
  helpOpen = false,
  onToggleHelp,
  onOpenCommandPalette,
  onOpenDoctor,
  onProjectAction,
  onLoadBenchmark,
  onOpenExternalPath,
  onApplyTemplate,
  autoPilotBusy = false,
  onOpenAutoPilot,
  onPrimaryAction,
  onStopJob,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);

  const prj = state?.project;
  const examples = projectExamples(prj);
  const reports = validationWorkspace ? prj?.validation_reports : undefined;
  const recent = (prj?.recent_projects ?? []).filter(
    (path) => validationWorkspace || !/(?:^|[\\/])benchmarks[\\/][^\\/]+\.amsproj$/i.test(path)
  );
  const hw = state?.hardware;
  const activeJob = state?.jobs?.active;

  const ctaLabel =
    activeStudio === "hull"
      ? "Verify Hull"
      : activeStudio === "cfd"
      ? "Run Resistance"
      : activeStudio === "propulsor"
      ? "Design Propeller"
      : activeStudio === "selfprop"
      ? "Run Powering"
      : activeStudio === "dynamics"
      ? "Run Sea Trials"
      : activeStudio === "studies"
      ? "Build Study Dossier"
      : "Build Dossier";

  return (
    <header
      data-help-id="ws_overview"
      data-help-label="TopBar · Adriti Maritime Studio"
      className="h-12 px-2 min-[1800px]:px-2.5 bg-[var(--bg-topbar)] text-white flex items-center justify-between gap-1.5 min-[1800px]:gap-2 border-b border-slate-800/70 shrink-0 z-30 overflow-x-clip"
    >
      {/* Left: Brand + Project Menu + Active Hull Chip */}
      <div className="flex items-center gap-1.5 min-[1800px]:gap-2 shrink-0 min-w-0">
        <div className="flex items-center gap-1.5 pr-1.5 min-[1800px]:pr-2 border-r border-white/15 shrink-0">
          <div className="w-7 h-7 rounded-md bg-amber-500 flex items-center justify-center shadow-inner shrink-0">
            <Anchor className="w-4 h-4 text-slate-950 stroke-[2.5]" />
          </div>
          <div className="leading-tight hidden min-[1440px]:block whitespace-nowrap">
            <div className="text-[11.5px] min-[1800px]:text-[12px] font-bold tracking-tight">ADRITI MARITIME STUDIO</div>
            <div className="text-[9px] min-[1800px]:text-[9.5px] text-sky-200/85 uppercase tracking-wider">Maritime CAE · v0.46.0</div>
          </div>
        </div>

        {/* Project Dropdown */}
        <div className="relative shrink-0">
          <button
            type="button"
            data-help-id="ws_topbar_projects"
            data-help-label="Projects & demonstrations"
            onClick={() => {
              setMenuOpen((v) => !v);
              syncHelpPanel("ws_topbar_projects", "Projects & demonstrations");
            }}
            className="flex items-center gap-1 px-2 py-1 rounded-md bg-white/10 hover:bg-white/15 text-[11.5px] min-[1800px]:text-[12px] font-medium transition-colors whitespace-nowrap"
          >
            <span className="truncate max-w-[96px] min-[1800px]:max-w-[140px]">{prj?.name || "wigley_demo"}</span>
            {prj?.dirty && (
              <span className="px-1 py-0 rounded bg-amber-400 text-slate-950 text-[9.5px] font-bold" title="Unsaved changes">
                * Unsaved
              </span>
            )}
            <ChevronDown className="w-3.5 h-3.5 opacity-80 shrink-0" />
          </button>

          {menuOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setMenuOpen(false)} />
              <div className="absolute left-0 mt-1.5 w-80 max-h-[82vh] overflow-y-auto rounded-lg bg-[var(--bg-panel)] text-[var(--text-primary)] border border-[var(--border-subtle)] shadow-xl py-1.5 z-50 text-[12px]">
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("open_hull");
                  }}
                  className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left font-medium"
                >
                  <Layers className="w-3.5 h-3.5 text-amber-500" /> Open Hull CAD / Mesh…
                </button>
                {onOpenAutoPilot && (
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onOpenAutoPilot();
                    }}
                    className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 text-left font-bold"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-emerald-500" /> Auto-Design Optimal Propulsion System (Stage 1 → 6)…
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("demo");
                  }}
                  className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left"
                >
                  <Sparkles className="w-3.5 h-3.5 text-sky-500" /> Load Bundled Wigley Hull
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("demo_transom");
                  }}
                  className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left"
                >
                  <Sparkles className="w-3.5 h-3.5 text-emerald-500" /> Load Transom Ship Hull
                </button>

                {(examples.length > 0 || reports?.html || reports?.pdf) && (
                  <>
                    <div className="my-1 border-t border-[var(--border-subtle)]" />
                    <div className="px-3 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-700 dark:text-emerald-400 flex items-center gap-1">
                      <Compass className="w-3 h-3" /> {validationWorkspace ? "Demos & benchmarks" : "Offline demonstrations"}
                    </div>
                    {examples.map((bm) => {
                      const isNavalShowcase = /naval|dtmb5415|00_naval/i.test(`${bm.id} ${bm.path} ${bm.name}`);
                      return (
                        <div
                          key={bm.id}
                          data-help-id={isNavalShowcase ? "ws_naval_dtmb5415" : undefined}
                          className={`mx-1.5 my-0.5 px-2 py-1 flex items-center justify-between gap-1.5 rounded transition-colors ${
                            isNavalShowcase
                              ? "bg-emerald-500/12 hover:bg-emerald-500/20 border border-emerald-500/40"
                              : "hover:bg-[var(--bg-hover)]"
                          }`}
                        >
                          <button
                            type="button"
                            title={`${bm.subtitle} — Click to load full pre-computed results`}
                            onClick={() => {
                              setMenuOpen(false);
                              if (isNavalShowcase) {
                                syncHelpPanel("ws_naval_dtmb5415", "Naval Showcase · DTMB 5415 Surface Combatant");
                              }
                              onLoadBenchmark?.(bm.path, true);
                            }}
                            className="flex-1 text-left min-w-0"
                          >
                            <div className="flex items-center gap-1">
                              {isNavalShowcase && (
                                <span className="px-1 py-0 rounded bg-emerald-600 text-white font-mono text-[9px] font-bold shrink-0">
                                  NAVAL CPP
                                </span>
                              )}
                              <span className="font-semibold text-[11.5px] truncate">{bm.name}</span>
                            </div>
                            <div className="text-[10px] text-[var(--text-muted)] truncate">{bm.subtitle}</div>
                          </button>
                          <button
                            type="button"
                            title="Load setup only (without pre-computed results)"
                            onClick={() => {
                              setMenuOpen(false);
                              onLoadBenchmark?.(bm.path, false);
                            }}
                            className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] text-[9.5px] font-mono hover:bg-[var(--bg-card)] shrink-0"
                          >
                            Setup
                          </button>
                        </div>
                      );
                    })}
                    {validationWorkspace && (reports?.html || reports?.pdf) && (
                      <div className="px-3 py-1 flex items-center gap-1.5">
                        {reports?.html && (
                          <button
                            type="button"
                            onClick={() => {
                              setMenuOpen(false);
                              onOpenExternalPath?.(reports.html!);
                            }}
                            className="flex-1 py-1 px-2 rounded bg-emerald-600/15 hover:bg-emerald-600/25 text-emerald-800 dark:text-emerald-300 font-semibold text-[10.5px] text-center"
                          >
                            CFD vs. EFD HTML
                          </button>
                        )}
                        {reports?.pdf && (
                          <button
                            type="button"
                            onClick={() => {
                              setMenuOpen(false);
                              onOpenExternalPath?.(reports.pdf!);
                            }}
                            className="flex-1 py-1 px-2 rounded bg-adriti-navy/15 hover:bg-adriti-navy/25 dark:bg-sky-500/20 text-adriti-navy dark:text-sky-300 font-semibold text-[10.5px] text-center"
                          >
                            Validation PDF
                          </button>
                        )}
                      </div>
                    )}
                  </>
                )}

                <div className="my-1 border-t border-[var(--border-subtle)]" />
                <div className="px-3 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                  Project Workspace &amp; Archives
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("new");
                  }}
                  className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left"
                >
                  <Plus className="w-3.5 h-3.5" /> New Empty Project
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("open_modal");
                  }}
                  className="w-full px-3 py-1.5 flex items-center justify-between hover:bg-[var(--bg-hover)] text-left font-semibold text-emerald-700 dark:text-emerald-400"
                >
                  <span className="flex items-center gap-2">
                    <FolderOpen className="w-3.5 h-3.5" /> Open Saved Project…
                  </span>
                  <span className="text-[10px] font-mono opacity-75">Ctrl+O</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("open_without_results");
                  }}
                  className="w-full px-3 py-1 pl-8 flex items-center gap-1.5 hover:bg-[var(--bg-hover)] text-left text-[11.5px] text-[var(--text-secondary)]"
                >
                  <span>↳ Open Setup Only (Without Results)…</span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("save_modal");
                  }}
                  className="w-full px-3 py-1.5 flex items-center justify-between hover:bg-[var(--bg-hover)] text-left font-semibold text-amber-700 dark:text-amber-400"
                >
                  <span className="flex items-center gap-2">
                    <Archive className="w-3.5 h-3.5" /> Save Project (With / Without Results)…
                  </span>
                  <span className="text-[10px] font-mono opacity-75">Ctrl+S</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("save_with_results");
                  }}
                  className="w-full px-3 py-1 pl-8 flex items-center gap-1.5 hover:bg-[var(--bg-hover)] text-left text-[11.5px] text-[var(--text-secondary)]"
                >
                  <Save className="w-3 h-3 opacity-75" /> Quick Save Archive With Results…
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onProjectAction("save_without_results");
                  }}
                  className="w-full px-3 py-1 pl-8 flex items-center gap-1.5 hover:bg-[var(--bg-hover)] text-left text-[11.5px] text-[var(--text-secondary)]"
                >
                  <Save className="w-3 h-3 opacity-75" /> Quick Save Setup Only (No Results)…
                </button>

                {prj?.has_any_results && (
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onProjectAction("clear_results");
                    }}
                    className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left text-rose-600 dark:text-rose-400"
                  >
                    <Eraser className="w-3.5 h-3.5" /> Clear Loaded Results (Keep Setup)
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenYamlModal();
                  }}
                  className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left font-medium text-sky-600 dark:text-sky-400"
                >
                  <FileCode2 className="w-3.5 h-3.5" /> Edit Raw config.yaml Live…
                </button>

                {recent.length > 0 && (
                  <>
                    <div className="my-1 border-t border-[var(--border-subtle)]" />
                    <div className="px-3 py-0.5 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      <span>Recent Saved Projects</span>
                      <button
                        type="button"
                        onClick={() => {
                          setMenuOpen(false);
                          onProjectAction("clear_recent");
                        }}
                        className="text-[9.5px] font-semibold text-sky-600 dark:text-sky-400 hover:underline normal-case"
                      >
                        Clear
                      </button>
                    </div>
                    {recent.slice(0, 5).map((rp) => {
                      const parts = rp.split(/[/\\]/).filter(Boolean);
                      const base = parts[parts.length - 1] || rp;
                      const parent = parts.length >= 2 ? parts[parts.length - 2] : "";
                      return (
                        <button
                          key={rp}
                          type="button"
                          title={rp}
                          onClick={() => {
                            setMenuOpen(false);
                            onProjectAction("open_modal", rp);
                          }}
                          className="w-full px-3 py-1 hover:bg-[var(--bg-hover)] text-left flex items-center justify-between gap-2 font-mono text-[11px]"
                        >
                          <span className="truncate font-semibold">{base}</span>
                          {parent && <span className="text-[9.5px] text-[var(--text-muted)] truncate max-w-[90px]">{parent}</span>}
                        </button>
                      );
                    })}
                  </>
                )}

                {prj?.templates && prj.templates.length > 0 && (
                  <>
                    <div className="my-1 border-t border-[var(--border-subtle)]" />
                    <div className="px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      Vessel Presets
                    </div>
                    {prj.templates.slice(0, 8).map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => {
                          setMenuOpen(false);
                          onApplyTemplate(tpl.id);
                        }}
                        className="w-full px-3 py-1.5 hover:bg-[var(--bg-hover)] text-left truncate"
                      >
                        {tpl.name}
                      </button>
                    ))}
                  </>
                )}
              </div>
            </>
          )}
        </div>

        {prj?.hull_loaded && (
          <span
            title={prj.hull_path || ""}
            className="hidden min-[1880px]:inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/30 text-emerald-200 text-[11px] font-mono shrink-0"
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            {prj.hull_name} · {prj.n_faces}f
          </span>
        )}
      </div>

      {/* Center: 6 Causal ITTC / MARIN Naval Stages Segmented Control (Never Clips) */}
      <nav className="flex items-center bg-slate-950/35 p-0.5 rounded-lg border border-white/10 shrink-0">
        {STUDIOS.map((st) => {
          const active = activeStudio === st.id || (st.id === "reports" && activeStudio === "studies");
          return (
            <button
              key={st.id}
              type="button"
              aria-label={st.fullLabel}
              aria-pressed={active}
              data-help-id={st.helpId}
              data-help-label={`${st.num} · ${st.label}`}
              title={`${st.fullLabel} (${st.shortcut})`}
              onClick={() => onSelectStudio(st.id)}
              className={`flex items-center gap-1 px-1.5 min-[1860px]:px-2 py-1 rounded-md text-[11px] min-[1860px]:text-[11.5px] font-semibold whitespace-nowrap transition-all ${
                active
                  ? "bg-white text-adriti-navy shadow-sm"
                  : "text-slate-200/85 hover:text-white hover:bg-white/10"
              }`}
            >
              <span
                className={`inline-flex items-center justify-center w-4 h-4 rounded text-[10px] font-bold shrink-0 ${
                  active ? "bg-adriti-navy text-white" : "bg-white/15 text-white"
                }`}
              >
                {st.num}
              </span>
              <span className="hidden lg:inline">{st.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right: 3-Level Guided/Standard/Expert + Layout + Consolidated Tools Menu + Theme + Help + Single Primary CTA */}
      <div className="flex items-center gap-1.5 shrink-0">
        {/* 3-Tier Progressive Complexity Switcher (Guided · Standard · Expert — inline on >=1280px, also inside Tools menu) */}
        <div
          data-help-id="ws_ui_tiers_wizard"
          data-help-label="TopBar · UI Complexity Tiers (Guided / Standard / Expert)"
          onPointerDown={(e) => syncHelpEvent(e, "ws_ui_tiers_wizard", `TopBar · UI Complexity Tiers (Guided / Standard / Expert)`)}
          className="hidden xl:flex items-center bg-slate-950/40 p-0.5 rounded-md border border-white/15 text-[10.5px] font-bold shrink-0"
          title="Detail Level: Guided (Essential inputs & summary KPIs) · Standard (Naval Architecture) · Expert (Full CFD & NURBS)"
        >
          {(
            [
              { id: "guided", label: "Guided" },
              { id: "standard", label: "Standard" },
              { id: "expert", label: "Expert" },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                syncHelpPanel("ws_ui_tiers_wizard", `TopBar · UI Complexity Tier (${t.label})`);
                onChangeUiTier(t.id);
              }}
              className={`px-2 py-0.5 rounded transition-colors ${
                uiTier === t.id
                  ? t.id === "expert"
                    ? "bg-amber-400 text-slate-950 shadow-xs"
                    : "bg-white text-adriti-navy shadow-xs"
                  : "text-slate-200/80 hover:text-white"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {/* Workspace Pane Switcher */}
        <div
          data-help-id="ws_topbar_projects"
          data-help-label="TopBar · Workspace Layout (3D Focus / Split / Quad 2×2)"
          onPointerDown={(e) => syncHelpEvent(e, "ws_topbar_projects", "TopBar · Workspace Layout (3D Focus / Split / Quad 2×2)")}
          className="flex items-center bg-white/10 rounded-md p-0.5 shrink-0"
          title="Workspace Layout"
        >
          <button
            type="button"
            aria-label="3D Viewport Full Focus layout"
            onClick={() => onChangeLayout("3d_focus")}
            title="3D Viewport Full Focus"
            className={`p-1 rounded ${layoutMode === "3d_focus" ? "bg-white text-adriti-navy" : "text-white/80 hover:text-white"}`}
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            aria-label="Balanced 3D and Results Split layout"
            onClick={() => onChangeLayout("split")}
            title="Balanced 3D + Results Split"
            className={`p-1 rounded ${layoutMode === "split" ? "bg-white text-adriti-navy" : "text-white/80 hover:text-white"}`}
          >
            <SplitSquareHorizontal className="w-3.5 h-3.5" />
          </button>
          {uiTier !== "guided" && (
            <button
              type="button"
              aria-label="Full-Screen Charts Grid layout"
              onClick={() => onChangeLayout("quad_analytics")}
              title="Full-Screen Charts Grid"
              className={`p-1 rounded ${layoutMode === "quad_analytics" ? "bg-white text-adriti-navy" : "text-white/80 hover:text-white"}`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {/* Consolidated Tools & Environment Popover (Scale, Auto-Design 1->6, Command Search, Env Doctor, YAML) */}
        <div className="relative shrink-0">
          <button
            type="button"
            aria-label="Workspace Tools menu"
            aria-expanded={toolsOpen}
            data-testid="topbar-tools-menu-btn"
            onClick={() => setToolsOpen((v) => !v)}
            title="Workspace Tools, Scale Mode, Auto-Design & Workstation Doctor"
            className={`flex items-center gap-1 px-2 py-1 rounded-md border text-[11px] font-semibold transition-colors whitespace-nowrap ${
              toolsOpen || autoPilotBusy
                ? "bg-white/20 text-white border-white/30"
                : "bg-white/10 hover:bg-white/15 text-slate-100 border-white/15"
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-sky-300 shrink-0" />
            <span className="hidden xl:inline">Tools</span>
            {autoPilotBusy && <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />}
            <ChevronDown className="w-3 h-3 opacity-80 shrink-0" />
          </button>

          {toolsOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setToolsOpen(false)} />
              <div className="absolute right-0 mt-1.5 w-72 rounded-lg bg-[var(--bg-panel)] text-[var(--text-primary)] border border-[var(--border-subtle)] shadow-xl py-1.5 z-50 text-[12px]">
                <div className="px-3 py-1.5 border-b border-[var(--border-subtle)] space-y-1 xl:hidden">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                    Interface Detail Level
                  </div>
                  <div className="grid grid-cols-3 gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[11px] font-semibold">
                    {(
                      [
                        { id: "guided", label: "Guided" },
                        { id: "standard", label: "Standard" },
                        { id: "expert", label: "Expert" },
                      ] as const
                    ).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => {
                          onChangeUiTier(t.id);
                          setToolsOpen(false);
                        }}
                        className={`py-1 rounded transition-colors ${
                          uiTier === t.id
                            ? "bg-adriti-navy text-white dark:bg-sky-600"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                </div>
                {state?.commercial?.scale_regime && onChangeScaleMode && (
                  <div className="px-3 py-1.5 border-b border-[var(--border-subtle)] space-y-1">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      Simulation Scale
                    </div>
                    <div className="grid grid-cols-2 gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[11px] font-semibold">
                      <button
                        type="button"
                        onClick={() => {
                          onChangeScaleMode("model");
                          setToolsOpen(false);
                        }}
                        className={`py-1 rounded transition-colors ${
                          state.commercial.scale_regime.mode === "model"
                            ? "bg-sky-600 text-white"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        1:{state.commercial.scale_regime.design_scale_ratio} Model
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          onChangeScaleMode("full_scale");
                          setToolsOpen(false);
                        }}
                        className={`py-1 rounded transition-colors ${
                          state.commercial.scale_regime.mode === "full_scale"
                            ? "bg-emerald-600 text-white"
                            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        1:1 Full Ship
                      </button>
                    </div>
                  </div>
                )}

                {onOpenAutoPilot && (
                  <button
                    type="button"
                    onClick={() => {
                      setToolsOpen(false);
                      onOpenAutoPilot();
                    }}
                    className="w-full px-3 py-2 flex items-center gap-2 hover:bg-emerald-500/12 text-emerald-700 dark:text-emerald-400 text-left font-bold"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                    <span>{autoPilotBusy ? "Auto-Design Running…" : "Auto-Design All Stages (1 → 6)…"}</span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                    setToolsOpen(false);
                    onOpenCommandPalette();
                  }}
                  className="w-full px-3 py-1.5 flex items-center justify-between hover:bg-[var(--bg-hover)] text-left"
                >
                  <span className="flex items-center gap-2">
                    <Command className="w-3.5 h-3.5 text-sky-500 shrink-0" />
                    <span>Quick Command Search…</span>
                  </span>
                  <span className="text-[10px] font-mono text-[var(--text-muted)]">Ctrl+K</span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setToolsOpen(false);
                    onOpenDoctor();
                  }}
                  className="w-full px-3 py-1.5 flex items-center justify-between hover:bg-[var(--bg-hover)] text-left"
                >
                  <span className="flex items-center gap-2">
                    <Cpu className="w-3.5 h-3.5 text-amber-500 shrink-0" />
                    <span>Workstation &amp; Fluent Doctor</span>
                  </span>
                  <span className="text-[10px] font-mono text-emerald-600 dark:text-emerald-400">
                    {hw?.gpu?.available ? "GPU Ready" : `${hw?.cpu_count || 8} CPU`}
                  </span>
                </button>

                {uiTier !== "guided" && (
                  <button
                    type="button"
                    onClick={() => {
                      setToolsOpen(false);
                      onOpenYamlModal();
                    }}
                    className="w-full px-3 py-1.5 flex items-center gap-2 hover:bg-[var(--bg-hover)] text-left"
                  >
                    <FileCode2 className="w-3.5 h-3.5 text-sky-500 shrink-0" />
                    <span>Inspect Raw config.yaml…</span>
                  </button>
                )}
              </div>
            </>
          )}
        </div>

        {/* 1-Click Daylight Maritime / Deep Ocean Dark Mode Toggle */}
        <button
          type="button"
          aria-label={darkMode ? "Switch to Daylight Light Mode" : "Switch to Dark Studio Mode"}
          onClick={onToggleDark}
          title={darkMode ? "Switch to Daylight Light Mode" : "Switch to Dark Studio Mode"}
          className="p-1.5 rounded-md bg-white/10 hover:bg-white/15 transition-colors shrink-0"
        >
          {darkMode ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-sky-100" />}
        </button>

        {/* Synced Help Sidebar (F1) */}
        {onToggleHelp && (
          <button
            type="button"
            aria-label="Toggle Help Sidebar (F1)"
            aria-pressed={helpOpen}
            onPointerDown={(e) => {
              (e.nativeEvent as any).__adritiHelpHandled = true;
            }}
            onClick={onToggleHelp}
            title="Open Help for the active panel (F1)"
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-bold border transition-colors whitespace-nowrap shrink-0 ${
              helpOpen
                ? "bg-sky-400 text-slate-950 border-sky-300 shadow-sm"
                : "bg-white/10 hover:bg-white/15 text-white border-white/15"
            }`}
          >
            <HelpCircle className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden min-[1680px]:inline">Help</span>
          </button>
        )}

        {/* Single Clear Stage Primary Action CTA (or Stop when solving) */}
        {activeJob ? (
          <button
            type="button"
            onClick={onStopJob}
            className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-red-600 hover:bg-red-500 text-white text-[11.5px] font-bold shadow-sm animate-pulse whitespace-nowrap shrink-0"
          >
            <Square className="w-3.5 h-3.5 fill-current shrink-0" /> Stop Job
          </button>
        ) : (() => {
          const pf = (state?.preflight as any)?.[activeStudio];
          const blockedReason = pf && pf.ready === false && Array.isArray(pf.blockers) && pf.blockers.length > 0
            ? pf.blockers[0].message
            : null;
          return (
            <button
              type="button"
              disabled={Boolean(blockedReason)}
              title={blockedReason || ctaLabel}
              onClick={onPrimaryAction}
              className="ms-cta-execute flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-50 disabled:cursor-not-allowed text-slate-950 text-[11.5px] font-bold shadow-sm transition-colors whitespace-nowrap shrink-0"
            >
              {activeStudio === "propulsor" || activeStudio === "selfprop" ? (
                <Sparkles className="w-3.5 h-3.5 stroke-[2.4] shrink-0" />
              ) : (
                <Play className="w-3.5 h-3.5 fill-current shrink-0" />
              )}
              <span>{ctaLabel}</span>
            </button>
          );
        })()}
      </div>
    </header>
  );
};
