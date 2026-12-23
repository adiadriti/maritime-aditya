import React, { useState } from "react";
import {
  ArrowRight,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Columns2,
  Compass,
  Download,
  FileText,
  Scale,
  Ship,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { ReportsSubTabId, StudioId, StudioState } from "../types";
import { HelpIconButton, fmtNum, syncHelpEvent, syncHelpPanel } from "./ui/Primitives";

export const GuidedWizard: React.FC<{
  state: StudioState;
  open: boolean;
  onClose: () => void;
  activeStudio: StudioId;
  onSelectStudio: (id: StudioId) => void;
  onChangeScaleMode: (mode: "model" | "full_scale") => Promise<void>;
  onOpenHullDialog: () => void;
  onLoadBenchmark: (path: string, includeResults?: boolean) => Promise<void>;
  onImportBundledClientStep: () => Promise<void>;
  onSynthesizeAdritiBlade: () => Promise<void>;
  onRunTwoPassSpiral?: () => Promise<void>;
  autoPilotBusy?: boolean;
  onOpenAutoPilot?: () => void;
  onRunAutoPilotNow?: () => void;
  onOpenCompare3D: () => void;
  onOpenReportsHub: (tab?: ReportsSubTabId) => void;
  onQuickExportAllReports: () => Promise<void>;
}> = ({
  state,
  open,
  onClose,
  activeStudio,
  onSelectStudio,
  onChangeScaleMode,
  onOpenHullDialog,
  onLoadBenchmark,
  onImportBundledClientStep,
  onSynthesizeAdritiBlade,
  onRunTwoPassSpiral,
  autoPilotBusy = false,
  onOpenAutoPilot,
  onRunAutoPilotNow,
  onOpenCompare3D,
  onOpenReportsHub,
  onQuickExportAllReports,
}) => {
  const [step, setStep] = useState<1 | 2 | 3 | 4 | 5 | 6>(1);
  const [expanded, setExpanded] = useState<boolean>(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  if (!open) return null;

  const sr = state.commercial?.scale_regime;
  const hq = state.commercial?.hull_qualification;
  const pb = state.commercial?.propeller_benchmark;
  const benchmarks = state.project?.validated_benchmarks || [];
  const navalDemo = benchmarks.find((b) => /naval_dtmb5415|00_naval|dtmb5415/i.test(`${b.id} ${b.path} ${b.name}`));
  const navalDemoPath = navalDemo?.path || "demos/00_naval_dtmb5415_combatant_cpp.yaml";
  const commercialDemo = benchmarks.find((b) => b.id.includes("04_commercial"));
  const flagshipDemo = benchmarks.find((b) => b.id.includes("01_flagship"));

  const step1Done = Boolean(state.project?.hull_loaded);
  const step2Done = Boolean(state.cfd_results?.available || (hq && hq.overall_score > 0));
  const step3Done = Boolean(state.blade?.has_result);
  const step4Done = Boolean(state.spiral?.converged || state.cfd_results?.headline?.self_propulsion);
  const step5Done = Boolean(state.fossen?.available);
  const step6Done = Boolean(state.reports_hub?.unified?.available || state.reports_hub?.exported_reports_ready);

  const hasClientComparison = Boolean(pb?.has_client_comparison);
  const curEtaPct = pb?.qualification?.eta_0_pct ?? pb?.eta_ours_pct;

  const stepsMeta: Array<{ n: 1 | 2 | 3 | 4 | 5 | 6; title: string; subtitle: string; done: boolean; studio: StudioId }> = [
    {
      n: 1,
      title: "1 · Hull",
      subtitle:
        sr?.mode === "full_scale"
          ? `1:1 (${fmtNum(sr.ship?.L_m, 0)}m)`
          : `1:${sr?.design_scale_ratio || 25}`,
      done: step1Done,
      studio: "hull",
    },
    {
      n: 2,
      title: "2 · Resistance",
      subtitle: hq ? `${fmtNum(hq.pillars?.hydro_fleet?.drag_vs_fleet_pct, 1)}% Peer` : "Squat & Wake",
      done: step2Done,
      studio: "cfd",
    },
    {
      n: 3,
      title: "3 · Propulsor",
      subtitle: pb?.available && curEtaPct != null ? `η₀ ${fmtNum(curEtaPct, 1)}%` : "3D Blade & CPP",
      done: step3Done,
      studio: "propulsor",
    },
    {
      n: 4,
      title: "4 · Self-Prop",
      subtitle: state.spiral?.converged ? "Spiral ✓" : "P_D, P_B & IMO",
      done: step4Done,
      studio: "selfprop",
    },
    {
      n: 5,
      title: "5 · Dynamics",
      subtitle: state.fossen?.seakeeping ? `${fmtNum(state.fossen.seakeeping.operability_index_pct, 0)}% Polar` : "STANAG & SHOL",
      done: step5Done,
      studio: "dynamics",
    },
    {
      n: 6,
      title: "6 · Dossiers",
      subtitle: "Audit & Export",
      done: step6Done,
      studio: "reports",
    },
  ];

  const stepHelpTopic = (n: 1 | 2 | 3 | 4 | 5 | 6): [string, string] => {
    if (n === 1) return ["s1_naval_appendages", "Guided Pipeline · Stage 1 · Hull, Appendages & Stability"];
    if (n === 2) return ["s2_speed_motion_waves", "Guided Pipeline · Stage 2 · Towed Resistance, Squat & Wake"];
    if (n === 3) return ["s3_client_propeller_import", "Guided Pipeline · Stage 3 · Propulsor, CPP & Rudder"];
    if (n === 4) return ["s4_coupled_selfprop_spiral", "Guided Pipeline · Stage 4 · Coupled Self-Propulsion & Sign-Off"];
    if (n === 5) return ["s5_stanag_shol_twin_mmg", "Guided Pipeline · Stage 5 · 6-DOF Maneuvering & STANAG/SHOL"];
    return [
      hasClientComparison ? "s3_before_after_3d_comparator" : "s5_reports_hub",
      "Guided Pipeline · Stage 6 · Master Dossiers & Studies",
    ];
  };

  const selectStep = (n: 1 | 2 | 3 | 4 | 5 | 6, targetStudio?: StudioId) => {
    setStep(n);
    setExpanded(true);
    if (targetStudio && targetStudio !== activeStudio) {
      onSelectStudio(targetStudio);
    }
    const [tid, lbl] = stepHelpTopic(n);
    setTimeout(() => syncHelpPanel(tid, lbl), 0);
  };

  const runWrapped = async (key: string, fn: () => Promise<void>) => {
    if (busyAction) return;
    setBusyAction(key);
    try {
      await fn();
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div
      data-help-id="ws_ui_tiers_wizard"
      data-help-label="4-Step Guided Onboarding Wizard"
      onPointerDown={(e) => syncHelpEvent(e, "ws_ui_tiers_wizard", "4-Step Guided Onboarding Wizard")}
      className="bg-[var(--bg-panel)] border-b border-sky-500/35 px-3 py-1.5 shrink-0 z-25 shadow-xs"
    >
      {/* Compact 4-Step Guided Progress Ribbon */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 text-[10.5px] font-bold">
            <Compass className="w-3.5 h-3.5" /> Causal ITTC Pipeline
          </span>

          <div className="flex flex-wrap items-center gap-1">
            {stepsMeta.map((s) => {
              const isCurrent = step === s.n;
              const [sTid, sLbl] = stepHelpTopic(s.n);
              return (
                <button
                  key={s.n}
                  type="button"
                  data-help-id={sTid}
                  data-help-label={sLbl}
                  onPointerDown={(e) => syncHelpEvent(e, sTid, sLbl)}
                  onClick={() => selectStep(s.n, s.studio)}
                  className={`px-2.5 py-1 rounded-md text-left transition-all flex items-center gap-1.5 border text-[11px] ${
                    isCurrent
                      ? "bg-adriti-navy text-white dark:bg-sky-600 border-sky-500 font-bold shadow-xs"
                      : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                  }`}
                >
                  <CheckCircle2
                    className={`w-3.5 h-3.5 shrink-0 ${
                      isCurrent ? "text-amber-300" : s.done ? "text-emerald-500" : "text-slate-400"
                    }`}
                  />
                  <span className="whitespace-nowrap">{s.title}</span>
                  <span
                    className={`text-[9.5px] font-mono px-1 py-0.2 rounded hidden xl:inline ${
                      isCurrent ? "bg-white/15 text-sky-100" : "bg-[var(--bg-panel)] text-[var(--text-muted)]"
                    }`}
                  >
                    {s.subtitle}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-1">
          {onOpenAutoPilot && (
            <button
              type="button"
              data-help-id="ws_autopilot_closed_loop"
              data-help-label="Closed-Loop Stage 1 → 6 Autonomous Designer"
              onClick={onOpenAutoPilot}
              className="px-2 py-0.5 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-[10.5px] font-bold flex items-center gap-1 shadow-xs"
            >
              <Sparkles className="w-3 h-3 stroke-[2.4]" />
              <span>{autoPilotBusy ? "Running Stage 1→6…" : "1-Click Auto-Design"}</span>
            </button>
          )}
          <HelpIconButton topicId="ws_ui_tiers_wizard" label="4-Step Guided Onboarding Wizard" />
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
          >
            {expanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            <span>{expanded ? "Compact" : "Show Guide"}</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Hide Guided Wizard banner (re-open anytime via TopBar 'Wizard' button)"
            className="p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)]"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Expanded Step-by-Step Interactive Assistant Drawer */}
      {expanded && (
        <div
          onPointerDown={(e) => {
            const [sTid, sLbl] = stepHelpTopic(step);
            syncHelpEvent(e, sTid, sLbl);
          }}
          className="mt-1.5 pt-1.5 border-t border-[var(--border-subtle)]/80 flex flex-wrap items-center justify-between gap-3 text-[11.5px]"
        >
          {step === 1 && (
            <>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Ship className="w-4 h-4 text-sky-500 shrink-0" />
                <span className="font-semibold text-[var(--text-primary)]">
                  Step 1: Select a hull geometry or upload your CAD, then choose Model-Scale vs. Full-Scale (1:1):
                </span>
                <button
                  type="button"
                  data-help-id="ws_naval_dtmb5415"
                  data-help-label="Naval Surface Combatant Showcase · DTMB 5415 (142 m · Twin Z=5 CPP)"
                  onPointerDown={(e) =>
                    syncHelpEvent(
                      e,
                      "ws_naval_dtmb5415",
                      "Naval Surface Combatant Showcase · DTMB 5415 (142 m · Twin Z=5 CPP)"
                    )
                  }
                  disabled={Boolean(busyAction)}
                  onClick={() =>
                    runWrapped("naval_dtmb5415", async () => {
                      await onLoadBenchmark(navalDemoPath, true);
                    })
                  }
                  title="Load 1:1 Full-Scale 142 m DTMB 5415 Naval Surface Combatant (Bow Sonar Dome, Twin Z=5 Stealth CPP, Combinator + Servo, 4Q Crash-Stop & NATO STANAG 4154)"
                  className="px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[11px] flex items-center gap-1.5 shadow-xs"
                >
                  <Sparkles className="w-3.5 h-3.5 text-amber-300" /> Load Naval Combatant (DTMB 5415 · Twin CPP)
                </button>
                {flagshipDemo && (
                  <button
                    type="button"
                    disabled={Boolean(busyAction)}
                    onClick={() =>
                      runWrapped("demo1", async () => {
                        await onLoadBenchmark(flagshipDemo.path, true);
                      })
                    }
                    className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shadow-xs"
                  >
                    <Ship className="w-3.5 h-3.5" /> Load 1:25 Tow-Tank Showcase
                  </button>
                )}
                <button
                  type="button"
                  onClick={onOpenHullDialog}
                  className="px-2 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold text-[11px] flex items-center gap-1"
                >
                  <Upload className="w-3 h-3 text-amber-500" /> Upload Hull CAD…
                </button>
                {(onRunAutoPilotNow || onOpenAutoPilot) && state.project?.hull_loaded && (
                  <button
                    type="button"
                    disabled={Boolean(busyAction) || autoPilotBusy}
                    onClick={() => (onOpenAutoPilot ? onOpenAutoPilot() : onRunAutoPilotNow?.())}
                    className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px] flex items-center gap-1 shadow-xs"
                  >
                    <Sparkles className="w-3.5 h-3.5 stroke-[2.4]" /> Auto-Design Best System (Stage 1 → 6)
                  </button>
                )}
                {sr && (
                  <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-bold">
                    <button
                      type="button"
                      onClick={() => onChangeScaleMode("model")}
                      className={`px-2 py-0.5 rounded ${
                        sr.mode === "model" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                      }`}
                    >
                      Model 1:{sr.design_scale_ratio}
                    </button>
                    <button
                      type="button"
                      onClick={() => onChangeScaleMode("full_scale")}
                      className={`px-2 py-0.5 rounded ${
                        sr.mode === "full_scale" ? "bg-emerald-600 text-white" : "text-[var(--text-secondary)]"
                      }`}
                    >
                      Full-Scale Ship 1:1
                    </button>
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={() => selectStep(2, "cfd")}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shrink-0"
              >
                <span>Next: 2 · Resistance</span> <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {step === 2 && (
            <>
              <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                <Scale className="w-4 h-4 text-emerald-500 shrink-0" />
                {hq ? (
                  <>
                    <span className="px-2 py-0.5 rounded bg-emerald-500 text-slate-950 font-black text-[11px]">
                      Bare-Hull Grade {hq.grade} ({hq.overall_score}/100)
                    </span>
                    <span className="text-[var(--text-secondary)]">
                      <strong>
                        {Number(hq.pillars?.hydro_fleet?.drag_vs_fleet_pct ?? 0) <= 0 ? "" : "+"}
                        {fmtNum(hq.pillars?.hydro_fleet?.drag_vs_fleet_pct, 1, "0.0")}%
                      </strong>{" "}
                      bare-hull resistance vs. peer fleet · Pass-1 Squat, Form Factor (1+k) &amp; 3-Comp Nominal Wake ready for Stage 3.
                    </span>
                  </>
                ) : (
                  <span>Load a hull in Stage 1 to evaluate bare-hull resistance, squat, and 3-component nominal wake.</span>
                )}
              </div>

              <button
                type="button"
                onClick={() => selectStep(3, "propulsor")}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shrink-0"
              >
                <span>Next: 3 · Propulsor</span> <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {step === 3 && (
            <>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Award className="w-4 h-4 text-amber-500 shrink-0" />
                <span className="font-semibold text-[var(--text-primary)]">
                  Step 3: Synthesize a wake-adapted propeller, or optionally import a client propeller CAD/CSV:
                </span>
                <button
                  type="button"
                  disabled={Boolean(busyAction)}
                  onClick={() =>
                    runWrapped("synth", async () => {
                      await onSynthesizeAdritiBlade();
                    })
                  }
                  className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px] flex items-center gap-1 shadow-xs"
                >
                  <Sparkles className="w-3.5 h-3.5" /> Synthesize Adriti Optimal Blade
                </button>
                <button
                  type="button"
                  disabled={Boolean(busyAction)}
                  onClick={() =>
                    runWrapped("client_step", async () => {
                      await onImportBundledClientStep();
                    })
                  }
                  className="px-2.5 py-1 rounded-md border border-sky-500/50 bg-sky-500/12 hover:bg-sky-500/20 text-sky-800 dark:text-sky-300 font-bold text-[11px] flex items-center gap-1"
                  title="Import bundled sample Client 4-Blade 3D STEP Propeller"
                >
                  <Upload className="w-3 h-3" /> Import Sample Client 4-Blade STEP
                </button>
                {navalDemo && (
                  <button
                    type="button"
                    data-help-id="ws_naval_dtmb5415"
                    data-help-label="Naval Surface Combatant Showcase · DTMB 5415 (Twin CPP)"
                    disabled={Boolean(busyAction)}
                    onClick={() =>
                      runWrapped("naval_step3", async () => {
                        await onLoadBenchmark(navalDemo.path, true);
                        onSelectStudio("propulsor");
                      })
                    }
                    className="px-2.5 py-1 rounded-md border border-amber-500/55 bg-amber-500/12 hover:bg-amber-500/20 text-amber-800 dark:text-amber-300 font-bold text-[11px] flex items-center gap-1"
                    title="Load 142 m DTMB 5415 Naval Surface Combatant with Twin Z=5 Stealth CPP & Legacy 4-Blade Baseline"
                  >
                    <Ship className="w-3 h-3" /> Load Naval Combatant (DTMB 5415 · Twin CPP)
                  </button>
                )}
                {commercialDemo && (
                  <button
                    type="button"
                    disabled={Boolean(busyAction)}
                    onClick={() =>
                      runWrapped("demo4", async () => {
                        await onLoadBenchmark(commercialDemo.path, true);
                        setStep(4);
                        onSelectStudio("propulsor");
                      })
                    }
                    className="px-2.5 py-1 rounded-md border border-emerald-500/50 bg-emerald-500/12 hover:bg-emerald-500/20 text-emerald-800 dark:text-emerald-300 font-bold text-[11px] flex items-center gap-1"
                    title="Load pre-solved 88 m Full-Scale Ship showcase with an imported Client 4-Blade propeller"
                  >
                    <Ship className="w-3 h-3" /> Load 88m Ship + Client Blade Showcase
                  </button>
                )}
              </div>

              <button
                type="button"
                onClick={() => selectStep(4, "selfprop")}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shrink-0"
              >
                <span>Next: 4 · Self-Prop</span> <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {step === 4 && (
            <>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Sparkles className="w-4 h-4 text-amber-500 shrink-0" />
                <span className="font-semibold text-[var(--text-primary)]">
                  Stage 4: Converge the 2-Pass Design Spiral to certify w_TS, t, η_D, Calm P_D, Service P_B &amp; IMO EEDI/CII:
                </span>
                {onRunTwoPassSpiral && (
                  <button
                    type="button"
                    disabled={Boolean(busyAction)}
                    onClick={() => runWrapped("spiral2", onRunTwoPassSpiral)}
                    className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px] flex items-center gap-1 shadow-xs"
                  >
                    <Sparkles className="w-3.5 h-3.5" /> Run 2-Pass Coupled Spiral
                  </button>
                )}
                {hq && (
                  <span className="text-[var(--text-secondary)] font-mono text-[11px]">
                    P_B = <strong>{fmtNum(hq.pillars?.service_powering?.P_B_service_kW, 0)} kW</strong> · IMO CII{" "}
                    <strong>{hq.pillars?.imo_regulatory?.cii_rating || "A"}</strong>
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={() => selectStep(5, "dynamics")}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shrink-0"
              >
                <span>Next: 5 · Dynamics</span> <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {step === 5 && (
            <>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Compass className="w-4 h-4 text-sky-500 shrink-0" />
                <span className="font-semibold text-[var(--text-primary)]">
                  Stage 5: Verify 6-DOF Twin-MMG Turning, 4Q Crash-Stop, NATO STANAG 4154 &amp; Helicopter SHOL Polars.
                </span>
              </div>
              <button
                type="button"
                onClick={() => selectStep(6, "reports")}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:opacity-95 text-white dark:bg-sky-600 font-bold text-[11px] flex items-center gap-1 shrink-0"
              >
                <span>Next: 6 · Dossiers</span> <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {step === 6 && (
            <>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Columns2 className="w-4 h-4 text-emerald-500 shrink-0" />
                <span className="font-semibold text-[var(--text-primary)]">
                  {hasClientComparison
                    ? "Stage 6: Inspect 3D Before vs. After Comparison & Export Master Engineering Dossiers:"
                    : "Stage 6: Review Provenance Ledger & Export Unified Engineering Dossiers:"}
                </span>
                {hasClientComparison && pb?.available && (
                  <button
                    type="button"
                    onClick={() => {
                      onSelectStudio("propulsor");
                      onOpenCompare3D();
                    }}
                    className="px-3 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[11px] flex items-center gap-1.5 shadow-xs"
                  >
                    <Columns2 className="w-3.5 h-3.5" /> Launch 3D Before vs. After Comparator
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onOpenReportsHub("unified")}
                  className="px-2.5 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold text-[11px] flex items-center gap-1"
                >
                  <FileText className="w-3.5 h-3.5 text-amber-500" /> View Master Dossier (Stage 6)
                </button>
                <button
                  type="button"
                  disabled={Boolean(busyAction)}
                  onClick={() => runWrapped("exp_all", onQuickExportAllReports)}
                  className="px-2.5 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold text-[11px] flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5 text-sky-500" /> Export All HTML &amp; PDFs
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
};
