import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Columns2,
  Focus,
  Grid3X3,
  Link2,
  Loader2,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Zap,
} from "lucide-react";
import { api } from "../../api/client";
import { bladeSearch, MULTIFIDELITY, VISCOUS_PROXY } from "../../api/bladeSearch";
import {
  InspectorDetailMode,
  InspectorSubjectId,
  ParametricCurveOptimizationPayload,
  ParametricCurvesPayload,
  ParetoCandidate,
  PendingEditEntry,
  RealisticEnvelopeMode,
  ReportsSubTabId,
  StudioId,
  StudioState,
  UiComplexityTier,
  ValidationFieldError,
  WorkspaceLayoutMode,
} from "../../types";
import { ClientPropellerImportCard, PropellerBenchmarkAndUpsideCard } from "./CommercialCards";
import {
  CompactArchitectureList,
  CompactEnvelopeSummary,
  CompactTargetBanner,
  CompactUpgradeAdvisorCard,
  GroupedDeliverablesPanel,
  PlainKpiSummaryGrid,
} from "./PropulsorSubComponents";
import {
  AccordionSection,
  HelpIconButton,
  LinkedParamSummary,
  MicroNumberInput,
  MicroSelect,
  MicroToggle,
  ProvenanceBadge,
  ScorecardGrid,
  StatusBadge,
  resolveStageProvenance,
  syncHelpEvent,
  syncHelpPanel,
} from "../ui/Primitives";

function switchPropulsorWorkbenchTab(tabName: "Design" | "Solve" | "Review" | "Explorer"): void {
  const nav = document.querySelector('.ms-header nav[aria-label="Work modes"]');
  if (!nav) return;
  const btn = Array.from(nav.querySelectorAll("button")).find(
    (b) => (b.textContent || "").trim() === tabName
  );
  if (btn) {
    (btn as HTMLButtonElement).click();
  }
}

function formatPropulsorStatusPill(b: StudioState["blade"] | undefined | null): string {
  const raw = String(b?.status_pill || "").trim();
  if (!raw) return "REVIEW";
  if (/RANS/i.test(raw)) return raw;
  if (raw.toUpperCase() === "CERTIFIED") return "5-Gate Pass (BEM+FEM)";
  return raw;
}

function formatPropulsorThrustKn(kn: number): string {
  if (!(kn > 0)) return "Auto (R_T)";
  if (kn < 1) return `${kn.toFixed(4)} kN (${(kn * 1000).toFixed(1)} N)`;
  if (kn < 10) return `${kn.toFixed(2)} kN`;
  return `${kn.toFixed(1)} kN`;
}

const AutoOrManualField: React.FC<{
  label: string;
  isAuto: boolean;
  value: number;
  resolvedDisplay: string;
  provenanceSource: string;
  unit?: string;
  step?: number;
  min?: number;
  max?: number;
  manualDefault: number;
  error?: string | null;
  boundsHint?: string;
  onSetAuto: () => void;
  onSetManual: (val: number) => void;
}> = ({
  label,
  isAuto,
  value,
  resolvedDisplay,
  provenanceSource,
  unit,
  step = 0.1,
  min = 0.001,
  max,
  manualDefault,
  error,
  boundsHint,
  onSetAuto,
  onSetManual,
}) => {
  return (
    <div className="flex flex-col justify-between gap-1 min-w-0">
      <div className="flex items-center justify-between gap-1 min-w-0">
        <span className="text-[11px] font-medium text-[var(--text-muted)] leading-tight truncate" title={label}>
          {label}
        </span>
        <div className="inline-flex rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.2 text-[9px] font-bold shrink-0">
          <button
            type="button"
            aria-pressed={isAuto}
            onClick={onSetAuto}
            title={`Use automatic ${label} from ${provenanceSource}`}
            className={`px-1.5 py-0 rounded transition-colors ${
              isAuto
                ? "bg-emerald-600 text-white"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            Auto
          </button>
          <button
            type="button"
            aria-pressed={!isAuto}
            onClick={() => onSetManual(value > 0 ? value : manualDefault)}
            title={`Enter manual ${label} override`}
            className={`px-1.5 py-0 rounded transition-colors ${
              !isAuto
                ? "bg-sky-600 text-white"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            Manual
          </button>
        </div>
      </div>

      {isAuto ? (
        <div className="rounded-md border border-emerald-500/35 bg-emerald-500/8 px-2 py-1 space-y-0.5">
          <div className="flex items-center justify-between gap-1 text-[11.5px] font-mono font-bold tabular-nums text-emerald-800 dark:text-emerald-300">
            <span>{resolvedDisplay}</span>
            <span className="text-[9px] font-sans font-semibold px-1 rounded bg-emerald-500/15">AUTO</span>
          </div>
          <div className="text-[9px] text-[var(--text-muted)] truncate" title={`Resolved from ${provenanceSource}`}>
            Source: {provenanceSource}
          </div>
        </div>
      ) : (
        <MicroNumberInput
          label={`Manual ${label}`}
          ariaLabel={label}
          value={value}
          step={step}
          min={min}
          max={max}
          unit={unit}
          error={error}
          boundsHint={boundsHint || `Override (${provenanceSource} bypassed)`}
          onChange={onSetManual}
        />
      )}
    </div>
  );
};
import {
  CampbellDiagramChart,
  CavityPolarChart,
  ClickableParetoChart,
  CppCombinatorChart,
  CppEngineEnvelopeChart,
  CppSpindleClearanceChart,
  FoilSectionStackChart,
  MultiCurveChart,
  normalizeCppWorkflow,
  RadialNurbsEditorChart,
  URNSpectrumChart,
} from "../charts/EngineeringCharts";

const REALISTIC_ENVELOPE_OPTIONS: Array<{ value: RealisticEnvelopeMode; label: string; expertOnly?: boolean }> = [
  { value: "auto", label: "Automatic Shipyard Sizing (Recommended)" },
  { value: "naval_combatant", label: "Naval Combatant (Flank + Quiet Cruise)", expertOnly: true },
  { value: "naval_opv_survey", label: "Patrol / Coast Guard / Research", expertOnly: true },
  { value: "merchant_slow_full", label: "Cargo / Tanker / Bulk Carrier", expertOnly: true },
  { value: "merchant_fast_fine", label: "Container / LNG / Ro-Pax", expertOnly: true },
  { value: "tug_offshore_workboat", label: "Tug / Offshore Workboat (Bollard + Transit)", expertOnly: true },
  { value: "ice_polar_vessel", label: "Ice & Polar Class (IC .. IA Super)", expertOnly: true },
  { value: "subsurface_pumpjet", label: "Submarine / UUV Pump-Jet", expertOnly: true },
  { value: "manual_strict", label: "Lock My Exact Entered Numbers" },
];

function finiteOr(val: any, fallback: number): number {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function sanitizeVisibleEnvelopeText(raw: string): string {
  return String(raw || "")
    .replace(/\b\d+\s*fps\b/gi, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function resolveRealisticSystemEnvelope(state: StudioState, inputs: Record<string, any>): CompactEnvelopeSummary {
  const b = state.blade;
  const rawEnv = (b?.realistic_envelope || null) as Record<string, any> | null;
  const dLaw = (rawEnv?.diameter_law || {}) as Record<string, any>;
  const mcrPt = (rawEnv?.mcr_structural_point || {}) as Record<string, any>;
  const srvPt = (rawEnv?.service_cruise_point || {}) as Record<string, any>;
  const invRaw = (rawEnv?.invariants || {}) as Record<string, any>;

  const requestedMode = String(inputs?.realistic_envelope_mode ?? b?.inputs?.realistic_envelope_mode ?? rawEnv?.mode ?? "auto");
  const lockUserD = Boolean(
    inputs?.lock_user_diameter ?? b?.inputs?.lock_user_diameter ?? dLaw?.lock_user_diameter ?? rawEnv?.lock_user_diameter ?? false
  );

  const isFullScale =
    rawEnv?.scale_regime === "full_scale" ||
    (rawEnv?.scale_regime !== "model_scale" && state.commercial?.scale_regime?.mode === "full_scale");
  const shipMeta = state.commercial?.scale_regime?.ship;
  const fossenMeta = state.fossen?.metadata;
  const hydSum = state.hydro?.summary || {};
  const scaleRatio = Math.max(finiteOr(state.commercial?.scale_regime?.active_scale_ratio ?? state.project?.scale_ratio, 1.0), 1.0);

  const L_m = Math.max(
    finiteOr(
      invRaw?.L_WL ??
        rawEnv?.L_WL_m ??
        rawEnv?.L_m ??
        (isFullScale ? shipMeta?.L_m : undefined) ??
        fossenMeta?.L_wl_m ??
        hydSum["L_WL [m]"] ??
        hydSum.L_WL,
      142.0
    ),
    0.1
  );
  const B_m = Math.max(
    finiteOr(
      invRaw?.B_WL ??
        rawEnv?.B_WL_m ??
        rawEnv?.B_m ??
        (isFullScale ? shipMeta?.B_m : undefined) ??
        fossenMeta?.B_wl_m ??
        hydSum["B_WL [m]"] ??
        hydSum.B_WL,
      L_m / 7.45
    ),
    0.05
  );
  const T_m = Math.max(
    finiteOr(
      invRaw?.T ??
        rawEnv?.T_m ??
        rawEnv?.draft_m ??
        (isFullScale ? shipMeta?.T_m : undefined) ??
        fossenMeta?.T_m ??
        (state.hydro?.draft ? state.hydro.draft * (isFullScale ? scaleRatio : 1.0) : undefined),
      6.15
    ),
    0.02
  );
  const C_B = Math.min(
    0.92,
    Math.max(0.32, finiteOr(invRaw?.C_B ?? rawEnv?.C_B ?? rawEnv?.CB ?? fossenMeta?.CB ?? hydSum.C_B ?? hydSum["C_B [-]"], 0.506))
  );
  const L_over_B = L_m / Math.max(B_m, 1e-4);

  const opRegime = String(inputs?.operating_regime ?? b?.inputs?.operating_regime ?? "transit");
  const isBollard = opRegime === "bollard" || opRegime === "dual_point";
  const nozzleProfile = String(inputs?.nozzle_profile ?? b?.inputs?.nozzle_profile ?? "none");
  const iceClass = String(inputs?.ice_class ?? b?.inputs?.ice_class ?? "none");
  const urnNotation = String(inputs?.urn_notation ?? b?.inputs?.urn_notation ?? b?.urn?.notation ?? "DNV_SILENT_E");
  const arrangement = String(inputs?.arrangement ?? b?.inputs?.arrangement ?? "single");
  const isTwin = arrangement.startsWith("twin") || finiteOr(state.fossen?.actuators?.n_propellers, 1) >= 2;
  const cppMission = String(inputs?.cpp_mission_profile ?? b?.inputs?.cpp_mission_profile ?? "");

  const vInputMs = isBollard
    ? finiteOr(inputs?.transit_speed_ms ?? b?.inputs?.transit_speed_ms, 6.5)
    : finiteOr(inputs?.ship_speed_ms ?? b?.inputs?.ship_speed_ms ?? (isFullScale ? shipMeta?.V_ms : state.hydro?.speed_ms), 10.289);
  const vCruiseKnDefault = Math.max(vInputMs * 1.943844, 0.0);
  const fnService = L_m > 0.05 ? vInputMs / Math.sqrt(9.80665 * L_m) : finiteOr(state.hydro?.froude, 0.28);

  const dInputM = finiteOr(inputs?.D_m ?? b?.inputs?.D_m, 0.0);
  const isModelBenchmark = Boolean(
    rawEnv?.scale_regime === "model_scale" ||
      rawEnv?.is_model_benchmark ||
      (!rawEnv?.scale_regime && !isFullScale && ((dInputM > 0 && dInputM < 0.5) || L_m < 8.0))
  );

  const backendModeMatches =
    Boolean(rawEnv) && requestedMode === String(rawEnv?.mode ?? rawEnv?.realistic_envelope_mode ?? "auto");

  let archetypeId = requestedMode;
  if (requestedMode === "auto") {
    const rawArch = backendModeMatches ? String(rawEnv?.archetype ?? rawEnv?.archetype_id ?? rawEnv?.vessel_archetype ?? "") : "";
    if (rawArch && rawArch !== "auto") archetypeId = rawArch;
    else if (nozzleProfile === "33_decel") archetypeId = "subsurface_pumpjet";
    else if (iceClass !== "none") archetypeId = "ice_polar_vessel";
    else if (isBollard || nozzleProfile === "19A" || nozzleProfile === "37") archetypeId = "tug_offshore_workboat";
    else if (L_over_B >= 6.8 && C_B <= 0.56 && (isTwin || fnService >= 0.24 || cppMission === "naval_combatant")) {
      archetypeId = "naval_combatant";
    } else if (C_B >= 0.5 && C_B <= 0.62 && (urnNotation === "DNV_SILENT_R" || urnNotation === "DNV_SILENT_E" || isTwin || fnService >= 0.25)) {
      archetypeId = "naval_opv_survey";
    } else if (C_B >= 0.73 && fnService <= 0.21) {
      archetypeId = "merchant_slow_full";
    } else {
      archetypeId = "merchant_fast_fine";
    }
  }

  const LABELS: Record<string, string> = {
    naval_combatant: "Naval Surface Combatant",
    naval_opv_survey: "Patrol & Survey Vessel",
    merchant_slow_full: "Full-Form Cargo Vessel",
    merchant_fast_fine: "Fast Merchant Vessel",
    tug_offshore_workboat: "Tug & Offshore Workboat",
    ice_polar_vessel: `Ice Class (${iceClass === "none" ? "IA" : iceClass.replace("_", " ")})`,
    subsurface_pumpjet: "Shrouded Pump-Jet",
    manual_strict: "Custom Manual Targets",
  };
  const archetypeLabel = isModelBenchmark ? "Model-Scale Tow Tank" : LABELS[archetypeId] || "Marine Propulsion";
  const diameterCapped = Boolean(dLaw?.diameter_adjusted ?? rawEnv?.diameter_capped ?? false) && !lockUserD;
  const vCruiseKn = finiteOr(backendModeMatches ? srvPt?.speed_kn ?? rawEnv?.v_cruise_kn : undefined, vCruiseKnDefault);
  const dApplied = finiteOr(dLaw?.D_applied_m ?? b?.radial_nurbs?.params?.D_m ?? dInputM, 0.75 * T_m);
  const dFmt = dApplied < 0.5 ? `${dApplied.toFixed(3)} m` : `${dApplied.toFixed(2)} m`;

  const mcrHeadline =
    backendModeMatches && typeof mcrPt?.speed_kn === "number"
      ? `Max Rating: ${Number(mcrPt.speed_kn).toFixed(1)} kn · Ø ${dFmt}`
      : `Diameter Guideline: Ø ${dFmt} (D/T = ${(dApplied / Math.max(T_m, 1e-4)).toFixed(2)})`;
  const cruiseDetail =
    backendModeMatches && typeof rawEnv?.cruise_summary === "string" && rawEnv.cruise_summary.trim()
      ? sanitizeVisibleEnvelopeText(rawEnv.cruise_summary)
      : `Service target ${vCruiseKn.toFixed(1)} kn · Class ${String(inputs?.class_society || "DNV + ABS")} & ${urnNotation.replace(/_/g, " ")}`;

  const tone: "emerald" | "sky" | "amber" = b?.has_result && b.converged === false ? "amber" : "emerald";

  return {
    mode: requestedMode,
    archetypeLabel,
    diameterCapped,
    badgeText: `${archetypeLabel} · Ø ${dFmt}`,
    mcrPointTitle: "Structural Sizing",
    mcrHeadline,
    mcrDetail: "",
    cruisePointTitle: "Service Operating Point",
    cruiseHeadline: `${vCruiseKn.toFixed(1)} kn · Ø ${dFmt}`,
    cruiseDetail,
    tone,
  };
}

const MATERIAL_SPECS: Record<string, { name: string; rho: number; sigmaY: number; E: number; fatigue: number }> = {
  Cu3_NAB: { name: "Nickel-Aluminum Bronze (Cu3)", rho: 7650, sigmaY: 275, E: 120, fatigue: 110 },
  Cu4_MAB: { name: "Manganese-Aluminum Bronze (Cu4)", rho: 7500, sigmaY: 295, E: 118, fatigue: 105 },
  Cu1_MnBronze: { name: "High-Tensile Mn-Bronze (Cu1)", rho: 8300, sigmaY: 220, E: 105, fatigue: 85 },
  SS_12Cr4Ni: { name: "Martensitic Stainless (12Cr-4Ni)", rho: 7750, sigmaY: 520, E: 200, fatigue: 190 },
  SS_CF3M: { name: "Austenitic Stainless (316L / CF3M)", rho: 7950, sigmaY: 240, E: 193, fatigue: 115 },
};

const CLASS_RULE_LIMITS: Record<string, { edition: string; minSf: string; note: string }> = {
  "DNV+ABS": { edition: "DNV Pt.4 Ch.5 / ABS Steel Vessels", minSf: "SF ≥ 1.50", note: "Combined root bending + fatigue" },
  DNV: { edition: "DNV Rules for Ships Pt.4 Ch.5", minSf: "SF ≥ 1.50", note: "Blade thickness & shaft keyway" },
  ABS: { edition: "ABS Marine Vessels Pt.4 Ch.3 Sec.3", minSf: "SF ≥ 1.50", note: "Continuous ahead + astern check" },
  LR: { edition: "Lloyd's Register Pt.5 Ch.7", minSf: "SF ≥ 1.55", note: "Root section modulus + skew limit" },
};

const ICE_CLASS_LIMITS: Record<string, { label: string; factor: string; tipMin: string }> = {
  none: { label: "Open Water (No Ice)", factor: "1.00×", tipMin: "Standard hydrofoil tip" },
  IC: { label: "Finnish-Swedish Ice Class IC", factor: "1.15×", tipMin: "t_tip ≥ 0.0040 D" },
  IB: { label: "Finnish-Swedish Ice Class IB", factor: "1.30×", tipMin: "t_tip ≥ 0.0045 D" },
  IA: { label: "Finnish-Swedish Ice Class IA", factor: "1.50×", tipMin: "t_tip ≥ 0.0052 D" },
  IA_Super: { label: "Finnish-Swedish Ice Class IA Super", factor: "1.75×", tipMin: "t_tip ≥ 0.0060 D" },
};

const NOISE_LIMITS: Record<string, { edition: string; target: string }> = {
  DNV_SILENT_E: { edition: "DNV SILENT-E (Environmental)", target: "162–132 dB (10 Hz–20 kHz)" },
  DNV_SILENT_R: { edition: "DNV SILENT-R (Research)", target: "152–124 dB (Quiet survey)" },
  ABS_URN: { edition: "ABS Underwater Noise", target: "165–136 dB re 1 µPa @ 1 m" },
  IMO_MEPC833: { edition: "IMO MEPC.1/Circ.833 / Rev.", target: "Advisory commercial envelope" },
};

const CNC_CLASS_LIMITS: Record<string, { edition: string; tol: string }> = {
  S: { edition: "ISO 484-1 Class S", tol: "Pitch ±0.4%, Thick ±0.5 mm (Very High)" },
  I: { edition: "ISO 484-1 Class I", tol: "Pitch ±0.75%, Thick ±1.0 mm (High)" },
  II: { edition: "ISO 484-1 Class II", tol: "Pitch ±1.25%, Thick ±1.5 mm (Medium)" },
};

const SEARCH_METHOD_COMPARE: Array<{
  id: string;
  label: string;
  cost: string;
  assumptions: string;
  license: string;
  downstream: string;
}> = [
  {
    id: "direct",
    label: "Fast Direct (~3 s)",
    cost: "~3 s · 1 design",
    assumptions: "3D BEM + single baseline law",
    license: "No Fluent",
    downstream: "Updates 3D rotor & Stage 4 if Auto-Connect ON",
  },
  {
    id: "parametric_opt",
    label: "Multi-Candidate",
    cost: "~12–25 s · ~16 candidates",
    assumptions: "3D BEM + Tet10 FEM 5-gate screening",
    license: "No Fluent",
    downstream: "Populates Pareto trade-off & winner CAD",
  },
  {
    id: "pymoo_memetic",
    label: "Deep Global",
    cost: "~35–75 s · global + polish",
    assumptions: "Memetic EA + local gradient BEM",
    license: "No Fluent",
    downstream: "Refines skew/pitch/EAR & updates Stage 4",
  },
  {
    id: "pymoo_nsga2",
    label: "Pareto NSGA-II",
    cost: "~40–90 s · multi-objective",
    assumptions: "NSGA-II (P_D vs Pulse vs Cavitation)",
    license: "No Fluent",
    downstream: "Full clickable Pareto front in Analytics",
  },
  {
    id: MULTIFIDELITY,
    label: "Multi-Fidelity",
    cost: "Sobol BEM + adaptive infill",
    assumptions: "Co-kriging (viscous proxy or Fluent)",
    license: "Optional (Live Fluent only)",
    downstream: "Screening only; Stage 4 auto-connect OFF",
  },
];

function detectPropulsorInputDrift(
  draft: Record<string, any> | undefined,
  solved: Record<string, any> | undefined,
  fallback?: Record<string, any> | null
): string[] {
  const base = solved && Object.keys(solved).length > 0 ? solved : fallback || null;
  if (!draft || !base) return [];
  const reasons: string[] = [];

  const normStr = (obj: Record<string, any>, k: string, def = "") =>
    String(obj[k] ?? fallback?.[k] ?? def);
  const normNum = (obj: Record<string, any>, k: string, def?: number) => {
    const raw = obj[k] ?? fallback?.[k] ?? def;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  };

  const prevZ = normNum(base, "Z");
  const curZ = normNum(draft, "Z");
  if (prevZ !== null && curZ !== null && prevZ > 0 && curZ > 0 && prevZ !== curZ) {
    reasons.push(`Blades Z: ${prevZ} → ${curZ}`);
  }
  const prevArr = normStr(base, "arrangement", "single");
  const curArr = normStr(draft, "arrangement", "single");
  if (prevArr !== curArr) {
    reasons.push(`Shafts: ${prevArr} → ${curArr}`);
  }
  const prevD = normNum(base, "D_m");
  const curD = normNum(draft, "D_m");
  if (prevD !== null && curD !== null && prevD > 0 && curD > 0 && Math.abs(prevD - curD) > 1e-4) {
    reasons.push(`Diameter: ${prevD.toFixed(3)} m → ${curD.toFixed(3)} m`);
  }
  const prevKind = normStr(base, "kind", "fpp").toLowerCase();
  const curKind = normStr(draft, "kind", "fpp").toLowerCase();
  if (prevKind !== curKind) {
    reasons.push(`Pitch: ${prevKind.toUpperCase()} → ${curKind.toUpperCase()}`);
  }
  const prevNoz = normStr(base, "nozzle_profile", "none").toLowerCase();
  const curNoz = normStr(draft, "nozzle_profile", "none").toLowerCase();
  if (prevNoz !== curNoz) {
    reasons.push(`Nozzle: ${prevNoz} → ${curNoz}`);
  }

  const strChecks: Array<[string, string, string]> = [
    ["material", "Material", "Cu3_NAB"],
    ["class_society", "Class Rule", "DNV+ABS"],
    ["ice_class", "Ice Class", "none"],
    ["urn_notation", "Noise Std", "DNV_SILENT_E"],
    ["iso_class", "CNC Class", "S"],
    ["hub_shape", "Hub Cap", "conical_tapered"],
    ["boss_cap_shape", "Boss Cap", "ogive_dome"],
    ["hand", "Rotation Hand", "right"],
    ["rudder_mode", "Rudder", "none"],
    ["section_mode", "Foil Family", "naca66_a08"],
  ];
  for (const [k, label, defVal] of strChecks) {
    if (base[k] === undefined && fallback?.[k] === undefined && draft[k] === undefined) continue;
    const pv = String(base[k] ?? fallback?.[k] ?? defVal);
    const cv = String(draft[k] ?? defVal);
    const matches = k === "section_mode" ? pv.toLowerCase() === cv.toLowerCase() : pv === cv;
    if (!matches) {
      reasons.push(`${label}: ${pv} → ${cv}`);
    }
  }

  const prevPulse = Number(base.max_pressure_pulse_kPa ?? fallback?.max_pressure_pulse_kPa ?? 2.5);
  const curPulse = Number(draft.max_pressure_pulse_kPa ?? 2.5);
  if (Number.isFinite(prevPulse) && Number.isFinite(curPulse) && Math.abs(prevPulse - curPulse) > 1e-4) {
    reasons.push(`Pulse Limit: ${prevPulse.toFixed(2)} → ${curPulse.toFixed(2)} kPa`);
  }

  const numChecks: Array<[string, string]> = [
    ["n_propellers", "Shaft Count"],
    ["hub_ratio", "Hub Ratio"],
    ["max_skew_deg", "Max Skew"],
    ["rake_deg", "Rake"],
    ["tip_rake_over_D", "Tip Curl"],
  ];
  for (const [k, label] of numChecks) {
    if (base[k] === undefined && fallback?.[k] === undefined) continue;
    const pv = Number(base[k] ?? fallback?.[k]);
    const cv = Number(draft[k] ?? pv);
    if (Number.isFinite(pv) && Number.isFinite(cv) && Math.abs(pv - cv) > 1e-4) {
      reasons.push(`${label}: ${pv} → ${cv}`);
    }
  }

  const boolChecks: Array<[string, string]> = [
    ["pbcf_enabled", "PBCF Fins"],
    ["pss_enabled", "Pre-Swirl Stator"],
    ["fillet_enabled", "Root Fillet"],
  ];
  for (const [k, label] of boolChecks) {
    if (base[k] === undefined && fallback?.[k] === undefined) continue;
    const pv = Boolean(base[k] ?? fallback?.[k]);
    const cv = Boolean(draft[k] ?? pv);
    if (pv !== cv) {
      reasons.push(`${label}: ${pv ? "ON" : "OFF"} → ${cv ? "ON" : "OFF"}`);
    }
  }

  return reasons;
}

const PROPULSOR_SUBJECT_META: Record<string, { title: string; subtitle: string; helpTopicId: string }> = {
  propulsor: {
    title: "Propulsor Setup & Operating Point",
    subtitle: "Pitch mechanism, architecture, shaft layout, immersion & CPP/hub configuration",
    helpTopicId: "s3_operating_point",
  },
  blade_sections: {
    title: "Radial Blade Sections & ESDs",
    subtitle: "Hydrofoil family, skew, rake/tip-curl, rudder & pre-swirl stator isolation",
    helpTopicId: "s3_foil_skew_nozzle_esd",
  },
  parametric_curves: {
    title: "Parametric Curves & Auto-Optimize",
    subtitle: "7 C² NURBS radial laws, local screening optimizer & curve ratio overrides",
    helpTopicId: "s3_analytics_nurbs",
  },
  propulsor_verification: {
    title: "Open-Water & MRF Verification",
    subtitle: "Open-water & MRF setup, alloy/class/ice/noise targets & search fidelity",
    helpTopicId: "s3_openwater_mrf_signoff",
  },
};

const CoordinateImmersionDiagram: React.FC<{
  state: StudioState;
  inputs: Record<string, any>;
  onNavigateHullPropeller?: () => void;
}> = ({ state, inputs, onNavigateHullPropeller }) => {
  const hullLoaded = Boolean(state.project?.hull_loaded);
  const hyd = state.hydro;
  const propCfg = state.project?.cfg?.propeller || {};
  const primaryShaft = state.blade?.shaft_layout?.shafts?.[0];
  const refOrigin = (primaryShaft?.ship_cfd_m || primaryShaft?.cfd_m || [
    Number(propCfg.x ?? 0),
    Number(propCfg.y ?? 0),
    Number(propCfg.z ?? 0),
  ]) as number[];
  const dVal = Number(inputs.D_m || state.blade?.radial_nurbs?.params?.D_m || propCfg.D || 0.25);
  const rVal = 0.5 * Math.max(dVal, 0.05);
  const immersion = Number(inputs.shaft_immersion_m ?? state.blade?.realistic_envelope?.clearances?.shaft_immersion_m ?? Math.max(rVal * 1.4, 0.35));
  const tipSubmergence = immersion - rVal;
  const hullDraft = hullLoaded ? Number(state.commercial?.scale_regime?.mode === "full_scale" ? state.commercial?.scale_regime?.ship?.T_m : hyd?.draft || 0) : 0;
  const tipClearanceEst = hullDraft > 0 ? Math.max(0, hullDraft - immersion - rVal * 0.2) : null;

  return (
    <div className="rounded-lg border border-sky-500/30 bg-sky-500/[0.05] p-2 space-y-1.5 text-[10px]">
      <div className="ms-ref-stack">
        <span className="font-bold text-[var(--text-primary)] flex items-center gap-1">
          <Link2 className="w-3 h-3 text-sky-500 shrink-0" />
          <span>Reference Origin &amp; Immersion</span>
        </span>
        <div className="ms-ref-stack-actions">
          {hullLoaded && onNavigateHullPropeller ? (
            <button
              type="button"
              onClick={onNavigateHullPropeller}
              className="px-1.5 py-0.5 rounded bg-sky-500/15 hover:bg-sky-500/25 text-sky-700 dark:text-sky-300 border border-sky-500/30 font-semibold text-[9.5px]"
            >
              Shared with Hull &amp; Resistance (R1) →
            </button>
          ) : (
            <span className="px-1.5 py-0.5 rounded bg-slate-500/15 text-[var(--text-secondary)] font-mono text-[9px]">
              {hullLoaded ? "Shared with Hull & Resistance (R1)" : "Standalone Shaft Origin"}
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-center">
        <div className="sm:col-span-5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-1">
          <svg viewBox="0 0 130 92" className="w-full h-[76px]" aria-label="Propeller coordinate and immersion diagram">
            {/* Waterline */}
            <line x1="6" y1="16" x2="124" y2="16" stroke="#0284c7" strokeWidth="1.4" strokeDasharray="4 2" />
            <text x="122" y="13" textAnchor="end" className="fill-sky-600 dark:fill-sky-400 text-[7px] font-mono font-bold">
              WL (z={Number(hyd?.z_wl ?? 0).toFixed(2)}m)
            </text>
            {/* Hull stern silhouette */}
            <path d="M 8 24 Q 44 24 62 46 L 62 56 L 8 56 Z" fill="rgba(100,116,139,0.18)" stroke="#64748b" strokeWidth="1" />
            {/* Keel line */}
            <line x1="6" y1="80" x2="124" y2="80" stroke="#475569" strokeWidth="1" strokeDasharray="2 2" />
            <text x="8" y="88" className="fill-slate-500 text-[6.5px] font-mono">
              Keel (z={Number(hyd?.keel_z ?? 0).toFixed(2)}m)
            </text>
            {/* Shaft & Propeller Disk */}
            <line x1="48" y1="50" x2="86" y2="50" stroke="#d97706" strokeWidth="2.2" />
            <ellipse cx="86" cy="50" rx="5" ry="20" fill="rgba(245,158,11,0.22)" stroke="#d97706" strokeWidth="1.6" />
            <circle cx="86" cy="50" r="2.2" fill="#0ea5e9" />
            {/* Immersion dimension line */}
            <line x1="106" y1="16" x2="106" y2="50" stroke="#10b981" strokeWidth="1.1" />
            <line x1="103" y1="16" x2="109" y2="16" stroke="#10b981" strokeWidth="1.1" />
            <line x1="103" y1="50" x2="109" y2="50" stroke="#10b981" strokeWidth="1.1" />
            <text x="110" y="36" className="fill-emerald-600 dark:fill-emerald-400 text-[7px] font-mono font-bold">
              h_s
            </text>
            {/* Diameter */}
            <text x="86" y="76" textAnchor="middle" className="fill-amber-600 dark:fill-amber-400 text-[7px] font-mono font-bold">
              D={dVal > 0 ? dVal.toFixed(3) : "Auto"}m
            </text>
          </svg>
        </div>

        <div className="sm:col-span-7 space-y-1 font-mono text-[9.5px] text-[var(--text-secondary)]">
          <div>
            Origin <span className="text-[var(--text-primary)] font-bold">({Number(refOrigin[0] || 0).toFixed(3)}, {Number(refOrigin[1] || 0).toFixed(3)}, {Number(refOrigin[2] || 0).toFixed(3)}) m</span>
          </div>
          <div>
            Shaft immersion <span className="text-[var(--text-primary)] font-bold">h_s = {immersion.toFixed(2)} m</span>
            {dVal > 0 && ` · Top-tip depth ${tipSubmergence >= 0 ? tipSubmergence.toFixed(2) : `${tipSubmergence.toFixed(2)} (emerges)`} m`}
          </div>
          {tipClearanceEst !== null && (
            <div>
              Est. hull clearance ref: <span className="font-semibold">{tipClearanceEst.toFixed(2)} m</span>
            </div>
          )}
          <div className="font-sans text-[9px] text-amber-700 dark:text-amber-300">
            Visual geometry — not a clearance calculation.
          </div>
        </div>
      </div>
    </div>
  );
};

/**
 * Helper mapping combined Propulsor Family selector <-> (`kind` + `nozzle_profile`)
 */
function resolvePropulsorFamilyValue(inputs: Record<string, any>): string {
  const noz = String(inputs.nozzle_profile || "none");
  const kind = String(inputs.kind || "fpp").toLowerCase();
  if (noz === "19A") return "kort_19a";
  if (noz === "37") return "kort_37";
  if (noz === "33_decel") return "pumpjet_33";
  if (noz === "waterjet") return "waterjet";
  return kind === "cpp" ? "open_cpp" : "open_fpp";
}

export const PropulsorInspector: React.FC<{
  state: StudioState;
  expertMode: boolean;
  uiTier?: UiComplexityTier;
  inputs: Record<string, any>;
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
  onChangeInput: (patch: Record<string, any>) => void;
  onPopulateFromHull: () => void;
  onSynthesize: () => void;
  onImportClientBlade?: (payload: Record<string, any>) => Promise<void>;
  onPickBladeFile?: (kind: "open_blade_cad" | "open_blade_offsets" | "open_csv") => Promise<string | null>;
  onSaveOffsetsTemplate?: () => Promise<void>;
  onBuildCfdDomain: (mode: "periodic" | "full_mrf") => void;
  onInjectVof: () => void;
  onRunRansSignoff: () => void;
  onInspectMrfMesh?: () => void;
  onOpenPath?: (path: string) => void;
  onOpenReportsHub?: (tab?: ReportsSubTabId) => void;
  onNavigateStudio?: (s: StudioId) => void;
  onOpenAutoPilot?: () => void;
  onApplyUpgradePatch?: (patch?: Record<string, any>) => void;
  onApplyParametricCurves?: (patch: Record<string, any>) => Promise<void>;
  onOptimizeParametricCurves?: (opts: {
    include_tip_rake?: boolean;
    objective_focus?: "balanced" | "min_power" | "cavitation_stealth" | string;
    n_candidates?: number;
  }) => Promise<Record<string, any> | void>;
}> = ({
  state,
  expertMode,
  uiTier = expertMode ? "expert" : "standard",
  inputs,
  activeSubject,
  onSelectSubject,
  detailMode,
  onDetailModeChange,
  workTab,
  validationErrors,
  onPendingEdit,
  onOpenHelp,
  onNavigateStage,
  onChangeInput,
  onPopulateFromHull,
  onSynthesize,
  onImportClientBlade,
  onPickBladeFile,
  onSaveOffsetsTemplate,
  onInjectVof,
  onRunRansSignoff,
  onInspectMrfMesh,
  onNavigateStudio,
  onOpenAutoPilot,
  onApplyParametricCurves,
  onOptimizeParametricCurves,
}) => {
  const [workflowTab, setWorkflowTab] = useState<"adriti_design" | "client_import">("adriti_design");
  const [showAllSections, setShowAllSections] = useState<boolean>(false);
  const [showHubRudderDetails, setShowHubRudderDetails] = useState<boolean>(detailMode === "all");
  const [showCppTravelDetails, setShowCppTravelDetails] = useState<boolean>(detailMode === "all");
  const [showAdvParamCurves, setShowAdvParamCurves] = useState<boolean>(detailMode === "all");
  const isQuickMode = (detailMode || (expertMode ? "all" : "essential")) === "essential" && !expertMode;
  const search = bladeSearch(inputs);

  useEffect(() => {
    setShowAllSections(false);
  }, [activeSubject]);

  useEffect(() => {
    if (detailMode === "all") {
      setShowHubRudderDetails(true);
      setShowCppTravelDetails(true);
      setShowAdvParamCurves(true);
    }
  }, [detailMode]);

  const isGuided = uiTier === "guided" && detailMode !== "all";
  const arrStr = String(inputs.arrangement || "single");
  const isTwin = arrStr.startsWith("twin") || arrStr === "triple" || arrStr === "quad";
  const isFreeRpm = String(inputs.engine_mode || "free_rpm") === "free_rpm";
  const nozzleProfile = String(inputs.nozzle_profile || "none");
  const rudderMode = String(inputs.rudder_mode || "none");
  const opRegime = String(inputs.operating_regime || "transit");
  const isBollard = opRegime === "bollard" || opRegime === "dual_point";
  const isDucted = (nozzleProfile !== "none" && nozzleProfile !== "waterjet") || rudderMode === "steerable_nozzle";
  const isCpp = String(inputs.kind || "fpp").toLowerCase() === "cpp";
  const hasRes = state.blade.has_result;

  const savedTransitRef = useRef<{ ship_speed_ms: number; wake_fraction_eff: number; thrust_deduction: number }>({
    ship_speed_ms: Number(inputs.ship_speed_ms || 8.0) > 0.1 ? Number(inputs.ship_speed_ms) : 8.0,
    wake_fraction_eff: Number(inputs.wake_fraction_eff ?? 0.25) > 0.01 ? Number(inputs.wake_fraction_eff) : 0.25,
    thrust_deduction: Number(inputs.thrust_deduction ?? 0.18) > 0.06 ? Number(inputs.thrust_deduction) : 0.18,
  });

  // P3: Per-architecture saved settings & 1-click Undo for automatic resets
  const familyMemoryRef = useRef<Record<string, Record<string, any>>>({});
  const [archResetState, setArchResetState] = useState<{
    notices: string[];
    undoSnapshot: Record<string, any> | null;
  }>({ notices: [], undoSnapshot: null });

  // P4 / P7: Track pending regeneration locally as well as backend pending_resynth
  const lastSynthParamsRef = useRef<Record<string, any> | null>(null);
  const [localPendingChange, setLocalPendingChange] = useState<string | null>(null);

  useEffect(() => {
    if (hasRes && !state.blade.pending_resynth) {
      lastSynthParamsRef.current = {
        ...(state.blade.inputs || {}),
        Z: Number(state.blade.radial_nurbs?.params?.Z ?? state.blade.inputs?.Z ?? inputs.Z ?? 0),
        arrangement: String(state.blade.inputs?.arrangement ?? inputs.arrangement ?? "single"),
        D_m: Number(state.blade.radial_nurbs?.params?.D_m ?? state.blade.inputs?.D_m ?? inputs.D_m ?? 0),
        kind: String(state.blade.inputs?.kind ?? inputs.kind ?? "fpp"),
        nozzle_profile: String(state.blade.inputs?.nozzle_profile ?? inputs.nozzle_profile ?? "none"),
        material: String(state.blade.inputs?.material ?? inputs.material ?? "Cu3_NAB"),
        class_society: String(state.blade.inputs?.class_society ?? inputs.class_society ?? "DNV+ABS"),
        ice_class: String(state.blade.inputs?.ice_class ?? inputs.ice_class ?? "none"),
        urn_notation: String(state.blade.inputs?.urn_notation ?? inputs.urn_notation ?? "DNV_SILENT_E"),
        iso_class: String(state.blade.inputs?.iso_class ?? inputs.iso_class ?? "S"),
        max_pressure_pulse_kPa: Number(state.blade.inputs?.max_pressure_pulse_kPa ?? inputs.max_pressure_pulse_kPa ?? 2.5),
      };
      setLocalPendingChange(null);
    }
  }, [hasRes, state.blade.pending_resynth, state.blade.headline]);

  const applyInputChange = (patch: Record<string, any>, changeLabel?: string) => {
    if (hasRes) {
      const geomKeys = [
        "kind",
        "nozzle_profile",
        "arrangement",
        "n_propellers",
        "Z",
        "D_m",
        "hub_shape",
        "boss_cap_shape",
        "hub_ratio",
        "hand",
        "rudder_mode",
        "max_skew_deg",
        "rake_deg",
        "tip_rake_over_D",
        "section_mode",
        "pbcf_enabled",
        "pss_enabled",
        "fillet_enabled",
        "material",
        "class_society",
        "ice_class",
        "urn_notation",
        "iso_class",
        "max_pressure_pulse_kPa",
      ];
      const touched = Object.keys(patch).find((k) => geomKeys.includes(k));
      if (touched) {
        setLocalPendingChange(changeLabel || `${touched} modified`);
      }
    }
    onChangeInput(patch);
  };

  const [fetchedParamCurves, setFetchedParamCurves] = useState<ParametricCurvesPayload | null>(null);
  const [paramBusy, setParamBusy] = useState<boolean>(false);
  const [curveOptBusy, setCurveOptBusy] = useState<boolean>(false);
  const [curveOptFocus, setCurveOptFocus] = useState<"balanced" | "min_power" | "cavitation_stealth">("balanced");
  const [localCurveOpt, setLocalCurveOpt] = useState<ParametricCurveOptimizationPayload | null>(null);
  const [preCurveOptDraft, setPreCurveOptDraft] = useState<Record<string, any> | null>(null);
  const [curveOptJobSnapshot, setCurveOptJobSnapshot] = useState<{
    at: string;
    goal: string;
    evaluated: number;
    feasible: number;
  } | null>(null);

  const activeParamCurves = (state.blade.parametric_curves || fetchedParamCurves || null) as ParametricCurvesPayload | null;
  const activeCurveOpt = ((state.blade.parametric_curve_optimization?.available
    ? state.blade.parametric_curve_optimization
    : localCurveOpt) || null) as ParametricCurveOptimizationPayload | null;

  useEffect(() => {
    if (state.blade.parametric_curve_optimization?.available) {
      setLocalCurveOpt(state.blade.parametric_curve_optimization);
    }
  }, [state.blade.parametric_curve_optimization]);

  useEffect(() => {
    let cancelled = false;
    if (hasRes && !state.blade.parametric_curves?.available) {
      api
        .getParametricCurves()
        .then((res) => {
          if (!cancelled && res?.parametric_curves) {
            setFetchedParamCurves(res.parametric_curves as ParametricCurvesPayload);
          }
        })
        .catch(() => {
          // ignore transient
        });
    }
    return () => {
      cancelled = true;
    };
  }, [hasRes, state.blade.parametric_curves?.available, state.blade.headline]);

  const pcLaws = activeParamCurves?.laws || {};
  const [paramDraft, setParamDraft] = useState({
    p_hub_ratio: 0.92,
    p_tip_ratio: 0.86,
    r_cmax_over_R: 0.65,
    c_tip_over_cmax: isDucted ? 0.82 : 0.04,
    skew_tip_deg: Number(inputs.max_skew_deg ?? 25),
    forward_belly_deg: -4.0,
    rake_deg: Number(inputs.rake_deg ?? 0),
    tip_rake_over_D: 0.0,
    tip_rake_start_r: 0.86,
    t_hub_over_D: 0.044,
    t_tip_over_D: 0.004,
    camber_scale: 1.0,
    foil_root_family: "naca66_dtmb",
    foil_tip_family: String(inputs.section_mode || "naca66_a08"),
    x_tmax: 0.45,
    x_fmax: 0.5,
    r_le_scale: 1.0,
    te_thickness_over_c: 0.004,
  });

  useEffect(() => {
    if (!activeParamCurves?.available) return;
    setParamDraft({
      p_hub_ratio: Number((pcLaws.pitch?.p_hub_ratio ?? 0.92).toFixed(3)),
      p_tip_ratio: Number((pcLaws.pitch?.p_tip_ratio ?? 0.86).toFixed(3)),
      r_cmax_over_R: Number((pcLaws.chord?.r_cmax_over_R ?? 0.65).toFixed(3)),
      c_tip_over_cmax: Number((pcLaws.chord?.c_tip_over_cmax ?? (isDucted ? 0.82 : 0.04)).toFixed(3)),
      skew_tip_deg: Number((pcLaws.skew?.skew_tip_deg ?? inputs.max_skew_deg ?? 25).toFixed(1)),
      forward_belly_deg: Number((pcLaws.skew?.forward_belly_deg ?? -4.0).toFixed(1)),
      rake_deg: Number((pcLaws.rake_kappel?.rake_deg ?? inputs.rake_deg ?? 0).toFixed(1)),
      tip_rake_over_D: Number((pcLaws.rake_kappel?.tip_rake_over_D ?? 0.0).toFixed(4)),
      tip_rake_start_r: Number((pcLaws.rake_kappel?.tip_rake_start_r ?? 0.86).toFixed(2)),
      t_hub_over_D: Number((pcLaws.thickness?.t_hub_over_D ?? 0.044).toFixed(4)),
      t_tip_over_D: Number((pcLaws.thickness?.t_tip_over_D ?? 0.004).toFixed(4)),
      camber_scale: Number((pcLaws.camber?.camber_scale ?? 1.0).toFixed(2)),
      foil_root_family: String(pcLaws.foil_2d?.foil_root_family || "naca66_dtmb"),
      foil_tip_family: String(pcLaws.foil_2d?.foil_tip_family || inputs.section_mode || "naca66_a08"),
      x_tmax: Number((pcLaws.foil_2d?.x_tmax ?? 0.45).toFixed(2)),
      x_fmax: Number((pcLaws.foil_2d?.x_fmax ?? 0.5).toFixed(2)),
      r_le_scale: Number((pcLaws.foil_2d?.r_le_scale ?? 1.0).toFixed(2)),
      te_thickness_over_c: Number((pcLaws.foil_2d?.te_thickness_over_c ?? 0.004).toFixed(4)),
    });
  }, [
    activeParamCurves?.available,
    isDucted,
    pcLaws.pitch?.p_hub_ratio,
    pcLaws.pitch?.p_tip_ratio,
    pcLaws.chord?.r_cmax_over_R,
    pcLaws.chord?.c_tip_over_cmax,
    pcLaws.skew?.skew_tip_deg,
    pcLaws.skew?.forward_belly_deg,
    pcLaws.rake_kappel?.rake_deg,
    pcLaws.rake_kappel?.tip_rake_over_D,
    pcLaws.rake_kappel?.tip_rake_start_r,
    pcLaws.thickness?.t_hub_over_D,
    pcLaws.thickness?.t_tip_over_D,
    pcLaws.camber?.camber_scale,
    pcLaws.foil_2d?.foil_root_family,
    pcLaws.foil_2d?.foil_tip_family,
    pcLaws.foil_2d?.x_tmax,
    pcLaws.foil_2d?.x_fmax,
    pcLaws.foil_2d?.r_le_scale,
    pcLaws.foil_2d?.te_thickness_over_c,
  ]);

  const envelopeMode = String(inputs.realistic_envelope_mode || "auto");
  const realisticEnv = useMemo(() => resolveRealisticSystemEnvelope(state, inputs), [state, inputs]);
  const envelopeSelectOptions = useMemo(
    () =>
      REALISTIC_ENVELOPE_OPTIONS.filter(
        (opt) => !opt.expertOnly || expertMode || uiTier === "expert" || opt.value === envelopeMode
      ).map(({ value, label }) => ({ value, label })),
    [expertMode, uiTier, envelopeMode]
  );

  const familyValue = resolvePropulsorFamilyValue(inputs);
  const archValue: "open" | "kort_19a" | "kort_37" | "pumpjet_33" | "waterjet" =
    nozzleProfile === "19A"
      ? "kort_19a"
      : nozzleProfile === "37"
      ? "kort_37"
      : nozzleProfile === "33_decel"
      ? "pumpjet_33"
      : nozzleProfile === "waterjet"
      ? "waterjet"
      : "open";
  const pitchKind: "fpp" | "cpp" = isCpp ? "cpp" : "fpp";

  const fieldErr = (f: string) => validationErrors?.find((e) => e.field === f)?.message || null;
  const navigateToHullPropeller = () => {
    if (onNavigateStage) {
      onNavigateStage("hull", "propeller");
    } else {
      onNavigateStudio?.("hull");
    }
  };
  const navigateToHullAppendages = () => {
    if (onNavigateStage) {
      onNavigateStage("hull", "appendages");
    } else {
      onNavigateStudio?.("hull");
    }
  };

  // Detect live geometry, material & rule limit drift vs last synthesized blade (P4 / P7)
  const driftReasons = hasRes
    ? detectPropulsorInputDrift(inputs, state.blade.inputs, lastSynthParamsRef.current)
    : [];
  const isPendingRegen = Boolean(
    state.blade.pending_resynth ||
      state.provenance?.stages?.propulsor?.stale ||
      state.provenance?.stages?.blade?.stale ||
      localPendingChange ||
      driftReasons.length > 0
  );
  const autoResetNotices = [
    ...(state.blade.auto_reset_notices || []),
    ...archResetState.notices,
  ].filter((v, idx, arr) => Boolean(v) && arr.indexOf(v) === idx);

  // Rotation direction label (P4)
  const rotationDirectionLabel =
    arrStr === "twin_outward"
      ? "Outward over top (Stbd CW · Port CCW)"
      : arrStr === "twin_inward"
      ? "Inward over top (Stbd CCW · Port CW)"
      : arrStr === "twin_auto"
      ? "Twin Auto-Matched Rotation"
      : arrStr === "triple" || arrStr === "quad"
      ? `${arrStr === "quad" ? "Quad" : "Triple"} Balanced Rotation`
      : String(inputs.hand || "right") === "left"
      ? "LH (CCW looking forward)"
      : "RH (CW looking forward)";

  // Subject scoping (M2D)
  const scopedSubject =
    activeSubject && activeSubject in PROPULSOR_SUBJECT_META ? activeSubject : null;
  const isScoped = Boolean(scopedSubject) && !showAllSections;
  const showStep1 = !isScoped || scopedSubject === "propulsor";
  const showRadialSections = !isScoped || scopedSubject === "blade_sections";
  const showParamCurves = !isScoped || scopedSubject === "parametric_curves";
  const showVerificationOverview = !isScoped || scopedSubject === "propulsor_verification";
  const showStep3 = !isScoped || scopedSubject === "propulsor_verification";
  const showStep4 = !isScoped || scopedSubject === "propulsor_verification";

  const nShafts = arrStr === "quad" ? 4 : arrStr === "triple" ? 3 : arrStr.startsWith("twin") ? 2 : 1;
  const hullLoaded = Boolean(state.project?.hull_loaded);
  const resolvedDiamM = finiteOr(
    state.blade?.realistic_envelope?.diameter_law?.D_applied_m ??
      state.blade?.radial_nurbs?.params?.D_m ??
      state.project?.cfg?.propeller?.diameter,
    0.25
  );
  const resolvedDiamSource = hullLoaded ? "Hull → Propeller / D/T Law" : "Shipyard D/T Rule";
  const resolvedThrustPerShaftKn = finiteOr(
    state.blade?.rating?.thrust_N
      ? Number(state.blade.rating.thrust_N) / 1000
      : state.blade?.realistic_envelope?.service_cruise_point?.thrust_per_shaft_kN ??
        (state.cfd_results?.headline?.R_T_N
          ? (Number(state.cfd_results.headline.R_T_N) / 1000) / Math.max(1 - Number(inputs.thrust_deduction ?? 0.18), 0.5) / nShafts
          : undefined),
    0
  );
  const resolvedThrustSource = state.cfd_results?.available
    ? "Resistance CFD (R_T + t)"
    : hullLoaded
    ? "Resistance Empirical (Holtrop)"
    : "Standalone Estimate";
  const resolvedRpm = finiteOr(
    state.blade?.rating?.rpm ?? state.blade?.realistic_envelope?.service_cruise_point?.rpm_service,
    0
  );
  const resolvedRpmSource = state.blade?.rating?.rpm ? "Optimum η₀ (BEM)" : "MCR / Service Rule";
  const resolvedMcrKw = finiteOr(
    state.blade?.realistic_envelope?.mcr_structural_point?.P_B_mcr_per_shaft_kW ??
      state.blade?.realistic_envelope?.mcr_structural_point?.P_D_mcr_per_shaft_kW,
    0
  );
  const resolvedMcrRpm = finiteOr(state.blade?.realistic_envelope?.mcr_structural_point?.rpm_mcr, 0);
  const hullSpeedMs = finiteOr(
    state.commercial?.scale_regime?.mode === "full_scale"
      ? state.commercial?.scale_regime?.ship?.V_ms
      : state.hydro?.speed_ms,
    0
  );
  const speedDiffersFromHull =
    hullLoaded && !isBollard && hullSpeedMs > 0.05 && Math.abs(Number(inputs.ship_speed_ms ?? 0) - hullSpeedMs) > 0.05;
  const owCurveSource = String(state.project?.cfg?.propeller?.open_water?.source || "synthesized_blade");
  const ransPt = state.blade?.open_water?.rans_point || null;
  const propProv = resolveStageProvenance(state, "propulsor");
  const inspScaleRegime = state.commercial?.scale_regime;
  const inspLam = Math.max(1, Number(inspScaleRegime?.active_scale_ratio || state.project.scale_ratio || 1));
  const inspIsModel = Boolean(inspScaleRegime?.mode === "model" && inspLam > 1.02);
  const inspShipEquivD = inspIsModel && resolvedDiamM > 0 && resolvedDiamM < 0.65 ? resolvedDiamM * inspLam : resolvedDiamM;
  const inspCase = state.project.hull_name || state.project.name || "Workspace";
  const inspRev = String(state.provenance?.blade_hash || state.provenance?.stages?.propulsor?.hash || "live").slice(0, 8);

  if (activeSubject === null) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-5 text-center space-y-3">
        <div className="text-[13px] font-bold text-[var(--text-primary)]">No Propulsor Subject Selected</div>
        <p className="text-[11.5px] text-[var(--text-muted)] max-w-xs leading-relaxed">
          Select a propulsor subject from the left tree—or choose one below—to edit geometry, sections, curves, or verification checks.
        </p>
        <div className="grid grid-cols-2 gap-1.5 w-full max-w-xs text-[11px] font-semibold">
          {(["propulsor", "blade_sections", "parametric_curves", "propulsor_verification"] as const).map((sid) => (
            <button
              key={sid}
              type="button"
              onClick={() => onSelectSubject?.(sid)}
              className="px-2.5 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
            >
              {sid === "propulsor"
                ? "Propulsor Setup"
                : sid === "blade_sections"
                ? "Radial Sections"
                : sid === "parametric_curves"
                ? "Parametric Curves"
                : "Open-Water & MRF"}
            </button>
          ))}
        </div>
      </div>
    );
  }

  // P3: Separate Pitch Mechanism & Architecture handlers with per-family memory & Undo
  const handlePitchMechanismChange = (nextKind: "fpp" | "cpp") => {
    const prevSnapshot = { ...inputs };
    familyMemoryRef.current[archValue] = { ...inputs };
    const notices: string[] = [];
    const patch: Record<string, any> = { kind: nextKind };
    if (nextKind === "cpp") {
      if (Number(inputs.hub_ratio ?? 0.18) < 0.24) {
        patch.hub_ratio = 0.27;
        notices.push(`CPP barrel requires larger hub: hub_ratio ${(Number(inputs.hub_ratio ?? 0.18)).toFixed(2)} → 0.27`);
      }
      if (String(inputs.hub_shape || "conical_tapered") === "conical_tapered" || String(inputs.hub_shape || "") === "pumpjet_flow_guide") {
        patch.hub_shape = "spherical_barrel_cpp";
        notices.push("Hub shape updated to Spherical CPP Hub for blade pitch spindle mechanism.");
      }
    } else {
      if (String(inputs.hub_shape || "") === "spherical_barrel_cpp") {
        patch.hub_shape = archValue === "pumpjet_33" ? "pumpjet_flow_guide" : "conical_tapered";
        notices.push(`Restored FPP hub shape → ${patch.hub_shape}.`);
      }
      if (Number(inputs.hub_ratio ?? 0.27) >= 0.26) {
        patch.hub_ratio = 0.18;
        notices.push("Restored FPP hub ratio 0.27 → 0.18.");
      }
    }
    setArchResetState({ notices, undoSnapshot: notices.length > 0 ? prevSnapshot : null });
    applyInputChange(patch, `Pitch mechanism → ${nextKind.toUpperCase()}`);
    onPendingEdit?.("propulsor_kind", {
      key: "propulsor_kind",
      label: "Pitch Mechanism",
      applied: String(state.blade.inputs?.kind || "fpp"),
      pending: nextKind,
    });
  };

  const handleArchitectureChange = (nextArch: "open" | "kort_19a" | "kort_37" | "pumpjet_33" | "waterjet") => {
    const prevSnapshot = { ...inputs };
    familyMemoryRef.current[archValue] = { ...inputs };
    const remembered = familyMemoryRef.current[nextArch] || {};
    const notices: string[] = [];
    let patch: Record<string, any> = {};

    if (nextArch === "open") {
      const prevHub = String(inputs.hub_shape || "conical_tapered");
      const targetHub =
        remembered.hub_shape && remembered.hub_shape !== "pumpjet_flow_guide"
          ? remembered.hub_shape
          : pitchKind === "cpp"
          ? "spherical_barrel_cpp"
          : "conical_tapered";
      patch = {
        nozzle_profile: "none",
        pumpjet_flow_guide: "none",
        hub_shape: prevHub === "pumpjet_flow_guide" ? targetHub : targetHub,
        ...(remembered.max_skew_deg !== undefined ? { max_skew_deg: remembered.max_skew_deg } : {}),
        ...(remembered.rake_deg !== undefined ? { rake_deg: remembered.rake_deg } : {}),
        ...(remembered.tip_rake_over_D !== undefined ? { tip_rake_over_D: remembered.tip_rake_over_D } : {}),
        ...(remembered.allow_tip_rake !== undefined ? { allow_tip_rake: remembered.allow_tip_rake } : {}),
      };
      if (prevHub === "pumpjet_flow_guide") {
        notices.push(`Hub shape reset: pumpjet_flow_guide → ${targetHub} (not valid for Open propeller).`);
      }
      if (String(inputs.pumpjet_flow_guide || "none") !== "none") {
        notices.push("Pump-Jet flow guide cleared on return to Open architecture.");
      }
      if (remembered.max_skew_deg !== undefined && remembered.max_skew_deg !== inputs.max_skew_deg) {
        notices.push(`Restored Open propeller skew ${inputs.max_skew_deg}° → ${remembered.max_skew_deg}°.`);
      }
    } else if (nextArch === "kort_19a" || nextArch === "kort_37") {
      const curSkew = Number(inputs.max_skew_deg ?? 22);
      const nextSkew = Math.min(curSkew, 9);
      const curRake = Number(inputs.rake_deg ?? 0);
      const curCurl = Number(paramDraft.tip_rake_over_D ?? inputs.tip_rake_over_D ?? 0);
      patch = {
        nozzle_profile: nextArch === "kort_19a" ? "19A" : "37",
        pumpjet_flow_guide: "none",
        rake_deg: 0,
        tip_rake_over_D: 0,
        allow_tip_rake: false,
        max_skew_deg: nextSkew,
        ...(String(inputs.hub_shape || "") === "pumpjet_flow_guide"
          ? { hub_shape: pitchKind === "cpp" ? "spherical_barrel_cpp" : "conical_tapered" }
          : {}),
      };
      if (curSkew > 9) notices.push(`Ducted nozzle clamped tip skew ${curSkew.toFixed(0)}° → ${nextSkew.toFixed(0)}°.`);
      if (Math.abs(curRake) > 0.05 || Math.abs(curCurl) > 1e-4) {
        notices.push("Ducted nozzle reset rake & tip curl → 0 (uniform tip clearance inside Kort ring).");
      }
    } else if (nextArch === "pumpjet_33") {
      const curSkew = Number(inputs.max_skew_deg ?? 22);
      const nextSkew = Math.min(curSkew, 12);
      patch = {
        kind: "fpp",
        nozzle_profile: "33_decel",
        hub_shape: "pumpjet_flow_guide",
        pumpjet_flow_guide: "stator_shroud",
        rake_deg: 0,
        tip_rake_over_D: 0,
        allow_tip_rake: false,
        max_skew_deg: nextSkew,
      };
      if (pitchKind === "cpp") notices.push("Pump-Jet rotor switched pitch mechanism CPP → FPP.");
      if (curSkew > 12) notices.push(`Pump-Jet clamped tip skew ${curSkew.toFixed(0)}° → ${nextSkew.toFixed(0)}°.`);
      notices.push("Pump-Jet selected: hub set to Pump-Jet Flow Guide & tip curl/rake set to 0.");
    } else if (nextArch === "waterjet") {
      patch = {
        nozzle_profile: "waterjet",
        pumpjet_flow_guide: "none",
        ...(String(inputs.hub_shape || "") === "pumpjet_flow_guide" ? { hub_shape: "conical_tapered" } : {}),
      };
      if (String(inputs.hub_shape || "") === "pumpjet_flow_guide") {
        notices.push("Hub shape reset off Pump-Jet Flow Guide for Waterjet.");
      }
    }

    setParamDraft((d) => ({
      ...d,
      ...(patch.max_skew_deg !== undefined ? { skew_tip_deg: Number(patch.max_skew_deg) } : {}),
      ...(patch.tip_rake_over_D !== undefined ? { tip_rake_over_D: Number(patch.tip_rake_over_D) } : {}),
      ...(patch.rake_deg !== undefined ? { rake_deg: Number(patch.rake_deg) } : {}),
    }));
    setArchResetState({ notices, undoSnapshot: notices.length > 0 ? prevSnapshot : null });
    applyInputChange(patch, `Architecture → ${nextArch}`);
  };

  const matSpec = MATERIAL_SPECS[String(inputs.material || "Cu3_NAB")] || MATERIAL_SPECS.Cu3_NAB;
  const classSpec = CLASS_RULE_LIMITS[String(inputs.class_society || "DNV+ABS")] || CLASS_RULE_LIMITS["DNV+ABS"];
  const iceSpec = ICE_CLASS_LIMITS[String(inputs.ice_class || "none")] || ICE_CLASS_LIMITS.none;
  const noiseSpec = NOISE_LIMITS[String(inputs.urn_notation || "DNV_SILENT_E")] || NOISE_LIMITS.DNV_SILENT_E;
  const cncSpec = CNC_CLASS_LIMITS[String(inputs.iso_class || "S")] || CNC_CLASS_LIMITS.S;
  const activeSearchMethod = SEARCH_METHOD_COMPARE.find((m) => m.id === String(inputs.opt_mode || "parametric_opt")) || SEARCH_METHOD_COMPARE[1];
  const femTile = (state.blade.scorecards || []).find((t) => /fem|sf|strength|stress/i.test(`${t.id} ${t.label}`));
  const pulseTile = (state.blade.scorecards || []).find((t) => /pulse|bpf/i.test(`${t.id} ${t.label}`));
  const urnTile = (state.blade.scorecards || []).find((t) => /urn|noise|silent/i.test(`${t.id} ${t.label}`));

  return (
    <div className="h-full flex flex-col overflow-hidden">
      {/* Scrollable Guided Setup Content */}
      <div className="flex-1 overflow-y-auto p-2.5 pb-6 space-y-2.5">
        {/* Scoped Subject Header (M2D) */}
        {scopedSubject && (
          <div className="rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-2 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 flex-wrap">
                <span className="text-[11.5px] font-bold text-[var(--text-primary)] truncate">
                  {PROPULSOR_SUBJECT_META[scopedSubject]?.title}
                </span>
                {workTab && (
                  <span className="px-1.5 py-0 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[9px] font-mono uppercase text-[var(--text-secondary)]">
                    {workTab}
                  </span>
                )}
              </div>
              <div className="text-[10px] text-[var(--text-muted)] truncate">
                {PROPULSOR_SUBJECT_META[scopedSubject]?.subtitle}
              </div>
            </div>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => setShowAllSections((v) => !v)}
                className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-primary)] whitespace-nowrap"
              >
                {showAllSections ? "Focus Selected" : "Show all Propulsor sections"}
              </button>
              {onOpenHelp && (
                <button
                  type="button"
                  aria-label={`Help: ${PROPULSOR_SUBJECT_META[scopedSubject]?.title}`}
                  onClick={() =>
                    onOpenHelp(
                      PROPULSOR_SUBJECT_META[scopedSubject]?.helpTopicId,
                      PROPULSOR_SUBJECT_META[scopedSubject]?.title
                    )
                  }
                  className="p-1 rounded hover:bg-[var(--bg-panel)] text-[var(--text-muted)]"
                  title="Open contextual help"
                >
                  ?
                </button>
              )}
            </div>
          </div>
        )}

        {/* P4 / P3: Pending Regeneration & Preview Fidelity Banner */}
        {hasRes && isPendingRegen && (
          <div
            role="status"
            data-testid="propulsor-pending-regen-banner"
            className="rounded-lg border border-amber-500/50 bg-amber-500/12 px-2.5 py-2 space-y-1 text-[10.5px]"
          >
            <div className="flex items-center justify-between gap-2 font-bold text-amber-800 dark:text-amber-300">
              <span className="flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>Preview Out-of-Date — Pending Regeneration</span>
              </span>
              <span className="px-1.5 py-0 rounded bg-amber-500/20 border border-amber-500/35 font-mono text-[9px]">
                3D BEM Screening
              </span>
            </div>
            <div className="text-[10px] text-[var(--text-secondary)]">
              {driftReasons.length > 0 ? driftReasons.join(" · ") : localPendingChange || "Inputs modified since last synthesis."}
              {" "}Click <strong>Update &amp; Check Propeller</strong> below so 3D rotor geometry &amp; checks reflect current inputs.
            </div>
          </div>
        )}

        {/* P3: Automatic Reset Disclosure + 1-Click Undo */}
        {autoResetNotices.length > 0 && (
          <div
            role="status"
            data-testid="propulsor-autoreset-banner"
            className="rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-2 space-y-1 text-[10.5px]"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-bold text-sky-800 dark:text-sky-300">Architecture Compatibility Adjustments</span>
              <div className="flex items-center gap-1">
                {archResetState.undoSnapshot && (
                  <button
                    type="button"
                    onClick={() => {
                      const snap = archResetState.undoSnapshot!;
                      setArchResetState({ notices: [], undoSnapshot: null });
                      applyInputChange(snap, "Undid architecture switch");
                    }}
                    className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10px] flex items-center gap-1"
                  >
                    <RotateCcw className="w-3 h-3" /> Undo Switch
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setArchResetState((s) => ({ ...s, notices: [] }))}
                  className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[9.5px] font-semibold"
                >
                  Dismiss
                </button>
              </div>
            </div>
            <ul className="list-disc pl-4 text-[10px] text-[var(--text-secondary)] space-y-0.5">
              {autoResetNotices.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Clean Mode Switcher: Design Propeller vs Import Existing Blade */}
        <div className="grid grid-cols-2 gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] shadow-xs text-[11px] font-bold">
          <button
            type="button"
            onPointerDown={(e) => syncHelpEvent(e, "s3_operating_point", "Studio 3 · Design Propeller")}
            onClick={() => {
              setWorkflowTab("adriti_design");
              syncHelpPanel("s3_operating_point", "Studio 3 · Design Propeller");
            }}
            className={`py-1.5 px-2 rounded-md flex items-center justify-center gap-1 transition-all ${
              workflowTab === "adriti_design"
                ? "bg-amber-500 text-slate-950 shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" /> Design Propeller
          </button>
          <button
            type="button"
            onPointerDown={(e) => syncHelpEvent(e, "s3_client_propeller_import", "Studio 3 · Import Existing Blade")}
            onClick={() => {
              setWorkflowTab("client_import");
              syncHelpPanel("s3_client_propeller_import", "Studio 3 · Import Existing Blade");
            }}
            className={`py-1.5 px-2 rounded-md flex items-center justify-center gap-1 transition-all ${
              workflowTab === "client_import"
                ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <span>Import Existing</span>
          </button>
        </div>

        {workflowTab === "client_import" && onImportClientBlade && onPickBladeFile && onSaveOffsetsTemplate && (
          <ClientPropellerImportCard
            state={state}
            onPickFile={onPickBladeFile}
            onSaveOffsetsTemplate={onSaveOffsetsTemplate}
            onImportClientBlade={onImportClientBlade}
          />
        )}

        {workflowTab === "adriti_design" && (
          <>
            {/* Compact 1-Line Vessel Target Pill (Standalone-aware + R1 link) */}
            <CompactTargetBanner
              state={state}
              inputs={inputs}
              env={realisticEnv}
              envelopeMode={envelopeMode}
              envelopeOptions={envelopeSelectOptions}
              canLockDiameter={expertMode || uiTier === "expert"}
              onPopulateFromHull={onPopulateFromHull}
              onChangeInput={onChangeInput}
              onNavigateToHullPropeller={navigateToHullPropeller}
            />

            {/* Step 1: Core Propulsor Setup */}
            {showStep1 && (
            <AccordionSection
              step="1"
              title="Propulsor Setup"
              summary={`${isCpp ? "CPP" : "FPP"} · ${archValue.replace("_", " ")} · ${Number(inputs.Z || 5)}B`}
              helpTopicId="s3_operating_point"
              helpText="Choose pitch mechanism, architecture/nozzle, shaft layout, blade count, diameter, and vessel speed/thrust."
              defaultOpen
              forceOpen={isScoped && scopedSubject === "propulsor" ? true : undefined}
            >
              {/* P3: Separated Pitch Mechanism vs Architecture / Nozzle */}
              <div className="space-y-2">
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-[var(--text-muted)]">Pitch Mechanism</span>
                    <span className="font-mono text-[9.5px] text-[var(--text-secondary)]">
                      {isCpp ? "Active Blade Pitch Servo" : "Fixed Geometry"}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[10.5px] font-bold">
                    <button
                      type="button"
                      onClick={() => handlePitchMechanismChange("fpp")}
                      className={`py-1 px-2 rounded transition-colors ${
                        pitchKind === "fpp"
                          ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      FPP (Fixed-Pitch)
                    </button>
                    <button
                      type="button"
                      disabled={archValue === "pumpjet_33"}
                      title={archValue === "pumpjet_33" ? "Shrouded Pump-Jet uses fixed-pitch rotor" : "Controllable-Pitch Propeller"}
                      onClick={() => handlePitchMechanismChange("cpp")}
                      className={`py-1 px-2 rounded transition-colors disabled:opacity-45 ${
                        pitchKind === "cpp"
                          ? "bg-emerald-600 text-white shadow-xs"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      CPP (Controllable)
                    </button>
                  </div>
                </div>

                <MicroSelect
                  label="Architecture / Nozzle"
                  value={archValue}
                  options={[
                    { value: "open", label: "Open Propeller (Unshrouded)" },
                    { value: "kort_19a", label: "Ducted Kort Nozzle 19A (High Pull)" },
                    { value: "kort_37", label: "Ducted Kort Nozzle 37 (Bi-Directional)" },
                    { value: "pumpjet_33", label: "Shrouded Rotor-Stator Pump-Jet" },
                    { value: "waterjet", label: "High-Speed Waterjet" },
                  ]}
                  onChange={(val) =>
                    handleArchitectureChange(val as "open" | "kort_19a" | "kort_37" | "pumpjet_33" | "waterjet")
                  }
                />
              </div>

              <div className="auto-grid-inputs">
                <MicroSelect
                  label="Shaft Layout"
                  value={String(inputs.arrangement || "single")}
                  options={[
                    { value: "single", label: "Single Screw (1)" },
                    { value: "twin_outward", label: "Twin Outward (2)" },
                    { value: "twin_inward", label: "Twin Inward (2)" },
                    { value: "twin_auto", label: "Twin Auto (2)" },
                    { value: "triple", label: "Triple Screw (3)" },
                    { value: "quad", label: "Quad Screw (4)" },
                  ]}
                  onChange={(v) =>
                    applyInputChange(
                      {
                        arrangement: v,
                        n_propellers: v === "quad" ? 4 : v === "triple" ? 3 : v.startsWith("twin") ? 2 : 1,
                      },
                      `Shaft layout → ${v}`
                    )
                  }
                />
                <MicroSelect
                  label="Blades (Z)"
                  value={Number(inputs.Z ?? 0)}
                  options={[
                    { value: 0, label: "Auto (3–7)" },
                    { value: 3, label: "3 Blades" },
                    { value: 4, label: "4 Blades" },
                    { value: 5, label: "5 Blades" },
                    { value: 6, label: "6 Blades" },
                    { value: 7, label: "7 Blades" },
                  ]}
                  onChange={(v) => applyInputChange({ Z: Number(v) }, `Blades Z → ${Number(v) === 0 ? "Auto" : v}`)}
                />
                <AutoOrManualField
                  label="Diameter D"
                  isAuto={Number(inputs.D_m ?? 0) <= 0}
                  value={Number(inputs.D_m ?? 0)}
                  resolvedDisplay={resolvedDiamM > 0 ? `${resolvedDiamM.toFixed(3)} m` : "Auto D/T"}
                  provenanceSource={resolvedDiamSource}
                  unit="m"
                  step={0.05}
                  min={0.04}
                  manualDefault={Number(resolvedDiamM.toFixed(3))}
                  error={fieldErr("D_m")}
                  onSetAuto={() => applyInputChange({ D_m: 0 }, "Diameter → Auto")}
                  onSetManual={(v) => applyInputChange({ D_m: v }, `Diameter → ${v} m`)}
                />
                <div className="flex flex-col justify-between gap-1 min-w-0">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11px] font-medium text-[var(--text-muted)]">Ship Speed</span>
                    {speedDiffersFromHull && (
                      <button
                        type="button"
                        onClick={() => applyInputChange({ ship_speed_ms: Number(hullSpeedMs.toFixed(3)) }, "Synced speed to Hull")}
                        title={`Sync propulsor speed to Hull Design Speed (${hullSpeedMs.toFixed(2)} m/s)`}
                        className="px-1.5 py-0 rounded border border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300 text-[9px] font-bold hover:bg-sky-500/20"
                      >
                        Sync to Hull ({hullSpeedMs.toFixed(2)})
                      </button>
                    )}
                  </div>
                  <MicroNumberInput
                    label="Ship Speed"
                    value={isBollard ? 0 : Number(inputs.ship_speed_ms ?? 8.0)}
                    step={0.2}
                    min={0}
                    unit="m/s"
                    disabled={isBollard}
                    error={fieldErr("ship_speed_ms")}
                    boundsHint={hullLoaded ? `Hull Speed: ${hullSpeedMs.toFixed(2)} m/s` : undefined}
                    onChange={(v) => applyInputChange({ ship_speed_ms: v }, `Speed → ${v} m/s`)}
                  />
                </div>
                <AutoOrManualField
                  label="Thrust / Shaft"
                  isAuto={Number(inputs.thrust_req_kN ?? 0) <= 0}
                  value={Number(inputs.thrust_req_kN ?? 0)}
                  resolvedDisplay={
                    resolvedThrustPerShaftKn > 0
                      ? nShafts > 1
                        ? `${formatPropulsorThrustKn(resolvedThrustPerShaftKn)} (${formatPropulsorThrustKn(resolvedThrustPerShaftKn * nShafts)} tot)`
                        : formatPropulsorThrustKn(resolvedThrustPerShaftKn)
                      : "Auto (R_T)"
                  }
                  provenanceSource={resolvedThrustSource}
                  unit="kN"
                  step={resolvedThrustPerShaftKn > 0 && resolvedThrustPerShaftKn < 1 ? 0.001 : 5}
                  min={0.0001}
                  manualDefault={Math.max(0.001, Number(resolvedThrustPerShaftKn.toFixed(4)) || 50)}
                  error={fieldErr("thrust_req_kN")}
                  boundsHint={nShafts > 1 ? `Per shaft (${nShafts}× = Total T)` : "Single-shaft total thrust"}
                  onSetAuto={() => applyInputChange({ thrust_req_kN: 0 }, "Thrust → Auto (Hull-Coupled)")}
                  onSetManual={(v) => applyInputChange({ thrust_req_kN: v }, `Thrust/shaft → ${formatPropulsorThrustKn(v)}`)}
                />
                <AutoOrManualField
                  label="Shaft Speed"
                  isAuto={isFreeRpm && Number(inputs.shaft_rpm || 0) <= 0}
                  value={Number(inputs.shaft_rpm ?? 115)}
                  resolvedDisplay={resolvedRpm > 0 ? `${resolvedRpm.toFixed(1)} RPM` : "Auto η₀"}
                  provenanceSource={resolvedRpmSource}
                  unit="RPM"
                  step={2}
                  min={10}
                  manualDefault={resolvedRpm > 0 ? Number(resolvedRpm.toFixed(1)) : 115}
                  error={fieldErr("shaft_rpm")}
                  onSetAuto={() => applyInputChange({ engine_mode: "free_rpm", shaft_rpm: 0 }, "Shaft Speed → Auto")}
                  onSetManual={(v) => applyInputChange({ engine_mode: "fixed_mcr", shaft_rpm: v }, `Shaft RPM → ${v}`)}
                />
              </div>

              {/* P4: Explicit Rotation Direction Badge */}
              <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-1.5 text-[10px]">
                <span className="text-[var(--text-muted)] font-semibold">Rotation Direction:</span>
                <span className="font-mono font-bold text-[var(--text-primary)] break-words">{rotationDirectionLabel}</span>
              </div>

              {/* Proposal 6 / R1: Coordinate & Immersion Diagram + Reference Origin */}
              <CoordinateImmersionDiagram
                state={state}
                inputs={inputs}
                onNavigateHullPropeller={navigateToHullPropeller}
              />

              {/* P2: Conditional CPP Mission & Pitch Travel Box */}
              {isCpp && (
                <div
                  data-help-id="s3_cpp_combinator_servo"
                  data-help-label="Studio 3 · CPP Mission & Pitch Limits"
                  className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-500/35 space-y-2"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[10.5px] font-bold text-emerald-800 dark:text-emerald-300">
                      CPP Mission &amp; Pitch Control
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowCppTravelDetails((v) => !v)}
                      className="text-[10px] font-semibold text-emerald-700 dark:text-emerald-300 hover:underline"
                    >
                      {showCppTravelDetails ? "Less ▲" : "Limits & Servo ▼"}
                    </button>
                  </div>
                  <div className="auto-grid-inputs">
                    <MicroSelect
                      label="Mission Profile"
                      value={String(inputs.cpp_mission_profile || "commercial_multi")}
                      options={[
                        { value: "naval_combatant", label: "Naval (Loiter / Cruise / Sprint)" },
                        { value: "commercial_multi", label: "Commercial (Eco / Transit / Tow)" },
                        { value: "offshore_tug", label: "Offshore / Tug (Bollard + Transit)" },
                      ]}
                      onChange={(v) => applyInputChange({ cpp_mission_profile: v })}
                    />
                    <MicroSelect
                      label="Control Law"
                      value={String(inputs.cpp_control_mode || "combinator")}
                      options={[
                        { value: "combinator", label: "Variable-RPM Combinator" },
                        { value: "pto_constant_rpm", label: "Constant-RPM PTO" },
                      ]}
                      onChange={(v) => applyInputChange({ cpp_control_mode: v })}
                    />
                  </div>

                  {/* P2: Mission Points & Control-Law Assumptions Summary */}
                  <div className="rounded border border-emerald-500/25 bg-[var(--bg-panel)]/85 px-2 py-1.5 text-[10px] space-y-1 text-[var(--text-secondary)]">
                    <div>
                      <span className="font-bold text-[var(--text-primary)]">Mission Points: </span>
                      {String(inputs.cpp_mission_profile || "commercial_multi") === "naval_combatant"
                        ? "Loiter (~12 kn, 30% time) · Quiet Cruise (~18 kn, 50%) · Flank Sprint (Design V, 20%)"
                        : String(inputs.cpp_mission_profile || "commercial_multi") === "offshore_tug"
                        ? "Bollard Pull (0 kn, 35% time) · Low-Speed Escort (6 kn, 25%) · Transit (Design V, 40%)"
                        : "Eco Slow-Steam (75% V, 30% time) · Service Transit (Design V, 55%) · Heavy Weather/Tow (15%)"}
                    </div>
                    <div>
                      <span className="font-bold text-[var(--text-primary)]">Control Law: </span>
                      {String(inputs.cpp_control_mode || "combinator") === "pto_constant_rpm"
                        ? "Constant-RPM PTO holds fixed shaft RPM for shaft generator frequency stability; thrust is modulated solely by pitch Δφ."
                        : "Variable-RPM Combinator schedules shaft RPM + pitch Δφ jointly along minimum-SFOC engine load curve within thermal & surge limits."}
                    </div>
                  </div>

                  {showCppTravelDetails && (
                    <div className="pt-1.5 border-t border-emerald-500/25 space-y-2">
                      <div className="text-[9.5px] font-semibold text-emerald-800 dark:text-emerald-300">
                        Pitch Limits (− Astern / + Ahead) &amp; Servo Dynamics
                      </div>
                      <div className="auto-grid-inputs-compact">
                        <MicroNumberInput
                          label="Max Astern"
                          value={Number(inputs.cpp_astern_max_deg ?? -26)}
                          step={1}
                          min={-40}
                          max={0}
                          unit="°"
                          boundsHint="−40° to 0° (reverse pitch)"
                          onChange={(v) => applyInputChange({ cpp_astern_max_deg: v })}
                        />
                        <MicroNumberInput
                          label="Max Ahead"
                          value={Number(inputs.cpp_ahead_max_deg ?? 35)}
                          step={1}
                          min={0}
                          max={45}
                          unit="°"
                          boundsHint="0° to +45° (forward pitch)"
                          onChange={(v) => applyInputChange({ cpp_ahead_max_deg: v })}
                        />
                        <MicroNumberInput
                          label="Spindle Tilt"
                          value={Number(inputs.spindle_tilt_deg ?? 0)}
                          step={0.5}
                          min={-8}
                          max={8}
                          unit="°"
                          boundsHint="−8° to +8° hub axis"
                          onChange={(v) => applyInputChange({ spindle_tilt_deg: v })}
                        />
                        <MicroNumberInput
                          label="Slew Time"
                          value={Number(inputs.cpp_reversal_time_s ?? 15)}
                          step={1}
                          min={3}
                          max={45}
                          unit="s"
                          boundsHint="3–45 s full ahead→astern"
                          onChange={(v) => applyInputChange({ cpp_reversal_time_s: v })}
                        />
                      </div>
                      <div className="text-[9.5px] font-semibold text-emerald-800 dark:text-emerald-300 pt-0.5">
                        Engine MCR Ratings (Per Shaft)
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <AutoOrManualField
                          label="Engine MCR Power"
                          isAuto={Number(inputs.cpp_engine_mcr_kw ?? 0) <= 0}
                          value={Number(inputs.cpp_engine_mcr_kw ?? 0)}
                          resolvedDisplay={resolvedMcrKw > 0 ? `${resolvedMcrKw.toFixed(0)} kW` : "Auto MCR"}
                          provenanceSource="MCR Rule"
                          unit="kW"
                          step={100}
                          min={10}
                          manualDefault={resolvedMcrKw > 0 ? Math.round(resolvedMcrKw) : 2500}
                          onSetAuto={() => applyInputChange({ cpp_engine_mcr_kw: 0 })}
                          onSetManual={(v) => applyInputChange({ cpp_engine_mcr_kw: v })}
                        />
                        <AutoOrManualField
                          label="Engine MCR RPM"
                          isAuto={Number(inputs.cpp_engine_mcr_rpm ?? 0) <= 0}
                          value={Number(inputs.cpp_engine_mcr_rpm ?? 0)}
                          resolvedDisplay={resolvedMcrRpm > 0 ? `${resolvedMcrRpm.toFixed(0)} RPM` : "Auto RPM"}
                          provenanceSource="MCR Rule"
                          unit="RPM"
                          step={5}
                          min={10}
                          manualDefault={resolvedMcrRpm > 0 ? Math.round(resolvedMcrRpm) : 140}
                          onSetAuto={() => applyInputChange({ cpp_engine_mcr_rpm: 0 })}
                          onSetManual={(v) => applyInputChange({ cpp_engine_mcr_rpm: v })}
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Expandable Hub Shape (5), Boss Cap (5), Operating Regime & Rudder Drawer */}
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)]/70">
                <button
                  type="button"
                  onClick={() => setShowHubRudderDetails((v) => !v)}
                  className="w-full px-2.5 py-1.5 flex items-center justify-between gap-2 text-left text-[10.5px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <span className="min-w-0">
                    <span className="block">Hub Shape, Boss Cap, Wake &amp; Rudder</span>
                    {!showHubRudderDetails && (
                      <span className="block text-[9.5px] font-normal font-mono text-[var(--text-muted)] truncate">
                        Advanced · {String(inputs.hub_shape || "conical_tapered").replace(/_/g, " ")} · w={Number(inputs.wake_fraction_eff ?? 0.25).toFixed(2)} · ESD {inputs.pbcf_enabled || inputs.pss_enabled ? "ON" : "OFF"} · Rudder {rudderMode === "none" ? "OFF" : rudderMode}
                      </span>
                    )}
                  </span>
                  {showHubRudderDetails ? <ChevronUp className="w-3.5 h-3.5 shrink-0" /> : <ChevronDown className="w-3.5 h-3.5 shrink-0" />}
                </button>

                {showHubRudderDetails && (
                  <div className="px-2.5 pb-2.5 pt-2 border-t border-[var(--border-subtle)]/60 space-y-2.5">
                    <div className="text-[9.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      1. Hub &amp; Boss Cap Geometry
                    </div>
                    <div className="auto-grid-inputs">
                      <MicroSelect
                        label="Hub Shape"
                        value={String(inputs.hub_shape || "conical_tapered")}
                        options={[
                          { value: "conical_tapered", label: "Conical Tapered" },
                          { value: "cylindrical", label: "Cylindrical Barrel" },
                          { value: "spherical_barrel_cpp", label: "Spherical CPP Hub" },
                          { value: "flared_pod", label: "Flared Pod / Thruster" },
                          { value: "pumpjet_flow_guide", label: "Pump-Jet Flow Guide" },
                        ]}
                        onChange={(v) => applyInputChange({ hub_shape: v }, `Hub shape → ${v}`)}
                      />
                      <MicroSelect
                        label="Boss / Fairwater Cap"
                        value={String(inputs.boss_cap_shape || "ogive_dome")}
                        options={[
                          { value: "ogive_dome", label: "Ogive Dome" },
                          { value: "conical_naval", label: "Conical Fairwater" },
                          { value: "truncated_vortex_damping", label: "Truncated Cap" },
                          { value: "costa_bulb", label: "Costa Propulsion Bulb" },
                          { value: "pbcf_finned", label: "Finned Boss Cap (PBCF)" },
                        ]}
                        onChange={(v) =>
                          applyInputChange(
                            {
                              boss_cap_shape: v,
                              pbcf_enabled: v === "pbcf_finned",
                            },
                            `Boss cap → ${v}`
                          )
                        }
                      />
                      <MicroNumberInput
                        label="Hub Ratio d_h/D"
                        value={Number(inputs.hub_ratio ?? 0.18)}
                        step={0.01}
                        min={0.12}
                        max={0.4}
                        unit="×D"
                        onChange={(v) => applyInputChange({ hub_ratio: v })}
                      />
                      <div className="flex flex-col justify-between gap-1 min-w-0">
                        <MicroSelect
                          label="Rotation Hand"
                          value={String(inputs.hand || "right")}
                          disabled={isTwin}
                          options={[
                            { value: "right", label: "Right-Handed (RH)" },
                            { value: "left", label: "Left-Handed (LH)" },
                          ]}
                          onChange={(v) => applyInputChange({ hand: v }, `Rotation hand → ${v}`)}
                        />
                        {isTwin && (
                          <span className="text-[9px] text-[var(--text-muted)] leading-tight">
                            Locked by {arrStr.replace("_", " ")} counter-rotation
                          </span>
                        )}
                      </div>
                    </div>

                    {/* P5: Boss Cap & PBCF Coupling Disclosure */}
                    <div className="px-2 py-1 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[9.5px] text-[var(--text-secondary)] flex flex-wrap items-center justify-between gap-2">
                      <span className="break-words">
                        Cap &amp; PBCF Fins: <strong className="text-[var(--text-primary)]">{inputs.pbcf_enabled ? "PBCF Fins ON (coupled to Finned Boss Cap)" : "Standard Fairwater Cap (PBCF OFF)"}</strong>. Selecting Finned Boss Cap enables PBCF fins; restoring Ogive/Conical/Truncated turns PBCF off consistently.
                      </span>
                    </div>

                    <div className="pt-1 border-t border-[var(--border-subtle)]/60 text-[9.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      2. Operating Regime, Wake &amp; ESDs
                    </div>

                    <MicroSelect
                      label="Operating Regime"
                      value={opRegime}
                      options={[
                        { value: "transit", label: "Free-Running Ship Transit" },
                        { value: "bollard", label: "Zero-Speed Bollard Pull (0 kn)" },
                        { value: "dual_point", label: "Dual-Point Tug (Bollard + Transit)" },
                      ]}
                      onChange={(v) => {
                        if (opRegime === "transit" && v !== "transit") {
                          savedTransitRef.current = {
                            ship_speed_ms: Number(inputs.ship_speed_ms || 8.0) > 0.1 ? Number(inputs.ship_speed_ms) : 8.0,
                            wake_fraction_eff: Number(inputs.wake_fraction_eff ?? 0.25),
                            thrust_deduction: Number(inputs.thrust_deduction ?? 0.18),
                          };
                          applyInputChange({
                            operating_regime: v,
                            ship_speed_ms: 0.0,
                            wake_fraction_eff: 0.0,
                            thrust_deduction: Number(inputs.bollard_deduction_t ?? 0.04),
                          });
                        } else if (v === "transit") {
                          applyInputChange({
                            operating_regime: v,
                            ship_speed_ms: savedTransitRef.current.ship_speed_ms,
                            wake_fraction_eff: savedTransitRef.current.wake_fraction_eff,
                            thrust_deduction: savedTransitRef.current.thrust_deduction,
                          });
                        } else {
                          applyInputChange({ operating_regime: v });
                        }
                      }}
                    />

                    {/* P5: Dual Operating Points & Impact Preview */}
                    <div className="rounded border border-sky-500/30 bg-sky-500/[0.06] px-2 py-1.5 text-[9.5px] font-mono space-y-0.5 text-[var(--text-secondary)]">
                      <div className="font-sans font-bold text-[10px] text-[var(--text-primary)]">
                        Operating Point Impact Preview ({opRegime === "dual_point" ? "Dual-Point" : opRegime === "bollard" ? "Bollard" : "Free-Running"})
                      </div>
                      {opRegime === "dual_point" ? (
                        <>
                          <div>Pt 1 (Bollard): V = 0.00 m/s · w = 0.000 · t = {Number(inputs.bollard_deduction_t ?? 0.04).toFixed(3)}</div>
                          <div>Pt 2 (Transit): V = {savedTransitRef.current.ship_speed_ms.toFixed(2)} m/s · w = {savedTransitRef.current.wake_fraction_eff.toFixed(3)} · t = {savedTransitRef.current.thrust_deduction.toFixed(3)}</div>
                          <div className="font-sans text-[var(--text-muted)]">Impact: balances zero-speed bollard pitch/pull against transit cavitation &amp; RPM ceiling.</div>
                        </>
                      ) : opRegime === "bollard" ? (
                        <>
                          <div>Active (Bollard): V = 0.00 m/s · w = 0.000 · t = {Number(inputs.thrust_deduction ?? 0.04).toFixed(3)}</div>
                          <div className="font-sans text-[var(--text-muted)]">Saved transit ({savedTransitRef.current.ship_speed_ms.toFixed(2)} m/s, w={savedTransitRef.current.wake_fraction_eff.toFixed(3)}) restores automatically on Free-Running.</div>
                        </>
                      ) : (
                        <div>
                          Active (Transit): V = {Number(inputs.ship_speed_ms ?? 8.0).toFixed(2)} m/s · w = {Number(inputs.wake_fraction_eff ?? 0.25).toFixed(3)} · t = {Number(inputs.thrust_deduction ?? 0.18).toFixed(3)}
                        </div>
                      )}
                    </div>

                    <div className="auto-grid-inputs-compact">
                      <MicroNumberInput
                        label="Wake w"
                        value={Number(inputs.wake_fraction_eff ?? 0.25)}
                        step={0.01}
                        min={-0.1}
                        max={0.75}
                        onChange={(v) => applyInputChange({ wake_fraction_eff: v })}
                      />
                      <MicroNumberInput
                        label="Deduct. t"
                        value={Number(inputs.thrust_deduction ?? 0.18)}
                        step={0.01}
                        min={0}
                        max={0.5}
                        onChange={(v) => applyInputChange({ thrust_deduction: v })}
                      />
                      <MicroNumberInput
                        label="Shaft Depth"
                        value={Number(inputs.shaft_immersion_m ?? 4.5)}
                        step={0.2}
                        min={0.05}
                        unit="m"
                        onChange={(v) => applyInputChange({ shaft_immersion_m: v })}
                      />
                    </div>

                    {/* Authoritative Energy-Saving Devices (ESDs) in Setup */}
                    <div className="space-y-1.5 pt-1 border-t border-[var(--border-subtle)]/60">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                        Authoritative Energy-Saving Devices (ESDs)
                      </div>
                      <MicroToggle
                        label="Boss-Cap Hub Fins (PBCF)"
                        sub="Recovers hub-vortex swirl energy (synced with Boss Cap)"
                        checked={Boolean(inputs.pbcf_enabled)}
                        onChange={(on) =>
                          applyInputChange({
                            pbcf_enabled: on,
                            boss_cap_shape: on
                              ? "pbcf_finned"
                              : String(inputs.boss_cap_shape || "") === "pbcf_finned"
                              ? "ogive_dome"
                              : inputs.boss_cap_shape || "ogive_dome",
                          })
                        }
                      />
                      <MicroToggle
                        label="Upstream Pre-Swirl Stator"
                        sub="4-vane asymmetric stator ahead of rotor"
                        checked={Boolean(inputs.pss_enabled)}
                        onChange={(on) => applyInputChange({ pss_enabled: on }, `Pre-Swirl Stator → ${on ? "ON" : "OFF"}`)}
                      />
                      <MicroToggle
                        label="Stress-Relieved Variable Root Fillet"
                        checked={inputs.fillet_enabled !== false}
                        onChange={(on) => applyInputChange({ fillet_enabled: on })}
                      />
                    </div>

                    <div className="pt-1 border-t border-[var(--border-subtle)]/60 text-[9.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                      3. 3D Stern Rudder CAD/BEM (vs. Empirical Hull Drag)
                    </div>

                    <MicroSelect
                      label="Stern Rudder System"
                      value={rudderMode}
                      options={[
                        { value: "none", label: "None (Bare Slipstream)" },
                        { value: "spade", label: "Spade Rudder (NACA 0016)" },
                        { value: "twisted_costa", label: "Twisted Rudder + Costa Bulb" },
                        { value: "steerable_nozzle", label: "Steerable Kort Nozzle + Fin" },
                      ]}
                      onChange={(v) =>
                        applyInputChange(
                          {
                            rudder_mode: v,
                            ...(v === "steerable_nozzle" && nozzleProfile === "none"
                              ? { nozzle_profile: "19A", rake_deg: 0, allow_tip_rake: false, max_skew_deg: Math.min(Number(inputs.max_skew_deg ?? 12), 9) }
                              : {}),
                          },
                          `Rudder → ${v}`
                        )
                      }
                    />

                    {/* P6: Rudder Isolation, Status & Hull Appendage Linkage */}
                    <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 space-y-1.5 text-[10px]">
                      <div className="ms-ref-stack">
                        <span className="font-bold text-[var(--text-primary)]">
                          3D Stern Rudder CAD/BEM: {rudderMode === "none" ? "Disabled" : rudderMode === "spade" ? "Spade (NACA 0016)" : rudderMode === "twisted_costa" ? "Twisted + Costa Bulb" : "Steerable Kort + Fin"}
                        </span>
                        <div className="ms-ref-stack-actions">
                          <span
                            className={`px-1.5 py-0.5 rounded font-mono text-[9px] font-bold ${
                              hasRes && !isPendingRegen
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                : "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                            }`}
                          >
                            {rudderMode === "none" ? "OFF" : hasRes && !isPendingRegen ? "LIVE 3D" : "PENDING"}
                          </span>
                          <button
                            type="button"
                            onClick={() => window.dispatchEvent(new CustomEvent("studio-view", { detail: { action: "focus-propulsor" } }))}
                            className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[9.5px] font-semibold flex items-center gap-0.5"
                          >
                            <Focus className="w-2.5 h-2.5" /> Focus 3D
                          </button>
                        </div>
                      </div>
                      <LinkedParamSummary
                        label="Empirical Appendage Drag (ITTC 1+k2)"
                        value={state.appendages?.rudder_enabled ? "Twin Rudders Empirical Drag ON" : "Empirical Rudder Drag OFF / Independent"}
                        sourceLabel="Hull → Appendages"
                        helpText="Distinct scope: Propulsor → Setup owns 3D Stern Rudder CAD/BEM & stock torque; Hull → Appendages owns ITTC (1+k2) empirical resistance drag (neither auto-toggles the other)."
                        onJumpToOwner={navigateToHullAppendages}
                      />
                    </div>

                    {rudderMode !== "none" && (
                      <div className="auto-grid-inputs-compact">
                        <MicroNumberInput
                          label="Span b/D"
                          value={Number(inputs.rudder_span_over_D ?? 1.05)}
                          step={0.05}
                          min={0.6}
                          max={1.6}
                          onChange={(v) => applyInputChange({ rudder_span_over_D: v })}
                        />
                        <MicroNumberInput
                          label="Chord c/D"
                          value={Number(inputs.rudder_chord_over_D ?? 0.62)}
                          step={0.04}
                          min={0.35}
                          max={1.1}
                          onChange={(v) => applyInputChange({ rudder_chord_over_D: v })}
                        />
                        <MicroNumberInput
                          label="Stock Yield"
                          value={Number(inputs.rudder_yield_MPa ?? 355)}
                          step={20}
                          min={235}
                          max={690}
                          unit="MPa"
                          onChange={(v) => applyInputChange({ rudder_yield_MPa: v })}
                        />
                      </div>
                    )}
                  </div>
                )}
                <div className="text-[9.5px] text-[var(--text-muted)] px-0.5">
                  Preliminary parametric BEM + FEM rule screening — does not constitute formal classification society plan approval.
                </div>
              </div>
            </AccordionSection>
            )}

            {/* Step 2A: Radial Sections (Foil Family & Radial Distributions) */}
            {showRadialSections && (
            <AccordionSection
              step="2"
              title="Radial Sections & Foil Family"
              summary={`${String(inputs.section_mode || "naca66_a08")} · Skew ${Number(inputs.max_skew_deg ?? 25)}°`}
              helpTopicId="s3_foil_skew_nozzle_esd"
              helpText="Select 2D hydrofoil section family and radial chord, thickness, camber, skew, and rake distributions."
              defaultOpen={isScoped && scopedSubject === "blade_sections"}
              forceOpen={isScoped && scopedSubject === "blade_sections" ? true : undefined}
            >
              <MicroSelect
                label="Hydrofoil Section Family"
                value={String(inputs.section_mode || "naca66_a08")}
                options={[
                  { value: "naca66_a08", label: "NACA 66 (Low-Cavitation Marine)" },
                  { value: "inverse_eppler", label: "Inverse Eppler (Custom Pressure)" },
                  { value: "bseries_exact", label: "Wageningen B-Series" },
                ]}
                onChange={(v) => {
                  setParamDraft((d) => ({ ...d, foil_tip_family: v }));
                  applyInputChange({ section_mode: v }, `Hydrofoil → ${v}`);
                }}
              />

              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1.5 text-[9.5px] text-[var(--text-secondary)] space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="font-bold text-[var(--text-primary)]">
                    Foil Provenance &amp; Scale ({inspIsModel ? `Model 1:${inspLam.toFixed(0)}` : "1:1 Ship"})
                  </span>
                  <span className="font-mono text-[9px] text-[var(--text-muted)]">
                    {isQuickMode ? "Single View (Quick = Advanced)" : "All Section Inputs Shown"}
                  </span>
                </div>
                <div className="font-mono tabular-nums break-words">
                  Configured: <b>{String(inputs.section_mode || "naca66_a08")}</b> · Root→Tip blend:{" "}
                  <b>{paramDraft.foil_root_family} → {paramDraft.foil_tip_family}</b>
                </div>
                <div className="font-mono tabular-nums break-words">
                  2D Review Stack:{" "}
                  <b>{state.blade?.foil_sections_2d?.foil_family || String(state.blade?.inputs?.section_mode || "Not synthesized")}</b>{" "}
                  · {hasRes && !isPendingRegen && String(state.blade?.inputs?.section_mode || "") === String(inputs.section_mode || "naca66_a08")
                    ? "Matched to Active Blade"
                    : "Pending Re-Synthesis (Run Update & Check to refresh Review)"}
                </div>
                <div className="font-mono tabular-nums text-[var(--text-muted)]">
                  Active D = {resolvedDiamM.toFixed(3)} m {inspIsModel ? `(Ship equiv. ${inspShipEquivD.toFixed(3)} m)` : "(Full ship scale)"} · Rev {inspRev}
                </div>
              </div>

              <div className="auto-grid-inputs-compact">
                <MicroNumberInput
                  label="Tip Skew"
                  value={Number(inputs.max_skew_deg ?? 30)}
                  step={2}
                  min={0}
                  max={isDucted ? 15 : 55}
                  unit="°"
                  onChange={(v) => {
                    setParamDraft((d) => ({ ...d, skew_tip_deg: v }));
                    applyInputChange({ max_skew_deg: v }, `Tip skew → ${v}°`);
                  }}
                />
                <MicroNumberInput
                  label="Tip Unload"
                  value={Number(inputs.tip_unloading_pct ?? 12)}
                  step={2}
                  min={0}
                  max={35}
                  unit="%"
                  onChange={(v) => {
                    setParamDraft((d) => ({ ...d, p_tip_ratio: Number((1.0 - v / 100).toFixed(2)) }));
                    applyInputChange({ tip_unloading_pct: v });
                  }}
                />
                <MicroNumberInput
                  label="Tip Curl"
                  value={isDucted ? 0 : paramDraft.tip_rake_over_D}
                  step={0.005}
                  min={-0.06}
                  max={0.06}
                  disabled={isDucted}
                  onChange={(v) => {
                    setParamDraft((d) => ({ ...d, tip_rake_over_D: v }));
                    applyInputChange({ tip_rake_over_D: v, allow_tip_rake: Math.abs(v) > 1e-4 });
                  }}
                />
                <MicroNumberInput
                  label="Rake"
                  value={isDucted ? 0 : Number(inputs.rake_deg ?? 0)}
                  step={1}
                  min={-15}
                  max={20}
                  unit="°"
                  disabled={isDucted}
                  onChange={(v) => {
                    setParamDraft((d) => ({ ...d, rake_deg: v }));
                    applyInputChange({ rake_deg: v });
                  }}
                />
              </div>

              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1.5 text-[10px] space-y-1">
                <div className="ms-ref-stack">
                  <span className="font-bold text-[var(--text-primary)]">Radial Distributions (t/c, Camber, Chord, Skew, Rake)</span>
                  {hasRes && (
                    <div className="ms-ref-stack-actions">
                      <button
                        type="button"
                        onClick={() => switchPropulsorWorkbenchTab("Review")}
                        className="text-sky-600 dark:text-sky-400 font-semibold hover:underline"
                      >
                        Inspect 2D Stack →
                      </button>
                    </div>
                  )}
                </div>
                <div className="font-mono tabular-nums text-[var(--text-secondary)]">
                  Root t/D {paramDraft.t_hub_over_D.toFixed(3)} → Tip t/D {paramDraft.t_tip_over_D.toFixed(3)} · Camber ×{paramDraft.camber_scale.toFixed(2)} · Max-chord r={paramDraft.r_cmax_over_R.toFixed(2)}R
                </div>
              </div>

              <LinkedParamSummary
                label="Energy-Saving Devices (PBCF, Pre-Swirl Stator, Boss Cap)"
                value={`PBCF: ${inputs.pbcf_enabled ? "ON" : "OFF"} · Stator: ${inputs.pss_enabled ? "ON" : "OFF"} · Fillet: ${inputs.fillet_enabled !== false ? "ON" : "OFF"}`}
                sourceLabel="Propulsor → Setup"
                helpText="Authoritative ESD toggles live in Propulsor → Setup (Step 1) and are shared across blade sections and parametric curves."
                onJumpToOwner={() => onSelectSubject?.("propulsor")}
              />
            </AccordionSection>
            )}

            {/* Step 2B: Parametric Curves & Local Screening */}
            {showParamCurves && (
            <AccordionSection
              step="2"
              title="Parametric Curves & Auto-Optimize"
              summary={`p_hub ${paramDraft.p_hub_ratio.toFixed(2)} · r_cmax ${paramDraft.r_cmax_over_R.toFixed(2)}R`}
              helpTopicId="s3_analytics_nurbs"
              helpText="Adjust 7 C² NURBS radial law ratios, apply/reset curves, or run local offline BEM+FEM shape screening."
              defaultOpen={isScoped && scopedSubject === "parametric_curves"}
              forceOpen={isScoped && scopedSubject === "parametric_curves" ? true : undefined}
            >
              <LinkedParamSummary
                label="Energy-Saving Devices (PBCF, Pre-Swirl Stator)"
                value={`PBCF: ${inputs.pbcf_enabled ? "ON" : "OFF"} · Stator: ${inputs.pss_enabled ? "ON" : "OFF"}`}
                sourceLabel="Propulsor → Setup"
                helpText="ESD configuration is owned in Propulsor → Setup."
                onJumpToOwner={() => onSelectSubject?.("propulsor")}
              />

              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 text-[9.5px] text-[var(--text-muted)] flex flex-wrap items-center justify-between gap-1">
                <span>
                  <strong className="text-[var(--text-primary)]">Two Distinct Actions:</strong> A) 7-Curve NURBS CAD &amp; pitch re-trim · B) Offline BEM+FEM optimizer
                </span>
                <span className="font-mono text-[9px]">Unified View (Quick = Advanced)</span>
              </div>

              {/* 7-Curve Ratios Editor + Apply Ratios / Reset */}
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)]/70">
                <button
                  type="button"
                  onClick={() => setShowAdvParamCurves((v) => !v)}
                  className="w-full px-2.5 py-1.5 flex items-center justify-between text-[10.5px] font-semibold text-[var(--text-secondary)]"
                >
                  <span>7-Curve NURBS Ratios (Pitch, Chord, Camber, Thickness)</span>
                  {showAdvParamCurves ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>
                {(showAdvParamCurves || (isScoped && scopedSubject === "parametric_curves")) && (
                  <div className="p-2.5 pt-1.5 border-t border-[var(--border-subtle)]/60 space-y-2">
                    <div className="auto-grid-inputs-compact">
                      <MicroNumberInput
                        label="Hub Pitch"
                        value={paramDraft.p_hub_ratio}
                        step={0.02}
                        min={0.7}
                        max={1.15}
                        onChange={(v) => setParamDraft((d) => ({ ...d, p_hub_ratio: v }))}
                      />
                      <MicroNumberInput
                        label="Max-Chord r"
                        value={paramDraft.r_cmax_over_R}
                        step={0.02}
                        min={0.46}
                        max={0.84}
                        unit="R"
                        onChange={(v) => setParamDraft((d) => ({ ...d, r_cmax_over_R: v }))}
                      />
                      <MicroNumberInput
                        label="Camber ×"
                        value={paramDraft.camber_scale}
                        step={0.05}
                        min={0.6}
                        max={1.45}
                        onChange={(v) => setParamDraft((d) => ({ ...d, camber_scale: v }))}
                      />
                      <MicroNumberInput
                        label="TE Thick t/c"
                        value={paramDraft.te_thickness_over_c}
                        step={0.001}
                        min={0.002}
                        max={0.018}
                        onChange={(v) => setParamDraft((d) => ({ ...d, te_thickness_over_c: v }))}
                      />
                    </div>
                    <div className="px-2 py-1 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[9.5px] text-[var(--text-muted)] leading-snug">
                      <b>Apply Ratios</b> updates all 7 C² NURBS radial curves, <strong>re-trims pitch to target thrust, and regenerates 3D CAD</strong> (no Ansys Fluent). <b>Reset</b> restores default hull-adapted laws.
                    </div>
                    {hasRes && onApplyParametricCurves ? (
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          disabled={paramBusy}
                          onClick={async () => {
                            setParamBusy(true);
                            try {
                              await onApplyParametricCurves({
                                ...paramDraft,
                                rake_deg: isDucted ? 0.0 : paramDraft.rake_deg,
                                tip_rake_over_D: isDucted ? 0.0 : paramDraft.tip_rake_over_D,
                                retrim_thrust: true,
                              });
                            } finally {
                              setParamBusy(false);
                            }
                          }}
                          className="flex-1 py-1.5 px-2 rounded-md ms-cta-execute text-[10.5px] flex items-center justify-center gap-1"
                        >
                          {paramBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
                          <span>Apply Ratios</span>
                        </button>
                        <button
                          type="button"
                          disabled={paramBusy}
                          onClick={async () => {
                            setParamBusy(true);
                            try {
                              await onApplyParametricCurves({ reset: true });
                            } finally {
                              setParamBusy(false);
                            }
                          }}
                          className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[10.5px] font-semibold"
                        >
                          Reset
                        </button>
                      </div>
                    ) : (
                      <div className="text-[9.5px] text-[var(--text-muted)]">
                        Run <b>Design &amp; Check Propeller</b> first to apply or reset parametric curve ratios.
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* P6 / P8: 1-Click Auto-Optimize 7 Curves with upward menuPlacement above sticky footer */}
              <div className="relative z-30 rounded-lg border border-sky-500/35 bg-sky-500/[0.06] p-2 space-y-1.5">
                <div className="flex items-center justify-between gap-1.5">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-sky-700 dark:text-sky-300">
                    Local BEM Screening Optimizer (No Fluent)
                  </span>
                  <span className="px-1.5 py-0 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9px] font-bold">
                    ~10–30 s · Offline
                  </span>
                </div>

                <MicroSelect
                  label="Auto-Shape Goal"
                  menuPlacement="up"
                  value={curveOptFocus}
                  options={[
                    { value: "balanced", label: "Balanced Fuel & Low Vibration" },
                    { value: "min_power", label: "Lowest Fuel / Shaft Power" },
                    { value: "cavitation_stealth", label: "Quietest Running & Cavitation Margin" },
                  ]}
                  onChange={(v) => setCurveOptFocus(v as "balanced" | "min_power" | "cavitation_stealth")}
                />

                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1.5 text-[9.5px] text-[var(--text-secondary)] space-y-0.5">
                  <div>
                    <strong className="text-[var(--text-primary)]">Scope &amp; Cost:</strong> 16 Sobol + gradient finalists via local 3D BEM + Tet10 FEM (~10–30 s, <strong>no Ansys Fluent</strong>).
                  </div>
                  <div>
                    <strong className="text-[var(--text-primary)]">Direct Commit &amp; Undo:</strong>{" "}
                    {curveOptFocus === "min_power"
                      ? "Optimizes pitch unload, chord taper & tip rake for min P_D."
                      : curveOptFocus === "cavitation_stealth"
                      ? "Optimizes skew & camber for cavitation inception & URN margin."
                      : "Balances P_D, 1×BPF pulse, and sheet-cavitation margin."}{" "}
                    <strong>Commits winning curves directly</strong> to the active 3D blade &amp; re-trims pitch (click <b>Undo</b> immediately after to revert).
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    disabled={!hasRes || curveOptBusy || paramBusy}
                    onClick={async () => {
                      setPreCurveOptDraft({ ...paramDraft });
                      setCurveOptBusy(true);
                      try {
                        const payload = {
                          include_tip_rake: !isDucted,
                          objective_focus: curveOptFocus,
                          n_candidates: 16,
                        };
                        const res = onOptimizeParametricCurves
                          ? await onOptimizeParametricCurves(payload)
                          : await api.optimizeParametricCurves(payload);
                        const optRes = (res as any)?.parametric_curve_optimization as ParametricCurveOptimizationPayload | undefined;
                        if (res && typeof res === "object") {
                          if (optRes) setLocalCurveOpt(optRes);
                          if ((res as any).parametric_curves) {
                            setFetchedParamCurves((res as any).parametric_curves as ParametricCurvesPayload);
                          }
                        }
                        setCurveOptJobSnapshot({
                          at: new Date().toLocaleTimeString(),
                          goal: curveOptFocus,
                          evaluated: optRes?.n_candidates_evaluated ?? 16,
                          feasible: optRes?.n_feasible_5gate ?? 0,
                        });
                      } finally {
                        setCurveOptBusy(false);
                      }
                    }}
                    className="flex-1 py-1.5 px-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-[11px] font-bold flex items-center justify-center gap-1.5 shadow-xs"
                  >
                    {curveOptBusy ? (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Optimizing Blade Curves…</span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-3.5 h-3.5" />
                        <span>Auto-Optimize Blade Shape</span>
                      </>
                    )}
                  </button>
                  {preCurveOptDraft && hasRes && onApplyParametricCurves && (
                    <button
                      type="button"
                      disabled={curveOptBusy || paramBusy}
                      onClick={async () => {
                        setParamBusy(true);
                        try {
                          await onApplyParametricCurves({ ...preCurveOptDraft, retrim_thrust: true });
                          setPreCurveOptDraft(null);
                        } finally {
                          setParamBusy(false);
                        }
                      }}
                      title="Restore pre-optimization parametric curves"
                      className="py-1.5 px-2 rounded-md border border-amber-500/45 bg-amber-500/15 hover:bg-amber-500/25 text-amber-800 dark:text-amber-300 text-[10.5px] font-bold flex items-center gap-1 shrink-0"
                    >
                      <RotateCcw className="w-3 h-3" /> Undo
                    </button>
                  )}
                </div>

                {(activeCurveOpt?.available || curveOptJobSnapshot) && (
                  <div className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-1 text-[9.5px] font-mono text-emerald-800 dark:text-emerald-300 space-y-0.5">
                    <div>
                      Job Snapshot: {curveOptJobSnapshot?.at || "Completed"} · {activeCurveOpt?.n_candidates_evaluated ?? curveOptJobSnapshot?.evaluated ?? 16} shapes ({activeCurveOpt?.n_feasible_5gate ?? curveOptJobSnapshot?.feasible ?? 0} passed 5-gate)
                    </div>
                    {activeCurveOpt?.deltas && (
                      <div>
                        ΔP_D {activeCurveOpt.deltas.pd_delta_pct?.toFixed(1) ?? "0.0"}% · Δη₀ {activeCurveOpt.deltas.eta_0_gain_abs != null ? (activeCurveOpt.deltas.eta_0_gain_abs * 100).toFixed(2) : "0.0"} pts · ΔPulse {activeCurveOpt.deltas.dp_1bpf_delta_pct?.toFixed(1) ?? "0.0"}%
                      </div>
                    )}
                  </div>
                )}
              </div>
            </AccordionSection>
            )}

            {/* Open-Water & MRF Verification Overview (aligned with propulsor_verification title) */}
            {showVerificationOverview && (
              <div className="rounded-lg border border-sky-500/35 bg-[var(--bg-panel)] p-2.5 space-y-2 text-[10.5px] shadow-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-[var(--text-primary)]">Open-Water &amp; MRF Verification</span>
                  <ProvenanceBadge info={propProv} compact />
                </div>
                <div className="text-[9.5px] font-mono text-[var(--text-muted)] break-words">
                  Case: {inspCase} · {inspIsModel ? `Model 1:${inspLam.toFixed(0)} · D=${resolvedDiamM.toFixed(3)} m (Ship ${inspShipEquivD.toFixed(2)} m)` : `1:1 Ship · D=${resolvedDiamM.toFixed(3)} m`} · Rev {inspRev}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-mono tabular-nums text-[10px]">
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-1.5 space-y-0.5">
                    <div className="font-sans text-[9.5px] text-[var(--text-muted)] font-semibold">Open-Water Curve (ESTIMATE)</div>
                    <div className="font-bold text-[var(--text-primary)] break-words">
                      {owCurveSource === "file" ? "External CSV" : owCurveSource === "bseries" ? "Wageningen B-Series" : "Synthesized 3D Blade BEM"}
                    </div>
                    <div className="text-[9.5px] text-[var(--text-secondary)]">
                      {state.blade?.open_water?.design_J != null
                        ? `J_des=${Number(state.blade.open_water.design_J).toFixed(3)} · ${state.blade.open_water.J?.length || 0} pts`
                        : "Run synthesis to compute J–KT–KQ"}
                    </div>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-1.5 space-y-0.5">
                    <div className="font-sans text-[9.5px] text-[var(--text-muted)] font-semibold">MRF CFD Verification</div>
                    <div className="font-bold text-[var(--text-primary)]">
                      {ransPt
                        ? isPendingRegen
                          ? "STALE (Re-run MRF)"
                          : `RANS SIGNED (${ransPt.mrf_mode || "periodic"})`
                        : hasRes
                        ? "ESTIMATE Only (MRF Not Run)"
                        : "Needs Blade Synthesis"}
                    </div>
                    <div className="text-[9.5px] text-[var(--text-secondary)]">
                      {ransPt ? `J=${Number(ransPt.J).toFixed(3)} · η₀=${(Number(ransPt.eta_0) * 100).toFixed(1)}%` : "5-gate BEM+FEM screening active"}
                    </div>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {hasRes && (
                    <button
                      type="button"
                      onClick={() => switchPropulsorWorkbenchTab("Review")}
                      className="flex-1 py-1.5 px-2.5 rounded-md ms-cta-nav is-primary-nav text-[10.5px] flex items-center justify-center gap-1"
                    >
                      <span>Inspect Open-Water &amp; MRF in Review →</span>
                    </button>
                  )}
                  {isQuickMode && onDetailModeChange && (
                    <button
                      type="button"
                      onClick={() => onDetailModeChange("all")}
                      className="px-2 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-primary)]"
                    >
                      Advanced Rules &amp; Search Table →
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Step 3: Material, Class Rules & Limits (P7) */}
            {showStep3 && (
            <AccordionSection
              step="3"
              title="Material & Class Rules"
              summary={`${String(inputs.class_society || "DNV+ABS")} · ${matSpec.sigmaY} MPa`}
              helpTopicId="s3_class_ice_optimizer"
              helpText="Select blade alloy, classification society rules, ice class, underwater noise target, and CNC tolerance."
              defaultOpen={false}
              forceOpen={isScoped && scopedSubject === "propulsor_verification" && !isQuickMode ? true : undefined}
            >
              <div className="auto-grid-inputs">
                <MicroSelect
                  label="Blade Material"
                  value={String(inputs.material || "Cu3_NAB")}
                  options={[
                    { value: "Cu3_NAB", label: "Nickel-Al Bronze (Cu3)" },
                    { value: "Cu4_MAB", label: "Mn-Al Bronze (Cu4)" },
                    { value: "Cu1_MnBronze", label: "High-Tensile Mn-Bronze" },
                    { value: "SS_12Cr4Ni", label: "Martensitic Stainless" },
                    { value: "SS_CF3M", label: "316L Stainless Steel" },
                  ]}
                  onChange={(v) => applyInputChange({ material: v }, `Material → ${v}`)}
                />
                <MicroSelect
                  label="Classification Rule"
                  value={String(inputs.class_society || "DNV+ABS")}
                  options={[
                    { value: "DNV+ABS", label: "DNV + ABS Combined" },
                    { value: "DNV", label: "DNV Ship Rules" },
                    { value: "ABS", label: "ABS Marine Rules" },
                    { value: "LR", label: "Lloyd's Register" },
                  ]}
                  onChange={(v) => applyInputChange({ class_society: v })}
                />
                <MicroSelect
                  label="Ice Class"
                  value={String(inputs.ice_class || "none")}
                  options={[
                    { value: "none", label: "Open Water (None)" },
                    { value: "IC", label: "Ice Class IC" },
                    { value: "IB", label: "Ice Class IB" },
                    { value: "IA", label: "Ice Class IA" },
                    { value: "IA_Super", label: "Ice Class IA Super" },
                  ]}
                  onChange={(v) => applyInputChange({ ice_class: v })}
                />
                <MicroSelect
                  label="Noise Standard"
                  value={String(inputs.urn_notation || "DNV_SILENT_E")}
                  options={[
                    { value: "DNV_SILENT_E", label: "DNV SILENT-E" },
                    { value: "DNV_SILENT_R", label: "DNV SILENT-R" },
                    { value: "ABS_URN", label: "ABS URN" },
                    { value: "IMO_MEPC833", label: "IMO MEPC.833" },
                  ]}
                  onChange={(v) => applyInputChange({ urn_notation: v })}
                />
              </div>

              <div className="auto-grid-inputs">
                <MicroSelect
                  label="CNC Tolerance"
                  value={String(inputs.iso_class || "S")}
                  options={[
                    { value: "S", label: "ISO 484 Class S (Precision)" },
                    { value: "I", label: "ISO 484 Class I (High)" },
                    { value: "II", label: "ISO 484 Class II (Medium)" },
                  ]}
                  onChange={(v) => applyInputChange({ iso_class: v })}
                />
                <MicroNumberInput
                  label="Hull Pulse Limit"
                  value={Number(inputs.max_pressure_pulse_kPa ?? 2.5)}
                  step={0.25}
                  min={0.5}
                  unit="kPa"
                  onChange={(v) => applyInputChange({ max_pressure_pulse_kPa: v })}
                />
              </div>

              {/* P7: Effective Material Properties, Rule Editions & Limits */}
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1 text-[9.5px] text-[var(--text-secondary)]">
                <div className="font-bold text-[10px] text-[var(--text-primary)]">
                  Effective Alloy &amp; Rule Limits
                </div>
                <div className="font-mono">
                  {matSpec.name}: ρ = {matSpec.rho} kg/m³ · σ_y = {matSpec.sigmaY} MPa · E = {matSpec.E} GPa · σ_fat = {matSpec.fatigue} MPa
                </div>
                <div>
                  <strong className="text-[var(--text-primary)]">Class:</strong> {classSpec.edition} ({classSpec.minSf}; {classSpec.note})
                </div>
                <div>
                  <strong className="text-[var(--text-primary)]">Ice / Noise / CNC:</strong> {iceSpec.label} ({iceSpec.factor} torque, {iceSpec.tipMin}) · {noiseSpec.edition} ({noiseSpec.target}) · {cncSpec.edition} ({cncSpec.tol})
                </div>
              </div>

              {/* P7: Configured Target vs Verified Compliance */}
              <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                <div className="rounded border border-sky-500/35 bg-sky-500/10 p-1.5 space-y-0.5">
                  <div className="font-bold uppercase tracking-wider text-[9px] text-sky-700 dark:text-sky-300">
                    Configured Target
                  </div>
                  <div className="font-mono text-[var(--text-primary)]">
                    {classSpec.minSf} · ≤ {Number(inputs.max_pressure_pulse_kPa ?? 2.5).toFixed(2)} kPa
                  </div>
                  <div className="text-[9.5px] text-[var(--text-muted)] truncate">
                    {String(inputs.urn_notation || "DNV_SILENT_E").replace(/_/g, " ")} · ISO {String(inputs.iso_class || "S")}
                  </div>
                </div>
                <div
                  className={`rounded border p-1.5 space-y-0.5 ${
                    !hasRes || isPendingRegen
                      ? "border-amber-500/40 bg-amber-500/10"
                      : state.blade.converged
                      ? "border-emerald-500/40 bg-emerald-500/10"
                      : "border-amber-500/40 bg-amber-500/10"
                  }`}
                >
                  <div className="font-bold uppercase tracking-wider text-[9px] text-[var(--text-muted)]">
                    Computed Screening Status
                  </div>
                  <div className="font-mono font-bold text-[var(--text-primary)]">
                    {!hasRes
                      ? "UNCHECKED"
                      : isPendingRegen
                      ? "STALE (Re-check)"
                      : `${femTile?.value || "SF —"} · ${pulseTile?.value || "Pulse —"}`}
                  </div>
                  <div className="text-[9.5px] text-[var(--text-muted)] truncate">
                    {!hasRes
                      ? "Run Design & Check"
                      : isPendingRegen
                      ? driftReasons[0] || localPendingChange || "Rules / geometry edited since last solve"
                      : urnTile?.value
                      ? `URN ${urnTile.value}`
                      : "Screening checked"}
                  </div>
                </div>
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)] px-0.5">
                Preliminary parametric BEM + FEM rule screening — does not constitute formal classification society plan approval.
              </div>
            </AccordionSection>
            )}

            {/* Step 4: Design Search & CFD (P7) */}
            {showStep4 && (
            <AccordionSection
              step="4"
              title="Design search & CFD"
              summary={search.enabled ? (search.live ? "Fluent · up to " + search.runs : "Offline · co-kriging") : activeSearchMethod.label}
              helpTopicId="s3_class_ice_optimizer"
              helpText="Choose the design search, budget and solver for this propeller."
              defaultOpen={false}
              forceOpen={isScoped && scopedSubject === "propulsor_verification" ? true : undefined}
            >
              <div className="space-y-2">
                <MicroSelect
                  label="Design Search Method"
                  menuPlacement="auto"
                  value={String(inputs.opt_mode || "parametric_opt")}
                  options={[
                    { value: "direct", label: "Fast Direct Synthesis (~3 s)" },
                    { value: "parametric_opt", label: "Multi-Candidate Trade-Off Search" },
                    { value: "pymoo_memetic", label: "Deep Global + Gradient Polish" },
                    { value: "pymoo_nsga2", label: "Multi-Objective Pareto (NSGA-II)" },
                    { value: MULTIFIDELITY, label: "Multi-fidelity co-kriging" },
                  ]}
                  onChange={(v) => onChangeInput(v === MULTIFIDELITY
                    ? { opt_mode: v, mf_hf_mode: VISCOUS_PROXY } : { opt_mode: v })}
                />

                {/* P7: Pre-Run Search Method Cost / Assumptions / License Comparison Table */}
                <details
                  open={!isQuickMode}
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] overflow-hidden"
                >
                  <summary className="cursor-pointer px-2 py-1 text-[10px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] bg-[var(--bg-panel)]">
                    Compare Search Methods, Runtime &amp; License ({activeSearchMethod.cost})
                  </summary>
                  <div className="overflow-x-auto border-t border-[var(--border-subtle)]">
                    <table className="w-full text-[9.5px] border-collapse">
                      <thead>
                        <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)]">
                          <th className="py-1 px-1.5 text-left">Method</th>
                          <th className="py-1 px-1.5 text-left">Cost</th>
                          <th className="py-1 px-1.5 text-left">License</th>
                          <th className="py-1 px-1.5 text-left">Effect</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border-subtle)]/50">
                        {SEARCH_METHOD_COMPARE.map((m) => {
                          const active = m.id === String(inputs.opt_mode || "parametric_opt");
                          return (
                            <tr key={m.id} className={active ? "bg-sky-500/10 font-semibold" : ""}>
                              <td className="py-1 px-1.5 text-[var(--text-primary)] whitespace-nowrap">{m.label}</td>
                              <td className="py-1 px-1.5 font-mono text-[var(--text-secondary)]">{m.cost}</td>
                              <td className="py-1 px-1.5 font-mono text-[var(--text-secondary)]">{m.license}</td>
                              <td className="py-1 px-1.5 text-[var(--text-muted)]">{m.downstream}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </details>

                {search.enabled ? (
                  <div className="space-y-2 text-[11px] leading-relaxed" data-testid="blade-search-budget">
                    <MicroSelect
                      label="Viscous evaluation"
                      menuPlacement="auto"
                      value={search.live ? "live_fluent" : VISCOUS_PROXY}
                      options={[
                        { value: VISCOUS_PROXY, label: "Offline · viscous BEM estimate" },
                        { value: "live_fluent", label: "Licensed · Fluent CFD" },
                      ]}
                      onChange={(v) => onChangeInput({ mf_hf_mode: v })}
                    />
                    <div className="auto-grid-inputs">
                      <MicroNumberInput label="Sobol samples" value={search.samples} step={1} min={4} max={64}
                        onChange={(v) => onChangeInput({ sobol_samples: Math.round(v) })} />
                      <MicroNumberInput label="Adaptive steps" value={search.infill} step={1} min={1} max={8}
                        onChange={(v) => onChangeInput({ tsearch_iters: Math.round(v) })} />
                    </div>
                    <div className="rounded-md border p-2 bg-[var(--sub)] border-[var(--line)]">
                      <b>{search.samples} BEM samples · up to {search.runs} {search.live ? "Fluent runs" : "viscous estimates"}</b>
                      <p>Co-kriging uses four initial evaluations and up to {search.infill} adaptive steps.</p>
                      <p className={search.live ? "text-amber-800 dark:text-amber-300 font-semibold mt-1" : "mt-1"}>
                        {search.live ? "Requires a Fluent license. Confirm the run budget at launch."
                          : "Offline screening uses a viscous approximation. No CFD runs."}
                      </p>
                    </div>
                    <p className="text-[var(--text-secondary)]">
                      Open fixed-pitch propellers in transit only. Family selection, automatic rotor CFD
                      and transfer to powering stay off for this search. Review the geometry before use.
                    </p>
                  </div>
                ) : (
                  <>
                    <MicroToggle
                      label="Screen All Propulsor Families Automatically"
                      checked={Boolean(inputs.auto_select_architecture ?? false)}
                      onChange={(on) => onChangeInput({ auto_select_architecture: on })}
                    />
                    <MicroToggle
                      label="Auto-Connect to Stage 4 Powering"
                      checked={Boolean(inputs.auto_inject_vof ?? true)}
                      onChange={(on) => onChangeInput({ auto_inject_vof: on })}
                    />
                  </>
                )}

                {hasRes && (
                  <div className="pt-1 border-t border-[var(--border-subtle)]/60 space-y-1.5">
                    <MicroSelect
                      label="Ansys Fluent Rotor Domain"
                      menuPlacement="up"
                      value={String(inputs.mrf_mode || "periodic")}
                      options={[
                        { value: "periodic", label: "1/Z Single-Passage (5× Faster)" },
                        { value: "full_mrf", label: "360° Full Rotor Wheel" },
                      ]}
                      onChange={(v) => onChangeInput({ mrf_mode: v })}
                    />
                    <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] text-[var(--text-secondary)]">
                      {String(inputs.mrf_mode || "periodic") === "full_mrf"
                        ? "360° Full Wheel: captures non-axisymmetric hull wake; ~5× more cells; requires Licensed Fluent."
                        : "1/Z Periodic Sector: assumes uniform circumferential inflow (open-water); ~80% smaller mesh; requires Licensed Fluent."}
                    </div>
                    <button
                      type="button"
                      onClick={onRunRansSignoff}
                      className="w-full py-1.5 px-2 rounded-md ms-cta-execute is-secondary-exec text-[10.5px]"
                    >
                      Run Ansys Fluent Rotor CFD
                    </button>
                    {state.blade.open_water?.rans_point?.has_mrf_mesh && onInspectMrfMesh && (
                      <button
                        type="button"
                        onClick={onInspectMrfMesh}
                        className="w-full py-1 px-2 rounded-md border border-emerald-500/45 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 text-[10.5px] font-semibold flex items-center justify-center gap-1"
                      >
                        <Grid3X3 className="w-3 h-3" /> Inspect Rotor CFD Mesh
                      </button>
                    )}
                  </div>
                )}
                <div className="text-[9.5px] text-[var(--text-muted)] px-0.5">
                  Preliminary parametric BEM + FEM rule screening — does not constitute formal classification society plan approval.
                </div>
              </div>
            </AccordionSection>
            )}
          </>
        )}
      </div>

      {/* Sticky Bottom Action Footer — Always Visible Without Scrolling */}
      {workflowTab === "adriti_design" && (
        <div className="shrink-0 p-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)] space-y-1.5 shadow-sm">
          {search.blocked && <p role="alert" className="text-[11px] text-amber-800 dark:text-amber-300">{search.reason}</p>}
          <button
            type="button"
            disabled={search.blocked || !!state.jobs.active}
            data-testid="propulsor-primary-design-btn"
            onClick={onSynthesize}
            className="w-full py-2 px-3 rounded-lg ms-cta-execute text-[12px] flex items-center justify-center gap-1.5 shadow-sm transition-colors disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5 stroke-[2.4]" />
            <span>{search.enabled ? (search.live ? "Start Fluent search…" : "Run offline search")
              : hasRes ? "Update & Check Propeller" : "Design & Check Propeller"}</span>
          </button>

          <div className="flex items-center gap-1.5">
            {onOpenAutoPilot && (
              <button
                type="button"
                onClick={onOpenAutoPilot}
                className="flex-1 py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center justify-center gap-1"
                title="Automatically compare propulsor families and run Stages 1 → 6"
              >
                <Sparkles className="w-3 h-3 text-emerald-500 shrink-0" />
                <span className="truncate">Auto-Screen Families</span>
              </button>
            )}
            {hasRes && (
              <button
                type="button"
                onClick={() => {
                  onInjectVof();
                  onNavigateStudio?.("selfprop");
                }}
                className="flex-1 py-1.5 px-2 rounded-md ms-cta-nav is-primary-nav text-[10.5px] flex items-center justify-center gap-1"
              >
                <Zap className="w-3 h-3 shrink-0" />
                <span className="truncate">4 · Powering →</span>
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

type RightTabId = "summary" | "curves" | "plots" | "exports";
type PlotCategoryId = "open_water" | "wake" | "cav_noise" | "pareto" | "dynamics" | "cpp";

export const PropulsorAnalytics: React.FC<{
  state: StudioState;
  inputs?: Record<string, any>;
  uiTier?: UiComplexityTier;
  layoutMode: WorkspaceLayoutMode;
  helmDeg?: number;
  pitchDeg?: number;
  onChangePitchDeg?: (deg: number) => void;
  onSelectParetoCandidate: (c: ParetoCandidate) => void;
  onRestoreWinner: () => void;
  onOpenPath: (path: string) => void;
  onUpdateNurbs: (patch: Record<string, any>) => void;
  onJitDragNurbs?: (patch: Record<string, any>) => Promise<any>;
  onExportCad: () => void;
  onBuildFluentPeriodicDomain?: () => Promise<void>;
  onBuildFullMrfDomain?: () => Promise<void>;
  onRunRansSignoff?: () => Promise<void>;
  onInspectMrfMesh?: () => void;
  onOpenReportsHub?: (tab?: ReportsSubTabId) => void;
  onBuildBladeDossier?: () => Promise<void>;
  onApplyUpgradePatch?: (patch: Record<string, any>) => void;
  onOpenAutoPilot?: () => void;
  onSynthesizeAdritiUpgrade?: () => void;
  onPinOrClearBaseline?: (clear: boolean) => void;
  onOpenCompare3D?: () => void;
  onNavigateStudio?: (s: StudioId) => void;
  rightExpanded?: boolean;
  onToggleRightExpand?: () => void;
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
}> = ({
  state,
  inputs,
  layoutMode,
  pitchDeg = 0,
  onChangePitchDeg,
  onSelectParetoCandidate,
  onRestoreWinner,
  onOpenPath,
  onUpdateNurbs,
  onJitDragNurbs,
  onExportCad,
  onBuildFluentPeriodicDomain,
  onBuildFullMrfDomain,
  onRunRansSignoff,
  onOpenReportsHub,
  onBuildBladeDossier,
  onApplyUpgradePatch,
  onSynthesizeAdritiUpgrade,
  onPinOrClearBaseline,
  onOpenCompare3D,
  onNavigateStudio,
  rightExpanded = false,
  onToggleRightExpand,
  activeSubject,
  onSelectSubject,
  workTab,
  onNavigateStage,
}) => {
  const b = state.blade;
  const activeJob = state.jobs.active;
  const lastBladeLog = [...(state.jobs.logs || [])]
    .reverse()
    .find((ln) => ln.includes("[blade]") || ln.toLowerCase().includes("bem") || ln.toLowerCase().includes("pareto"));

  const [activeTab, setActiveTab] = useState<RightTabId>("summary");
  const [curvesSubView, setCurvesSubView] = useState<"radial_3d" | "foils_2d">("radial_3d");
  const [activePlot, setActivePlot] = useState<PlotCategoryId>("open_water");
  const [radialCmpMode, setRadialCmpMode] = useState<"pitch_wake" | "circulation" | "chord">("pitch_wake");
  const [showOwBseriesOverlay, setShowOwBseriesOverlay] = useState<boolean>(true);
  const [showSignoffDetails, setShowSignoffDetails] = useState<boolean>(false);

  useEffect(() => {
    if (activeSubject === "propulsor") {
      setActiveTab("summary");
    } else if (activeSubject === "blade_sections") {
      setActiveTab("curves");
      setCurvesSubView("foils_2d");
    } else if (activeSubject === "parametric_curves") {
      setActiveTab("curves");
      setCurvesSubView("radial_3d");
    } else if (activeSubject === "propulsor_verification") {
      setActiveTab("plots");
      setActivePlot("open_water");
    }
  }, [activeSubject]);

  const cppData = useMemo(
    () => normalizeCppWorkflow(b.cpp_workflow, b.cpp_combinator, b.inputs),
    [b.cpp_workflow, b.cpp_combinator, b.inputs]
  );
  const isCppProp = String(b.inputs?.kind || inputs?.kind || "").toLowerCase() === "cpp" || cppData.available;

  useEffect(() => {
    if (!isCppProp && activePlot === "cpp") {
      setActivePlot("open_water");
    }
  }, [isCppProp, activePlot]);

  const analyticsDriftReasons = useMemo(
    () => (b.has_result ? detectPropulsorInputDrift(inputs, b.inputs) : []),
    [b.has_result, b.inputs, inputs]
  );
  const isAnalyticsStale = Boolean(
    b.pending_resynth ||
      state.provenance?.stages?.propulsor?.stale ||
      state.provenance?.stages?.blade?.stale ||
      analyticsDriftReasons.length > 0
  );

  if (activeSubject === null) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-6 text-center space-y-3">
        <div className="text-[13.5px] font-bold text-[var(--text-primary)]">No Propulsor Subject Selected</div>
        <p className="text-[11.5px] text-[var(--text-muted)] max-w-xs leading-relaxed">
          Select a propulsor item in the left tree to inspect performance KPIs, 2D blade sections, parametric NURBS curves, or open-water &amp; MRF verification plots.
        </p>
        {onSelectSubject && (
          <button
            type="button"
            onClick={() => onSelectSubject("propulsor")}
            className="px-3 py-1.5 rounded-md bg-adriti-navy text-white dark:bg-sky-600 text-[11px] font-semibold"
          >
            Inspect Propulsor Overview
          </button>
        )}
      </div>
    );
  }

  const search = b.multifidelity;
  const forecast = search?.forecast_check;
  const analyticsSr = state.commercial?.scale_regime;
  const analyticsLam = Math.max(1, Number(analyticsSr?.active_scale_ratio || state.project.scale_ratio || 1));
  const analyticsIsModel = Boolean(analyticsSr?.mode === "model" && analyticsLam > 1.02);
  const analyticsDiaM = Number(b.foil_sections_2d?.D_m ?? b.radial_nurbs?.params?.D_m ?? b.inputs?.D_m ?? 0);
  const analyticsShipDiaM =
    analyticsIsModel && analyticsDiaM > 0 && analyticsDiaM < 0.65 ? analyticsDiaM * analyticsLam : analyticsDiaM;
  const analyticsRev = String(state.provenance?.blade_hash || state.provenance?.stages?.propulsor?.hash || "live").slice(0, 8);
  const analyticsCase = state.project.hull_name || state.project.name || "Workspace";
  const analyticsRansPt = b.open_water?.rans_point || null;
  const analyticsHasCurrentRans = Boolean(analyticsRansPt?.KT != null && !isAnalyticsStale);
  const configuredFoil = String(inputs?.section_mode || b.inputs?.section_mode || "naca66_a08");
  const foilRootFamily = String(b.parametric_curves?.laws?.foil_2d?.foil_root_family || "naca66_dtmb");
  const foilTipFamily = String(b.parametric_curves?.laws?.foil_2d?.foil_tip_family || configuredFoil);
  const synthesizedFoilFamily = String(b.foil_sections_2d?.foil_family || b.inputs?.section_mode || "naca66_a08");
  const foilStackOutOfSync = Boolean(
    isAnalyticsStale ||
      (inputs?.section_mode &&
        b.inputs?.section_mode &&
        String(inputs.section_mode) !== String(b.inputs.section_mode))
  );
  if (!b.has_result) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-6 text-center space-y-3">
        <div className="w-12 h-12 rounded-2xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center">
          {activeJob ? <Loader2 className="w-6 h-6 text-amber-500 animate-spin" /> : <Sparkles className="w-6 h-6 text-amber-500" />}
        </div>
        <div className="text-[14px] font-bold text-[var(--text-primary)]">
          {activeJob ? activeJob.title : state.project?.hull_loaded ? "Ready to Design Your Propeller" : "Ready for Standalone Propulsor Design"}
        </div>
        {activeJob && lastBladeLog ? (
          <div className="px-3 py-1.5 rounded-lg bg-sky-500/12 border border-sky-500/30 font-mono text-[11px] text-[var(--text-secondary)] max-w-sm">
            {lastBladeLog}
          </div>
        ) : (
          <p className="text-[12px] text-[var(--text-muted)] max-w-xs leading-relaxed">
            {state.project?.hull_loaded
              ? "Review the vessel targets on the left and click "
              : "No hull required — enter standalone operating targets or import a blade on the left, then click "}
            <strong className="text-[var(--text-primary)]">Design &amp; Check Propeller</strong> to generate the 3D rotor,
            check cavitation, noise, and blade strength, and prepare CAD &amp; Ansys Fluent exports.
          </p>
        )}
      </div>
    );
  }

  // Full-Screen Quad Charts Layout Mode
  if (layoutMode === "quad_analytics") {
    return (
      <div className="h-full overflow-y-auto p-4 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <StatusBadge
              text={isAnalyticsStale ? "STALE (Re-check)" : search?.enabled ? "SCREENING" : formatPropulsorStatusPill(b)}
              tone={!isAnalyticsStale && b.converged && !search?.enabled ? "good" : "warn"}
            />
            <span className="text-[12.5px] font-semibold text-[var(--text-primary)] truncate">{b.headline}</span>
          </div>
          {b.cad_files?.html && (
            <button
              type="button"
              onClick={() => onOpenPath(b.cad_files!.html)}
              className="px-3 py-1 rounded-lg bg-adriti-navy text-white dark:bg-sky-600 text-[11px] font-semibold flex items-center gap-1 shrink-0"
            >
              <ArrowUpRight className="w-3.5 h-3.5" /> Open Full Report
            </button>
          )}
        </div>

        <PlainKpiSummaryGrid state={state} />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div className="h-[290px]">
            <ClickableParetoChart
              candidates={b.pareto?.candidates || []}
              pulseLimit={b.pareto?.pulse_limit_kPa || 2.5}
              activeCandidateId={b.active_candidate_id || "CERTIFIED_WINNER"}
              onSelectCandidate={onSelectParetoCandidate}
              onRestoreWinner={onRestoreWinner}
            />
          </div>
          <div className="h-[290px]">
            <CavityPolarChart backData={b.cavity_polar_back} faceData={b.cavity_polar_face} />
          </div>
          <div className="h-[280px]">
            <URNSpectrumChart urn={b.urn} />
          </div>
          <div className="h-[280px]">
            <CampbellDiagramChart campbell={b.campbell} />
          </div>
        </div>
      </div>
    );
  }

  const tabHelp: Record<RightTabId, [string, string]> = {
    summary: ["s3_operating_point", "Propulsor Summary & KPIs"],
    curves: ["s3_analytics_nurbs", "Interactive Blade Shape Curves & 2D Foils"],
    plots: ["s3_analytics_plots", "Propulsor Performance Plots"],
    exports: ["s3_analytics_cad_openusd", "CAD, Ansys Fluent & Report Exports"],
  };

  const cleanKpiRows = (b.kpi_rows || [])
    .filter((r) => !/openusd|\.usda|\.usdc/i.test(`${r.metric} ${r.value}`))
    .map((r) => ({
      metric: String(r.metric || "").replace(/Fidget SDF/gi, "Clash Check").replace(/SMLib/gi, "").replace(/pymoo\s*/gi, "").trim(),
      value: String(r.value || "").replace(/Fidget SDF/gi, "Clash Check").replace(/SMLib/gi, "").replace(/pymoo\s*/gi, "").trim(),
    }));

  const plotPills: Array<{ id: PlotCategoryId; label: string }> = [
    { id: "open_water", label: "Open-Water" },
    ...(b.wake_vs_openwater?.available ? [{ id: "wake" as const, label: "Wake Match" }] : []),
    { id: "cav_noise", label: "Cavitation & Noise" },
    { id: "pareto", label: "Trade-Offs" },
    { id: "dynamics", label: "Resonance & Steering" },
    ...(isCppProp ? [{ id: "cpp" as const, label: "CPP & Servo" }] : []),
  ];

  return (
    <div
      data-help-id={tabHelp[activeTab][0]}
      data-help-label={tabHelp[activeTab][1]}
      onPointerDown={(e) => syncHelpEvent(e, tabHelp[activeTab][0], tabHelp[activeTab][1])}
      className="h-full flex flex-col overflow-hidden studio-pane"
    >
      {/* Single-Row Clean Top Tab Header (Zero Duplicate Report Strip!) */}
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex items-center justify-between gap-2 shrink-0">
        <div className="grid grid-cols-4 gap-0.5 bg-[var(--bg-card)] p-0.5 rounded-lg border border-[var(--border-subtle)] text-[11px] font-bold flex-1">
          {(
            [
              { id: "summary", label: "Summary" },
              { id: "curves", label: "Shape" },
              { id: "plots", label: "Plots" },
              { id: "exports", label: "Exports" },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              data-testid={`propulsor-tab-${t.id}`}
              onClick={() => {
                setActiveTab(t.id);
                syncHelpPanel(tabHelp[t.id][0], tabHelp[t.id][1]);
              }}
              className={`py-1 px-1.5 rounded-md text-center transition-colors truncate ${
                activeTab === t.id
                  ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {activeSubject && activeSubject in PROPULSOR_SUBJECT_META && (
            <span className="hidden md:inline-flex px-1.5 py-0.5 rounded bg-sky-500/12 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-semibold">
              {activeSubject === "propulsor_verification"
                ? "Open-Water & MRF"
                : PROPULSOR_SUBJECT_META[activeSubject]?.title.split(" ")[0]}
              {workTab ? ` · ${workTab}` : ""}
            </span>
          )}
          {onToggleRightExpand && (
            <button
              type="button"
              onClick={onToggleRightExpand}
              aria-label={rightExpanded ? "Restore compact results panel" : "Widen results panel for charts"}
              title={rightExpanded ? "Restore compact results panel" : "Widen results panel for charts"}
              className="p-1 rounded hover:bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              {rightExpanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            </button>
          )}
          <HelpIconButton topicId={tabHelp[activeTab][0]} label={tabHelp[activeTab][1]} />
        </div>
      </div>

      {/* Focused Single-View Tab Body */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {isAnalyticsStale && (
          <div
            role="status"
            className="rounded-lg border border-amber-500/45 bg-amber-500/12 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-300 flex items-center justify-between gap-2"
          >
            <span>
              <strong>STALE (Re-check):</strong>{" "}
              {analyticsDriftReasons.length > 0
                ? analyticsDriftReasons.slice(0, 4).join(" · ")
                : "Propulsor inputs changed since last synthesis."}{" "}
              Click <strong>Update &amp; Check Propeller</strong> to refresh geometry, rule compliance &amp; plots.
            </span>
          </div>
        )}
        {activeJob && (
          <div className="rounded-lg border border-amber-500/45 bg-amber-500/10 px-3 py-2 flex items-center gap-2 text-[11.5px]">
            <Loader2 className="w-4 h-4 text-amber-500 animate-spin shrink-0" />
            <div className="truncate">
              <span className="font-bold text-[var(--text-primary)]">{activeJob.title}</span>
              {lastBladeLog && <span className="ml-2 font-mono text-[10.5px] text-[var(--text-secondary)]">{lastBladeLog}</span>}
            </div>
          </div>
        )}

        {/* TAB 1: SUMMARY — 5 Plain-Language Pass/Fail KPIs + Actionable Next Steps */}
        {activeTab === "summary" && (
          <div className="space-y-3">
            {/* Compact Status & Headline Card */}
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2.5 space-y-1.5 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5 min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5" title={b.status_pill === "CERTIFIED" ? "5-gate BEM + FEM screening pass (not formal class approval or 3D RANS sign-off)" : undefined}>
                    <StatusBadge
                      text={isAnalyticsStale ? "STALE (Re-check)" : search?.enabled ? "SCREENING" : formatPropulsorStatusPill(b)}
                      tone={!isAnalyticsStale && b.converged && !search?.enabled ? "good" : "warn"}
                    />
                    <span
                      className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                        analyticsHasCurrentRans
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35"
                          : "bg-sky-500/12 text-sky-700 dark:text-sky-300 border border-sky-500/30"
                      }`}
                    >
                      {analyticsHasCurrentRans ? "RANS SIGNED" : "ESTIMATE (BEM+FEM)"}
                    </span>
                    <ProvenanceBadge info={resolveStageProvenance(state, "propulsor")} compact />
                  </div>
                  {b.headline && (
                    <div className="text-[11.5px] font-semibold text-[var(--text-primary)] break-words" title={b.headline}>
                      {b.headline}
                    </div>
                  )}
                </div>
                {onOpenCompare3D && (
                  <button
                    type="button"
                    onClick={onOpenCompare3D}
                    className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[10.5px] font-bold flex items-center gap-1 shrink-0"
                  >
                    <Columns2 className="w-3 h-3" /> Compare 3D
                  </button>
                )}
              </div>
              <div className="pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[9.5px] font-mono text-[var(--text-muted)]">
                <span>
                  Case: {analyticsCase} · Rev {analyticsRev} · {analyticsIsModel ? `Model 1:${analyticsLam.toFixed(0)} · D=${analyticsDiaM.toFixed(3)} m (Ship ${analyticsShipDiaM.toFixed(3)} m)` : `1:1 Ship · D=${analyticsDiaM.toFixed(3)} m`}
                </span>
                <span className="font-sans">
                  Scope: {analyticsHasCurrentRans ? "3D MRF RANS + 5-Gate BEM/FEM" : "Automated 5-Gate BEM+FEM Screening (not formal class approval)"}
                </span>
              </div>
            </div>

            {search?.enabled && <section className="border border-[var(--line)] rounded-md p-3 text-[12px] text-[var(--ink)] space-y-1.5">
              <b>{search.fidelity_label}</b>
              <p>{search.n_lf_evaluated} BEM samples · {search.proxy_evaluations} viscous estimates
                {" · "}{search.live_cfd_count} Fluent evaluations</p>
              {forecast && forecast.count > 0 && (
                <p className="text-[var(--muted)]">
                  {forecast.count} adaptive forecasts
                  {forecast.rmse_kW != null && " · RMSE " + Number(forecast.rmse_kW.toPrecision(4)) + " kW"}
                  {forecast.coverage != null && " · nominal 90% interval coverage " + Math.round(100 * forecast.coverage) + "%"}
                </p>
              )}
              <p>{search.validation_scope}</p>
              <p className="font-semibold">{search.recommendation}</p>
            </section>}
            {/* 5 Scannable Pass/Fail Headline KPI Cards */}
            <PlainKpiSummaryGrid state={state} />

            {/* Conditional Alert: Recommended System Fix */}
            <CompactUpgradeAdvisorCard
              upgrade={b.recommended_system_upgrade}
              onApply={onApplyUpgradePatch ? (p) => onApplyUpgradePatch(p || {}) : undefined}
            />

            {/* Conditional Retrofit Comparison Card (renders when a client baseline exists or is freshly imported) */}
            {(state.commercial?.propeller_benchmark?.has_client_comparison ||
              state.commercial?.propeller_benchmark?.is_client_currently_loaded) &&
              onApplyUpgradePatch &&
              onSynthesizeAdritiUpgrade &&
              onPinOrClearBaseline && (
                <PropellerBenchmarkAndUpsideCard
                  state={state}
                  onApplyUpgradePatch={onApplyUpgradePatch}
                  onSynthesizeAdritiUpgrade={onSynthesizeAdritiUpgrade}
                  onPinOrClearBaseline={onPinOrClearBaseline}
                  onOpenCompare3D={onOpenCompare3D}
                />
              )}

            {/* Conditional Screened Propulsor Families List (Compact & Readable + Modal) */}
            <CompactArchitectureList
              tournament={b.architecture_tournament}
              activeDiameterM={b.radial_nurbs?.params?.D_m ?? b.inputs?.D_m ?? inputs?.D_m ?? null}
              activeShaftCount={b.inputs?.n_propellers ?? inputs?.n_propellers ?? null}
              onApplyCandidate={onApplyUpgradePatch}
            />

            {/* Guided Quick Actions Row */}
            <div className="grid grid-cols-3 gap-1.5 text-[11px] font-semibold">
              <button
                type="button"
                onClick={() => setActiveTab("curves")}
                className="py-2 px-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] text-center"
              >
                Shape Blade →
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("exports")}
                className="py-2 px-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] text-center"
              >
                CAD &amp; Fluent →
              </button>
              {onNavigateStudio && (
                <button
                  type="button"
                  onClick={() => onNavigateStudio("selfprop")}
                  className="py-2 px-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold flex items-center justify-center gap-1"
                >
                  <span>Powering</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>

            {/* Collapsible Detailed Sign-Off & 10-Stage Engineering Audit */}
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] overflow-hidden">
              <button
                type="button"
                onClick={() => setShowSignoffDetails((v) => !v)}
                className="w-full px-3 py-2 flex items-center justify-between text-[11px] font-bold text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              >
                <span className="flex items-center gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                  <span>Detailed Engineering Sign-Off &amp; Audit Table</span>
                </span>
                {showSignoffDetails ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              </button>

              {showSignoffDetails && (
                <div className="px-3 pb-3 pt-1 border-t border-[var(--border-subtle)] space-y-2.5 text-[11px]">
                  <div className="divide-y divide-[var(--border-subtle)]/60">
                    {cleanKpiRows.map((r) => (
                      <div key={r.metric} className="flex justify-between gap-3 py-1.5">
                        <span className="text-[var(--text-muted)]">{r.metric}</span>
                        <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                      </div>
                    ))}
                  </div>

                  {Array.isArray(b.design_procedure_stages) && b.design_procedure_stages.length > 0 && (
                    <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                        10-Stage Design Verification Log
                      </div>
                      {b.design_procedure_stages.slice(0, 10).map((st, idx) => {
                        const stageStatus = String(st.status ?? "").trim().toUpperCase();
                        const isPass = stageStatus === "PASS" || stageStatus === "PASSED";
                        return (
                          <div key={idx} className="flex items-center justify-between gap-2 py-1 text-[10.5px]">
                            <span className="truncate text-[var(--text-primary)]">
                              <span className="font-mono text-sky-600 dark:text-sky-400 mr-1.5">
                                {String(st.stage ?? idx + 1).padStart(2, "0")}
                              </span>
                              {sanitizeVisibleEnvelopeText(String(st.title || ""))}
                            </span>
                            <span
                              className={`px-1.5 py-0.2 rounded font-mono text-[9px] font-bold shrink-0 ${
                                isPass
                                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                  : "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                              }`}
                            >
                              {isPass ? "PASS" : stageStatus || "NO DATA"}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 2: SHAPE CURVES — Live <50ms 3D Radial Curve Dragging + 2D Foil Stack */}
        {activeTab === "curves" && (
          <div className="space-y-3">
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1.5 ms-ref-stack text-[10.5px]">
              <span className="text-[var(--text-secondary)]">
                <strong className="text-[var(--text-primary)]">Review &amp; Live Curve Preview:</strong> Drag NURBS control points or inspect 2D foil stations.
              </span>
              <div className="ms-ref-stack-actions">
                <button
                  type="button"
                  onClick={() => {
                    onNavigateStage?.("propulsor", "parametric_curves");
                    onSelectSubject?.("parametric_curves");
                    switchPropulsorWorkbenchTab("Design");
                  }}
                  className="px-2 py-0.5 rounded ms-cta-nav text-[10px]"
                >
                  Edit Parametric Ratios &amp; Optimize in Design →
                </button>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[11px] font-semibold">
              <button
                type="button"
                onClick={() => setCurvesSubView("radial_3d")}
                className={`py-1 rounded-md transition-colors ${
                  curvesSubView === "radial_3d"
                    ? "bg-amber-500 text-slate-950 font-bold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Interactive 3D Curves
              </button>
              <button
                type="button"
                onClick={() => setCurvesSubView("foils_2d")}
                className={`py-1 rounded-md transition-colors ${
                  curvesSubView === "foils_2d"
                    ? "bg-adriti-navy text-white dark:bg-sky-600 font-bold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                2D Foil Sections &amp; Table
              </button>
            </div>

            {curvesSubView === "radial_3d" ? (
              <RadialNurbsEditorChart
                nurbs={b.radial_nurbs}
                sdfAudit={b.sdf_audit}
                onUpdateNurbs={onUpdateNurbs}
                onJitDragNurbs={onJitDragNurbs}
                onExportCad={onExportCad}
              />
            ) : (
              <div className="space-y-3">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2 text-[10px] space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-[var(--text-primary)]">
                      2D Section Stack Provenance &amp; Active Scale
                    </span>
                    <span
                      className={`px-1.5 py-0.5 rounded font-mono text-[9px] font-bold ${
                        foilStackOutOfSync
                          ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                          : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      }`}
                    >
                      {foilStackOutOfSync ? "STALE / PENDING SYNTHESIS" : "MATCHED TO ACTIVE BLADE"}
                    </span>
                  </div>
                  <div className="font-mono text-[var(--text-secondary)] break-words">
                    Synthesized Stack: <b>{synthesizedFoilFamily}</b> · Configured Tip Family: <b>{configuredFoil}</b> · Root→Tip Blend: <b>{foilRootFamily} → {foilTipFamily}</b>
                  </div>
                  <div className="font-mono text-[var(--text-muted)]">
                    Table units (`Thick mm`): {analyticsIsModel ? `Model 1:${analyticsLam.toFixed(0)} · D = ${analyticsDiaM.toFixed(3)} m (Ship equiv. D = ${analyticsShipDiaM.toFixed(3)} m)` : `1:1 Ship · D = ${analyticsDiaM.toFixed(3)} m`} · Rev {analyticsRev}
                  </div>
                </div>
                <FoilSectionStackChart foilData={b.foil_sections_2d} />
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] overflow-x-auto">
                  <table className="w-full text-[11px] font-mono tabular-nums">
                    <thead className="bg-[var(--bg-card)] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                      <tr>
                        {["r/R", "c/D", "P/D", "Pitch °", "Skew °", "Thick mm", "Camber"].map((h) => (
                          <th key={h} className="px-2 py-1.5 text-right first:text-left font-semibold">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]/50">
                      {(b.stations || []).map((st, idx) => (
                        <tr key={idx} className="hover:bg-[var(--bg-hover)]">
                          <td className="px-2 py-1 text-left font-bold">{st.r_over_R.toFixed(2)}</td>
                          <td className="px-2 py-1 text-right">{st.c_over_D.toFixed(3)}</td>
                          <td className="px-2 py-1 text-right">{st.P_over_D.toFixed(3)}</td>
                          <td className="px-2 py-1 text-right">{st.phi_deg.toFixed(1)}</td>
                          <td className="px-2 py-1 text-right">{st.skew_deg.toFixed(1)}</td>
                          <td className="px-2 py-1 text-right">{st.t_max_mm.toFixed(1)}</td>
                          <td className="px-2 py-1 text-right">{st.f_over_c.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 3: PLOTS — Single Active Chart Selector (No 7-Chart Vertical Scroll Wall!) */}
        {activeTab === "plots" && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[10.5px] font-semibold">
              {plotPills.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setActivePlot(p.id)}
                  className={`px-2.5 py-1 rounded-md transition-colors ${
                    activePlot === p.id
                      ? "bg-adriti-navy text-white dark:bg-sky-600 font-bold shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>

            {/* 1. Open-Water Characteristics */}
            {activePlot === "open_water" && b.open_water && b.open_water.J.length > 1 && (
              <div className="space-y-2.5">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[10px] space-y-0.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-[var(--text-primary)]">
                      Open-Water Method: Synthesized 3D BEM Curve (ESTIMATE)
                      {analyticsRansPt ? (analyticsHasCurrentRans ? " + Fluent 3D MRF (RANS SIGNED)" : " + Fluent MRF (STALE)") : ""}
                    </span>
                    <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
                      {analyticsCase} · Rev {analyticsRev} · D={analyticsDiaM.toFixed(3)} m
                    </span>
                  </div>
                  <div className="text-[var(--text-muted)]">
                    {analyticsHasCurrentRans
                      ? `3D MRF RANS point current at J=${Number(analyticsRansPt!.J).toFixed(3)} (η₀=${(Number(analyticsRansPt!.eta_0) * 100).toFixed(1)}%).`
                      : analyticsRansPt
                      ? "3D MRF RANS point is stale relative to current inputs — re-run MRF verification to re-sign."
                      : "No 3D MRF Fluent CFD point run yet — curve & η₀ shown are automated 3D BEM estimates."}
                  </div>
                </div>
                {b.open_water.bseries_curve && (
                  <div className="flex items-center justify-between px-1 text-[10.5px]">
                    <span className="text-[var(--text-muted)] truncate">
                      Reference: {b.open_water.bseries_curve.label}
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowOwBseriesOverlay((v) => !v)}
                      className={`px-2 py-0.5 rounded border text-[10px] font-bold ${
                        showOwBseriesOverlay
                          ? "border-sky-500/50 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                          : "border-[var(--border-subtle)] bg-[var(--bg-card)] text-[var(--text-muted)]"
                      }`}
                    >
                      {showOwBseriesOverlay ? "✓ Reference Overlaid" : "+ Overlay Reference"}
                    </button>
                  </div>
                )}
                <div className="h-[290px]">
                  <MultiCurveChart
                    title="Open-Water Performance Curves — Thrust (K_T), Torque (10·K_Q) & Efficiency (η₀)"
                    xLabel="Advance Ratio J = V_A / (n·D)"
                    yLabel="K_T / 10·K_Q / η₀"
                    helpTopicId="s3_openwater_mrf_signoff"
                    xValues={b.open_water.J}
                    series={[
                      { name: "Thrust K_T", values: b.open_water.KT, color: "#0284c7" },
                      { name: "Torque 10·K_Q", values: b.open_water.KQ10, color: "#d97706" },
                      { name: "Efficiency η₀", values: b.open_water.eta_0, color: "#10b981" },
                      ...(showOwBseriesOverlay &&
                      b.open_water.bseries_curve &&
                      b.open_water.bseries_curve.J.length === b.open_water.J.length
                        ? [
                            { name: "Ref K_T", values: b.open_water.bseries_curve.KT, color: "#64748b", dashed: true },
                            { name: "Ref η₀", values: b.open_water.bseries_curve.eta_0, color: "#0d9488", dashed: true },
                          ]
                        : []),
                    ]}
                    overlayCurves={
                      b.open_water.rans_curve && b.open_water.rans_curve.J.length > 0
                        ? [
                            { name: "Fluent K_T", xValues: b.open_water.rans_curve.J, values: b.open_water.rans_curve.KT, color: "#0369a1" },
                            { name: "Fluent η₀", xValues: b.open_water.rans_curve.J, values: b.open_water.rans_curve.eta_0, color: "#047857" },
                          ]
                        : undefined
                    }
                  />
                </div>
              </div>
            )}

            {/* 2. Wake Adaptation Comparison */}
            {activePlot === "wake" && b.wake_vs_openwater?.available && b.wake_vs_openwater.radial_profiles && (
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[12px] font-bold text-[var(--text-primary)]">
                    Wake-Adapted Blade vs. Standard Open-Water Blade
                  </span>
                  <div className="flex items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded border border-[var(--border-subtle)] text-[10px] font-bold">
                    {[
                      { id: "pitch_wake", label: "Pitch & Wake" },
                      { id: "circulation", label: "Blade Load" },
                      { id: "chord", label: "Chord" },
                    ].map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setRadialCmpMode(m.id as "pitch_wake" | "circulation" | "chord")}
                        className={`px-2 py-0.5 rounded ${
                          radialCmpMode === m.id ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="h-[275px]">
                  <MultiCurveChart
                    title={
                      radialCmpMode === "pitch_wake"
                        ? "Radial Pitch P/D Matched to Hull Wake"
                        : radialCmpMode === "circulation"
                        ? "Radial Blade Loading in Hull Wake"
                        : "Expanded Blade Chord Distribution c/D"
                    }
                    xLabel="Normalized Radius r/R"
                    yLabel={radialCmpMode === "pitch_wake" ? "P/D & Wake w(r)" : radialCmpMode === "circulation" ? "100·G(r)" : "c/D"}
                    xValues={b.wake_vs_openwater.radial_profiles.r_over_R}
                    series={
                      radialCmpMode === "pitch_wake"
                        ? [
                            { name: "Wake-Adapted P/D", values: b.wake_vs_openwater.radial_profiles.P_D_adriti, color: "#10b981" },
                            { name: "Standard P/D", values: b.wake_vs_openwater.radial_profiles.P_D_openwater, color: "#64748b", dashed: true },
                            { name: "Hull Wake w(r)", values: b.wake_vs_openwater.radial_profiles.wake_w_r, color: "#0284c7", dashed: true },
                          ]
                        : radialCmpMode === "circulation"
                        ? [
                            { name: "Wake-Adapted Load", values: b.wake_vs_openwater.radial_profiles.G100_adriti, color: "#10b981" },
                            { name: "Standard Load", values: b.wake_vs_openwater.radial_profiles.G100_openwater_in_wake, color: "#d97706", dashed: true },
                          ]
                        : [
                            { name: "Wake-Adapted c/D", values: b.wake_vs_openwater.radial_profiles.c_D_adriti, color: "#0284c7" },
                            { name: "Standard c/D", values: b.wake_vs_openwater.radial_profiles.c_D_openwater, color: "#64748b", dashed: true },
                          ]
                    }
                  />
                </div>
              </div>
            )}

            {/* 3. Cavitation & Underwater Noise */}
            {activePlot === "cav_noise" && (
              <div className="space-y-3">
                <div className="h-[280px]">
                  <CavityPolarChart backData={b.cavity_polar_back} faceData={b.cavity_polar_face} />
                </div>
                <div className="h-[260px]">
                  <URNSpectrumChart urn={b.urn} />
                </div>
              </div>
            )}

            {/* 4. Multi-Objective Trade-Offs (Clickable Pareto) */}
            {activePlot === "pareto" && (
              <div className="h-[310px]">
                <ClickableParetoChart
                  candidates={b.pareto?.candidates || []}
                  pulseLimit={b.pareto?.pulse_limit_kPa || 2.5}
                  activeCandidateId={b.active_candidate_id || "CERTIFIED_WINNER"}
                  onSelectCandidate={onSelectParetoCandidate}
                  onRestoreWinner={onRestoreWinner}
                />
              </div>
            )}

            {/* 5. Resonance, Rudder & Bollard */}
            {activePlot === "dynamics" && (
              <div className="space-y-3">
                <div className="h-[275px]">
                  <CampbellDiagramChart campbell={b.campbell} />
                </div>
                {b.rudder?.enabled && b.rudder?.polar && (
                  <div className="h-[255px]">
                    <MultiCurveChart
                      title="Rudder Steering Force & Torque (±35° Helm)"
                      xLabel="Helm Angle [deg]"
                      yLabel="Force [kN] / Torque [kN·m]"
                      xValues={b.rudder.polar.helm_deg}
                      series={[
                        { name: "Side Force [kN]", values: b.rudder.polar.Fy_kN, color: "#0284c7" },
                        { name: "Stock Torque [kN·m]", values: b.rudder.polar.Q_total_kNm, color: "#d97706" },
                      ]}
                    />
                  </div>
                )}
                {b.bollard?.enabled && b.bollard?.trial_curve && (
                  <div className="h-[245px]">
                    <MultiCurveChart
                      title={`Static Bollard Pull — ${Number(b.bollard.bollard_pull_tonnes).toFixed(1)} tonnes`}
                      xLabel="Shaft Power [kW]"
                      yLabel="Pull [tonnes]"
                      xValues={b.bollard.trial_curve.P_D_total_kW}
                      series={[
                        { name: "Ahead Pull [t]", values: b.bollard.trial_curve.ahead_pull_tonnes, color: "#0284c7" },
                        { name: "Astern Pull [t]", values: b.bollard.trial_curve.astern_pull_tonnes, color: "#f59e0b", dashed: true },
                      ]}
                    />
                  </div>
                )}
              </div>
            )}

            {/* 6. CPP Combinator, Blade Clearance & Servo */}
            {activePlot === "cpp" && isCppProp && (
              <div className="space-y-3">
                {onChangePitchDeg && (
                  <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/8 p-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="font-bold text-[var(--text-primary)]">3D Blade Pitch Angle Δφ</span>
                    <div className="flex items-center gap-2 flex-1 min-w-[200px]">
                      <input
                        type="range"
                        aria-label="CPP pitch slider"
                        min={Number(inputs?.cpp_astern_max_deg ?? -26)}
                        max={Number(inputs?.cpp_ahead_max_deg ?? 35)}
                        step={0.5}
                        value={pitchDeg}
                        onChange={(e) => onChangePitchDeg(parseFloat(e.target.value) || 0)}
                        className="flex-1 accent-emerald-600 cursor-pointer"
                      />
                      <input
                        type="number"
                        aria-label="CPP pitch angle degrees"
                        step="any"
                        min={-45}
                        max={45}
                        value={Number(pitchDeg.toFixed(2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v)) {
                            onChangePitchDeg(Math.min(45, Math.max(-45, v)));
                          }
                        }}
                        className="w-16 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-right font-mono text-[11px]"
                      />
                      <span className="text-[10.5px] font-mono text-[var(--text-muted)]">°</span>
                      <button
                        type="button"
                        onClick={() => onChangePitchDeg(0)}
                        className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
                      >
                        Reset (0°)
                      </button>
                    </div>
                  </div>
                )}
                {cppData.available ? (
                  <>
                    <ScorecardGrid tiles={cppData.scorecards} helpTopicId="s3_cpp_combinator_servo" />
                    <CppCombinatorChart cpp={cppData} pitchDeg={pitchDeg} onSelectPitchDeg={onChangePitchDeg} />
                    <CppSpindleClearanceChart cpp={cppData} pitchDeg={pitchDeg} onSelectPitchDeg={onChangePitchDeg} />
                    <CppEngineEnvelopeChart cpp={cppData} />
                  </>
                ) : (
                  <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 text-[12px] text-[var(--text-secondary)]">
                    Click <strong>Update &amp; Check Propeller</strong> on the left to compute the CPP mission schedule,
                    blade-passing clearance, and hydraulic servo sizing.
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 4: EXPORTS — Cleanly Grouped Production CAD, Ansys Fluent & Report Cards */}
        {activeTab === "exports" && (
          <GroupedDeliverablesPanel
            state={state}
            onExportCad={onExportCad}
            onBuildFluentPeriodicDomain={onBuildFluentPeriodicDomain}
            onBuildFullMrfDomain={onBuildFullMrfDomain}
            onRunRansSignoff={onRunRansSignoff}
            onOpenPath={onOpenPath}
            onOpenReportsHub={onOpenReportsHub}
            onBuildBladeDossier={onBuildBladeDossier}
          />
        )}
      </div>
    </div>
  );
};
