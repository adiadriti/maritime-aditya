import React, { useState } from "react";
import {
  Award,
  CheckCircle2,
  Columns2,
  FileSpreadsheet,
  FolderOpen,
  Gauge,
  Leaf,
  Loader2,
  PinOff,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Upload,
  Zap,
} from "lucide-react";
import { StudioState, UiComplexityTier } from "../../types";
import {
  HelpIconButton,
  MicroNumberInput,
  MicroSelect,
  ProvenanceBadge,
  renderKpiLabel,
  resolveStageProvenance,
  syncHelpEvent,
} from "../ui/Primitives";

export interface PropulsorRegimeDisplay {
  isModel: boolean;
  lam: number;
  theirLabel: string;
  ourLabel: string;
  theirSpecs: string;
  ourSpecs: string;
  qualSpecs: string;
  powerUnit: "W" | "kW";
  powerTitle: string;
  powerCutTitle: string;
  pTheirs: number;
  pOurs: number;
  pSaved: number;
  effGainNum: number;
  fuelSavedNum: number;
  pulseRedNum: number;
  eriImproved: boolean;
  effTitle: string;
  fuelTitle: string;
  pSavedAbsFmt: string;
  pRangeFmt: string;
  effGainFmt: string;
  fuelCutFmt: string;
  co2CutFmt: string;
  pulseDeltaFmt: string;
  formatLadderRung: (r: { rung: number; label: string; eta_pct: number; power_kw: number; tag: string }) => {
    label: string;
    powerFmt: string;
    tag: string;
  };
  formatWhatIfPowerCut: (up: { eta_target_pct: number; extra_power_cut_fmt: string }) => string;
}

export function resolvePropulsorRegimeDisplay(
  state: StudioState,
  beforeSceneD_m?: number | null,
  afterSceneD_m?: number | null
): PropulsorRegimeDisplay {
  const sr = state.commercial?.scale_regime;
  const pb = state.commercial?.propeller_benchmark;
  const b = state.blade;
  const lam = Math.max(Number(sr?.design_scale_ratio || sr?.active_scale_ratio || 1), 1);
  const shipLm = Number(sr?.ship?.L_m || 0);
  const modelLm = Number(sr?.model?.L_m || 0);
  const isModel = Boolean(sr?.mode === "model" && lam > 1.02);
  const midD =
    lam > 1.02 && shipLm > 10 ? Math.max(0.55, 0.035 * Math.sqrt(Math.max(modelLm, 0.4) * Math.max(shipLm, 5))) : 0.65;

  const toRegimeD = (rawD: number): number => {
    if (!Number.isFinite(rawD) || rawD <= 0 || lam <= 1.02) return rawD;
    if (isModel) {
      return rawD >= midD ? rawD / lam : rawD;
    }
    return rawD < midD ? rawD * lam : rawD;
  };

  const fmtD = (d: number): string => {
    if (!Number.isFinite(d) || d <= 0) return "—";
    return d < 1 ? d.toFixed(3) : d.toFixed(2);
  };

  const rawAfterD = Number(afterSceneD_m || b?.inputs?.D_m || pb?.D_ship_m || 0);
  let rawBeforeD = Number(beforeSceneD_m || pb?.pinned_client_summary?.D_m || 0);
  if (rawBeforeD > 0 && rawAfterD > 0 && Math.abs(toRegimeD(rawBeforeD) - toRegimeD(rawAfterD)) < 0.005 * (isModel ? 1 : lam)) {
    // Avoid 2-decimal vs 3-decimal rounding jitter when client & synthesized blades share identical diameter
    rawBeforeD = rawAfterD;
  }

  const normalizeDiamText = (txt: string | undefined, exactRawD?: number): string => {
    if (!txt) return "";
    return txt.replace(/D=\s*([0-9]+(?:\.[0-9]+)?)\s*m\b/g, (_m, g1) => {
      const parsed = parseFloat(g1);
      const useRaw = exactRawD && exactRawD > 0 ? exactRawD : parsed;
      return `D=${fmtD(toRegimeD(useRaw))} m`;
    });
  };

  const etaOurs = Math.max(Number(pb?.eta_ours_pct || pb?.qualification?.eta_0_pct || 70), 5);
  const etaTheirs = Math.max(Number(pb?.eta_theirs_pct || etaOurs), 5);

  let powerUnit: "W" | "kW" = "kW";
  let pOurs = Number(pb?.pb_ours_kw || 0);
  let pTheirs = Number(pb?.pb_theirs_kw || 0);
  let pSaved = Number(pb?.power_saved_kw ?? pTheirs - pOurs);

  if (isModel) {
    let pOursW = 0;
    // A matched-thrust B-series study may solve a different shaft RPM.
    // Use the selected design's operating-point power for client comparisons.
    const pwrTile = b?.scorecards?.find((s) => s.id === "power" || /P_D|Power/i.test(s.label));
    const power = String(pwrTile?.value || "").replace(/,/g, "").match(/([0-9]+(?:\.[0-9]+)?)\s*(MW|kW|W)\b/);
    if (power) pOursW = Number(power[1]) * (power[2] === "MW" ? 1e6 : power[2] === "kW" ? 1e3 : 1);
    if (!(pOursW > 0)) {
      const shipRefKw = Number(sr?.ship?.P_D_kW || pb?.pb_ours_kw || 0);
      pOursW = shipRefKw > 0 ? (shipRefKw * 1000) / (Math.pow(lam, 3.5) * 1.0259) : 0;
    }
    if (pOursW >= 1000) {
      powerUnit = "kW";
      pOurs = pOursW / 1000;
    } else {
      powerUnit = "W";
      pOurs = pOursW;
    }
    pTheirs = pOurs * (etaOurs / etaTheirs);
    pSaved = pTheirs - pOurs;
  }

  const pSavedAbsFmt =
    pSaved >= 0 ? `-${pSaved.toFixed(1)} ${powerUnit}` : `+${Math.abs(pSaved).toFixed(1)} ${powerUnit}`;
  const pRangeFmt = `${pTheirs.toFixed(1)} → ${pOurs.toFixed(1)} ${powerUnit}`;

  const effGainNum = Number(pb?.efficiency_gain_rel_pct || 0);
  const effGainFmt = `${effGainNum >= 0 ? "+" : ""}${effGainNum.toFixed(1)}%`;

  const fuelSavedNum = Number(pb?.fuel_saved_t_d || 0);
  const fuelCutFmt =
    fuelSavedNum >= 0 ? `-${fuelSavedNum.toFixed(2)} t/day` : `+${Math.abs(fuelSavedNum).toFixed(2)} t/day`;

  const co2SavedNum = Number(pb?.co2_saved_t_yr || 0);
  const co2CutFmt =
    co2SavedNum >= 0 ? `-${co2SavedNum.toFixed(1)} tCO₂/yr` : `+${Math.abs(co2SavedNum).toFixed(1)} tCO₂/yr`;

  const pulseRedNum = Number(pb?.pulse_reduction_pct || 0);
  const pulseDeltaFmt = pb?.pulse_reduction_pct == null ? "—" :
    pulseRedNum >= 0 ? `-${pulseRedNum.toFixed(0)}%` : `+${Math.abs(pulseRedNum).toFixed(0)}%`;
  const eriImproved = pb?.eri_ours != null && pb.eri_theirs != null && pb.eri_ours < pb.eri_theirs;

  return {
    isModel,
    lam,
    theirLabel: normalizeDiamText(pb?.their_label || "Imported Client Propeller", rawBeforeD),
    ourLabel: normalizeDiamText(pb?.our_label || "Adriti Wake-Adapted 3D Propulsor", rawAfterD),
    theirSpecs: normalizeDiamText(
      pb?.their_specs || (rawBeforeD > 0 ? `Z=4, D=${fmtD(toRegimeD(rawBeforeD))} m` : ""),
      rawBeforeD
    ),
    ourSpecs: normalizeDiamText(
      pb?.our_specs || (rawAfterD > 0 ? `Z=5, D=${fmtD(toRegimeD(rawAfterD))} m` : ""),
      rawAfterD
    ),
    qualSpecs: normalizeDiamText(pb?.qualification?.specs || "", rawAfterD),
    powerUnit,
    powerTitle: isModel ? "Delivered Power P_D" : "Service Power P_B",
    powerCutTitle:
      pSaved >= 0
        ? isModel
          ? "Delivered P_D Cut"
          : "Shaft Power Cut"
        : isModel
        ? "Delivered P_D Delta"
        : "Shaft Power Delta",
    effTitle: effGainNum >= 0 ? "Efficiency η₀ Gain" : "Efficiency η₀ Delta",
    fuelTitle: fuelSavedNum >= 0 ? "Fuel & CO₂ Cut" : "Fuel & CO₂ Delta",
    pTheirs,
    pOurs,
    pSaved,
    effGainNum,
    fuelSavedNum,
    pulseRedNum,
    eriImproved,
    pSavedAbsFmt,
    pRangeFmt,
    effGainFmt,
    fuelCutFmt,
    co2CutFmt,
    pulseDeltaFmt,
    formatLadderRung: (r) => {
      const rungD = r.rung === 1 ? rawBeforeD : rawAfterD;
      const rPower = isModel
        ? pOurs * (etaOurs / Math.max(Number(r.eta_pct || etaOurs), 5))
        : Number(r.power_kw || 0);
      let tag = r.tag || "";
      if (r.rung === 1) {
        tag = "Client Baseline (Before)";
      } else if (r.rung === 2) {
        tag = `Adriti (After): ${effGainFmt} η (${pSavedAbsFmt})`;
      } else if (r.rung === 3) {
        tag = "Theoretical Limit";
      }
      return {
        label: normalizeDiamText(r.label, rungD),
        powerFmt: `${rPower.toFixed(1)} ${powerUnit}`,
        tag,
      };
    },
    formatWhatIfPowerCut: (up) => {
      if (!isModel) {
        return String(up.extra_power_cut_fmt || "").replace(/\+-/g, "-").replace(/--/g, "+");
      }
      const targetEta = Math.max(Number(up.eta_target_pct || etaOurs), 5);
      const extraCut = pOurs * (1 - etaOurs / targetEta);
      return extraCut >= 0
        ? `-${extraCut.toFixed(1)} ${powerUnit}`
        : `+${Math.abs(extraCut).toFixed(1)} ${powerUnit}`;
    },
  };
}

export const ScaleRegimeCard: React.FC<{
  state: StudioState;
  uiTier: UiComplexityTier;
  onChangeScaleRegime: (payload: { mode: "model" | "full_scale"; design_scale_ratio?: number; cad_drawn_at?: string }) => Promise<void>;
}> = ({ state, uiTier, onChangeScaleRegime }) => {
  const sr = state.commercial?.scale_regime;
  const [busy, setBusy] = useState(false);
  if (!sr) return null;

  const isFull = sr.mode === "full_scale";
  const switchMode = async (nextMode: "model" | "full_scale") => {
    if (busy || nextMode === sr.mode) return;
    setBusy(true);
    try {
      await onChangeScaleRegime({ mode: nextMode, design_scale_ratio: sr.design_scale_ratio });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      data-help-id="s1_scale_regime"
      data-help-label="Studio 1 · Simulation Scale Regime (1:λ vs. 1:1)"
      onPointerDown={(e) => syncHelpEvent(e, "s1_scale_regime", "Studio 1 · Simulation Scale Regime (1:λ vs. 1:1)")}
      className="rounded-lg border border-sky-500/35 bg-[var(--bg-panel)] p-3 shadow-xs space-y-2"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="text-[12px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
          <Scale className="w-3.5 h-3.5 text-sky-500" /> Simulation Scale Regime
        </div>
        <div className="flex items-center gap-1">
          {busy ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-500" />
          ) : (
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-bold">
              CAD: {sr.cad_origin === "model" ? `Model (${sr.l_native_m}m)` : `Ship (${sr.l_native_m}m)`}
            </span>
          )}
          <HelpIconButton topicId="s1_scale_regime" label="Simulation Scale Regime" />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-1.5 bg-[var(--bg-card)] p-1 rounded-md border border-[var(--border-subtle)]">
        <button
          type="button"
          disabled={busy}
          onClick={() => switchMode("model")}
          className={`py-1.5 px-2 rounded text-[11px] font-bold transition-all ${
            !isFull
              ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          }`}
        >
          Model-Scale (1:{sr.design_scale_ratio})
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => switchMode("full_scale")}
          className={`py-1.5 px-2 rounded text-[11px] font-bold transition-all ${
            isFull
              ? "bg-emerald-600 text-white shadow-xs"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          }`}
        >
          Full-Scale Ship (1:1)
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2 text-[10.5px] bg-[var(--bg-card)]/75 rounded p-2 border border-[var(--border-subtle)]/70">
        <div>
          <div className="text-[9.5px] uppercase tracking-wider text-[var(--text-muted)] font-bold">
            {isFull ? "Solved Directly at Ship Scale" : "Tow-Tank Model Domain"}
          </div>
          <div className="font-mono font-semibold text-[var(--text-primary)] mt-0.5">
            {isFull
              ? `L = ${sr.ship.L_m} m · ${sr.ship.V_kn} kn`
              : `L = ${sr.model.L_m} m · ${sr.model.V_ms} m/s`}
          </div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {isFull ? "Sea Water 15°C · y+ ≈ 150" : "Fresh Water 15°C · y+ ≈ 45"}
          </div>
        </div>
        <div>
          <div className="text-[9.5px] uppercase tracking-wider text-emerald-700 dark:text-emerald-400 font-bold">
            Full-Scale Ship Sea Trial
          </div>
          <div className="font-mono font-semibold text-[var(--text-primary)] mt-0.5">
            {sr.ship.L_m} m · {sr.ship.disp_t} t · {sr.ship.V_kn} kn
          </div>
          <div className="text-[10px] text-[var(--text-muted)] truncate" title={sr.extrapolation_method}>
            {isFull ? "1:1 Viscous RANS" : `ITTC-1978 (λ=${sr.active_scale_ratio})`}
          </div>
        </div>
      </div>

      {(!isFull || uiTier !== "guided") && (
        <div className="grid grid-cols-2 gap-2 pt-0.5">
          {!isFull && (
            <MicroNumberInput
              label="Scale Ratio λ (Ship/Model)"
              value={sr.design_scale_ratio}
              step={1}
              min={1}
              max={200}
              onChange={(v) => onChangeScaleRegime({ mode: sr.mode, design_scale_ratio: v })}
            />
          )}
          {uiTier !== "guided" && (
            <MicroSelect
              label="Uploaded CAD Drawn At"
              value={String(sr.cad_drawn_at || "auto")}
              options={[
                { value: "auto", label: `Auto (${sr.cad_origin === "model" ? "Model" : "Ship"})` },
                { value: "model", label: "Model-Scale CAD" },
                { value: "ship", label: "Full-Scale Ship CAD" },
              ]}
              onChange={(v) => onChangeScaleRegime({ mode: sr.mode, cad_drawn_at: v })}
            />
          )}
        </div>
      )}
    </div>
  );
};

export const HullCommercialQualificationCard: React.FC<{
  state: StudioState;
  uiTier: UiComplexityTier;
  onUpdateCommercial: (patch: Record<string, any>) => Promise<void>;
  stageScope?: "bare_hull" | "coupled_signoff";
  onNavigateSelfProp?: () => void;
}> = ({ state, uiTier, onUpdateCommercial, stageScope = "coupled_signoff", onNavigateSelfProp }) => {
  const comm = state.commercial;
  const [showPoweringBasis, setShowPoweringBasis] = useState(false);
  if (!comm?.hull_qualification) return null;

  const hq = comm.hull_qualification;
  const hydro = hq.pillars.hydro_fleet;
  const service = hq.pillars.service_powering;
  const gate = hq.pillars.quality_gate;
  const p = hq.pillars;
  const cs = hq.commercial_settings;
  const provInfo = resolveStageProvenance(state, stageScope === "bare_hull" ? "cfd" : "selfprop");
  const isBareStage = stageScope === "bare_hull";

  const gradeColors: Record<string, string> = {
    good: "bg-emerald-500 text-slate-950 border-emerald-400",
    info: "bg-sky-500 text-white border-sky-400",
    warn: "bg-amber-500 text-slate-950 border-amber-400",
    bad: "bg-red-600 text-white border-red-500",
  };

  return (
    <div
      data-help-id="s2_hull_qualification_imo"
      data-help-label="Powering and emissions estimates"
      onPointerDown={(e) => syncHelpEvent(e, "s2_hull_qualification_imo", "Powering and emissions estimates")}
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs space-y-2.5"
    >
      {/* Top Executive Verdict & Grade */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-11 h-11 rounded-xl border-2 font-black text-[18px] flex items-center justify-center shadow-xs shrink-0 ${
              gradeColors[hq.grade_tone] || gradeColors.info
            }`}
            title={`Composite Hull Qualification Score: ${hq.overall_score}/100`}
          >
            {hq.grade}
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                {isBareStage
                  ? `Bare-Hull Hydrostatics & Resistance — ${hq.grade_label}`
                  : `Ship and propulsor — ${hq.grade_label}`}
              </span>
              <ProvenanceBadge info={provInfo} compact />
            </div>
            <div className="text-[11px] text-[var(--text-secondary)] truncate" title={hq.plain_verdict}>
              {hq.plain_verdict}
            </div>
          </div>
        </div>

        {/* Vessel Class + Technical Basis Controls */}
        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <select
            aria-label="Benchmark Vessel Peer Category"
            value={cs.vessel_class}
            onChange={(e) => onUpdateCommercial({ vessel_class: e.target.value })}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 text-[11px] font-semibold"
            title="Benchmark Vessel Peer Category"
          >
            {(comm.vessel_classes || []).map((vc) => (
              <option key={vc.id} value={vc.id}>
                {vc.label}
              </option>
            ))}
          </select>

          {!isBareStage && uiTier !== "guided" && (
            <button
              type="button"
              onClick={() => setShowPoweringBasis((v) => !v)}
              className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
            >
              {showPoweringBasis ? "Hide Basis" : "Powering Basis"}
            </button>
          )}
          <HelpIconButton
            topicId={isBareStage ? "s1_analytics_hydro" : "s4_coupled_selfprop_spiral"}
            label={isBareStage ? "Bare-Hull Resistance & Stability" : "Power and fuel estimates"}
          />
        </div>
      </div>

      {!isBareStage && showPoweringBasis && uiTier !== "guided" && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 p-2 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
          <MicroNumberInput
            label="Engine SFOC [g/kWh]"
            value={cs.sfoc_g_kwh}
            step={2}
            min={140}
            max={280}
            onChange={(v) => onUpdateCommercial({ sfoc_g_kwh: v })}
          />
          <MicroNumberInput
            label="Sea Days / Year"
            value={cs.sea_days_per_year}
            step={10}
            min={30}
            max={365}
            onChange={(v) => onUpdateCommercial({ sea_days_per_year: v })}
          />
          <MicroNumberInput
            label="Sea Margin [%]"
            value={cs.sea_margin_pct}
            step={1}
            min={0}
            max={40}
            onChange={(v) => onUpdateCommercial({ sea_margin_pct: v })}
          />
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
          <div className="flex items-center gap-1 text-[11px] font-bold text-[var(--text-secondary)]">
            <Gauge className="w-3.5 h-3.5 text-sky-500" /> Bare-hull resistance
          </div>
          <div className="text-[14px] font-semibold font-mono">{hydro.R_bare_kN ?? "—"} kN</div>
          <div className="text-[11px] text-[var(--text-secondary)]">
            {hydro.drag_vs_fleet_pct == null
              ? hq.source_label
              : `${hydro.drag_vs_fleet_pct.toFixed(1)}% relative to Holtrop–Mennen (${hydro.R_fleet_kN} kN)`}
          </div>
        </div>
        <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
          <div className="flex items-center gap-1 text-[11px] font-bold text-[var(--text-secondary)]">
            <ShieldCheck className="w-3.5 h-3.5 text-sky-500" /> Initial transverse stability
          </div>
          <div className="text-[14px] font-semibold font-mono">
            {gate.submerged ? "BG (corrected)" : "GM"} {gate.gm_ship_m == null ? "—" : `${gate.gm_ship_m} m`}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)]">
            {gate.status} · KG {gate.kg_ship_m ?? "—"} m
            {gate.free_surface_correction_ship_m ? ` · Free surface −${gate.free_surface_correction_ship_m} m` : ""}
          </div>
        </div>
        {!isBareStage && <>
          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex items-center gap-1 text-[11px] font-bold text-[var(--text-secondary)]">
              <Zap className="w-3.5 h-3.5 text-amber-500" /> Service power and fuel
            </div>
            <div className="text-[14px] font-semibold font-mono">
              {service.P_B_service_kW ?? "—"} kW · {service.fuel_t_per_day ?? "—"} t/day
            </div>
            <div className="text-[11px] text-[var(--text-secondary)]">
              {service.eta_D_source} · {cs.sfoc_g_kwh} g/kWh · {cs.sea_margin_pct}% sea margin
            </div>
          </div>
          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex items-center gap-1 text-[11px] font-bold text-[var(--text-secondary)]">
              <Leaf className="w-3.5 h-3.5 text-teal-500" /> Annual emissions estimate
            </div>
            <div className="text-[14px] font-semibold font-mono tabular-nums">
              {service.annual_co2_t ?? "—"} t CO₂ · {cs.sea_days_per_year} days
            </div>
            <div className="text-[11px] text-[var(--text-secondary)]">{p.imo_regulatory.reason}</div>
            <div className="text-[10px] text-amber-800 dark:text-amber-300 leading-snug pt-0.5">
              Caveat: Design power alone does not establish EEDI or an operational CII rating.
            </div>
          </div>
        </>}
      </div>

      {isBareStage && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-sky-500/8 border border-sky-500/25 text-[10.5px] text-[var(--text-secondary)]">
          <span>
            Review estimated power and fuel consumption in <strong>Self-Prop</strong>.
          </span>
          {onNavigateSelfProp && (
            <button
              type="button"
              onClick={onNavigateSelfProp}
              className="px-2 py-0.5 rounded bg-sky-600 hover:bg-sky-500 text-white font-bold text-[10px] shrink-0"
            >
              4 · Self-Prop →
            </button>
          )}
        </div>
      )}
    </div>
  );
};

export const PropellerBenchmarkAndUpsideCard: React.FC<{
  state: StudioState;
  onApplyUpgradePatch: (patch: Record<string, any>) => void;
  onSynthesizeAdritiUpgrade: () => void;
  onPinOrClearBaseline: (clear: boolean) => void;
  onOpenCompare3D?: () => void;
}> = ({ state, onApplyUpgradePatch, onSynthesizeAdritiUpgrade, onPinOrClearBaseline, onOpenCompare3D }) => {
  const pb = state.commercial?.propeller_benchmark;
  if (!pb || !pb.available) return null;
  const reg = resolvePropulsorRegimeDisplay(state);

  const gradeColors: Record<string, string> = {
    good: "bg-emerald-500 text-slate-950 border-emerald-400",
    info: "bg-sky-500 text-white border-sky-400",
    warn: "bg-amber-500 text-slate-950 border-amber-400",
    bad: "bg-red-600 text-white border-red-500",
  };

  // STATE 1 & 2: No Client Comparison Active (either standard single-blade workflow OR client blade just imported awaiting Adriti synthesis)
  if (!pb.has_client_comparison) {
    const q = pb.qualification;
    if (!q) return null;
    const singleSpecs = pb.is_client_currently_loaded ? reg.theirSpecs || reg.qualSpecs : reg.qualSpecs || reg.ourSpecs;
    const bladeRev = String(state.provenance?.blade_hash || state.provenance?.stages?.propulsor?.hash || "live").slice(0, 8);
    const isPropStale = Boolean(
      state.blade?.pending_resynth ||
        state.provenance?.stages?.propulsor?.stale ||
        state.provenance?.stages?.blade?.stale
    );
    const hasCurrentRans = Boolean(state.blade?.open_water?.rans_point?.KT != null && !isPropStale);

    return (
      <div
        data-help-id="s3_propulsor_qualification_benchmark"
        data-help-label="Studio 3 · Propulsor screening"
        onPointerDown={(e) =>
          syncHelpEvent(e, "s3_propulsor_qualification_benchmark", "Studio 3 · Propulsor screening")
        }
        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs space-y-2.5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border-subtle)]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              className={`w-10 h-10 rounded-xl border-2 font-black text-[16px] flex items-center justify-center shadow-xs shrink-0 ${
                gradeColors[q.grade_tone] || gradeColors.info
              }`}
              title={`Composite Propulsor Screening Score: ${q.overall_score}/100`}
            >
              {q.grade}
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                  {pb.is_client_currently_loaded
                    ? `Imported propeller — ${q.grade_label}`
                    : `Propulsor screening — ${q.grade_label}`}
                </span>
                <span
                  className={`text-[9.5px] font-mono font-bold px-1.5 py-0.5 rounded ${
                    isPropStale
                      ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                      : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  }`}
                >
                  {isPropStale ? "STALE (Re-check)" : hasCurrentRans ? "RANS SIGNED + BEM/FEM" : "ESTIMATE · 3D BEM + FEM"}
                </span>
              </div>
              <div className="text-[10.5px] text-[var(--text-muted)] break-words" title={singleSpecs}>
                {singleSpecs} · {reg.isModel ? `Model 1:${reg.lam.toFixed(2)}` : "Ship 1:1"} · Rev {bladeRev} · Automated screening only (not formal class approval)
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {pb.is_client_currently_loaded && (
              <>
                <button
                  type="button"
                  onClick={onSynthesizeAdritiUpgrade}
                  className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-bold flex items-center gap-1 shadow-xs"
                >
                  <Sparkles className="w-3.5 h-3.5" /> Synthesize Adriti Design &amp; Compare
                </button>
                <button
                  type="button"
                  onClick={() => onPinOrClearBaseline(true)}
                  title="Unpin the imported client propeller baseline and return to single-propulsor evaluation (keeps saved files on disk)"
                  className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
                >
                  <PinOff className="w-3 h-3 text-amber-500" /> Clear Client Blade
                </button>
              </>
            )}
            <HelpIconButton topicId="s3_propulsor_qualification_benchmark" label="Propulsor screening" />
          </div>
        </div>

        {/* 4 Single-Propulsor Engineering & Class Qualification Pillars */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[10.5px] font-bold text-[var(--text-muted)] uppercase">
              <span className="flex items-center gap-1 whitespace-nowrap">
                <Gauge className="w-3.5 h-3.5 text-emerald-500 shrink-0" /> 1 · Hydrodynamic Efficiency
              </span>
              <span className="font-mono whitespace-nowrap text-emerald-600 dark:text-emerald-400">
                {q.pct_of_physics_ceiling != null ? `${q.pct_of_physics_ceiling}% of ideal` : "Unavailable"}
              </span>
            </div>
            <div className="text-[13.5px] font-bold font-mono text-[var(--text-primary)]">
              {q.efficiency_metric === "eta_BP" ? "ηBP" : "η₀"} = {q.eta_0_pct == null ? "—" : `${q.eta_0_pct.toFixed(1)}%`}{" "}
              <span className="text-[11px] font-normal text-[var(--text-muted)]">
                (Ceiling {q.eta_ideal_ceiling_pct.toFixed(1)}%)
              </span>
            </div>
            <div className="text-[10.5px] text-[var(--text-secondary)] truncate" title={q.bseries_ref_label}>
              {q.bseries_ref_label} Ref: <span className="font-mono font-semibold">{q.eta_bseries_ref_pct == null ? "Unavailable" : `${q.eta_bseries_ref_pct.toFixed(1)}%`}</span>
            </div>
          </div>

          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[10.5px] font-bold text-[var(--text-muted)] uppercase">
              <span className="flex items-center gap-1 whitespace-nowrap">
                <Zap className="w-3.5 h-3.5 text-sky-500 shrink-0" /> 2 · Hull pressure pulse
              </span>
              <span
                className={`font-mono whitespace-nowrap ${
                  q.iso_pulse_ok ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"
                }`}
              >
                {q.iso_pulse_ok == null ? "No check" : q.iso_pulse_ok ? "Within target" : "Above target"}
              </span>
            </div>
            <div className="text-[13.5px] font-bold font-mono text-[var(--text-primary)]">
              Δp(1×BPF) = {q.pulse_kpa ?? "—"} kPa
            </div>
            <div className="text-[10.5px] text-[var(--text-secondary)]">
              Design target ≤ <span className="font-mono font-semibold">{q.pulse_limit_kpa ?? "—"} kPa</span>
            </div>
          </div>

          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[10.5px] font-bold text-[var(--text-muted)] uppercase">
              <span className="flex items-center gap-1 whitespace-nowrap">
                <Leaf className="w-3.5 h-3.5 text-teal-500 shrink-0" /> 3 · Cavitation &amp; URN Margin
              </span>
              <span
                className={`font-mono whitespace-nowrap ${
                  q.urn_ok && q.eri_ok ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"
                }`}
              >
                {q.urn_ok === false || q.eri_ok === false ? "Review" : q.urn_ok && q.eri_ok ? "Within targets" : "Incomplete"}
              </span>
            </div>
            <div className="text-[13.5px] font-bold font-mono text-[var(--text-primary)]">
              URN {q.urn_margin_db != null && q.urn_margin_db >= 0 ? "+" : ""}
              {q.urn_margin_db ?? "—"} dB · ERI = {q.eri ?? "—"}
            </div>
            <div className="text-[10.5px] text-[var(--text-secondary)]">
              Sheet-cavity erosion risk index threshold ≤ <span className="font-mono font-semibold">0.200</span>
            </div>
          </div>

          <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[10.5px] font-bold text-[var(--text-muted)] uppercase">
              <span className="flex items-center gap-1 whitespace-nowrap">
                <ShieldCheck className="w-3.5 h-3.5 text-amber-500 shrink-0" /> 4 · Structural screening
              </span>
              <span
                className={`font-mono whitespace-nowrap ${
                  q.class_sf_ok ? "text-emerald-600 dark:text-emerald-400" : "text-red-500"
                }`}
              >
                {q.class_sf_ok == null ? "No check" : q.class_sf_ok ? "Within target" : "Below SF 1.50"}
              </span>
            </div>
            <div className="text-[13.5px] font-bold font-mono text-[var(--text-primary)]">
              SF = {q.sf_fem?.toFixed(2) ?? "—"}{" "}
              <span className="text-[11px] font-normal text-[var(--text-muted)]">(lowest reported)</span>
            </div>
            <div className="text-[10.5px] text-[var(--text-secondary)]">
              Screening threshold ≥ <span className="font-mono font-semibold">1.50</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // STATE 3: Client Blade Imported AND Adriti Propeller Synthesized -> Active Before vs. After Comparison!
  const ceiling = Math.max(pb.eta_ideal_ceiling_pct || 80, 1);
  const effPositive = reg.effGainNum > 0;
  const effNegative = reg.effGainNum < 0;
  const pwrPositive = reg.pSaved > 0;
  const pwrNegative = reg.pSaved < 0;
  const fuelPositive = reg.isModel ? reg.eriImproved : reg.fuelSavedNum > 0;
  const fuelNegative = reg.isModel
    ? pb.eri_ours != null && pb.eri_theirs != null && pb.eri_ours > pb.eri_theirs
    : reg.fuelSavedNum < 0;
  const pulsePositive = reg.pulseRedNum > 0;
  const pulseNegative = reg.pulseRedNum < 0;

  return (
    <div
      data-help-id="s3_propulsor_qualification_benchmark"
      data-help-label="Studio 3 · Before vs. After Client Blade Comparison"
      onPointerDown={(e) =>
        syncHelpEvent(e, "s3_propulsor_qualification_benchmark", "Studio 3 · Before vs. After Client Blade Comparison")
      }
      className={`rounded-lg border ${
        effNegative || pwrNegative ? "border-amber-500/45" : "border-emerald-500/40"
      } bg-[var(--bg-panel)] p-3 shadow-xs space-y-2.5`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border-subtle)]">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5 text-[12.5px] font-bold text-[var(--text-primary)]">
            <Award className="w-4 h-4 text-amber-500 shrink-0" />
            <span>Before vs. After: Adriti vs. Imported Client Blade</span>
            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
              {state.blade?.pending_resynth || state.provenance?.stages?.propulsor?.stale || state.provenance?.stages?.blade?.stale
                ? "STALE (BEM+FEM)"
                : "ESTIMATE (BEM+FEM)"}
            </span>
          </div>
          <div className="text-[10.5px] text-[var(--text-muted)] tabular-nums break-words">
            Client: {reg.theirSpecs} · Adriti: {reg.ourSpecs} · Scale: {reg.isModel ? `Model 1:${reg.lam.toFixed(2)}` : "Ship 1:1"} · Rev {String(state.provenance?.blade_hash || state.provenance?.stages?.propulsor?.hash || "live").slice(0, 8)} · Clear Client Blade unpins comparison without deleting disk files
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {onOpenCompare3D && (
            <button
              type="button"
              onClick={onOpenCompare3D}
              className="px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-bold flex items-center gap-1 shadow-xs"
              title="Open Synchronized Side-by-Side 3D Before vs. After Comparator against the imported client blade"
            >
              <Columns2 className="w-3.5 h-3.5" /> 3D Before vs. After
            </button>
          )}
          <button
            type="button"
            onClick={() => onPinOrClearBaseline(true)}
            className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
            title="Clear imported client propeller comparison and return to single-propulsor qualification"
          >
            <PinOff className="w-3 h-3 text-amber-500" /> Clear Client Blade
          </button>
          <HelpIconButton topicId="s3_propulsor_qualification_benchmark" label="Before vs. After Client Blade Comparison" />
        </div>
      </div>

      {/* Client Blade vs. Adriti Engineering Comparison Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <div
          className={`p-2 rounded border ${
            effPositive
              ? "bg-emerald-500/10 border-emerald-500/25"
              : effNegative
              ? "bg-rose-500/10 border-rose-500/30"
              : "bg-[var(--bg-card)] border-[var(--border-subtle)]"
          }`}
        >
          <div
            className={`text-[9.5px] font-bold uppercase ${
              effPositive
                ? "text-emerald-800 dark:text-emerald-300"
                : effNegative
                ? "text-rose-800 dark:text-rose-300"
                : "text-[var(--text-muted)]"
            }`}
          >
            {renderKpiLabel(reg.effTitle)}
          </div>
          <div
            className={`text-[15px] font-black font-mono ${
              effPositive
                ? "text-emerald-700 dark:text-emerald-300"
                : effNegative
                ? "text-rose-600 dark:text-rose-400"
                : "text-[var(--text-primary)]"
            }`}
          >
            {reg.effGainFmt}
          </div>
          <div className="text-[10px] text-[var(--text-secondary)]">
            {pb.eta_theirs_pct?.toFixed(1)}% → {pb.eta_ours_pct?.toFixed(1)}%
          </div>
        </div>

        <div
          className={`p-2 rounded border ${
            pwrPositive
              ? "bg-emerald-500/10 border-emerald-500/25"
              : pwrNegative
              ? "bg-amber-500/12 border-amber-500/35"
              : "bg-[var(--bg-card)] border-[var(--border-subtle)]"
          }`}
        >
          <div
            className={`text-[9.5px] font-bold uppercase ${
              pwrPositive
                ? "text-emerald-800 dark:text-emerald-300"
                : pwrNegative
                ? "text-amber-800 dark:text-amber-300"
                : "text-[var(--text-muted)]"
            }`}
          >
            {renderKpiLabel(reg.powerCutTitle)}
          </div>
          <div
            className={`text-[15px] font-black font-mono ${
              pwrPositive
                ? "text-emerald-700 dark:text-emerald-300"
                : pwrNegative
                ? "text-rose-600 dark:text-rose-400"
                : "text-[var(--text-primary)]"
            }`}
          >
            {reg.pSavedAbsFmt}
          </div>
          <div className="text-[10px] text-[var(--text-secondary)]">
            {reg.pRangeFmt}
          </div>
        </div>

        <div
          className={`p-2 rounded border ${
            fuelPositive
              ? "bg-emerald-500/10 border-emerald-500/25"
              : fuelNegative
              ? "bg-amber-500/12 border-amber-500/35"
              : "bg-[var(--bg-card)] border-[var(--border-subtle)]"
          }`}
        >
          {reg.isModel ? (
            <>
              <div
                className={`text-[9.5px] font-bold uppercase ${
                  fuelPositive ? "text-emerald-800 dark:text-emerald-300" : "text-amber-800 dark:text-amber-300"
                }`}
              >
                Cavitation ERI
              </div>
              <div
                className={`text-[15px] font-black font-mono ${
                  fuelPositive ? "text-emerald-700 dark:text-emerald-300" : "text-amber-700 dark:text-amber-300"
                }`}
              >
                {pb.eri_ours?.toFixed(3) ?? "—"}
              </div>
              <div className="text-[10px] text-[var(--text-secondary)]">
                {pb.eri_theirs?.toFixed(3) ?? "—"} → {pb.eri_ours?.toFixed(3) ?? "—"}
              </div>
            </>
          ) : (
            <>
              <div
                className={`text-[9.5px] font-bold uppercase ${
                  fuelPositive
                    ? "text-emerald-800 dark:text-emerald-300"
                    : fuelNegative
                    ? "text-amber-800 dark:text-amber-300"
                    : "text-[var(--text-muted)]"
                }`}
              >
                {renderKpiLabel(reg.fuelTitle)}
              </div>
              <div
                className={`text-[15px] font-black font-mono ${
                  fuelPositive
                    ? "text-emerald-700 dark:text-emerald-300"
                    : fuelNegative
                    ? "text-rose-600 dark:text-rose-400"
                    : "text-[var(--text-primary)]"
                }`}
              >
                {reg.fuelCutFmt}
              </div>
              <div className="text-[10px] text-[var(--text-secondary)]">
                {reg.co2CutFmt}
              </div>
            </>
          )}
        </div>

        <div
          className={`p-2 rounded border ${
            pulsePositive
              ? "bg-emerald-500/10 border-emerald-500/25"
              : pulseNegative
              ? "bg-amber-500/12 border-amber-500/35"
              : "bg-[var(--bg-card)] border-[var(--border-subtle)]"
          }`}
        >
          <div
            className={`text-[9.5px] font-bold uppercase ${
              pulsePositive
                ? "text-emerald-800 dark:text-emerald-300"
                : pulseNegative
                ? "text-amber-800 dark:text-amber-300"
                : "text-[var(--text-muted)]"
            }`}
          >
            Hull Pulse &amp; URN
          </div>
          <div
            className={`text-[14px] font-bold font-mono ${
              pulsePositive
                ? "text-emerald-700 dark:text-emerald-300"
                : pulseNegative
                ? "text-rose-600 dark:text-rose-400"
                : "text-[var(--text-primary)]"
            }`}
          >
            {pb.pulse_reduction_pct != null ? reg.pulseDeltaFmt : "—"} Pulse
          </div>
          <div className="text-[10px] text-[var(--text-secondary)]">
            {pb.pulse_theirs_kpa ?? "—"} → {pb.pulse_ours_kpa ?? "—"} kPa
          </div>
        </div>
      </div>

      {/* 3-Rung Client (Before) -> Adriti (After) -> Physics Ceiling Ladder */}
      <div className="space-y-1.5 pt-0.5">
        <div className="flex items-center justify-between text-[10.5px] font-bold text-[var(--text-secondary)]">
          <span className="flex items-center gap-1">
            <TrendingUp className={`w-3.5 h-3.5 ${effNegative ? "text-amber-500" : "text-emerald-500"}`} /> Client Baseline vs. Adriti Redesign Ladder
          </span>
          <span className="font-mono text-[10px] text-[var(--text-muted)]">
            {pb.pct_of_physics_ceiling}% of Physics Ideal Limit
          </span>
        </div>

        {(pb.ladder || []).map((r) => {
          const widthPct = Math.min(100, Math.max(18, (r.eta_pct / ceiling) * 100));
          const barTone =
            r.rung === 1
              ? "bg-slate-400 dark:bg-slate-600"
              : r.rung === 2
              ? effNegative || pwrNegative
                ? "bg-amber-500"
                : "bg-emerald-500"
              : "bg-amber-500/80";
          const rungDisp = reg.formatLadderRung(r);
          const tagTone =
            r.rung === 2 && (effNegative || pwrNegative)
              ? "text-amber-600 dark:text-amber-400"
              : r.rung === 1
              ? "text-[var(--text-muted)]"
              : "text-emerald-600 dark:text-emerald-400";
          return (
            <div key={r.rung} className="space-y-0.5">
              <div className="flex items-center justify-between text-[10.5px] gap-2">
                <span className="font-semibold text-[var(--text-primary)] truncate">{rungDisp.label}</span>
                <span className="font-mono shrink-0 text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">{r.eta_pct.toFixed(1)}%</strong> · {rungDisp.powerFmt} ·{" "}
                  <span className={tagTone}>{rungDisp.tag}</span>
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-[var(--bg-card)] border border-[var(--border-subtle)]/60 overflow-hidden">
                <div className={`h-full rounded-full ${barTone}`} style={{ width: `${widthPct}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {pb.what_if_upgrades && pb.what_if_upgrades.length > 0 && (
        <div className="pt-1 border-t border-[var(--border-subtle)]/70 space-y-1">
          <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Optional ESD &amp; Diameter Refinements
          </div>
          <div className="flex flex-wrap gap-1.5">
            {pb.what_if_upgrades.map((up) => {
              const upGain = Number(up.extra_gain_pct || 0);
              return (
                <button
                  key={up.id}
                  type="button"
                  onClick={() => onApplyUpgradePatch(up.patch)}
                  className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/10 hover:bg-sky-500/20 text-[10.5px] font-semibold text-[var(--text-primary)] flex items-center gap-1.5"
                  title="Click to apply this refinement into Studio 3 inputs and synthesize"
                >
                  <span>{up.title}</span>
                  <span
                    className={`font-mono font-bold ${
                      upGain > 0 ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"
                    }`}
                  >
                    {upGain >= 0 ? "+" : ""}
                    {up.extra_gain_pct}% ({reg.formatWhatIfPowerCut(up)})
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

export const ClientPropellerImportCard: React.FC<{
  state: StudioState;
  onPickFile: (kind: "open_blade_cad" | "open_blade_offsets" | "open_csv") => Promise<string | null>;
  onSaveOffsetsTemplate: () => Promise<void>;
  onImportClientBlade: (payload: Record<string, any>) => Promise<void>;
}> = ({ state, onPickFile, onSaveOffsetsTemplate, onImportClientBlade }) => {
  const hullLoaded = Boolean(state.project?.hull_loaded);
  const bi = state.blade.inputs || {};
  const [srcMode, setSrcMode] = useState<"specs" | "cad" | "offsets" | "openwater_csv">("cad");
  const [filePath, setFilePath] = useState<string>("");
  const [zVal, setZVal] = useState<number>(Number(bi.Z || 4) || 4);
  const [dVal, setDVal] = useState<number>(Number(bi.D_m || 0.25) || 0.25);
  const [hubVal, setHubVal] = useState<number>(Number(bi.hub_ratio || 0.18) || 0.18);
  const [pdVal, setPdVal] = useState<number>(0.96);
  const [aeVal, setAeVal] = useState<number>(0.55);
  const [skewVal, setSkewVal] = useState<number>(12.0);
  const [rakeVal, setRakeVal] = useState<number>(5.0);
  const [rpmVal, setRpmVal] = useState<number>(0);
  const [handVal, setHandVal] = useState<string>("right");
  const [pinBaseline, setPinBaseline] = useState<boolean>(true);
  const [busy, setBusy] = useState<boolean>(false);
  const [importError, setImportError] = useState<string | null>(null);

  const browseForCurrentMode = async () => {
    const kind =
      srcMode === "cad" ? "open_blade_cad" : srcMode === "offsets" ? "open_blade_offsets" : "open_csv";
    const picked = await onPickFile(kind);
    if (picked) setFilePath(picked);
  };

  const runImport = async () => {
    setBusy(true);
    setImportError(null);
    try {
      await onImportClientBlade({
        source_mode: srcMode,
        file_path: filePath || undefined,
        Z: zVal,
        D_m: dVal,
        hub_ratio: hubVal,
        P_D_07: pdVal,
        AE_A0: aeVal,
        skew_tip_deg: skewVal,
        rake_deg: rakeVal,
        rpm: rpmVal > 0 ? rpmVal : undefined,
        hand: handVal,
        pin_as_baseline: pinBaseline,
        auto_inject_vof: hullLoaded,
      });
    } catch (err: any) {
      setImportError(err?.message || "Failed to import propeller.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      data-help-id="s3_client_propeller_import"
      data-help-label="Studio 3 · Import & Simulate Client Propeller"
      onPointerDown={(e) =>
        syncHelpEvent(e, "s3_client_propeller_import", "Studio 3 · Import & Simulate Client Propeller")
      }
      className="rounded-lg border border-amber-500/40 bg-[var(--bg-panel)] p-3 space-y-2.5 shadow-xs"
    >
      <div className="flex items-center justify-between gap-1.5">
        <div className="text-[12px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
          <Upload className="w-3.5 h-3.5 text-amber-500" /> Import &amp; Simulate Client Propeller
        </div>
        <div className="flex items-center gap-1">
          <span className="text-[9.5px] font-mono px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 font-bold">
            3D BEM + FEM + MRF Ready
          </span>
          <HelpIconButton topicId="s3_client_propeller_import" label="Import & Simulate Client Propeller" />
        </div>
      </div>

      <div className="grid grid-cols-4 gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[10.5px] font-bold">
        {[
          { id: "cad", label: "3D CAD" },
          { id: "offsets", label: "Offsets CSV" },
          { id: "specs", label: "Specs" },
          { id: "openwater_csv", label: "OW Curve" },
        ].map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setSrcMode(m.id as any)}
            className={`py-1 rounded ${
              srcMode === m.id
                ? "bg-adriti-navy text-white dark:bg-sky-600"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      {srcMode !== "specs" && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={browseForCurrentMode}
              className="flex-1 py-1.5 px-2.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11px] font-semibold flex items-center justify-center gap-1.5"
            >
              <FolderOpen className="w-3.5 h-3.5" />
              <span>
                {srcMode === "cad"
                  ? "Select .STEP / .IGES / .STL…"
                  : srcMode === "offsets"
                  ? "Select Offsets .CSV / .XLSX / .PFF…"
                  : "Select (J, KT, KQ) .CSV…"}
              </span>
            </button>
            {srcMode === "offsets" && (
              <button
                type="button"
                onClick={onSaveOffsetsTemplate}
                title="Save a sample ITTC radial propeller offsets CSV template"
                className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
              >
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-500" /> Template
              </button>
            )}
          </div>
          {filePath && (
            <div className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-500/25 text-[10.5px] font-mono truncate" title={filePath}>
              Selected: {filePath.split(/[/\\]/).pop()}
            </div>
          )}
        </div>
      )}

      <div className="auto-grid-inputs-compact">
        <MicroNumberInput label="Blades Z" value={zVal} step={1} min={2} max={7} onChange={setZVal} />
        <MicroNumberInput label="Diameter D [m]" value={dVal} step={0.05} min={0.04} onChange={setDVal} />
        {srcMode === "specs" && (
          <>
            <MicroNumberInput label="Pitch P/D (0.7R)" value={pdVal} step={0.02} min={0.45} max={1.8} onChange={setPdVal} />
            <MicroNumberInput label="Area AE/A0" value={aeVal} step={0.02} min={0.28} max={1.1} onChange={setAeVal} />
            <MicroNumberInput label="Tip Skew [°]" value={skewVal} step={1} min={-15} max={50} onChange={setSkewVal} />
            <MicroNumberInput label="Rake [°]" value={rakeVal} step={1} min={-10} max={20} onChange={setRakeVal} />
          </>
        )}
        <div className="flex flex-col justify-between gap-1 min-w-0">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-medium text-[var(--text-muted)] leading-tight">Shaft Speed</span>
            <button
              type="button"
              onClick={() => setRpmVal(rpmVal > 0 ? 0 : 120)}
              title={rpmVal > 0 ? "Switch to automatic thrust-matched RPM" : "Switch to fixed manual shaft RPM"}
              className={`px-1.5 py-0.2 rounded text-[9.5px] font-bold border transition-colors ${
                rpmVal > 0
                  ? "border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300"
                  : "border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
              }`}
            >
              {rpmVal > 0 ? "Manual" : "Auto"}
            </button>
          </div>
          {rpmVal > 0 ? (
            <MicroNumberInput
              label="Manual RPM"
              value={rpmVal}
              step={10}
              min={10}
              unit="RPM"
              onChange={setRpmVal}
            />
          ) : (
            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1.5 text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
              <div className="font-bold text-emerald-700 dark:text-emerald-300">Auto Match</div>
              <div className="text-[9px] text-[var(--text-muted)]">Source: Thrust / Hull Speed</div>
            </div>
          )}
        </div>
        <MicroSelect
          label="Hand"
          value={handVal}
          options={[
            { value: "right", label: "Right-Hand" },
            { value: "left", label: "Left-Hand" },
          ]}
          onChange={setHandVal}
        />
      </div>

      <label className="flex items-center gap-2 text-[11px] text-[var(--text-secondary)] cursor-pointer">
        <input
          type="checkbox"
          checked={pinBaseline}
          onChange={(e) => setPinBaseline(e.target.checked)}
          className="rounded border-[var(--border-subtle)]"
        />
        <span>
          {hullLoaded
            ? "Pin as Client Baseline for side-by-side Adriti comparison & inject into VOF"
            : "Pin as Standalone Client Baseline for side-by-side Adriti comparison"}
        </span>
      </label>

      {!hullLoaded && (
        <div className="px-2 py-1 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] text-sky-800 dark:text-sky-200">
          Standalone Import Ready — runs 3D BEM + FEM checks independently without requiring a solved hull.
        </div>
      )}

      {srcMode !== "specs" && !filePath && (
        <div className="text-[10px] text-amber-700 dark:text-amber-300">
          Select a {srcMode === "cad" ? "3D CAD" : srcMode === "offsets" ? "radial offsets" : "open-water CSV"} file above to enable import.
        </div>
      )}

      {importError && (
        <div role="alert" className="px-2 py-1 rounded bg-rose-500/10 border border-rose-500/35 text-[10.5px] text-rose-700 dark:text-rose-300">
          {importError}
        </div>
      )}

      <button
        type="button"
        disabled={busy || (srcMode !== "specs" && !filePath)}
        onClick={runImport}
        className="w-full py-2 px-3 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-bold text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
      >
        {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
        <span>{hullLoaded ? "Import, Screen (BEM+FEM) & Enable 3D MRF Simulation" : "Import & Check Standalone Propeller"}</span>
      </button>
    </div>
  );
};
