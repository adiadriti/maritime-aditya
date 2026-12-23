import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  Award,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  FileText,
  Loader2,
  Maximize2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { api, getFileDownloadUrl, getFilePreviewUrl } from "../../api/client";
import {
  PropulsorArchitectureTournament,
  RecommendedSystemUpgradePayload,
  ReportsSubTabId,
  ScorecardTile,
  StudioState,
} from "../../types";
import {
  DossierLayerId,
  DossierThreeLayerBar,
  HelpIconButton,
  MicroSelect,
  MicroToggle,
  dispatchDossierLayerToIframe,
  syncHelpEvent,
} from "../ui/Primitives";

export interface CompactEnvelopeSummary {
  mode: string;
  archetypeLabel: string;
  diameterCapped: boolean;
  badgeText: string;
  mcrPointTitle: string;
  mcrHeadline: string;
  mcrDetail: string;
  cruisePointTitle: string;
  cruiseHeadline: string;
  cruiseDetail: string;
  tone: "emerald" | "sky" | "amber";
}

const FRIENDLY_MATERIAL_NAMES: Record<string, string> = {
  Cu3_NAB: "Nickel-Al Bronze (Cu3)",
  Cu4_MAB: "Mn-Al Bronze (Cu4)",
  Cu1_MnBronze: "High-Tensile Mn-Bronze",
  SS_12Cr4Ni: "Martensitic Stainless",
  SS_CF3M: "316L Stainless",
  CFRP: "Carbon Composite (CFRP)",
};

function cleanTechnicalJargon(raw: string): string {
  return String(raw || "")
    .replace(/Cu3_NAB/g, "Nickel-Al Bronze")
    .replace(/Cu4_MAB/g, "Mn-Al Bronze")
    .replace(/Cu1_MnBronze/g, "Mn-Bronze")
    .replace(/DNV_SILENT_E/g, "DNV SILENT-E")
    .replace(/DNV_SILENT_R/g, "DNV SILENT-R")
    .replace(/IMO_MEPC833/g, "IMO MEPC.833")
    .replace(/ABS_URN/g, "ABS URN")
    .replace(/TET10 FEM/gi, "3D Solid Strength")
    .replace(/σ_vM/g, "Peak stress")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function formatThrustKn(kn: number): string {
  if (!(kn > 0)) return "0 kN";
  if (kn < 1) return `${kn.toFixed(4)} kN (${(kn * 1000).toFixed(1)} N)`;
  if (kn < 10) return `${kn.toFixed(2)} kN`;
  return `${kn.toFixed(1)} kN`;
}

/**
 * Compact 1-line Vessel Target Banner for Left Setup Panel:
 * Replaces the giant 10-line duplicate envelope box with a scannable target summary,
 * a 1-click "Sync Hull" button, and an optional expandable sizing-law popover.
 */
export const CompactTargetBanner: React.FC<{
  state: StudioState;
  inputs: Record<string, any>;
  env: CompactEnvelopeSummary;
  envelopeMode: string;
  envelopeOptions: Array<{ value: string; label: string }>;
  canLockDiameter: boolean;
  onPopulateFromHull: () => void;
  onChangeInput: (patch: Record<string, any>) => void;
  onNavigateToHullPropeller?: () => void;
}> = ({
  state,
  inputs,
  env,
  envelopeMode,
  envelopeOptions,
  canLockDiameter,
  onPopulateFromHull,
  onChangeInput,
  onNavigateToHullPropeller,
}) => {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const hullLoaded = Boolean(state.project?.hull_loaded);
  const opRegime = String(inputs.operating_regime || "transit");
  const isBollard = opRegime === "bollard" || opRegime === "dual_point";
  const speedMs = Number(inputs.ship_speed_ms ?? 8.0);
  const speedKn = speedMs * 1.943844;
  const thrustKn = Number(inputs.thrust_req_kN ?? 0);
  const arr = String(inputs.arrangement || "single");
  const nShafts = arr === "quad" ? 4 : arr === "triple" ? 3 : arr.startsWith("twin") ? 2 : 1;
  const shaftText =
    arr === "quad" ? "4 Shafts" : arr === "triple" ? "3 Shafts" : arr.startsWith("twin") ? "Twin Screw" : "Single Screw";

  return (
    <div
      data-help-id="s3_realistic_system_envelope"
      data-help-label="Stage 3 · Vessel Target & Sizing Law"
      onPointerDown={(e) => syncHelpEvent(e, "s3_realistic_system_envelope", "Stage 3 · Vessel Target & Sizing Law")}
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-2 shadow-xs space-y-2"
    >
      <div className="flex flex-wrap items-start justify-between gap-1.5">
        <div className="min-w-0 flex-1">
          <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1 flex-wrap">
            <ShieldCheck className="w-3 h-3 text-emerald-500 shrink-0" />
            <span className="truncate">{hullLoaded ? env.archetypeLabel : "Standalone Propulsor Target"}</span>
            <span
              className={`px-1 py-0 rounded text-[8.5px] font-mono font-bold border ${
                hullLoaded
                  ? "bg-sky-500/12 text-sky-700 dark:text-sky-300 border-sky-500/30"
                  : "bg-amber-500/12 text-amber-800 dark:text-amber-300 border-amber-500/30"
              }`}
            >
              {hullLoaded ? "HULL-COUPLED" : "STANDALONE"}
            </span>
          </div>
          <div className="text-[11.5px] font-bold text-[var(--text-primary)] break-words tabular-nums">
            {isBollard ? "Bollard Pull (0 kn)" : `${speedKn.toFixed(1)} kn`}
            {" · "}
            {thrustKn > 0
              ? nShafts > 1
                ? `${formatThrustKn(thrustKn)}/shaft (${formatThrustKn(thrustKn * nShafts)} total · Manual)`
                : `${formatThrustKn(thrustKn)} (Manual)`
              : hullLoaded
              ? "Auto Thrust (Hull R_T)"
              : "Auto Thrust"}
            {" · "}
            {shaftText}
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {hullLoaded && (
            <button
              type="button"
              onClick={onPopulateFromHull}
              title="Pull latest speed, resistance, and wake from Stages 1–2"
              className="px-2 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
            >
              <RefreshCw className="w-3 h-3 text-sky-500 shrink-0" />
              <span>Sync Hull</span>
            </button>
          )}
          <button
            type="button"
            aria-label={detailsOpen ? "Hide sizing rule details" : "Show sizing rule details"}
            onClick={() => setDetailsOpen((v) => !v)}
            title="View or customize automatic shipyard sizing rules"
            className={`px-1.5 py-1 rounded-md border text-[10.5px] font-semibold transition-colors ${
              detailsOpen
                ? "bg-sky-600 text-white border-sky-500"
                : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            }`}
          >
            {detailsOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {!hullLoaded && (
        <div className="px-2 py-1 rounded bg-amber-500/10 border border-amber-500/30 text-[10px] text-amber-800 dark:text-amber-200 leading-snug">
          Standalone path active (no hull loaded). Enter D, speed, thrust, wake <em>w</em>, and deduction <em>t</em> directly to design, import, or check.
        </div>
      )}

      {hullLoaded && onNavigateToHullPropeller && (
        <div className="ms-ref-stack text-[10px] text-[var(--text-muted)]">
          <span>Diameter &amp; stern position shared with Hull &amp; Resistance (R1)</span>
          <div className="ms-ref-stack-actions">
            <button
              type="button"
              onClick={onNavigateToHullPropeller}
              className="text-sky-600 dark:text-sky-400 font-semibold hover:underline"
            >
              Hull → Propeller
            </button>
          </div>
        </div>
      )}

      {detailsOpen && (
        <div className="pt-2 border-t border-[var(--border-subtle)]/70 space-y-2 text-[10.5px]">
          <MicroSelect
            label="Shipyard Sizing Rule"
            value={envelopeMode}
            options={envelopeOptions}
            onChange={(v) => onChangeInput({ realistic_envelope_mode: v })}
          />
          {canLockDiameter && envelopeMode !== "manual_strict" && (
            <MicroToggle
              label="Lock Custom Diameter D"
              sub="Keep entered diameter even if D/T exceeds stern clearance guideline"
              checked={Boolean(inputs.lock_user_diameter)}
              onChange={(on) => onChangeInput({ lock_user_diameter: on })}
            />
          )}
          <div className="p-2 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-1 text-[10px] leading-snug text-[var(--text-secondary)]">
            <div className="font-semibold text-[var(--text-primary)]">{cleanTechnicalJargon(env.mcrHeadline)}</div>
            <div>{cleanTechnicalJargon(env.cruiseDetail)}</div>
          </div>
        </div>
      )}
    </div>
  );
};

/**
 * 5 Plain-Language Pass/Fail Headline KPI Cards for the Right Results Summary tab.
 */
export const PlainKpiSummaryGrid: React.FC<{
  state: StudioState;
}> = ({ state }) => {
  const b = state.blade;
  const tiles: ScorecardTile[] = b.scorecards || [];
  const findTile = (pattern: RegExp) =>
    tiles.find((t) => pattern.test(`${t.id} ${t.label}`));

  const pTile = findTile(/power|p_d/i);
  const etaTile = findTile(/eta|efficiency/i);
  const cavTile = findTile(/cav|eri/i);
  const pulseTile = findTile(/pulse|bpf/i);
  const urnTile = findTile(/urn|noise|silent/i);
  const femTile = findTile(/fem|sf|strength|stress/i);

  const ransPt = b.open_water?.rans_point;
  const isStale = Boolean(b.pending_resynth || state.provenance?.stages?.propulsor?.stale || state.provenance?.stages?.blade?.stale);
  const hasCurrentRans = Boolean(ransPt?.KT != null && !isStale);
  const sr = state.commercial?.scale_regime;
  const lam = Math.max(1, Number(sr?.active_scale_ratio || state.project.scale_ratio || 1));
  const isModel = Boolean(sr?.mode === "model" && lam > 1.02);
  const activeD = Number(b.radial_nurbs?.params?.D_m ?? b.inputs?.D_m ?? 0);
  const shipEquivD = isModel && activeD > 0 && activeD < 0.65 ? activeD * lam : activeD;
  const bladeRev = String(state.provenance?.blade_hash || state.provenance?.stages?.propulsor?.hash || "live").slice(0, 8);
  const caseName = state.project.hull_name || state.project.name || "Workspace";

  const matFriendly = b.inputs?.material
    ? FRIENDLY_MATERIAL_NAMES[String(b.inputs.material)] ?? String(b.inputs.material)
    : "Material unspecified";
  const checkLabel = (tile?: ScorecardTile) =>
    !tile?.value || tile.value === "—" ? "NO DATA" : tile.tone === "good" ? "ESTIMATE · PASS" : "ESTIMATE · REVIEW";
  const hasAcoustics = Boolean(urnTile?.value && pulseTile?.value
    && urnTile.value !== "—" && pulseTile.value !== "—");

  const cards: Array<{
    key: string;
    title: string;
    value: string;
    detail: string;
    tone: "good" | "warn" | "bad";
    statusText: string;
    wide?: boolean;
  }> = [
    {
      key: "efficiency",
      title: "Propeller Efficiency",
      value: (() => {
        const raw = etaTile?.value || "";
        const num = parseFloat(raw);
        if (Number.isFinite(num) && num > 0 && num <= 1.2 && !raw.includes("%")) {
          return `${(num * 100).toFixed(1)}%`;
        }
        return raw || "—";
      })(),
      detail: cleanTechnicalJargon(
        hasCurrentRans
          ? `3D MRF RANS point J=${Number(ransPt?.J || 0).toFixed(3)} · ${etaTile?.sub || "Wake-adapted 3D BEM curve"}`
          : etaTile?.sub || "Wake-adapted 3D BEM hydrodynamic estimate"
      ),
      tone: etaTile?.tone || "warn",
      statusText: !etaTile?.value ? "NO DATA" : hasCurrentRans ? "RANS SIGNED" : "ESTIMATE (BEM)",
    },
    {
      key: "power",
      title: "Delivered Shaft Power",
      value: pTile?.value || "—",
      detail: cleanTechnicalJargon(pTile?.sub || "Calm-water BEM estimate & shaft speed"),
      tone: pTile?.tone || "warn",
      statusText: !pTile?.value ? "NO DATA" : hasCurrentRans ? "RANS + BEM" : "ESTIMATE (BEM)",
    },
    {
      key: "cavitation",
      title: "Cavitation Safety",
      value: (() => {
        const sub = cavTile?.sub || "";
        if (/minimal/i.test(sub)) return "Minimal Risk";
        if (/low/i.test(sub)) return "Low Risk";
        if (/moderate/i.test(sub)) return "Moderate";
        return cavTile?.value ? `Index ${cavTile.value}` : "—";
      })(),
      detail: cleanTechnicalJargon(cavTile?.sub || "BEM sheet & tip-vortex cavitation screening"),
      tone: cavTile?.tone || "warn",
      statusText: checkLabel(cavTile),
    },
    {
      key: "noise_pulse",
      title: "Noise & Hull Vibration",
      value: urnTile?.value ? `${urnTile.value} margin` : pulseTile?.value || "—",
      detail: cleanTechnicalJargon(
        pulseTile?.value
          ? `Hull pressure pulse ${pulseTile.value}${urnTile?.sub ? ` · ${urnTile.sub}` : ""}`
          : urnTile?.sub || "Empirical/BEM noise & blade-rate pulse screening"
      ),
      tone:
        urnTile?.tone === "bad" || pulseTile?.tone === "bad"
          ? "bad"
          : !hasAcoustics || urnTile?.tone !== "good" || pulseTile?.tone !== "good"
          ? "warn"
          : "good",
      statusText:
        urnTile?.tone === "bad" || pulseTile?.tone === "bad"
          ? "ESTIMATE · LIMIT"
          : !hasAcoustics
          ? "INCOMPLETE"
          : urnTile?.tone === "good" && pulseTile?.tone === "good"
          ? "ESTIMATE · PASS"
          : "ESTIMATE · REVIEW",
    },
    {
      key: "strength",
      title: "Blade Structural Strength",
      value: femTile?.value ? femTile.value.replace(/^SF\s*/i, "Safety Factor ") : "—",
      detail: `${matFriendly} · ${String(b.inputs?.class_society || "FEM rule screening (not formal class approval)")}`,
      tone: femTile?.tone || "warn",
      statusText: checkLabel(femTile),
      wide: true,
    },
  ];

  const badgeCls = (tone: "good" | "warn" | "bad") =>
    tone === "good"
      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30"
      : tone === "bad"
      ? "bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35"
      : "bg-amber-500/18 text-amber-800 dark:text-amber-300 border-amber-500/35";

  return (
    <div data-testid="propulsor-plain-kpi-grid" className="space-y-1.5">
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1.5 text-[10px] font-mono tabular-nums text-[var(--text-secondary)] space-y-0.5">
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span>
            Case: <strong className="text-[var(--text-primary)]">{caseName}</strong> · Rev {bladeRev} ({isStale ? "STALE" : "Current"})
          </span>
          <span>
            {isModel
              ? `Model 1:${lam.toFixed(2)} (D=${activeD.toFixed(3)} m · Ship D=${shipEquivD.toFixed(3)} m)`
              : `Ship 1:1 (D=${activeD.toFixed(3)} m)`}
          </span>
        </div>
        <div className="font-sans text-[9.5px] text-[var(--text-muted)]">
          Evidence Scope:{" "}
          {hasCurrentRans
            ? `Open-water 3D MRF RANS point (${ransPt?.mrf_mode || "periodic"}, ${Number(ransPt?.mesh_cells || 0).toLocaleString()} cells) + 3D BEM & Tet10 FEM screening (not formal class approval).`
            : "3D Morino BEM + Tet10 FEM 5-gate screening estimate (no 3D MRF RANS sign-off; not formal class approval)."}
        </div>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {cards.map((c) => (
          <div
            key={c.key}
            className={`rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs flex flex-col justify-between gap-1 ${
              c.wide ? "sm:col-span-2" : ""
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="text-[11px] font-semibold text-[var(--text-secondary)]">{c.title}</span>
              <span className={`px-1.5 py-0.5 rounded border text-[9.5px] font-mono font-bold ${badgeCls(c.tone)}`}>
                {c.statusText}
              </span>
            </div>
            <div className="text-[18px] font-extrabold tracking-tight text-[var(--text-primary)] tabular-nums">
              {c.value}
            </div>
            <div className="text-[10.5px] text-[var(--text-muted)] leading-snug break-words" title={c.detail}>
              {c.detail}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

/**
 * Clean Recommended Fix Card (shown only when a design violates a gate).
 */
export const CompactUpgradeAdvisorCard: React.FC<{
  upgrade: RecommendedSystemUpgradePayload | null | undefined;
  onApply?: (patch?: Record<string, any>) => void;
}> = ({ upgrade, onApply }) => {
  if (!upgrade || (!upgrade.available && !upgrade.needed)) return null;
  return (
    <div className="rounded-xl border border-amber-500/50 bg-amber-500/10 p-3 space-y-2 text-[11.5px]">
      <div className="flex items-start justify-between gap-2">
        <div className="space-y-0.5 min-w-0">
          <div className="font-bold text-[var(--text-primary)] flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            <span>{upgrade.headline || "Design Adjustment Recommended"}</span>
          </div>
          {upgrade.summary && (
            <p className="text-[11px] text-[var(--text-secondary)] leading-snug">{upgrade.summary}</p>
          )}
        </div>
        {onApply && (
          <button
            type="button"
            onClick={() => onApply(upgrade.apply_patch)}
            className="px-2.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[11px] flex items-center gap-1 shrink-0 shadow-xs"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Apply Fix</span>
          </button>
        )}
      </div>
    </div>
  );
};

/**
 * Clean, readable Propulsor Architecture Comparison Card (replaces the crushed 21-line 13-column table,
 * with a 1-click full-screen comparison modal for engineers who want all 13 metrics).
 */
export const CompactArchitectureList: React.FC<{
  tournament: PropulsorArchitectureTournament | null | undefined;
  activeDiameterM?: number | null;
  activeShaftCount?: number | null;
  onApplyCandidate?: (patch: Record<string, any>) => void;
}> = ({ tournament, activeDiameterM, activeShaftCount, onApplyCandidate }) => {
  const [modalOpen, setModalOpen] = useState(false);
  if (!tournament || !Array.isArray(tournament.candidates) || tournament.candidates.length === 0) {
    return null;
  }
  const nEval = tournament.evaluated_count ?? tournament.n_evaluated ?? tournament.candidates.length;
  const nComp =
    tournament.compliant_count ??
    tournament.n_compliant ??
    tournament.candidates.filter((c) => c.compliant).length;
  const topCand = tournament.candidates[0];
  const topDiffersFromActive =
    activeDiameterM != null &&
    activeDiameterM > 0 &&
    topCand?.D_m != null &&
    (Math.abs(Number(topCand.D_m) - activeDiameterM) > 0.03 ||
      (activeShaftCount != null && Number(topCand.n_propellers || 1) !== activeShaftCount));

  return (
    <div
      data-help-id="s3_architecture_tournament"
      data-help-label="Stage 3 · Propulsor Family Comparison"
      onPointerDown={(e) => syncHelpEvent(e, "s3_architecture_tournament", "Stage 3 · Propulsor Family Comparison")}
      className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2 shadow-xs"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Award className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0" />
          <span className="text-[12px] font-bold text-[var(--text-primary)] truncate">
            Screened Propulsor Options ({nComp}/{nEval} Pass)
          </span>
        </div>
        <button
          type="button"
          onClick={() => setModalOpen(true)}
          className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1 shrink-0"
        >
          <Maximize2 className="w-3 h-3 text-sky-500" />
          <span>Full Table</span>
        </button>
      </div>

      <div className="text-[10px] text-[var(--text-muted)] leading-snug">
        <span className="font-mono font-bold text-sky-700 dark:text-sky-300">ESTIMATE (BEM+FEM Screening)</span> · Screened alternative layouts (each row shows candidate shaft count × candidate diameter).{" "}
        {topDiffersFromActive && activeDiameterM
          ? `Active synthesized design is ${activeShaftCount || 1} × Ø${activeDiameterM.toFixed(3)} m (candidate D=${Number(topCand?.D_m || 0).toFixed(3)} m); clicking Use applies that candidate's shaft/D/RPM setup and re-synthesizes.`
          : "Clicking Use copies that candidate's setup into Propulsor Setup and re-synthesizes."}
      </div>

      <div className="space-y-1.5">
        {tournament.candidates.slice(0, 4).map((c, idx) => {
          const isWin = Boolean(c.is_winner || (tournament.winner_id && c.id === tournament.winner_id));
          const rawEta = Number(c.eta_D || 0);
          const etaPct = Math.max(0, rawEta <= 1.5 ? rawEta * 100 : rawEta);
          const pdTotKw = Number(c.P_D_total_kW || 0);
          return (
            <div
              key={c.id || idx}
              className={`rounded-lg border px-2.5 py-2 flex items-center justify-between gap-2 text-[11px] ${
                isWin
                  ? "border-emerald-500/45 bg-emerald-500/10"
                  : "border-[var(--border-subtle)]/70 bg-[var(--bg-card)]/70"
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-[10px] font-bold text-[var(--text-muted)]">#{c.rank ?? idx + 1}</span>
                  <span className="font-semibold text-[var(--text-primary)] truncate" title={c.label}>
                    {c.label}
                  </span>
                  {isWin && (
                    <span className="px-1.5 py-0 rounded bg-emerald-600 text-white font-mono text-[8.5px] font-bold shrink-0">
                      SELECTED
                    </span>
                  )}
                </div>
                <div className="text-[10px] font-mono tabular-nums text-[var(--text-muted)] truncate">
                  {c.n_propellers || 1}×{c.Z}B · Cand. Ø{Number(c.D_m || 0) > 0 && Number(c.D_m || 0) < 1 ? Number(c.D_m || 0).toFixed(3) : Number(c.D_m || 0).toFixed(2)} m · {Number(c.rpm || 0).toFixed(0)} RPM ·{" "}
                  {etaPct.toFixed(1)}% eff · {pdTotKw > 0 ? `${pdTotKw.toFixed(0)} kW total` : "—"}
                </div>
              </div>

              <div className="shrink-0">
                {isWin ? (
                  <span className="inline-flex items-center gap-0.5 text-[10px] font-bold text-emerald-700 dark:text-emerald-400">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Active
                  </span>
                ) : onApplyCandidate && c.apply_patch ? (
                  <button
                    type="button"
                    title={`Apply Candidate #${c.rank ?? idx + 1} (${c.label}, ${c.n_propellers || 1} × Ø${Number(c.D_m || 0) > 0 && Number(c.D_m || 0) < 1 ? Number(c.D_m || 0).toFixed(3) : Number(c.D_m || 0).toFixed(2)} m) into Setup and re-synthesize`}
                    onClick={() => onApplyCandidate(c.apply_patch!)}
                    className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
                  >
                    Use
                  </button>
                ) : null}
              </div>
            </div>
          );
        })}
      </div>

      {/* Full Wide Comparison Modal */}
      {modalOpen && (
        <div className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="w-full max-w-5xl max-h-[85vh] rounded-xl bg-[var(--bg-panel)] border border-[var(--border-subtle)] shadow-2xl flex flex-col overflow-hidden">
            <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between">
              <div>
                <div className="text-[14px] font-bold text-[var(--text-primary)]">
                  Propulsor Family Comparison Matrix ({nComp}/{nEval} Compliant)
                </div>
                {tournament.selection_rationale && (
                  <div className="text-[11px] text-[var(--text-secondary)]">{tournament.selection_rationale}</div>
                )}
              </div>
              <button
                type="button"
                aria-label="Close comparison matrix"
                title="Close comparison matrix"
                onClick={() => setModalOpen(false)}
                className="p-1.5 rounded-lg hover:bg-[var(--bg-hover)] text-[var(--text-muted)]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 overflow-auto">
              <table className="w-full text-left border-collapse font-mono text-[11px]">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)] font-sans text-[10px] uppercase">
                    <th className="py-1.5 pr-2">#</th>
                    <th className="py-1.5 pr-3">Architecture</th>
                    <th className="py-1.5 pr-2">Blades · Ø · RPM</th>
                    <th className="py-1.5 pr-2 text-right">Efficiency</th>
                    <th className="py-1.5 pr-2 text-right">Power</th>
                    <th className="py-1.5 pr-2 text-right">Pulse</th>
                    <th className="py-1.5 pr-2 text-right">Noise</th>
                    <th className="py-1.5 pr-2 text-right">Safety</th>
                    <th className="py-1.5 pr-2">Checks</th>
                    <th className="py-1.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]/50">
                  {tournament.candidates.map((c, idx) => {
                    const isWin = Boolean(c.is_winner || (tournament.winner_id && c.id === tournament.winner_id));
                    const rawEta = Number(c.eta_D || 0);
                    const etaPct = Math.max(0, rawEta <= 1.5 ? rawEta * 100 : rawEta);
                    return (
                      <tr key={c.id || idx} className={isWin ? "bg-emerald-500/10 font-semibold" : "hover:bg-[var(--bg-hover)]"}>
                        <td className="py-2 pr-2">{c.rank ?? idx + 1}</td>
                        <td className="py-2 pr-3 font-sans">{c.label}</td>
                        <td className="py-2 pr-2">
                          {c.Z}B · {Number(c.D_m || 0) > 0 && Number(c.D_m || 0) < 1 ? Number(c.D_m || 0).toFixed(3) : Number(c.D_m || 0).toFixed(2)}m · {Number(c.rpm || 0).toFixed(0)}
                        </td>
                        <td className="py-2 pr-2 text-right font-bold text-emerald-600 dark:text-emerald-400">
                          {etaPct.toFixed(1)}%
                        </td>
                        <td className="py-2 pr-2 text-right">{Number(c.P_D_total_kW || 0).toFixed(0)} kW</td>
                        <td className="py-2 pr-2 text-right">{Number(c.dp_1BPF_kPa || 0).toFixed(2)} kPa</td>
                        <td className="py-2 pr-2 text-right">
                          {Number(c.urn_margin_dB || 0) >= 0 ? `+${Number(c.urn_margin_dB || 0).toFixed(1)}` : Number(c.urn_margin_dB || 0).toFixed(1)} dB
                        </td>
                        <td className="py-2 pr-2 text-right">SF {Number(c.sf_min || 0).toFixed(2)}</td>
                        <td className="py-2 pr-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold ${
                              c.compliant
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                : "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                            }`}
                          >
                            {c.compliant ? "PASS" : "LIMIT"}
                          </span>
                        </td>
                        <td className="py-2 text-right">
                          {isWin ? (
                            <span className="text-emerald-600 dark:text-emerald-400 font-sans font-bold">Active</span>
                          ) : onApplyCandidate && c.apply_patch ? (
                            <button
                              type="button"
                              onClick={() => {
                                onApplyCandidate(c.apply_patch!);
                                setModalOpen(false);
                              }}
                              className="px-2.5 py-1 rounded bg-adriti-navy text-white dark:bg-sky-600 font-sans font-semibold text-[10.5px]"
                            >
                              Apply
                            </button>
                          ) : null}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

const FRIENDLY_EXPORT_LABELS: Record<string, string> = {
  step: "Full Assembly STEP (.step)",
  running_step: "Running Blade Solid (.step)",
  unloaded_step: "Cold CNC Pre-Twisted Solid (.step)",
  rotor_step: "Rotor & Hub STEP (.step)",
  iges: "Full Assembly IGES (.igs)",
  running_iges: "Running Blade IGES (.igs)",
  manufacturing_unloaded_igs: "Cold CNC Pre-Twisted IGES (.igs)",
  rotor_iges: "Rotor & Hub IGES (.igs)",
  rhino_3dm: "Rhino NURBS Archive (.3dm)",
  nurbs_3dm: "Rhino NURBS Archive (.3dm)",
  running_3dm: "Running Blade Rhino (.3dm)",
  cmm_csv: "5-Axis CMM Inspection (.csv)",
  offsets_csv: "ISO 484 Section Offsets (.csv)",
  offsets_xlsx: "ISO 484 Section Offsets (.xlsx)",
  openwater_periodic_step: "1/Z Single-Passage STEP (.step)",
  periodic_sector_step: "1/Z Single-Passage STEP (.step)",
  openwater_periodic_stl: "1/Z Named-Zones Surface (.stl)",
  pyfluent_periodic_script: "PyFluent Automated Workflow (.py)",
  fluent_periodic_journal: "Ansys Fluent Solver Journal (.jou)",
  cfd_domain_step: "360° Full Rotor Domain (.step)",
  openwater_full_mrf_step: "360° Full Rotor Domain (.step)",
  openwater_full_mrf_stl: "360° Full Rotor Surface (.stl)",
  stl: "Watertight Rotor Mesh (.stl)",
  mesh_stl: "Watertight Rotor Mesh (.stl)",
  pff: "Propeller Free-Form (.pff)",
};

/**
 * Clean 3-Card Grouped Exports & Report View:
 * Replaces the 18-pill raw filename cloud and the 3 duplicate HTML/PDF report strips!
 */
export const GroupedDeliverablesPanel: React.FC<{
  state: StudioState;
  onExportCad: () => Promise<void> | void;
  onBuildFluentPeriodicDomain?: () => Promise<void>;
  onBuildFullMrfDomain?: () => void;
  onRunRansSignoff?: () => void;
  onOpenPath: (path: string) => void;
  onOpenReportsHub?: (tab?: ReportsSubTabId) => void;
  onBuildBladeDossier?: () => Promise<void>;
}> = ({
  state,
  onExportCad,
  onBuildFluentPeriodicDomain,
  onBuildFullMrfDomain,
  onRunRansSignoff,
  onOpenPath,
  onOpenReportsHub,
  onBuildBladeDossier,
}) => {
  const b = state.blade;
  const [cadBusy, setCadBusy] = useState(false);
  const [cfdBusy, setCfdBusy] = useState(false);
  const [dossierBusy, setDossierBusy] = useState(false);
  const [showAuxFiles, setShowAuxFiles] = useState(false);
  const [previewReportOpen, setPreviewReportOpen] = useState(false);
  const [previewFormat, setPreviewFormat] = useState<"html" | "pdf">("html");
  const [previewProbe, setPreviewProbe] = useState<{ status: "idle" | "probing" | "ready" | "error"; error?: string }>({
    status: "idle",
  });
  const [probeRetryTick, setProbeRetryTick] = useState(0);
  const [dossierSeq, setDossierSeq] = useState(1);
  const [propDossierLayer, setPropDossierLayer] = useState<DossierLayerId>("all");
  const iframeRef = React.useRef<HTMLIFrameElement | null>(null);

  const allEntries = Object.entries(b.cad_files || {}).filter(
    ([k, p]) => Boolean(p) && !/usd|\.usda|\.usdc|^html$|^pdf$/i.test(`${k} ${p}`)
  );

  const isFluentEntry = (k: string) =>
    /periodic|fluent|pyfluent|mrf|cfd_domain/i.test(k);
  const isPrimaryCadEntry = (k: string) =>
    !isFluentEntry(k) && /step|iges|igs|3dm|cmm|offsets/i.test(k);

  const cadFiles = allEntries.filter(([k]) => isPrimaryCadEntry(k));
  const fluentFiles = allEntries.filter(([k]) => isFluentEntry(k));
  const auxFiles = allEntries.filter(([k]) => !isPrimaryCadEntry(k) && !isFluentEntry(k));

  const propPdf = b.cad_files?.pdf || state.reports_hub?.propulsor?.pdf || null;
  const propHtml = b.cad_files?.html || state.reports_hub?.propulsor?.html || null;
  const bladeRev = String(state.provenance?.blade_hash || state.provenance?.stages?.blade?.hash || "live").slice(0, 8);
  const bladeStale = Boolean(b.pending_resynth || state.provenance?.stages?.blade?.stale);
  const pSlug = String(state.project.name || "project").replace(/[^A-Za-z0-9._-]+/g, "_");
  const resolvedPreviewFormat: "html" | "pdf" =
    previewFormat === "pdf" && propPdf ? "pdf" : propHtml ? "html" : "pdf";
  const activePreviewPath = resolvedPreviewFormat === "pdf" ? propPdf : propHtml;
  const activePreviewUrl = activePreviewPath ? `${getFilePreviewUrl(activePreviewPath)}&v=${dossierSeq}` : "";

  React.useEffect(() => {
    if (!previewReportOpen || !activePreviewUrl) {
      setPreviewProbe({ status: "idle" });
      return;
    }
    const ctrl = new AbortController();
    setPreviewProbe({ status: "probing" });
    fetch(activePreviewUrl, {
      method: "GET",
      headers: { Range: "bytes=0-1023" },
      signal: ctrl.signal,
    })
      .then(async (res) => {
        if (!res.ok && res.status !== 206) {
          let detail = `HTTP ${res.status} ${res.statusText}`;
          try {
            const txt = await res.text();
            if (txt) {
              try {
                const j = JSON.parse(txt);
                detail = j?.detail ? `${res.status}: ${j.detail}` : detail;
              } catch {
                detail = `${res.status}: ${txt.slice(0, 140)}`;
              }
            }
          } catch {
            // ignore body parse failure
          }
          setPreviewProbe({ status: "error", error: detail });
          return;
        }
        setPreviewProbe({ status: "ready" });
      })
      .catch((err) => {
        if (ctrl.signal.aborted) return;
        setPreviewProbe({ status: "error", error: err?.message || "Failed to load dossier preview" });
      });
    return () => ctrl.abort();
  }, [previewReportOpen, activePreviewUrl, probeRetryTick]);

  const renderDownloadPill = (k: string, path: string) => {
    const label =
      FRIENDLY_EXPORT_LABELS[k] ||
      FRIENDLY_EXPORT_LABELS[k.toLowerCase()] ||
      k.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
    return (
      <div
        key={k}
        className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[11px] overflow-hidden"
      >
        <a
          href={getFileDownloadUrl(path)}
          download
          title={`Download ${path.split(/[/\\]/).pop()}`}
          className="flex-1 flex items-center gap-1.5 px-2.5 py-1.5 hover:bg-[var(--bg-hover)] text-[var(--text-primary)] font-medium truncate"
        >
          <Download className="w-3.5 h-3.5 text-sky-500 shrink-0" />
          <span className="truncate">{label}</span>
        </a>
        <button
          type="button"
          onClick={() => onOpenPath(path)}
          aria-label={`Open ${label} on this workstation`}
          title="Open file on this workstation"
          className="px-2 py-1.5 border-l border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] shrink-0"
        >
          <ExternalLink className="w-3.5 h-3.5" />
        </button>
      </div>
    );
  };

  return (
    <div
      data-help-id="s3_analytics_cad_openusd"
      data-help-label="Stage 3 · CAD, Ansys Fluent & Report Exports"
      onPointerDown={(e) => syncHelpEvent(e, "s3_analytics_cad_openusd", "Stage 3 · CAD, Ansys Fluent & Report Exports")}
      className="space-y-3"
    >
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
        <div>
          <span className="font-bold text-[var(--text-primary)]">Exports Grouped by Purpose &amp; Revision</span>
          <span className="text-[var(--text-muted)] ml-1.5">
            (1) Manufacturing CAD &amp; CNC · (2) Ansys Fluent Rotor CFD · (3) Engineering Dossier
          </span>
        </div>
        <span
          className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold border ${
            bladeStale
              ? "bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35"
              : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35"
          }`}
        >
          Rev {bladeRev} · {bladeStale ? "Inputs Changed — Regenerate Exports" : "Matches Active Design"}
        </span>
      </div>

      {/* Card 1: Production 3D CAD (STEP AP242, IGES 5.3, Rhino .3dm & ISO 484) */}
      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 space-y-2.5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[12.5px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
              <Box className="w-4 h-4 text-sky-500" />
              <span>Production 3D CAD &amp; CNC Inspection</span>
              <span
                className={`px-1.5 py-0.2 rounded font-mono text-[9px] font-bold ${
                  cadFiles.length > 0
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "bg-slate-500/15 text-[var(--text-muted)]"
                }`}
              >
                {cadFiles.length > 0 ? `READY · ${cadFiles.length} FILES` : "NOT GENERATED"}
              </span>
            </div>
            <div className="text-[10.5px] text-[var(--text-muted)]">
              Purpose: CAM/CNC &amp; Naval CAD · Formats: STEP AP242, IGES 5.3, Rhino .3dm &amp; ISO 484 CSV/XLSX
            </div>
          </div>
          <button
            type="button"
            disabled={cadBusy}
            onClick={async () => {
              setCadBusy(true);
              try {
                await onExportCad();
              } finally {
                setCadBusy(false);
              }
            }}
            className="px-3 py-1.5 rounded-lg bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white disabled:opacity-50 text-[11px] font-bold flex items-center gap-1.5 shadow-xs"
          >
            {cadBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Box className="w-3.5 h-3.5" />}
            <span>{cadFiles.length > 0 ? "Refresh CAD Files" : "Generate Production CAD"}</span>
          </button>
        </div>

        {cadFiles.length > 0 ? (
          <div className="grid grid-cols-1 gap-1.5">{cadFiles.map(([k, p]) => renderDownloadPill(k, p))}</div>
        ) : (
          <div className="text-[11px] text-[var(--text-muted)] bg-[var(--bg-card)] rounded-lg p-2.5 border border-dashed border-[var(--border-subtle)]">
            Click <strong>Generate Production CAD</strong> to export running and pre-twisted CNC solids.
          </div>
        )}

        {auxFiles.length > 0 && (
          <div>
            <button
              type="button"
              onClick={() => setShowAuxFiles((v) => !v)}
              className="text-[10.5px] font-semibold text-sky-600 dark:text-sky-400 hover:underline flex items-center gap-1"
            >
              <span>{showAuxFiles ? "Hide auxiliary mesh & data files" : `Show ${auxFiles.length} auxiliary files (.stl, .json, .pff)`}</span>
              {showAuxFiles ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>
            {showAuxFiles && (
              <div className="mt-1.5 grid grid-cols-1 gap-1.5">
                {auxFiles.map(([k, p]) => renderDownloadPill(k, p))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Card 2: Ansys Fluent Rotor CFD Package */}
      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 space-y-2.5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[12.5px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-emerald-500" />
              <span>Ansys Fluent Rotor CFD Setup</span>
              <span
                className={`px-1.5 py-0.2 rounded font-mono text-[9px] font-bold ${
                  fluentFiles.length > 0
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "bg-slate-500/15 text-[var(--text-muted)]"
                }`}
              >
                {fluentFiles.length > 0 ? `READY · ${fluentFiles.length} FILES` : "ON DEMAND"}
              </span>
            </div>
            <div className="text-[10.5px] text-[var(--text-muted)]">
              Purpose: Open-Water &amp; Full-Wheel MRF CFD · 1/Z periodic domain (80% smaller mesh) + PyFluent scripts
            </div>
          </div>
          {onBuildFluentPeriodicDomain && (
            <button
              type="button"
              data-testid="build-fluent-periodic-btn"
              disabled={cfdBusy}
              onClick={async () => {
                setCfdBusy(true);
                try {
                  await onBuildFluentPeriodicDomain();
                } finally {
                  setCfdBusy(false);
                }
              }}
              className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50 text-[11px] font-bold flex items-center gap-1.5 shadow-xs"
            >
              {cfdBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>1/Z Periodic Fluent Package</span>
            </button>
          )}
        </div>

        {fluentFiles.length > 0 && (
          <div className="grid grid-cols-1 gap-1.5">{fluentFiles.map(([k, p]) => renderDownloadPill(k, p))}</div>
        )}

        {(onBuildFullMrfDomain || onRunRansSignoff) && (
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            {onBuildFullMrfDomain && (
              <button
                type="button"
                onClick={onBuildFullMrfDomain}
                className="px-2.5 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
              >
                Export 360° Full Rotor STEP
              </button>
            )}
            {onRunRansSignoff && (
              <button
                type="button"
                onClick={onRunRansSignoff}
                className="px-2.5 py-1 rounded-md border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-700 dark:text-sky-300 text-[10.5px] font-semibold"
              >
                Run Local Ansys Fluent MRF Solve
              </button>
            )}
          </div>
        )}
      </div>

      {/* Card 3: Propeller Engineering Report & Inline Preview */}
      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 space-y-2.5 shadow-xs">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-[12.5px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
              <FileText className="w-4 h-4 text-amber-500" />
              <span>Propeller Engineering Dossier</span>
              <span
                className={`px-1.5 py-0.2 rounded font-mono text-[9px] font-bold ${
                  propHtml || propPdf
                    ? bladeStale
                      ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                      : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "bg-slate-500/15 text-[var(--text-muted)]"
                }`}
              >
                {propHtml || propPdf ? (bladeStale ? "STALE · REBUILD" : "AVAILABLE") : "NOT BUILT"}
              </span>
            </div>
            <div className="text-[10.5px] text-[var(--text-muted)]">
              Purpose: Formal Review &amp; Archive · Formats: Interactive HTML &amp; Print PDF (Rev {bladeRev})
            </div>
          </div>
          <HelpIconButton topicId="s5_discipline_reports" label="Propeller Engineering Dossier" />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {propPdf && (
            <button
              type="button"
              onClick={() =>
                api.exportSingleReport({
                  source_path: propPdf,
                  suggested_name: `${pSlug}_Propulsor_3D_Dossier.pdf`,
                })
              }
              className="px-2.5 py-1.5 rounded-lg bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11px] font-bold flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" /> Export PDF
            </button>
          )}
          {propHtml && (
            <button
              type="button"
              onClick={() =>
                api.exportSingleReport({
                  source_path: propHtml,
                  suggested_name: `${pSlug}_Propulsor_3D_Dossier.html`,
                })
              }
              className="px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5 text-sky-500" /> Export HTML
            </button>
          )}
          {(propHtml || propPdf) && (
            <>
              <button
                type="button"
                onClick={() => setPreviewReportOpen((v) => !v)}
                className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-semibold flex items-center gap-1 ${
                  previewReportOpen
                    ? "border-amber-500 bg-amber-500/15 text-amber-800 dark:text-amber-300"
                    : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>{previewReportOpen ? "Hide Preview" : "Preview Inline"}</span>
              </button>
              <button
                type="button"
                onClick={() => onOpenPath((propHtml || propPdf)!)}
                title="Open dossier externally in default browser or PDF viewer"
                className="px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
              >
                <ExternalLink className="w-3.5 h-3.5 text-sky-500" />
                <span>Open</span>
              </button>
            </>
          )}
          {onBuildBladeDossier && (
            <button
              type="button"
              disabled={dossierBusy}
              onClick={async () => {
                setDossierBusy(true);
                try {
                  await onBuildBladeDossier();
                  setDossierSeq((s) => s + 1);
                } finally {
                  setDossierBusy(false);
                }
              }}
              className="px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
            >
              {dossierBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5 text-emerald-500" />}
              <span>Rebuild</span>
            </button>
          )}
          {onOpenReportsHub && (
            <button
              type="button"
              onClick={() => onOpenReportsHub("propulsor")}
              className="px-2.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-bold flex items-center gap-1 ml-auto"
            >
              <span>6 · All Dossiers</span>
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {previewReportOpen && activePreviewPath && (
          <div className="pt-2 border-t border-[var(--border-subtle)] space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              {propHtml && propPdf ? (
                <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
                  <button
                    type="button"
                    onClick={() => setPreviewFormat("html")}
                    className={`px-2 py-0.5 rounded ${
                      resolvedPreviewFormat === "html"
                        ? "bg-adriti-navy text-white dark:bg-sky-600"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    HTML Dossier
                  </button>
                  <button
                    type="button"
                    onClick={() => setPreviewFormat("pdf")}
                    className={`px-2 py-0.5 rounded ${
                      resolvedPreviewFormat === "pdf"
                        ? "bg-adriti-navy text-white dark:bg-sky-600"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    PDF Dossier
                  </button>
                </div>
              ) : (
                <span className="text-[10.5px] font-mono text-[var(--text-muted)]">
                  Previewing {resolvedPreviewFormat.toUpperCase()} Dossier
                </span>
              )}
              <button
                type="button"
                onClick={() => onOpenPath(activePreviewPath)}
                className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
              >
                <ExternalLink className="w-3 h-3 text-sky-500" />
                <span>Open {resolvedPreviewFormat.toUpperCase()} Externally</span>
              </button>
            </div>

            {resolvedPreviewFormat === "html" && previewProbe.status !== "error" && (
              <DossierThreeLayerBar
                activeLayer={propDossierLayer}
                onSelectLayer={(nextLayer) => {
                  setPropDossierLayer(nextLayer);
                  dispatchDossierLayerToIframe(iframeRef.current, nextLayer, activePreviewUrl);
                }}
                compact
              />
            )}

            {previewProbe.status === "probing" && (
              <div className="px-3 py-2 rounded-lg border border-sky-500/30 bg-sky-500/10 text-[11px] flex items-center gap-2 text-[var(--text-secondary)]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-500" />
                <span>Checking {resolvedPreviewFormat.toUpperCase()} preview availability…</span>
              </div>
            )}

            {previewProbe.status === "error" ? (
              <div
                role="alert"
                className="rounded-lg border border-rose-500/45 bg-rose-500/10 p-3 space-y-2 text-[11.5px]"
              >
                <div className="font-bold text-rose-700 dark:text-rose-300 flex items-center gap-1.5">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>Embedded {resolvedPreviewFormat.toUpperCase()} Preview Unavailable</span>
                </div>
                <div className="text-[11px] text-[var(--text-secondary)] font-mono break-all">
                  {previewProbe.error || "Preview request failed."}
                </div>
                <div className="text-[10px] text-[var(--text-muted)] font-mono break-all">
                  File: {activePreviewPath}
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onOpenPath(activePreviewPath)}
                    className="px-2.5 py-1 rounded bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white font-bold text-[11px] flex items-center gap-1"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                    <span>Open Externally</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setProbeRetryTick((t) => t + 1)}
                    className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] font-semibold text-[11px] flex items-center gap-1"
                  >
                    <RefreshCw className="w-3 h-3" />
                    <span>Retry Preview</span>
                  </button>
                  <a
                    href={getFileDownloadUrl(activePreviewPath)}
                    download
                    className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] font-semibold text-[11px] flex items-center gap-1"
                  >
                    <Download className="w-3 h-3 text-sky-500" />
                    <span>Download</span>
                  </a>
                </div>
              </div>
            ) : (
              <iframe
                ref={iframeRef}
                key={`${activePreviewPath}:${dossierSeq}:${probeRetryTick}`}
                src={activePreviewUrl}
                onLoad={() => {
                  if (resolvedPreviewFormat === "html" && propDossierLayer !== "all") {
                    dispatchDossierLayerToIframe(iframeRef.current, propDossierLayer, activePreviewUrl);
                  }
                }}
                onError={() => {
                  setPreviewProbe({
                    status: "error",
                    error: `Embedded ${resolvedPreviewFormat.toUpperCase()} frame could not render.`,
                  });
                }}
                title="Propeller Engineering Report Preview"
                className="w-full h-[520px] rounded-lg border border-[var(--border-subtle)] bg-white"
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
};
