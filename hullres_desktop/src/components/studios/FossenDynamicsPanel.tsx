import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Code2,
  Compass,
  Database,
  Download,
  FileCode2,
  FolderPlus,
  Layers,
  Maximize2,
  Navigation,
  Play,
  Plus,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  Waves,
  X,
  RotateCcw,
} from "lucide-react";
import { api } from "../../api/client";
import {
  FossenAutopilotData,
  FossenCrashStopData,
  FossenModelPayload,
  FossenSeakeepingData,
  InspectorDetailMode,
  InspectorSubjectId,
  PendingEditEntry,
  SeaTrialReplayPayload,
  StudioId,
  StudioState,
  ValidationFieldError,
} from "../../types";
import { MultiCurveChart } from "../charts/EngineeringCharts";
import {
  AccordionSection,
  HelpIconButton,
  LinkedParamSummary,
  MicroNumberInput,
  MicroSelect,
  MicroToggle,
  ProvenanceBadge,
  StatusBadge,
  resolveEffectiveScaleInfo,
  resolveStageProvenance,
  syncHelpEvent,
  syncHelpPanel,
} from "../ui/Primitives";

const DYNAMICS_SUBJECT_META: Record<string, { title: string; subtitle: string; helpTopicId: string }> = {
  maneuvering_turning: {
    title: "35° Turning Circle",
    subtitle: "IMO MSC.137(76) advance, tactical diameter & steady heel",
    helpTopicId: "s2_fossen_maneuvering",
  },
  maneuvering_zigzag: {
    title: "10°/10° & 20°/20° Zig-Zag",
    subtitle: "Kempf overshoot angles, Nomoto K/T & yaw checking",
    helpTopicId: "s2_fossen_maneuvering",
  },
  crash_stop: {
    title: "Emergency Crash-Stop",
    subtitle: "4-quadrant full-astern stopping reach & prime-mover reversal",
    helpTopicId: "s2_crash_stop_4q",
  },
  autopilot: {
    title: "Mission Autopilot (ILOS)",
    subtitle: "Waypoint channel tracking under wind & cross-current",
    helpTopicId: "s2_ilos_autopilot_replay",
  },
  seakeeping: {
    title: "Seakeeping & Helo SHOL",
    subtitle: "2.5D strip RAOs, STANAG/NORDFORSK polar & fin roll damping",
    helpTopicId: "s2_seakeeping_polar_360",
  },
};

function sanitizeCrashStopReplayForPropulsor(
  rep: SeaTrialReplayPayload | undefined,
  isCppProp: boolean
): SeaTrialReplayPayload | undefined {
  if (!rep) return undefined;
  if (isCppProp) return rep;
  const fixedTitle = String(rep.title || "Crash-Stop Replay")
    .replace(/CPP\s*Blade\s*Slew/gi, "Shaft Reversal (FPP)")
    .replace(/\bCPP\b/g, "FPP");
  return {
    ...rep,
    title: fixedTitle,
    is_cpp: false,
    propulsor_kind: "fpp",
  };
}

function resolveCrashStopDisplayLabel(cs: FossenCrashStopData, isCppProp: boolean): string {
  const rawMode = String(cs.machinery_mode || "auto").toLowerCase();
  if (!isCppProp && rawMode === "cpp_slew") {
    return "Shaft Reversal (FPP Direct-Drive / VFD)";
  }
  const rawLabel = String(cs.machinery_label || "");
  if (!isCppProp && /cpp/i.test(rawLabel)) {
    return "Shaft Reversal (FPP)";
  }
  return rawLabel || (isCppProp ? "CPP Blade Slew" : "Shaft Reversal (FPP)");
}

function resolveSeakeepingCriteriaSummary(sk: FossenSeakeepingData): string {
  const lim = sk.limits || {};
  const cid = String(sk.criteria_id || "").toLowerCase();
  const roll = lim.roll_rms_deg ?? lim.roll_deg ?? (cid.includes("nordforsk") ? 4.0 : 4.0);
  const pitch = lim.pitch_rms_deg ?? lim.pitch_deg ?? (cid.includes("nordforsk") ? 1.5 : 1.5);
  const vAcc = lim.bridge_vert_acc_g ?? lim.vert_acc_g ?? (cid.includes("nordforsk") ? 0.15 : 0.2);
  const lAcc = lim.bridge_lat_acc_g ?? lim.lat_acc_g ?? (cid.includes("nordforsk") ? 0.07 : 0.1);
  return `Limits (${sk.criteria_label || sk.criteria_id}): Roll ≤ ${roll}° RMS · Pitch ≤ ${pitch}° RMS · Vert ≤ ${vAcc} g · Lat ≤ ${lAcc} g`;
}

const DynamicsLightboxModal: React.FC<{
  open: boolean;
  onClose: () => void;
  title: string;
  children: React.ReactNode;
}> = ({ open, onClose, title, children }) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className="fixed inset-0 z-[85] bg-slate-950/75 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-5xl h-[84vh] max-h-[780px] rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 shadow-2xl flex flex-col">
        {children}
      </div>
    </div>
  );
};

const ChartMissingFallback: React.FC<{ title: string; detail: string }> = ({ title, detail }) => (
  <div
    role="status"
    data-testid="dynamics-plot-fallback"
    className="h-full min-h-[220px] rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-card)] p-4 flex flex-col items-center justify-center text-center space-y-1.5"
  >
    <AlertTriangle className="w-5 h-5 text-amber-500" aria-hidden="true" />
    <div className="text-[12px] font-bold text-[var(--text-primary)]">{title}</div>
    <div className="text-[11px] text-[var(--text-secondary)] max-w-md leading-relaxed">{detail}</div>
  </div>
);

const CustomMissionRouteSketchSvg: React.FC<{
  waypoints: Array<[number, number]>;
  currentDirDeg?: number;
  currentKn?: number;
  windDirDeg?: number;
  windKn?: number;
}> = ({ waypoints, currentDirDeg = 0, currentKn = 0, windDirDeg = 0, windKn = 0 }) => {
  if (!waypoints || waypoints.length < 2) return null;
  const w = 260;
  const h = 138;
  const pad = 22;
  const xs = waypoints.map((p) => p[0]);
  const ys = waypoints.map((p) => p[1]);
  const minX = Math.min(0, ...xs) - 1.5;
  const maxX = Math.max(2, ...xs) + 1.5;
  const minY = Math.min(0, ...ys) - 1.5;
  const maxY = Math.max(2, ...ys) + 1.5;
  const spanX = Math.max(maxX - minX, 3);
  const spanY = Math.max(maxY - minY, 3);
  const sc = Math.min((w - 2 * pad) / spanY, (h - 2 * pad) / spanX);
  const offX = pad + 0.5 * (w - 2 * pad - spanY * sc);
  const offY = pad + 0.5 * (h - 2 * pad - spanX * sc);
  const sx = (yVal: number) => offX + (yVal - minY) * sc;
  const sy = (xVal: number) => h - offY - (xVal - minX) * sc;
  const polyPts = waypoints.map(([wx, wy]) => `${sx(wy).toFixed(1)},${sy(wx).toFixed(1)}`).join(" ");

  return (
    <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-1.5 space-y-1">
      <div className="flex items-center justify-between text-[9.5px]">
        <span className="font-bold text-[var(--text-primary)]">2D Route Sketch (NED x/L, y/L)</span>
        <span className="font-mono text-[var(--text-muted)]">Origin (0,0) · +X N / +Y E</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[120px] select-none bg-[var(--bg-card)]/60 rounded">
        <defs>
          <marker id="wp-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L6,3 L0,6 Z" fill="#0ea5e9" />
          </marker>
        </defs>
        {/* Origin crosshairs */}
        <line x1={sx(0)} y1={6} x2={sx(0)} y2={h - 6} stroke="#94a3b8" strokeOpacity={0.3} strokeDasharray="2 2" />
        <line x1={6} y1={sy(0)} x2={w - 6} y2={sy(0)} stroke="#94a3b8" strokeOpacity={0.3} strokeDasharray="2 2" />
        {/* Legs with direction arrows */}
        {waypoints.slice(0, -1).map(([x1, y1], idx) => {
          const [x2, y2] = waypoints[idx + 1];
          return (
            <line
              key={`leg-${idx}`}
              x1={sx(y1)}
              y1={sy(x1)}
              x2={sx(y2)}
              y2={sy(x2)}
              stroke="#0ea5e9"
              strokeWidth={1.6}
              strokeDasharray="4 2"
              markerEnd="url(#wp-arrow)"
            />
          );
        })}
        <polyline fill="none" stroke="rgba(16,185,129,0.35)" strokeWidth={3} points={polyPts} />
        {waypoints.map(([wx, wy], idx) => (
          <g key={`pt-${idx}`}>
            <circle
              cx={sx(wy)}
              cy={sy(wx)}
              r={idx === 0 ? 4.2 : idx === waypoints.length - 1 ? 4.2 : 3.4}
              fill={idx === 0 ? "#10b981" : idx === waypoints.length - 1 ? "#f59e0b" : "#0284c7"}
              stroke="#ffffff"
              strokeWidth={1}
            />
            <text x={sx(wy) + 5} y={sy(wx) - 4} className="fill-[var(--text-primary)] text-[8px] font-mono font-bold">
              WP{idx}
            </text>
          </g>
        ))}
        {/* Compass / Wind-Current Legend */}
        <text x={8} y={13} className="fill-emerald-600 dark:fill-emerald-400 text-[7.5px] font-mono font-bold">
          ↑ +X North/Fwd · → +Y Stbd/East
        </text>
        {(currentKn > 0 || windKn > 0) && (
          <text x={8} y={h - 6} className="fill-[var(--text-muted)] text-[7px] font-mono">
            Cur {currentKn.toFixed(1)}kn@{currentDirDeg}° · Wind {windKn.toFixed(0)}kn@{windDirDeg}°
          </text>
        )}
      </svg>
    </div>
  );
};

function fmtMatVal(v: number): string {
  if (!Number.isFinite(v) || Math.abs(v) < 1e-11) return "0";
  const av = Math.abs(v);
  if (av >= 1e5 || av < 1e-3) return v.toExponential(3);
  if (av >= 100) return v.toFixed(1);
  if (av >= 1) return v.toFixed(3);
  return v.toFixed(5);
}

const MatrixTableCard: React.FC<{
  title: string;
  subtitle: string;
  labels: string[];
  matrix: number[][];
}> = ({ title, subtitle, labels, matrix }) => {
  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] overflow-hidden">
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] flex items-center justify-between gap-2 bg-[var(--bg-panel)]">
        <div>
          <div className="text-[11.5px] font-bold text-[var(--text-primary)]">{title}</div>
          <div className="text-[10.5px] text-[var(--text-muted)]">{subtitle}</div>
        </div>
        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/10 text-sky-600 dark:text-sky-400 font-semibold">
          {matrix.length}×{matrix[0]?.length || matrix.length}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[11.5px] tabular-nums border-collapse">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-panel)]/50">
              <th className="py-2 px-2.5 text-left font-semibold text-[var(--text-muted)]">DOF</th>
              {labels.map((lb, j) => (
                <th key={j} className="py-2 px-2.5 text-right font-semibold text-[var(--text-secondary)] whitespace-nowrap">
                  {lb.split(" ")[0]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i} className="border-b border-[var(--border-subtle)]/60 last:border-b-0 hover:bg-[var(--bg-hover)]/50">
                <td className="py-2 px-2.5 font-semibold text-[var(--text-secondary)] whitespace-nowrap bg-[var(--bg-panel)]/30">
                  {labels[i] || `DOF ${i + 1}`}
                </td>
                {row.map((val, j) => {
                  const isZero = Math.abs(val) < 1e-11;
                  const isDiag = i === j;
                  return (
                    <td
                      key={j}
                      className={`py-2 px-2.5 text-right font-mono tabular-nums whitespace-nowrap ${
                        isZero
                          ? "text-[var(--text-muted)]/45"
                          : isDiag
                          ? "font-bold text-sky-700 dark:text-sky-300 bg-sky-500/5"
                          : "text-[var(--text-primary)]"
                      }`}
                    >
                      {fmtMatVal(val)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

const TurningCircleTrajectorySvg: React.FC<{
  tc: NonNullable<FossenModelPayload["imo_maneuvers"]>["turning_35"];
  onPlay3D?: () => void;
  isPlaying3D?: boolean;
  scaleTag?: string;
  revTag?: string;
}> = ({ tc, onPlay3D, isPlaying3D = false, scaleTag, revTag }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const xs = tc?.x_over_L || [];
  const ys = tc?.y_over_L || [];
  const validCoords = xs.length >= 3 && ys.length >= 3 && xs.every(Number.isFinite) && ys.every(Number.isFinite);
  if (!validCoords) {
    return (
      <ChartMissingFallback
        title="Turning Circle Trajectory Unavailable"
        detail="Run Evaluate 35° Turn in the inspector to generate the 6-DOF MMG turning trajectory and IMO MSC.137(76) advance/tactical diameter plot."
      />
    );
  }

  const w = 480;
  const h = 272;
  const padL = 52;
  const padR = 22;
  const padT = 22;
  const padB = 38;

  const advLim = Number.isFinite(tc.imo_advance_limit_L) ? tc.imo_advance_limit_L : 4.5;
  const tdLim = Number.isFinite(tc.imo_tactical_limit_L) ? tc.imo_tactical_limit_L : 5.0;
  const minX = Math.min(-0.5, ...xs);
  const maxX = Math.max(advLim + 0.35, ...xs) * 1.06;
  const minY = Math.min(-0.4, ...ys);
  const maxY = Math.max(tdLim + 0.35, ...ys) * 1.06;

  const spanX = Math.max(maxX - minX, 1e-3);
  const spanY = Math.max(maxY - minY, 1e-3);
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const scale = Math.min(plotW / spanY, plotH / spanX);
  const offX = padL + 0.5 * (plotW - spanY * scale);
  const offY = padB + 0.5 * (plotH - spanX * scale);

  const sx = (yVal: number) => offX + (yVal - minY) * scale;
  const sy = (xVal: number) => h - offY - (xVal - minX) * scale;
  const pathD = xs.map((xv, idx) => `${idx === 0 ? "M" : "L"}${sx(ys[idx]).toFixed(1)},${sy(xv).toFixed(1)}`).join(" ");

  const xTicks = [0, 1, 2, 3, 4, 5, 6].filter((v) => v >= minY - 0.1 && v <= maxY + 0.25);
  const yTicks = [-1, 0, 1, 2, 3, 4, 5, 6].filter((v) => v >= minX - 0.1 && v <= maxX + 0.25);

  // Locate approximate ψ=180° tactical diameter point along trajectory
  let tdIdx = Math.min(Math.floor(xs.length * 0.42), xs.length - 1);
  let bestTdDiff = Infinity;
  for (let i = 0; i < ys.length; i++) {
    const d = Math.abs(ys[i] - tc.tactical_diameter_over_L);
    if (d < bestTdDiff) {
      bestTdDiff = d;
      tdIdx = i;
    }
  }
  const tdPx = sx(ys[tdIdx] ?? tc.tactical_diameter_over_L);
  const tdPy = sy(xs[tdIdx] ?? 0);

  const renderCard = (isFull: boolean) => (
    <div
      data-help-id="s2_fossen_maneuvering"
      data-help-label="IMO 35° Turning Circle (NED)"
      className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 flex flex-col min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
        <span className="text-[12px] font-bold text-[var(--text-primary)]">IMO 35° Turning Circle (NED)</span>
        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <span
            className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded tabular-nums ${
              tc.advance_pass && tc.tactical_pass
                ? "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300"
                : "bg-amber-500/15 text-amber-800 dark:text-amber-300"
            }`}
          >
            TD {tc.tactical_diameter_over_L.toFixed(2)}L · Adv {tc.advance_over_L.toFixed(2)}L
          </span>
          {onPlay3D && tc.replay_3d && (
            <button
              type="button"
              onClick={onPlay3D}
              className={`px-2.5 py-1 rounded text-[10.5px] font-bold flex items-center gap-1 shadow-xs transition-colors ${
                isPlaying3D
                  ? "bg-emerald-600 hover:bg-emerald-500 text-white ring-2 ring-emerald-400/50"
                  : "bg-sky-600 hover:bg-sky-500 text-white"
              }`}
            >
              {isPlaying3D ? <Square className="w-2.5 h-2.5 fill-current" /> : <Play className="w-2.5 h-2.5 fill-current" />}
              <span>{isPlaying3D ? "Stop 3D" : "3D Replay"}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={isFull ? "Close full-size Turning Circle plot" : "Expand Turning Circle plot to full size"}
            title={isFull ? "Close full-size view" : "Open full-size view"}
            className="p-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
          >
            {isFull ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      <div className="text-[10.5px] font-mono px-2 py-0.5 mb-1 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-sky-700 dark:text-sky-300 truncate tabular-nums">
        {hoverIdx !== null && xs[hoverIdx] !== undefined
          ? `t=${tc.t_s?.[hoverIdx]?.toFixed(1) ?? "—"}s · x/L=${xs[hoverIdx].toFixed(2)} · y/L=${ys[hoverIdx].toFixed(2)} · u/U₀=${tc.u_over_U0?.[hoverIdx]?.toFixed(2) ?? "—"} · φ=${tc.phi_deg?.[hoverIdx]?.toFixed(1) ?? "—"}°`
          : `Hover trajectory for instantaneous time, speed loss u/U₀ & heel φ · Steady heel ${tc.steady_heel_deg.toFixed(1)}°`}
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`w-full flex-1 select-none ${isFull ? "min-h-[380px]" : "min-h-[245px]"}`}
        role="img"
        aria-label={`IMO 35 degree turning circle plot: Tactical Diameter ${tc.tactical_diameter_over_L.toFixed(2)}L, Advance ${tc.advance_over_L.toFixed(2)}L`}
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const mx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * w;
          const my = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * h;
          let bi = 0;
          let bd = Infinity;
          for (let i = 0; i < xs.length; i++) {
            const d = Math.hypot(sx(ys[i]) - mx, sy(xs[i]) - my);
            if (d < bd) {
              bd = d;
              bi = i;
            }
          }
          setHoverIdx(bd < 60 ? bi : null);
        }}
      >
        {xTicks.map((tv) => (
          <g key={`gx-${tv}`}>
            <line x1={sx(tv)} y1={padT} x2={sx(tv)} y2={h - padB} stroke="currentColor" className="text-slate-300/60 dark:text-slate-700/75" strokeWidth={1} />
            <text x={sx(tv)} y={h - padB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
              {tv}L
            </text>
          </g>
        ))}
        {yTicks.map((tv) => (
          <g key={`gy-${tv}`}>
            <line x1={padL} y1={sy(tv)} x2={w - padR} y2={sy(tv)} stroke="currentColor" className="text-slate-300/60 dark:text-slate-700/75" strokeWidth={1} />
            <text x={padL - 6} y={sy(tv) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
              {tv}L
            </text>
          </g>
        ))}
        <rect x={padL} y={padT} width={w - padL - padR} height={h - padT - padB} fill="none" stroke="#64748b" strokeWidth={1} />

        {/* Distinct dash patterns for IMO criteria limits */}
        <line x1={sx(tdLim)} y1={padT} x2={sx(tdLim)} y2={h - padB} stroke="#ef4444" strokeWidth={1.5} strokeDasharray="6 3" opacity={0.9} />
        <text x={Math.min(w - padR - 4, sx(tdLim) - 4)} y={padT + 12} textAnchor="end" className="fill-rose-600 dark:fill-rose-400 text-[9.5px] font-bold font-mono">
          IMO TD ≤ {tdLim.toFixed(1)}L
        </text>
        <line x1={padL} y1={sy(advLim)} x2={w - padR} y2={sy(advLim)} stroke="#f59e0b" strokeWidth={1.5} strokeDasharray="8 3 2 3" opacity={0.9} />
        <text x={padL + 6} y={Math.max(padT + 11, sy(advLim) - 5)} className="fill-amber-700 dark:fill-amber-300 text-[9.5px] font-bold font-mono">
          IMO Adv ≤ {advLim.toFixed(1)}L
        </text>

        <path d={pathD} fill="none" stroke="#0284c7" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />

        {/* Non-color-only markers: Circle = Start, Diamond = ψ=90° Advance, Square = ψ=180° TD */}
        <circle cx={sx(0)} cy={sy(0)} r={5.2} fill="none" stroke="#10b981" strokeWidth={1.2} />
        <circle cx={sx(0)} cy={sy(0)} r={3.6} fill="#10b981" stroke="#ffffff" strokeWidth={1} />
        <text x={sx(0) + 8} y={sy(0) + 4} className="fill-emerald-700 dark:fill-emerald-300 text-[10px] font-bold">
          Start (δ=35°)
        </text>

        <polygon
          points={`${sx(tc.transfer_over_L)},${sy(tc.advance_over_L) - 5.2} ${sx(tc.transfer_over_L) + 5.2},${sy(tc.advance_over_L)} ${sx(tc.transfer_over_L)},${sy(tc.advance_over_L) + 5.2} ${sx(tc.transfer_over_L) - 5.2},${sy(tc.advance_over_L)}`}
          fill="#f59e0b"
          stroke="#ffffff"
          strokeWidth={1.1}
        />
        <text x={Math.min(w - padR - 86, sx(tc.transfer_over_L) + 7)} y={sy(tc.advance_over_L) - 5} className="fill-amber-700 dark:fill-amber-300 text-[10px] font-bold font-mono">
          ψ=90° ({tc.advance_over_L.toFixed(2)}L)
        </text>

        <rect x={tdPx - 4.2} y={tdPy - 4.2} width={8.4} height={8.4} fill="#0284c7" stroke="#ffffff" strokeWidth={1.1} />
        <text x={Math.min(w - padR - 4, tdPx + 7)} y={tdPy + 12} textAnchor={tdPx > w - padR - 90 ? "end" : "start"} className="fill-sky-700 dark:fill-sky-300 text-[10px] font-bold font-mono">
          TD ({tc.tactical_diameter_over_L.toFixed(2)}L)
        </text>

        {hoverIdx !== null && xs[hoverIdx] !== undefined && (
          <circle cx={sx(ys[hoverIdx])} cy={sy(xs[hoverIdx])} r={5.2} fill="#0ea5e9" stroke="#ffffff" strokeWidth={1.6} />
        )}

        <text x={0.5 * (padL + w - padR)} y={h - 6} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-semibold">
          Starboard Transfer y_n / L [-]
        </text>
        <text
          x={14}
          y={0.5 * (padT + h - padB)}
          textAnchor="middle"
          transform={`rotate(-90 14 ${0.5 * (padT + h - padB)})`}
          className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-semibold"
        >
          North Advance x_n / L [-]
        </text>
      </svg>

      {/* Non-color-only Legend & Method/Scale/Revision Footer */}
      <div className="pt-1.5 mt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-700 dark:text-slate-300">
        <span className="inline-flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1">
            <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true"><line x1="1" y1="5" x2="15" y2="5" stroke="#0284c7" strokeWidth="2.2" /></svg>
            Track
          </span>
          <span className="inline-flex items-center gap-1">
            <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><circle cx="0" cy="0" r="3.6" fill="#10b981" /></svg>
            Start
          </span>
          <span className="inline-flex items-center gap-1">
            <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><polygon points="0,-4.5 4.5,0 0,4.5 -4.5,0" fill="#f59e0b" /></svg>
            ψ=90° Adv
          </span>
          <span className="inline-flex items-center gap-1">
            <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><rect x="-3.5" y="-3.5" width="7" height="7" fill="#0284c7" /></svg>
            TD
          </span>
          <span className="inline-flex items-center gap-1">
            <svg width="16" height="10" viewBox="0 0 16 10" aria-hidden="true"><line x1="1" y1="5" x2="15" y2="5" stroke="#ef4444" strokeWidth="1.6" strokeDasharray="4 2" /></svg>
            IMO Limits
          </span>
        </span>
        <span>6-DOF MMG Screening (Not CFD){scaleTag ? ` · ${scaleTag}` : ""}{revTag ? ` · Rev ${revTag}` : ""}</span>
      </div>
    </div>
  );

  return (
    <>
      {renderCard(false)}
      <DynamicsLightboxModal open={expanded} onClose={() => setExpanded(false)} title="IMO 35° Turning Circle (NED)">
        {renderCard(true)}
      </DynamicsLightboxModal>
    </>
  );
};

const CrashStopTrackSvg: React.FC<{
  cs: FossenCrashStopData;
  onPlay3D?: () => void;
  isPlaying3D?: boolean;
}> = ({ cs, onPlay3D, isPlaying3D = false }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const xs = cs?.x_over_L || [];
  const ys = cs?.y_over_L || [];
  if (xs.length < 2 || !xs.every(Number.isFinite) || !ys.every(Number.isFinite)) {
    return (
      <ChartMissingFallback
        title="Crash-Stop Track Unavailable"
        detail="Run Evaluate Crash-Stop in the inspector to generate the 4-quadrant full-astern stopping track."
      />
    );
  }

  const w = 460;
  const h = 256;
  const padL = 52;
  const padR = 22;
  const padT = 22;
  const padB = 36;

  const imoLimL = Number.isFinite(cs.imo_track_reach_limit_L) ? cs.imo_track_reach_limit_L : 15.0;
  const minX = Math.min(-0.4, ...xs);
  const maxX = Math.max(cs.head_reach_over_L * 1.18, cs.head_reach_over_L > 9.5 ? imoLimL * 1.06 : 4.0, ...xs);
  const maxLat = Math.max(0.6, Math.abs(cs.lateral_deviation_over_L) * 2.2, ...ys.map((v) => Math.abs(v)));
  const minY = -maxLat;
  const maxY = maxLat;

  const sx = (yVal: number) => padL + ((yVal - minY) / Math.max(maxY - minY, 1e-4)) * (w - padL - padR);
  const sy = (xVal: number) => h - padB - ((xVal - minX) / Math.max(maxX - minX, 1e-4)) * (h - padT - padB);
  const pathD = xs.map((xv, i) => `${i === 0 ? "M" : "L"}${sx(ys[i]).toFixed(1)},${sy(xv).toFixed(1)}`).join(" ");

  let revIdx = -1;
  if (cs.t_s?.length === xs.length && Number.isFinite(cs.shaft_reversal_time_s)) {
    let bestD = Infinity;
    for (let i = 0; i < cs.t_s.length; i++) {
      const d = Math.abs(cs.t_s[i] - cs.shaft_reversal_time_s);
      if (d < bestD) {
        bestD = d;
        revIdx = i;
      }
    }
  }
  const stopPx = sx(cs.lateral_deviation_over_L);
  const stopAnchorEnd = stopPx > w - padR - 145;

  const renderCard = (isFull: boolean) => (
    <div
      data-help-id="s2_crash_stop_4q"
      data-help-label="IMO Full-Astern Stopping Track"
      className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 flex flex-col min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
        <span className="text-[12px] font-bold text-[var(--text-primary)] truncate">
          Full-Astern Stopping Track &amp; Paddle-Wheel Sheer
        </span>
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded ${
              cs.track_reach_pass
                ? "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300"
                : "bg-amber-500/15 text-amber-800 dark:text-amber-300"
            }`}
          >
            Track {cs.track_reach_over_L.toFixed(2)}L ≤ {imoLimL.toFixed(1)}L ({cs.track_reach_pass ? "PASS ✓" : "CHECK"})
          </span>
          {onPlay3D && cs.replay_3d && (
            <button
              type="button"
              onClick={onPlay3D}
              className={`px-2.5 py-1 rounded text-[10.5px] font-bold flex items-center gap-1 shadow-xs transition-colors ${
                isPlaying3D
                  ? "bg-emerald-600 hover:bg-emerald-500 text-white ring-2 ring-emerald-400/50"
                  : "bg-sky-600 hover:bg-sky-500 text-white"
              }`}
            >
              {isPlaying3D ? <Square className="w-2.5 h-2.5 fill-current" /> : <Play className="w-2.5 h-2.5 fill-current" />}
              <span>{isPlaying3D ? "Stop 3D" : "3D Replay"}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={isFull ? "Close full-size Crash-Stop plot" : "Expand Crash-Stop plot to full size"}
            title={isFull ? "Close full-size view" : "Open full-size view"}
            className="p-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
          >
            {isFull ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
      {hoverIdx !== null && xs[hoverIdx] !== undefined && (
        <div className="text-[10px] font-mono px-2 py-0.5 mb-0.5 rounded bg-[var(--bg-panel)] text-amber-800 dark:text-amber-300 truncate">
          t={cs.t_s?.[hoverIdx]?.toFixed(1) ?? "—"}s · x/L={xs[hoverIdx].toFixed(2)} · y/L={ys[hoverIdx].toFixed(3)} · u/U₀={cs.u_over_U0?.[hoverIdx]?.toFixed(2) ?? "—"} · ψ={cs.psi_deg?.[hoverIdx]?.toFixed(1) ?? "—"}°
        </div>
      )}
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`w-full flex-1 select-none ${isFull ? "min-h-[360px]" : "min-h-[230px]"}`}
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const my = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * h;
          let bi = 0;
          let bd = Infinity;
          for (let i = 0; i < xs.length; i++) {
            const d = Math.abs(sy(xs[i]) - my);
            if (d < bd) {
              bd = d;
              bi = i;
            }
          }
          setHoverIdx(bi);
        }}
      >
        <line x1={sx(0)} y1={padT} x2={sx(0)} y2={h - padB} stroke="currentColor" className="text-slate-400/45 dark:text-slate-600/75" strokeDasharray="3 3" />
        {[0, 0.25, 0.5, 0.75, 1.0].map((fr, idx) => {
          const xv = minX + fr * (maxX - minX);
          return (
            <g key={idx}>
              <line x1={padL} y1={sy(xv)} x2={w - padR} y2={sy(xv)} stroke="currentColor" className="text-slate-300/60 dark:text-slate-700/75" />
              <text x={padL - 6} y={sy(xv) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                {xv.toFixed(1)}L
              </text>
            </g>
          );
        })}

        {imoLimL <= maxX && (
          <g>
            <line x1={padL} y1={sy(imoLimL)} x2={w - padR} y2={sy(imoLimL)} stroke="#ef4444" strokeDasharray="6 3" strokeWidth={1.5} />
            <text x={w - padR - 4} y={sy(imoLimL) + 12} textAnchor="end" className="fill-rose-600 dark:fill-rose-400 text-[9.5px] font-bold font-mono">
              IMO Limit {imoLimL.toFixed(1)}L
            </text>
          </g>
        )}

        <path d={pathD} fill="none" stroke="#f59e0b" strokeWidth={2.5} strokeLinecap="round" />

        <circle cx={sx(0)} cy={sy(0)} r={4.2} fill="#10b981" stroke="#ffffff" strokeWidth={1} />
        <text x={sx(0) + 7} y={sy(0) - 4} className="fill-emerald-700 dark:fill-emerald-300 text-[9.5px] font-bold">
          Full-Astern Order (u=U₀)
        </text>

        {revIdx > 0 && xs[revIdx] !== undefined && (
          <g>
            <polygon
              points={`${sx(ys[revIdx])},${sy(xs[revIdx]) - 5} ${sx(ys[revIdx]) + 5},${sy(xs[revIdx])} ${sx(ys[revIdx])},${sy(xs[revIdx]) + 5} ${sx(ys[revIdx]) - 5},${sy(xs[revIdx])}`}
              fill="#0284c7"
              stroke="#ffffff"
              strokeWidth={1}
            />
            <text x={sx(ys[revIdx]) + 7} y={sy(xs[revIdx]) + 3} className="fill-sky-700 dark:fill-sky-300 text-[9.5px] font-semibold">
              Shaft Astern ({cs.shaft_reversal_time_s.toFixed(1)}s)
            </text>
          </g>
        )}

        <rect x={stopPx - 4.5} y={sy(cs.head_reach_over_L) - 4.5} width={9} height={9} fill="#ef4444" stroke="#ffffff" strokeWidth={1.1} />
        <text
          x={stopAnchorEnd ? stopPx - 8 : stopPx + 8}
          y={sy(cs.head_reach_over_L) + 3.5}
          textAnchor={stopAnchorEnd ? "end" : "start"}
          className="fill-rose-600 dark:fill-rose-400 text-[9.5px] font-bold"
        >
          Stopped u=0 ({cs.head_reach_over_L.toFixed(2)}L, ψ={cs.final_heading_deg.toFixed(1)}°)
        </text>

        {hoverIdx !== null && xs[hoverIdx] !== undefined && (
          <circle cx={sx(ys[hoverIdx])} cy={sy(xs[hoverIdx])} r={4.8} fill="#0ea5e9" stroke="#ffffff" strokeWidth={1.4} />
        )}

        <text x={0.5 * (padL + w - padR)} y={h - 6} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-semibold">
          Lateral Walk Deviation y_n / L [-] (Port ← 0 → Starboard)
        </text>
        <text
          x={14}
          y={0.5 * (padT + h - padB)}
          textAnchor="middle"
          transform={`rotate(-90 14 ${0.5 * (padT + h - padB)})`}
          className="fill-slate-700 dark:fill-slate-200 text-[10px] font-semibold"
        >
          Head Reach x_n / L [-]
        </text>
      </svg>
    </div>
  );

  return (
    <>
      {renderCard(false)}
      <DynamicsLightboxModal open={expanded} onClose={() => setExpanded(false)} title="IMO Full-Astern Stopping Track">
        {renderCard(true)}
      </DynamicsLightboxModal>
    </>
  );
};

const AutopilotMissionTrackSvg: React.FC<{
  ap: FossenAutopilotData;
  onPlay3D?: () => void;
  isPlaying3D?: boolean;
}> = ({ ap, onPlay3D, isPlaying3D = false }) => {
  const [expanded, setExpanded] = useState(false);
  const xs = ap?.x_over_L || [];
  const ys = ap?.y_over_L || [];
  const wps = ap?.waypoints_over_L || [];
  if (xs.length < 2 || wps.length < 2 || !xs.every(Number.isFinite) || !ys.every(Number.isFinite)) {
    return (
      <ChartMissingFallback
        title="Autopilot Mission Track Unavailable"
        detail="Click Simulate Track in the inspector to solve the 6-DOF MMG ILOS waypoint trajectory."
      />
    );
  }

  const w = 460;
  const h = 256;
  const padL = 46;
  const padR = 20;
  const padT = 22;
  const padB = 34;

  const allX = [...xs, ...wps.map((p) => p[0])];
  const allY = [...ys, ...wps.map((p) => p[1])];
  const minX = Math.min(...allX) - 1.2;
  const maxX = Math.max(...allX) + 1.2;
  const minY = Math.min(...allY) - 1.2;
  const maxY = Math.max(...allY) + 1.2;

  const spanX = Math.max(maxX - minX, 2.0);
  const spanY = Math.max(maxY - minY, 2.0);
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const sc = Math.min(plotW / spanY, plotH / spanX);
  const offY = padL + 0.5 * (plotW - spanY * sc);
  const offX = padT + 0.5 * (plotH - spanX * sc);

  const sx = (yv: number) => offY + (yv - minY) * sc;
  const sy = (xv: number) => h - padB - (xv - minX) * sc - (offX - padT);

  const wpPath = wps.map(([wx, wy], i) => `${i === 0 ? "M" : "L"}${sx(wy).toFixed(1)},${sy(wx).toFixed(1)}`).join(" ");
  const trkPath = xs.map((xv, i) => `${i === 0 ? "M" : "L"}${sx(ys[i]).toFixed(1)},${sy(xv).toFixed(1)}`).join(" ");

  const renderCard = (isFull: boolean) => (
    <div
      data-help-id="s2_ilos_autopilot_replay"
      data-help-label="ILOS Waypoint Channel & Closed-Loop Track"
      className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 flex flex-col min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
        <span className="text-[12px] font-bold text-[var(--text-primary)] truncate">
          ILOS Waypoint Channel &amp; Closed-Loop Track
        </span>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 font-bold">
            CTE RMS {ap.metrics.cross_track_rms_L.toFixed(3)}L · Crab {ap.metrics.mean_crab_angle_deg.toFixed(1)}°
          </span>
          {onPlay3D && ap.replay_3d && (
            <button
              type="button"
              onClick={onPlay3D}
              className={`px-2.5 py-1 rounded text-[10.5px] font-bold flex items-center gap-1 shadow-xs transition-colors ${
                isPlaying3D
                  ? "bg-emerald-600 hover:bg-emerald-500 text-white ring-2 ring-emerald-400/50"
                  : "bg-sky-600 hover:bg-sky-500 text-white"
              }`}
            >
              {isPlaying3D ? <Square className="w-2.5 h-2.5 fill-current" /> : <Play className="w-2.5 h-2.5 fill-current" />}
              <span>{isPlaying3D ? "Stop 3D" : "3D Replay"}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={isFull ? "Close full-size Autopilot track" : "Expand Autopilot track to full size"}
            title={isFull ? "Close full-size view" : "Open full-size view"}
            className="p-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
          >
            {isFull ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className={`w-full flex-1 select-none ${isFull ? "min-h-[360px]" : "min-h-[230px]"}`}>
        <path d={wpPath} fill="none" stroke="#10b981" strokeWidth={1.8} strokeDasharray="5 4" opacity={0.9} />
        <path d={trkPath} fill="none" stroke="#0284c7" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />

        {wps.map(([wx, wy], i) => {
          const px = sx(wy);
          const py = sy(wx);
          return (
            <g key={i}>
              {i === 0 ? (
                <circle cx={px} cy={py} r={4.6} fill="#0ea5e9" stroke="#ffffff" strokeWidth={1.1} />
              ) : i === wps.length - 1 ? (
                <rect x={px - 4.2} y={py - 4.2} width={8.4} height={8.4} fill="#f59e0b" stroke="#ffffff" strokeWidth={1.1} />
              ) : (
                <polygon points={`${px},${py - 5} ${px + 5},${py} ${px},${py + 5} ${px - 5},${py}`} fill="#10b981" stroke="#ffffff" strokeWidth={1.1} />
              )}
              <text x={px + 6} y={py - 5} className="fill-slate-700 dark:fill-slate-200 text-[9.5px] font-mono font-bold">
                WP{i}
              </text>
            </g>
          );
        })}

        <text x={0.5 * w} y={h - 6} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-semibold">
          East / Starboard y_n / L [-] (Dashed = Waypoint Legs, Solid = 6-DOF Track)
        </text>
        <text
          x={14}
          y={0.5 * (padT + h - padB)}
          textAnchor="middle"
          transform={`rotate(-90 14 ${0.5 * (padT + h - padB)})`}
          className="fill-slate-700 dark:fill-slate-200 text-[10px] font-semibold"
        >
          North x_n / L [-]
        </text>
      </svg>
    </div>
  );

  return (
    <>
      {renderCard(false)}
      <DynamicsLightboxModal open={expanded} onClose={() => setExpanded(false)} title="ILOS Waypoint Channel & Closed-Loop Track">
        {renderCard(true)}
      </DynamicsLightboxModal>
    </>
  );
};

const SeakeepingPolar360Svg: React.FC<{
  sk: FossenSeakeepingData;
  polarMode: "speed_operability" | "limiting_hs";
  envelopeKind?: "hull_stanag" | "shol_flight_deck";
  onChangePolarMode: (m: "speed_operability" | "limiting_hs") => void;
  revTag?: string;
}> = ({ sk, polarMode, envelopeKind = "hull_stanag", onChangePolarMode, revTag }) => {
  const [hoverText, setHoverText] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const sholBlock = (sk.shol_polar || sk.polar_shol) as FossenSeakeepingData["polar_360"] | undefined;
  const p360: FossenSeakeepingData["polar_360"] =
    envelopeKind === "shol_flight_deck" && sholBlock?.headings_deg ? sholBlock : sk.polar_360;
  const hdgs = p360?.headings_deg || [];
  const rings = p360?.speed_rings_kn || [];
  const cells = p360?.cells || [];
  const limHs = p360?.limiting_Hs_m || [];
  const limGov = p360?.limiting_governing || [];

  const hasValidPolar = hdgs.length > 0 && (polarMode === "limiting_hs" ? limHs.length > 0 : cells.length > 0 && rings.length > 0);
  if (!hasValidPolar) {
    return (
      <ChartMissingFallback
        title="Seakeeping / SHOL Polar Unavailable"
        detail="Run Evaluate Seakeeping & SHOL in the inspector to generate the 360° operability polar and limiting Hs(β) envelope."
      />
    );
  }

  const size = 340;
  const cx = size / 2;
  const cy = size / 2 + 2;
  const maxR = 114;

  const svgAngle = (hdgDeg: number) => ((90 - hdgDeg) * Math.PI) / 180.0;

  const polarPt = (r: number, hdgDeg: number): [number, number] => {
    const a = svgAngle(hdgDeg);
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };

  const sectorPath = (r0: number, r1: number, h1: number, h2: number) => {
    const [x0, y0] = polarPt(r0, h1);
    const [x1, y1] = polarPt(r1, h1);
    const [x2, y2] = polarPt(r1, h2);
    const [x3, y3] = polarPt(r0, h2);
    return `M${x0.toFixed(1)},${y0.toFixed(1)} L${x1.toFixed(1)},${y1.toFixed(1)} A${r1.toFixed(1)},${r1.toFixed(
      1
    )} 0 0 0 ${x2.toFixed(1)},${y2.toFixed(1)} L${x3.toFixed(1)},${y3.toFixed(1)} A${r0.toFixed(1)},${r0.toFixed(
      1
    )} 0 0 1 ${x0.toFixed(1)},${y0.toFixed(1)} Z`;
  };

  const cellColor = (utilPct: number) => {
    if (utilPct <= 65) return "#10b981";
    if (utilPct <= 88) return "#22c55e";
    if (utilPct <= 100) return "#f59e0b";
    if (utilPct <= 125) return "#f97316";
    return "#ef4444";
  };

  const maxHsScale = Math.max(8.0, ...(limHs.length ? limHs : [6.0]), sk.sea_state.Hs_m * 1.25);
  const hsPolyPts = hdgs
    .map((hdg, i) => {
      const r = (Math.min(limHs[i] || 0, maxHsScale) / maxHsScale) * maxR;
      const [px, py] = polarPt(r, hdg);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");
  const activeHsR = (Math.min(sk.sea_state.Hs_m, maxHsScale) / maxHsScale) * maxR;

  const activeHdg = sk.sea_state.active_heading_deg;
  const maxRingKn = rings.length ? Math.max(...rings, 1) : 20;
  const designR = Math.min(maxR, Math.max(0, (sk.sea_state.U0_ship_kn / maxRingKn) * maxR));
  const [actHx, actHy] = polarPt(maxR, activeHdg);
  const [desX, desY] = polarPt(designR, activeHdg);
  const [hsActX, hsActY] = polarPt(activeHsR, activeHdg);

  const renderPolarCard = (isFull: boolean) => (
    <div
      data-help-id="s2_seakeeping_polar_360"
      data-help-label="360° Seakeeping Operability Polar"
      className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 flex flex-col min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
        <span className="text-[12px] font-bold text-[var(--text-primary)]">
          {envelopeKind === "shol_flight_deck"
            ? "360° Helicopter Flight-Deck SHOL Polar (180° Head ↑)"
            : "360° STANAG 4154 Hull Operability Polar (180° Head ↑)"}
        </span>
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="flex items-center gap-0.5 bg-[var(--bg-panel)] p-0.5 rounded border border-[var(--border-subtle)] text-[10px] font-semibold">
            <button
              type="button"
              onClick={() => onChangePolarMode("speed_operability")}
              className={`px-2 py-0.5 rounded ${
                polarMode === "speed_operability" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-slate-700 dark:text-slate-300"
              }`}
            >
              Speed × Heading
            </button>
            <button
              type="button"
              onClick={() => onChangePolarMode("limiting_hs")}
              className={`px-2 py-0.5 rounded ${
                polarMode === "limiting_hs" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-slate-700 dark:text-slate-300"
              }`}
            >
              Limiting Hs(β)
            </button>
          </div>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={isFull ? "Close full-size Seakeeping Polar" : "Expand Seakeeping Polar to full size"}
            title={isFull ? "Close full-size view" : "Open full-size view"}
            className="p-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
          >
            {isFull ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      <svg
        viewBox={`-16 -6 ${size + 32} ${size + 12}`}
        className={`w-full flex-1 mx-auto select-none ${isFull ? "min-h-[380px] max-h-[580px]" : "min-h-[260px] max-h-[340px]"}`}
        role="img"
        aria-label={`360 degree seakeeping polar: ${sk.operability_index_pct.toFixed(1)}% operable`}
      >
        <defs>
          <pattern id="sk-marginal-dots" width="5" height="5" patternUnits="userSpaceOnUse">
            <circle cx="2.5" cy="2.5" r="0.9" fill="rgba(15,23,42,0.45)" />
          </pattern>
          <pattern id="sk-exceed-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(15,23,42,0.55)" strokeWidth="1.6" />
          </pattern>
        </defs>
        {polarMode === "speed_operability" ? (
          <>
            {hdgs.map((hdg, hi) => {
              const row = cells[hi] || [];
              return row.map((c, ri) => {
                const rIn = (ri / Math.max(rings.length, 1)) * maxR;
                const rOut = ((ri + 1) / Math.max(rings.length, 1)) * maxR;
                const dPath = sectorPath(rIn, rOut, hdg - 7.5, hdg + 7.5);
                const isMarginal = c.util_pct > 88 && c.util_pct <= 100;
                const isExceed = c.util_pct > 100;
                return (
                  <g
                    key={`${hi}-${ri}`}
                    onMouseEnter={() =>
                      setHoverText(
                        `β=${hdg}° · V=${rings[ri]} kn · Util=${c.util_pct.toFixed(0)}% (${c.governing}) · φ=${c.roll_rms_deg.toFixed(1)}°`
                      )
                    }
                    onMouseLeave={() => setHoverText(null)}
                  >
                    <path
                      d={dPath}
                      fill={cellColor(c.util_pct)}
                      fillOpacity={0.82}
                      stroke="rgba(15,23,42,0.22)"
                      strokeWidth={0.55}
                    />
                    {isMarginal && <path d={dPath} fill="url(#sk-marginal-dots)" pointerEvents="none" />}
                    {isExceed && <path d={dPath} fill="url(#sk-exceed-hatch)" pointerEvents="none" />}
                  </g>
                );
              });
            })}
            {rings.map((kn, ri) => {
              const rr = ((ri + 1) / rings.length) * maxR;
              return (
                <g key={ri} pointerEvents="none">
                  <circle cx={cx} cy={cy} r={rr} fill="none" stroke="rgba(255,255,255,0.55)" strokeWidth={0.7} />
                  {ri % 2 === 1 && (
                    <g>
                      <rect x={cx + 3} y={cy - rr + 1} width={25} height={11} rx={2} fill="rgba(15,23,42,0.82)" />
                      <text x={cx + 15.5} y={cy - rr + 9} textAnchor="middle" className="fill-white text-[8px] font-mono font-bold">
                        {kn.toFixed(0)}kn
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
            {/* Active Heading Ray & Non-color-only Design Speed Diamond Reticle */}
            <line x1={cx} y1={cy} x2={actHx} y2={actHy} stroke="#0f172a" strokeWidth={2.4} strokeOpacity={0.7} pointerEvents="none" />
            <line x1={cx} y1={cy} x2={actHx} y2={actHy} stroke="#ffffff" strokeWidth={1.3} strokeDasharray="4 2" pointerEvents="none" />
            <polygon
              points={`${desX},${desY - 6} ${desX + 6},${desY} ${desX},${desY + 6} ${desX - 6},${desY}`}
              fill="#0ea5e9"
              stroke="#ffffff"
              strokeWidth={1.6}
              pointerEvents="none"
            />
          </>
        ) : (
          <>
            {[0.25, 0.5, 0.75, 1.0].map((fr, idx) => (
              <g key={idx}>
                <circle cx={cx} cy={cy} r={fr * maxR} fill="none" stroke="currentColor" className="text-slate-400/45 dark:text-slate-500/55" strokeWidth={0.9} />
                <text x={cx + 4} y={cy - fr * maxR + 10} className="fill-slate-700 dark:fill-slate-200 text-[9px] font-mono font-semibold">
                  {(fr * maxHsScale).toFixed(1)}m
                </text>
              </g>
            ))}
            <polygon points={hsPolyPts} fill="rgba(16, 185, 129, 0.24)" stroke="#10b981" strokeWidth={2.3} />
            <circle
              cx={cx}
              cy={cy}
              r={activeHsR}
              fill="none"
              stroke="#f59e0b"
              strokeWidth={1.9}
              strokeDasharray="5 3"
            />
            <polygon
              points={`${hsActX},${hsActY - 5} ${hsActX + 5},${hsActY} ${hsActX},${hsActY + 5} ${hsActX - 5},${hsActY}`}
              fill="#f59e0b"
              stroke="#ffffff"
              strokeWidth={1.2}
            />
            {hdgs.map((hdg, i) => {
              const r = (Math.min(limHs[i] || 0, maxHsScale) / maxHsScale) * maxR;
              const [px, py] = polarPt(r, hdg);
              return (
                <circle
                  key={i}
                  cx={px}
                  cy={py}
                  r={3.3}
                  fill="#059669"
                  stroke="#ffffff"
                  strokeWidth={0.9}
                  onMouseEnter={() => setHoverText(`β=${hdg}° · Estimated Hs limit=${limHs[i]?.toFixed(2)} m (Gov: ${limGov[i]})`)}
                  onMouseLeave={() => setHoverText(null)}
                />
              );
            })}
          </>
        )}

        {/* Compass Spokes & High-Contrast Labels */}
        {[0, 45, 90, 135, 180, 225, 270, 315].map((ang) => {
          const [px, py] = polarPt(maxR, ang);
          const [lxP, lyP] = polarPt(maxR + 17, ang);
          const lbl =
            ang === 180 ? "180° Head" : ang === 0 ? "0° Follow" : ang === 90 ? "90° Stbd" : ang === 270 ? "270° Port" : `${ang}°`;
          return (
            <g key={ang} pointerEvents="none">
              <line x1={cx} y1={cy} x2={px} y2={py} stroke="currentColor" className="text-slate-400/45 dark:text-slate-500/50" strokeWidth={0.75} />
              <text x={lxP} y={lyP + 3.5} textAnchor="middle" className="fill-slate-800 dark:fill-slate-100 text-[9.5px] font-semibold">
                {lbl}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="pt-1 border-t border-[var(--border-subtle)]/60 space-y-0.5">
        <div className="text-[10.5px] font-mono text-center text-slate-700 dark:text-slate-200 min-h-[16px] truncate">
          {hoverText ||
            (polarMode === "speed_operability"
              ? `■ Operable ≤ 88% · ░ Marginal 88–100% (dotted) · ╱ Exceeds > 100% (hatched) · ◆ Design (${sk.operability_index_pct.toFixed(1)}% operable)`
              : `Solid Green + ● = Estimated Hs limit(β) at ${sk.sea_state.U0_ship_kn.toFixed(1)} kn · Dashed Amber + ◆ = Active Hs ${sk.sea_state.Hs_m.toFixed(2)} m`)}
        </div>
        <div className="text-[9.5px] font-mono text-center text-[var(--text-secondary)]">
          2.5D Strip/Polar Screening (Independent of Stage 2 VOF Waves){revTag ? ` · Rev ${revTag}` : ""}
        </div>
      </div>
    </div>
  );

  return (
    <>
      {renderPolarCard(false)}
      <DynamicsLightboxModal open={expanded} onClose={() => setExpanded(false)} title="360° Seakeeping & SHOL Polar">
        {renderPolarCard(true)}
      </DynamicsLightboxModal>
    </>
  );
};

/**
 * Stage 5 Left Collapsible Setup Dock (`FossenDynamicsInspector`):
 * Provides 1-click 3D Sea-Trial Replays + 3 clean progressive setup steps
 * (1. Turning & Stopping, 2. Rough-Sea & SHOL Waves, 3. Waypoint Autopilot).
 */
export const FossenDynamicsInspector: React.FC<{
  state: StudioState;
  onStateChange: (next: StudioState) => void;
  onShowToast?: (msg: string, tone?: "ok" | "warn") => void;
  onOpenStudiesTab?: () => void;
  onNavigateStudio?: (s: StudioId) => void;
  activeReplay?: SeaTrialReplayPayload | null;
  onStartSeaTrialReplay?: (replay: SeaTrialReplayPayload) => void;
  onStopSeaTrialReplay?: () => void;
  onAutoRemediate?: () => Promise<void> | void;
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
  onStateChange,
  onShowToast,
  onOpenStudiesTab,
  onNavigateStudio,
  activeReplay = null,
  onStartSeaTrialReplay,
  onStopSeaTrialReplay,
  onAutoRemediate,
  activeSubject,
  onSelectSubject,
  detailMode,
  workTab,
  validationErrors,
  onOpenHelp,
  onNavigateStage,
}) => {
  const fos = state.fossen;
  const apData = fos?.autopilot;
  const [showAllSections, setShowAllSections] = useState<boolean>(false);
  const [twinDiffPct, setTwinDiffPct] = useState<number>(Number(fos?.twin_diff_rpm_pct ?? 0));
  const [rudderJamDeg, setRudderJamDeg] = useState<number>(Number(fos?.rudder_jam_deg ?? 0));
  const [bridgeXOverL, setBridgeXOverL] = useState<number>(0.25);
  const [finStabOn, setFinStabOn] = useState<boolean>(Boolean(state.appendages?.active_fin_stabilizer ?? false));
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [remediating, setRemediating] = useState<boolean>(false);
  const [evalNotice, setEvalNotice] = useState<{
    status: "ok" | "error";
    title: string;
    detail: string;
    snapshot?: string;
    subject?: InspectorSubjectId;
  } | null>(null);
  const [apSimOutcome, setApSimOutcome] = useState<{
    status: "ok" | "error";
    at: string;
    mission: string;
    snapshot: string;
    summary: string;
  } | null>(null);

  const [apMission, setApMission] = useState<string>(apData?.mission_id || "harbor_sbend");
  const [apCppMode, setApCppMode] = useState<string>(
    apData?.cpp_mode || String(state.blade?.inputs?.cpp_control_mode || "combinator")
  );
  const [curKn, setCurKn] = useState<number>(apData?.environment?.current_speed_kn ?? 0.8);
  const [curDir, setCurDir] = useState<number>(apData?.environment?.current_dir_deg ?? 90);
  const [windKn, setWindKn] = useState<number>(apData?.environment?.wind_speed_kn ?? 12);
  const [windDir, setWindDir] = useState<number>(apData?.environment?.wind_dir_deg ?? 135);
  const [customWps, setCustomWps] = useState<Array<[number, number]>>(
    apData?.waypoints_over_L || [
      [0, 0],
      [6, 0],
      [12, 3.5],
      [19, 3.5],
    ]
  );
  const [wpUndoStack, setWpUndoStack] = useState<Array<Array<[number, number]>>>([]);

  useEffect(() => {
    setShowAllSections(false);
  }, [activeSubject]);

  useEffect(() => {
    if (apData?.waypoints_over_L && apData.mission_id !== "custom") {
      setCustomWps(apData.waypoints_over_L);
    }
  }, [apData?.mission_id]);

  if (activeSubject === null) {
    return (
      <div className="p-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-center space-y-2.5">
        <div className="text-[12.5px] font-bold text-[var(--text-primary)]">No Ship Dynamics Subject Selected</div>
        <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
          Select a maneuvering, crash-stop, autopilot, or seakeeping subject from the left tree to edit its setup.
        </p>
        <div className="grid grid-cols-2 gap-1.5 text-[10.5px] font-semibold">
          {(["maneuvering_turning", "maneuvering_zigzag", "crash_stop", "autopilot", "seakeeping"] as const).map((sid) => (
            <button
              key={sid}
              type="button"
              onClick={() => onSelectSubject?.(sid)}
              className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
            >
              {DYNAMICS_SUBJECT_META[sid]?.title}
            </button>
          ))}
        </div>
      </div>
    );
  }

  if (!fos || !fos.available || !fos.metadata || !fos.imo_maneuvers) {
    return (
      <div className="p-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[11.5px] text-[var(--text-muted)]">
        Load a hull in Stage 1 to configure 6-DOF maneuvering, astern stopping, and rough-sea trials.
      </div>
    );
  }

  const meta = fos.metadata;
  const imo = fos.imo_maneuvers;
  const tc35 = imo.turning_35;
  const cs = imo.crash_stop;
  const ap = fos.autopilot;
  const sk = fos.seakeeping;
  const scaleInfo = resolveEffectiveScaleInfo(state);
  const isShipEval = (fos.evaluated_scale_factor || 1) > 1.001;
  const hasModelScaling = (fos.scale_ratio || 1) > 1.001;
  const evalScaleBadge = isShipEval || scaleInfo.isFullScaleShip
    ? `1:1 Full Ship (${meta.L_wl_m.toFixed(1)} m)`
    : hasModelScaling
    ? `Model 1:${fos.scale_ratio} (${meta.L_wl_m.toFixed(2)} m)`
    : `Active 1:1 (${meta.L_wl_m.toFixed(2)} m)`;
  const propKind = String(state.blade?.inputs?.kind || ap?.propulsor_kind || "fpp").toLowerCase();
  const isPropCpp = propKind === "cpp";
  const provInfo = resolveStageProvenance(state, "dynamics");
  const dynRev = provInfo.hash ? provInfo.hash.slice(0, 8) : "live";
  const csReplayClean = sanitizeCrashStopReplayForPropulsor(cs?.replay_3d, isPropCpp);
  const csDisplayLabel = cs ? resolveCrashStopDisplayLabel(cs, isPropCpp) : "Shaft Reversal";
  const csModeReq = !isPropCpp && (cs?.machinery_mode_requested === "cpp_slew" || cs?.machinery_mode === "cpp_slew")
    ? "auto"
    : cs?.machinery_mode_requested || cs?.machinery_mode || "auto";
  const csModesFiltered = (cs?.modes_available || []).filter((m) => isPropCpp || m.id !== "cpp_slew");

  const scopedSubject =
    activeSubject && activeSubject in DYNAMICS_SUBJECT_META ? activeSubject : null;
  const isScoped = Boolean(scopedSubject) && !showAllSections;
  const isConsolidatedSingleView = Boolean(
    scopedSubject && ["maneuvering_turning", "maneuvering_zigzag", "autopilot", "seakeeping"].includes(scopedSubject)
  );
  const showTurning = !isScoped || scopedSubject === "maneuvering_turning";
  const showZigzag = !isScoped || scopedSubject === "maneuvering_zigzag";
  const showCrashStop = !isScoped || scopedSubject === "crash_stop";
  const showStep2 = !isScoped || scopedSubject === "seakeeping";
  const showStep3 = !isScoped || scopedSubject === "autopilot";
  const act = fos.actuators;
  const fieldErr = (f: string) => validationErrors?.find((e) => e.field === f)?.message || null;

  const focusDynamicsResults = (targetSubject?: InspectorSubjectId) => {
    if (onNavigateStage) {
      onNavigateStage("dynamics", targetSubject || scopedSubject || "maneuvering_turning");
    } else if (onSelectSubject && targetSubject) {
      onSelectSubject(targetSubject);
    } else {
      onNavigateStudio?.("dynamics");
    }
    window.dispatchEvent(new CustomEvent("adriti-focus-dynamics-results", { detail: { subject: targetSubject || scopedSubject } }));
  };

  const isReplayMatch = (rep?: SeaTrialReplayPayload | null) => {
    if (!activeReplay || !rep) return false;
    return activeReplay.title === rep.title && (activeReplay.kind || "") === (rep.kind || "");
  };

  const toggleReplay = (rep?: SeaTrialReplayPayload) => {
    if (!rep) return;
    if (isReplayMatch(rep) && onStopSeaTrialReplay) {
      onStopSeaTrialReplay();
      onShowToast?.(`Exited 3D Replay: ${rep.title}`, "ok");
      return;
    }
    onStartSeaTrialReplay?.(rep);
    onShowToast?.(`Launched 6-DOF MMG 3D Replay (not CFD): ${rep.title}`, "ok");
  };

  const runCrashStop = async (patch: { machinery_mode?: string; astern_rpm_ratio?: number; rudder_hold_deg?: number }) => {
    setBusyKey("crash_stop");
    try {
      const next = await api.runFossenCrashStop(patch);
      onStateChange(next);
      const nextCs = next.fossen?.imo_maneuvers?.crash_stop;
      setEvalNotice({
        status: "ok",
        title: "Crash-Stop Evaluation Updated",
        detail: nextCs
          ? `Track reach ${nextCs.track_reach_over_L.toFixed(2)}L (${nextCs.stop_time_s.toFixed(0)} s) · ${resolveCrashStopDisplayLabel(nextCs, isPropCpp)}`
          : "Crash-stop updated.",
        subject: "crash_stop",
      });
      onShowToast?.("Crash-stop updated — click View Dynamics Results to inspect.", "ok");
      if (activeReplay?.kind === "crash_stop" && nextCs?.replay_3d) {
        onStartSeaTrialReplay?.(sanitizeCrashStopReplayForPropulsor(nextCs.replay_3d, isPropCpp)!);
      }
    } catch (err: any) {
      setEvalNotice({
        status: "error",
        title: "Crash-Stop Evaluation Failed",
        detail: err?.message || "Failed to evaluate crash-stop.",
        subject: "crash_stop",
      });
      onShowToast?.(err?.message || "Crash-stop evaluation failed", "warn");
    } finally {
      setBusyKey(null);
    }
  };

  const runSeakeeping = async (patch: {
    criteria_id?: string;
    Hs_m?: number;
    Tp_s?: number;
    active_heading_deg?: number;
    polar_mode?: "hull_stanag" | "shol_flight_deck";
    shol_enabled?: boolean;
    bridge_x_over_L?: number;
    fin_stabilizer_enabled?: boolean;
  }) => {
    setBusyKey("seakeeping");
    try {
      const next = await api.runFossenSeakeeping(patch);
      onStateChange(next);
      const nextSk = next.fossen?.seakeeping;
      setEvalNotice({
        status: "ok",
        title: "Seakeeping & SHOL Updated",
        detail: nextSk
          ? `${nextSk.operability_index_pct.toFixed(1)}% operable at Hs=${nextSk.sea_state.Hs_m} m, Tp=${nextSk.sea_state.Tp_s} s, β=${Math.round(nextSk.sea_state.active_heading_deg)}°`
          : "Seakeeping updated.",
        subject: "seakeeping",
      });
      onShowToast?.("Seakeeping updated — click View Dynamics Results to inspect.", "ok");
      if (activeReplay?.kind === "seakeeping" && nextSk?.replay_3d) {
        onStartSeaTrialReplay?.(nextSk.replay_3d);
      }
    } catch (err: any) {
      setEvalNotice({
        status: "error",
        title: "Seakeeping Evaluation Failed",
        detail: err?.message || "Failed to evaluate seakeeping.",
        subject: "seakeeping",
      });
      onShowToast?.(err?.message || "Seakeeping evaluation failed", "warn");
    } finally {
      setBusyKey(null);
    }
  };

  const runAutopilot = async (overrideMission?: string, overrideCppMode?: string) => {
    setBusyKey("autopilot");
    const mId = overrideMission ?? apMission;
    const wpSnap = mId === "custom" ? `${customWps.length} custom WPs` : mId;
    const snapshotText = `Mission=${wpSnap} · Cur=${curKn.toFixed(1)}kn@${curDir}° · Wind=${windKn.toFixed(0)}kn@${windDir}°`;
    try {
      const isCppNow =
        String(apData?.propulsor_kind || state.blade?.inputs?.kind || "").toLowerCase() === "cpp" ||
        Boolean(apData?.cpp_pitch_deg?.length);
      const next = await api.runFossenAutopilot({
        mission_id: mId,
        waypoints_over_L: mId === "custom" ? customWps : undefined,
        current_speed_kn: curKn,
        current_dir_deg: curDir,
        wind_speed_kn: windKn,
        wind_dir_deg: windDir,
        twin_diff_rpm_pct: twinDiffPct,
        rudder_jam_deg: rudderJamDeg,
        ...(isCppNow ? { cpp_mode: overrideCppMode ?? apCppMode } : {}),
      });
      onStateChange(next);
      const nextAp = next.fossen?.autopilot;
      if (nextAp?.waypoints_over_L && mId !== "custom") {
        setCustomWps(nextAp.waypoints_over_L);
      }
      const metricsTxt = nextAp?.metrics
        ? `CTE RMS ${nextAp.metrics.cross_track_rms_L.toFixed(3)}L · Max Rudder ${nextAp.metrics.max_rudder_deg.toFixed(1)}° · ${nextAp.metrics.waypoints_completed}/${nextAp.metrics.waypoints_total} legs (${nextAp.metrics.mission_duration_s.toFixed(0)} s)`
        : "Track simulation converged.";
      setApSimOutcome({
        status: "ok",
        at: new Date().toLocaleTimeString(),
        mission: nextAp?.mission_label || mId,
        snapshot: snapshotText,
        summary: metricsTxt,
      });
      setEvalNotice({
        status: "ok",
        title: "Autopilot Track Simulated",
        detail: metricsTxt,
        snapshot: snapshotText,
        subject: "autopilot",
      });
      onShowToast?.(`Autopilot simulated (${metricsTxt}) — View Dynamics Results`, "ok");
      if (activeReplay?.kind === "autopilot" && nextAp?.replay_3d) {
        onStartSeaTrialReplay?.(nextAp.replay_3d);
      }
    } catch (err: any) {
      const msg = err?.message || "Autopilot track simulation failed.";
      setApSimOutcome({
        status: "error",
        at: new Date().toLocaleTimeString(),
        mission: mId,
        snapshot: snapshotText,
        summary: msg,
      });
      setEvalNotice({
        status: "error",
        title: "Autopilot Simulation Error",
        detail: msg,
        snapshot: snapshotText,
        subject: "autopilot",
      });
      onShowToast?.(msg, "warn");
    } finally {
      setBusyKey(null);
    }
  };

  const pushWpUndo = (prev: Array<[number, number]>) => {
    setWpUndoStack((stk) => [...stk.slice(-9), prev.map((p) => [p[0], p[1]] as [number, number])]);
  };

  return (
    <div className="space-y-2.5">
      {/* Scoped Subject Header (M2D) — stacks cleanly at 1024x640, clarifies consolidated Quick/Advanced */}
      {scopedSubject && (
        <div className="rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-2 ms-ref-stack">
          <div className="min-w-0 space-y-0.5">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[11.5px] font-bold text-[var(--text-primary)]">
                {DYNAMICS_SUBJECT_META[scopedSubject]?.title}
              </span>
              {workTab && (
                <span className="px-1.5 py-0 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[9px] font-mono uppercase text-[var(--text-secondary)]">
                  {workTab}
                </span>
              )}
              {isConsolidatedSingleView && (
                <span
                  data-testid="dynamics-unified-view-badge"
                  title="Quick and Advanced modes share this unified engineering view so all maneuver inputs and units remain visible."
                  className="px-1.5 py-0 rounded bg-sky-500/15 border border-sky-500/30 text-[9px] font-semibold text-sky-800 dark:text-sky-200"
                >
                  Unified View ({detailMode === "all" ? "All Controls" : "Quick = Full Controls"})
                </span>
              )}
            </div>
            <div className="text-[10px] text-[var(--text-secondary)] leading-snug">
              {DYNAMICS_SUBJECT_META[scopedSubject]?.subtitle}
            </div>
          </div>
          <div className="ms-ref-stack-actions">
            <button
              type="button"
              onClick={() => setShowAllSections((v) => !v)}
              className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold text-[var(--text-primary)] whitespace-nowrap"
            >
              {showAllSections ? "Focus Selected" : "Show all Dynamics sections"}
            </button>
            {onOpenHelp && (
              <button
                type="button"
                aria-label={`Help: ${DYNAMICS_SUBJECT_META[scopedSubject]?.title}`}
                onClick={() =>
                  onOpenHelp(
                    DYNAMICS_SUBJECT_META[scopedSubject]?.helpTopicId,
                    DYNAMICS_SUBJECT_META[scopedSubject]?.title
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

      {/* P2 - POWERING AND DYNAMICS: Persistent Evaluation Outcome Notice with View Dynamics Results Link */}
      {evalNotice && (
        <div
          role={evalNotice.status === "error" ? "alert" : "status"}
          data-testid="dynamics-eval-outcome-banner"
          className={`rounded-lg border px-2.5 py-2 space-y-1 text-[10.5px] ${
            evalNotice.status === "error"
              ? "border-rose-500/45 bg-rose-500/10 text-rose-800 dark:text-rose-200"
              : "border-emerald-500/45 bg-emerald-500/10 text-emerald-900 dark:text-emerald-200"
          }`}
        >
          <div className="ms-ref-stack font-bold">
            <span className="flex items-center gap-1">
              {evalNotice.status === "error" ? <AlertTriangle className="w-3.5 h-3.5 shrink-0" /> : <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />}
              <span>{evalNotice.title}</span>
            </span>
            <div className="ms-ref-stack-actions">
              <button
                type="button"
                onClick={() => focusDynamicsResults(evalNotice.subject)}
                className="px-2 py-0.5 rounded bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[10px] font-bold"
              >
                View Dynamics Results →
              </button>
            </div>
          </div>
          <div className="text-[10px] font-mono">{evalNotice.detail}</div>
          {evalNotice.snapshot && <div className="text-[9.5px] opacity-85 font-mono">Inputs: {evalNotice.snapshot}</div>}
        </div>
      )}

      {/* D3: Compact 1-Click 3D Sea-Trial Replay Grid with Resolved Mode, Method & Revision */}
      {onStartSeaTrialReplay && (
        <div
          data-help-id="vp_sea_trial_replay"
          data-help-label="Stage 5 · 3D Sea-Trial Replays"
          onPointerDown={(e) => syncHelpEvent(e, "vp_sea_trial_replay", "Stage 5 · 3D Sea-Trial Replays")}
          className="rounded-lg border border-sky-500/35 bg-[var(--bg-panel)] p-2.5 space-y-2 shadow-xs"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)] flex items-center gap-1">
              <Play className="w-3 h-3 text-sky-500 fill-current" /> 3D Sea-Trial Replays
            </span>
            <div className="flex items-center gap-1">
              <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9px] font-mono text-[var(--text-secondary)]">
                Rev {dynRev} · {provInfo.stale ? "STALE" : "Fresh"}
              </span>
              {activeReplay && onStopSeaTrialReplay && (
                <button
                  type="button"
                  onClick={onStopSeaTrialReplay}
                  className="px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-[9.5px] font-bold flex items-center gap-1"
                >
                  <Square className="w-2.5 h-2.5 fill-current" /> Stop
                </button>
              )}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-1 text-[10.5px] font-bold">
            {tc35?.replay_3d && (
              <button
                type="button"
                onClick={() => toggleReplay(tc35.replay_3d)}
                className={`py-1.5 px-2 rounded border flex items-center justify-center gap-1 transition-colors ${
                  isReplayMatch(tc35.replay_3d)
                    ? "bg-emerald-600 text-white border-emerald-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Compass className="w-3 h-3 text-sky-500" /> 35° Turn
              </button>
            )}
            {imo.zigzag_20_20?.replay_3d && (
              <button
                type="button"
                onClick={() => toggleReplay(imo.zigzag_20_20.replay_3d)}
                className={`py-1.5 px-2 rounded border flex items-center justify-center gap-1 transition-colors ${
                  isReplayMatch(imo.zigzag_20_20.replay_3d)
                    ? "bg-emerald-600 text-white border-emerald-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Play className="w-2.5 h-2.5 text-sky-500 fill-current" /> Zig-Zag
              </button>
            )}
            {csReplayClean && (
              <button
                type="button"
                onClick={() => toggleReplay(csReplayClean)}
                className={`py-1.5 px-2 rounded border flex items-center justify-center gap-1 transition-colors ${
                  isReplayMatch(csReplayClean)
                    ? "bg-emerald-600 text-white border-emerald-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Activity className="w-3 h-3 text-amber-500" /> Crash-Stop
              </button>
            )}
            {sk?.replay_3d && (
              <button
                type="button"
                onClick={() => toggleReplay(sk.replay_3d)}
                className={`py-1.5 px-2 rounded border flex items-center justify-center gap-1 transition-colors ${
                  activeReplay?.kind === "seakeeping"
                    ? "bg-emerald-600 text-white border-emerald-500"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Waves className="w-3 h-3 text-teal-500" /> Rough Seas
              </button>
            )}
          </div>
          <div className="text-[9.5px] font-mono text-[var(--text-muted)] space-y-0.5 pt-0.5 border-t border-[var(--border-subtle)]/50">
            <div>Method: 6-DOF MMG Trajectory Replay (not time-domain CFD)</div>
            <div>Propulsor Mode: {isPropCpp ? "CPP Pitch-Modulated" : `FPP (${csDisplayLabel})`} · {fos.regime_label || "Maneuvering"}</div>
          </div>
        </div>
      )}

      {/* Shared Vessel & Actuator Context (single collapsible summary across Dynamics sub-pages) */}
      <AccordionSection
        title="Vessel & Actuator Context"
        summary={`${evalScaleBadge} · ${meta.U0_kn.toFixed(1)} kn · ${isPropCpp ? "CPP" : "FPP"} · GM ${meta.GM_T_m.toFixed(2)} m`}
        helpTopicId="s2_fossen_maneuvering"
        helpText="Shared evaluation scale, design speed, KG/GM hydrostatic stability, propulsor mode, and rudder actuator area used across all maneuvering and seakeeping checks."
        defaultOpen={!isScoped}
      >
        <MicroSelect
          label="Evaluation Scale"
          value={isShipEval ? "ship" : "active"}
          options={[
            {
              value: "active",
              label: scaleInfo.isFullScaleShip
                ? `Active Workspace (${meta.L_wl_m.toFixed(1)} m, 1:1 Full Ship)`
                : hasModelScaling
                ? `Model 1:${fos.scale_ratio} (${meta.L_wl_m.toFixed(2)} m)`
                : `Active Workspace (${meta.L_wl_m.toFixed(2)} m, 1:1)`,
            },
            ...(hasModelScaling ? [{ value: "ship", label: `1:1 Full Ship (λ=${fos.scale_ratio})` }] : []),
          ]}
          onChange={async (mode) => {
            const next = await api.evaluateFossen({ scale_mode: mode });
            onStateChange(next);
            setEvalNotice({
              status: "ok",
              title: "Dynamics Scale Evaluated",
              detail: `Evaluated at ${mode === "ship" ? "1:1 Full-Scale Ship" : evalScaleBadge}`,
            });
          }}
        />
        {!hasModelScaling && (
          <div className="text-[9.5px] text-[var(--text-secondary)] px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
            {scaleInfo.isFullScaleShip
              ? `1:1 Full Ship (λ = 1.0): Hull & propulsor operate at full ship scale (${meta.L_wl_m.toFixed(1)} m).`
              : `Active Workspace (1:1, λ = 1.0): Model-to-ship scaling option appears when a model scale λ > 1 is configured in Stage 1.`}
          </div>
        )}

        <LinkedParamSummary
          label="KG & Transverse Stability (GM_T)"
          value={
            fos.provenance?.kg_assumed
              ? `Assumed KG ${fos.provenance.kg_m?.toFixed(3)} m · GM_T ${meta.GM_T_m.toFixed(2)} m`
              : `KG ${fos.provenance?.kg_m?.toFixed(3) ?? "—"} m · GM_T ${meta.GM_T_m.toFixed(2)} m`
          }
          sourceLabel="Hull → Waterplane"
          stale={Boolean(fos.provenance?.kg_assumed)}
          helpText="Vertical CG (KG) and metacentric height govern heel angle in turning circles and roll period T_φ in seakeeping."
          onJumpToOwner={() => onNavigateStage?.("hull", "waterplane")}
        />

        <LinkedParamSummary
          label="Propulsor & Speed Context"
          value={`${isPropCpp ? "CPP (Controllable)" : "FPP (Fixed-Pitch)"} · ${act?.n_propellers ?? 1}×${(act?.D_m ?? 0).toFixed(2)} m @ ${(act?.n0_rpm ?? 0).toFixed(0)} RPM · U₀=${meta.U0_kn.toFixed(1)} kn`}
          sourceLabel="Propulsor → Setup"
          helpText="Propulsor pitch mechanism (FPP/CPP), shaft count, and diameter are owned in Stage 3; U₀ syncs with Stage 2 Design Speed."
          onJumpToOwner={() => onNavigateStage?.("propulsor", "propulsor")}
        />

        {act && (
          <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] space-y-0.5">
            <div className="font-bold text-[var(--text-primary)]">Physical Rudder Actuator Scope</div>
            <div className="font-mono tabular-nums text-[var(--text-secondary)]">
              A_R = {act.A_rudder_m2.toFixed(2)} m² · ±{act.delta_max_deg}° ({act.delta_rate_max_deg_s.toFixed(1)}°/s)
            </div>
            <div className="text-[9.5px] text-[var(--text-muted)]">
              Source: {act.rudder_source || "Propulsor Stern Rudder / Hull Context"} (distinct from off-design Rudder Jam fault test).
            </div>
          </div>
        )}
      </AccordionSection>

      {/* Maneuver-Specific Section 1A: 35° Turning Circle */}
      {showTurning && (
      <AccordionSection
        step="1"
        title="35° Turning Circle Controls"
        summary={`TD ${tc35.tactical_diameter_over_L.toFixed(2)}L · Adv ${tc35.advance_over_L.toFixed(2)}L · ${tc35.advance_pass && tc35.tactical_pass ? "PASS" : "CHECK"}`}
        helpTopicId="s2_fossen_maneuvering"
        helpText="Configure turning inertia gyradii, twin-screw differential thrust, and off-design rudder-jam fault checks for the IMO MSC.137(76) 35° turn."
        defaultOpen
        forceOpen={isScoped && scopedSubject === "maneuvering_turning" ? true : undefined}
      >
        <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono tabular-nums space-y-0.5">
          <div className="font-sans font-bold text-[var(--text-primary)] flex items-center justify-between gap-1">
            <span>IMO MSC.137(76) Turning Criteria ({evalScaleBadge})</span>
          </div>
          <div className="text-[var(--text-secondary)]">
            Advance {tc35.advance_over_L.toFixed(2)}L (≤ {tc35.imo_advance_limit_L.toFixed(1)}L) · Tactical Dia {tc35.tactical_diameter_over_L.toFixed(2)}L (≤ {tc35.imo_tactical_limit_L.toFixed(1)}L) · Heel {tc35.steady_heel_deg.toFixed(1)}°
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <MicroNumberInput
            label="Roll R44 / B"
            value={Number(meta.gyradius_ratios[0].toFixed(3))}
            step={0.01}
            min={0.25}
            max={0.45}
            onChange={async (v) => onStateChange(await api.evaluateFossen({ r44_over_B: v }))}
          />
          <MicroNumberInput
            label="Yaw R66 / L"
            value={Number(meta.gyradius_ratios[2].toFixed(3))}
            step={0.01}
            min={0.20}
            max={0.32}
            onChange={async (v) => onStateChange(await api.evaluateFossen({ r66_over_L: v }))}
          />
          <MicroNumberInput
            label="Twin Diff ΔRPM [%]"
            value={twinDiffPct}
            step={5}
            min={-50}
            max={50}
            onChange={async (v) => {
              setTwinDiffPct(v);
              onStateChange(await api.evaluateFossen({ twin_diff_rpm_pct: v }));
            }}
          />
          <MicroNumberInput
            label="Rudder Jam Fault [°]"
            value={rudderJamDeg}
            step={5}
            min={-35}
            max={35}
            boundsHint="Fault-test scenario only (not rudder geometry)"
            onChange={async (v) => {
              setRudderJamDeg(v);
              onStateChange(await api.evaluateFossen({ rudder_jam_deg: v }));
            }}
          />
        </div>
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          <button
            type="button"
            disabled={busyKey !== null}
            onClick={async () => {
              setBusyKey("turning");
              try {
                const next = await api.evaluateFossen({
                  r44_over_B: Number(meta.gyradius_ratios[0].toFixed(3)),
                  r66_over_L: Number(meta.gyradius_ratios[2].toFixed(3)),
                  twin_diff_rpm_pct: twinDiffPct,
                  rudder_jam_deg: rudderJamDeg,
                });
                onStateChange(next);
                setEvalNotice({
                  status: "ok",
                  title: "35° Turning Circle Evaluated",
                  detail: `TD ${next.fossen?.imo_maneuvers?.turning_35?.tactical_diameter_over_L.toFixed(2) ?? tc35.tactical_diameter_over_L.toFixed(2)}L · Adv ${next.fossen?.imo_maneuvers?.turning_35?.advance_over_L.toFixed(2) ?? tc35.advance_over_L.toFixed(2)}L (${evalScaleBadge})`,
                  subject: "maneuvering_turning",
                });
              } finally {
                setBusyKey(null);
              }
            }}
            className="flex-1 py-1.5 px-2 rounded ms-cta-execute text-[10.5px]"
          >
            {busyKey === "turning" ? "Evaluating…" : "Evaluate 35° Turn"}
          </button>
          <button
            type="button"
            onClick={() => focusDynamicsResults("maneuvering_turning")}
            className="py-1.5 px-2 rounded border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-800 dark:text-sky-200 font-semibold text-[10.5px] flex items-center gap-1"
          >
            <span>Turning Plot &amp; Criteria</span>
            <ArrowRight className="w-3 h-3" aria-hidden="true" />
          </button>
        </div>
      </AccordionSection>
      )}

      {/* Maneuver-Specific Section 1B: Zig-Zag 10/10 & 20/20 */}
      {showZigzag && (
      <AccordionSection
        step="1"
        title="Zig-Zag 10/10 & 20/20 Controls"
        summary={`10/10 OV ${imo.zigzag_10_10.overshoot_1_deg.toFixed(1)}° · 20/20 OV ${imo.zigzag_20_20.overshoot_1_deg.toFixed(1)}°`}
        helpTopicId="s2_fossen_maneuvering"
        helpText="Configure yaw inertia and twin-screw differential thrust for IMO Kempf 10°/10° & 20°/20° zig-zag course-checking."
        defaultOpen
        forceOpen={isScoped && scopedSubject === "maneuvering_zigzag" ? true : undefined}
      >
        <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono tabular-nums space-y-1">
          <div className="font-sans font-bold text-[var(--text-primary)]">Course Stability, Nomoto K/T &amp; IMO Overshoot</div>
          <div className="text-[var(--text-secondary)]">
            {fos.nomoto?.course_stable ? "Course Stable (C' > 0)" : "Marginally Unstable"} · K={fos.nomoto?.K_1_s?.toFixed(3) ?? "—"} 1/s · T={fos.nomoto?.T_s?.toFixed(1) ?? "—"} s
          </div>
          <div className="text-[var(--text-secondary)]">
            10°/10° 1st OV: <strong>{imo.zigzag_10_10.overshoot_1_deg.toFixed(1)}°</strong> (≤ {imo.zigzag_10_10.imo_ov1_limit_deg.toFixed(1)}°, {imo.zigzag_10_10.pass ? "PASS" : "CHECK"}) · 20°/20°: <strong>{imo.zigzag_20_20.overshoot_1_deg.toFixed(1)}°</strong> (≤ {imo.zigzag_20_20.imo_ov1_limit_deg.toFixed(1)}°, {imo.zigzag_20_20.pass ? "PASS" : "CHECK"})
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MicroNumberInput
            label="Yaw R66 / L"
            value={Number(meta.gyradius_ratios[2].toFixed(3))}
            step={0.01}
            min={0.20}
            max={0.32}
            onChange={async (v) => onStateChange(await api.evaluateFossen({ r66_over_L: v }))}
          />
          <MicroNumberInput
            label="Twin Diff ΔRPM [%]"
            value={twinDiffPct}
            step={5}
            min={-50}
            max={50}
            onChange={async (v) => {
              setTwinDiffPct(v);
              onStateChange(await api.evaluateFossen({ twin_diff_rpm_pct: v }));
            }}
          />
        </div>
        <button
          type="button"
          onClick={() => focusDynamicsResults("maneuvering_zigzag")}
          className="w-full py-1.5 px-2 rounded border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-800 dark:text-sky-200 font-bold text-[10.5px] flex items-center justify-center gap-1"
        >
          <span>Review 10°/10° &amp; 20°/20° Overshoot Results</span>
          <ArrowRight className="w-3 h-3" aria-hidden="true" />
        </button>
        <button
          type="button"
          disabled={busyKey !== null}
          onClick={async () => {
            setBusyKey("study");
            try {
              const res = await api.createFossenManeuveringStudy("combined");
              onStateChange(res.state);
              onShowToast?.(`Created Captive Maneuvering Study ${res.study_name} in Stage 6.`, "ok");
              onOpenStudiesTab?.();
            } finally {
              setBusyKey(null);
            }
          }}
          className="w-full py-1.5 px-2 rounded bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] font-semibold text-[10.5px] flex items-center justify-center gap-1"
        >
          <Layers className="w-3 h-3 text-amber-500" /> Create Captive CFD Drift + MRF Study
        </button>
      </AccordionSection>
      )}

      {/* Maneuver-Specific Section 1C: Emergency Crash-Stop */}
      {showCrashStop && cs && (
      <AccordionSection
        step="1"
        title="Emergency Crash-Stop Setup"
        summary={`Track ${cs.track_reach_over_L.toFixed(2)}L · ${csDisplayLabel}`}
        helpTopicId="s2_crash_stop_4q"
        helpText="Configure 4-quadrant full-astern stopping reversal mode, astern RPM ratio, and helm hold angle."
        defaultOpen
        forceOpen={isScoped && scopedSubject === "crash_stop" ? true : undefined}
      >
        <MicroSelect
          label="Crash-Stop Reversal Mode"
          value={csModeReq}
          options={csModesFiltered.map((m) => ({ value: m.id, label: m.label }))}
          onChange={(v) => runCrashStop({ machinery_mode: v })}
        />
        <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] space-y-1 text-[var(--text-secondary)]">
          <div>
            <strong className="text-[var(--text-primary)]">Resolved Source:</strong>{" "}
            {csModeReq === "auto"
              ? `Auto-detected from Propulsor → Setup (${isPropCpp ? "CPP" : "FPP"}) → ${csDisplayLabel}`
              : `Manual override (${csModeReq}) → ${csDisplayLabel}`}
          </div>
          <div className="text-[var(--text-muted)] leading-snug">
            <strong>Assumptions &amp; Consequences:</strong> 4-quadrant Wageningen thrust/torque, {Math.round(cs.astern_rpm_ratio * 100)}% astern RPM ratio, reversal lag t_rev = {cs.shaft_reversal_time_s.toFixed(1)} s{cs.single_screw_walk_active ? ", single-screw paddle-wheel sheer active" : ", balanced twin-screw / zero walk"}. Switching mode alters reversal lag &amp; stopping reach; rudder/fin auto-sizing below does not overwrite prime-mover reversal physics.
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MicroNumberInput
            label="Astern Ratio"
            value={cs.astern_rpm_ratio}
            step={0.04}
            min={0.45}
            max={0.95}
            onChange={(v) => runCrashStop({ astern_rpm_ratio: v })}
          />
          <MicroNumberInput
            label="Helm Hold [°]"
            value={cs.rudder_hold_deg}
            step={5}
            min={-35}
            max={35}
            onChange={(v) => runCrashStop({ rudder_hold_deg: v })}
          />
        </div>
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          <button
            type="button"
            disabled={busyKey === "crash_stop"}
            onClick={() => runCrashStop({ machinery_mode: csModeReq, astern_rpm_ratio: cs.astern_rpm_ratio, rudder_hold_deg: cs.rudder_hold_deg })}
            className="flex-1 py-1.5 px-2 rounded ms-cta-execute text-[10.5px]"
          >
            {busyKey === "crash_stop" ? "Evaluating…" : "Evaluate Crash-Stop"}
          </button>
          <button
            type="button"
            onClick={() => focusDynamicsResults("crash_stop")}
            className="py-1.5 px-2 rounded border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-800 dark:text-sky-200 font-semibold text-[10.5px] flex items-center gap-1"
          >
            <span>Stopping Track</span>
            <ArrowRight className="w-3 h-3" aria-hidden="true" />
          </button>
        </div>
      </AccordionSection>
      )}

      {/* Step 2: Rough-Sea Waves & Helicopter SHOL (D1) */}
      {sk && showStep2 && (
        <AccordionSection
          step="2"
          title="Rough Seas & Helicopter SHOL"
          summary={`Hs ${sk.sea_state.Hs_m} m · ${sk.operability_index_pct.toFixed(0)}%`}
          helpTopicId="s5_stanag_shol_twin_mmg"
          helpText="Configure wave height Hs, peak period Tp, wave heading, STANAG 4154 / passenger operability criteria, and active fin stabilizers."
          defaultOpen={false}
          forceOpen={isScoped && scopedSubject === "seakeeping" ? true : undefined}
        >
          <MicroSelect
            label="Operability Criteria"
            value={sk.criteria_id}
            options={(sk.presets || []).map((p) => ({ value: p.id, label: p.label }))}
            onChange={(v) => runSeakeeping({ criteria_id: v })}
          />
          <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] space-y-0.5 text-[var(--text-secondary)]">
            <div className="font-mono">{resolveSeakeepingCriteriaSummary(sk)}</div>
            <div>
              <b>Criteria Applicability &amp; Independence:</b> {sk.criteria_label || sk.criteria_id} @ U₀={sk.sea_state.U0_ship_kn.toFixed(1)} kn · Hs/Tp/β here is <strong>independent of Stage 2 VOF waves</strong> · Method: {sk.solver_method_label || "2.5D Strip-Theory Screening (Not Formal Qualification)"} · Rev {dynRev} ({provInfo.stale ? "Stale" : "Current"}).
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput
              label="Wave Height Hs [m]"
              value={sk.sea_state.Hs_m}
              step={0.25}
              min={0.25}
              max={12.0}
              error={fieldErr("Hs_m")}
              onChange={(v) => runSeakeeping({ Hs_m: v })}
            />
            <MicroNumberInput
              label="Wave Period Tp [s]"
              value={sk.sea_state.Tp_s}
              step={0.5}
              min={3.5}
              max={20.0}
              error={fieldErr("Tp_s")}
              onChange={(v) => runSeakeeping({ Tp_s: v })}
            />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <MicroSelect
              label="Wave Heading β"
              value={String(Math.round(sk.sea_state.active_heading_deg))}
              options={[
                { value: "180", label: "180° Head Seas" },
                { value: "150", label: "150° Bow-Quarter" },
                { value: "120", label: "120° Stbd Bow-Beam" },
                { value: "90", label: "90° Beam Seas" },
                { value: "45", label: "45° Stern-Quarter" },
                { value: "0", label: "0° Following Seas" },
              ]}
              onChange={(v) => runSeakeeping({ active_heading_deg: Number(v) })}
            />
            <MicroNumberInput
              label="Bridge x / L"
              value={bridgeXOverL}
              step={0.05}
              min={-0.3}
              max={0.45}
              onChange={(v) => {
                setBridgeXOverL(v);
                runSeakeeping({ bridge_x_over_L: v });
              }}
            />
          </div>
          <div className="px-2 py-1 rounded bg-sky-500/8 border border-sky-500/25 text-[9.5px] text-[var(--text-secondary)]">
            Heading &amp; NED Frame: <strong>180° Head</strong> · <strong>90° Stbd Beam</strong> · <strong>0° Following</strong> | NED: +X Forward/North, +Y Starboard/East, +Z Down.
          </div>
          <MicroToggle
            label="Active Fin Stabilizers (Roll Damping B_44)"
            sub="Idealized roll damping B_44 multiplier (not meshed 3D fin CAD)"
            checked={finStabOn}
            onChange={(on) => {
              setFinStabOn(on);
              runSeakeeping({ fin_stabilizer_enabled: on });
            }}
          />
          <div className="text-[9.5px] text-[var(--text-secondary)] px-2">
            <strong>Idealized Fin Caveat &amp; Screening Scope:</strong> active fins apply idealized B_44 damping (not resolved 3D CFD fin geometry; {finStabOn ? "75% critical roll-damping target" : "bare-hull/appendage baseline"}). Results provide engineering screening, not formal SHOL/classification qualification.
          </div>
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            <button
              type="button"
              disabled={busyKey === "seakeeping"}
              onClick={() => runSeakeeping({ criteria_id: sk.criteria_id, Hs_m: sk.sea_state.Hs_m, Tp_s: sk.sea_state.Tp_s, active_heading_deg: sk.sea_state.active_heading_deg, bridge_x_over_L: bridgeXOverL, fin_stabilizer_enabled: finStabOn })}
              className="flex-1 py-1.5 px-2 rounded ms-cta-execute text-[10.5px]"
            >
              {busyKey === "seakeeping" ? "Evaluating…" : "Evaluate Seakeeping"}
            </button>
            <button
              type="button"
              onClick={() => focusDynamicsResults("seakeeping")}
              className="py-1.5 px-2 rounded border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-800 dark:text-sky-200 font-semibold text-[10.5px] flex items-center gap-1"
            >
              <span>Seakeeping &amp; SHOL</span>
              <ArrowRight className="w-3 h-3" aria-hidden="true" />
            </button>
          </div>
        </AccordionSection>
      )}

      {/* Step 3: Waypoint Autopilot & Wind/Current (D2) */}
      {ap && showStep3 && (
        <AccordionSection
          step="3"
          title="Waypoint Autopilot & Wind"
          summary={`${ap.metrics.waypoints_completed}/${ap.metrics.waypoints_total} Legs`}
          helpTopicId="s2_ilos_autopilot_replay"
          helpText="Configure closed-loop ILOS waypoint tracks, cross-current, and wind disturbances."
          defaultOpen={false}
          forceOpen={isScoped && scopedSubject === "autopilot" ? true : undefined}
        >
          <MicroSelect
            label="Mission Track"
            value={apMission}
            options={(ap.presets || []).map((p) => ({ value: p.id, label: p.label }))}
            onChange={(v) => {
              setApMission(v);
              if (v !== "custom") runAutopilot(v);
            }}
          />
          <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] text-[var(--text-secondary)] space-y-0.5">
            <div>
              <b>Track Source:</b> {apMission === "custom" ? `Custom User Waypoints (${customWps.length} pts)` : `Preset Route (${ap.mission_label || apMission})`} ·{" "}
              <span className="font-mono">
                {ap.x_over_L?.length ? `Solved (${ap.x_over_L.length} pts · Rev ${dynRev})` : "Not yet simulated"}
              </span>
            </div>
            <div>
              <b>Direction &amp; Replay:</b> From <span className="font-mono">WP0</span> → <span className="font-mono">WP{Math.max(1, (apMission === "custom" ? customWps.length : ap.waypoints_over_L?.length || 2) - 1)}</span> in NED (+X North/Fwd, +Y Stbd/East; 0°=+X, 90°=+Y). <b>Simulate Track</b> solves 6-DOF MMG closed-loop ILOS (not live autopilot or CFD); <b>3D Replay</b> animates the solved trajectory.
            </div>
          </div>
          {isPropCpp ? (
            <div className="space-y-1.5">
              <MicroSelect
                label="CPP Control Law"
                value={apCppMode}
                options={[
                  { value: "combinator", label: "Combinator (Var RPM)" },
                  { value: "pto_constant_rpm", label: "Constant-RPM PTO" },
                ]}
                onChange={(v) => {
                  setApCppMode(v);
                  runAutopilot(undefined, v);
                }}
              />
              <LinkedParamSummary
                label="Propulsor CPP Law"
                value={`Active: ${apCppMode === "pto_constant_rpm" ? "Constant-RPM PTO" : "Variable-RPM Combinator"}`}
                sourceLabel="Propulsor → Setup"
                helpText="Default CPP control law originates in Propulsor → Setup; changing it here re-runs the autopilot mission."
                onJumpToOwner={() => onNavigateStage?.("propulsor", "propulsor")}
              />
            </div>
          ) : (
            <LinkedParamSummary
              label="Propulsor Control Law"
              value="FPP Fixed-Pitch Shaft RPM"
              sourceLabel="Propulsor → Setup"
              helpText="CPP control law is inactive because Propulsor pitch mechanism is FPP."
              onJumpToOwner={() => onNavigateStage?.("propulsor", "propulsor")}
            />
          )}
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput label="Current [kn]" value={curKn} step={0.2} min={0} max={6} onChange={setCurKn} />
            <MicroNumberInput label="Current Dir [°]" value={curDir} step={15} min={0} max={360} onChange={setCurDir} />
            <MicroNumberInput label="Wind [kn]" value={windKn} step={2} min={0} max={50} onChange={setWindKn} />
            <MicroNumberInput label="Wind Dir [°]" value={windDir} step={15} min={0} max={360} onChange={setWindDir} />
          </div>
          {apMission === "custom" && (
            <div className="space-y-2 pt-1 border-t border-[var(--border-subtle)]/60">
              {/* D2: 2D Custom Mission Route Sketch */}
              <CustomMissionRouteSketchSvg
                waypoints={customWps}
                currentDirDeg={curDir}
                currentKn={curKn}
                windDirDeg={windDir}
                windKn={windKn}
              />

              <div className="flex items-center justify-between gap-1.5 text-[10.5px]">
                <span className="font-bold text-[var(--text-secondary)]">Waypoints [x/L, y/L]</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    disabled={wpUndoStack.length === 0}
                    onClick={() => {
                      const prev = wpUndoStack[wpUndoStack.length - 1];
                      if (!prev) return;
                      setWpUndoStack((stk) => stk.slice(0, -1));
                      setCustomWps(prev);
                    }}
                    title="Undo last waypoint add, edit, or delete"
                    className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] font-semibold flex items-center gap-0.5 disabled:opacity-45"
                  >
                    <RotateCcw className="w-2.5 h-2.5" /> Undo
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      pushWpUndo(customWps);
                      const last = customWps[customWps.length - 1] || [0, 0];
                      setCustomWps([...customWps, [Number((last[0] + 6).toFixed(1)), Number((last[1] + 2).toFixed(1))]]);
                    }}
                    className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] font-semibold flex items-center gap-0.5"
                  >
                    <Plus className="w-2.5 h-2.5" /> Add
                  </button>
                </div>
              </div>
              <div className="space-y-1">
                {customWps.map(([wx, wy], idx) => (
                  <div key={idx} className="flex items-center gap-1 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded px-1.5 py-1 text-[10.5px] font-mono">
                    <span className="text-[var(--text-muted)] font-bold">WP{idx}</span>
                    <input
                      type="number"
                      aria-label={`WP${idx} x/L`}
                      step="any"
                      value={wx}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value) || 0;
                        pushWpUndo(customWps);
                        setCustomWps((prev) => prev.map((p, i) => (i === idx ? [v, p[1]] : p)));
                      }}
                      className="w-12 bg-[var(--bg-input)] rounded px-1 py-0.5 text-right"
                    />
                    <input
                      type="number"
                      aria-label={`WP${idx} y/L`}
                      step="any"
                      value={wy}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value) || 0;
                        pushWpUndo(customWps);
                        setCustomWps((prev) => prev.map((p, i) => (i === idx ? [p[0], v] : p)));
                      }}
                      className="w-12 bg-[var(--bg-input)] rounded px-1 py-0.5 text-right"
                    />
                    {customWps.length > 2 && (
                      <button
                        type="button"
                        aria-label={`Delete waypoint WP${idx}`}
                        onClick={() => {
                          pushWpUndo(customWps);
                          setCustomWps((prev) => prev.filter((_, i) => i !== idx));
                        }}
                        className="text-rose-500 ml-auto p-0.5"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={busyKey === "autopilot"}
              onClick={() => runAutopilot()}
              className="flex-1 min-w-[115px] py-1.5 px-2 rounded ms-cta-execute text-[11px]"
            >
              {busyKey === "autopilot" ? "Running…" : "Simulate Track"}
            </button>
            {ap.replay_3d && onStartSeaTrialReplay && (
              <button
                type="button"
                onClick={() => toggleReplay(ap.replay_3d)}
                className="flex-1 min-w-[100px] py-1.5 px-2 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-[11px] flex items-center justify-center gap-1"
              >
                <Navigation className="w-3 h-3" /> 3D Replay
              </button>
            )}
            <button
              type="button"
              onClick={() => focusDynamicsResults("autopilot")}
              className="w-full py-1 px-2 rounded border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-800 dark:text-sky-200 font-semibold text-[10.5px] flex items-center justify-center gap-1"
            >
              <span>Review Autopilot Track &amp; CTE</span>
              <ArrowRight className="w-3 h-3" aria-hidden="true" />
            </button>
          </div>

          {/* D2: Persistent Simulate Track Outcome Banner + Input Snapshot */}
          {apSimOutcome && (
            <div
              role={apSimOutcome.status === "error" ? "alert" : "status"}
              data-testid="autopilot-sim-outcome"
              className={`rounded border px-2 py-1.5 text-[10px] space-y-0.5 ${
                apSimOutcome.status === "error"
                  ? "border-rose-500/45 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                  : "border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200"
              }`}
            >
              <div className="ms-ref-stack font-bold">
                <span>
                  {apSimOutcome.status === "error" ? "Track Simulation Error" : `Simulated: ${apSimOutcome.mission}`} ({apSimOutcome.at})
                </span>
                <div className="ms-ref-stack-actions">
                  <button
                    type="button"
                    onClick={() => focusDynamicsResults("autopilot")}
                    className="text-sky-700 dark:text-sky-300 underline font-semibold"
                  >
                    View Plot →
                  </button>
                </div>
              </div>
              <div className="font-mono">{apSimOutcome.summary}</div>
              <div className="font-mono text-[9px] opacity-85">Snapshot: {apSimOutcome.snapshot}</div>
            </div>
          )}
        </AccordionSection>
      )}

      {onAutoRemediate && (
        <button
          type="button"
          disabled={remediating}
          onClick={async () => {
            setRemediating(true);
            try {
              await onAutoRemediate();
            } finally {
              setRemediating(false);
            }
          }}
          className="w-full py-1.5 px-2.5 rounded-md border border-emerald-500/45 bg-emerald-500/12 hover:bg-emerald-500/20 text-emerald-800 dark:text-emerald-300 font-bold text-[11px] flex items-center justify-center gap-1.5"
        >
          {remediating ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
          <span>{remediating ? "Sizing Rudder & Fins…" : "Auto-Size Rudder & Stabilizers"}</span>
        </button>
      )}

      {onNavigateStudio && (
        <button
          type="button"
          onClick={() => onNavigateStudio("reports")}
          className="w-full py-2 px-3 rounded-md ms-cta-nav is-primary-nav text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
        >
          <span>Continue to 6 · Dossiers</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );
};

/**
 * Stage 5 Right Collapsible Results Dock (`FossenDynamicsPanel`):
 * 4 Focused Tabs (Summary · Maneuvering · Seakeeping · Exports) showing one clean view at a time.
 */
export const FossenDynamicsPanel: React.FC<{
  state: StudioState;
  onStateChange: (next: StudioState) => void;
  onShowToast?: (msg: string, tone?: "ok" | "warn") => void;
  onOpenStudiesTab?: () => void;
  onNavigateStudio?: (s: StudioId) => void;
  activeReplay?: SeaTrialReplayPayload | null;
  onStartSeaTrialReplay?: (replay: SeaTrialReplayPayload) => void;
  onStopSeaTrialReplay?: () => void;
  onAutoRemediate?: () => Promise<void> | void;
  onOpenAutoPilot?: () => void;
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
  onStateChange,
  onShowToast,
  onOpenStudiesTab,
  onNavigateStudio,
  activeReplay = null,
  onStartSeaTrialReplay,
  onStopSeaTrialReplay,
  onAutoRemediate,
  activeSubject,
  onSelectSubject,
  detailMode,
  workTab,
  onOpenHelp,
  onNavigateStage,
}) => {
  const fos = state.fossen;
  const [tab, setTab] = useState<"summary" | "maneuvering" | "seakeeping" | "exports">("summary");
  const [maneuverView, setManeuverView] = useState<"turn" | "zigzag" | "crash_stop" | "autopilot">("turn");
  const [seakeepView, setSeakeepView] = useState<"polar" | "raos">("polar");
  const [matrixTab, setMatrixTab] = useState<"prime" | "6dof" | "reduced" | "actuators">("prime");
  const [mat6Choice, setMat6Choice] = useState<
    "M_total_maneuvering" | "M_RB" | "M_A_zero_freq" | "M_A_wave_freq" | "D_L" | "G" | "C_total"
  >("M_total_maneuvering");
  const [zzMode, setZzMode] = useState<"10" | "20">("20");
  const [polarMode, setPolarMode] = useState<"speed_operability" | "limiting_hs">("speed_operability");
  const [polarEnvelopeMode, setPolarEnvelopeMode] = useState<"hull_stanag" | "shol_flight_deck">("hull_stanag");
  const [busyExport, setBusyExport] = useState<string | null>(null);
  const [remediating, setRemediating] = useState<boolean>(false);
  const [showAllScope, setShowAllScope] = useState<boolean>(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setShowAllScope(false);
    if (activeSubject === "maneuvering_turning") {
      setTab("maneuvering");
      setManeuverView("turn");
    } else if (activeSubject === "maneuvering_zigzag") {
      setTab("maneuvering");
      setManeuverView("zigzag");
    } else if (activeSubject === "crash_stop") {
      setTab("maneuvering");
      setManeuverView("crash_stop");
    } else if (activeSubject === "autopilot") {
      setTab("maneuvering");
      setManeuverView("autopilot");
    } else if (activeSubject === "seakeeping") {
      setTab("seakeeping");
    }
  }, [activeSubject]);

  useEffect(() => {
    const onFocusResults = (ev: Event) => {
      const subj = (ev as CustomEvent<{ subject?: InspectorSubjectId }>).detail?.subject;
      if (subj === "maneuvering_turning") {
        setTab("maneuvering");
        setManeuverView("turn");
      } else if (subj === "maneuvering_zigzag") {
        setTab("maneuvering");
        setManeuverView("zigzag");
      } else if (subj === "crash_stop") {
        setTab("maneuvering");
        setManeuverView("crash_stop");
      } else if (subj === "autopilot") {
        setTab("maneuvering");
        setManeuverView("autopilot");
      } else if (subj === "seakeeping") {
        setTab("seakeeping");
      }
      requestAnimationFrame(() => {
        bodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
      });
    };
    window.addEventListener("adriti-focus-dynamics-results", onFocusResults);
    return () => window.removeEventListener("adriti-focus-dynamics-results", onFocusResults);
  }, []);

  if (activeSubject === null) {
    return (
      <div className="p-4 m-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-center space-y-2.5">
        <div className="text-[12.5px] font-bold text-[var(--text-primary)]">No Ship Dynamics Subject Selected</div>
        <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
          Select a maneuvering, crash-stop, autopilot, or seakeeping subject from the left tree or pick one below to inspect 6-DOF results.
        </p>
        <div className="flex flex-wrap justify-center gap-1.5 text-[10.5px] font-semibold">
          {(["maneuvering_turning", "maneuvering_zigzag", "crash_stop", "autopilot", "seakeeping"] as const).map((sid) => (
            <button
              key={sid}
              type="button"
              onClick={() => onSelectSubject?.(sid)}
              className="px-2.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
            >
              {DYNAMICS_SUBJECT_META[sid]?.title}
            </button>
          ))}
        </div>
      </div>
    );
  }

  if (!fos || !fos.available || !fos.metadata || !fos.matrices_6dof || !fos.nomoto || !fos.imo_maneuvers) {
    return (
      <div
        onPointerDown={(e) => syncHelpEvent(e, "s2_fossen_maneuvering", "Fossen 6-DOF Equations & Python Simulator")}
        className="p-4 m-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[12px] text-[var(--text-muted)]"
      >
        {fos?.reason || "Load a hull in Stage 1 to evaluate maneuvering, crash-stop distance and seakeeping."}
      </div>
    );
  }

  const meta = fos.metadata;
  const nom = fos.nomoto;
  const imo = fos.imo_maneuvers;
  const tc35 = imo.turning_35;
  const zz = zzMode === "10" ? imo.zigzag_10_10 : imo.zigzag_20_20;
  const cs = imo.crash_stop;
  const ap = fos.autopilot;
  const sk = fos.seakeeping;
  const m6 = fos.matrices_6dof;
  const m4 = fos.matrices_4dof!;
  const m3 = fos.matrices_3dof!;
  const act = fos.actuators!;
  const nl = fos.nonlinear!;

  const scaleInfo = resolveEffectiveScaleInfo(state);
  const isShipEval = (fos.evaluated_scale_factor || 1) > 1.001;
  const evalScaleLabel = isShipEval || scaleInfo.isFullScaleShip
    ? `1:1 Full Ship (${meta.L_wl_m.toFixed(1)} m)`
    : (fos.scale_ratio || 1) > 1.001
    ? `Model 1:${fos.scale_ratio} (${meta.L_wl_m.toFixed(2)} m)`
    : `Active 1:1 (${meta.L_wl_m.toFixed(2)} m)`;
  const propKind = String(state.blade?.inputs?.kind || ap?.propulsor_kind || "fpp").toLowerCase();
  const isPropCpp = propKind === "cpp";
  const provInfo = resolveStageProvenance(state, "dynamics");
  const dynRev = provInfo.hash ? provInfo.hash.slice(0, 8) : "live";
  const csReplayClean = sanitizeCrashStopReplayForPropulsor(cs?.replay_3d, isPropCpp);
  const csDisplayLabel = cs ? resolveCrashStopDisplayLabel(cs, isPropCpp) : "Shaft Reversal";
  const scopedMeta =
    !showAllScope && activeSubject && activeSubject in DYNAMICS_SUBJECT_META ? DYNAMICS_SUBJECT_META[activeSubject] : null;

  const tabTopicMap: Record<typeof tab, [string, string]> = {
    summary: ["s2_fossen_maneuvering", "Stage 5 · Sea-Trial & Seakeeping Summary"],
    maneuvering: ["s2_crash_stop_4q", "Stage 5 · Turning, Zig-Zag & Crash-Stop"],
    seakeeping: ["s2_seakeeping_polar_360", "Stage 5 · 360° Seakeeping & SHOL Polar"],
    exports: ["s2_fossen_maneuvering", "Stage 5 · Digital-Twin Exports & 6-DOF Matrices"],
  };

  const isReplayMatch = (rep?: SeaTrialReplayPayload | null) => {
    if (!activeReplay || !rep) return false;
    return activeReplay.title === rep.title && (activeReplay.kind || "") === (rep.kind || "");
  };

  const launchOrToggleReplay = (rep?: SeaTrialReplayPayload) => {
    if (!rep) return;
    const safeRep =
      String(rep.kind || "").toLowerCase().includes("crash") || /crash/i.test(rep.title || "")
        ? sanitizeCrashStopReplayForPropulsor(rep, isPropCpp) || rep
        : rep;
    if (isReplayMatch(safeRep) && onStopSeaTrialReplay) {
      onStopSeaTrialReplay();
      onShowToast?.(`Exited 3D Replay: ${safeRep.title}`, "ok");
      return;
    }
    onStartSeaTrialReplay?.(safeRep);
    onShowToast?.(`Launched 6-DOF 3D Sea-Trial Replay: ${safeRep.title} (Rev ${dynRev})`, "ok");
  };

  const handleExportPython = async (format: "python" | "matlab" | "npz" | "json" | "yaml" | "bundle") => {
    setBusyExport(format);
    try {
      const res = await api.exportFossen({ format, open_after: format === "bundle" });
      if (!res.canceled && res.saved_path) {
        onShowToast?.(`Exported Fossen ${format.toUpperCase()} -> ${res.filename || res.saved_path}`, "ok");
      }
    } catch (err: any) {
      onShowToast?.(err?.message || "Fossen export failed", "warn");
    } finally {
      setBusyExport(null);
    }
  };

  const cTotal6 = m6.C_RB_at_U0.map((row, i) => row.map((v, j) => v + m6.C_A_at_U0[i][j]));
  const active6Matrix = mat6Choice === "C_total" ? cTotal6 : (m6[mat6Choice] as number[][]);
  const active6TitleMap: Record<typeof mat6Choice, [string, string]> = {
    M_total_maneuvering: ["M = M_RB + M_A(0) [Total 6×6 Inertia]", "Symmetric positive-definite (kg, kg·m, kg·m²)"],
    M_RB: ["M_RB [6×6 Rigid-Body Mass & Inertia]", `m = ${meta.mass_kg.toFixed(1)} kg`],
    M_A_zero_freq: ["M_A(ω → 0) [Maneuvering Added Mass]", "Zero-frequency added-mass tensor"],
    M_A_wave_freq: [`M_A(ω_e = ${meta.omega_enc_rad_s.toFixed(2)} rad/s)`, "Wave-encounter seakeeping added mass"],
    C_total: [`C(U₀) [Coriolis at U₀ = ${meta.U0_ms.toFixed(2)} m/s]`, "Skew-symmetric energy-conserving Coriolis"],
    D_L: ["D_L [6×6 Linear Viscous & Roll Damping]", "Separated from Munk Coriolis"],
    G: ["G [6×6 Hydrostatic Restoring Stiffness]", `GM_T = ${meta.GM_T_m.toFixed(2)} m`],
  };

  const rem = fos.remediation_summary;
  const turnOk = tc35.tactical_pass && tc35.advance_pass;
  const stopOk = cs?.track_reach_pass === true;
  const seaOk = sk != null && sk.operability_index_pct >= 65;
  const allSeaTrialsOk = !fos.provenance?.kg_assumed && imo.overall_pass && turnOk && stopOk && seaOk;

  return (
    <div
      data-help-id={tabTopicMap[tab][0]}
      data-help-label={tabTopicMap[tab][1]}
      onPointerDown={(e) => {
        const [tid, lbl] = tabTopicMap[tab];
        syncHelpEvent(e, tid, lbl);
      }}
      data-detail-mode={detailMode || "unified"}
      className="h-full flex flex-col overflow-hidden studio-pane"
    >
      {/* Clean Top Studio Header & 4 Focused Tabs */}
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11.5px] font-bold text-[var(--text-secondary)]">
            {scopedMeta ? `Dynamics · ${scopedMeta.title}` : "Sea Trials & Seakeeping"}
          </span>
          <ProvenanceBadge info={provInfo} compact />
          <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] font-mono text-[9.5px] text-[var(--text-muted)]">
            Rev {dynRev} · {provInfo.stale ? "Stale" : "Current"}
          </span>
          {workTab && (
            <span className="px-1.5 py-0.5 rounded bg-sky-500/10 border border-sky-500/25 text-[9.5px] font-semibold text-sky-700 dark:text-sky-300">
              {workTab}
            </span>
          )}
          <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[9.5px] font-mono text-[var(--text-secondary)]">
            {evalScaleLabel} · 6-DOF Screening
          </span>
          {scopedMeta && (
            <button
              type="button"
              onClick={() => {
                setShowAllScope(true);
                setTab("summary");
              }}
              className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[9.5px] font-semibold text-[var(--text-secondary)]"
            >
              Show all
            </button>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[11px] font-semibold">
            {(
              [
                { id: "summary", label: "Summary" },
                { id: "maneuvering", label: "Maneuvering" },
                { id: "seakeeping", label: "Seakeeping" },
                { id: "exports", label: "Exports" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => {
                  setTab(t.id);
                  const [tid, lbl] = tabTopicMap[t.id];
                  syncHelpPanel(tid, lbl);
                }}
                className={`px-2 py-0.5 rounded ${
                  tab === t.id
                    ? "bg-adriti-navy text-white dark:bg-sky-600"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
          {onOpenHelp && (
            <button
              type="button"
              onClick={() => onOpenHelp(tabTopicMap[tab][0], tabTopicMap[tab][1])}
              className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] text-[10px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              title="Open help guide for current dynamics tab"
            >
              Guide
            </button>
          )}
          <HelpIconButton topicId={tabTopicMap[tab][0]} label={tabTopicMap[tab][1]} />
        </div>
      </div>

      {/* Tab Body (One Clean View at a Time) */}
      <div ref={bodyRef} className="flex-1 overflow-y-auto p-3 space-y-3">
        {/* TAB 1: SUMMARY — 4 Plain-Language Sea-Trial Pass/Fail KPI Cards */}
        {tab === "summary" && (
          <div className="space-y-3" data-testid="dynamics-clean-summary">
            {fos.provenance?.kg_assumed && (
              <div role="status" className="rounded-md border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-[11px]">
                Dynamics preview uses an assumed KG of {fos.provenance.kg_m?.toFixed(3)} m.
                Set KG or a loading schedule in Hull to evaluate this vessel.
              </div>
            )}
            {sk?.solver_tier_status && sk.solver_tier_status !== "active" && (
              <div role="status" className="rounded-md border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-[11px]">
                Requested {sk.solver_tier_requested}. This calculation used {sk.solver_method_label}.
              </div>
            )}
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[12.5px] font-bold text-[var(--text-primary)]">
                    IMO Maneuvering &amp; Rough-Sea Check ({meta.U0_kn.toFixed(1)} kn)
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      allSeaTrialsOk
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {allSeaTrialsOk ? "SCREENING TARGETS MET" : "REVIEW"}
                  </span>
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)]">
                  {fos.regime_label} · {evalScaleLabel} · {act.n_propellers}×{act.D_m.toFixed(2)} m propulsor &amp; slipstream rudder · 6-DOF MMG &amp; 2.5D Strip Screening (Not Formal Sea-Trial Approval / CFD)
                </div>
              </div>
              {onNavigateStudio && (
                <button
                  type="button"
                  onClick={() => onNavigateStudio("reports")}
                  className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10.5px] flex items-center gap-1 shadow-xs shrink-0"
                >
                  <span>6 · Dossiers</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>

            {/* 4 Plain-Language Sea-Trial KPI Cards */}
            <div data-testid="dynamics-plain-kpi-grid" className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Turning Circle (35° Helm)
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      turnOk
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {turnOk ? "Within targets" : "CHECK"}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {tc35.tactical_diameter_over_L.toFixed(2)} × L
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  Advance {tc35.advance_over_L.toFixed(2)}L (≤4.5L) · Heel {tc35.steady_heel_deg.toFixed(1)}°
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Course-Keeping &amp; Zig-Zag
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      nom.course_stable && imo.zigzag_10_10.pass
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {nom.course_stable && imo.zigzag_10_10.pass ? "WITHIN TARGET" : nom.course_stable ? "STABLE ✓" : "CHECK"}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {imo.zigzag_10_10.overshoot_1_deg.toFixed(1)}° overshoot
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  10°/10° 1st OV · 20°/20° {imo.zigzag_20_20.overshoot_1_deg.toFixed(1)}°
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Emergency Crash-Stop
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      stopOk
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {stopOk ? "Within target" : "CHECK"}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {cs ? `${cs.track_reach_over_L.toFixed(2)} × L` : "—"}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  {cs ? `${cs.track_reach_m.toFixed(0)} m stop in ${cs.stop_time_s.toFixed(0)} s` : "4-quadrant reversal"}
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Rough-Sea &amp; Helo SHOL
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      seaOk
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {sk && (sk.shol_operable ?? sk.design_point.shol_operable ?? false) ? "SHOL WITHIN TARGET" : "CHECK"}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {sk ? `${sk.operability_index_pct.toFixed(1)}% operable` : `T_φ ${meta.T_roll_s.toFixed(1)} s`}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  {sk
                    ? `Hs ${sk.sea_state.Hs_m} m · Roll ${sk.design_point.roll_rms_deg.toFixed(1)}° RMS`
                    : `Pitch period ${meta.T_pitch_s.toFixed(1)} s`}
                </div>
              </div>
            </div>

            {/* Advisory / Auto-Remediation Summary Card */}
            {(rem || !allSeaTrialsOk) && (
              <div
                data-help-id="s5_auto_remediation"
                data-help-label="Stage 5 · Closed-Loop Maneuvering & Seakeeping Sizing"
                className={`rounded-xl border p-3 space-y-2 text-[11px] ${
                  allSeaTrialsOk ? "border-emerald-500/35 bg-emerald-500/8" : "border-amber-500/45 bg-amber-500/10"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-[11.5px] text-[var(--text-primary)] flex items-center gap-1.5">
                    {allSeaTrialsOk ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                    ) : (
                      <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0" />
                    )}
                    <span>
                      {allSeaTrialsOk
                        ? "Modeled maneuvering and operability targets met"
                        : "Tight Maneuvering / Seakeeping Margin — Auto-Sizing Available"}
                    </span>
                  </span>
                  {onAutoRemediate && !allSeaTrialsOk && (
                    <button
                      type="button"
                      disabled={remediating}
                      onClick={async () => {
                        setRemediating(true);
                        try {
                          await onAutoRemediate();
                        } finally {
                          setRemediating(false);
                        }
                      }}
                      className="px-2.5 py-1 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-[10.5px] flex items-center gap-1"
                    >
                      <Sparkles className="w-3 h-3" /> Auto-Size Now
                    </button>
                  )}
                </div>
                {rem?.actions_applied && rem.actions_applied.length > 0 && (
                  <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                    {rem.actions_applied.map((actStr, idx) => (
                      <span
                        key={idx}
                        className="px-2 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]"
                      >
                        ✓ {actStr}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 2: MANEUVERING — Single-Chart Switcher (35° Turn | Zig-Zag | Crash-Stop | Autopilot) */}
        {tab === "maneuvering" && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[11px] font-semibold">
              {(
                [
                  { id: "turn", label: "35° Turning" },
                  { id: "zigzag", label: "Zig-Zag" },
                  { id: "crash_stop", label: "Crash-Stop" },
                  { id: "autopilot", label: "Autopilot" },
                ] as const
              ).map((mv) => (
                <button
                  key={mv.id}
                  type="button"
                  onClick={() => setManeuverView(mv.id)}
                  className={`flex-1 py-1 px-2 rounded transition-colors whitespace-nowrap ${
                    maneuverView === mv.id
                      ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {mv.label}
                </button>
              ))}
            </div>

            {maneuverView === "turn" && (
              <div className="min-h-[370px]">
                <TurningCircleTrajectorySvg
                  tc={tc35}
                  onPlay3D={() => launchOrToggleReplay(tc35.replay_3d)}
                  isPlaying3D={isReplayMatch(tc35.replay_3d)}
                  scaleTag={evalScaleLabel}
                  revTag={dynRev}
                />
              </div>
            )}

            {maneuverView === "zigzag" && (
              <div className="space-y-2">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[10.5px] font-mono tabular-nums">
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 flex items-center justify-between gap-2">
                    <span className="font-sans font-bold text-[var(--text-primary)]">10°/10° 1st Overshoot</span>
                    <span className={imo.zigzag_10_10.pass ? "text-emerald-700 dark:text-emerald-300 font-bold" : "text-amber-700 dark:text-amber-300 font-bold"}>
                      {imo.zigzag_10_10.overshoot_1_deg.toFixed(1)}° ≤ {imo.zigzag_10_10.imo_ov1_limit_deg.toFixed(1)}° ({imo.zigzag_10_10.pass ? "PASS" : "CHECK"})
                    </span>
                  </div>
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 flex items-center justify-between gap-2">
                    <span className="font-sans font-bold text-[var(--text-primary)]">20°/20° 1st Overshoot</span>
                    <span className={imo.zigzag_20_20.pass ? "text-emerald-700 dark:text-emerald-300 font-bold" : "text-amber-700 dark:text-amber-300 font-bold"}>
                      {imo.zigzag_20_20.overshoot_1_deg.toFixed(1)}° ≤ {imo.zigzag_20_20.imo_ov1_limit_deg.toFixed(1)}° ({imo.zigzag_20_20.pass ? "PASS" : "CHECK"})
                    </span>
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded border border-[var(--border-subtle)] text-[10.5px] font-semibold">
                    {(["10", "20"] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setZzMode(m)}
                        className={`px-2 py-0.5 rounded ${
                          zzMode === m ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                        }`}
                      >
                        {m}°/{m}° (OV {m === "10" ? imo.zigzag_10_10.overshoot_1_deg.toFixed(1) : imo.zigzag_20_20.overshoot_1_deg.toFixed(1)}°)
                      </button>
                    ))}
                  </div>
                  {zz.replay_3d && onStartSeaTrialReplay && (
                    <button
                      type="button"
                      onClick={() => launchOrToggleReplay(zz.replay_3d)}
                      className={`px-2.5 py-1 rounded text-[10.5px] font-bold flex items-center gap-1 ${
                        isReplayMatch(zz.replay_3d) ? "bg-emerald-600 text-white" : "bg-sky-600 hover:bg-sky-500 text-white"
                      }`}
                    >
                      {isReplayMatch(zz.replay_3d) ? <Square className="w-2.5 h-2.5 fill-current" /> : <Play className="w-2.5 h-2.5 fill-current" />}
                      <span>{isReplayMatch(zz.replay_3d) ? "Stop 3D" : "3D Replay"}</span>
                    </button>
                  )}
                </div>
                <div className="h-[340px]">
                  <MultiCurveChart
                    title={`${zzMode}°/${zzMode}° Kempf Zig-Zag — Heading ψ(t), Rudder δ(t) & Roll φ(t)`}
                    xLabel="Time t [s]"
                    yLabel="Angle [deg]"
                    helpTopicId="s2_fossen_maneuvering"
                    xValues={zz.t_s}
                    referenceLines={[
                      {
                        axis: "y",
                        value: Number(zzMode) + zz.imo_ov1_limit_deg,
                        label: `IMO Limit +${(Number(zzMode) + zz.imo_ov1_limit_deg).toFixed(1)}°`,
                        color: "#ef4444",
                      },
                      {
                        axis: "y",
                        value: -(Number(zzMode) + zz.imo_ov1_limit_deg),
                        label: `IMO Limit -${(Number(zzMode) + zz.imo_ov1_limit_deg).toFixed(1)}°`,
                        color: "#ef4444",
                      },
                    ]}
                    series={[
                      { name: "Heading ψ [°]", values: zz.psi_deg, color: "#0284c7" },
                      { name: "Rudder δ [°]", values: zz.delta_deg, color: "#f59e0b", dashed: true },
                      { name: "Roll φ [°]", values: zz.phi_deg, color: "#10b981" },
                    ]}
                  />
                </div>
              </div>
            )}

            {maneuverView === "crash_stop" && cs && (
              <div className="space-y-3">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[10.5px] flex flex-wrap items-center justify-between gap-2">
                  <span>
                    <strong className="text-[var(--text-primary)]">Resolved Mode:</strong>{" "}
                    <span className="font-mono text-sky-700 dark:text-sky-300">{csDisplayLabel}</span>
                    {!isPropCpp && (
                      <span className="ml-1.5 text-[10px] text-[var(--text-muted)]">(FPP — CPP slew disabled)</span>
                    )}
                  </span>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    Method: 6-DOF MMG Trajectory Replay (not time-domain CFD) · Rev {dynRev} ({provInfo.stale ? "Stale" : "Fresh"})
                  </span>
                </div>
                <div className="h-[340px]">
                  <CrashStopTrackSvg
                    cs={{ ...cs, replay_3d: csReplayClean }}
                    onPlay3D={() => launchOrToggleReplay(csReplayClean)}
                    isPlaying3D={isReplayMatch(csReplayClean)}
                  />
                </div>
                <div className="h-[280px]">
                  <MultiCurveChart
                    title={isPropCpp ? "Full-Astern Braking — Speed u/U₀ & Shaft / CPP Reversal" : "Full-Astern Braking — Speed u/U₀ & Shaft Reversal (FPP)"}
                    xLabel="Time t [s]"
                    yLabel="Normalized Ratio [-]"
                    helpTopicId="s2_crash_stop_4q"
                    xValues={cs.t_s}
                    series={[
                      { name: "Ship Speed u / U₀", values: cs.u_over_U0, color: "#0284c7" },
                      { name: "Shaft Speed n / n₀", values: cs.n_over_n0, color: "#f59e0b" },
                    ]}
                  />
                </div>
              </div>
            )}

            {maneuverView === "autopilot" && ap && (
              <div className="space-y-3">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[10.5px] flex flex-wrap items-center justify-between gap-2">
                  <span>
                    <strong className="text-[var(--text-primary)]">Mission:</strong>{" "}
                    <span className="font-mono text-sky-700 dark:text-sky-300">{ap.mission_label || ap.mission_id}</span>
                    {ap.propulsor_kind && (
                      <span className="ml-1.5 text-[10px] text-[var(--text-muted)]">({String(ap.propulsor_kind).toUpperCase()})</span>
                    )}
                  </span>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    Method: 6-DOF MMG Trajectory Replay (not time-domain CFD) · Rev {dynRev} ({provInfo.stale ? "Stale" : "Fresh"})
                  </span>
                </div>
                <div className="h-[340px]">
                  <AutopilotMissionTrackSvg
                    ap={ap}
                    onPlay3D={() => launchOrToggleReplay(ap.replay_3d)}
                    isPlaying3D={isReplayMatch(ap.replay_3d)}
                  />
                </div>
                <div className="h-[280px]">
                  <MultiCurveChart
                    title="Waypoint Tracking — Heading ψ vs. Command ψ_d & Rudder δ"
                    xLabel="Time t [s]"
                    yLabel="Angle [deg]"
                    xValues={ap.t_s}
                    series={[
                      { name: "Heading ψ [°]", values: ap.psi_deg, color: "#0284c7" },
                      { name: "Command ψ_d [°]", values: ap.psi_cmd_deg, color: "#10b981", dashed: true },
                      { name: "Rudder δ [°]", values: ap.delta_deg, color: "#f59e0b" },
                    ]}
                  />
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 3: SEAKEEPING — 360° Polar / SHOL & Motion RAOs Switcher */}
        {tab === "seakeeping" && sk && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex items-center gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[11px] font-semibold">
                <button
                  type="button"
                  onClick={() => setSeakeepView("polar")}
                  className={`px-2.5 py-1 rounded ${
                    seakeepView === "polar" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                  }`}
                >
                  360° Operability Polar
                </button>
                <button
                  type="button"
                  onClick={() => setSeakeepView("raos")}
                  className={`px-2.5 py-1 rounded ${
                    seakeepView === "raos" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                  }`}
                >
                  6-DOF Motion RAOs
                </button>
              </div>

              {seakeepView === "polar" && (
                <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10px] font-bold">
                  <button
                    type="button"
                    onClick={async () => {
                      setPolarEnvelopeMode("hull_stanag");
                      onStateChange(await api.runFossenSeakeeping({ polar_mode: "hull_stanag", shol_enabled: true }));
                    }}
                    className={`px-2 py-0.5 rounded ${
                      polarEnvelopeMode === "hull_stanag" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                    }`}
                  >
                    Hull STANAG
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      setPolarEnvelopeMode("shol_flight_deck");
                      onStateChange(await api.runFossenSeakeeping({ polar_mode: "shol_flight_deck", shol_enabled: true }));
                    }}
                    className={`px-2 py-0.5 rounded ${
                      polarEnvelopeMode === "shol_flight_deck" ? "bg-emerald-600 text-white" : "text-[var(--text-secondary)]"
                    }`}
                  >
                    Helo SHOL
                  </button>
                </div>
              )}
            </div>

            {seakeepView === "polar" ? (
              <>
                <div className="min-h-[395px]">
                  <SeakeepingPolar360Svg
                    sk={sk}
                    polarMode={polarMode}
                    envelopeKind={polarEnvelopeMode}
                    onChangePolarMode={setPolarMode}
                    revTag={dynRev}
                  />
                </div>
                <div className="grid grid-cols-2 gap-2 text-[10.5px] font-mono tabular-nums">
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5">
                    <div className="font-sans text-[9.5px] uppercase font-bold text-[var(--text-muted)]">Keel Slams &amp; Wetness</div>
                    <div className="font-bold text-[var(--text-primary)]">
                      {Number(sk.slams_per_hour ?? sk.design_point.slams_per_hour ?? 0).toFixed(1)}/h slams ·{" "}
                      {Number(sk.wetnesses_per_hour ?? sk.design_point.wetnesses_per_hour ?? 0).toFixed(1)}/h wet
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5">
                    <div className="font-sans text-[9.5px] uppercase font-bold text-[var(--text-muted)]">Flight-Deck SHOL &amp; MII</div>
                    <div className="font-bold text-emerald-700 dark:text-emerald-300">
                      {(sk.shol_operable ?? sk.design_point.shol_operable ?? false) ? "OPERABLE ✓" : "LIMIT"} · MII{" "}
                      {Number(sk.mii_per_min ?? sk.design_point.mii_per_min ?? 0).toFixed(2)}/m
                    </div>
                  </div>
                </div>
                <div className="px-2.5 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[10px] text-[var(--text-secondary)] space-y-0.5">
                  <div>
                    <strong>Screening Scope &amp; VOF Independence:</strong> {sk.criteria_label || sk.criteria_id} · {sk.solver_method_label || "2.5D Strip-Theory"} (screening only, not formal SHOL/class qualification). Wave state Hs/Tp/β here is independent of Stage 2 VOF waves.
                  </div>
                  <div>
                    <strong>Fin Stabilizer Caveat:</strong> active fins are idealized damping, not resolved 3D fin CFD geometry (B_44 roll-damping factor applied in strip-theory RAOs).
                  </div>
                </div>
              </>
            ) : (
              <div className="h-[370px]">
                <MultiCurveChart
                  title={`6-DOF Motion RAOs at β = ${sk.sea_state.active_heading_deg.toFixed(0)}° vs. λ / L`}
                  xLabel="Wavelength Ratio λ / L [-]"
                  yLabel="RAO Magnitude [per m wave]"
                  helpTopicId="s2_seakeeping_polar_360"
                  xValues={sk.rao_curves.lam_over_L}
                  referenceLines={[{ axis: "x", value: 1.0, label: "λ/L = 1.0", color: "#f59e0b" }]}
                  series={[
                    { name: "Heave [m/m]", values: sk.rao_curves.heave_m_per_m, color: "#0284c7" },
                    { name: "Pitch [deg/m]", values: sk.rao_curves.pitch_deg_per_m, color: "#f59e0b" },
                    { name: "Roll [deg/m]", values: sk.rao_curves.roll_deg_per_m, color: "#10b981" },
                    { name: "Bow Accel [g/m]", values: sk.rao_curves.bow_acc_g_per_m, color: "#ef4444", dashed: true },
                  ]}
                />
              </div>
            )}
          </div>
        )}

        {/* TAB 4: EXPORTS & 6-DOF MATRICES */}
        {tab === "exports" && (
          <div className="space-y-3">
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2.5 shadow-xs">
              <div>
                <div className="text-[12px] font-bold text-[var(--text-primary)]">
                  6-DOF Digital-Twin Simulator Package
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)]">
                  Export ready-to-run maneuvering &amp; seakeeping simulators for autopilot HIL and bridge trainers.
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("python")}
                  className="py-1.5 px-2.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white font-bold flex items-center justify-center gap-1.5"
                >
                  <Code2 className="w-3.5 h-3.5" /> Python 6-DOF (.py)
                </button>
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("matlab")}
                  className="py-1.5 px-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold flex items-center justify-center gap-1.5"
                >
                  <FileCode2 className="w-3.5 h-3.5 text-indigo-500" /> MATLAB MSS (.m)
                </button>
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("bundle")}
                  className="py-1.5 px-2.5 rounded-md border border-emerald-500/40 bg-emerald-500/12 hover:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 font-bold flex items-center justify-center gap-1.5"
                >
                  <FolderPlus className="w-3.5 h-3.5" /> Full Bundle Folder
                </button>
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("json")}
                  className="py-1.5 px-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold flex items-center justify-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5 text-amber-500" /> JSON Matrices
                </button>
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("npz")}
                  className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold flex items-center justify-center gap-1"
                >
                  <Database className="w-3 h-3 text-emerald-500" /> NumPy (.npz)
                </button>
                <button
                  type="button"
                  disabled={busyExport !== null}
                  onClick={() => handleExportPython("yaml")}
                  className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] font-semibold flex items-center justify-center gap-1"
                >
                  <Download className="w-3 h-3 text-sky-500" /> YAML Config
                </button>
              </div>
            </div>

            {/* Collapsible 6×6 Hydrodynamic Matrices & SNAME Derivatives */}
            <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs" open>
              <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                <span>6×6 Hydrodynamic Matrices &amp; SNAME Derivatives</span>
                <StatusBadge tone="good" text="SPD & Passive (M>0, D≥0) ▾" />
              </summary>
              <div className="p-3 pt-2 border-t border-[var(--border-subtle)]/70 space-y-2.5">
                <div className="rounded-md border border-sky-500/30 bg-sky-500/8 px-2.5 py-2 text-[10px] text-[var(--text-secondary)] space-y-1">
                  <div>
                    <strong className="text-[var(--text-primary)]">Conventions (SNAME 1950 / Fossen NED):</strong> Body frame at CO/midships: <span className="font-mono">+x</span> forward, <span className="font-mono">+y</span> starboard, <span className="font-mono">+z</span> down; <span className="font-mono">φ</span> roll (+stbd down), <span className="font-mono">θ</span> pitch (+bow up), <span className="font-mono">ψ</span> yaw (+stbd).
                  </div>
                  <div>
                    <strong className="text-[var(--text-primary)]">Prime (&apos;) Normalization &amp; SPD &amp; Passive Scope:</strong> Forces normalized by <span className="font-mono">½ρL²U₀²</span>, moments by <span className="font-mono">½ρL³U₀²</span>, inertia/added-mass by <span className="font-mono">½ρL³</span>/<span className="font-mono">½ρL⁵</span>. <strong>SPD &amp; Passive</strong> verifies Symmetric Positive-Definite total inertia (<span className="font-mono">M = Mᵀ &gt; 0</span>) and passive dissipative linear damping (<span className="font-mono">D_L + D_Lᵀ ≥ 0</span>) for guaranteed time-domain ODE stability.
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[10.5px] font-semibold">
                  {(
                    [
                      { id: "prime", label: "SNAME Prime (')" },
                      { id: "6dof", label: "6×6 Matrices" },
                      { id: "reduced", label: "4×4 & 3×3" },
                      { id: "actuators", label: "Actuators" },
                    ] as const
                  ).map((tb) => (
                    <button
                      key={tb.id}
                      type="button"
                      onClick={() => setMatrixTab(tb.id)}
                      className={`px-2 py-0.5 rounded ${
                        matrixTab === tb.id ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-muted)]"
                      }`}
                    >
                      {tb.label}
                    </button>
                  ))}
                </div>

                {matrixTab === "prime" && (
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] overflow-x-auto max-h-[460px] overflow-y-auto">
                    <table className="w-full text-[11.5px] tabular-nums border-collapse">
                      <thead>
                        <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-panel)]">
                          <th className="py-2 px-2.5 text-left">Symbol</th>
                          <th className="py-2 px-2.5 text-left">Term / Axis</th>
                          <th className="py-2 px-2.5 text-right">Prime (&apos;) [-]</th>
                          <th className="py-2 px-2.5 text-right">SI Value &amp; Unit</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(fos.sname_prime || []).map((row) => (
                          <tr key={row.symbol} className="border-b border-[var(--border-subtle)]/50 hover:bg-[var(--bg-hover)]/40">
                            <td className="py-1.5 px-2.5 font-mono font-bold text-sky-700 dark:text-sky-300">{row.symbol}</td>
                            <td className="py-1.5 px-2.5">{row.dof}</td>
                            <td className="py-1.5 px-2.5 text-right font-mono tabular-nums">{row.value.toFixed(5)}</td>
                            <td className="py-1.5 px-2.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                              {fmtMatVal(row.dim_value)} {row.unit}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {matrixTab === "6dof" && (
                  <div className="space-y-2">
                    <div className="flex flex-wrap gap-1">
                      {(
                        [
                          ["M_total_maneuvering", "M_RB+M_A"],
                          ["M_RB", "M_RB"],
                          ["M_A_zero_freq", "M_A(0)"],
                          ["M_A_wave_freq", "M_A(ω_e)"],
                          ["C_total", "C(U₀)"],
                          ["D_L", "D_L"],
                          ["G", "G"],
                        ] as const
                      ).map(([key, lbl]) => (
                        <button
                          key={key}
                          type="button"
                          onClick={() => setMat6Choice(key)}
                          className={`px-1.5 py-0.5 rounded border text-[10px] font-mono font-semibold ${
                            mat6Choice === key
                              ? "border-sky-500 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                              : "border-[var(--border-subtle)] bg-[var(--bg-card)] text-[var(--text-muted)]"
                          }`}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                    <MatrixTableCard
                      title={active6TitleMap[mat6Choice][0]}
                      subtitle={active6TitleMap[mat6Choice][1]}
                      labels={m6.dof_labels}
                      matrix={active6Matrix}
                    />
                  </div>
                )}

                {matrixTab === "reduced" && (
                  <div className="space-y-2">
                    <MatrixTableCard
                      title="3-DOF Horizontal Inertia (M_RB + M_A)"
                      subtitle="Surge, Sway, Yaw"
                      labels={m3.dof_labels}
                      matrix={m3.M_RB.map((r, i) => r.map((v, j) => v + m3.M_A[i][j]))}
                    />
                    <MatrixTableCard
                      title="4-DOF Roll-Coupled Damping D_L"
                      subtitle="Surge, Sway, Roll, Yaw"
                      labels={m4.dof_labels}
                      matrix={m4.D_L}
                    />
                  </div>
                )}

                {matrixTab === "actuators" && (
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 space-y-1 text-[10.5px] font-mono">
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)] font-sans">Propulsor</span>
                      <span>
                        {act.n_propellers} × {act.D_m.toFixed(2)} m @ {act.n0_rpm.toFixed(1)} RPM
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)] font-sans">Rudder Area &amp; Rate</span>
                      <span>
                        {act.A_rudder_m2.toFixed(2)} m² · ±{act.delta_max_deg}° ({act.delta_rate_max_deg_s.toFixed(1)}°/s)
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)] font-sans">Cross-Flow Drag</span>
                      <span>
                        Y&apos;_|v|v={nl.Y_vv_prime.toFixed(4)} · N&apos;_|r|r={nl.N_rr_prime.toFixed(5)}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </details>
          </div>
        )}
      </div>
    </div>
  );
};
