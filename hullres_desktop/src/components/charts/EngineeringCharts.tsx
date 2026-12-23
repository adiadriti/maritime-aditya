import React, { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, RotateCcw, X } from "lucide-react";
import { CampbellData, CavityPolarData, FoilSection2DPayload, ParetoCandidate, RadialNurbsData, ScorecardTile, URNData } from "../../types";

const CURVE_DASHES: Array<string | undefined> = [undefined, "6 3", "2 2", "8 3 2 3", "10 3", "4 2 1 2"];
type MarkerShape = "circle" | "square" | "triangle" | "diamond";
const CURVE_SHAPES: MarkerShape[] = ["circle", "square", "triangle", "diamond"];

const renderMarkerNode = (shape: MarkerShape, cx: number, cy: number, r: number, fill: string, key: string) => {
  if (shape === "square") {
    return <rect key={key} x={cx - r} y={cy - r} width={r * 2} height={r * 2} fill={fill} stroke="#ffffff" strokeWidth={1.1} />;
  }
  if (shape === "triangle") {
    return (
      <polygon
        key={key}
        points={`${cx},${cy - r - 1} ${cx + r + 0.8},${cy + r} ${cx - r - 0.8},${cy + r}`}
        fill={fill}
        stroke="#ffffff"
        strokeWidth={1.1}
      />
    );
  }
  if (shape === "diamond") {
    return (
      <polygon
        key={key}
        points={`${cx},${cy - r - 1} ${cx + r + 1},${cy} ${cx},${cy + r + 1} ${cx - r - 1},${cy}`}
        fill={fill}
        stroke="#ffffff"
        strokeWidth={1.1}
      />
    );
  }
  return <circle key={key} cx={cx} cy={cy} r={r} fill={fill} stroke="#ffffff" strokeWidth={1.1} />;
};

const LegendGlyph: React.FC<{ color: string; dash?: string; shape?: MarkerShape }> = ({ color, dash, shape = "circle" }) => (
  <svg width="20" height="10" viewBox="0 0 20 10" className="inline-block shrink-0" aria-hidden="true">
    <line x1="1" y1="5" x2="19" y2="5" stroke={color} strokeWidth="2" strokeDasharray={dash} />
    {shape === "square" && <rect x="7.5" y="2.5" width="5" height="5" fill={color} />}
    {shape === "triangle" && <polygon points="10,1.5 13,8 7,8" fill={color} />}
    {shape === "diamond" && <polygon points="10,1.5 13.5,5 10,8.5 6.5,5" fill={color} />}
    {shape === "circle" && <circle cx="10" cy="5" r="2.7" fill={color} />}
  </svg>
);

const ChartExpandButton: React.FC<{
  expanded: boolean;
  onToggle: () => void;
  title: string;
}> = ({ expanded, onToggle, title }) => (
  <button
    type="button"
    onClick={onToggle}
    aria-label={expanded ? `Close expanded view of ${title}` : `Expand ${title}`}
    title={expanded ? "Close full-size chart" : "Open full-size chart"}
    className="p-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] shrink-0"
  >
    {expanded ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
  </button>
);

const ChartLightboxModal: React.FC<{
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
      className="fixed inset-0 z-[85] bg-slate-950/70 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-5xl h-[82vh] max-h-[760px] rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 shadow-2xl flex flex-col">
        {children}
      </div>
    </div>
  );
};

// ============================================================================
// 1. Clickable Multi-Objective Pareto Scatter Explorer (Live 3D Morph on Click)
// ============================================================================
export const ClickableParetoChart: React.FC<{
  candidates: ParetoCandidate[];
  pulseLimit: number;
  activeCandidateId: string;
  onSelectCandidate: (c: ParetoCandidate) => void;
  onRestoreWinner: () => void;
  metaCaption?: string;
}> = ({ candidates, pulseLimit, activeCandidateId, onSelectCandidate, onRestoreWinner, metaCaption }) => {
  const [yKey, setYKey] = useState<"dp_1BPF_kPa" | "back_cavitation_pct" | "eta_0">("dp_1BPF_kPa");
  const [hoverCand, setHoverCand] = useState<ParetoCandidate | null>(null);
  const [expanded, setExpanded] = useState(false);

  const yLabel =
    yKey === "dp_1BPF_kPa"
      ? "1×BPF Hull Pulse [kPa]"
      : yKey === "back_cavitation_pct"
      ? "Back Sheet Cavitation [%]"
      : "Open-Water Efficiency η_0 [-]";

  const maxRawKw = useMemo(
    () => (candidates.length ? Math.max(...candidates.map((c) => Number(c.P_D_kW ?? 0))) : 0),
    [candidates]
  );
  const useWatts = maxRawKw > 0 && maxRawKw < 1.0;
  const xScale = useWatts ? 1000.0 : 1.0;

  const { xMin, xMax, yMin, yMax, paretoLine } = useMemo(() => {
    if (!candidates.length) {
      return { xMin: 0, xMax: 100, yMin: 0, yMax: 5, paretoLine: [] as ParetoCandidate[] };
    }
    const xs = candidates.map((c) => Number(c.P_D_kW ?? 0) * xScale);
    const ys = candidates.map((c) => Number(c[yKey] ?? 0));
    if (yKey === "dp_1BPF_kPa") ys.push(pulseLimit);
    if (yKey === "back_cavitation_pct") ys.push(5.0);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = Math.max(maxX - minX, Math.abs(maxX) * 0.1, useWatts ? 1.0 : 0.08);
    const padX = spanX * 0.14;
    const padY = Math.max((maxY - minY) * 0.12, 0.05);

    const pFront = candidates
      .filter((c) => c.is_pareto || c.is_winner)
      .slice()
      .sort((a, b) => a.P_D_kW - b.P_D_kW);

    return {
      xMin: Math.max(0, minX - padX),
      xMax: maxX + padX,
      yMin: Math.max(0, minY - padY),
      yMax: maxY + padY,
      paretoLine: pFront,
    };
  }, [candidates, yKey, pulseLimit, xScale, useWatts]);

  const W = 540,
    H = 285,
    PL = 60,
    PR = 20,
    PT = 18,
    PB = 40;
  const mapX = (vKw: number) => PL + ((vKw * xScale - xMin) / Math.max(xMax - xMin, 1e-9)) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * (H - PT - PB);

  const inspected = hoverCand || candidates.find((c) => c.id === activeCandidateId) || candidates[candidates.length - 1];
  const xSpanDisp = xMax - xMin;
  const xDecimals = xSpanDisp < 2 ? 2 : xSpanDisp < 25 ? 1 : 0;

  const renderParetoCard = (isFull: boolean) => (
    <div
      data-help-id="s3_analytics_plots"
      data-help-label="Clickable Pareto Frontier"
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
        <div className="text-[12.5px] font-bold text-[var(--text-primary)] truncate">
          Clickable Pareto Frontier <span className="text-[10.5px] font-normal text-[var(--text-muted)]">(Click marker → 3D blade)</span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className={`${isFull ? "inline-flex" : "hidden lg:inline-flex"} items-center gap-2 text-[10px] font-mono text-[var(--text-muted)] mr-1`}>
            <span className="inline-flex items-center gap-1">
              <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><circle cx="0" cy="0" r="4" fill="#10b981" /></svg>
              Winner
            </span>
            <span className="inline-flex items-center gap-1">
              <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><polygon points="0,-4.5 4.5,0 0,4.5 -4.5,0" fill="#0284c7" /></svg>
              Pareto
            </span>
            <span className="inline-flex items-center gap-1">
              <svg width="10" height="10" viewBox="-5 -5 10 10" aria-hidden="true"><polygon points="0,-4.2 4.2,3.6 -4.2,3.6" fill="#d97706" /></svg>
              Feasible
            </span>
          </span>
          <select
            aria-label="Pareto Y-axis metric"
            value={yKey}
            onChange={(e) => setYKey(e.target.value as any)}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="dp_1BPF_kPa">1×BPF Pulse [kPa]</option>
            <option value="back_cavitation_pct">Cavitation Area [%]</option>
            <option value="eta_0">Efficiency η_0 [-]</option>
          </select>
          {activeCandidateId !== "CERTIFIED_WINNER" && activeCandidateId !== "DESIGN_SELECTED" && !inspected?.is_winner && (
            <button
              type="button"
              onClick={onRestoreWinner}
              className="flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500 text-slate-950 text-[10.5px] font-bold"
            >
              <RotateCcw className="w-3 h-3" /> Winner
            </button>
          )}
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title="Clickable Pareto Frontier" />
        </div>
      </div>

      {inspected && (
        <div className="text-[11px] font-mono tabular-nums px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] mb-1.5 truncate">
          <span className="font-bold text-[var(--accent-primary)]">{inspected.id}</span> · Z={inspected.Z} · P/D={inspected.P_D_07R.toFixed(3)} · AE/A0={inspected.AE_A0.toFixed(3)} · P_D={useWatts ? `${(inspected.P_D_kW * 1000).toFixed(1)} W` : `${inspected.P_D_kW.toFixed(1)} kW`} · Pulse={inspected.dp_1BPF_kPa.toFixed(2)} kPa
        </div>
      )}

      <div className="flex-1 min-h-[225px] w-full flex flex-col">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-full min-h-[205px] overflow-visible" style={{ minHeight: 205 }}>
          {/* Grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const yv = yMin + f * (yMax - yMin);
            const py = mapY(yv);
            return (
              <g key={`gy-${f}`}>
                <line x1={PL} y1={py} x2={W - PR} y2={py} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={py + 4} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {yv.toFixed(yKey === "eta_0" ? 3 : 2)}
                </text>
              </g>
            );
          })}
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const xv = xMin + f * (xMax - xMin);
            const px = PL + f * (W - PL - PR);
            return (
              <g key={`gx-${f}`}>
                <line x1={px} y1={PT} x2={px} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={px} y={H - PB + 15} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {xv.toFixed(xDecimals)}
                </text>
              </g>
            );
          })}

          {/* Axes */}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" strokeWidth={1} />
          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-800 dark:fill-slate-100 text-[11px] font-semibold">
            {useWatts ? "Delivered Shaft Power P_D [W]" : "Delivered Shaft Power P_D [kW]"}
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-800 dark:fill-slate-100 text-[11px] font-semibold"
          >
            {yLabel}
          </text>

          {/* ISO Pressure Pulse / Burrill Cavitation Limit Line */}
          {yKey === "dp_1BPF_kPa" && pulseLimit >= yMin && pulseLimit <= yMax && (
            <g>
              <line
                x1={PL}
                y1={mapY(pulseLimit)}
                x2={W - PR}
                y2={mapY(pulseLimit)}
                stroke="#ef4444"
                strokeDasharray="6 3"
                strokeWidth={1.6}
              />
              <text x={W - PR - 4} y={mapY(pulseLimit) - 5} textAnchor="end" className="fill-red-600 dark:fill-red-400 text-[10px] font-bold">
                ISO Limit {pulseLimit.toFixed(2)} kPa
              </text>
            </g>
          )}
          {yKey === "back_cavitation_pct" && 5.0 >= yMin && 5.0 <= yMax && (
            <g>
              <line
                x1={PL}
                y1={mapY(5.0)}
                x2={W - PR}
                y2={mapY(5.0)}
                stroke="#f59e0b"
                strokeDasharray="6 3"
                strokeWidth={1.6}
              />
              <text x={W - PR - 4} y={mapY(5.0) - 5} textAnchor="end" className="fill-amber-700 dark:fill-amber-400 text-[10px] font-bold">
                Burrill Merchant Limit 5.0%
              </text>
            </g>
          )}

          {/* Pareto Frontier Polyline */}
          {paretoLine.length >= 2 && (
            <polyline
              fill="none"
              stroke="#0284c7"
              strokeWidth={2.0}
              strokeDasharray="5 3"
              points={paretoLine.map((c) => `${mapX(c.P_D_kW)},${mapY(Number(c[yKey]))}`).join(" ")}
            />
          )}

          {/* Candidate Markers (Non-color-only: distinct shapes + colors) */}
          {candidates.map((c) => {
            const cx = mapX(c.P_D_kW);
            const cy = mapY(Number(c[yKey]));
            const isSel = c.id === activeCandidateId;
            const isWin = Boolean(c.is_winner);
            const fill = isWin
              ? "#10b981"
              : c.is_pareto
              ? "#0284c7"
              : c.feasible === false
              ? "#94a3b8"
              : "#d97706";
            const shape: MarkerShape = isWin ? "circle" : c.is_pareto ? "diamond" : c.feasible === false ? "square" : "triangle";
            return (
              <g
                key={c.id}
                className="cursor-pointer"
                onMouseEnter={() => setHoverCand(c)}
                onMouseLeave={() => setHoverCand(null)}
                onClick={() => onSelectCandidate(c)}
              >
                {isSel && <circle cx={cx} cy={cy} r={10} fill="none" stroke="#f59e0b" strokeWidth={2.4} />}
                {renderMarkerNode(shape, cx, cy, isWin ? 6.4 : c.is_pareto ? 4.8 : 4.2, fill, `pt-${c.id}`)}
              </g>
            );
          })}
        </svg>
      </div>
      <div className="text-[10px] font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2 tabular-nums">
        <span>{metaCaption || `X: ${useWatts ? "P_D [W]" : "P_D [kW]"} · Y: ${yLabel} · ${candidates.length} candidates`}</span>
        <span>Dashed line = Pareto front</span>
      </div>
    </div>
  );

  return (
    <>
      {renderParetoCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title="Clickable Pareto Frontier">
        {renderParetoCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 2. 360-Deg Azimuthal Sheet-Cavity Polar Contour Plot + Projected Blade Loops
// ============================================================================
export const CavityPolarChart: React.FC<{
  backData?: CavityPolarData;
  faceData?: CavityPolarData;
  metaCaption?: string;
}> = ({ backData, faceData, metaCaption }) => {
  const [side, setSide] = useState<"back" | "face">("back");
  const [hoverTxt, setHoverTxt] = useState<string>("0° = 12 o'clock TDC Wake Peak · Hover disk to inspect δ_cav");
  const [expanded, setExpanded] = useState(false);
  const data = side === "face" ? faceData : backData;

  const { cells, vMax } = useMemo(() => {
    if (!data || !data.theta_deg?.length || !data.r_over_R?.length) {
      return { cells: [] as Array<{ d: string; color: string; th: number; r: number; val: number }>, vMax: 1.0 };
    }
    const ths = data.theta_deg;
    const xrs = data.r_over_R;
    const grid = data.delta_mm;
    const peak = Math.max(data.peak_delta_mm || 0, 0.5);
    const out: Array<{ d: string; color: string; th: number; r: number; val: number }> = [];
    const nt = ths.length;
    const nr = xrs.length;
    const dTh = (2 * Math.PI) / nt;

    for (let it = 0; it < nt; it++) {
      const th0 = (ths[it] * Math.PI) / 180 - 0.5 * dTh;
      const th1 = th0 + dTh + 0.008;
      for (let ir = 0; ir < nr; ir++) {
        const val = grid[it]?.[ir] ?? 0;
        if (val <= 0.015) continue;
        const r0 = ir === 0 ? data.hub_ratio : 0.5 * (xrs[ir - 1] + xrs[ir]);
        const r1 = ir === nr - 1 ? 1.0 : 0.5 * (xrs[ir] + xrs[ir + 1]);
        // Disk coordinates: x = r sin(th), y_svg = -r cos(th) so 0 deg is 12 o'clock top
        const x00 = 100 * r0 * Math.sin(th0),
          y00 = -100 * r0 * Math.cos(th0);
        const x01 = 100 * r1 * Math.sin(th0),
          y01 = -100 * r1 * Math.cos(th0);
        const x11 = 100 * r1 * Math.sin(th1),
          y11 = -100 * r1 * Math.cos(th1);
        const x10 = 100 * r0 * Math.sin(th1),
          y10 = -100 * r0 * Math.cos(th1);

        const u = Math.min(1, val / peak);
        const hue = Math.round(195 - 185 * u);
        const light = Math.round(82 - 34 * u);
        out.push({
          d: `M ${x00.toFixed(2)} ${y00.toFixed(2)} L ${x01.toFixed(2)} ${y01.toFixed(2)} L ${x11.toFixed(2)} ${y11.toFixed(2)} L ${x10.toFixed(2)} ${y10.toFixed(2)} Z`,
          color: `hsl(${hue}, 88%, ${light}%)`,
          th: ths[it],
          r: xrs[ir],
          val,
        });
      }
    }
    return { cells: out, vMax: peak };
  }, [data]);

  if (!data) return null;

  const renderCavityCard = (isFull: boolean) => (
    <div
      data-help-id="s3_analytics_plots"
      data-help-label="360° Azimuthal Sheet-Cavity Map"
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex items-center justify-between gap-2 mb-1">
        <div className="text-[12px] font-bold text-[var(--text-primary)] truncate">
          360° Azimuthal Sheet-Cavity Map δ_cav(r, θ) [mm]
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <select
            aria-label="Blade cavity side"
            value={side}
            onChange={(e) => setSide(e.target.value as any)}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="back">Suction Side (Back)</option>
            <option value="face">Pressure Side (Face)</option>
          </select>
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title="360° Sheet-Cavity Map" />
        </div>
      </div>

      <div className="text-[10.5px] font-mono px-2 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] mb-1 flex justify-between">
        <span className="truncate">{hoverTxt}</span>
        <span className="font-bold shrink-0 ml-2">Peak {data.peak_delta_mm.toFixed(2)} mm · ERI {data.eri.toFixed(3)}</span>
      </div>

      <div className="flex-1 min-h-[220px] flex items-center justify-center">
        <svg viewBox="-142 -128 284 256" className={`w-full h-full ${isFull ? "max-h-[560px]" : "max-h-[275px]"}`}>
          {/* Outer Annulus Background */}
          <circle cx={0} cy={0} r={100} className="fill-slate-50 dark:fill-slate-900 stroke-slate-500" strokeWidth={1.3} />

          {/* Vapor Thickness Polar Patches */}
          {cells.map((c, idx) => (
            <path
              key={idx}
              d={c.d}
              fill={c.color}
              onMouseEnter={() =>
                setHoverTxt(`θ = ${c.th.toFixed(0)}° · r/R = ${c.r.toFixed(2)} · δ_cav = ${c.val.toFixed(2)} mm`)
              }
            />
          ))}

          {/* Concentric Radii & Spokes */}
          {[0.5, 0.7, 0.9].map((r) => (
            <circle
              key={r}
              cx={0}
              cy={0}
              r={100 * r}
              fill="none"
              stroke="#94a3b8"
              strokeDasharray="3 3"
              strokeWidth={0.8}
            />
          ))}
          {[0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330].map((deg) => {
            const rad = (deg * Math.PI) / 180;
            return (
              <line
                key={deg}
                x1={100 * data.hub_ratio * Math.sin(rad)}
                y1={-100 * data.hub_ratio * Math.cos(rad)}
                x2={100 * Math.sin(rad)}
                y2={-100 * Math.cos(rad)}
                stroke="#94a3b8"
                strokeOpacity={0.45}
                strokeWidth={0.7}
              />
            );
          })}

          {/* Hub Bossing */}
          <circle
            cx={0}
            cy={0}
            r={100 * data.hub_ratio}
            className="fill-slate-200 dark:fill-slate-700 stroke-slate-600"
            strokeWidth={1.2}
          />

          {/* Projected Z-Blade Outlines (High-contrast in both Light & Dark themes) */}
          {(data.blade_outlines || []).map((bl) => (
            <polyline
              key={bl.blade_index}
              fill="none"
              className={bl.primary ? "stroke-adriti-navy dark:stroke-amber-400" : "stroke-slate-500 dark:stroke-slate-400"}
              strokeWidth={bl.primary ? 1.85 : 1.05}
              strokeDasharray={bl.primary ? undefined : "3 2"}
              points={bl.points.map((p) => `${(100 * p[0]).toFixed(1)},${(-100 * p[1]).toFixed(1)}`).join(" ")}
            />
          ))}

          {/* Radial Station Ring Labels */}
          {[0.5, 0.7, 0.9].map((r) => (
            <text
              key={`rl-${r}`}
              x={(-70.7 * r).toFixed(1)}
              y={(-70.7 * r + 3).toFixed(1)}
              textAnchor="middle"
              className="fill-slate-700 dark:fill-slate-200 text-[8.5px] font-mono font-bold pointer-events-none"
            >
              {r.toFixed(1)}R
            </text>
          ))}

          {/* Cardinal Wake Labels */}
          <text x={0} y={-109} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[9.5px] font-bold">
            0° TDC (Wake Peak)
          </text>
          <text x={0} y={118} textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-semibold">
            180° BDC
          </text>
          <text x={106} y={3} textAnchor="start" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-semibold">
            90° Stbd
          </text>
          <text x={-106} y={3} textAnchor="end" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-semibold">
            270° Port
          </text>
        </svg>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-subtle)]/60">
        <span>{metaCaption || `Side: ${side === "back" ? "Suction" : "Pressure"} · Max area ${data.max_area_pct.toFixed(1)}% · Risk ${data.risk_class}`}</span>
        <span className="flex items-center gap-1.5">
          <span>0.00 mm</span>
          <span
            className="w-20 h-2 rounded-full border border-[var(--border-subtle)] inline-block"
            style={{ background: "linear-gradient(90deg, hsl(195,88%,82%) 0%, hsl(95,88%,64%) 50%, hsl(10,88%,48%) 100%)" }}
          />
          <span>{vMax.toFixed(2)} mm</span>
        </span>
      </div>
    </div>
  );

  return (
    <>
      {renderCavityCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title="360° Azimuthal Sheet-Cavity Map">
        {renderCavityCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 3. 1/3-Octave Underwater Radiated Noise (URN) Spectrum + 4 Class Limits
// ============================================================================
export const URNSpectrumChart: React.FC<{ urn?: URNData; metaCaption?: string }> = ({ urn, metaCaption }) => {
  const [showSilentE, setShowSilentE] = useState(true);
  const [showImo, setShowImo] = useState(true);
  const [urnMode, setUrnMode] = useState<"rnl" | "sl">("rnl");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);

  if (!urn?.available || !urn.f_hz?.length || !urn.spl_total_dB?.length) return null;

  const fHz = urn.f_hz;
  const hasIsoSplit = Boolean(
    (urn.rnl_dB && urn.rnl_dB.length === fHz.length) || (urn.sl_dB && urn.sl_dB.length === fHz.length)
  );
  const spl =
    urnMode === "sl" && urn.sl_dB && urn.sl_dB.length === fHz.length
      ? urn.sl_dB
      : urnMode === "rnl" && urn.rnl_dB && urn.rnl_dB.length === fHz.length
      ? urn.rnl_dB
      : urn.spl_total_dB;
  const limE = urn.limits?.["DNV_SILENT_E"] || [];
  const limImo = urn.limits?.["IMO_MEPC833"] || [];

  const W = 540,
    H = 275,
    PL = 56,
    PR = 20,
    PT = 18,
    PB = 38;
  const logMin = 1.0,
    logMax = 4.3; // 10 Hz .. 20 kHz
  const allVals = [...spl, ...limE, ...limImo].filter((v) => Number.isFinite(v));
  const yMin = Math.max(70, Math.floor((Math.min(...allVals) - 12) / 10) * 10);
  const yMax = Math.ceil((Math.max(...allVals) + 8) / 10) * 10;

  const mapX = (f: number) =>
    PL + ((Math.log10(Math.max(f, 10)) - logMin) / (logMax - logMin)) * (W - PL - PR);
  const mapY = (db: number) => H - PB - ((db - yMin) / Math.max(yMax - yMin, 1)) * (H - PT - PB);

  const polyFrom = (arr?: number[]) =>
    arr && arr.length === fHz.length
      ? arr.map((v, i) => `${mapX(fHz[i]).toFixed(1)},${mapY(Math.max(v, yMin)).toFixed(1)}`).join(" ")
      : "";

  const renderUrnCard = (isFull: boolean) => (
    <div
      data-help-id="s3_analytics_plots"
      data-help-label="1/3-Octave URN Source Spectrum"
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
        <div className="text-[12px] font-bold text-[var(--text-primary)] truncate">
          1/3-Octave URN Spectrum{" "}
          <span className="font-mono text-[11px] text-emerald-600 dark:text-emerald-400">
            ({urn.margin_dB !== undefined && urn.margin_dB >= 0 ? `+${urn.margin_dB.toFixed(1)}` : urn.margin_dB?.toFixed(1)} dB)
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          {hasIsoSplit && (
            <div className="inline-flex rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 font-mono font-bold text-[9.5px]">
              <button
                type="button"
                onClick={() => setUrnMode("rnl")}
                title="ISO 17208-1 Radiated Noise Level (includes Lloyd's free-surface mirror dipole)"
                className={`px-1.5 py-0.2 rounded ${
                  urnMode === "rnl" ? "bg-sky-600 text-white" : "text-[var(--text-secondary)]"
                }`}
              >
                RNL (ISO)
              </button>
              <button
                type="button"
                onClick={() => setUrnMode("sl")}
                title="Free-Field Monopole Source Level (without Lloyd's mirror)"
                className={`px-1.5 py-0.2 rounded ${
                  urnMode === "sl" ? "bg-sky-600 text-white" : "text-[var(--text-secondary)]"
                }`}
              >
                SL
              </button>
            </div>
          )}
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={showSilentE} onChange={(e) => setShowSilentE(e.target.checked)} />
            <span className="text-red-600 dark:text-red-400 font-semibold">SILENT-E</span>
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={showImo} onChange={(e) => setShowImo(e.target.checked)} />
            <span className="text-amber-600 dark:text-amber-400 font-semibold">IMO 833</span>
          </label>
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title="1/3-Octave URN Spectrum" />
        </div>
      </div>

      <div className="text-[10.5px] font-mono px-2 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] mb-1 truncate">
        {hoverIdx !== null && fHz[hoverIdx] !== undefined
          ? `Band ${fHz[hoverIdx]} Hz · ${urnMode.toUpperCase()} = ${spl[hoverIdx]?.toFixed(1)} dB · SILENT-E = ${(limE[hoverIdx] ?? 0).toFixed(1)} dB · IMO = ${(limImo[hoverIdx] ?? 0).toFixed(1)} dB`
          : `RNL = ${(urn.rnl_oaspl_dB ?? urn.oaspl_dB)?.toFixed(1)} dB${urn.sl_oaspl_dB !== undefined ? ` · SL = ${urn.sl_oaspl_dB.toFixed(1)} dB` : ""} re 1 µPa @ 1 m · ${urn.notation}`}
      </div>

      <div className="flex-1 min-h-[215px]">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const logF = logMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (logMax - logMin);
            let bi = 0;
            let bd = Infinity;
            for (let i = 0; i < fHz.length; i++) {
              const d = Math.abs(Math.log10(Math.max(fHz[i], 10)) - logF);
              if (d < bd) {
                bd = d;
                bi = i;
              }
            }
            setHoverIdx(bi);
          }}
        >
          {[10, 31.5, 63, 125, 250, 500, 1000, 2000, 5000, 10000].map((f) => (
            <g key={f}>
              <line x1={mapX(f)} y1={PT} x2={mapX(f)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
              <text x={mapX(f)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                {f >= 1000 ? `${f / 1000}k` : f}
              </text>
            </g>
          ))}
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const db = yMin + u * (yMax - yMin);
            return (
              <g key={u}>
                <line x1={PL} y1={mapY(db)} x2={W - PR} y2={mapY(db)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapY(db) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {db.toFixed(0)}
                </text>
              </g>
            );
          })}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {/* Class Limit Curves */}
          {showSilentE && limE.length > 0 && (
            <g>
              <polyline fill="none" stroke="#dc2626" strokeWidth={1.9} strokeDasharray="6 3" points={polyFrom(limE)} />
              <text x={W - PR - 4} y={Math.max(PT + 11, mapY(limE[limE.length - 1]) - 4)} textAnchor="end" className="fill-red-600 dark:fill-red-400 text-[9.5px] font-bold">
                SILENT-E
              </text>
            </g>
          )}
          {showImo && limImo.length > 0 && (
            <g>
              <polyline fill="none" stroke="#d97706" strokeWidth={1.6} strokeDasharray="2 3" points={polyFrom(limImo)} />
              <text x={W - PR - 4} y={Math.max(PT + 22, mapY(limImo[limImo.length - 1]) + 11)} textAnchor="end" className="fill-amber-700 dark:fill-amber-400 text-[9.5px] font-bold">
                IMO 833
              </text>
            </g>
          )}

          {/* Component Curves */}
          {urn.tip_vortex_dB && (
            <polyline fill="none" stroke="#0284c7" strokeWidth={1.4} strokeDasharray="8 3 2 3" points={polyFrom(urn.tip_vortex_dB)} />
          )}

          {/* FW-H Tonal BPF Stems */}
          {(urn.bpf_hz || []).map((fh, idx) => {
            const lv = urn.bpf_dB?.[idx] ?? 0;
            if (fh < 10 || lv <= yMin) return null;
            return (
              <g key={idx}>
                <line x1={mapX(fh)} y1={mapY(yMin)} x2={mapX(fh)} y2={mapY(lv)} stroke="#ef4444" strokeWidth={1.5} />
                <polygon points={`${mapX(fh)},${mapY(lv) - 4} ${mapX(fh) + 3.5},${mapY(lv) + 3} ${mapX(fh) - 3.5},${mapY(lv) + 3}`} fill="#ef4444" />
              </g>
            );
          })}

          {/* Total 1/3-Octave URN Curve */}
          <polyline fill="none" stroke="#0ea5e9" strokeWidth={2.5} points={polyFrom(spl)} />
          {fHz.map((f, i) => (
            <circle
              key={i}
              cx={mapX(f)}
              cy={mapY(spl[i])}
              r={3.4}
              fill="#0284c7"
              stroke="#ffffff"
              strokeWidth={0.9}
              className="cursor-pointer"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          ))}
          {hoverIdx !== null && fHz[hoverIdx] !== undefined && (
            <line
              x1={mapX(fHz[hoverIdx])}
              y1={PT}
              x2={mapX(fHz[hoverIdx])}
              y2={H - PB}
              stroke="#0ea5e9"
              strokeDasharray="3 2"
              strokeWidth={1.1}
            />
          )}
          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
            1/3-Octave Center Frequency f [Hz]
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold"
          >
            {urnMode === "sl" && urn.sl_dB?.length ? "SL [dB re 1 µPa @ 1 m]" : "RNL [dB re 1 µPa @ 1 m (ISO 17208-1)]"}
          </text>
        </svg>
      </div>
      <div className="text-[10px] font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2">
        <span className="inline-flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1"><LegendGlyph color="#0ea5e9" shape="circle" />Total {urnMode.toUpperCase()}</span>
          {showSilentE && <span className="inline-flex items-center gap-1"><LegendGlyph color="#dc2626" dash="6 3" shape="square" />SILENT-E</span>}
          {showImo && <span className="inline-flex items-center gap-1"><LegendGlyph color="#d97706" dash="2 3" shape="diamond" />IMO 833</span>}
          {urn.tip_vortex_dB && <span className="inline-flex items-center gap-1"><LegendGlyph color="#0284c7" dash="8 3 2 3" shape="triangle" />Tip Vortex</span>}
        </span>
        <span>{metaCaption || `Unit: dB re 1 µPa @ 1 m · ${urn.compliant ? "Compliant" : "Review margin"}`}</span>
      </div>
    </div>
  );

  return (
    <>
      {renderUrnCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title="1/3-Octave URN Source Spectrum">
        {renderUrnCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 4. Wet/Dry Tet10 Modal & Campbell Resonance Diagram
// ============================================================================
export const CampbellDiagramChart: React.FC<{ campbell?: CampbellData; metaCaption?: string }> = ({ campbell, metaCaption }) => {
  const [hoverRpm, setHoverRpm] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  if (!campbell) return null;

  const W = 540,
    H = 275,
    PL = 56,
    PR = 20,
    PT = 18,
    PB = 38;
  const maxRpm = Math.max(campbell.max_rpm, 50);
  const topOrderHz = (4 * campbell.Z * maxRpm) / 60;
  const topModeHz = Math.max(...campbell.f_wet_hz, ...(campbell.f_dry_hz || [0]), 10);
  const yMax = Math.max(topOrderHz * 1.1, campbell.f_wet_hz[0] * 1.6, Math.min(topModeHz * 1.15, topOrderHz * 2.2));

  const mapX = (rpm: number) => PL + (rpm / maxRpm) * (W - PL - PR);
  const mapY = (hz: number) => H - PB - (Math.min(hz, yMax) / yMax) * (H - PT - PB);

  const renderCampbellCard = (isFull: boolean) => (
    <div
      data-help-id="s3_analytics_plots"
      data-help-label="Campbell Resonance & Wet/Dry Modes"
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex items-center justify-between gap-2 mb-1">
        <div className="text-[12px] font-bold text-[var(--text-primary)] truncate">
          Campbell Resonance &amp; Wet/Dry Tet10 Modes
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className={`text-[10.5px] font-mono font-bold px-2 py-0.5 rounded shrink-0 ${
              campbell.resonance_free_15pct
                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
            }`}
          >
            Margin {campbell.min_separation_pct.toFixed(1)}% ({campbell.resonance_free_15pct ? "PASS ≥15%" : "CHECK"})
          </span>
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title="Campbell Resonance Diagram" />
        </div>
      </div>

      <div className="text-[10.5px] font-mono px-2 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] mb-1 truncate">
        {hoverRpm !== null
          ? `n = ${hoverRpm.toFixed(1)} RPM · 1×BPF = ${((campbell.Z * hoverRpm) / 60).toFixed(2)} Hz · 2×BPF = ${((2 * campbell.Z * hoverRpm) / 60).toFixed(2)} Hz · f1,wet = ${campbell.f_wet_hz[0]?.toFixed(1)} Hz`
          : `f1,wet = ${campbell.f_wet_hz[0]?.toFixed(1)} Hz${campbell.f_dry_hz?.[0] ? ` (dry ${campbell.f_dry_hz[0].toFixed(1)} Hz)` : ""} · 1×BPF = ${campbell.f_1bpf_hz.toFixed(2)} Hz @ ${campbell.design_rpm.toFixed(1)} RPM`}
      </div>

      <div className="flex-1 min-h-[215px]">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full"
          onMouseLeave={() => setHoverRpm(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const rpm = ((relX - PL) / Math.max(W - PL - PR, 1)) * maxRpm;
            setHoverRpm(Math.min(maxRpm, Math.max(0, rpm)));
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const hz = u * yMax;
            const rpm = u * maxRpm;
            return (
              <g key={u}>
                <line x1={PL} y1={mapY(hz)} x2={W - PR} y2={mapY(hz)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapY(hz) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {hz.toFixed(0)}
                </text>
                <line x1={mapX(rpm)} y1={PT} x2={mapX(rpm)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(rpm)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {rpm.toFixed(0)}
                </text>
              </g>
            );
          })}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {/* Wet Modes + +-15% DNV Exclusion Bands */}
          {campbell.f_wet_hz.map((fw, idx) => {
            if (fw > yMax) return null;
            const yHi = mapY(Math.min(1.15 * fw, yMax));
            const yLo = mapY(0.85 * fw);
            return (
              <g key={`wm-${idx}`}>
                <rect x={PL} y={yHi} width={W - PL - PR} height={Math.max(1, yLo - yHi)} fill="#10b981" fillOpacity={0.12} />
                <line x1={PL} y1={mapY(fw)} x2={W - PR} y2={mapY(fw)} stroke="#059669" strokeWidth={2.0} />
                <text x={PL + 6} y={mapY(fw) - 4} className="fill-emerald-700 dark:fill-emerald-300 text-[10px] font-bold">
                  Wet M{idx + 1} ({fw.toFixed(1)} Hz)
                </text>
              </g>
            );
          })}

          {/* Dry M1 Reference Line (In-Air Eigenfrequency) */}
          {campbell.f_dry_hz?.[0] && campbell.f_dry_hz[0] <= yMax && (
            <g>
              <line
                x1={PL}
                y1={mapY(campbell.f_dry_hz[0])}
                x2={W - PR}
                y2={mapY(campbell.f_dry_hz[0])}
                stroke="#64748b"
                strokeDasharray="3 3"
                strokeWidth={1.4}
              />
              <text x={W - PR - 4} y={mapY(campbell.f_dry_hz[0]) - 4} textAnchor="end" className="fill-slate-600 dark:fill-slate-300 text-[9.5px] font-mono font-semibold">
                Dry M1 ({campbell.f_dry_hz[0].toFixed(1)} Hz)
              </text>
            </g>
          )}

          {/* Excitation Order Fan 1xBPF .. 4xBPF (Distinct dash patterns + direct labels) */}
          {[
            { k: 1, col: "#0284c7", dash: undefined },
            { k: 2, col: "#6366f1", dash: "6 3" },
            { k: 3, col: "#d97706", dash: "3 2" },
            { k: 4, col: "#9333ea", dash: "8 3 2 3" },
          ].map(({ k, col, dash }) => {
            const hzEnd = (k * campbell.Z * maxRpm) / 60;
            const xEnd = hzEnd <= yMax ? mapX(maxRpm) : mapX((60 * yMax) / (k * campbell.Z));
            const yEnd = mapY(Math.min(hzEnd, yMax));
            return (
              <g key={k}>
                <line x1={PL} y1={H - PB} x2={xEnd} y2={yEnd} stroke={col} strokeWidth={1.8} strokeDasharray={dash} />
                <text x={xEnd - 4} y={Math.max(PT + 11, yEnd - 4)} textAnchor="end" fill={col} className="text-[9.5px] font-mono font-bold">
                  {k}×BPF
                </text>
                <circle cx={mapX(campbell.design_rpm)} cy={mapY((k * campbell.Z * campbell.design_rpm) / 60)} r={3.5} fill="#ef4444" stroke="#ffffff" strokeWidth={0.9} />
              </g>
            );
          })}

          {hoverRpm !== null && (
            <line x1={mapX(hoverRpm)} y1={PT} x2={mapX(hoverRpm)} y2={H - PB} stroke="#0ea5e9" strokeDasharray="3 2" strokeWidth={1.1} />
          )}

          {/* Design RPM Line */}
          <line
            x1={mapX(campbell.design_rpm)}
            y1={PT}
            x2={mapX(campbell.design_rpm)}
            y2={H - PB}
            stroke="#dc2626"
            strokeDasharray="5 2"
            strokeWidth={1.6}
          />
          <text x={mapX(campbell.design_rpm) + 4} y={PT + 11} className="fill-red-600 dark:fill-red-400 text-[9.5px] font-mono font-bold">
            Design {campbell.design_rpm.toFixed(0)} RPM
          </text>
          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
            Shaft Speed n [RPM]
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold"
          >
            Frequency f [Hz]
          </text>
        </svg>
      </div>
      <div className="text-[10px] font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2 tabular-nums">
        <span>{metaCaption || `Z=${campbell.Z} blades · Solid Green = Wet Mode (±15% band) · Dashed Red = Design RPM`}</span>
      </div>
    </div>
  );

  return (
    <>
      {renderCampbellCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title="Campbell Resonance & Wet/Dry Modes">
        {renderCampbellCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 5. Generic Multi-Curve Scientific Line Chart (Open-Water & Resistance Sweeps)
// ============================================================================
export const MultiCurveChart: React.FC<{
  title: string;
  xLabel: string;
  yLabel: string;
  yRightLabel?: string;
  xValues: number[];
  series: Array<{ name: string; values: number[]; color: string; dashed?: boolean; axis?: "left" | "right" }>;
  pointLabels?: string[];
  markerPoint?: { x: number; y: number; label: string } | null;
  overlayCurves?: Array<{ name: string; xValues: number[]; values: number[]; color: string }>;
  referenceLines?: Array<{ axis: "x" | "y"; value: number; label: string; color?: string; dashed?: boolean }>;
  helpTopicId?: string;
  metaCaption?: string;
}> = ({ title, xLabel, yLabel, yRightLabel, xValues, series, pointLabels, markerPoint, overlayCurves, referenceLines, helpTopicId, metaCaption }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  if (!xValues.length || !series.length) return null;

  const hasRightAxis = Boolean(series.some((s) => s.axis === "right"));
  const W = 540,
    H = 275,
    PL = 64,
    PR = hasRightAxis ? 56 : 22,
    PT = 22,
    PB = 40;
  const finX = xValues.filter(Number.isFinite);
  const rawXMin = finX.length ? Math.min(...finX) : 0;
  const rawXMax = finX.length ? Math.max(...finX) : 1;
  const isSingleXSpan = Math.abs(rawXMax - rawXMin) < 1e-9;
  const xPad = isSingleXSpan ? Math.max(Math.abs(rawXMin) * 0.08, 0.02) : 0;
  const xMin = isSingleXSpan ? (rawXMin >= 0 ? Math.max(0, rawXMin - xPad) : rawXMin - xPad) : rawXMin;
  const xMax = isSingleXSpan ? rawXMax + xPad : rawXMax;
  const xSpan = Math.max(xMax - xMin, 1e-9);
  const leftSeries = series.filter((s) => s.axis !== "right");
  const rightSeries = series.filter((s) => s.axis === "right");
  const allY = (leftSeries.length ? leftSeries : series).flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  if (overlayCurves?.length) {
    for (const oc of overlayCurves) {
      for (const v of oc.values) {
        if (Number.isFinite(v)) allY.push(v);
      }
    }
  }
  if (markerPoint && Number.isFinite(markerPoint.y)) allY.push(markerPoint.y);
  if (referenceLines?.length) {
    for (const rl of referenceLines) {
      if (rl.axis === "y" && Number.isFinite(rl.value)) allY.push(rl.value);
    }
  }
  if (!allY.length) allY.push(0, 1);
  const rawMinY = Math.min(0, ...allY);
  const rawMaxY = Math.max(0, ...allY);
  const ySpan = Math.max(rawMaxY - rawMinY, 1e-6);
  const yMin = rawMinY < 0 ? rawMinY - 0.08 * ySpan : 0;
  const yMax = rawMaxY > 0 ? rawMaxY + 0.08 * ySpan : Math.abs(rawMinY) > 0 ? 0.08 * ySpan : 1;

  const allYR = rightSeries.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  if (!allYR.length) allYR.push(-25, 25);
  const rawMinYR = Math.min(0, ...allYR);
  const rawMaxYR = Math.max(0, ...allYR);
  const ySpanR = Math.max(rawMaxYR - rawMinYR, 1e-6);
  const yMinR = rawMinYR < 0 ? rawMinYR - 0.08 * ySpanR : 0;
  const yMaxR = rawMaxYR > 0 ? rawMaxYR + 0.08 * ySpanR : 1;

  const mapX = (v: number) => PL + ((v - xMin) / xSpan) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * (H - PT - PB);
  const mapYR = (v: number) => H - PB - ((v - yMinR) / Math.max(yMaxR - yMinR, 1e-9)) * (H - PT - PB);
  const mapSeriesY = (s: { axis?: "left" | "right" }, v: number) => (s.axis === "right" ? mapYR(v) : mapY(v));

  const yAxisSpan = Math.max(yMax - yMin, 1e-9);
  const formatAxisVal = (val: number, span: number) => {
    if (!Number.isFinite(val) || Math.abs(val) < 1e-12) return "0";
    if (Math.abs(val) >= 100) return val.toFixed(0);
    if (Math.abs(val) < 0.05 || span < 0.03) return val.toFixed(4);
    if (span < 0.25) return val.toFixed(3);
    return val.toFixed(2);
  };

  const hasCoincidentSeriesPts = series.some((s) => {
    const seen = new Set<string>();
    for (let i = 0; i < xValues.length; i++) {
      const xv = xValues[i];
      const yv = s.values[i];
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
      const key = `${xv.toPrecision(6)}:${yv.toPrecision(6)}`;
      if (seen.has(key)) return true;
      seen.add(key);
    }
    return false;
  });

  const renderMultiCurveCard = (isFull: boolean) => (
    <div
      data-help-id={helpTopicId}
      data-help-label={helpTopicId ? title : undefined}
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
        <div className="text-[12.5px] font-bold text-[var(--text-primary)] truncate max-w-full flex-1 min-w-0">{title}</div>
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[10.5px] font-mono">
          {hasCoincidentSeriesPts && (
            <span
              data-testid="coincident-points-badge"
              className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 font-sans font-semibold text-[10px]"
            >
              Coincident points ({xValues.length})
            </span>
          )}
          {hoverIdx !== null && Number.isFinite(xValues[hoverIdx]) && (
            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-bold tabular-nums">
              x={formatAxisVal(xValues[hoverIdx], xSpan)}
            </span>
          )}
          {series.map((s, sIdx) => {
            const dash = s.dashed ? "5 3" : series.length > 1 ? CURVE_DASHES[sIdx % CURVE_DASHES.length] : undefined;
            const shape = CURVE_SHAPES[sIdx % CURVE_SHAPES.length];
            return (
              <span key={s.name} className="flex items-center gap-1 whitespace-nowrap">
                <LegendGlyph color={s.color} dash={dash} shape={shape} />
                {s.name}
                {hoverIdx !== null && Number.isFinite(s.values[hoverIdx]) ? `: ${formatAxisVal(s.values[hoverIdx], yAxisSpan)}` : ""}
              </span>
            );
          })}
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title={title} />
        </div>
      </div>

      <div className="flex-1 min-h-[220px] flex flex-col">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full min-h-[205px]"
          style={{ minHeight: 205 }}
          role="img"
          aria-label={title}
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const xv = xMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (xMax - xMin);
            let bestI = 0;
            let bestD = Infinity;
            for (let i = 0; i < xValues.length; i++) {
              const d = Math.abs(xValues[i] - xv);
              if (d < bestD) {
                bestD = d;
                bestI = i;
              }
            }
            setHoverIdx(bestI);
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const yv = yMin + u * (yMax - yMin);
            const yrv = yMinR + u * (yMaxR - yMinR);
            const xv = xMin + u * (xMax - xMin);
            return (
              <g key={u}>
                <line x1={PL} y1={mapY(yv)} x2={W - PR} y2={mapY(yv)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapY(yv) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {formatAxisVal(yv, yAxisSpan)}
                </text>
                {hasRightAxis && (
                  <text x={W - PR + 6} y={mapY(yv) + 3.5} textAnchor="start" className="fill-emerald-700 dark:fill-emerald-300 text-[10.5px] font-mono">
                    {Math.abs(yrv) >= 20 ? yrv.toFixed(0) : yrv.toFixed(1)}
                  </text>
                )}
                <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10.5px] font-mono">
                  {formatAxisVal(xv, xSpan)}
                </text>
              </g>
            );
          })}
          {yMin < 0 && yMax > 0 && (
            <line x1={PL} y1={mapY(0)} x2={W - PR} y2={mapY(0)} stroke="#94a3b8" strokeDasharray="3 3" strokeWidth={0.9} />
          )}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#94a3b8" strokeOpacity={0.75} />

          {referenceLines?.map((rl, rIdx) => {
            if (rl.axis === "y" && rl.value >= yMin && rl.value <= yMax) {
              const py = mapY(rl.value);
              return (
                <g key={`rl-y-${rIdx}`}>
                  <line
                    x1={PL}
                    y1={py}
                    x2={W - PR}
                    y2={py}
                    stroke={rl.color || "#ef4444"}
                    strokeDasharray={rl.dashed !== false ? "4 3" : undefined}
                    strokeWidth={1.35}
                  />
                  <text
                    x={W - PR - 4}
                    y={py > PT + 13 ? py - 4 : py + 11}
                    textAnchor="end"
                    fill={rl.color || "#ef4444"}
                    className="text-[9.5px] font-mono font-bold"
                  >
                    {rl.label}
                  </text>
                </g>
              );
            }
            if (rl.axis === "x" && rl.value >= xMin && rl.value <= xMax) {
              const px = mapX(rl.value);
              return (
                <g key={`rl-x-${rIdx}`}>
                  <line
                    x1={px}
                    y1={PT}
                    x2={px}
                    y2={H - PB}
                    stroke={rl.color || "#f59e0b"}
                    strokeDasharray={rl.dashed !== false ? "4 3" : undefined}
                    strokeWidth={1.35}
                  />
                  <text
                    x={px > W - PR - 80 ? px - 4 : px + 4}
                    y={PT + 12}
                    textAnchor={px > W - PR - 80 ? "end" : "start"}
                    fill={rl.color || "#f59e0b"}
                    className="text-[9.5px] font-mono font-bold"
                  >
                    {rl.label}
                  </text>
                </g>
              );
            }
            return null;
          })}

          {series.map((s, sIdx) => {
            const dash = s.dashed ? "5 3" : series.length > 1 ? CURVE_DASHES[sIdx % CURVE_DASHES.length] : undefined;
            const shape = CURVE_SHAPES[sIdx % CURVE_SHAPES.length];
            const stride = hasCoincidentSeriesPts || xValues.length <= 12 ? 1 : Math.max(1, Math.floor(xValues.length / 6));
            const coordBuckets = new Map<string, number[]>();
            xValues.forEach((xv, i) => {
              const vy = s.values[i];
              if (!Number.isFinite(xv) || !Number.isFinite(vy)) return;
              const key = `${xv.toPrecision(6)}:${vy.toPrecision(6)}`;
              const arr = coordBuckets.get(key) || [];
              arr.push(i);
              coordBuckets.set(key, arr);
            });
            const placedLabels: Array<{ x: number; y: number }> = [];
            const isAmberSeries =
              s.color.toLowerCase() === "#d97706" || s.color.toLowerCase() === "#f59e0b";
            return (
              <g key={s.name}>
                {!isSingleXSpan && (
                  <polyline
                    fill="none"
                    stroke={s.color}
                    strokeWidth={2.3}
                    strokeDasharray={dash}
                    points={s.values.map((v, i) => `${mapX(xValues[i]).toFixed(1)},${mapSeriesY(s, v).toFixed(1)}`).join(" ")}
                  />
                )}
                {isSingleXSpan && Number.isFinite(rawXMin) && (
                  <line
                    x1={mapX(rawXMin)}
                    y1={PT}
                    x2={mapX(rawXMin)}
                    y2={H - PB}
                    stroke={s.color}
                    strokeDasharray="3 3"
                    strokeOpacity={0.45}
                    strokeWidth={1.2}
                  />
                )}
                {xValues.map((xv, i) => {
                  if (i !== 0 && i !== xValues.length - 1 && i % stride !== 0) return null;
                  const vy = s.values[i];
                  if (!Number.isFinite(xv) || !Number.isFinite(vy)) return null;
                  const key = `${xv.toPrecision(6)}:${vy.toPrecision(6)}`;
                  const bucket = coordBuckets.get(key) || [i];
                  const dupPos = bucket.indexOf(i);
                  const dupCount = bucket.length;
                  const xJitter = dupCount > 1 ? (dupPos - (dupCount - 1) / 2) * 18 : 0;
                  const px = Math.min(W - PR - 10, Math.max(PL + 10, mapX(xv) + xJitter));
                  const py = mapSeriesY(s, vy);
                  const ptShape = dupCount > 1 ? CURVE_SHAPES[dupPos % CURVE_SHAPES.length] : shape;
                  const ptLbl = pointLabels?.[i];
                  let labelDy =
                    dupCount > 1
                      ? dupPos % 2 === 0
                        ? -12
                        : 16
                      : py > PT + 20
                      ? -12
                      : 16;
                  let labelY = Math.max(PT + 11, Math.min(H - PB - 4, py + labelDy));
                  if (ptLbl && (xValues.length <= 12 || dupCount > 1)) {
                    const collides = (candY: number) =>
                      placedLabels.some((p) => Math.abs(p.x - px) < 30 && Math.abs(p.y - candY) < 13);
                    if (collides(labelY)) {
                      const altDy = labelDy < 0 ? 16 : -12;
                      const altY = Math.max(PT + 11, Math.min(H - PB - 4, py + altDy));
                      if (!collides(altY)) {
                        labelY = altY;
                      } else {
                        const stepDir = labelDy < 0 ? -12 : 12;
                        const nudgedY = Math.max(PT + 11, Math.min(H - PB - 4, labelY + stepDir));
                        labelY = nudgedY;
                      }
                    }
                    placedLabels.push({ x: px, y: labelY });
                  }
                  return (
                    <g key={`mk-grp-${sIdx}-${i}`}>
                      <title>
                        {`${ptLbl ? `${ptLbl} · ` : ""}${s.name}: (${formatAxisVal(xv, xSpan)}, ${formatAxisVal(vy, yAxisSpan)})`}
                      </title>
                      {dupCount > 1 && dupPos === 0 && (
                        <circle
                          cx={mapX(xv)}
                          cy={py}
                          r={10 + (dupCount - 2) * 4}
                          fill="none"
                          stroke={s.color}
                          strokeDasharray="2 2"
                          strokeOpacity={0.7}
                          strokeWidth={1.3}
                        />
                      )}
                      {renderMarkerNode(ptShape, px, py, dupCount > 1 || isSingleXSpan ? 5.2 : 3.4, s.color, `mk-${sIdx}-${i}`)}
                      {ptLbl && (xValues.length <= 12 || dupCount > 1) && (
                        <text
                          x={px}
                          y={labelY}
                          textAnchor="middle"
                          fill={isAmberSeries ? undefined : s.color}
                          className={`text-[9.5px] font-mono font-bold pointer-events-none ${
                            isAmberSeries ? "fill-[#b45309] dark:fill-amber-300" : ""
                          }`}
                        >
                          {ptLbl}
                        </text>
                      )}
                    </g>
                  );
                })}
                {series.length > 1 && xValues.length > 0 && Number.isFinite(s.values[s.values.length - 1]) && (
                  <text
                    x={Math.min(W - PR - 4, mapX(xValues[xValues.length - 1]) - 4)}
                    y={Math.max(PT + 11, mapSeriesY(s, s.values[s.values.length - 1]) - 6)}
                    textAnchor="end"
                    fill={s.color}
                    className="text-[9px] font-mono font-bold pointer-events-none"
                  >
                    {s.name.split(" ")[0]}
                  </text>
                )}
              </g>
            );
          })}

          {overlayCurves?.map((oc) => (
            <g key={oc.name}>
              {oc.xValues.length >= 2 && (
                <polyline
                  fill="none"
                  stroke={oc.color}
                  strokeWidth={1.7}
                  strokeDasharray="2 2"
                  points={oc.values.map((v, i) => `${mapX(oc.xValues[i]).toFixed(1)},${mapY(v).toFixed(1)}`).join(" ")}
                />
              )}
              {oc.values.map((v, i) => (
                <circle
                  key={`${oc.name}-${i}`}
                  cx={mapX(oc.xValues[i])}
                  cy={mapY(v)}
                  r={4.2}
                  fill={oc.color}
                  stroke="#ffffff"
                  strokeWidth={1.2}
                />
              ))}
            </g>
          ))}

          {markerPoint && Number.isFinite(markerPoint.x) && Number.isFinite(markerPoint.y) && (
            <g>
              <circle cx={mapX(markerPoint.x)} cy={mapY(markerPoint.y)} r={5.8} fill="#dc2626" stroke="#ffffff" strokeWidth={1.4} />
              <text
                x={mapX(markerPoint.x) > W - PR - 115 ? mapX(markerPoint.x) - 8 : mapX(markerPoint.x) + 8}
                y={mapY(markerPoint.y) + 3.5}
                textAnchor={mapX(markerPoint.x) > W - PR - 115 ? "end" : "start"}
                className="fill-red-600 dark:fill-red-400 text-[10px] font-bold"
              >
                {markerPoint.label}
              </text>
            </g>
          )}

          {hoverIdx !== null && xValues[hoverIdx] !== undefined && (
            <g>
              <line
                x1={mapX(xValues[hoverIdx])}
                y1={PT}
                x2={mapX(xValues[hoverIdx])}
                y2={H - PB}
                stroke="#0ea5e9"
                strokeDasharray="3 2"
                strokeWidth={1.1}
              />
              {series.map((s) =>
                s.values[hoverIdx] !== undefined ? (
                  <circle
                    key={`hv-${s.name}`}
                    cx={mapX(xValues[hoverIdx])}
                    cy={mapSeriesY(s, s.values[hoverIdx])}
                    r={4.0}
                    fill={s.color}
                    stroke="#ffffff"
                    strokeWidth={1.2}
                  />
                ) : null
              )}
            </g>
          )}

          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-800 dark:fill-slate-100 text-[11px] font-semibold">
            {xLabel}
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-800 dark:fill-slate-100 text-[11px] font-semibold"
          >
            {yLabel}
          </text>
          {hasRightAxis && yRightLabel && (
            <text
              x={W - 10}
              y={0.5 * (PT + H - PB)}
              textAnchor="middle"
              transform={`rotate(90 ${W - 10} ${0.5 * (PT + H - PB)})`}
              className="fill-emerald-700 dark:fill-emerald-300 text-[10.5px] font-semibold"
            >
              {yRightLabel}
            </text>
          )}
        </svg>
      </div>
      {hasCoincidentSeriesPts && pointLabels?.length && (
        <div
          data-testid="coincident-points-legend"
          className="flex flex-wrap items-center gap-1.5 pt-1 text-[9.5px] font-mono tabular-nums text-slate-700 dark:text-slate-200"
        >
          {xValues.map((xv, i) => {
            const lbl = pointLabels[i];
            if (!lbl || !Number.isFinite(xv)) return null;
            const yVal = series[0]?.values[i];
            const sh = CURVE_SHAPES[i % CURVE_SHAPES.length];
            const col = series[0]?.color || "#d97706";
            return (
              <span key={`${lbl}-${i}`} className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                <LegendGlyph color={col} shape={sh} />
                <span>{lbl}</span>
                <span className="opacity-85">({formatAxisVal(xv, xSpan)}, {Number.isFinite(yVal) ? formatAxisVal(yVal, yAxisSpan) : "—"})</span>
              </span>
            );
          })}
        </div>
      )}
      <div className="text-[10px] font-mono text-slate-600 dark:text-slate-300 pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2 tabular-nums">
        <span className="truncate">{metaCaption || `X: ${xLabel} · Y: ${yLabel}${yRightLabel ? ` / ${yRightLabel}` : ""}`}</span>
        <span className="shrink-0">{series.length} series · {xValues.length} pts</span>
      </div>
    </div>
  );

  return (
    <>
      {renderMultiCurveCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title={title}>
        {renderMultiCurveCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 5b. Interactive Multi-Trace CFD Telemetry & Post-Processing Chart
// ============================================================================
const TRACE_PALETTE = ["#0284c7", "#0d9488", "#d97706", "#dc2626", "#7c3aed", "#16a34a", "#475569"];

export const InteractiveTraceChart: React.FC<{
  title: string;
  xLabel?: string;
  yLabel?: string;
  logY?: boolean;
  helpTopicId?: string;
  metaCaption?: string;
  traces: Array<{ name: string; type?: string; yaxis?: string; x: number[]; y: number[] }>;
}> = ({ title, xLabel = "x", yLabel = "Value", logY = false, helpTopicId, metaCaption, traces }) => {
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const primaryTraces = traces.filter((t) => !t.yaxis || t.yaxis === "y" || traces.length <= 2).slice(0, 6);
  const validTraces = (primaryTraces.length > 0 ? primaryTraces : traces.slice(0, 5))
    .filter((t) => t.x.length >= 2 && t.y.length === t.x.length)
    .map((t) => {
      if (t.type !== "bar") return t;
      let firstNz = -1,
        lastNz = -1;
      for (let i = 0; i < t.y.length; i++) {
        if (Math.abs(t.y[i]) > 1e-6) {
          if (firstNz < 0) firstNz = i;
          lastNz = i;
        }
      }
      if (firstNz >= 0 && lastNz >= firstNz && lastNz - firstNz + 5 < t.x.length) {
        const i0 = Math.max(0, firstNz - 2);
        const i1 = Math.min(t.x.length, lastNz + 3);
        return { ...t, x: t.x.slice(i0, i1), y: t.y.slice(i0, i1) };
      }
      return t;
    });
  if (validTraces.length === 0) return null;

  const W = 540,
    H = 265,
    PL = 60,
    PR = 22,
    PT = 18,
    PB = 38;

  const txVal = (v: number) => (logY ? Math.log10(Math.max(Math.abs(v), 1e-10)) : v);
  const allX = validTraces.flatMap((t) => t.x).filter(Number.isFinite);
  const allY = validTraces.flatMap((t) => t.y.map(txVal)).filter(Number.isFinite);
  const xMin = Math.min(...allX);
  const xMax = Math.max(...allX);
  const rawMinY = Math.min(...allY);
  const rawMaxY = Math.max(...allY);
  const padY = Math.max((rawMaxY - rawMinY) * 0.1, 1e-4);
  const yMin = rawMinY - padY;
  const yMax = rawMaxY + padY;

  const mapX = (v: number) => PL + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((txVal(v) - yMin) / Math.max(yMax - yMin, 1e-9)) * (H - PT - PB);

  const nearestSample = (tr: { x: number[]; y: number[] }, targetX: number) => {
    let bi = 0,
      bd = Infinity;
    for (let i = 0; i < tr.x.length; i++) {
      const d = Math.abs(tr.x[i] - targetX);
      if (d < bd) {
        bd = d;
        bi = i;
      }
    }
    return { x: tr.x[bi], y: tr.y[bi] };
  };

  const renderTraceCard = (isFull: boolean) => (
    <div
      data-help-id={helpTopicId}
      data-help-label={helpTopicId ? title : undefined}
      className="flex flex-col h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
        <div className="text-[12.5px] font-bold text-[var(--text-primary)] truncate flex-1 min-w-0">{title}</div>
        <div className="flex flex-wrap items-center gap-2 text-[10.5px] font-mono">
          {hoverX !== null && (
            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-bold tabular-nums">
              x={hoverX.toFixed(3)}
            </span>
          )}
          {validTraces.map((t, idx) => {
            const col = TRACE_PALETTE[idx % TRACE_PALETTE.length];
            const dash = validTraces.length > 1 ? CURVE_DASHES[idx % CURVE_DASHES.length] : undefined;
            const shape = CURVE_SHAPES[idx % CURVE_SHAPES.length];
            const smp = hoverX !== null ? nearestSample(t, hoverX) : null;
            return (
              <span key={`${t.name}-${idx}`} className="flex items-center gap-1">
                <LegendGlyph color={col} dash={dash} shape={shape} />
                <span className="truncate max-w-[130px]">{t.name}</span>
                {smp ? `: ${Math.abs(smp.y) < 0.01 && smp.y !== 0 ? smp.y.toExponential(2) : smp.y.toFixed(4)}` : ""}
              </span>
            );
          })}
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title={title} />
        </div>
      </div>

      <div className="flex-1 min-h-[215px]">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full"
          onMouseLeave={() => setHoverX(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const xv = xMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (xMax - xMin);
            setHoverX(Math.min(xMax, Math.max(xMin, xv)));
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const yv = yMin + u * (yMax - yMin);
            const xv = xMin + u * (xMax - xMin);
            const yDisp = logY ? Math.pow(10, yv) : yv;
            return (
              <g key={u}>
                <line x1={PL} y1={H - PB - u * (H - PT - PB)} x2={W - PR} y2={H - PB - u * (H - PT - PB)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={H - PB - u * (H - PT - PB) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {logY ? yDisp.toExponential(0) : Math.abs(yDisp) >= 100 ? yDisp.toFixed(0) : yDisp.toFixed(3)}
                </text>
                <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {xv.toFixed(2)}
                </text>
              </g>
            );
          })}
          {!logY && yMin < 0 && yMax > 0 && (
            <line x1={PL} y1={mapY(0)} x2={W - PR} y2={mapY(0)} stroke="#94a3b8" strokeDasharray="4 3" strokeWidth={1} />
          )}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {validTraces.map((t, idx) => {
            const col = TRACE_PALETTE[idx % TRACE_PALETTE.length];
            const dash = validTraces.length > 1 ? CURVE_DASHES[idx % CURVE_DASHES.length] : undefined;
            const shape = CURVE_SHAPES[idx % CURVE_SHAPES.length];
            if (t.type === "bar") {
              const bw = Math.max(((W - PL - PR) / Math.max(t.x.length, 8)) * 0.72, 2.5);
              const yZero = mapY(Math.max(0, logY ? 1e-8 : yMin));
              return (
                <g key={`bar-${idx}`}>
                  {t.x.map((xv, bi) => {
                    const topY = Math.min(mapY(t.y[bi]), yZero);
                    const bh = Math.max(Math.abs(yZero - mapY(t.y[bi])), 1);
                    return <rect key={bi} x={mapX(xv) - 0.5 * bw} y={topY} width={bw} height={bh} fill={col} fillOpacity={0.72} />;
                  })}
                </g>
              );
            }
            const stride = Math.max(1, Math.floor(t.x.length / 6));
            return (
              <g key={`ln-${idx}`}>
                <polyline
                  fill="none"
                  stroke={col}
                  strokeWidth={2.1}
                  strokeDasharray={dash}
                  points={t.x.map((xv, i) => `${mapX(xv).toFixed(1)},${mapY(t.y[i]).toFixed(1)}`).join(" ")}
                />
                {t.x.map((xv, i) => {
                  if (i !== 0 && i !== t.x.length - 1 && i % stride !== 0) return null;
                  const yv = t.y[i];
                  if (!Number.isFinite(xv) || !Number.isFinite(yv)) return null;
                  return renderMarkerNode(shape, mapX(xv), mapY(yv), 3.0, col, `tmk-${idx}-${i}`);
                })}
              </g>
            );
          })}

          {hoverX !== null && (
            <g>
              <line x1={mapX(hoverX)} y1={PT} x2={mapX(hoverX)} y2={H - PB} stroke="#0ea5e9" strokeDasharray="3 2" strokeWidth={1.1} />
              {validTraces.map((t, idx) => {
                const smp = nearestSample(t, hoverX);
                return (
                  <circle
                    key={`hc-${idx}`}
                    cx={mapX(smp.x)}
                    cy={mapY(smp.y)}
                    r={3.8}
                    fill={TRACE_PALETTE[idx % TRACE_PALETTE.length]}
                    stroke="#ffffff"
                    strokeWidth={1.1}
                  />
                );
              })}
            </g>
          )}

          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-800 dark:fill-slate-100 text-[10.5px] font-semibold">
            {xLabel}
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-800 dark:fill-slate-100 text-[10.5px] font-semibold"
          >
            {yLabel}
          </text>
        </svg>
      </div>
      <div className="text-[10px] font-mono text-slate-600 dark:text-slate-300 pt-1 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-2 tabular-nums">
        <span className="truncate">{metaCaption || `X: ${xLabel} · Y: ${yLabel}${logY ? " (Log10 scale)" : ""}`}</span>
        <span className="shrink-0">{validTraces.length} trace(s)</span>
      </div>
    </div>
  );

  return (
    <>
      {renderTraceCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title={title}>
        {renderTraceCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 6. Interactive Radial NURBS Control-Polygon & Variable Root-Fillet Editor
// ============================================================================
type NurbsLawKey = "pitch" | "chord" | "skew" | "rake" | "thickness" | "camber" | "fillet";

export interface JitDragTelemetry {
  evalMs?: number;
  roundtripMs?: number;
  nurbs?: Record<string, any>;
}

export const RadialNurbsEditorChart: React.FC<{
  nurbs?: RadialNurbsData | null;
  sdfAudit?: Record<string, any> | null;
  onUpdateNurbs: (patch: Record<string, any>) => void;
  onJitDragNurbs?: (patch: Record<string, any>) => Promise<JitDragTelemetry | void>;
  onExportCad: () => void;
}> = ({ nurbs, sdfAudit, onUpdateNurbs, onJitDragNurbs, onExportCad }) => {
  const [law, setLaw] = useState<NurbsLawKey>("pitch");
  const [showCurvComb, setShowCurvComb] = useState<boolean>(true);
  const [dragCpIdx, setDragCpIdx] = useState<number | null>(null);
  const [liveParamsOverride, setLiveParamsOverride] = useState<Record<string, number[]> | null>(null);
  const [liveCurvesOverride, setLiveCurvesOverride] = useState<Record<string, number[]> | null>(null);
  const [liveFairnessEnergy, setLiveFairnessEnergy] = useState<number | null>(null);
  const [jitPerf, setJitPerf] = useState<{ evalMs: number; rttMs: number } | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const queuedPatchRef = useRef<Record<string, any> | null>(null);
  const pendingCommitPatchRef = useRef<Record<string, any> | null>(null);

  useEffect(() => {
    if (dragCpIdx === null) {
      setLiveParamsOverride(null);
      setLiveCurvesOverride(null);
      setLiveFairnessEnergy(null);
    }
  }, [nurbs, dragCpIdx]);

  if (!nurbs || !nurbs.available) return null;

  const lawMeta: Record<
    Exclude<NurbsLawKey, "fillet">,
    {
      label: string;
      ctrlKey: keyof RadialNurbsData["params"];
      curveKey: keyof RadialNurbsData["curves"];
      d2Key?: keyof RadialNurbsData["curves"];
      color: string;
      step: number;
      min: number;
      max: number;
      unit: string;
    }
  > = {
    pitch: {
      label: "Pitch Ratio P(r)/D",
      ctrlKey: "pitch_ctrl",
      curveKey: "pitch_over_D",
      d2Key: "d2pd_du2",
      color: "#0284c7",
      step: 0.01,
      min: 0.35,
      max: 2.1,
      unit: "",
    },
    chord: {
      label: "Rational NURBS Chord Shape",
      ctrlKey: "chord_shape_ctrl",
      curveKey: "c_over_D",
      d2Key: "d2c_du2",
      color: "#0d9488",
      step: 0.02,
      min: 0.25,
      max: 1.5,
      unit: "",
    },
    skew: {
      label: "Balanced Skew θ_s(r) [deg]",
      ctrlKey: "skew_ctrl_deg",
      curveKey: "skew_deg",
      d2Key: "d2skew_du2",
      color: "#7c3aed",
      step: 0.5,
      min: -20,
      max: 45,
      unit: "°",
    },
    rake: {
      label: "Total Rake + Kappel Tip x/D",
      ctrlKey: "rake_total_over_D_ctrl",
      curveKey: "rake_total_over_D",
      color: "#d97706",
      step: 0.002,
      min: -0.05,
      max: 0.08,
      unit: "×D",
    },
    thickness: {
      label: "Max Thickness t_max(r)/D",
      ctrlKey: "thickness_over_D_ctrl",
      curveKey: "t_over_D",
      color: "#b45309",
      step: 0.001,
      min: 0.003,
      max: 0.09,
      unit: "×D",
    },
    camber: {
      label: "Shock-Free Camber f_0(r)/c",
      ctrlKey: "camber_f_over_c_ctrl",
      curveKey: "f_over_c",
      color: "#dc2626",
      step: 0.001,
      min: 0.004,
      max: 0.042,
      unit: "",
    },
  };

  const W = 540,
    H = 260,
    PL = 58,
    PR = 20,
    PT = 18,
    PB = 38;

  const isFillet = law === "fillet";
  const vf = nurbs.variable_fillet;
  const fSpec = nurbs.params.fillet;
  const fair = nurbs.fairness;
  const sdfOk = sdfAudit?.is_zero_failure_valid !== false;

  const activeMeta = !isFillet ? lawMeta[law] : null;
  const ctrlVals: number[] = !isFillet
    ? [...(((liveParamsOverride?.[activeMeta!.ctrlKey] as number[] | undefined) || (nurbs.params[activeMeta!.ctrlKey] as number[]) || []))]
    : [];
  const xCurve = isFillet
    ? vf.xi
    : ((liveCurvesOverride?.r_over_R as number[] | undefined) ||
       (liveCurvesOverride?.xr as number[] | undefined) ||
       nurbs.curves.r_over_R);
  const yCurve = isFillet
    ? vf.r_suction_mm
    : ((liveCurvesOverride?.[activeMeta!.curveKey as string] as number[] | undefined) ||
       (nurbs.curves[activeMeta!.curveKey] as number[]));
  const yCurve2 = isFillet ? vf.r_pressure_mm : null;
  const d2Curve =
    !isFillet && activeMeta?.d2Key
      ? ((liveCurvesOverride?.[activeMeta.d2Key as string] as number[] | undefined) ||
         (nurbs.curves[activeMeta.d2Key] as number[]))
      : null;

  const xMin = isFillet ? 0.0 : Math.min(...xCurve, ...nurbs.greville_r_over_R);
  const xMax = isFillet ? 1.0 : Math.max(...xCurve, ...nurbs.greville_r_over_R);

  // For chord, control polygon is normalized shape while curve is c/D; scale polygon visually onto curve peak
  const ctrlPlotScale =
    !isFillet && law === "chord"
      ? Math.max(...yCurve, 0.05) / Math.max(...ctrlVals, 0.1)
      : 1.0;
  const ctrlPlotVals = ctrlVals.map((v) => v * ctrlPlotScale);

  const allY = [
    ...yCurve,
    ...(yCurve2 || []),
    ...(!isFillet ? ctrlPlotVals : []),
  ].filter((v) => Number.isFinite(v));
  const rawMinY = Math.min(...allY);
  const rawMaxY = Math.max(...allY);
  const padY = Math.max((rawMaxY - rawMinY) * 0.16, 0.005);
  const yMin = rawMinY >= 0 ? Math.max(0, rawMinY - padY) : rawMinY - padY;
  const yMax = rawMaxY + padY;

  const mapX = (v: number) => PL + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * (H - PT - PB);
  const unmapY = (py: number) => yMin + ((H - PB - py) / Math.max(H - PT - PB, 1e-9)) * (yMax - yMin);

  const flushJitDragQueue = async () => {
    if (!onJitDragNurbs || inFlightRef.current || !queuedPatchRef.current) return;
    inFlightRef.current = true;
    while (queuedPatchRef.current) {
      const patchToSend = queuedPatchRef.current;
      queuedPatchRef.current = null;
      try {
        const res = await onJitDragNurbs(patchToSend);
        if (res && typeof res === "object") {
          if (Number.isFinite(res.evalMs) || Number.isFinite(res.roundtripMs)) {
            setJitPerf({
              evalMs: Number(res.evalMs ?? res.roundtripMs ?? 0),
              rttMs: Number(res.roundtripMs ?? res.evalMs ?? 0),
            });
          }
          if (res.nurbs?.curves) {
            setLiveCurvesOverride(res.nurbs.curves);
          }
          if (typeof res.nurbs?.fairness_energy === "number") {
            setLiveFairnessEnergy(res.nurbs.fairness_energy);
          }
        }
      } catch {
        // Fallback smoothly on commit
      }
    }
    inFlightRef.current = false;
  };

  const handleLiveJitDrag = (idx: number, newVal: number) => {
    if (!activeMeta) return;
    const minEff = law === "skew" && nurbs.params.kaplan_duct ? -8.0 : activeMeta.min;
    const maxEff = law === "skew" && nurbs.params.kaplan_duct ? 14.5 : activeMeta.max;
    const clamped = Math.min(maxEff, Math.max(minEff, newVal));
    const next = [...ctrlVals];
    next[idx] = Number(clamped.toFixed(5));
    setLiveParamsOverride((prev) => ({ ...(prev || {}), [activeMeta.ctrlKey as string]: next }));
    pendingCommitPatchRef.current = { [activeMeta.ctrlKey]: next };
    if (onJitDragNurbs) {
      queuedPatchRef.current = {
        [activeMeta.ctrlKey]: next,
        active_law: law,
        active_cp_idx: idx,
      };
      void flushJitDragQueue();
    }
  };

  const commitActiveDrag = () => {
    setDragCpIdx(null);
    if (pendingCommitPatchRef.current) {
      const p = pendingCommitPatchRef.current;
      pendingCommitPatchRef.current = null;
      onUpdateNurbs(p);
    }
  };

  const handleCtrlChange = (idx: number, newVal: number) => {
    if (!activeMeta) return;
    const next = [...ctrlVals];
    next[idx] = Number(newVal.toFixed(5));
    onUpdateNurbs({ [activeMeta.ctrlKey]: next });
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragCpIdx === null || isFillet || !activeMeta || !svgRef.current) return;
    const pinnedZero = (law === "skew" || law === "rake") && dragCpIdx === 0;
    const disabledRakeDuct = law === "rake" && nurbs.params.kaplan_duct;
    if (pinnedZero || disabledRakeDuct) return;
    const rect = svgRef.current.getBoundingClientRect();
    if (rect.height <= 1) return;
    const svgY = ((e.clientY - rect.top) / rect.height) * H;
    const plotVal = unmapY(svgY);
    const rawVal = plotVal / Math.max(ctrlPlotScale, 1e-9);
    handleLiveJitDrag(dragCpIdx, rawVal);
  };

  return (
    <div data-help-id="s3_analytics_nurbs" data-help-label="Radial NURBS & Root-Fillet Editor" className="space-y-2.5">
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span
              className={`px-2 py-0.5 rounded text-[10.5px] font-mono font-bold ${
                fair.fairness_ok
                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
              }`}
            >
              {liveFairnessEnergy !== null
                ? `NURBS C² E=${liveFairnessEnergy.toFixed(3)}`
                : fair.fairness_ok
                ? "NURBS C² FAIR"
                : `Fairness Δ=${fair.fairness_penalty.toFixed(3)}`}
            </span>
            <span
              className={`px-2 py-0.5 rounded text-[10.5px] font-mono font-bold ${
                sdfOk
                  ? "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                  : "bg-red-500/15 text-red-700 dark:text-red-300"
              }`}
            >
              Root Fillet Clearance {(sdfAudit?.net_root_fillet_clearance_mm ?? 0).toFixed(1)} mm
            </span>
            {jitPerf && (
              <span
                data-testid="jit-latency-badge"
                title="Persistent @jax.jit kernel evaluation time / full binary HRBS round-trip latency"
                className={`px-2 py-0.5 rounded text-[10.5px] font-mono font-bold ${
                  jitPerf.rttMs < 50
                    ? "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border border-emerald-500/40"
                    : "bg-sky-500/20 text-sky-700 dark:text-sky-300 border border-sky-500/40"
                }`}
              >
                JAX JIT {jitPerf.evalMs.toFixed(1)} ms · RTT {jitPerf.rttMs.toFixed(1)} ms
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onUpdateNurbs({ reset: true })}
              className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" /> Reset
            </button>
            <button
              type="button"
              onClick={onExportCad}
              className="px-2.5 py-0.5 rounded bg-adriti-navy text-white dark:bg-sky-600 text-[10.5px] font-semibold"
            >
              Generate STEP AP242 &amp; IGES 5.3 CAD
            </button>
          </div>
        </div>

        {/* Law Selector Pills */}
        <div className="flex flex-wrap gap-1">
          {[
            { id: "pitch", label: "P(r)/D" },
            { id: "chord", label: "c(r)/D" },
            { id: "skew", label: "Skew θ_s" },
            { id: "rake", label: "Rake x/D" },
            { id: "thickness", label: "t_max/D" },
            { id: "camber", label: "f_0/c" },
            { id: "fillet", label: "Root Fillet R(ξ)" },
          ].map((b) => (
            <button
              key={b.id}
              type="button"
              onClick={() => setLaw(b.id as NurbsLawKey)}
              className={`px-2 py-0.5 rounded text-[10.5px] font-mono font-semibold border ${
                law === b.id
                  ? "bg-amber-500 text-slate-950 border-amber-500"
                  : "bg-[var(--bg-card)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              {b.label}
            </button>
          ))}
          {!isFillet && d2Curve && (
            <label className="ml-auto flex items-center gap-1 text-[10px] font-mono text-[var(--text-muted)] cursor-pointer">
              <input
                type="checkbox"
                checked={showCurvComb}
                onChange={(e) => setShowCurvComb(e.target.checked)}
                className="accent-sky-500"
              />
              <span>d²y/du² Comb</span>
            </label>
          )}
        </div>

        {/* SVG Rational NURBS Curve + Interactive Draggable Control Polygon */}
        <div className="h-[245px] w-full select-none">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            className={`w-full h-full ${dragCpIdx !== null ? "cursor-ns-resize" : ""}`}
            style={{ touchAction: "none" }}
            onPointerMove={handleSvgPointerMove}
            onPointerUp={commitActiveDrag}
            onPointerCancel={commitActiveDrag}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const yv = yMin + f * (yMax - yMin);
              const xv = xMin + f * (xMax - xMin);
              return (
                <g key={f}>
                  <line x1={PL} y1={mapY(yv)} x2={W - PR} y2={mapY(yv)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                  <text x={PL - 6} y={mapY(yv) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                    {Math.abs(yv) >= 10 ? yv.toFixed(1) : yv.toFixed(3)}
                  </text>
                  <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                  <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                    {xv.toFixed(2)}
                  </text>
                </g>
              );
            })}
            {yMin < 0 && yMax > 0 && (
              <line x1={PL} y1={mapY(0)} x2={W - PR} y2={mapY(0)} stroke="#94a3b8" strokeDasharray="3 3" strokeWidth={0.9} />
            )}
            <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

            {/* Curvature Comb Stems */}
            {!isFillet && showCurvComb && d2Curve && (() => {
              const maxD2 = Math.max(...d2Curve.map((v) => Math.abs(v)), 1e-6);
              return d2Curve.map((d2v, idx) => {
                if (idx % 2 !== 0) return null;
                const px = mapX(xCurve[idx]);
                const py = mapY(yCurve[idx]);
                const pyComb = py - (d2v / maxD2) * 24.0;
                return (
                  <line
                    key={`comb-${idx}`}
                    x1={px}
                    y1={py}
                    x2={px}
                    y2={pyComb}
                    stroke="#94a3b8"
                    strokeOpacity={0.65}
                    strokeWidth={1.0}
                  />
                );
              });
            })()}

            {/* Control Polygon Dashed Line + Nodes */}
            {!isFillet && ctrlPlotVals.length === nurbs.greville_r_over_R.length && (
              <>
                <polyline
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth={1.4}
                  strokeDasharray="4 3"
                  points={ctrlPlotVals
                    .map((cv, i) => `${mapX(nurbs.greville_r_over_R[i]).toFixed(1)},${mapY(cv).toFixed(1)}`)
                    .join(" ")}
                />
                {ctrlPlotVals.map((cv, i) => {
                  const pinnedZero = (law === "skew" || law === "rake") && i === 0;
                  const disabledRakeDuct = law === "rake" && nurbs.params.kaplan_duct;
                  const isLocked = pinnedZero || disabledRakeDuct;
                  const isDraggingThis = dragCpIdx === i;
                  return (
                    <g key={`cp-${i}`}>
                      <circle
                        data-testid={`nurbs-cp-${i}`}
                        cx={mapX(nurbs.greville_r_over_R[i])}
                        cy={mapY(cv)}
                        r={isDraggingThis ? 7.4 : 6.0}
                        fill={isLocked ? "#64748b" : isDraggingThis ? "#10b981" : "#f59e0b"}
                        stroke="#ffffff"
                        strokeWidth={1.6}
                        className={isLocked ? "cursor-not-allowed" : "cursor-ns-resize"}
                        onPointerDown={(e) => {
                          if (isLocked) return;
                          e.stopPropagation();
                          svgRef.current?.setPointerCapture?.(e.pointerId);
                          setDragCpIdx(i);
                        }}
                      />
                      <text
                        x={mapX(nurbs.greville_r_over_R[i])}
                        y={mapY(cv) - 8}
                        textAnchor="middle"
                        className="fill-amber-700 dark:fill-amber-300 text-[8.5px] font-mono font-bold pointer-events-none"
                      >
                        P{i}
                      </text>
                    </g>
                  );
                })}
              </>
            )}

            {/* Primary Evaluated NURBS Curve */}
            <polyline
              fill="none"
              stroke={isFillet ? "#0284c7" : activeMeta!.color}
              strokeWidth={2.4}
              points={yCurve.map((yv, i) => `${mapX(xCurve[i]).toFixed(1)},${mapY(yv).toFixed(1)}`).join(" ")}
            />
            {isFillet && yCurve2 && (
              <polyline
                fill="none"
                stroke="#0d9488"
                strokeWidth={2.0}
                strokeDasharray="5 3"
                points={yCurve2.map((yv, i) => `${mapX(xCurve[i]).toFixed(1)},${mapY(yv).toFixed(1)}`).join(" ")}
              />
            )}

            <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
              {isFillet ? "Normalized Root Chord Position ξ (0 = LE, 0.5 = Mid-Chord, 1 = TE)" : "Non-Dimensional Radius r / R"}
            </text>
            <text
              x={14}
              y={0.5 * (PT + H - PB)}
              textAnchor="middle"
              transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
              className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold"
            >
              {isFillet ? "Fillet Radius R(ξ) [mm]" : activeMeta!.label}
            </text>
          </svg>
        </div>

        {/* Precision Control-Point Sliders / Inputs (Live 3D Morph) */}
        {!isFillet ? (
          <div className="grid grid-cols-5 gap-1.5 pt-1">
            {ctrlVals.map((val, idx) => {
              const pinnedZero = (law === "skew" || law === "rake") && idx === 0;
              const disabledRakeDuct = law === "rake" && nurbs.params.kaplan_duct;
              const minEff = law === "skew" && nurbs.params.kaplan_duct ? -8.0 : activeMeta!.min;
              const maxEff = law === "skew" && nurbs.params.kaplan_duct ? 14.5 : activeMeta!.max;
              return (
                <div key={idx} className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-1.5 space-y-1">
                  <div className="flex justify-between text-[9.5px] font-mono text-[var(--text-muted)]">
                    <span className="font-bold text-amber-600 dark:text-amber-400">P{idx}</span>
                    <span>{nurbs.greville_r_over_R[idx]?.toFixed(2)}R</span>
                  </div>
                  <input
                    type="number"
                    disabled={pinnedZero || disabledRakeDuct}
                    step={activeMeta!.step}
                    min={minEff}
                    max={maxEff}
                    value={Number(val.toFixed(4))}
                    onChange={(e) => {
                      const nv = parseFloat(e.target.value);
                      if (Number.isFinite(nv)) handleCtrlChange(idx, nv);
                    }}
                    className="w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1 py-0.5 text-[10.5px] font-mono text-right disabled:opacity-45"
                  />
                  <input
                    type="range"
                    disabled={pinnedZero || disabledRakeDuct}
                    step={activeMeta!.step}
                    min={minEff}
                    max={maxEff}
                    value={Math.min(maxEff, Math.max(minEff, Number(val)))}
                    onPointerDown={() => setDragCpIdx(idx)}
                    onPointerUp={() => commitActiveDrag()}
                    onChange={(e) => {
                      const nv = parseFloat(e.target.value);
                      if (Number.isFinite(nv)) {
                        if (onJitDragNurbs) {
                          handleLiveJitDrag(idx, nv);
                        } else {
                          handleCtrlChange(idx, nv);
                        }
                      }
                    }}
                    className="w-full accent-amber-500 cursor-pointer h-1.5 disabled:opacity-35"
                  />
                </div>
              );
            })}
          </div>
        ) : (
          <div className="grid grid-cols-4 gap-1.5 pt-1">
            {[
              { k: "r_le_over_t", lbl: "LE r / t_root", val: fSpec.r_le_over_t, min: 0.12, max: 0.50 },
              { k: "r_mid_suction_over_t", lbl: "Suction Mid r/t", val: fSpec.r_mid_suction_over_t, min: 0.35, max: 1.05 },
              { k: "r_mid_pressure_over_t", lbl: "Press. Mid r/t", val: fSpec.r_mid_pressure_over_t, min: 0.30, max: 0.95 },
              { k: "r_te_over_t", lbl: "TE r / t_root", val: fSpec.r_te_over_t, min: 0.10, max: 0.45 },
            ].map((item) => (
              <div key={item.k} className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-1.5 space-y-1">
                <div className="text-[9.5px] font-mono text-[var(--text-muted)] truncate">{item.lbl}</div>
                <input
                  type="number"
                  step={0.02}
                  min={item.min}
                  max={item.max}
                  value={Number(item.val.toFixed(3))}
                  onChange={(e) => {
                    const nv = parseFloat(e.target.value);
                    if (Number.isFinite(nv)) {
                      onUpdateNurbs({ fillet: { [item.k]: nv } });
                    }
                  }}
                  className="w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1 py-0.5 text-[10.5px] font-mono text-right"
                />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

// ============================================================================
// 7. 2D Cylindrical Hydrofoil Section Stack & Expanded Blade Planform Drawing
// ============================================================================
export const FoilSectionStackChart: React.FC<{
  foilData?: FoilSection2DPayload | null;
}> = ({ foilData }) => {
  const [selIdx, setSelIdx] = useState<number>(3);

  if (!foilData?.available || !foilData.sections?.length) return null;

  const secs = foilData.sections;
  const plan = foilData.planform || [];
  const activeIdx = Math.min(Math.max(0, selIdx), secs.length - 1);
  const activeSec = secs[activeIdx];

  // Planform bounds
  const xPlanAll = plan.flatMap((p) => [p.x_le_over_R, p.x_te_over_R, 0]);
  const xPlanMin = Math.min(...xPlanAll, -0.35) - 0.08;
  const xPlanMax = Math.max(...xPlanAll, 0.35) + 0.08;
  const rMin = Math.max(0.1, foilData.hub_ratio - 0.04);
  const rMax = 1.04;

  const PW = 225,
    PH = 250;
  const mapPX = (x: number) => 28 + ((x - xPlanMin) / Math.max(xPlanMax - xPlanMin, 1e-6)) * (PW - 44);
  const mapPY = (r: number) => PH - 26 - ((r - rMin) / Math.max(rMax - rMin, 1e-6)) * (PH - 42);

  const planLoop =
    plan.length >= 2
      ? [
          ...plan.map((p) => `${mapPX(p.x_le_over_R).toFixed(1)},${mapPY(p.r_over_R).toFixed(1)}`),
          ...plan
            .slice()
            .reverse()
            .map((p) => `${mapPX(p.x_te_over_R).toFixed(1)},${mapPY(p.r_over_R).toFixed(1)}`),
        ].join(" ")
      : "";

  // Right SVG: Stacked cylindrical hydrofoil sections (normalized chord x/c in [-0.52..+0.52])
  const SW = 340,
    SH = 250;
  const mapSX = (xc: number) => 36 + ((xc + 0.54) / 1.08) * (SW - 56);

  return (
    <div
      data-help-id="s3_analytics_stations"
      data-help-label="Expanded Blade Outline & Cylindrical Hydrofoil Sections"
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm space-y-2"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-[12px] font-bold text-[var(--text-primary)]">
            Expanded Blade Outline &amp; Cylindrical Hydrofoil Sections ({foilData.foil_family?.replace(/_/g, " ") || "NACA 66"})
          </div>
          <div className="text-[10.5px] font-mono text-[var(--text-secondary)]">
            Selected r/R = {activeSec.r_over_R.toFixed(2)} · Chord = {activeSec.chord_mm.toFixed(1)} mm · Pitch φ ={" "}
            {activeSec.phi_deg.toFixed(1)}° · t/c = {(activeSec.t_over_c * 100).toFixed(2)}% · f/c ={" "}
            {(activeSec.f_over_c * 100).toFixed(2)}%
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {secs.map((s, idx) => (
            <button
              key={s.r_over_R}
              type="button"
              onClick={() => setSelIdx(idx)}
              className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold border ${
                idx === activeIdx
                  ? "bg-amber-500 text-slate-950 border-amber-500"
                  : "bg-[var(--bg-card)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              {s.r_over_R.toFixed(2)}R
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-2 items-center">
        {/* Left: Expanded Skewed Planform */}
        <div className="md:col-span-5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/45 p-1">
          <svg viewBox={`0 0 ${PW} ${PH}`} className="w-full h-[235px]">
            {/* Generator reference line x = 0 */}
            <line
              x1={mapPX(0)}
              y1={mapPY(rMin)}
              x2={mapPX(0)}
              y2={mapPY(1.0)}
              stroke="#94a3b8"
              strokeDasharray="3 3"
              strokeWidth={1}
            />
            {/* Hub line */}
            <line
              x1={18}
              y1={mapPY(foilData.hub_ratio)}
              x2={PW - 12}
              y2={mapPY(foilData.hub_ratio)}
              stroke="#64748b"
              strokeWidth={1.5}
            />
            {planLoop && (
              <polygon
                points={planLoop}
                fill="rgba(14, 165, 233, 0.16)"
                stroke="#0284c7"
                strokeWidth={1.8}
              />
            )}
            {/* Skew locus */}
            {plan.length >= 2 && (
              <polyline
                fill="none"
                stroke="#d97706"
                strokeDasharray="4 2"
                strokeWidth={1.3}
                points={plan.map((p) => `${mapPX(p.skew_over_R).toFixed(1)},${mapPY(p.r_over_R).toFixed(1)}`).join(" ")}
              />
            )}
            {/* Radial station cut lines */}
            {secs.map((s, idx) => {
              const py = mapPY(s.r_over_R);
              const isAct = idx === activeIdx;
              return (
                <g key={s.r_over_R} className="cursor-pointer" onClick={() => setSelIdx(idx)}>
                  <line
                    x1={22}
                    y1={py}
                    x2={PW - 14}
                    y2={py}
                    stroke={isAct ? "#f59e0b" : "#94a3b8"}
                    strokeOpacity={isAct ? 0.95 : 0.35}
                    strokeWidth={isAct ? 1.8 : 0.8}
                  />
                  <text x={22} y={py + 3} textAnchor="end" className="fill-slate-600 dark:fill-slate-400 text-[9.5px] font-mono">
                    {s.r_over_R.toFixed(1)}
                  </text>
                </g>
              );
            })}
            <text x={PW / 2} y={PH - 6} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10px] font-semibold">
              Expanded Outline (LE → TE / R)
            </text>
          </svg>
        </div>

        {/* Right: Cylindrical Hydrofoil Section Stack */}
        <div className="md:col-span-7 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/45 p-1">
          <svg viewBox={`0 0 ${SW} ${SH}`} className="w-full h-[235px]">
            {secs.map((s, idx) => {
              const isAct = idx === activeIdx;
              const rowY = SH - 26 - (idx / Math.max(secs.length - 1, 1)) * (SH - 54);
              // Exaggerate y/c vertically slightly (×220 px) so thin tip hydrofoils & root thickness taper are crystal-clear
              const yScale = 235;
              const upPts = s.x_up.map((xu, k) => `${mapSX(xu).toFixed(1)},${(rowY - (s.y_up[k] ?? 0) * yScale).toFixed(1)}`);
              const loPts = s.x_lo
                .slice()
                .reverse()
                .map((xl, kr) => {
                  const origK = s.x_lo.length - 1 - kr;
                  return `${mapSX(xl).toFixed(1)},${(rowY - (s.y_lo[origK] ?? 0) * yScale).toFixed(1)}`;
                });
              const polyPts = [...upPts, ...loPts].join(" ");
              return (
                <g key={s.r_over_R} className="cursor-pointer" onClick={() => setSelIdx(idx)}>
                  <line
                    x1={mapSX(-0.5)}
                    y1={rowY}
                    x2={mapSX(0.5)}
                    y2={rowY}
                    stroke="#94a3b8"
                    strokeDasharray="2 2"
                    strokeOpacity={0.45}
                    strokeWidth={0.8}
                  />
                  <polygon
                    points={polyPts}
                    fill={isAct ? "rgba(245, 158, 11, 0.28)" : "rgba(2, 132, 199, 0.14)"}
                    stroke={isAct ? "#d97706" : "#0284c7"}
                    strokeWidth={isAct ? 2.0 : 1.2}
                  />
                  <text
                    x={SW - 8}
                    y={rowY + 3}
                    textAnchor="end"
                    className={`text-[8.5px] font-mono ${isAct ? "fill-amber-700 dark:fill-amber-300 font-bold" : "fill-slate-600 dark:fill-slate-300"}`}
                  >
                    {s.r_over_R.toFixed(2)}R
                  </text>
                </g>
              );
            })}
            <text x={mapSX(-0.5)} y={13} textAnchor="start" className="fill-slate-600 dark:fill-slate-300 text-[8px] font-mono">
              LE (-0.5c)
            </text>
            <text x={mapSX(0.5)} y={13} textAnchor="end" className="fill-slate-600 dark:fill-slate-300 text-[8px] font-mono">
              TE (+0.5c)
            </text>
            <text x={SW / 2} y={SH - 6} textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-semibold">
              Stacked Cylindrical Foil Profiles (Hub → Tip)
            </text>
          </svg>
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// 11. Interactive 2D Polar Nominal / Effective Wake Disk & Harmonics Explorer
// ============================================================================
function wakeColorHex(t: number, diverging: boolean): string {
  const x = Math.max(0, Math.min(1, t));
  let r = 0,
    g = 0,
    b = 0;
  if (diverging) {
    if (x < 0.5) {
      const u = x / 0.5;
      r = 29 * (1 - u) + 241 * u;
      g = 78 * (1 - u) + 245 * u;
      b = 216 * (1 - u) + 249 * u;
    } else {
      const u = (x - 0.5) / 0.5;
      r = 241 * (1 - u) + 220 * u;
      g = 245 * (1 - u) + 38 * u;
      b = 249 * (1 - u) + 38 * u;
    }
  } else if (x < 0.25) {
    const u = x / 0.25;
    r = 20 * (1 - u) + 5 * u;
    g = 56 * (1 - u) + 173 * u;
    b = 140 * (1 - u) + 223 * u;
  } else if (x < 0.5) {
    const u = (x - 0.25) / 0.25;
    r = 5 * (1 - u) + 31 * u;
    g = 173 * (1 - u) + 199 * u;
    b = 223 * (1 - u) + 107 * u;
  } else if (x < 0.75) {
    const u = (x - 0.5) / 0.25;
    r = 31 * (1 - u) + 240 * u;
    g = 199 * (1 - u) + 158 * u;
    b = 107 * (1 - u) + 20 * u;
  } else {
    const u = (x - 0.75) / 0.25;
    r = 240 * (1 - u) + 219 * u;
    g = 158 * (1 - u) + 38 * u;
    b = 20 * (1 - u) + 38 * u;
  }
  return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
}

export const PolarWakeDiskChart: React.FC<{
  wakePolar: Record<string, any> | null;
  availableModes?: string[];
  onChangeMode?: (mode: "bare" | "selfprop") => void;
}> = ({ wakePolar, availableModes = [], onChangeMode }) => {
  const [field, setField] = useState<"wake" | "ua" | "ut">("wake");
  const [hoverCell, setHoverCell] = useState<{ ir: number; it: number } | null>(null);
  const [expanded, setExpanded] = useState(false);

  const hasValidData = Boolean(wakePolar && Array.isArray(wakePolar.r_over_R) && Array.isArray(wakePolar.theta_deg));
  const rNorm: number[] = hasValidData ? wakePolar!.r_over_R : [];
  const thDeg: number[] = hasValidData ? wakePolar!.theta_deg : [];
  const gridUa: Array<Array<number | null>> = hasValidData ? wakePolar!.grid_ua || [] : [];
  const gridUt: Array<Array<number | null>> = hasValidData ? wakePolar!.grid_ut || [] : [];
  const gridUr: Array<Array<number | null>> = hasValidData ? wakePolar!.grid_ur || [] : [];
  const isSp = Boolean(wakePolar?.mode === "selfprop");
  const canToggle = availableModes.includes("bare") && availableModes.includes("selfprop") && Boolean(onChangeMode);

  const { vals2D, lo, hi, diverging, unitLabel } = useMemo(() => {
    const nr = rNorm.length;
    const nt = thDeg.length;
    const mat: Array<Array<number | null>> = [];
    const fin: number[] = [];
    for (let ir = 0; ir < nr; ir++) {
      const row: Array<number | null> = [];
      for (let it = 0; it < nt; it++) {
        const ua = gridUa[ir]?.[it];
        const ut = gridUt[ir]?.[it];
        const v =
          field === "wake"
            ? ua !== null && ua !== undefined
              ? 1.0 - ua
              : null
            : field === "ua"
            ? ua ?? null
            : ut ?? null;
        row.push(v);
        if (v !== null && Number.isFinite(v)) fin.push(v);
      }
      mat.push(row);
    }
    if (!fin.length) {
      return { vals2D: mat, lo: 0, hi: 1, diverging: false, unitLabel: "w" };
    }
    fin.sort((a, b) => a - b);
    const p2 = fin[Math.floor(0.02 * (fin.length - 1))];
    const p98 = fin[Math.floor(0.98 * (fin.length - 1))];
    if (field === "ut" || (field === "wake" && isSp)) {
      const lim = Math.max(Math.abs(p2), Math.abs(p98), 0.08);
      return {
        vals2D: mat,
        lo: -lim,
        hi: lim,
        diverging: true,
        unitLabel: field === "ut" ? "u_t / V" : "1 − u_a / V",
      };
    }
    return {
      vals2D: mat,
      lo: Math.min(p2, field === "ua" ? 0.35 : 0.0),
      hi: Math.max(p98, p2 + 0.05),
      diverging: false,
      unitLabel: field === "ua" ? "u_a / V" : "w = 1 − u_a / V",
    };
  }, [rNorm, thDeg, gridUa, gridUt, field, isSp]);

  // SVG Polar layout (looking forward from astern: 0° = 12 o'clock TDC, +90° = Starboard right)
  const CX = 112,
    CY = 114,
    R_OUT = 88;
  const nr = rNorm.length;
  const nt = thDeg.length;
  const dth = (2.0 * Math.PI) / Math.max(nt, 1);

  // Circumferential 0.7R trace SVG (right side)
  const CW = 270,
    CH = 152,
    PL = 38,
    PR = 12,
    PT = 14,
    PB = 28;
  const circW: number[] = wakePolar?.circ_07R_w || [];
  const circUt: number[] = wakePolar?.circ_07R_ut || [];
  const harmonics: number[] = wakePolar?.harmonics_07R || [];
  const cAll = [...circW, ...circUt, 0];
  const cMin = Math.min(...cAll) - 0.06;
  const cMax = Math.max(...cAll) + 0.06;
  const mapCX = (deg: number) => PL + (deg / 360.0) * (CW - PL - PR);
  const mapCY = (v: number) => CH - PB - ((v - cMin) / Math.max(cMax - cMin, 1e-6)) * (CH - PT - PB);

  const wPath = circW
    .map((v, i) => `${i === 0 ? "M" : "L"}${mapCX(thDeg[i] ?? (i * 360) / circW.length).toFixed(1)},${mapCY(v).toFixed(1)}`)
    .join(" ");
  const utPath = circUt
    .map((v, i) => `${i === 0 ? "M" : "L"}${mapCX(thDeg[i] ?? (i * 360) / circUt.length).toFixed(1)},${mapCY(v).toFixed(1)}`)
    .join(" ");

  const hovInfo = useMemo(() => {
    if (!hoverCell || !hasValidData) return null;
    const { ir, it } = hoverCell;
    const ua = gridUa[ir]?.[it];
    const ut = gridUt[ir]?.[it];
    const ur = gridUr[ir]?.[it];
    if (ua === null || ua === undefined) return null;
    return {
      r: rNorm[ir],
      th: thDeg[it],
      w: 1.0 - ua,
      ua,
      ut: ut ?? 0,
      ur: ur ?? 0,
    };
  }, [hoverCell, hasValidData, gridUa, gridUt, gridUr, rNorm, thDeg]);

  if (!hasValidData || !wakePolar) {
    return null;
  }

  const renderWakeCard = (isFull: boolean) => (
    <div
      data-help-id="vp_flowfield_wakedisk"
      data-help-label="Stern Propeller Disk Polar Contours & 0.7R Harmonics"
      className={`rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-2 shadow-sm ${isFull ? "flex flex-col h-full overflow-auto" : ""}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-[12px] font-bold text-[var(--text-primary)]">
            Stern Propeller Disk Polar Contours &amp; 0.7R Harmonics
          </div>
          <div className="text-[10.5px] font-mono text-[var(--text-muted)]">
            D = {Number(wakePolar.D_m || 0).toFixed(4)} m · Mean u_a/V = {Number(wakePolar.ua_mean || 0).toFixed(3)} ·{" "}
            {isSp ? "Jet Δ(1−u_a/V)" : "w_nom"} = {Number(wakePolar.w_mean || 0).toFixed(3)} · |u_t|_max ={" "}
            {Number(wakePolar.ut_max || 0).toFixed(3)}V
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          {canToggle && (
            <div className="flex items-center rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
              <button
                type="button"
                onClick={() => onChangeMode?.("bare")}
                className={`px-2 py-0.5 rounded transition-colors ${
                  !isSp ? "bg-sky-600 text-white" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Bare (Nominal)
              </button>
              <button
                type="button"
                onClick={() => onChangeMode?.("selfprop")}
                className={`px-2 py-0.5 rounded transition-colors ${
                  isSp ? "bg-amber-500 text-slate-950 font-bold" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Self-Prop Disk
              </button>
            </div>
          )}
          <select
            aria-label="Wake disk field"
            value={field}
            onChange={(e) => setField(e.target.value as any)}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="wake">{isSp ? "Jet / Wake 1 − u_a/V" : "Wake w = 1 − u_a/V"}</option>
            <option value="ua">Axial u_a / V</option>
            <option value="ut">Swirl u_t / V</option>
          </select>
          <ChartExpandButton expanded={isFull} onToggle={() => setExpanded((v) => !v)} title="Stern Propeller Disk Polar Contours" />
        </div>
      </div>

      <div className={`grid grid-cols-1 xl:grid-cols-12 gap-2 items-center ${isFull ? "flex-1" : ""}`}>
        {/* Left: Polar Disk Annulus SVG */}
        <div className="xl:col-span-6 flex flex-col items-center">
          <svg viewBox="-32 0 288 248" className={`w-full ${isFull ? "max-w-[440px]" : "max-w-[320px]"} h-auto select-none`}>
            {rNorm.map((_, ir) => {
              const r0 = ir === 0 ? rNorm[0] * R_OUT : 0.5 * (rNorm[ir - 1] + rNorm[ir]) * R_OUT;
              const r1 = ir === nr - 1 ? R_OUT : 0.5 * (rNorm[ir] + rNorm[ir + 1]) * R_OUT;
              return thDeg.map((deg, it) => {
                const v = vals2D[ir]?.[it];
                if (v === null || v === undefined || !Number.isFinite(v)) return null;
                const a0 = (deg * Math.PI) / 180.0 - 0.52 * dth;
                const a1 = (deg * Math.PI) / 180.0 + 0.52 * dth;
                const x00 = CX + r0 * Math.sin(a0),
                  y00 = CY - r0 * Math.cos(a0);
                const x01 = CX + r0 * Math.sin(a1),
                  y01 = CY - r0 * Math.cos(a1);
                const x11 = CX + r1 * Math.sin(a1),
                  y11 = CY - r1 * Math.cos(a1);
                const x10 = CX + r1 * Math.sin(a0),
                  y10 = CY - r1 * Math.cos(a0);
                const t = (v - lo) / Math.max(hi - lo, 1e-6);
                return (
                  <path
                    key={`${ir}-${it}`}
                    d={`M${x00.toFixed(1)},${y00.toFixed(1)} L${x01.toFixed(1)},${y01.toFixed(1)} L${x11.toFixed(1)},${y11.toFixed(1)} L${x10.toFixed(1)},${y10.toFixed(1)} Z`}
                    fill={wakeColorHex(t, diverging)}
                    onMouseEnter={() => setHoverCell({ ir, it })}
                    onMouseLeave={() => setHoverCell(null)}
                  />
                );
              });
            })}

            {/* In-plane tangential/radial swirl arrows at 2 radial rings */}
            {[Math.floor(nr * 0.42), Math.floor(nr * 0.78)].map((ir) =>
              thDeg.map((deg, it) => {
                if (it % Math.max(1, Math.floor(nt / 16)) !== 0) return null;
                const ut = gridUt[ir]?.[it];
                const ur = gridUr[ir]?.[it] ?? 0;
                if (ut === null || ut === undefined) return null;
                const rad = (deg * Math.PI) / 180.0;
                const vy = ur * Math.sin(rad) + ut * Math.cos(rad);
                const vz = ur * Math.cos(rad) - ut * Math.sin(rad);
                const mag = Math.hypot(vy, vz);
                if (mag < 0.005) return null;
                const scale = 14.0 / Math.max(Number(wakePolar.ut_max || 0.1), 0.08);
                const px0 = CX + rNorm[ir] * R_OUT * Math.sin(rad);
                const py0 = CY - rNorm[ir] * R_OUT * Math.cos(rad);
                const dx = Math.max(-15, Math.min(15, vy * scale));
                const dy = Math.max(-15, Math.min(15, -vz * scale));
                return (
                  <g key={`q-${ir}-${it}`} pointerEvents="none">
                    <line x1={px0} y1={py0} x2={px0 + dx} y2={py0 + dy} stroke="#ffffff" strokeWidth={2.3} strokeOpacity={0.72} />
                    <line x1={px0} y1={py0} x2={px0 + dx} y2={py0 + dy} stroke="#0f172a" strokeWidth={1.2} strokeOpacity={0.95} />
                    <circle cx={px0 + dx} cy={py0 + dy} r={1.8} fill="#ffffff" fillOpacity={0.85} />
                    <circle cx={px0 + dx} cy={py0 + dy} r={1.25} fill="#0f172a" />
                  </g>
                );
              })
            )}

            {/* Hub, high-contrast 0.7R dashed ring & outer rim */}
            <circle cx={CX} cy={CY} r={rNorm[0] * R_OUT} fill="var(--bg-card)" stroke="#64748b" strokeWidth={1.3} />
            <circle cx={CX} cy={CY} r={0.7 * R_OUT} fill="none" stroke="#ffffff" strokeWidth={2.0} strokeOpacity={0.65} />
            <circle cx={CX} cy={CY} r={0.7 * R_OUT} fill="none" stroke="#0f172a" strokeWidth={1.15} strokeDasharray="3 2.5" opacity={0.92} />
            <circle cx={CX} cy={CY} r={R_OUT} fill="none" stroke="#64748b" strokeWidth={1.4} />
            <line x1={CX} y1={CY - R_OUT - 6} x2={CX} y2={CY - rNorm[0] * R_OUT} stroke="#f59e0b" strokeWidth={1.4} />
            <text x={CX} y={14} textAnchor="middle" className="fill-amber-600 dark:fill-amber-400 text-[9.5px] font-mono font-bold">
              0° TDC
            </text>
            <text x={CX + R_OUT + 6} y={CY + 3} textAnchor="start" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-mono">
              90° S
            </text>
            <text x={CX - R_OUT - 6} y={CY + 3} textAnchor="end" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-mono">
              270° P
            </text>
            <text x={CX} y={CY + R_OUT + 14} textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[9px] font-mono">
              180° KEEL (Looking Fwd)
            </text>
          </svg>
          <div className="flex items-center gap-1.5 text-[10px] font-mono text-[var(--text-secondary)]">
            <span>{lo.toFixed(2)}</span>
            <div
              className="w-24 h-2 rounded-full border border-[var(--border-subtle)]"
              style={{
                background: diverging
                  ? "linear-gradient(90deg, #1d4ed8 0%, #f1f5f9 50%, #dc2626 100%)"
                  : "linear-gradient(90deg, #14388c 0%, #05addf 28%, #1fc76b 55%, #f09e14 78%, #db2626 100%)",
              }}
            />
            <span>{hi.toFixed(2)}</span>
            <span className="text-[var(--text-muted)]">({unitLabel})</span>
          </div>
        </div>

        {/* Right: 0.7R Circumferential Trace + Wake Harmonics */}
        <div className="xl:col-span-6 space-y-2">
          <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-2">
            <div className="flex items-center justify-between text-[10.5px] font-semibold mb-1">
              <span className="text-[var(--text-primary)]">Circumferential 0.7R Ring (θ = 0°..360°)</span>
              <span className="font-mono text-[10px] inline-flex items-center gap-2">
                <span className="text-sky-600 dark:text-sky-400 inline-flex items-center gap-1"><LegendGlyph color="#0284c7" shape="circle" />1−u_a/V</span>
                <span className="text-amber-600 dark:text-amber-400 inline-flex items-center gap-1"><LegendGlyph color="#f59e0b" dash="5 3" shape="triangle" />u_t/V</span>
              </span>
            </div>
            <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full h-auto">
              {[0, 0.5, 1].map((f) => {
                const yv = cMin + f * (cMax - cMin);
                const py = mapCY(yv);
                return (
                  <g key={f}>
                    <line x1={PL} y1={py} x2={CW - PR} y2={py} stroke="#94a3b8" strokeOpacity={0.28} />
                    <text x={PL - 4} y={py + 3} textAnchor="end" className="fill-slate-600 dark:fill-slate-400 text-[9.5px] font-mono">
                      {yv.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              {cMin < 0 && cMax > 0 && (
                <line x1={PL} y1={mapCY(0)} x2={CW - PR} y2={mapCY(0)} stroke="#64748b" strokeDasharray="2 2" strokeWidth={0.9} />
              )}
              {[0, 90, 180, 270, 360].map((deg) => (
                <text key={deg} x={mapCX(deg)} y={CH - 6} textAnchor="middle" className="fill-slate-600 dark:fill-slate-400 text-[9.5px] font-mono">
                  {deg}°
                </text>
              ))}
              {wPath && <path d={wPath} fill="none" stroke="#0284c7" strokeWidth={1.85} />}
              {utPath && <path d={utPath} fill="none" stroke="#f59e0b" strokeWidth={1.6} strokeDasharray="5 3" />}
            </svg>
          </div>

          {harmonics.length > 0 && (
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-2 space-y-1">
              <div className="text-[10px] font-semibold text-[var(--text-primary)]">
                0.7R Axial Wake Fourier Harmonics |A_n| (n = 1..{harmonics.length})
              </div>
              <div className="grid grid-cols-5 gap-1 font-mono text-[9.5px]">
                {harmonics.map((amp, idx) => (
                  <div key={idx} className="rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] px-1.5 py-1 text-center">
                    <div className="text-[var(--text-muted)]">n={idx + 1}</div>
                    <div className="font-bold text-[var(--text-primary)]">{amp.toFixed(3)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="text-[10.5px] font-mono px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] truncate">
            {hovInfo
              ? `r/R=${hovInfo.r.toFixed(2)} · θ=${hovInfo.th.toFixed(0)}° · 1−u_a/V=${hovInfo.w.toFixed(3)} · u_a/V=${hovInfo.ua.toFixed(3)} · u_t/V=${hovInfo.ut.toFixed(3)}`
              : "Hover any sector on the polar disk to inspect local (r/R, θ, u_a/V, u_t/V)"}
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {renderWakeCard(false)}
      <ChartLightboxModal open={expanded} onClose={() => setExpanded(false)} title="Stern Propeller Disk Polar Contours & 0.7R Harmonics">
        {renderWakeCard(true)}
      </ChartLightboxModal>
    </>
  );
};

// ============================================================================
// 9. Controllable-Pitch Propeller (CPP) Combinator, Engine Envelope & Hub-Servo Charts
// ============================================================================
export interface CppModePoint {
  name: string;
  weight_pct: number;
  V_kn: number;
  rpm: number;
  delta_phi_deg: number;
  power_kW: number;
  sfoc_g_kwh: number;
  pto_rpm: number;
  pto_delta_phi_deg: number;
  pto_power_kW: number;
  fuel_saving_pct: number;
  within_envelope: boolean;
}

export interface NormalizedCppWorkflow {
  available: boolean;
  mission_profile: string;
  control_mode: string;
  scorecards: ScorecardTile[];
  combinator: {
    V_kn: number[];
    rpm_combinator: number[];
    delta_phi_combinator_deg: number[];
    P_D_combinator_kW: number[];
    sfoc_combinator_g_kwh: number[];
    rpm_pto: number[];
    delta_phi_pto_deg: number[];
    P_D_pto_kW: number[];
    mode_points: CppModePoint[];
    weighted_fuel_saving_pct: number;
    weighted_fuel_saving_kg_h: number;
  };
  engine: {
    P_mcr_kW: number;
    rpm_mcr: number;
    rpm_grid: number[];
    P_max_thermal_kW: number[];
    P_max_surge_kW: number[];
    P_max_allowed_kW: number[];
    P_prop_law_kW: number[];
  };
  spindle: {
    delta_phi_deg: number[];
    Q_total_Nm: number[];
    Q_hydro_Nm: number[];
    Q_cent_Nm: number[];
    Q_fric_Nm: number[];
    min_gap_mm: number[];
    clearance_threshold_mm: number;
    zero_pitch_offset_deg: number;
    min_gap_sweep_mm: number;
    zero_pitch_clear: boolean;
    collision_free: boolean;
    cylinder_bore_mm: number;
    oil_pressure_bar: number;
    swept_volume_L: number;
    solas_15s_hpu_kW: number;
    reversal_time_s: number;
    palm_diameter_mm: number;
    bolt_spec_label: string;
    bolt_safety_factor: number;
  };
}

function interp1dLinear(xs: number[], ys: number[], xQuery: number): number {
  if (!xs.length || !ys.length) return 0;
  if (xQuery <= xs[0]) return ys[0];
  const n = Math.min(xs.length, ys.length);
  if (xQuery >= xs[n - 1]) return ys[n - 1];
  for (let i = 0; i < n - 1; i++) {
    if (xQuery >= xs[i] && xQuery <= xs[i + 1]) {
      const span = Math.max(xs[i + 1] - xs[i], 1e-9);
      const t = (xQuery - xs[i]) / span;
      return ys[i] + t * (ys[i + 1] - ys[i]);
    }
  }
  return ys[n - 1];
}

export function normalizeCppWorkflow(
  rawWorkflow: Record<string, any> | null | undefined,
  rawCombinator?: Record<string, any> | null,
  bladeInputs?: Record<string, any>
): NormalizedCppWorkflow {
  const cw = rawWorkflow || {};
  const cc = rawCombinator || cw.cpp_combinator || {};
  const isAvailable = Boolean(
    cw.available || cw.enabled || cc.enabled || cw.combinator_sweep || cw.combinator_curve || cc.combinator
  );
  if (!isAvailable) {
    return {
      available: false,
      mission_profile: String(bladeInputs?.cpp_mission_profile || "commercial_multi"),
      control_mode: String(bladeInputs?.cpp_control_mode || "combinator"),
      scorecards: [],
      combinator: {
        V_kn: [],
        rpm_combinator: [],
        delta_phi_combinator_deg: [],
        P_D_combinator_kW: [],
        sfoc_combinator_g_kwh: [],
        rpm_pto: [],
        delta_phi_pto_deg: [],
        P_D_pto_kW: [],
        mode_points: [],
        weighted_fuel_saving_pct: 0,
        weighted_fuel_saving_kg_h: 0,
      },
      engine: {
        P_mcr_kW: 0,
        rpm_mcr: 120,
        rpm_grid: [],
        P_max_thermal_kW: [],
        P_max_surge_kW: [],
        P_max_allowed_kW: [],
        P_prop_law_kW: [],
      },
      spindle: {
        delta_phi_deg: [],
        Q_total_Nm: [],
        Q_hydro_Nm: [],
        Q_cent_Nm: [],
        Q_fric_Nm: [],
        min_gap_mm: [],
        clearance_threshold_mm: 10,
        zero_pitch_offset_deg: -25,
        min_gap_sweep_mm: 0,
        zero_pitch_clear: true,
        collision_free: true,
        cylinder_bore_mm: 0,
        oil_pressure_bar: 0,
        swept_volume_L: 0,
        solas_15s_hpu_kW: 0,
        reversal_time_s: 15,
        palm_diameter_mm: 0,
        bolt_spec_label: "—",
        bolt_safety_factor: 0,
      },
    };
  }

  const combSrc = cw.combinator_chart || cw.combinator_curve || cw.combinator_sweep || cw.combinator || cc.combinator || cw;
  const engSrc = cw.engine_diagram || cw.prime_mover || combSrc.engine_diagram || cc.combinator?.engine_diagram || cw;
  const spSrc = cw.spindle_clearance_chart || cw.spindle_clearance || cw.pitch_sweep || cw.spindle || cw;
  const servoSrc = cw.servo_bolt_sizing || cw.servo || cw.servo_sizing || cc.servo || spSrc;
  const colSrc = cw.collision_palm || cw.servo_bolt_sizing || cc.collision_palm || spSrc;
  const palmEnv = colSrc.palm_envelope || {};
  const palmBolts = colSrc.palm_bolts || servoSrc.palm_bolts || cw.palm_bolts || cw.servo_bolt_sizing || {};

  // 1. Combinator Sweep Arrays
  let V_kn: number[] = [];
  let rpm_combinator: number[] = [];
  let delta_phi_combinator_deg: number[] = [];
  let P_D_combinator_kW: number[] = [];
  let sfoc_combinator_g_kwh: number[] = [];
  let rpm_pto: number[] = [];
  let delta_phi_pto_deg: number[] = [];
  let P_D_pto_kW: number[] = [];

  if (Array.isArray(combSrc.V_kn) && combSrc.V_kn.length > 0) {
    V_kn = combSrc.V_kn.map(Number);
    rpm_combinator = (combSrc.rpm_combinator || combSrc.rpm_opt || []).map(Number);
    delta_phi_combinator_deg = (combSrc.delta_phi_combinator_deg || combSrc.delta_phi_deg || []).map(Number);
    P_D_combinator_kW = (combSrc.P_D_combinator_kW || combSrc.P_B_combinator_kW || combSrc.P_B_kW || []).map(Number);
    sfoc_combinator_g_kwh = (combSrc.sfoc_combinator_g_kwh || combSrc.sfoc_g_kwh || []).map(Number);
    const ptoScalar = Number(combSrc.rpm_design_pto || combSrc.pto_rpm_scalar || rpm_combinator[rpm_combinator.length - 1] || 120);
    rpm_pto = Array.isArray(combSrc.rpm_pto) ? combSrc.rpm_pto.map(Number) : V_kn.map(() => ptoScalar);
    delta_phi_pto_deg = (combSrc.delta_phi_pto_deg || combSrc.pto_delta_phi_deg || []).map(Number);
    P_D_pto_kW = (combSrc.P_D_pto_kW || combSrc.P_B_pto_kW || combSrc.pto_P_B_kW || []).map(Number);
  } else {
    const sweepRows: any[] = Array.isArray(combSrc)
      ? combSrc
      : Array.isArray(combSrc.combinator_sweep)
      ? combSrc.combinator_sweep
      : Array.isArray(cc.combinator?.combinator_sweep)
      ? cc.combinator.combinator_sweep
      : [];
    for (const r of sweepRows) {
      const vk = r.V_kn != null ? Number(r.V_kn) : Number(r.ship_speed_ms || 0) / 0.514444;
      V_kn.push(vk);
      rpm_combinator.push(Number(r.rpm_combinator ?? r.rpm_opt ?? 0));
      delta_phi_combinator_deg.push(Number(r.delta_phi_combinator_deg ?? r.delta_phi_deg ?? 0));
      P_D_combinator_kW.push(Number(r.P_D_combinator_kW ?? r.P_B_kW ?? 0));
      sfoc_combinator_g_kwh.push(Number(r.sfoc_combinator_g_kwh ?? r.sfoc_g_kwh ?? 170));
      rpm_pto.push(Number(r.rpm_pto ?? r.pto_rpm ?? 120));
      delta_phi_pto_deg.push(Number(r.delta_phi_pto_deg ?? r.pto_delta_phi_deg ?? 0));
      P_D_pto_kW.push(Number(r.P_D_pto_kW ?? r.pto_P_B_kW ?? 0));
    }
  }

  // Mission Mode Schedule Points
  const rawModes: any[] =
    cw.mode_points ||
    cw.mode_schedule ||
    combSrc.mode_points ||
    combSrc.modes_variable_rpm ||
    cc.combinator?.modes_variable_rpm ||
    [];
  const rawPtoModes: any[] = combSrc.modes_constant_rpm_pto || cc.combinator?.modes_constant_rpm_pto || [];
  const ptoRpmDefault = Number(combSrc.rpm_design_pto || cc.combinator?.rpm_design_pto || rpm_pto[0] || 120);

  const mode_points: CppModePoint[] = rawModes.map((m, idx) => {
    const pm = rawPtoModes[idx] || {};
    const wRaw = Number(m.weight_pct ?? m.weight ?? 0);
    const weight_pct = wRaw <= 1.01 && wRaw > 0 ? wRaw * 100 : wRaw;
    const vk = m.V_kn != null ? Number(m.V_kn) : m.ship_speed_kn != null ? Number(m.ship_speed_kn) : Number(m.ship_speed_ms || 0) / 0.514444;
    return {
      name: String(m.name || m.mode || `Mode ${idx + 1}`),
      weight_pct,
      V_kn: vk,
      rpm: Number(m.rpm ?? m.rpm_combinator ?? m.rpm_opt ?? 0),
      delta_phi_deg: Number(m.delta_phi_deg ?? m.delta_phi_combinator_deg ?? 0),
      power_kW: Number(m.P_B_kW ?? m.P_D_kW ?? m.P_D_combinator_kW ?? m.power_kW ?? 0),
      sfoc_g_kwh: Number(m.sfoc_g_kwh ?? m.sfoc_combinator_g_kwh ?? 170),
      pto_rpm: Number(m.rpm_pto ?? m.pto_rpm ?? pm.rpm_opt ?? ptoRpmDefault),
      pto_delta_phi_deg: Number(m.delta_phi_pto_deg ?? m.pto_delta_phi_deg ?? pm.delta_phi_deg ?? 0),
      pto_power_kW: Number(m.P_B_pto_kW ?? m.P_D_pto_kW ?? pm.P_B_kW ?? 0),
      fuel_saving_pct: Number(m.fuel_saving_pct ?? m.fuel_saving_var_vs_pto_pct ?? pm.fuel_saving_var_vs_pto_pct ?? 0),
      within_envelope: m.within_engine_envelope !== false && m.within_envelope !== false,
    };
  });

  const weighted_fuel_saving_pct = Number(
    cw.weighted_fuel_saving_pct ??
      combSrc.weighted_fuel_saving_pct ??
      cc.combinator?.weighted_fuel_saving_pct ??
      0
  );
  const weighted_fuel_saving_kg_h = Number(
    cw.weighted_fuel_saving_kg_h ??
      combSrc.weighted_fuel_saving_kg_h ??
      cc.combinator?.weighted_fuel_saving_kg_h ??
      0
  );

  // 2. Engine Load Diagram
  const P_mcr_kW = Number(engSrc.P_mcr_kW ?? (Number(engSrc.P_mcr_W || 0) * 1e-3) ?? 0);
  const rpm_mcr = Number(engSrc.prop_rpm_mcr ?? engSrc.rpm_mcr ?? 120);
  const nRelArr: number[] = Array.isArray(engSrc.n_rel_curve) ? engSrc.n_rel_curve.map(Number) : [];
  const rpm_grid: number[] = Array.isArray(engSrc.rpm_grid) && engSrc.rpm_grid.length > 0
    ? engSrc.rpm_grid.map(Number)
    : nRelArr.map((nr) => nr * rpm_mcr);
  const P_max_thermal_kW: number[] = (engSrc.P_max_thermal_kW || []).map(Number);
  const P_max_surge_kW: number[] = (engSrc.P_max_surge_kW || []).map(Number);
  const P_max_allowed_kW: number[] = (engSrc.P_max_allowed_kW || engSrc.P_max_envelope_kW || []).map(Number);
  const engMargin = Number(engSrc.engine_margin ?? 0.1);
  const P_prop_law_kW: number[] =
    Array.isArray(engSrc.P_prop_law_kW) && engSrc.P_prop_law_kW.length === rpm_grid.length
      ? engSrc.P_prop_law_kW.map(Number)
      : rpm_grid.map((r) => P_mcr_kW * (1 - engMargin) * Math.pow(Math.max(r / Math.max(rpm_mcr, 1e-6), 0), 3));

  // 3. Spindle Torque & 3D Inter-Blade Clearance Sweep
  const spAngles: number[] = (
    spSrc.delta_phi_deg ||
    servoSrc.delta_phi_deg ||
    servoSrc.angles_deg ||
    colSrc.sweep_delta_phi_deg ||
    []
  ).map(Number);
  const Q_hydro_Nm: number[] = (
    spSrc.Q_spindle_hydro_Nm ||
    servoSrc.Q_spindle_hydro_Nm ||
    servoSrc.Q_s_hydro_Nm ||
    servoSrc.one_blade?.Q_s_hydro_Nm ||
    []
  ).map(Number);
  const Q_cent_Nm: number[] = (
    spSrc.Q_spindle_cent_Nm ||
    servoSrc.Q_spindle_cent_Nm ||
    servoSrc.Q_s_cent_Nm ||
    servoSrc.one_blade?.Q_s_cent_Nm ||
    []
  ).map(Number);
  const Q_fric_Nm: number[] = (
    spSrc.Q_spindle_fric_Nm ||
    servoSrc.Q_spindle_fric_Nm ||
    servoSrc.Q_s_fric_Nm ||
    servoSrc.one_blade?.Q_s_fric_Nm ||
    []
  ).map(Number);
  const Q_total_Nm: number[] = (
    spSrc.Q_spindle_total_Nm ||
    servoSrc.Q_spindle_total_Nm ||
    servoSrc.Q_s_total_1b_Nm ||
    servoSrc.one_blade?.Q_s_total_peak_Nm ||
    []
  ).map(Number);

  const rawGapAngles: number[] = (colSrc.sweep_delta_phi_deg || colSrc.delta_phi_deg || spAngles).map(Number);
  const rawGapMm: number[] = (spSrc.min_gap_mm || colSrc.min_gap_mm || []).map(Number);
  const min_gap_mm: number[] =
    rawGapMm.length === spAngles.length
      ? rawGapMm
      : rawGapMm.length >= 2 && rawGapAngles.length === rawGapMm.length
      ? spAngles.map((a) => interp1dLinear(rawGapAngles, rawGapMm, a))
      : spAngles.map(() => Number(colSrc.min_gap_over_sweep_mm || 0));

  const clearance_threshold_mm = Number(colSrc.collision_clearance_threshold_mm ?? spSrc.clearance_threshold_mm ?? 12);
  const zero_pitch_offset_deg = Number(colSrc.zero_pitch_offset_deg ?? spSrc.zero_pitch_offset_deg ?? -24);
  const min_gap_sweep_mm = Number(
    colSrc.min_gap_over_sweep_mm ??
      spSrc.min_gap_over_sweep_mm ??
      (min_gap_mm.length ? Math.min(...min_gap_mm) : 0)
  );
  const zero_pitch_clear = colSrc.zero_pitch_passthrough_clear !== false;
  const collision_free = colSrc.collision_free_in_range !== false && colSrc.collision_free !== false;

  const cylinder_bore_mm = Number(servoSrc.cylinder_bore_mm ?? servoSrc.D_piston_mm ?? 0);
  const oil_pressure_bar = Number(servoSrc.oil_pressure_bar ?? servoSrc.peak_pressure_bar ?? 0);
  const swept_volume_L = Number(servoSrc.swept_volume_L ?? 0);
  const solas_15s_hpu_kW = Number(servoSrc.solas_15s_hpu_kW ?? servoSrc.hpu_motor_power_kW ?? 0);
  const reversal_time_s = Number(servoSrc.reversal_time_s ?? 15);
  const pumpFlowLpm = Number(servoSrc.pump_flow_rate_L_min ?? 0);

  const palm_diameter_mm = Number(
    servoSrc.palm_diameter_mm ??
      palmBolts.palm_diameter_mm ??
      (palmEnv.D_palm_m != null ? Number(palmEnv.D_palm_m) * 1000 : 0)
  );
  const bolt_spec_label = String(
    servoSrc.bolt_spec_label ||
      palmBolts.bolt_spec_label ||
      (palmBolts.n_bolts && palmBolts.bolt_size ? `${palmBolts.n_bolts} × ${palmBolts.bolt_size}` : "ISO 898-1")
  );
  const bolt_safety_factor = Number(
    servoSrc.bolt_safety_factor ?? palmBolts.bolt_safety_factor ?? palmBolts.SF_bolt ?? 0
  );

  const peakQ1b = Q_total_Nm.length ? Math.max(...Q_total_Nm.map((v) => Math.abs(v))) : 0;
  const zBlades = Number(servoSrc.all_blades_Z?.Z || bladeInputs?.Z || 5);
  const peakTorqueDisp =
    peakQ1b >= 500
      ? `${(peakQ1b * 1e-3).toFixed(1)} kN·m`
      : `${peakQ1b.toFixed(2)} N·m`;
  const totalTorqueSub =
    peakQ1b >= 500
      ? `${zBlades}×Blade = ${((peakQ1b * zBlades) * 1e-3).toFixed(1)} kN·m`
      : `${zBlades}×Blade = ${(peakQ1b * zBlades).toFixed(1)} N·m`;

  const scorecards: ScorecardTile[] =
    Array.isArray(cw.scorecards) && cw.scorecards.length >= 6
      ? cw.scorecards.map((sc: any) => ({
          ...sc,
          tone: sc.tone === "warn" || sc.tone === "bad" ? sc.tone : "good",
        }))
      : [
          {
            id: "cpp_fuel",
            label: "Combinator vs. PTO Fuel",
            value: `${weighted_fuel_saving_pct >= 0 ? "-" : "+"}${Math.abs(weighted_fuel_saving_pct).toFixed(1)}%`,
            sub:
              Math.abs(weighted_fuel_saving_kg_h) >= 0.1
                ? `${weighted_fuel_saving_kg_h >= 0 ? "-" : "+"}${Math.abs(weighted_fuel_saving_kg_h).toFixed(1)} kg/h mission avg`
                : "Variable-RPM vs Fixed PTO",
            tone: weighted_fuel_saving_pct >= 0 ? "good" : "warn",
          },
          {
            id: "cpp_gap",
            label: "Min 3D Blade Clearance",
            value: `${min_gap_sweep_mm.toFixed(1)} mm`,
            sub: collision_free && zero_pitch_clear ? "Zero-Pitch Pass Clear ✓" : "Check Astern Clearance",
            tone: collision_free && zero_pitch_clear ? "good" : "warn",
          },
          {
            id: "cpp_spindle",
            label: "Peak Spindle Torque",
            value: peakTorqueDisp,
            sub: totalTorqueSub,
            tone: "good",
          },
          {
            id: "cpp_servo",
            label: "Hub Servo Bore & Oil",
            value: `Ø${cylinder_bore_mm.toFixed(0)} mm · ${oil_pressure_bar.toFixed(0)} bar`,
            sub: servoSrc.piston_fits_in_hub !== false ? `Swept ${swept_volume_L.toFixed(2)} L · Fits Hub ✓` : `Swept ${swept_volume_L.toFixed(2)} L`,
            tone: servoSrc.piston_fits_in_hub !== false && servoSrc.pressure_within_limit !== false ? "good" : "warn",
          },
          {
            id: "cpp_hpu",
            label: `SOLAS ${reversal_time_s.toFixed(0)}s Astern HPU`,
            value: solas_15s_hpu_kW >= 0.5 ? `${solas_15s_hpu_kW.toFixed(1)} kW` : `${(solas_15s_hpu_kW * 1000).toFixed(0)} W`,
            sub: pumpFlowLpm > 0 ? `Flow ${pumpFlowLpm.toFixed(1)} L/min` : `Full Ahead → Astern`,
            tone: "good",
          },
          {
            id: "cpp_bolts",
            label: "ISO / DNV Hub-Palm Bolts",
            value: bolt_spec_label,
            sub: `SF ${bolt_safety_factor.toFixed(2)}${palm_diameter_mm > 0 ? ` · Palm Ø${palm_diameter_mm.toFixed(0)} mm` : ""}`,
            tone: bolt_safety_factor >= 2.0 ? "good" : "warn",
          },
        ];

  return {
    available: true,
    mission_profile: String(cw.mission_profile || bladeInputs?.cpp_mission_profile || "commercial_multi"),
    control_mode: String(cw.control_mode || bladeInputs?.cpp_control_mode || "combinator"),
    scorecards,
    combinator: {
      V_kn,
      rpm_combinator,
      delta_phi_combinator_deg,
      P_D_combinator_kW,
      sfoc_combinator_g_kwh,
      rpm_pto,
      delta_phi_pto_deg,
      P_D_pto_kW,
      mode_points,
      weighted_fuel_saving_pct,
      weighted_fuel_saving_kg_h,
    },
    engine: {
      P_mcr_kW,
      rpm_mcr,
      rpm_grid,
      P_max_thermal_kW,
      P_max_surge_kW,
      P_max_allowed_kW,
      P_prop_law_kW,
    },
    spindle: {
      delta_phi_deg: spAngles,
      Q_total_Nm,
      Q_hydro_Nm,
      Q_cent_Nm,
      Q_fric_Nm,
      min_gap_mm,
      clearance_threshold_mm,
      zero_pitch_offset_deg,
      min_gap_sweep_mm,
      zero_pitch_clear,
      collision_free,
      cylinder_bore_mm,
      oil_pressure_bar,
      swept_volume_L,
      solas_15s_hpu_kW,
      reversal_time_s,
      palm_diameter_mm,
      bolt_spec_label,
      bolt_safety_factor,
    },
  };
}

export const CppCombinatorChart: React.FC<{
  cpp: NormalizedCppWorkflow;
  pitchDeg: number;
  onSelectPitchDeg?: (deg: number) => void;
}> = ({ cpp, pitchDeg, onSelectPitchDeg }) => {
  const [metricView, setMetricView] = useState<"rpm_pitch" | "power_sfoc">("rpm_pitch");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const cb = cpp.combinator;
  const xs = cb.V_kn;
  if (xs.length < 2) return null;

  const W = 540,
    H = 270,
    PL = 58,
    PR = 56,
    PT = 20,
    PB = 38;

  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs, xMin + 0.5);
  const mapX = (v: number) => PL + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - PL - PR);

  // Left & Right Y ranges based on metricView
  const leftVals =
    metricView === "rpm_pitch"
      ? [...cb.rpm_combinator, ...cb.rpm_pto, ...cb.mode_points.map((m) => m.rpm)]
      : [...cb.P_D_combinator_kW, ...cb.P_D_pto_kW, ...cb.mode_points.map((m) => m.power_kW)];
  const rightVals =
    metricView === "rpm_pitch"
      ? [...cb.delta_phi_combinator_deg, ...cb.delta_phi_pto_deg, ...cb.mode_points.map((m) => m.delta_phi_deg)]
      : [...cb.sfoc_combinator_g_kwh, ...cb.mode_points.map((m) => m.sfoc_g_kwh)];

  const lMinRaw = Math.min(...leftVals.filter(Number.isFinite), 0);
  const lMaxRaw = Math.max(...leftVals.filter(Number.isFinite), 1);
  const lMin = Math.max(0, lMinRaw * 0.9);
  const lMax = lMaxRaw * 1.08;

  const rFin = rightVals.filter(Number.isFinite);
  const rMinRaw = rFin.length ? Math.min(...rFin) : -20;
  const rMaxRaw = rFin.length ? Math.max(...rFin) : 20;
  const rPad = Math.max((rMaxRaw - rMinRaw) * 0.14, 2.0);
  const rMin = rMinRaw - rPad;
  const rMax = rMaxRaw + rPad;

  const mapYL = (v: number) => H - PB - ((v - lMin) / Math.max(lMax - lMin, 1e-6)) * (H - PT - PB);
  const mapYR = (v: number) => H - PB - ((v - rMin) / Math.max(rMax - rMin, 1e-6)) * (H - PT - PB);

  const polyPts = (yArr: number[], mapper: (v: number) => number) =>
    yArr.map((v, i) => `${mapX(xs[i]).toFixed(1)},${mapper(v).toFixed(1)}`).join(" ");

  return (
    <div
      data-help-id="s3_cpp_combinator_servo"
      data-help-label="CPP Combinator vs. Constant-RPM PTO Schedule"
      className="flex flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm space-y-1.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[12px] font-bold text-[var(--text-primary)]">
          CPP Combinator Law vs. Constant-RPM PTO{" "}
          <span className="text-[10.5px] font-normal text-[var(--text-muted)]">(Click mode → 3D blade Δφ)</span>
        </div>
        <div className="flex items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded border border-[var(--border-subtle)] text-[10px] font-semibold">
          <button
            type="button"
            onClick={() => setMetricView("rpm_pitch")}
            className={`px-2 py-0.5 rounded ${
              metricView === "rpm_pitch" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-muted)]"
            }`}
          >
            RPM &amp; Pitch Δφ [°]
          </button>
          <button
            type="button"
            onClick={() => setMetricView("power_sfoc")}
            className={`px-2 py-0.5 rounded ${
              metricView === "power_sfoc" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-muted)]"
            }`}
          >
            Power [kW] &amp; SFOC
          </button>
        </div>
      </div>

      {/* Clickable Mission Mode Pills -> Live 3D Pitch Articulation */}
      {cb.mode_points.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          {cb.mode_points.map((m, i) => {
            const active = Math.abs(pitchDeg - m.delta_phi_deg) < 0.35;
            return (
              <button
                key={`${m.name}-${i}`}
                type="button"
                onClick={() => onSelectPitchDeg?.(Number(m.delta_phi_deg.toFixed(1)))}
                title={`Preview ${m.name} on 3D Rotor: V=${m.V_kn.toFixed(1)} kn, n=${m.rpm.toFixed(0)} RPM, Δφ=${m.delta_phi_deg >= 0 ? "+" : ""}${m.delta_phi_deg.toFixed(1)}°`}
                className={`px-2 py-0.5 rounded border text-[10px] font-mono font-semibold flex items-center gap-1 transition-colors ${
                  active
                    ? "bg-emerald-600 text-white border-emerald-500 shadow-xs"
                    : "bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <span className="font-sans font-bold">{m.name}</span>
                <span className="opacity-80">
                  ({m.V_kn.toFixed(1)}kn · {m.delta_phi_deg >= 0 ? "+" : ""}
                  {m.delta_phi_deg.toFixed(1)}°)
                </span>
              </button>
            );
          })}
          {Math.abs(pitchDeg) > 0.05 && (
            <button
              type="button"
              onClick={() => onSelectPitchDeg?.(0)}
              className="px-1.5 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-800 dark:text-amber-300 border border-amber-500/35 text-[10px] font-bold"
            >
              Reset Δφ=0°
            </button>
          )}
        </div>
      )}

      <div className="h-[230px] w-full">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full select-none"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const xv = xMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (xMax - xMin);
            let best = 0;
            let bestD = Infinity;
            for (let i = 0; i < xs.length; i++) {
              const d = Math.abs(xs[i] - xv);
              if (d < bestD) {
                bestD = d;
                best = i;
              }
            }
            setHoverIdx(best);
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const yl = lMin + u * (lMax - lMin);
            const yr = rMin + u * (rMax - rMin);
            const xv = xMin + u * (xMax - xMin);
            return (
              <g key={u}>
                <line x1={PL} y1={mapYL(yl)} x2={W - PR} y2={mapYL(yl)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapYL(yl) + 3.5} textAnchor="end" className="fill-sky-700 dark:fill-sky-300 text-[10px] font-mono">
                  {yl >= 100 ? yl.toFixed(0) : yl.toFixed(1)}
                </text>
                <text x={W - PR + 6} y={mapYL(yl) + 3.5} textAnchor="start" className="fill-emerald-700 dark:fill-emerald-300 text-[10px] font-mono">
                  {metricView === "rpm_pitch" ? `${yr >= 0 ? "+" : ""}${yr.toFixed(1)}°` : yr.toFixed(0)}
                </text>
                <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {xv.toFixed(1)}
                </text>
              </g>
            );
          })}

          {metricView === "rpm_pitch" && rMin < 0 && rMax > 0 && (
            <line x1={PL} y1={mapYR(0)} x2={W - PR} y2={mapYR(0)} stroke="#94a3b8" strokeDasharray="3 3" strokeWidth={0.8} />
          )}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {metricView === "rpm_pitch" ? (
            <>
              {cb.rpm_pto.length === xs.length && (
                <polyline fill="none" stroke="#94a3b8" strokeWidth={1.6} strokeDasharray="4 3" points={polyPts(cb.rpm_pto, mapYL)} />
              )}
              {cb.delta_phi_pto_deg.length === xs.length && (
                <polyline fill="none" stroke="#f59e0b" strokeWidth={1.7} strokeDasharray="5 3" points={polyPts(cb.delta_phi_pto_deg, mapYR)} />
              )}
              <polyline fill="none" stroke="#0284c7" strokeWidth={2.4} points={polyPts(cb.rpm_combinator, mapYL)} />
              <polyline fill="none" stroke="#10b981" strokeWidth={2.4} points={polyPts(cb.delta_phi_combinator_deg, mapYR)} />
              {cb.mode_points.map((m, idx) => (
                <g
                  key={`mp-${idx}`}
                  className="cursor-pointer"
                  onClick={() => onSelectPitchDeg?.(Number(m.delta_phi_deg.toFixed(1)))}
                >
                  <circle cx={mapX(m.V_kn)} cy={mapYL(m.rpm)} r={4.2} fill="#0284c7" stroke="#ffffff" strokeWidth={1.2} />
                  <circle cx={mapX(m.V_kn)} cy={mapYR(m.delta_phi_deg)} r={4.5} fill="#10b981" stroke="#ffffff" strokeWidth={1.2} />
                </g>
              ))}
            </>
          ) : (
            <>
              {cb.P_D_pto_kW.length === xs.length && (
                <polyline fill="none" stroke="#f59e0b" strokeWidth={1.8} strokeDasharray="5 3" points={polyPts(cb.P_D_pto_kW, mapYL)} />
              )}
              <polyline fill="none" stroke="#0284c7" strokeWidth={2.4} points={polyPts(cb.P_D_combinator_kW, mapYL)} />
              {cb.sfoc_combinator_g_kwh.length === xs.length && (
                <polyline fill="none" stroke="#10b981" strokeWidth={2.2} points={polyPts(cb.sfoc_combinator_g_kwh, mapYR)} />
              )}
              {cb.mode_points.map((m, idx) => (
                <g
                  key={`mpw-${idx}`}
                  className="cursor-pointer"
                  onClick={() => onSelectPitchDeg?.(Number(m.delta_phi_deg.toFixed(1)))}
                >
                  <circle cx={mapX(m.V_kn)} cy={mapYL(m.power_kW)} r={4.4} fill="#0284c7" stroke="#ffffff" strokeWidth={1.2} />
                </g>
              ))}
            </>
          )}

          {hoverIdx !== null && xs[hoverIdx] !== undefined && (
            <line
              x1={mapX(xs[hoverIdx])}
              y1={PT}
              x2={mapX(xs[hoverIdx])}
              y2={H - PB}
              stroke="#0ea5e9"
              strokeDasharray="3 2"
              strokeWidth={1.1}
            />
          )}

          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
            Ship Speed V_S [kn]
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-sky-600 dark:fill-sky-400 text-[10.5px] font-semibold"
          >
            {metricView === "rpm_pitch" ? "Shaft Speed [RPM]" : "Brake Power P_B [kW]"}
          </text>
          <text
            x={W - 10}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(90 ${W - 10} ${0.5 * (PT + H - PB)})`}
            className="fill-emerald-600 dark:fill-emerald-400 text-[10.5px] font-semibold"
          >
            {metricView === "rpm_pitch" ? "Pitch Offset Δφ [deg]" : "ISO 3046 SFOC [g/kWh]"}
          </text>
        </svg>
      </div>

      <div className="text-[10px] font-mono px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] truncate">
        {hoverIdx !== null && xs[hoverIdx] !== undefined
          ? `V_S=${xs[hoverIdx].toFixed(1)} kn · Comb: ${cb.rpm_combinator[hoverIdx]?.toFixed(1)} RPM, Δφ=${
              (cb.delta_phi_combinator_deg[hoverIdx] ?? 0) >= 0 ? "+" : ""
            }${(cb.delta_phi_combinator_deg[hoverIdx] ?? 0).toFixed(1)}°, ${(cb.P_D_combinator_kW[hoverIdx] ?? 0).toFixed(
              1
            )} kW (${(cb.sfoc_combinator_g_kwh[hoverIdx] ?? 0).toFixed(1)} g/kWh) · PTO: ${(
              cb.P_D_pto_kW[hoverIdx] ?? 0
            ).toFixed(1)} kW`
          : `Solid Sky/Emerald = Variable-RPM Combinator · Dashed Slate/Amber = Constant-RPM PTO (${(
              cb.rpm_pto[0] || 0
            ).toFixed(0)} RPM)`}
      </div>
    </div>
  );
};

export const CppEngineEnvelopeChart: React.FC<{ cpp: NormalizedCppWorkflow }> = ({ cpp }) => {
  const [hoverMode, setHoverMode] = useState<CppModePoint | null>(null);
  const eng = cpp.engine;
  const cb = cpp.combinator;
  if (eng.rpm_grid.length < 2) return null;

  const W = 540,
    H = 265,
    PL = 60,
    PR = 20,
    PT = 20,
    PB = 38;

  const allRpm = [...eng.rpm_grid, ...cb.rpm_combinator, ...cb.mode_points.map((m) => m.rpm)].filter(Number.isFinite);
  const allKw = [
    ...eng.P_max_thermal_kW,
    ...eng.P_max_allowed_kW,
    ...cb.P_D_combinator_kW,
    ...cb.mode_points.map((m) => m.power_kW),
    eng.P_mcr_kW,
  ].filter(Number.isFinite);

  const xMin = Math.max(0, Math.min(...allRpm) * 0.92);
  const xMax = Math.max(...allRpm) * 1.04;
  const yMin = 0;
  const yMax = Math.max(...allKw, 10) * 1.1;

  const mapX = (v: number) => PL + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - PT - PB);

  const poly = (xs: number[], ys: number[]) =>
    xs.map((x, i) => `${mapX(x).toFixed(1)},${mapY(ys[i] ?? 0).toFixed(1)}`).join(" ");

  const envAreaPts =
    eng.P_max_allowed_kW.length === eng.rpm_grid.length
      ? `${mapX(eng.rpm_grid[0]).toFixed(1)},${mapY(0).toFixed(1)} ` +
        poly(eng.rpm_grid, eng.P_max_allowed_kW) +
        ` ${mapX(eng.rpm_grid[eng.rpm_grid.length - 1]).toFixed(1)},${mapY(0).toFixed(1)}`
      : "";

  const allWithin = cb.mode_points.every((m) => m.within_envelope);

  return (
    <div
      data-help-id="s3_cpp_combinator_servo"
      data-help-label="Prime-Mover Engine Load Diagram"
      className="flex flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm space-y-1"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[12px] font-bold text-[var(--text-primary)]">
          Prime-Mover Load Diagram (MCR {eng.P_mcr_kW >= 10 ? `${eng.P_mcr_kW.toFixed(0)} kW` : `${eng.P_mcr_kW.toFixed(2)} kW`} @{" "}
          {eng.rpm_mcr.toFixed(0)} RPM)
        </div>
        <span
          className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold ${
            allWithin
              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
              : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
          }`}
        >
          {allWithin ? "ALL MODES IN ENVELOPE ✓" : "CHECK TORQUE MARGIN"}
        </span>
      </div>

      <div className="h-[225px] w-full">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-full select-none">
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const yv = yMin + u * (yMax - yMin);
            const xv = xMin + u * (xMax - xMin);
            return (
              <g key={u}>
                <line x1={PL} y1={mapY(yv)} x2={W - PR} y2={mapY(yv)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapY(yv) + 3.5} textAnchor="end" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {yv >= 100 ? yv.toFixed(0) : yv.toFixed(1)}
                </text>
                <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {xv.toFixed(0)}
                </text>
              </g>
            );
          })}

          {envAreaPts && <polygon points={envAreaPts} fill="rgba(16, 185, 129, 0.10)" />}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {eng.P_max_thermal_kW.length === eng.rpm_grid.length && (
            <polyline fill="none" stroke="#ef4444" strokeWidth={1.8} points={poly(eng.rpm_grid, eng.P_max_thermal_kW)} />
          )}
          {eng.P_max_surge_kW.length === eng.rpm_grid.length && (
            <polyline
              fill="none"
              stroke="#f97316"
              strokeWidth={1.5}
              strokeDasharray="4 3"
              points={poly(eng.rpm_grid, eng.P_max_surge_kW)}
            />
          )}
          {eng.P_max_allowed_kW.length === eng.rpm_grid.length && (
            <polyline
              fill="none"
              stroke="#10b981"
              strokeWidth={1.9}
              strokeDasharray="5 3"
              points={poly(eng.rpm_grid, eng.P_max_allowed_kW)}
            />
          )}
          {eng.P_prop_law_kW.length === eng.rpm_grid.length && (
            <polyline
              fill="none"
              stroke="#94a3b8"
              strokeWidth={1.4}
              strokeDasharray="2 2"
              points={poly(eng.rpm_grid, eng.P_prop_law_kW)}
            />
          )}
          {cb.rpm_combinator.length >= 2 && cb.P_D_combinator_kW.length === cb.rpm_combinator.length && (
            <polyline fill="none" stroke="#0284c7" strokeWidth={2.4} points={poly(cb.rpm_combinator, cb.P_D_combinator_kW)} />
          )}

          {cb.mode_points.map((m, idx) => (
            <g
              key={idx}
              onMouseEnter={() => setHoverMode(m)}
              onMouseLeave={() => setHoverMode(null)}
              className="cursor-pointer"
            >
              <circle
                cx={mapX(m.rpm)}
                cy={mapY(m.power_kW)}
                r={5}
                fill={m.within_envelope ? "#0ea5e9" : "#ef4444"}
                stroke="#ffffff"
                strokeWidth={1.4}
              />
            </g>
          ))}

          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
            Propeller Shaft Speed n [RPM]
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold"
          >
            Brake Power P_B [kW]
          </text>
        </svg>
      </div>

      <div className="text-[10px] font-mono px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] truncate">
        {hoverMode
          ? `${hoverMode.name} (wt ${hoverMode.weight_pct.toFixed(0)}%): n=${hoverMode.rpm.toFixed(1)} RPM · P_B=${hoverMode.power_kW.toFixed(
              1
            )} kW · Δφ=${hoverMode.delta_phi_deg >= 0 ? "+" : ""}${hoverMode.delta_phi_deg.toFixed(1)}° · SFOC=${hoverMode.sfoc_g_kwh.toFixed(
              1
            )} g/kWh`
          : "Red = Thermal BMEP Limit · Orange = Surge Limit · Dashed Green = Service Ceiling · Blue = Combinator"}
      </div>
    </div>
  );
};

export const CppSpindleClearanceChart: React.FC<{
  cpp: NormalizedCppWorkflow;
  pitchDeg: number;
  onSelectPitchDeg?: (deg: number) => void;
}> = ({ cpp, pitchDeg, onSelectPitchDeg }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const sp = cpp.spindle;
  const xs = sp.delta_phi_deg;
  if (xs.length < 2) return null;

  const peakAbsNm = Math.max(...sp.Q_total_Nm.map((v) => Math.abs(v)), 1);
  const useKnm = peakAbsNm >= 500;
  const qScale = useKnm ? 1e-3 : 1.0;
  const qUnit = useKnm ? "kN·m" : "N·m";

  const qTot = sp.Q_total_Nm.map((v) => v * qScale);
  const qHyd = sp.Q_hydro_Nm.map((v) => v * qScale);
  const qCnt = sp.Q_cent_Nm.map((v) => v * qScale);
  const qFrc = sp.Q_fric_Nm.map((v) => v * qScale);

  const W = 540,
    H = 265,
    PL = 58,
    PR = 56,
    PT = 20,
    PB = 38;

  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const allQ = [...qTot, ...qHyd, ...qCnt, ...qFrc, 0].filter(Number.isFinite);
  const qMin = Math.min(...allQ) * 1.1 - (useKnm ? 0.5 : 0.05);
  const qMax = Math.max(...allQ) * 1.12 + (useKnm ? 0.5 : 0.05);

  const gFin = [...sp.min_gap_mm, sp.clearance_threshold_mm, 0].filter(Number.isFinite);
  const gMin = 0;
  const gMax = Math.max(...gFin, 20) * 1.12;

  const mapX = (v: number) => PL + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - PL - PR);
  const mapYQ = (v: number) => H - PB - ((v - qMin) / Math.max(qMax - qMin, 1e-6)) * (H - PT - PB);
  const mapYG = (v: number) => H - PB - ((v - gMin) / Math.max(gMax - gMin, 1e-6)) * (H - PT - PB);

  const poly = (ys: number[], mapper: (v: number) => number) =>
    ys.map((y, i) => `${mapX(xs[i]).toFixed(1)},${mapper(y).toFixed(1)}`).join(" ");

  const clampedPitch = Math.max(xMin, Math.min(xMax, pitchDeg));

  return (
    <div
      data-help-id="s3_cpp_combinator_servo"
      data-help-label="Spindle Torque & 3D Inter-Blade Clearance vs. Pitch Travel"
      className="flex flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-sm space-y-1"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[12px] font-bold text-[var(--text-primary)]">
          Spindle Torque [{qUnit}] &amp; 3D Blade Clearance [mm] vs. Δφ{" "}
          <span className="text-[10.5px] font-normal text-[var(--text-muted)]">(Click chart → scrub 3D Δφ)</span>
        </div>
        <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[10px] font-bold">
          Active 3D Δφ = {pitchDeg >= 0 ? "+" : ""}
          {pitchDeg.toFixed(1)}°
        </span>
      </div>

      <div className="h-[225px] w-full">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-full select-none cursor-crosshair"
          onMouseLeave={() => setHoverIdx(null)}
          onClick={(e) => {
            if (!onSelectPitchDeg) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const deg = xMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (xMax - xMin);
            onSelectPitchDeg(Number(Math.max(xMin, Math.min(xMax, deg)).toFixed(1)));
          }}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * W;
            const xv = xMin + ((relX - PL) / Math.max(W - PL - PR, 1)) * (xMax - xMin);
            let best = 0;
            let bestD = Infinity;
            for (let i = 0; i < xs.length; i++) {
              const d = Math.abs(xs[i] - xv);
              if (d < bestD) {
                bestD = d;
                best = i;
              }
            }
            setHoverIdx(best);
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((u) => {
            const yq = qMin + u * (qMax - qMin);
            const yg = gMin + u * (gMax - gMin);
            const xv = xMin + u * (xMax - xMin);
            return (
              <g key={u}>
                <line x1={PL} y1={mapYQ(yq)} x2={W - PR} y2={mapYQ(yq)} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={PL - 6} y={mapYQ(yq) + 3.5} textAnchor="end" className="fill-sky-700 dark:fill-sky-300 text-[10px] font-mono">
                  {Math.abs(yq) >= 50 ? yq.toFixed(0) : yq.toFixed(1)}
                </text>
                <text x={W - PR + 6} y={mapYQ(yq) + 3.5} textAnchor="start" className="fill-emerald-700 dark:fill-emerald-300 text-[10px] font-mono">
                  {yg.toFixed(0)}
                </text>
                <line x1={mapX(xv)} y1={PT} x2={mapX(xv)} y2={H - PB} stroke="currentColor" className="text-slate-200 dark:text-slate-700/80" />
                <text x={mapX(xv)} y={H - PB + 14} textAnchor="middle" className="fill-slate-700 dark:fill-slate-200 text-[10px] font-mono">
                  {xv >= 0 ? `+${xv.toFixed(0)}°` : `${xv.toFixed(0)}°`}
                </text>
              </g>
            );
          })}

          {qMin < 0 && qMax > 0 && (
            <line x1={PL} y1={mapYQ(0)} x2={W - PR} y2={mapYQ(0)} stroke="#94a3b8" strokeDasharray="3 3" strokeWidth={0.85} />
          )}
          <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} fill="none" stroke="#64748b" />

          {/* Minimum Safe Clearance Threshold Line */}
          {sp.clearance_threshold_mm <= gMax && (
            <line
              x1={PL}
              y1={mapYG(sp.clearance_threshold_mm)}
              x2={W - PR}
              y2={mapYG(sp.clearance_threshold_mm)}
              stroke="#ef4444"
              strokeDasharray="4 3"
              strokeWidth={1.15}
            />
          )}

          {/* Zero-Pitch Pass-Through Vertical Reference */}
          {sp.zero_pitch_offset_deg >= xMin && sp.zero_pitch_offset_deg <= xMax && (
            <g>
              <line
                x1={mapX(sp.zero_pitch_offset_deg)}
                y1={PT}
                x2={mapX(sp.zero_pitch_offset_deg)}
                y2={H - PB}
                stroke="#f59e0b"
                strokeDasharray="3 3"
                strokeWidth={1.15}
              />
              <text
                x={mapX(sp.zero_pitch_offset_deg) + 3}
                y={PT + 10}
                className="fill-amber-600 dark:fill-amber-400 text-[8px] font-mono font-bold"
              >
                Zero-Pitch
              </text>
            </g>
          )}

          {/* Spindle Torque Curves (1-Blade) & 3D Inter-Blade Clearance */}
          {qHyd.length === xs.length && (
            <polyline fill="none" stroke="#0284c7" strokeWidth={1.7} strokeDasharray="4 2" points={poly(qHyd, mapYQ)} />
          )}
          {qCnt.length === xs.length && (
            <polyline fill="none" stroke="#a855f7" strokeWidth={1.7} strokeDasharray="3 2" points={poly(qCnt, mapYQ)} />
          )}
          {qTot.length === xs.length && (
            <polyline fill="none" stroke="#0ea5e9" strokeWidth={2.5} points={poly(qTot, mapYQ)} />
          )}
          {sp.min_gap_mm.length === xs.length && (
            <polyline fill="none" stroke="#10b981" strokeWidth={2.4} points={poly(sp.min_gap_mm, mapYG)} />
          )}

          {/* Live Current 3D Viewport Pitch Marker */}
          <g>
            <line
              x1={mapX(clampedPitch)}
              y1={PT}
              x2={mapX(clampedPitch)}
              y2={H - PB}
              stroke="#e11d48"
              strokeWidth={1.8}
            />
            <circle
              cx={mapX(clampedPitch)}
              cy={mapYG(interp1dLinear(xs, sp.min_gap_mm, clampedPitch))}
              r={4.2}
              fill="#10b981"
              stroke="#ffffff"
              strokeWidth={1.3}
            />
          </g>

          <text x={0.5 * (PL + W - PR)} y={H - 5} textAnchor="middle" className="fill-slate-700 dark:fill-slate-300 text-[10.5px] font-semibold">
            Blade Pitch Travel Offset Δφ [deg] (Astern ← 0° Design → Ahead)
          </text>
          <text
            x={14}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(-90 14 ${0.5 * (PT + H - PB)})`}
            className="fill-sky-600 dark:fill-sky-400 text-[10.5px] font-semibold"
          >
            1-Blade Spindle Torque [{qUnit}]
          </text>
          <text
            x={W - 10}
            y={0.5 * (PT + H - PB)}
            textAnchor="middle"
            transform={`rotate(90 ${W - 10} ${0.5 * (PT + H - PB)})`}
            className="fill-emerald-600 dark:fill-emerald-400 text-[10.5px] font-semibold"
          >
            3D Blade Gap [mm]
          </text>
        </svg>
      </div>

      <div className="text-[10px] font-mono px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] truncate">
        {hoverIdx !== null && xs[hoverIdx] !== undefined
          ? `Δφ=${xs[hoverIdx] >= 0 ? "+" : ""}${xs[hoverIdx].toFixed(1)}° · Q_tot=${qTot[hoverIdx]?.toFixed(
              2
            )} ${qUnit} (Q_hyd=${qHyd[hoverIdx]?.toFixed(2)}, Q_cent=${qCnt[hoverIdx]?.toFixed(
              2
            )}) · 3D Blade Gap=${sp.min_gap_mm[hoverIdx]?.toFixed(1)} mm`
          : `Blue = Peak Q_total · Dashed Cyan/Purple = Q_hydro / Q_cent · Emerald = 3D Inter-Blade Gap [mm] · Red Line = 3D Δφ`}
      </div>
    </div>
  );
};
