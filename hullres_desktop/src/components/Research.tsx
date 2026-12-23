import { Qualification } from "./Assurance";
import React, { useEffect, useRef, useState } from "react";
import { Activity, ChevronRight, ClipboardCheck, Compass, Download, History, Info, Layers, ListFilter, Play, RefreshCw, TriangleAlert } from "lucide-react";
import { StudioState } from "../types";
import { api, requestJson } from "../api/client";
import { resolveEffectiveScaleInfo } from "./ui/Primitives";
import "./Research.css";

export const fmt = (v: any) =>
  v == null || v === "" || !Number.isFinite(Number(v)) ? "—" : String(+Number(v).toPrecision(5));
export function exportCsv(name: string, data: any[][]) {
  const escape = (s: any) =>
    '"' +
    (typeof s === "string" && /^[=+@\-\t\r]/.test(s) ? "'" : "") +
    String(s ?? "").replaceAll('"', '""') +
    '"';
  const url = URL.createObjectURL(
    new Blob(["\ufeff" + data.map((row) => row.map(escape).join(",")).join("\r\n")], {
      type: "text/csv;charset=utf-8",
    }),
  );
  const link = document.createElement("a");
  link.download = name;
  link.href = url;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
const colors = ["#2275d4", "#d18936", "#149084", "#8561d2", "#a44d62"];
const seriesDashes = ["", "6 3", "2 2", "8 3 2 3", "10 3"];
const seriesShapes: Array<"circle" | "diamond" | "triangle" | "square" | "cross"> = [
  "circle",
  "diamond",
  "triangle",
  "square",
  "cross",
];

function renderLegendSwatch(idx: number, color: string) {
  const shape = seriesShapes[idx % seriesShapes.length];
  return (
    <svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true" style={{ display: "inline-block", verticalAlign: "middle", marginRight: 5 }}>
      {shape === "circle" && <circle cx={0} cy={0} r={4.2} fill={color} />}
      {shape === "diamond" && <polygon points="0,-5 5,0 0,5 -5,0" fill={color} />}
      {shape === "triangle" && <polygon points="0,-5 5,4.2 -5,4.2" fill={color} />}
      {shape === "square" && <rect x={-4} y={-4} width={8} height={8} fill={color} />}
      {shape === "cross" && <path d="M-4,-4 L4,4 M4,-4 L-4,4" stroke={color} strokeWidth={2.2} />}
    </svg>
  );
}

export function Chart({
  series,
  x,
  y,
  scatter = false,
  select,
  selected,
}: {
  series: { name: string; points: number[][] }[];
  x: string;
  y: string;
  scatter?: boolean;
  select?: (id: number) => void;
  selected?: number;
}) {
  const [hover, tip] = useState<number[] | null>(null);
  const all = series.flatMap((a) => a.points);
  if (!all.length) return <p>No valid observations.</p>;
  const xx = all.map((r) => r[0]),
    yy = all.map((r) => r[1]);
  const x0 = Math.min(...xx),
    x1 = Math.max(...xx),
    y0 = Math.min(...yy),
    y1 = Math.max(...yy);
  const px = (v: number) => (x1 === x0 ? 400 : 88 + (620 * (v - x0)) / (x1 - x0)),
    py = (v: number) => (y1 === y0 ? 148 : 254 - (200 * (v - y0)) / (y1 - y0));
  return (
    <div className="ms-chart">
      <div className="ms-legend">
        {series.map((a, i) => (
          <span key={i} hidden={a.points.length === 0}>
            {renderLegendSwatch(i, colors[i % 5])}
            {a.name}
          </span>
        ))}
        <b className="tabular-nums">{hover ? fmt(hover[0]) + "  /  " + fmt(hover[1]) : " "}</b>
      </div>
      <svg viewBox="0 0 770 310" role="img" aria-label={y + " by " + x} onMouseLeave={() => tip(null)}>
        <text x="14" y="21" fontWeight="600" fontSize="13">
          {y}
        </text>
        <text x="398" y="303" textAnchor="middle" fontWeight="600" fontSize="13">
          {x}
        </text>
        {Array.from({ length: 6 }, (_, i) => (
          <g key={i}>
            <path d={`M88 ${254 - 40 * i} H708 M${88 + 124 * i} 54 V254`} stroke="var(--line)" fill="none" />
            {(y1 !== y0 || i === 0) && (
              <text x={78} y={258 - 40 * i} textAnchor="end" fontSize="11.5">
                {fmt(y0 + ((y1 - y0) * i) / 5)}
              </text>
            )}
            {(x1 !== x0 || i === 0) && (
              <text x={88 + 124 * i} y={276} textAnchor="middle" fontSize="11.5">
                {fmt(x0 + ((x1 - x0) * i) / 5)}
              </text>
            )}
          </g>
        ))}
        {series.map(({ points }, i) => {
          const col = colors[i % 5];
          const shape = seriesShapes[i % seriesShapes.length];
          const dash = seriesDashes[i % seriesDashes.length];
          return (
            <g key={i} fill={col}>
              {!scatter && (
                <polyline
                  points={points.map((r) => px(r[0]) + "," + py(r[1])).join(" ")}
                  stroke={col}
                  strokeDasharray={dash || undefined}
                  fill="none"
                  strokeWidth={2.2}
                />
              )}
              {points.map((r, j) => {
                const cx = px(r[0]);
                const cy = py(r[1]);
                const rad = hover === r ? 6.5 : scatter || points.length === 1 ? 5.2 : 3.5;
                if (shape === "diamond") {
                  return (
                    <polygon
                      key={j}
                      points={`${cx},${cy - rad - 1} ${cx + rad + 1},${cy} ${cx},${cy + rad + 1} ${cx - rad - 1},${cy}`}
                      stroke="#ffffff"
                      strokeWidth={0.9}
                      onMouseEnter={() => tip(r)}
                      onClick={() => select?.(r[2])}
                    >
                      <title>{fmt(r[0]) + " / " + fmt(r[1])}</title>
                    </polygon>
                  );
                }
                if (shape === "triangle") {
                  return (
                    <polygon
                      key={j}
                      points={`${cx},${cy - rad - 1} ${cx + rad + 0.8},${cy + rad} ${cx - rad - 0.8},${cy + rad}`}
                      stroke="#ffffff"
                      strokeWidth={0.9}
                      onMouseEnter={() => tip(r)}
                      onClick={() => select?.(r[2])}
                    >
                      <title>{fmt(r[0]) + " / " + fmt(r[1])}</title>
                    </polygon>
                  );
                }
                if (shape === "square") {
                  return (
                    <rect
                      key={j}
                      x={cx - rad}
                      y={cy - rad}
                      width={rad * 2}
                      height={rad * 2}
                      stroke="#ffffff"
                      strokeWidth={0.9}
                      onMouseEnter={() => tip(r)}
                      onClick={() => select?.(r[2])}
                    >
                      <title>{fmt(r[0]) + " / " + fmt(r[1])}</title>
                    </rect>
                  );
                }
                return (
                  <circle
                    key={j}
                    cx={cx}
                    cy={cy}
                    r={rad}
                    stroke="#ffffff"
                    strokeWidth={0.9}
                    onMouseEnter={() => tip(r)}
                    onClick={() => select?.(r[2])}
                  >
                    <title>{fmt(r[0]) + " / " + fmt(r[1])}</title>
                  </circle>
                );
              })}
            </g>
          );
        })}
        {selected != null && all.filter((p) => p[2] === selected).map((p) => (
          <circle key={selected} cx={px(p[0])} cy={py(p[1])} r={10} fill="none" stroke="var(--ink)"
            strokeWidth={1.8} pointerEvents="none" />
        ))}
      </svg>
    </div>
  );
}
const kinds = {
  resistance: ["Resistance", "Speed · m/s", "Draft · m", "Empirical curve at the current geometric scale."],
  form: [
    "Hull form",
    "Length factor",
    "Beam factor",
    "Affine variation about the waterplane. Vertical scaling conserves volume. Recompute hydrostatics and effective power at the current speed.",
  ],
  design: [
    "Propeller design",
    "Pitch ratio",
    "Area ratio",
    "Wageningen B-series screening at fixed advance ratio J. Compares efficiency with thrust coefficient.",
  ],
  rating: [
    "Propeller rating",
    "Advance · m/s",
    "Shaft · rpm",
    "One fixed open-water curve. Torque and thrust are per shaft. Points outside the positive curve are rejected.",
  ],
  coupling: [
    "Self-propulsion",
    "Wake fraction",
    "Thrust deduction",
    "Solves thrust balance against empirical resistance at the current speed. Equal load per shaft.",
  ],
  waves: [
    "Sea spectrum",
    "Wave height Hs · m",
    "Peak period · s",
    "JONSWAP spectral moments describe incident waves. Ship motions require a response calculation.",
  ],
};
type Kind = keyof typeof kinds;
const secondaryAxis: Record<Kind, string> = {
  resistance: "Displacement · t",
  form: "KMT · m",
  design: "KT",
  rating: "Thrust · N",
  coupling: "Shaft · rpm",
  waves: "Zero-crossing period · s",
};
const methods = [
  ["lhs", "Latin hypercube"],
  ["factorial", "Full factorial"],
  ["sobol", "Sobol sequence"],
  ["morris", "Morris screening"],
  ["sensitivity", "Sobol sensitivity"],
  ["adaptive", "Adaptive · Gaussian process"],
];
const options: Record<string, string> = {
  blades: "Blade count",
  screws: "Shaft count",
  pitch: "Pitch ratio",
  area: "Area ratio",
  diameter: "Diameter · m",
  advance: "Advance ratio J",
  eta_r: "Relative rotative η",
  gamma: "JONSWAP γ",
};
type Row = {
  a: number;
  b: number;
  y: number | null;
  z: number | null;
  warnings: string[];
  pareto: boolean;
  eligible?: boolean;
  phase?: "initial" | "adaptive";
  role?: "fit" | "holdout" | "calibration" | "excluded";
  acquisition?: string;
  details: Record<string, number>;
};
type Study = {
  study_id: string;
  rows: Row[];
  axes: [string[], string[], number[]];
  request: any;
  fingerprint: string;
  failed: number;
  curve?: string;
  gp: {
    model?: string;
    fit?: number;
    holdout: number;
    calibration?: number;
    rmse: number;
    mae: number;
    coverage?: number | null;
    rmse_fraction?: number | null;
    interval_method?: string;
    prediction_enabled?: boolean;
    reason?: string;
    level?: number;
  } | null;
  advice?: {
    eligible: number;
    best_index: number | null;
    next: { a: number; b: number; reason: string } | null;
    message: string;
    warnings: string[];
  };
  sensitivity: Record<string, number[]>;
  path: string;
};
export function Explorer({ state: s, onError }: { state: StudioState; onError: (v: string) => void }) {
  const [history, list] = useState<
    { id: string; created: string; kind: Kind; method: string; points: number }[]
  >([]);
  const refresh = () =>
    requestJson<typeof history>("/api/studio/studies")
      .then(list)
      .catch((e) => onError(e.message));
  useEffect(() => {
    void refresh();
  }, [s.project.work_dir]);
  const deriveProjectTrialDefaults = (st: StudioState) => {
    const bIn: Record<string, any> = st.blade?.inputs || {};
    const bNurbs: Record<string, any> = (st.blade?.radial_nurbs?.params as Record<string, any> | undefined) || {};
    const bSum: Record<string, any> = ((st.blade as any)?.summary_metrics as Record<string, any> | undefined) || {};
    const propCfg: Record<string, any> = st.project?.cfg?.propeller || {};
    const hasBlade = Boolean(st.blade?.has_result || bIn.D_m || bNurbs.D_m);
    const zVal = Math.max(2, Math.round(Number(bIn.Z ?? bNurbs.Z ?? 4)));
    const dVal = Number(
      (
        Number(bIn.D_m ?? bNurbs.D_m ?? propCfg.diameter ?? 0.25) || 0.25
      ).toFixed(4)
    );
    const screwsVal = Math.max(
      1,
      Math.round(
        Number(
          bIn.n_propellers ??
            st.blade?.shaft_layout?.n_propellers ??
            (String(propCfg.arrangement || "single") === "twin" ? 2 : 1)
        )
      )
    );
    const pitchVal = Number(Number(bIn.pitch_07_over_D ?? bNurbs.pitch_07_over_D ?? 1.0).toFixed(4));
    const areaVal = Number(Number(bIn.expanded_area_ratio ?? bNurbs.expanded_area_ratio ?? 0.65).toFixed(4));
    const vRef = Number(st.hydro?.speed_ms || 0);
    const wRef = Number(bIn.wake_fraction_eff ?? 0.2);
    const rpmRef = Number(bIn.rpm ?? bSum.rpm ?? 0);
    const jCalc =
      vRef > 0 && dVal > 0 && rpmRef > 0
        ? (vRef * Math.max(0.1, 1 - wRef)) / ((rpmRef / 60) * dVal)
        : 0.65;
    const jVal = Number(
      Number(bSum.J_design ?? (Number.isFinite(jCalc) && jCalc > 0.05 ? jCalc : 0.65)).toFixed(3)
    );
    const gammaVal = Number(st.project?.cfg?.waves?.gamma ?? 3.3);
    return {
      hasBlade,
      rpmRef,
      settings: {
        blades: hasBlade ? zVal : 4,
        screws: screwsVal,
        pitch: hasBlade ? pitchVal : 1,
        area: hasBlade ? areaVal : 0.65,
        diameter: dVal,
        advance: jVal,
        eta_r: 1,
        gamma: gammaVal,
        curve: "series",
      },
    };
  };

  const baselineDefaults = deriveProjectTrialDefaults(s);
  const [k, kind] = useState<Kind>("resistance"),
    [method, change] = useState("lhs"),
    [seed, setSeed] = useState("42"),
    [budget, setBudget] = useState("16"),
    [limits, setLimits] = useState(["", ""]);
  const [result, set] = useState<Study | null>(null),
    [running, spin] = useState(false),
    [idx, select] = useState(0);
  const [settings, configure] = useState<Record<string, any>>(() => baselineDefaults.settings);
  const v = s.hydro.speed_ms || 1,
    t = s.hydro.draft || 0.1;
  const vaBase = Math.max(0.4, v * 0.8);
  const rpmCenter = baselineDefaults.rpmRef > 5 ? baselineDefaults.rpmRef : 650;
  const defaults = {
    resistance: [0.8 * v, 1.2 * v, 0.84 * t, Math.min(1.13 * t, (s.hydro.top_z - s.hydro.keel_z) * 0.99)],
    form: [0.96, 1.04, 0.96, 1.04],
    rating: [
      Math.max(0.2, 0.75 * vaBase),
      Math.max(0.8, 1.25 * vaBase),
      Math.max(10, Math.round(0.78 * rpmCenter)),
      Math.max(30, Math.round(1.22 * rpmCenter)),
    ],
    design: [0.8, 1.2, 0.5, 0.9],
    coupling: [0.1, 0.35, 0.05, 0.25],
    waves: [1, 4, 6, 12],
  };
  const formatDefaultBounds = (kindKey: Kind) => defaults[kindKey].map((val) => String(+val.toPrecision(5)));
  const [bounds, range] = useState<string[]>(() => formatDefaultBounds(k));
  const trialEditedRef = useRef(false);
  const projectSig = `${s.project.work_dir || ""}|${s.project.hull_path || ""}`;
  const prevProjectSigRef = useRef(projectSig);

  // Reset manual-override guard and clear stale experiment results when project/hull changes,
  // and reactively sync Fixed Trial Inputs + bounds to authoritative baselineDefaults whenever !trialEditedRef.current.
  useEffect(() => {
    const projectChanged = prevProjectSigRef.current !== projectSig;
    if (projectChanged) {
      prevProjectSigRef.current = projectSig;
      trialEditedRef.current = false;
      set(null);
    }
    if (projectChanged || !trialEditedRef.current) {
      configure(baselineDefaults.settings);
      range(formatDefaultBounds(k));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    projectSig,
    baselineDefaults.hasBlade,
    baselineDefaults.settings.blades,
    baselineDefaults.settings.diameter,
    baselineDefaults.settings.screws,
    baselineDefaults.settings.pitch,
    baselineDefaults.settings.area,
    baselineDefaults.settings.advance,
    baselineDefaults.settings.gamma,
    v,
    t,
    rpmCenter,
  ]);
  const parsedBounds = bounds.map((b) => {
    const trimmed = b.trim();
    return trimmed === "" ? NaN : Number(trimmed);
  });
  const trimmedLimits = [limits[0].trim(), limits[1].trim()];
  const cap = ["form", "resistance"].includes(k) ? 32 : 128;
  const invalid =
    !budget.trim() || !Number.isInteger(+budget) || +budget < 8 || +budget > cap ? "Use a point budget of 8–" + cap + "." :
    !seed.trim() || !Number.isInteger(+seed) || +seed < 0 || +seed > 2147483646 ? "Use a whole seed between 0 and 2147483646." :
    trimmedLimits.some((val) => val !== "" && !Number.isFinite(Number(val))) ||
    (trimmedLimits[0] !== "" && trimmedLimits[1] !== "" && Number(trimmedLimits[0]) > Number(trimmedLimits[1]))
      ? "The minimum must be at or below the maximum." :
    parsedBounds.some((val) => !Number.isFinite(val)) || parsedBounds[0] >= parsedBounds[1] || parsedBounds[2] >= parsedBounds[3]
      ? "Each lower bound must be below its upper bound." : "";
  const launch = async () => {
    if (running || invalid) return;
    spin(true);
    onError("");
    try {
      const r = await requestJson<Study>("/api/studio/explore", {
        method: "POST",
        body: JSON.stringify({
          kind: k,
          method,
          budget: Number(budget),
          seed: Number(seed),
          secondary_min: trimmedLimits[0] === "" ? null : Number(trimmedLimits[0]),
          secondary_max: trimmedLimits[1] === "" ? null : Number(trimmedLimits[1]),
          settings,
          lower: [parsedBounds[0], parsedBounds[2]],
          upper: [parsedBounds[1], parsedBounds[3]],
        }),
      });
      set(r);
      select(r.advice?.best_index ?? 0);
      void refresh();
    } catch (e: any) {
      onError(e.message);
    } finally {
      spin(false);
    }
  };
  const reopen = async (id: string) => {
    if (!id) return;
    spin(true);
    onError("");
    try {
      const r = await requestJson<Study>("/api/studio/studies/" + id);
      const q = r.request;
      kind(q.kind);
      change(q.method);
      range([String(q.lower[0]), String(q.upper[0]), String(q.lower[1]), String(q.upper[1])]);
      setSeed(String(q.seed));
      setBudget(String(q.budget));
      setLimits([String(q.secondary_min ?? ""), String(q.secondary_max ?? "")]);
      trialEditedRef.current = true;
      configure(q.settings);
      set(r);
      select(r.advice?.best_index ?? 0);
    } catch (e: any) {
      onError(e.message);
    } finally {
      spin(false);
    }
  };
  const fixed = ["rating", "coupling"].includes(k),
    fields =
      k === "design"
        ? ["blades", "advance"]
        : k === "waves"
          ? ["gamma"]
          : fixed
            ? [
                "diameter",
                ...(settings.curve === "series" ? ["blades", "pitch", "area"] : []),
                ...(k === "coupling" ? ["screws", "eta_r"] : []),
              ]
            : [];
  const row = result?.rows[idx];
  const budgetNum = Math.max(8, Math.min(cap, Number.isFinite(+budget) ? Math.floor(+budget) : 16));
  const plannedPoints = method === "factorial" ? Math.pow(Math.max(2, Math.floor(Math.sqrt(budgetNum))), 2) : budgetNum;
  const estRuntime = plannedPoints <= 32 ? "< 2 s (local analytical screening)" : "~2–5 s (local analytical screening)";

  const totalTrials = result?.rows.length || 0;
  const rejectedCount = result ? result.rows.filter((r) => r.y == null).length : 0;
  const reviewCount = result ? result.rows.filter((r) => r.y != null && r.warnings.length > 0).length : 0;
  const outsideLimitsCount = result ? result.rows.filter((r) => r.y != null && r.warnings.length === 0 && r.eligible === false).length : 0;
  const eligibleCount = result ? result.rows.filter((r) => r.y != null && r.warnings.length === 0 && r.eligible !== false).length : 0;
  const flaggedRows = result
    ? result.rows
        .map((r, i) => ({ row: r, index: i }))
        .filter(({ row: r }) => r.y == null || r.warnings.length > 0 || r.eligible === false)
    : [];

  const effScale = resolveEffectiveScaleInfo(s);
  const scaleLabel = effScale.isFullScaleShip
    ? "Full Ship (1:1)"
    : `Model Scale (1:${Number(effScale.activeScaleRatio).toFixed(2).replace(/\.?0+$/, "")})`;
  const cfdHeadline = s.cfd_results?.headline;
  const cfdVerified = Boolean((s.cfd_results as any)?.verified ?? (s.cfd_results?.available && !s.provenance?.stages?.towed_cfd?.stale));
  const bareHullStatus = cfdHeadline?.R_T_N != null
    ? `Holtrop Surrogate Basis (Project CFD Ref: ${cfdVerified ? "Current" : "Stale"} R_T = ${Number(cfdHeadline.R_T_N).toFixed(2)} N)`
    : `Holtrop Empirical Surrogate · V = ${(s.hydro.speed_ms || 0).toFixed(2)} m/s (${(s.hydro.speed_kn || 0).toFixed(2)} kn)`;

  const baseTrialSettings = baselineDefaults.settings;
  const trialMismatches: Array<{ field: string; label: string; trialVal: string; baseVal: string }> = [];
  const checkTrialMismatch = (fieldKey: string, label: string, tol: number, fmtFn: (n: number) => string) => {
    if (!fields.includes(fieldKey)) return;
    const tv = Number(settings[fieldKey]);
    const bv = Number((baseTrialSettings as any)[fieldKey]);
    if (Number.isFinite(tv) && Number.isFinite(bv) && Math.abs(tv - bv) > tol) {
      trialMismatches.push({
        field: fieldKey,
        label,
        trialVal: fmtFn(tv),
        baseVal: fmtFn(bv),
      });
    }
  };
  checkTrialMismatch("blades", "Blades Z", 0.1, (n) => `${Math.round(n)}`);
  checkTrialMismatch("diameter", "Diameter D", 1e-3, (n) => `${n.toFixed(3)} m`);
  checkTrialMismatch("screws", "Shafts", 0.1, (n) => `${Math.round(n)}`);
  checkTrialMismatch("pitch", "P/D (0.7R)", 5e-3, (n) => n.toFixed(3));
  checkTrialMismatch("area", "AE/A0", 5e-3, (n) => n.toFixed(3));
  checkTrialMismatch("advance", "Advance J", 5e-3, (n) => n.toFixed(3));
  checkTrialMismatch("gamma", "JONSWAP γ", 1e-2, (n) => n.toFixed(2));
  const mismatchByField = Object.fromEntries(trialMismatches.map((m) => [m.field, m]));

  const fixedBaselineRows: Array<{ label: string; value: string; source: string }> = [
    {
      label: "Active Scale",
      value: scaleLabel,
      source: "Hull → Hull surface",
    },
    {
      label: "Design Speed V",
      value: `${(s.hydro.speed_ms || 0).toFixed(2)} m/s (${(s.hydro.speed_kn || 0).toFixed(2)} kn, Fn ${(s.hydro.froude || 0).toFixed(3)})`,
      source: "Hull → Flow direction",
    },
    {
      label: "Active Draft T",
      value: `${(s.hydro.draft || 0).toFixed(3)} m`,
      source: "Hull → Waterplane",
    },
  ];
  if (k === "coupling") {
    fixedBaselineRows.push({
      label: "Explorer Resistance Basis",
      value: bareHullStatus,
      source: "Local Surrogate (Not VOF)",
    });
  }
  if (k === "design" || k === "rating" || k === "coupling") {
    fixedBaselineRows.push({
      label: "Authoritative Propulsor",
      value: baselineDefaults.hasBlade
        ? `${baseTrialSettings.blades} blades · D=${Number(baseTrialSettings.diameter).toFixed(3)} m · ${baseTrialSettings.screws} shaft(s)`
        : "No synthesized blade yet (using screening defaults)",
      source: "Propulsor → Setup",
    });
  }

  const disciplineNotes: Record<Kind, { summary: string; points: string[] }> = {
    resistance: {
      summary: "Empirical Holtrop–Mennen speed & draught sweep at current geometric scale (not 3D VOF CFD).",
      points: [
        "Varied bounds sweep model/ship speed V [m/s] and draught T [m] around the current floating attitude.",
        "Fixed inputs hold hull length, beam, and displacement-draft relationship from Hull → Waterplane.",
      ],
    },
    form: {
      summary: "Affine hull-form perturbation around the active baseline (1.0 = unscaled baseline).",
      points: [
        "1.0 = current baseline hull; factors act as fractional % adjustments (e.g., 0.96–1.04 = −4% to +4%).",
        "Volume-conserving assumption: vertical depth/draught scales inversely to preserve displacement Δ when L and B vary.",
        "KMT [m] reports transverse metacentric height above keel so stability margin can be screened alongside resistance.",
      ],
    },
    design: {
      summary: "Wageningen B-series propeller geometry screening at fixed advance ratio J (leaves Design → Propulsor baseline untouched).",
      points: [
        "Varied bounds sweep Pitch ratio P/D and Blade Area ratio AE/A0; Fixed inputs hold Blade count and Advance ratio J.",
        "KT = T / (ρ·n²·D⁴) is the non-dimensional thrust coefficient; use Minimum KT to filter under-loaded points.",
        "Design screening explores B-series trade-offs; Off-design rating uses Propeller rating; Baseline editing stays in Design → Propulsor.",
      ],
    },
    rating: {
      summary: "Off-design operating-point rating on a single fixed open-water curve (per-shaft thrust & torque).",
      points: [
        "Varied bounds sweep Advance speed Va [m/s] and Shaft speed n [rpm] against one fixed open-water curve (B-series or Project curve).",
        "Thrust [N] and torque are computed per shaft; operating points outside the positive KT curve are rejected.",
        "Use Propeller design for geometric P/D & AE/A0 screening, or Design → Propulsor to edit your baseline 3D blade.",
      ],
    },
    coupling: {
      summary: "Analytical thrust-balance screening across wake fraction (w) and thrust deduction (t).",
      points: [
        `Bare-hull resistance status: ${bareHullStatus}.`,
        `Speed held at ${(s.hydro.speed_ms || 0).toFixed(2)} m/s (${(s.hydro.speed_kn || 0).toFixed(2)} kn); equal thrust/torque assumed per shaft (${settings.screws} shaft(s), η_R=${settings.eta_r}).`,
      ],
    },
    waves: {
      summary: "JONSWAP incident wave spectrum screening over significant wave height Hs and peak period Tp.",
      points: [
        `Hs = significant wave height [m]; γ = JONSWAP peak enhancement factor (currently ${settings.gamma}; 3.3 = fetch-limited sea, 1.0 = Pierson–Moskowitz).`,
        "Important: JONSWAP spectral moments & incident-wave bending-moment proxies describe the incident sea state ONLY — they are NOT ship-motion / RAO responses (run Ship dynamics → Seakeeping for 6-DOF motion RAOs).",
      ],
    },
  };

  const methodGuide: Array<{ id: string; name: string; bestFor: string; rule: string; detail: string }> = [
    {
      id: "lhs",
      name: "Latin hypercube",
      bestFor: "General 2D space-filling screening",
      rule: "Exact point budget",
      detail: "Stratifies each input range into equally sized intervals so no cluster is missed.",
    },
    {
      id: "factorial",
      name: "Full factorial",
      bestFor: "Systematic grid maps & interaction checks",
      rule: "Largest square grid ≤ budget",
      detail: "Tests every combination on a uniform N×N grid within your budget.",
    },
    {
      id: "sobol",
      name: "Sobol sequence",
      bestFor: "Quasi-random low-discrepancy coverage",
      rule: "Power-of-two progression",
      detail: "Space-filling, scrambled sequence that avoids grid aliasing.",
    },
    {
      id: "morris",
      name: "Morris screening",
      bestFor: "Ranking which input drives outputs most",
      rule: "One-at-a-time trajectories",
      detail: "Ranks inputs by mean absolute elementary effects across the domain.",
    },
    {
      id: "sensitivity",
      name: "Sobol sensitivity",
      bestFor: "First-order & total variance decomposition",
      rule: "Paired Saltelli matrices (use ≥ 32 pts)",
      detail: "Estimates main and interaction effects; small budgets can give noisy indices.",
    },
    {
      id: "adaptive",
      name: "Adaptive · Gaussian process",
      bestFor: "Finding Pareto optimum + interpolation",
      rule: "Initial LHS + GP acquisition",
      detail: "Fits a Matérn surrogate with calibrated holdout intervals while respecting secondary limits.",
    },
  ];
  const activeMethodInfo = methodGuide.find((mg) => mg.id === method) || methodGuide[0];
  return (
    <div className="ms-lab">
      <aside className="ms-study-options">
        <div className="ms-title">
          <Compass />
          Design Explorer
        </div>
        <div className="ms-study-inputs">
        {history.length > 0 && (
          <div className="ms-history">
            <select
              aria-label="Study history"
              value={result?.study_id || ""}
              disabled={running}
              onChange={(e) => void reopen(e.target.value)}
            >
              <option value="">Saved experiments</option>
              {history.map((entry) => (
                <option key={entry.id} value={entry.id}>
                  {new Date(entry.created).toLocaleString()} · {kinds[entry.kind][0]} · {entry.method} (
                  {entry.points})
                </option>
              ))}
            </select>
          </div>
        )}
        <fieldset disabled={running} onChange={() => set(null)}>
          <h4>1 · Experiment &amp; Sampling</h4>
          <select
            aria-label="Discipline"
            value={k}
            onChange={(e) => {
              const a = e.target.value as Kind;
              kind(a);
              setLimits(["", ""]);
              range(formatDefaultBounds(a));
              set(null);
            }}
          >
            {Object.entries(kinds).map(([id, n]) => (
              <option key={id} value={id}>
                {n[0]}
              </option>
            ))}
          </select>
          <p>{kinds[k][3]}</p>
          <select aria-label="Sampling method" value={method} onChange={(e) => change(e.target.value)}>
            {methods.map(([v, n]) => (
              <option key={v} value={v}>
                {n}
              </option>
            ))}
          </select>
          <div
            data-testid="explorer-method-guide-compact"
            className="mt-1 px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 text-[10.5px] space-y-0.5 leading-snug"
          >
            <div className="flex items-center justify-between gap-1 font-semibold text-[var(--ink)]">
              <span>{activeMethodInfo.bestFor}</span>
              <span className="font-mono text-[9.5px] px-1 py-0 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)]">
                {activeMethodInfo.rule}
              </span>
            </div>
            <div className="text-[var(--muted)]">{activeMethodInfo.detail}</div>
          </div>
          <label>
            Point budget
            <input
              type="number"
              min={8}
              max={cap}
              value={budget}
              onChange={(e) => setBudget(e.target.value)}
            />
          </label>
          <label>
            Seed
            <input type="number" min={0} max={2147483646} value={seed} onChange={(e) => setSeed(e.target.value)} />
          </label>

          <div className="mt-2.5 p-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/70">
            <h4 style={{ margin: "0 0 4px" }}>2 · Varied Trial Ranges</h4>
            <p style={{ margin: "0 0 6px", fontSize: "11px" }}>Swept across {plannedPoints} trials ({scaleLabel})</p>
            {[0, 1].map((i) => (
              <div key={i}>
                <p style={{ margin: "4px 0 2px" }}>{kinds[k][i + 1]}</p>
                <div className="ms-pair">
                  {[2 * i, 2 * i + 1].map((j) => (
                    <input
                      aria-label={kinds[k][i + 1] + (j % 2 ? " upper" : " lower")}
                      type="text"
                      inputMode="decimal"
                      key={j}
                      value={bounds[j]}
                      onChange={(e) => range(bounds.map((val, l) => (l === j ? e.target.value : val)))}
                      onBlur={(e) => {
                        const trimmed = e.target.value.trim();
                        if (trimmed !== "" && Number.isFinite(Number(trimmed))) {
                          range(bounds.map((val, l) => (l === j ? String(Number(trimmed)) : val)));
                        }
                      }}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div
            data-testid="explorer-authoritative-baseline-card"
            className="mt-2.5 p-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]/40"
          >
            <h4 style={{ margin: "0 0 4px" }}>3A · Authoritative Project Baseline (Read-Only)</h4>
            <p style={{ margin: "0 0 6px", fontSize: "10.5px" }}>
              Live project values held untouched in Design — Explorer trials never overwrite your project baseline.
            </p>
            <div className="space-y-1 text-[10.5px] font-mono tabular-nums text-[var(--muted)]">
              {fixedBaselineRows.map((fr) => (
                <div key={fr.label} className="leading-snug break-words">
                  <span className="font-sans font-semibold text-[var(--ink)]">{fr.label}:</span>{" "}
                  <span>{fr.value}</span>{" "}
                  <span className="opacity-75">({fr.source})</span>
                </div>
              ))}
            </div>
          </div>

          {(fixed || fields.length > 0) && (
            <div
              data-testid="explorer-fixed-trial-inputs-card"
              className="mt-2.5 p-2 rounded border border-sky-500/35 bg-sky-500/[0.05] space-y-1.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-1">
                <h4 style={{ margin: 0 }}>3B · Fixed Trial Inputs (Screening Only)</h4>
                <button
                  type="button"
                  data-testid="explorer-sync-baseline-btn"
                  onClick={() => {
                    trialEditedRef.current = false;
                    configure(baselineDefaults.settings);
                    range(formatDefaultBounds(k));
                    set(null);
                  }}
                  className="px-2 py-0.5 rounded border border-sky-500/40 bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 text-[10px] font-semibold"
                >
                  Sync from Baseline
                </button>
              </div>
              <p style={{ margin: 0, fontSize: "10.5px" }}>
                Held constant across all {plannedPoints} trials in this study. Edit freely to test off-baseline B-series hypotheses.
              </p>

              {trialMismatches.length > 0 && (
                <div
                  data-testid="explorer-baseline-mismatch-banner"
                  className="rounded border border-amber-500/45 bg-amber-500/12 px-2 py-1.5 text-[10.5px] text-amber-900 dark:text-amber-200 space-y-0.5"
                >
                  <div className="font-bold">Trial differs from project baseline ({trialMismatches.length}):</div>
                  {trialMismatches.map((mm) => (
                    <div key={mm.field} className="font-mono text-[10px]">
                      • {mm.label}: Trial <strong>{mm.trialVal}</strong> ≠ Baseline <strong>{mm.baseVal}</strong>
                    </div>
                  ))}
                </div>
              )}

              {fixed && (
                <select
                  value={settings.curve}
                  aria-label="Open-water data"
                  onChange={(e) => {
                    trialEditedRef.current = true;
                    configure({ ...settings, curve: e.target.value });
                  }}
                >
                  <option value="series">Fixed B-series surrogate</option>
                  <option value="project">Project open-water curve</option>
                </select>
              )}
              {fields.map((a) => {
                const mm = mismatchByField[a];
                return (
                  <label key={a}>
                    <span className="flex flex-wrap items-center justify-between gap-1">
                      <span>{options[a]} (trial)</span>
                      {mm && (
                        <span className="px-1.5 py-0 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
                          Baseline: {mm.baseVal}
                        </span>
                      )}
                    </span>
                    <input
                      type="number"
                      value={settings[a]}
                      step="any"
                      onChange={(e) => {
                        trialEditedRef.current = true;
                        configure({ ...settings, [a]: +e.target.value });
                      }}
                    />
                  </label>
                );
              })}
            </div>
          )}

          <h4>Secondary limits · optional</h4>
          <p>{secondaryAxis[k]}</p>
          <div className="ms-pair">
            {["Minimum", "Maximum"].map((label, i) => (
              <input key={label} aria-label={label + " " + secondaryAxis[k]} type="number" step="any"
                value={limits[i]} placeholder={label}
                onChange={(e) => setLimits(limits.map((val, j) => j === i ? e.target.value : val))}
                onBlur={(e) => {
                  const trimmed = e.target.value.trim();
                  setLimits(limits.map((val, j) => j === i ? (trimmed === "" ? "" : trimmed) : val));
                }} />
            ))}
          </div>
          <p>Limits filter eligible trials and GP recommendations.</p>
        </fieldset>
        </div>
        <div className="ms-study-run">
          <div className="text-[11px] font-mono text-[var(--muted)] px-1 pb-1 space-y-0.5 tabular-nums">
            <div>Planned points: <b>{plannedPoints}</b>{method === "factorial" && plannedPoints !== budgetNum ? ` (from ${budgetNum} budget)` : ""}</div>
            <div>Est. cost: <b>{estRuntime}</b> · No Fluent license</div>
          </div>
          {invalid && <p role="alert">{invalid}</p>}
          <button className="ms-primary" disabled={running || !!invalid} onClick={launch}>
            <Play />
            {running ? "Computing…" : "Run experiment"}
          </button>
        </div>
      </aside>
      <section className="ms-paper">
        {!result ? (
          <>
            <small>DESIGN OF EXPERIMENTS · SCREENING SURROGATE (NOT CFD) · UNCHANGED BASELINE</small>
            <h2>{kinds[k][0]}</h2>
            <p>
              {running
                ? "Evaluating a project snapshot…"
                : `Setup → Local Run → Screening Results: Planned ${plannedPoints} points (${estRuntime}). Offline analytical screening leaves your active baseline design and CFD files unchanged; use Studies (Stage 6) to queue 3D Fluent CFD sweeps.`}
            </p>

            {/* Discipline Scope, Assumptions & Varied vs Fixed Summary */}
            <div
              data-testid="explorer-discipline-guide"
              className="rounded-lg border border-[var(--line)] bg-[var(--sub)] p-3.5 my-3 space-y-2 text-[12px]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <strong className="text-[var(--ink)]">{kinds[k][0]} — Screening Scope &amp; Assumptions</strong>
                <span className="ms-tag">Scale: {scaleLabel}</span>
              </div>
              <p style={{ margin: 0 }}>{disciplineNotes[k].summary}</p>
              <ul className="list-disc pl-5 space-y-1 text-[11.5px] text-[var(--muted)]">
                {disciplineNotes[k].points.map((pt, idx) => (
                  <li key={idx}>{pt}</li>
                ))}
              </ul>
              <div className="pt-1.5 border-t border-[var(--line)] grid grid-cols-1 md:grid-cols-2 gap-2 text-[11.5px] font-mono tabular-nums">
                <div>
                  <span className="font-sans font-semibold text-[var(--ink)]">Varied Ranges:</span>{" "}
                  <span>
                    {kinds[k][1]} [{bounds[0]} .. {bounds[1]}] · {kinds[k][2]} [{bounds[2]} .. {bounds[3]}]
                  </span>
                </div>
                <div>
                  <span className="font-sans font-semibold text-[var(--ink)]">Fixed Baseline:</span>{" "}
                  <span>
                    {fixedBaselineRows.map((r) => `${r.label}: ${r.value}`).join(" · ")}
                  </span>
                </div>
              </div>
            </div>

            <div
              data-testid="explorer-sampling-summary"
              className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-3.5 space-y-2 text-[12px]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <strong className="text-[var(--ink)]">
                  Sampling &amp; Constraints: {activeMethodInfo.name} ({plannedPoints} pts)
                </strong>
                <span className="ms-tag">{activeMethodInfo.rule}</span>
              </div>
              <p style={{ margin: 0 }}>
                <strong>Best for:</strong> {activeMethodInfo.bestFor}. {activeMethodInfo.detail}
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1 border-t border-[var(--line)] text-[11.5px] text-[var(--muted)]">
                <div>
                  <strong className="text-[var(--ink)]">Budget, Seed &amp; Limits:</strong> {plannedPoints} samples (cap {cap}), seed {seed}
                  {trimmedLimits[0] || trimmedLimits[1]
                    ? `, ${secondaryAxis[k]} ∈ [${trimmedLimits[0] || "−∞"}, ${trimmedLimits[1] || "+∞"}]`
                    : ", no secondary cutoff"}
                  .
                </div>
                <div>
                  <strong className="text-[var(--ink)]">Provenance &amp; Route to Authoritative Design:</strong> Synced to{" "}
                  {scaleLabel} ({s.project?.name || "Active Project"}). Screening results never overwrite Design → Propulsor or CFD files; verify chosen candidates in Design / Stage 6 Studies.
                </div>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="ms-row">
              <div>
                <small>
                  {totalTrials} TRIALS
                  {result.request?.budget && result.request.budget !== totalTrials
                    ? ` (OF ${result.request.budget} REQUESTED)`
                    : ""}{" "}
                  · {eligibleCount} ELIGIBLE · {reviewCount} REVIEW (WARNINGS) · {outsideLimitsCount} OUTSIDE LIMITS · {rejectedCount} REJECTED · {result.fingerprint.slice(0, 10)}
                </small>
                <h2>{kinds[k][0]} trade-offs <span className="ms-tag">Screening Surrogate · Not CFD</span></h2>
              </div>
              <button
                className="ms-outline"
                onClick={() => api.openLocalPath(result.path).catch((e) => onError(e.message))}
              >
                Study JSON
              </button>
              <button
                className="ms-primary"
                onClick={() =>
                  exportCsv(k + "-study.csv", [
                    [
                      ...result.axes[0],
                      ...result.axes[1],
                      "Phase", "Model role", "Eligible", "Sampling rationale",
                      "Pareto",
                      "Warnings",
                      "Details",
                      "Configuration",
                      "Input ID",
                    ],
                    ...result.rows.map((r) => [
                      r.a,
                      r.b,
                      r.y,
                      r.z,
                      r.phase, r.role, r.eligible, r.acquisition,
                      r.pareto,
                      r.warnings.join(" | "),
                      JSON.stringify(r.details),
                      JSON.stringify(result.request),
                      result.fingerprint,
                    ]),
                  ])
                }
              >
                <Download />
                Export CSV
              </button>
            </div>
            <StudyAdvice study={result} select={select} />
            {flaggedRows.length > 0 && (
              <div className="ms-caution" role="note" style={{ flexWrap: "wrap", maxHeight: "none" }}>
                <TriangleAlert />
                <span>
                  <b>Flagged trials ({flaggedRows.length}):</b>{" "}
                  {flaggedRows.map(({ row: fr, index: fi }, kIdx) => (
                    <React.Fragment key={fi}>
                      {kIdx > 0 && " · "}
                      <button
                        type="button"
                        className="ms-link"
                        style={{ display: "inline", padding: "0 3px", minHeight: 0, textDecoration: "underline" }}
                        onClick={() => select(fi)}
                      >
                        Trial {fi + 1} ({fr.y == null ? "Rejected" : fr.warnings.length ? "Review" : "Outside limits"})
                      </button>
                      {fr.warnings.length > 0 && <span>: {fr.warnings[0]}</span>}
                    </React.Fragment>
                  ))}
                </span>
              </div>
            )}
            <Chart
              selected={idx}
              x={result.axes[1][0]}
              y={result.axes[1][1]}
              scatter
              select={select}
              series={["Other trials", "Pareto frontier", "Outside limits", "Review"].map((name, group) => ({
                name,
                points: result.rows.flatMap((r, i) => {
                  const series = r.warnings.length ? 3 : r.eligible === false ? 2 : r.pareto ? 1 : 0;
                  return series === group && r.y != null && r.z != null ? [[r.y, r.z, i]] : [];
                }),
              }))}
            />
            <p>
              {result.axes[1]
                .map((n, i) => (result.axes[2][i] === 1 ? "Minimize " : "Maximize ") + n)
                .join("   /   ")}{" "}
              · Screening only{result.curve ? " · " + result.curve : ""}
            </p>
            <ModelReview key={result.study_id} study={result} selected={idx} />
            {Object.entries(result.sensitivity).map(([key, val]) => (
              <p key={key}>
                {key} · {val.map((v, i) => result.axes[0][i] + "  " + fmt(v)).join(" / ")} · exploratory
              </p>
            ))}
            {row && (
              <p aria-live="polite">
                <b>Trial {idx + 1}</b> {row.phase && " · " + row.phase} {row.role && " · " + row.role} ·{" "}
                {Object.entries(row.details)
                  .map(([key, v]) => key + " " + fmt(v))
                  .join(" · ")}{" "}
                {row.warnings.join(" · ")} {row.acquisition}
              </p>
            )}
            <div className="ms-trials">
            <table aria-label="Evaluated trials">
              <thead>
                <tr>
                  {["Trial", ...result.axes[0], ...result.axes[1], "Model role", "Status", "Notes / Warning cause"].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.rows.map((r, i) => {
                  const statusLabel = r.y == null
                    ? "Rejected"
                    : r.warnings.length
                      ? "Review"
                      : r.eligible === false
                        ? "Outside limits"
                      : r.pareto
                        ? "Pareto"
                        : "Evaluated";
                  const noteCause = r.y == null
                    ? r.warnings.join(" · ") || "Evaluation failed / non-physical point"
                    : r.warnings.length > 0
                      ? r.warnings.join(" · ")
                      : r.eligible === false
                        ? "Outside secondary limits"
                        : r.pareto
                          ? "Non-dominated screening optimum"
                          : "Within limits";
                  return (
                  <tr key={i} className={i === idx ? "chosen" : ""} onClick={() => select(i)}>
                    <td><button aria-pressed={i === idx} aria-label={"Select trial " + (i + 1)}>{i + 1}</button></td>
                    {[r.a, r.b, r.y, r.z].map((v, j) => (
                      <td key={j}>{fmt(v)}</td>
                    ))}
                    <td>{r.role ?? "—"}</td>
                    <td>
                      <span className={"ms-tag " + (r.y == null ? "FAIL" : r.warnings.length || r.eligible === false ? "REVIEW" : r.pareto ? "PASS" : "")}>
                        {statusLabel}
                      </span>
                    </td>
                    <td style={{ maxWidth: 260, whiteSpace: "normal" }}>{noteCause}</td>
                  </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
          </>
        )}
      </section>
    </div>
  );
}

type AssessmentPoint = {
  condition: string;
  metric: string;
  unit: string;
  cfd: number | null;
  reference: number | null;
  delta?: number | null;
  error_pct: number | null;
  verdict: string;
};
type Monitor = {
  solver_first: number | null;
  solver_last: number | null;
  span_pct: number | null;
  stable: boolean | null;
  residual_peak: number | null;
};
type Checkpoint = {
  j: string;
  sector_multiplier?: number;
  solver_iteration: number;
  walls: Record<string, {
    mean: number;
    maximum: number;
    area_over_5_pct: number;
    area_over_30_pct: number;
  }>;
  imbalance_pct: number;
  flux: Record<string, { reverse_faces: number; faces: number; reverse_kg_s: number }>;
};
type Assessment = {
  label: string;
  evidence_status?: string;
  scoped_condition?: string | null;
  verdict: string;
  worst_error_pct: number | null;
  reference: string;
  solver: string;
  source: string;
  mesh_cells: number | null;
  points: AssessmentPoint[];
  limitations: string[];
  sector_multiplier?: number;
  monitor_summary?: Record<string, Monitor>;
  checkpoint?: Checkpoint | null;
};
type GridStudy = {
  levels: { label: string; cells: number; copies: number; h_m?: number; source?: string }[];
  rows: {
    j: number;
    metric: string;
    values: number[];
    trend: string;
    gci_pct: number | null;
    order: number | null;
    reference: number;
    fine_error_pct: number;
    iteration_screen?: boolean;
    sampled_span?: number[];
  }[];
  notes: string[];
};
type Benchmark = Omit<Assessment, "label"> & {
  id: string;
  code: string;
  title: string;
  comparisons?: Assessment[];
  refinement?: GridStudy;
  structured_refinement?: GridStudy;
  extended_refinement?: GridStudy;
  openwater_shaft_refinement?: GridStudy;
  openwater_shaft_extended_refinement?: GridStudy;
  ittc_stepped_shaft_refinement?: GridStudy;
  ittc_stepped_shaft_extended_refinement?: GridStudy;
  extended_duct_refinement?: GridStudy;
  asymptotic_duct_refinement?: GridStudy;
  asymptotic_extended_duct_refinement?: GridStudy;
};
type Archive = {
  verdict: string;
  thresholds_pct: { pass: number; review: number };
  benchmarks: Benchmark[];
  limitations: string[];
};

const validNumber = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n);
const rawDelta = (point?: AssessmentPoint) =>
  validNumber(point?.delta) ? point.delta :
    validNumber(point?.cfd) && validNumber(point?.reference) ? point.cfd - point.reference : null;
const signed = (v: number | null | undefined, percent = false) => {
  if (!validNumber(v)) return "—";
  const absolute = Math.abs(v);
  const number = percent && (absolute === 0 || absolute >= 0.005) ? absolute.toFixed(2) : fmt(absolute);
  return (v > 0 ? "+" : v < 0 ? "−" : "") + number + (percent ? "%" : "");
};
const peak = (d: Assessment) => validNumber(d.worst_error_pct) ? signed(Math.abs(d.worst_error_pct), true).replace("+", "") : "—";

function conditionKey(condition: string) {
  return condition.replace(/\s/g, "").replace(/^(J|Fn)=([+-]?[\d.]+)$/, (_, variable, v) =>
    variable + "=" + Number(v));
}

function pointKey(row: AssessmentPoint) {
  return JSON.stringify([conditionKey(row.condition), row.metric, row.unit]);
}

// A deliberate single-condition experiment differs from an incomplete sweep.
// Only an explicit scope may exclude expected points, never a missing monitor.
function pointsInScope(dataset: Assessment, scope?: string | null) {
  if (!scope) return dataset.points;
  const key = conditionKey(scope);
  return dataset.points.filter((point) => conditionKey(point.condition) === key);
}

const symbols: Record<string, React.ReactNode> = {
  KT: <>K<sub>T</sub></>, KT_total: <>K<sub>T</sub> total</>, KT_rotor: <>K<sub>T</sub> rotor</>,
  KT_nozzle: <>K<sub>T</sub> nozzle</>, "10KQ": <>10K<sub>Q</sub></>,
  eta_BP: <>η<sub>BP</sub></>, eta_0: <>η<sub>0</sub></>,
  C_T: <>C<sub>T</sub></>, C_F: <>C<sub>F</sub></>, C_R: <>C<sub>R</sub></>,
};

function Status({ value }: { value?: string }) {
  return <span className={"ms-tag " + (value || "MISSING")}>{value || "MISSING"}</span>;
}

function Deviation({ value, comparison, scale, limits }: {
  value?: AssessmentPoint;
  comparison?: AssessmentPoint;
  scale: number;
  limits: Archive["thresholds_pct"];
}) {
  const x = (n: number) => (50 * n / scale) + "%";
  const error = value?.error_pct, other = comparison?.error_pct;
  return (
    <div className="ms-deviation" aria-hidden="true">
      <i className="ms-deviation-review" style={{ insetInline: x(scale - limits.review) }} />
      <i className="ms-deviation-pass" style={{ insetInline: x(scale - limits.pass) }} />
      <i className="ms-deviation-zero" />
      {validNumber(error) && (
        <i className={"ms-deviation-value " + value?.verdict}
          style={{ left: x(scale + Math.min(0, error)), width: x(Math.abs(error)), minWidth: error === 0 ? 0 : 1 }} />
      )}
      {validNumber(other) && <i className="ms-deviation-marker" style={{ left: x(scale + other) }} />}
    </div>
  );
}

function PointTable({ selected, comparison, limits, code }: {
  selected: Assessment;
  comparison?: Assessment;
  limits: Archive["thresholds_pct"];
  code: string;
}) {
  const [showAll, setAll] = useState(true);
  const scope = selected.scoped_condition;
  const active = new Map(selected.points.map((p) => [pointKey(p), p]));
  const comparisonPoints = comparison ? pointsInScope(comparison, scope) : [];
  const history = new Map(comparisonPoints.map((p) => [pointKey(p), p]));
  const pairs = [...new Set([...active.keys(), ...history.keys()])].map((key) => {
    const current = active.get(key), previous = history.get(key);
    return { key, current, previous, point: (current || previous)! };
  });
  const errors = [...active.values(), ...history.values()].map((p) => p.error_pct).filter(validNumber);
  const scale = Math.max(limits.review, 5 * Math.ceil(Math.max(0, ...errors.map(Math.abs)) / 5), 1);
  const exceptions = pairs.filter(({ current }) => current?.verdict !== "PASS");
  const rows = showAll ? pairs : exceptions;
  const exportResults = () => {
    const headers = ["Dataset", "Evidence status", "Condition", "Metric", "Unit", "CFD", "Reference", "Delta",
      "Signed error (%)", "Point status", "Dataset status", "Reference basis", "Solver", "Mesh cells",
      "Source", "Limitations", "Dataset scope", "Comparison scope"];
    const datasets = comparison ? [selected, comparison] : [selected];
    const records = datasets.flatMap((d) => pointsInScope(d, scope).map((p) => [
      d.label, d.evidence_status, p.condition, p.metric, p.unit, p.cfd, p.reference, rawDelta(p),
      p.error_pct, p.verdict, d.verdict, d.reference, d.solver, d.mesh_cells, d.source, d.limitations.join(" | "),
      d.scoped_condition ?? "All conditions", scope ?? "All conditions",
    ]));
    exportCsv(code + "_" + selected.label.replace(/[^\w-]+/g, "_") + ".csv", [headers, ...records]);
  };
  return (
    <>
      <div className="ms-check-head">
        <strong>Point comparisons</strong>
        <span aria-live="polite">{scope && scope + " only · "}Showing {rows.length} of {pairs.length}</span>
        <button aria-pressed={!showAll} className="ms-outline" onClick={() => setAll(!showAll)}>
          <ListFilter /> Exceptions ({exceptions.length})
        </button>
        <button className="ms-outline" onClick={exportResults} disabled={!pairs.length}
          title={scope ? "Export all verdicts at " + scope : comparison ? "Export both datasets, including all points" : "Export all points"}>
          <Download /> Export CSV
        </button>
      </div>
      <div className="ms-check-scroll" tabIndex={0} role="region" aria-label="Benchmark point results">
        <table className="ms-check-table" aria-label={selected.label + (scope ? " · " + scope + " only" : "")}>
          <thead>
            <tr>
              <th>Condition</th>
              <th>Metric</th>
              <th>CFD</th>
              <th>Reference</th>
              <th title="CFD minus reference, in the metric’s units">Δ</th>
              {comparison && <th className="ms-check-old" title={comparison.label + " signed error"}>{comparison.label} %</th>}
              <th title={selected.label + " signed error"}>Error</th>
              <th>
                <div className="ms-check-axis"><span>−{scale}%</span><span>0</span><span>+{scale}%</span></div>
              </th>
              <th>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ key, point, current, previous }, i) => (
              <tr key={key} className={i > 0 && point.condition !== rows[i - 1].point.condition ? "ms-condition-start" : ""}>
                <td>{point.condition}</td>
                <th scope="row" title={point.metric}>{symbols[point.metric] || point.metric}
                  {point.unit && point.unit !== "1" ? " · " + point.unit : ""}</th>
                <td>{fmt(current?.cfd)}</td>
                <td>{fmt(current?.reference)}</td>
                <td>{signed(rawDelta(current))}</td>
                {comparison && <td className="ms-check-old" title={previous
                  ? comparison.label + " · CFD " + fmt(previous.cfd) + " · Reference " + fmt(previous.reference)
                  : comparison.label + " · No corresponding point"
                }>{signed(previous?.error_pct, true)}</td>}
                <td className="ms-check-error">{signed(current?.error_pct, true)}</td>
                <td><Deviation value={current} comparison={previous} scale={scale} limits={limits} /></td>
                <td><Status value={current?.verdict} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && <div className="ms-check-empty">{pairs.length ? "No exceptions in the selected dataset." : "No points were recorded for this dataset."}</div>}
      </div>
      <div className="ms-check-key">
        <span><i className="ms-check-swatch" />{selected.label}</span>
        {comparison && <span><i className="ms-check-tick" />{comparison.label}
          {comparison.scoped_condition && !scope && " · " + comparison.scoped_condition + " only"}</span>}
        <span>Δ = CFD − reference</span><span>Error = 100 × Δ / |reference|</span>
      </div>
    </>
  );
}

function diagnosticValue(value: number | null | undefined, suffix = "") {
  if (!validNumber(value)) return "—";
  // Preserve very small nonzero area fractions and mass imbalances.
  const shown = value !== 0 && Math.abs(value) < 0.01
    ? value.toExponential(3).replace("e-", "e−")
    : String(+value.toPrecision(4));
  return shown + suffix;
}

function MonitorValue({ value, span = false, flagged }: {
  value: number | null | undefined;
  span?: boolean;
  flagged: boolean;
}) {
  const note = span ? "Load span above 1%" : "Residual at or above 0.001";
  return (
    <span className={flagged ? "ms-monitor-flag" : undefined} title={flagged ? note : undefined}>
      {flagged && <TriangleAlert role="img" aria-label={note} />}
      {diagnosticValue(value, span ? "%" : "")}
    </span>
  );
}

function NumericalDiagnostics({ dataset }: { dataset: Assessment }) {
  const checkpoint = dataset.checkpoint;
  const rows = Object.entries(dataset.monitor_summary ?? {}).sort(([a], [b]) => Number(a) - Number(b));
  const walls = Object.entries(checkpoint?.walls ?? {});
  const flux = Object.entries(checkpoint?.flux ?? {}).sort(([a], [b]) => a.localeCompare(b));
  if (!rows.length && !checkpoint) return null;
  const spans = rows.map(([, m]) => m.span_pct).filter(validNumber);
  const residuals = rows.map(([, m]) => m.residual_peak).filter(validNumber);
  const maxSpan = spans.length ? Math.max(...spans) : null;
  const maxResidual = residuals.length ? Math.max(...residuals) : null;
  return (
    <details className="ms-diagnostics">
      <summary>
        <strong><Activity aria-hidden="true" />Numerical diagnostics</strong>
        <span className="ms-monitor-summary">
          {!!rows.length && <span>{rows.length} monitored {rows.length === 1 ? "condition" : "conditions"}</span>}
          {maxSpan !== null && <span>Max span <MonitorValue value={maxSpan} span flagged={rows.some(([, m]) => m.stable === false)} /></span>}
          {maxResidual !== null && <span>Peak residual <MonitorValue value={maxResidual} flagged={maxResidual >= 0.001} /></span>}
        </span>
        <ChevronRight aria-hidden="true" />
      </summary>
      <div className="ms-monitor-grid">
        <div>
          <div className="ms-monitor-heading"><strong>Solver monitors</strong>Last four samples per J</div>
          {rows.length ? (
            <>
              <div className="ms-check-scroll" role="region" tabIndex={0} aria-label="Solver monitor data">
                <table aria-label="Monitor values by advance ratio">
                  <thead><tr><th>J</th><th>Iterations</th><th>Load span</th><th>Peak residual</th></tr></thead>
                  <tbody>
                    {rows.map(([j, monitor]) => (
                      <tr key={j}>
                        <th scope="row">{j}</th>
                        <td>{fmt(monitor.solver_first)}–{fmt(monitor.solver_last)}</td>
                        <td><MonitorValue value={monitor.span_pct} span flagged={monitor.stable === false} /></td>
                        <td><MonitorValue value={monitor.residual_peak}
                          flagged={validNumber(monitor.residual_peak) && monitor.residual_peak >= 0.001} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="ms-monitor-rule"><TriangleAlert aria-hidden="true" />
                Flags mark a peak-to-peak load span above 1% or a residual ≥ 0.001.
              </p>
            </>
          ) : <p>Monitor history unavailable.</p>}
        </div>
        <div>
          <div className="ms-monitor-heading">
            <strong>Final checkpoint</strong>
            {checkpoint && <span>J = {checkpoint.j} · Iteration {fmt(checkpoint.solver_iteration)}</span>}
          </div>
          {checkpoint ? (
            <>
              {!!walls.length && (
                <div className="ms-check-scroll" role="region" tabIndex={0} aria-label="Wall resolution data">
                  <table aria-label="Wall y plus at the final checkpoint">
                    <thead><tr>
                      <th>Wall</th><th title="Area-weighted mean y⁺">Mean y⁺</th><th>Max y⁺</th>
                      <th>Area &gt; 5</th><th>Area &gt; 30</th>
                    </tr></thead>
                    <tbody>
                      {walls.map(([name, wall]) => (
                        <tr key={name}>
                          <th scope="row">{name}</th>
                          <td>{diagnosticValue(wall.mean)}</td>
                          <td>{diagnosticValue(wall.maximum)}</td>
                          <td>{diagnosticValue(wall.area_over_5_pct, "%")}</td>
                          <td>{diagnosticValue(wall.area_over_30_pct, "%")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <div className="ms-monitor-flow">
                <span>Mass imbalance <b>{diagnosticValue(checkpoint.imbalance_pct, "%")}</b></span>
                {!!walls.length && <span>Mean y⁺ is area-weighted.</span>}
              </div>
              {!!flux.length && (
                <div className="ms-monitor-flow">
                  Reverse flow
                  {flux.map(([boundary, flow]) => (
                    <span key={boundary}>{boundary} <b>{diagnosticValue(flow.reverse_kg_s, " kg/s")}</b>
                      {" "}({fmt(flow.reverse_faces)}/{fmt(flow.faces)} faces)</span>
                  ))}
                </div>
              )}
            </>
          ) : <p>Wall and flow data unavailable for this rerun.</p>}
        </div>
      </div>
    </details>
  );
}

function GridTrace({ values, reference }: GridStudy["rows"][number]) {
  if (values.length !== 3 || !values.every(validNumber) || !validNumber(reference)) return null;
  const min = Math.min(reference, ...values), max = Math.max(reference, ...values);
  const y = (n: number) => max === min ? 10 : 17 - 14 * ((n - min) / (max - min));
  return (
    <svg aria-hidden="true" viewBox="0 0 50 20" className="ms-grid-trace" style={{ width: 50, height: 20 }}>
      <path d={`M0 ${y(reference)} H50`} stroke="var(--muted)" strokeDasharray="3 2" />
      <polyline points={values.map((v, i) => `${3 + 22 * i},${y(v)}`).join(" ")}
        stroke="var(--blue)" strokeWidth="1.5" fill="none" />
      {values.map((v, i) => (
        <circle key={i} cx={3 + 22 * i} cy={y(v)} r="2.2"
          stroke="var(--blue)" fill={i === 2 ? "var(--blue)" : "var(--panel)"} />
      ))}
    </svg>
  );
}

type GridSeries = { key: string; family: string; study: GridStudy };

function gridStudies(entry: Benchmark): GridSeries[] {
  const series: GridSeries[] = [];
  if (entry.refinement) series.push({ key: "refinement", family: "", study: entry.refinement });
  if (entry.structured_refinement) {
    const study = entry.structured_refinement;
    const family = study.rows.some((row) => row.metric === "KT_nozzle") ? "Structured duct" : "Structured blade";
    series.push({ key: "structured_refinement", family, study });
  }
  if (entry.code === "DTMB_P4119" && entry.extended_refinement) {
    series.push({ key: "extended_refinement", family: "Extended blade", study: entry.extended_refinement });
  }
  if (entry.code === "DTMB_P4119" && entry.openwater_shaft_refinement) {
    series.push({ key: "openwater_shaft_refinement", family: "Open-water shaft blade", study: entry.openwater_shaft_refinement });
  }
  if (entry.code === "DTMB_P4119" && entry.openwater_shaft_extended_refinement) {
    series.push({ key: "openwater_shaft_extended_refinement", family: "Extended open-water shaft blade", study: entry.openwater_shaft_extended_refinement });
  }
  if (entry.code === "DTMB_P4119" && entry.ittc_stepped_shaft_refinement) {
    series.push({ key: "ittc_stepped_shaft_refinement", family: "ITTC stepped-shaft blade", study: entry.ittc_stepped_shaft_refinement });
  }
  if (entry.code === "DTMB_P4119" && entry.ittc_stepped_shaft_extended_refinement) {
    series.push({ key: "ittc_stepped_shaft_extended_refinement", family: "Extended ITTC stepped-shaft blade", study: entry.ittc_stepped_shaft_extended_refinement });
  }
  if (entry.code === "MARIN_KA470_19A" && entry.extended_duct_refinement) {
    series.push({ key: "extended_duct_refinement", family: "Extended structured duct", study: entry.extended_duct_refinement });
  }
  if (entry.code === "MARIN_KA470_19A" && entry.asymptotic_duct_refinement) {
    series.push({ key: "asymptotic_duct_refinement", family: "Asymptotic structured duct", study: entry.asymptotic_duct_refinement });
  }
  if (entry.code === "MARIN_KA470_19A" && entry.asymptotic_extended_duct_refinement) {
    series.push({ key: "asymptotic_extended_duct_refinement", family: "Asymptotic extended structured duct", study: entry.asymptotic_extended_duct_refinement });
  }
  return series;
}

function GridConvergence({ series, datasets }: { series: GridSeries; datasets: Assessment[] }) {
  const { study, key, family } = series;
  const { levels, rows, notes } = study;
  const title = family ? "Grid convergence · " + family : "Grid convergence";
  const runs = levels.map((level) => level.source ? datasets.find((d) => d.source === level.source) : undefined);
  const iterations = runs[0]?.checkpoint?.solver_iteration;
  const sameCount = validNumber(iterations) && runs.every((run) => run?.checkpoint?.solver_iteration === iterations);
  const names = levels.map((level, i) => level.label || (levels.length === 3 ? ["Coarse", "Medium", "Fine"][i] : ""));
  const conditions = [...new Set(rows.map((row) => row.j).filter(validNumber))];
  const bollard = conditions.length === 1 && conditions[0] === 0 && rows.some((row) => row.metric === "eta_BP");
  const reported = rows.filter((row) => validNumber(row.gci_pct)).length;
  const screened = rows.filter((row) => typeof row.iteration_screen === "boolean");
  const passed = screened.filter((row) => row.iteration_screen).length;
  return (
    <details className="ms-diagnostics ms-grid-study" data-study={key}>
      <summary>
        <strong><Layers aria-hidden="true" />{title}</strong>
        <span className="ms-monitor-summary">
          <span>{levels.length} grids</span>
          {family && sameCount && <span>{iterations.toLocaleString()} iterations</span>}
          <span>{conditions.length === 1
            ? (bollard ? "Bollard only · " : "") + "J = " + conditions[0].toFixed(3)
            : conditions.length + " conditions"}</span>
          {!!screened.length && <span>Iteration screen {passed}/{screened.length}</span>}
          <span>GCI reported <span>{reported}/{rows.length}</span></span>
        </span>
        <ChevronRight aria-hidden="true" />
      </summary>
      <div className="ms-grid-body">
        <div className="ms-grid-levels">
          {levels.map((level, i) => {
            const run = runs[i];
            return (
              <div key={level.label} title={level.source}>
                <strong>{names[i]}</strong>
                {run && <span>{run.label}</span>}
                {validNumber(level.h_m) && <span title="Effective grid spacing">h = {diagnosticValue(level.h_m * 1000, " mm")}</span>}
                <span>{level.cells.toLocaleString()} cells · Sector multiplier ×{level.copies}</span>
              </div>
            );
          })}
        </div>
        <div className="ms-check-scroll" tabIndex={0} role="region" aria-label={title + " results"}>
          <table className="ms-grid-table">
            <thead>
              <tr>
                <th>J</th><th>Metric</th>
                {names.map((name) => <th key={name}>{name}</th>)}
                <th className="ms-grid-trend">Trend</th>
                <th title="Observed order of convergence">Order p</th>
                <th title="Grid convergence index">GCI %</th>
                <th>Reference</th><th>Fine error</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, i) => (
                <tr key={row.j + "/" + row.metric}
                  className={i && row.j !== rows[i - 1].j ? "ms-condition-start" : undefined}>
                  <td>{validNumber(row.j) ? row.j.toFixed(3) : "—"}</td>
                  <th scope="row">{symbols[row.metric] || row.metric}</th>
                  {levels.map((level, index) => (
                    <td key={level.label} className={index === levels.length - 1 ? "ms-grid-fine" : undefined}
                      title={validNumber(row.sampled_span?.[index])
                        ? "Last four samples · range " + diagnosticValue(row.sampled_span[index]) : undefined}>
                      {validNumber(row.values[index]) ? row.values[index].toPrecision(6) : "—"}
                    </td>
                  ))}
                  <td className="ms-grid-trend"><span><GridTrace {...row} />{row.trend}
                    {row.iteration_screen === false && <TriangleAlert role="img" aria-label="Iteration screen missed" />}
                  </span></td>
                  <td>{diagnosticValue(row.order)}</td>
                  <td>{diagnosticValue(row.gci_pct, "%")}</td>
                  <td>{validNumber(row.reference) ? row.reference.toPrecision(6) : "—"}</td>
                  <td>{signed(row.fine_error_pct, true)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && <div className="ms-check-empty">No grid comparisons available.</div>}
        </div>
        <div className="ms-check-key">
          {levels.length === 3 && <span><i />Reference · each trace uses its own scale</span>}
          <span>GCI = grid convergence index</span>
          {screened.length > passed && <span><TriangleAlert aria-hidden="true" />Iteration screen missed</span>}
          <span>— = unavailable</span>
        </div>
        {bollard && <p>At J = 0, η<sub>BP</sub> measures bollard performance. Open-water efficiency is zero.</p>}
        {notes.map((note) => <p key={note}>{note}</p>)}
      </div>
    </details>
  );
}

function runScope(dataset: Assessment, studies: GridSeries[]) {
  const monitored = Object.keys(dataset.monitor_summary ?? {}).map(Number).filter(validNumber);
  const member = studies.find(({ study }) => study.levels.some((level) => level.source === dataset.source));
  const level = member?.study.levels.find((item) => item.source === dataset.source);
  const copies = dataset.sector_multiplier ?? dataset.checkpoint?.sector_multiplier ?? level?.copies;
  const conditions = monitored.length === 1 ? "J = " + monitored[0].toFixed(3)
    : monitored.length ? monitored.length + " conditions" : dataset.scoped_condition ?? "";
  const domain = copies === 1 ? "Full annulus" : copies ? "Sector ×" + copies : "";
  const membership = level && [member?.family, level.label].filter(Boolean).join(" · ");
  return [conditions, membership ?? domain].filter(Boolean).join(" · ");
}

function BenchmarkView({ archive, entry, refresh, loading, revision }: {
  revision: number;
  archive: Archive;
  entry: Benchmark;
  refresh: () => void;
  loading: boolean;
}) {
  const datasets: Assessment[] = [{ ...entry, label: "Original" }, ...(entry.comparisons || [])];
  const studies = gridStudies(entry);
  const [choice, choose] = useState<string>();
  const [baseline, compare] = useState<string>();
  const selected = datasets.find((d) => d.label === choice) ?? datasets[datasets.length - 1];
  const others = datasets.filter((d) => d !== selected);
  const comparison = baseline === "" ? undefined : others.find((d) => d.label === baseline) ?? others[0];
  function selectDataset(label: string) {
    if (label === comparison?.label) compare(selected.label);
    choose(label);
  }
  const option = (d: Assessment) => (
    <option key={d.label} value={d.label}>{[d.label, runScope(d, studies)].filter(Boolean).join(" · ")}</option>
  );
  const limits = archive.thresholds_pct;
  const activeTab = React.useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const node = activeTab.current;
    if (node && node.parentElement && node.parentElement.scrollWidth > node.parentElement.clientWidth) {
      node.scrollIntoView({ inline: "nearest", block: "nearest" });
    }
  }, [selected.label]);
  const cells = selected.mesh_cells ? selected.mesh_cells.toLocaleString() + " cells" : "Cell count unavailable";
  return (
    <section className="ms-paper ms-check-view" aria-label={entry.title}>
      <div className="ms-row">
        <div>
          <small>Validation / {entry.code}</small>
          <h2>{entry.title}</h2>
        </div>
        <button className="ms-outline" disabled={loading} onClick={refresh}>
          <RefreshCw />{loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>
      <Qualification revision={revision} />
      {datasets.length === 1 ? (
        <div className="ms-check-summary">
          <div><span>Original verdict</span><Status value={selected.verdict} /></div>
          <div><span>Peak error</span><b>{peak(selected)}</b></div>
          <div><span>Evaluated</span><b>{selected.points.filter((p) => validNumber(p.error_pct)).length} of {selected.points.length}</b></div>
          <div><span>Mesh</span><b>{cells}</b></div>
        </div>
      ) : (
        <>
          <div className="ms-check-history" role="group" aria-label="Dataset history">
            {datasets.map((dataset) => {
              const count = dataset.points.filter((p) => validNumber(p.error_pct)).length;
              const originalKeys = pointsInScope(datasets[0], dataset.scoped_condition).map(pointKey);
              const expected = new Set([...originalKeys, ...dataset.points.map(pointKey)]).size;
              return (
                <button key={dataset.label} type="button" aria-pressed={dataset === selected}
                  ref={dataset === selected ? activeTab : undefined}
                  onClick={() => selectDataset(dataset.label)}>
                  <span><b>{dataset.label}</b><Status value={dataset.verdict} /></span>
                  <span className="ms-check-coverage">{runScope(dataset, studies) ||
                    (dataset === datasets[0] ? "Archived comparison" : "No monitor data")}</span>
                  <span><strong>{peak(dataset)}</strong> peak error
                    <small>{count}/{expected} points</small></span>
                </button>
              );
            })}
          </div>
          <div className="ms-check-context">
            <div aria-live="polite" aria-atomic="true">
              <strong>{selected.label === "Reference audit" ? "Archived loads · revised reference" : selected.label}</strong>
              <Status value={selected.verdict} />
              {selected.evidence_status && <span className="ms-check-scope"><Info />{selected.evidence_status}</span>}
              <span>{cells}</span>
            </div>
            {!!others.length && (
              <div className="ms-check-selectors">
                <label>
                  Dataset
                  <select aria-label="Select dataset" value={selected.label} onChange={(event) => selectDataset(event.target.value)}>
                    {datasets.map(option)}
                  </select>
                </label>
                <label>
                  Compare with
                  <select aria-label="Compare with" value={comparison?.label ?? ""} onChange={(event) => compare(event.target.value)}>
                    {others.map(option)}
                    <option value="">None</option>
                  </select>
                </label>
              </div>
            )}
          </div>
          </>
      )}
      <p className="ms-check-reference">{selected.reference}</p>
      <PointTable key={selected.label} selected={selected} comparison={comparison}
        limits={limits} code={entry.code} />
      {selected !== datasets[0] && selected.label !== "Reference audit" && <NumericalDiagnostics dataset={selected} />}
      {studies.map((series) => <GridConvergence key={series.key} series={series} datasets={datasets} />)}
      <div className="ms-check-provenance">
        <div>
          <h4>Evidence and limits</h4>
          {selected.limitations.map((note) => <p key={note}>{note}</p>)}
        </div>
        <div>
          <h4>Run source</h4>
          <p>{selected.solver}</p>
          <code>{selected.source}</code>
        </div>
      </div>
      <details className="ms-check-notes">
        <summary>Scoring method and scope</summary>
        {archive.limitations.map((note) => <p key={note}>{note}</p>)}
      </details>
    </section>
  );
}

export function Validation({ onError }: { onError: (v: string) => void }) {
  const [data, set] = useState<Archive>();
  const [selectedId, choose] = useState<string>();
  const [loading, spin] = useState(true);
  const [revision, refresh] = useState(0);
  const reload = () => refresh((v) => v + 1);
  useEffect(() => {
    const controller = new AbortController();
    spin(true);
    requestJson<Archive>("/api/studio/validation", { signal: controller.signal })
      .then((archive) => {
        if (!controller.signal.aborted) set(archive);
      })
      .catch((e) => {
        if (!controller.signal.aborted) onError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) spin(false);
      });
    return () => controller.abort();
  }, [revision]);
  const entry = data?.benchmarks.find((d) => d.id === selectedId) ?? data?.benchmarks[0];
  if (!entry || !data)
    return (
      <div className="ms-paper">
        <button className="ms-outline" onClick={reload} disabled={loading}>
          {loading ? "Reading validation archive…" : "Read validation archive"}
        </button>
      </div>
    );
  return (
    <div className="ms-lab ms-validation">
      <aside>
        <div className="ms-title"><ClipboardCheck /> Validation</div>
        <h4>Original benchmarks <Status value={data.verdict} /></h4>
        {data.benchmarks.map((b) => (
          <button className="ms-bench" key={b.id} onClick={() => choose(b.id)} aria-pressed={b.id === entry.id}>
            <b>{b.code}</b>
            <Status value={b.verdict} />
            <p>{b.title}</p>
            <small><History />{1 + (b.comparisons?.length || 0)} {b.comparisons?.length ? "datasets" : "dataset"}</small>
          </button>
        ))}
        <div className="ms-check-bands">
          <h4>Absolute error bands</h4>
          <div><Status value="PASS" />Up to {data.thresholds_pct.pass}%</div>
          <div><Status value="REVIEW" />Over {data.thresholds_pct.pass}% to {data.thresholds_pct.review}%</div>
          <div><Status value="FAIL" />Over {data.thresholds_pct.review}%</div>
          <p>These limits screen individual metrics. They do not establish accuracy for the active vessel.</p>
        </div>
      </aside>
      <BenchmarkView revision={revision} key={entry.id} archive={data} entry={entry} refresh={reload} loading={loading} />
    </div>
  );
}

function StudyAdvice({ study, select }: { study: Study; select: (index: number) => void }) {
  const { advice, axes, rows } = study;
  if (!advice) return <p>This archived study predates eligibility and model checks. Run it again for current guidance.</p>;
  const index = advice.best_index;
  const best = index == null ? null : rows[index];
  return (
    <div className="ms-study-guide">
      <div className="ms-study-strip">
        <div>Eligible trials<strong>{advice.eligible} / {rows.length}</strong></div>
        {best && index != null ? <>
          <div>{axes[2][0] === 1 ? "Lowest" : "Highest"} {axes[1][0]}<strong>{fmt(best.y)}</strong></div>
          <div>{axes[1][1]}<strong>{fmt(best.z)}</strong></div>
          <button className="ms-outline" onClick={() => select(index)}>Best trial · {index + 1}<ChevronRight /></button>
        </> : <b>No recommendation</b>}
      </div>
      <p>{advice.message}</p>
    </div>
  );
}

type Prediction = {
  estimate: number;
  sigma: number;
  metric: string;
  lower: number;
  upper: number;
  level: number;
  interval_method: string;
  calibrated: boolean;
  fingerprint: string;
};

const percent = (fraction: number | null | undefined) =>
  fraction == null ? "—" : Number((100 * fraction).toFixed(1)) + "%";

function ModelReview({ study, selected }: { study: Study; selected: number }) {
  const { advice, axes, rows, gp } = study;
  const next = advice?.next;
  const warnings = advice?.warnings || [];
  const current = rows[selected];
  const [query, change] = useState<string[]>(() =>
    study.request.lower.map((lo: number, i: number) => String(+((lo + study.request.upper[i]) / 2).toPrecision(6))),
  );
  const [answer, show] = useState<Prediction>();
  const [error, setError] = useState("");
  const [pending, wait] = useState(false);
  const inBounds = query.every((v, i) =>
    v !== "" && Number.isFinite(+v) && +v >= study.request.lower[i] && +v <= study.request.upper[i]);
  function setQuery(values: string[]) {
    change(values);
    show(undefined);
    setError("");
  }
  async function predict() {
    if (pending || !gp?.prediction_enabled || !inBounds) return;
    wait(true);
    show(undefined);
    setError("");
    try {
      const params = new URLSearchParams({ a: query[0], b: query[1] });
      const r = await requestJson<Prediction>("/api/studio/studies/" + study.study_id + "/prediction?" + params);
      if (r.fingerprint !== study.fingerprint) throw new Error("The study inputs changed. Reopen the saved experiment.");
      show(r);
    } catch (e: any) {
      setError(e.message);
    } finally {
      wait(false);
    }
  }
  if (!advice && !gp) return null;
  return (
    <div className="ms-model-review">
      {next && <div className="ms-suggest">
        <div>
          <b><Compass aria-hidden="true" />Suggested next trial</b>
          <span className="ms-tag">Unevaluated</span>
          <span>{axes[0][0]} <strong>{fmt(next.a)}</strong></span>
          <span>{axes[0][1]} <strong>{fmt(next.b)}</strong></span>
        </div>
        <p>{next.reason}</p>
      </div>}
      {gp && <>
        <div className="ms-model-head">
          <b>{gp.model || "Gaussian process"} · {axes[1][0]}</b>
          <span className={"ms-tag " + (gp.prediction_enabled ? "" : "REVIEW")}>
            {gp.prediction_enabled ? gp.interval_method : "Prediction disabled"}
          </span>
        </div>
        <div className="ms-study-strip">
          <div>Fit / calibration / holdout<strong>{gp.fit ?? "—"} / {gp.calibration ?? "—"} / {gp.holdout}</strong></div>
          <div>Holdout RMSE<strong>{fmt(gp.rmse)}</strong></div>
          <div>RMSE / fit range<strong>{percent(gp.rmse_fraction)}</strong></div>
          <div>Interval coverage<strong>{percent(gp.coverage)}</strong></div>
        </div>
        <p>Holdout error and coverage are measured against screening calculations for this study.
          Holdout MAE is {fmt(gp.mae)} in the same units. Verify the design independently.</p>
        {gp.reason && !warnings.includes(gp.reason) && <p role="alert">{gp.reason}</p>}
      </>}
      {warnings.length > 0 && <ul className="ms-model-warnings">
        {warnings.map((message, i) => <li key={i}><TriangleAlert aria-hidden="true" />{message}</li>)}
      </ul>}
      {gp?.prediction_enabled && <details className="ms-predict">
        <summary>Interpolate within this experiment</summary>
        <div>
          {axes[0].map((v, i) => (
            <label key={v}>{v}
              <input type="number" step="any" value={query[i]} disabled={pending}
                min={study.request.lower[i]} max={study.request.upper[i]}
                onChange={(e) => setQuery(query.map((a, j) => (i === j ? e.target.value : a)))} />
            </label>
          ))}
          <button className="ms-primary" disabled={pending || !inBounds} onClick={predict}>
            {pending ? "Estimating…" : "Estimate"}
          </button>
        </div>
        <div>
          {next && <button className="ms-outline" disabled={pending}
            onClick={() => setQuery([String(next.a), String(next.b)])}>
            <Compass aria-hidden="true" />Load suggestion
          </button>}
          {current && <button className="ms-outline" disabled={pending}
            onClick={() => setQuery([String(current.a), String(current.b)])}>
            Use trial {selected + 1}
          </button>}
        </div>
        <p role="status" aria-live="polite">
          {!inBounds ? "Enter a value within each input’s bounds." :
            pending ? "Checking interpolation support…" : error || (answer ? <>
              Model estimate · {answer.metric} <strong>{fmt(answer.estimate)}</strong>
              {" · σ " + fmt(answer.sigma)}
              <br />
              <strong>{percent(answer.level)} {answer.calibrated ? "calibrated" : "nominal"} model interval</strong>
              {" · " + fmt(answer.lower) + " to " + fmt(answer.upper) + " · " + answer.interval_method}
              <br />
              This estimate covers the first objective only. Check secondary limits with a direct calculation.
            </> : "The point must lie inside the training region with sufficiently low uncertainty. A suggested trial may require a direct calculation.")}
        </p>
      </details>}
    </div>
  );
}
