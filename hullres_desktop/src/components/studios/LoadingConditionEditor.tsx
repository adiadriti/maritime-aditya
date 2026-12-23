import { CheckCircle2, Plus, RotateCcw, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

type Weight = {
  name: string;
  mass_t: string;
  kg_m: string;
  lcg_m: string;
  tcg_m: string;
  free_surface_moment_tm: string;
};

type LoadingOutcomeSnapshot = {
  mode: "Direct CG" | "Weight schedule";
  revision: number;
  appliedAt: string;
  before: {
    mode: string;
    kg: string;
    lcg: string;
    tcg: string;
    fsm: string;
    mass_t: number | null;
  };
  after: {
    mode: string;
    kg: string;
    lcg: string;
    tcg: string;
    fsm: string;
    mass_t: number | null;
    itemCount: number;
  };
  previousPayload: Record<string, unknown>;
};

type Props = {
  value: Record<string, unknown>;
  displacement?: number;
  trimDeg?: number;
  gmM?: number | null;
  onApply: (patch: Record<string, unknown>) => Promise<unknown> | void;
  onUndo?: () => void;
  canUndo?: boolean;
};

const blank = (name = ""): Weight => ({
  name,
  mass_t: "",
  kg_m: "",
  lcg_m: "",
  tcg_m: "0",
  free_surface_moment_tm: "0",
});

const valid = (v: string) => v.trim() !== "" && Number.isFinite(Number(v));
const nullable = (v: string) => (valid(v) ? Number(v) : null);
const weightFields = [
  ["mass_t", "Mass [t]"],
  ["kg_m", "KG [m]"],
  ["lcg_m", "LCG [m]"],
  ["tcg_m", "TCG [m]"],
  ["free_surface_moment_tm", "FSM [t·m]"],
] as const;

function formatAdaptiveMass(massT: number): string {
  if (!Number.isFinite(massT)) return "—";
  if (Math.abs(massT) > 0 && Math.abs(massT) < 0.1) {
    return `${(massT * 1000).toFixed(1)} kg (${massT.toFixed(4)} t)`;
  }
  return `${Number(massT.toPrecision(5))} t`;
}

function NumberField({
  label,
  value,
  onChange,
  placeholder,
  min,
  ariaLabel,
}: {
  label: string;
  value: string;
  onChange: (next: string) => void;
  placeholder?: string;
  min?: number;
  ariaLabel?: string;
}) {
  return (
    <label className="min-w-0 space-y-1">
      <span className="block text-[10px] font-medium text-[var(--text-secondary)] truncate" title={label}>
        {label}
      </span>
      <input
        type="number"
        inputMode="decimal"
        aria-label={ariaLabel || label}
        value={value}
        step="any"
        min={min}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        className="block w-full min-w-0 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-1 font-mono tabular-nums text-[11px] text-[var(--text-primary)] focus:border-sky-500 outline-none"
      />
    </label>
  );
}

export function LoadingConditionEditor({
  value,
  displacement,
  trimDeg,
  gmM,
  onApply,
  onUndo,
  canUndo,
}: Props) {
  const initial = Array.isArray(value.loading_items) ? value.loading_items : [];
  const [schedule, setSchedule] = useState(initial.length > 0);
  const [scheduleLayout, setScheduleLayout] = useState<"cards" | "table">("cards");
  const [rows, setRows] = useState<Weight[]>(() =>
    initial.length
      ? initial.map((row: any) => {
          const item = blank();
          for (const key of Object.keys(item) as (keyof Weight)[]) {
            item[key] = String(row[key] ?? item[key]);
          }
          return item;
        })
      : [blank("Lightship")]
  );
  const [kg, setKg] = useState(String(value.kg ?? ""));
  const [lcg, setLcg] = useState(String(value.lcg ?? ""));
  const [tcg, setTcg] = useState(String(value.tcg ?? 0));
  const [fsm, setFsm] = useState(String(value.free_surface_moment_tm ?? 0));
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [undoStatus, setUndoStatus] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<LoadingOutcomeSnapshot | null>(null);
  const revRef = useRef(0);
  const dirtyRef = useRef(false);
  const valueKey = JSON.stringify(value || {});
  const lastSyncedKeyRef = useRef<string>(valueKey);

  // Sync only when serialized external value actually changes (e.g. Undo or project reload) and user has no unapplied draft
  useEffect(() => {
    if (valueKey === lastSyncedKeyRef.current) return;
    if (dirtyRef.current) return;
    lastSyncedKeyRef.current = valueKey;
    const extItems = Array.isArray(value.loading_items) ? value.loading_items : [];
    setSchedule(extItems.length > 0);
    if (extItems.length > 0) {
      setRows(
        extItems.map((row: any) => {
          const item = blank();
          for (const key of Object.keys(item) as (keyof Weight)[]) {
            item[key] = String(row[key] ?? item[key]);
          }
          return item;
        })
      );
    }
    setKg(value.kg != null ? String(value.kg) : "");
    setLcg(value.lcg != null ? String(value.lcg) : "");
    setTcg(String(value.tcg ?? 0));
    setFsm(String(value.free_surface_moment_tm ?? 0));
  }, [valueKey, value]);

  const total = rows.reduce((sum, row) => sum + (valid(row.mass_t) ? Number(row.mass_t) : 0), 0);
  const kgMean =
    total > 0
      ? rows.reduce((sum, row) => sum + Number(row.mass_t || 0) * Number(row.kg_m || 0), 0) / total
      : 0;
  const lcgMean =
    total > 0
      ? rows.reduce((sum, row) => sum + Number(row.mass_t || 0) * Number(row.lcg_m || 0), 0) / total
      : 0;
  const tcgMean =
    total > 0
      ? rows.reduce((sum, row) => sum + Number(row.mass_t || 0) * Number(row.tcg_m || 0), 0) / total
      : 0;
  const sumMoments = schedule
    ? rows.reduce((s, row) => s + (valid(row.free_surface_moment_tm) ? Number(row.free_surface_moment_tm) : 0), 0)
    : 0;

  // Explicit row-level validation reasons at Apply (H6)
  const validationMessages: string[] = [];
  if (schedule) {
    rows.forEach((row, idx) => {
      const label = row.name.trim() || `Row ${idx + 1}`;
      if (!valid(row.mass_t) || Number(row.mass_t) <= 0) {
        validationMessages.push(`${label}: enter positive Mass > 0 t.`);
      }
      if (!valid(row.kg_m)) {
        validationMessages.push(`${label}: enter KG [m].`);
      }
      if (!valid(row.lcg_m)) {
        validationMessages.push(`${label}: enter LCG [m] (+fwd midships).`);
      }
      if (!valid(row.tcg_m)) {
        validationMessages.push(`${label}: enter TCG [m] (+stbd).`);
      }
      if (!valid(row.free_surface_moment_tm) || Number(row.free_surface_moment_tm) < 0) {
        validationMessages.push(`${label}: FSM must be ≥ 0 t·m.`);
      }
    });
  } else {
    if (!valid(tcg)) {
      validationMessages.push("Direct CG: enter numeric TCG [m] (0 for centerline).");
    }
  }
  const invalidFsm = !valid(fsm) || Number(fsm) < 0 || (Number(fsm) > 0 && sumMoments > 0);
  if (invalidFsm) {
    validationMessages.push("Free-surface moment must be ≥ 0; set global FSM to 0 when entering per-row moments.");
  }

  const weightsValid =
    rows.length > 0 &&
    rows.every(
      (row) =>
        weightFields.every(([key]) => valid(row[key])) &&
        Number(row.mass_t) > 0 &&
        Number(row.free_surface_moment_tm) >= 0
    );
  const mismatch =
    schedule &&
    weightsValid &&
    displacement != null &&
    displacement > 0 &&
    Math.abs(total - displacement) > 0.005 * Math.max(total, displacement);
  const cannotApply = pending || validationMessages.length > 0;

  function update(index: number, key: keyof Weight, val: string) {
    dirtyRef.current = true;
    setUndoStatus(null);
    setRows((existing) => existing.map((row, i) => (i === index ? { ...row, [key]: val } : row)));
  }

  const appliedModeLabel = initial.length > 0 ? "Weight schedule" : "Direct CG";
  const viewingModeLabel = schedule ? "Weight schedule" : "Direct CG";
  const isKgUnknownView = !schedule && !valid(kg);
  const hasModeSwitchPending = viewingModeLabel !== appliedModeLabel;
  const dispDiffPct =
    displacement != null && displacement > 0 && schedule && weightsValid
      ? ((total - displacement) / displacement) * 100
      : null;

  async function apply() {
    setError("");
    setUndoStatus(null);
    if (validationMessages.length > 0) {
      setError(validationMessages[0]);
      return;
    }
    setPending(true);
    const prevStabilityPayload = {
      stability: {
        kg: value.kg ?? null,
        kg_unknown: Boolean(value.kg_unknown ?? (value.kg == null && initial.length === 0)),
        tcg: Number(value.tcg ?? 0),
        lcg: value.lcg ?? null,
        free_surface_moment_tm: Number(value.free_surface_moment_tm ?? 0),
        loading_items: initial,
      },
    };
    const beforeMass =
      initial.length > 0
        ? initial.reduce((s: number, r: any) => s + Number(r?.mass_t || 0), 0)
        : displacement ?? null;
    const beforeKg =
      initial.length > 0 && beforeMass && beforeMass > 0
        ? `${(initial.reduce((s: number, r: any) => s + Number(r?.mass_t || 0) * Number(r?.kg_m || 0), 0) / beforeMass).toFixed(3)} m`
        : value.kg != null
        ? `${Number(value.kg).toFixed(3)} m`
        : "Unknown";
    const beforeSnap = {
      mode: appliedModeLabel,
      kg: beforeKg,
      lcg: value.lcg != null ? `${Number(value.lcg).toFixed(3)} m` : "At LCB",
      tcg: `${Number(value.tcg ?? 0).toFixed(3)} m`,
      fsm: `${Number(value.free_surface_moment_tm ?? 0).toFixed(3)} t·m`,
      mass_t: beforeMass,
    };

    try {
      const loading_items = schedule
        ? rows.map((row) => ({
            name: row.name.trim() || "Weight Item",
            mass_t: Number(row.mass_t),
            kg_m: Number(row.kg_m),
            lcg_m: Number(row.lcg_m),
            tcg_m: Number(row.tcg_m),
            free_surface_moment_tm: Number(row.free_surface_moment_tm),
          }))
        : [];
      await onApply({
        stability: {
          kg: schedule ? null : nullable(kg),
          kg_unknown: !schedule && !valid(kg),
          tcg: schedule ? 0 : Number(tcg),
          lcg: schedule ? null : nullable(lcg),
          free_surface_moment_tm: Number(fsm),
          loading_items,
        },
      });
      dirtyRef.current = false;
      lastSyncedKeyRef.current = "";
      revRef.current += 1;
      setOutcome({
        mode: schedule ? "Weight schedule" : "Direct CG",
        revision: revRef.current,
        appliedAt: new Date().toLocaleTimeString(),
        before: beforeSnap,
        after: {
          mode: schedule ? "Weight schedule" : "Direct CG",
          kg: schedule ? `${kgMean.toFixed(3)} m` : valid(kg) ? `${Number(kg).toFixed(3)} m` : "Unknown",
          lcg: schedule ? `${lcgMean.toFixed(3)} m` : valid(lcg) ? `${Number(lcg).toFixed(3)} m` : "At LCB",
          tcg: schedule ? `${tcgMean.toFixed(3)} m` : `${Number(tcg).toFixed(3)} m`,
          fsm: `${(schedule && sumMoments > 0 ? sumMoments : Number(fsm)).toFixed(3)} t·m`,
          mass_t: schedule ? total : displacement ?? null,
          itemCount: loading_items.length,
        },
        previousPayload: prevStabilityPayload,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not apply the loading condition.");
    } finally {
      setPending(false);
    }
  }

  async function handleUndoOutcome() {
    if (!outcome) return;
    setError("");
    setPending(true);
    try {
      const prevStability = (outcome.previousPayload as { stability?: Record<string, any> })?.stability || {};
      const prevItems = Array.isArray(prevStability.loading_items) ? prevStability.loading_items : [];
      dirtyRef.current = false;
      lastSyncedKeyRef.current = "";
      await onApply(outcome.previousPayload);
      setSchedule(prevItems.length > 0);
      if (prevItems.length > 0) {
        setRows(
          prevItems.map((row: any) => {
            const item = blank();
            for (const key of Object.keys(item) as (keyof Weight)[]) {
              item[key] = String(row[key] ?? item[key]);
            }
            return item;
          })
        );
      }
      setKg(prevStability.kg != null ? String(prevStability.kg) : "");
      setLcg(prevStability.lcg != null ? String(prevStability.lcg) : "");
      setTcg(String(prevStability.tcg ?? 0));
      setFsm(String(prevStability.free_surface_moment_tm ?? 0));
      setOutcome(null);
      setUndoStatus("Undid loading change — restored previous loading condition.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not undo loading change.");
    } finally {
      setPending(false);
    }
  }

  return (
    <section
      className="space-y-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5"
      aria-label="Loading condition"
    >
      <div className="flex flex-wrap items-center justify-between gap-1 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <strong>Loading Condition</strong>
          <span className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
            Applied: {appliedModeLabel}
          </span>
          {hasModeSwitchPending && (
            <span className="px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/35 font-mono text-[9.5px] font-bold">
              Viewing: {viewingModeLabel} (unapplied)
            </span>
          )}
        </div>
        <span className="font-mono tabular-nums text-[10.5px] text-[var(--text-muted)]">
          {displacement != null ? `Hydro Δ ${formatAdaptiveMass(displacement)}` : "Current scale"}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-1 rounded bg-[var(--bg-panel)] p-0.5 border border-[var(--border-subtle)]">
        {["Direct CG", "Weight schedule"].map((label, i) => (
          <button
            type="button"
            key={label}
            aria-pressed={schedule === Boolean(i)}
            onClick={() => {
              dirtyRef.current = true;
              setUndoStatus(null);
              setSchedule(Boolean(i));
            }}
            className={`rounded px-1.5 py-1 text-[10.5px] font-semibold transition-colors ${
              schedule === Boolean(i)
                ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="text-[10px] text-[var(--text-muted)] leading-snug">
        Switching tabs previews entries locally without committing — click <strong>Apply loading</strong> below to update hydrostatics &amp; stability.
      </div>

      {schedule ? (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="text-[10.5px] text-[var(--text-secondary)] leading-snug flex-1 min-w-[180px]">
              Enter lightship + deadweight items at current workspace scale. Total mass should match{" "}
              <span className="font-mono">Δ</span> (±0.5%) for intact stability <span className="font-mono">GM_T / GZ</span>.
            </div>
            <div
              role="group"
              aria-label="Weight schedule editor layout"
              className="inline-flex rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-0.5 text-[10px] font-semibold shrink-0"
            >
              <button
                type="button"
                aria-pressed={scheduleLayout === "cards"}
                onClick={() => setScheduleLayout("cards")}
                className={`px-1.5 py-0.5 rounded transition-colors ${
                  scheduleLayout === "cards"
                    ? "bg-adriti-navy text-white dark:bg-sky-600"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Stacked
              </button>
              <button
                type="button"
                aria-pressed={scheduleLayout === "table"}
                onClick={() => setScheduleLayout("table")}
                className={`px-1.5 py-0.5 rounded transition-colors ${
                  scheduleLayout === "table"
                    ? "bg-adriti-navy text-white dark:bg-sky-600"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Table ↔
              </button>
            </div>
          </div>

          {scheduleLayout === "cards" ? (
            <div
              data-testid="weight-schedule-stacked-list"
              className="space-y-2 max-h-72 overflow-y-auto pr-0.5"
            >
              {rows.map((row, idx) => (
                <div
                  key={idx}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5 min-w-0 flex-1">
                      <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] font-mono text-[9.5px] font-bold text-[var(--text-muted)] shrink-0">
                        #{idx + 1}
                      </span>
                      <input
                        aria-label={`Weight ${idx + 1} name`}
                        value={row.name}
                        placeholder={`Item ${idx + 1} (e.g. Lightship)`}
                        className="w-full min-w-0 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-primary)] outline-none focus:border-sky-500"
                        onChange={(e) => update(idx, "name", e.target.value)}
                      />
                    </div>
                    <button
                      type="button"
                      aria-label={`Remove weight ${idx + 1}`}
                      disabled={rows.length === 1}
                      title={rows.length === 1 ? "At least one weight item required" : `Remove item #${idx + 1}`}
                      className="rounded p-1 hover:bg-red-500/15 text-red-500 disabled:opacity-30 shrink-0"
                      onClick={() => {
                        dirtyRef.current = true;
                        setUndoStatus(null);
                        setRows(rows.filter((_, i) => i !== idx));
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                    {weightFields.map(([key, label]) => (
                      <label key={key} className="min-w-0 space-y-0.5">
                        <span className="block text-[9.5px] font-medium text-[var(--text-muted)] truncate" title={label}>
                          {label}
                        </span>
                        <input
                          type="number"
                          inputMode="decimal"
                          step="any"
                          min={key === "mass_t" || key === "free_surface_moment_tm" ? 0 : undefined}
                          aria-label={`Weight ${idx + 1} ${label}`}
                          value={row[key]}
                          placeholder="0"
                          onChange={(e) => update(idx, key, e.target.value)}
                          className="w-full min-w-0 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-right font-mono tabular-nums text-[10.5px] text-[var(--text-primary)] outline-none focus:border-sky-500"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              ))}
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1.5 font-mono tabular-nums text-[10px] grid grid-cols-2 gap-x-2 gap-y-0.5">
                <div>
                  <span className="font-sans text-[var(--text-muted)]">Items ({rows.length}) Mass: </span>
                  <strong className="text-[var(--text-primary)]">{formatAdaptiveMass(total)}</strong>
                </div>
                <div>
                  <span className="font-sans text-[var(--text-muted)]">KG: </span>
                  <strong>{total > 0 ? `${kgMean.toFixed(3)} m` : "—"}</strong>
                </div>
                <div>
                  <span className="font-sans text-[var(--text-muted)]">LCG / TCG: </span>
                  <span>{total > 0 ? `${lcgMean.toFixed(3)} / ${tcgMean.toFixed(3)} m` : "—"}</span>
                </div>
                <div>
                  <span className="font-sans text-[var(--text-muted)]">Σ FSM: </span>
                  <span>{sumMoments.toFixed(3)} t·m</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-1">
              <div className="text-[9.5px] font-mono text-sky-700 dark:text-sky-300 flex items-center justify-between px-0.5">
                <span>Wide schedule table</span>
                <span>↔ Scroll horizontally for LCG / TCG / FSM</span>
              </div>
              <div className="overflow-x-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] max-h-64 overflow-y-auto">
                <table className="w-full min-w-[460px] text-[10.5px] border-collapse tabular-nums">
                  <thead className="bg-[var(--bg-card)] text-[var(--text-muted)] border-b border-[var(--border-subtle)] sticky top-0 z-10">
                    <tr>
                      <th className="px-1.5 py-1 text-left font-semibold">Item</th>
                      <th className="px-1 py-1 text-right font-semibold">Mass [t]</th>
                      <th className="px-1 py-1 text-right font-semibold">KG [m]</th>
                      <th className="px-1 py-1 text-right font-semibold">LCG [m]</th>
                      <th className="px-1 py-1 text-right font-semibold">TCG [m]</th>
                      <th className="px-1 py-1 text-right font-semibold">FSM [t·m]</th>
                      <th className="px-1 py-1 text-center font-semibold">Del</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]/60">
                    {rows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-[var(--bg-hover)]/40">
                        <td className="p-1">
                          <input
                            aria-label={`Weight ${idx + 1} name`}
                            value={row.name}
                            placeholder={`Item ${idx + 1}`}
                            className="w-28 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[10.5px] text-[var(--text-primary)] outline-none focus:border-sky-500"
                            onChange={(e) => update(idx, "name", e.target.value)}
                          />
                        </td>
                        {weightFields.map(([key, label]) => (
                          <td key={key} className="p-1">
                            <input
                              type="number"
                              inputMode="decimal"
                              step="any"
                              min={key === "mass_t" || key === "free_surface_moment_tm" ? 0 : undefined}
                              aria-label={`Weight ${idx + 1} ${label}`}
                              value={row[key]}
                              placeholder="0"
                              onChange={(e) => update(idx, key, e.target.value)}
                              className="w-16 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1 py-0.5 text-right font-mono tabular-nums text-[10.5px] text-[var(--text-primary)] outline-none focus:border-sky-500"
                            />
                          </td>
                        ))}
                        <td className="p-1 text-center">
                          <button
                            type="button"
                            aria-label={`Remove weight ${idx + 1}`}
                            disabled={rows.length === 1}
                            className="rounded p-1 hover:bg-red-500/15 text-red-500 disabled:opacity-30"
                            onClick={() => {
                              dirtyRef.current = true;
                              setUndoStatus(null);
                              setRows(rows.filter((_, i) => i !== idx));
                            }}
                          >
                            <Trash2 size={12} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot className="sticky bottom-0 z-10 bg-[var(--bg-card)] border-t-2 border-[var(--border-subtle)] font-mono tabular-nums text-[10px]">
                    <tr>
                      <td className="px-1.5 py-1.5 font-sans font-bold text-[var(--text-primary)]">
                        Total ({rows.length})
                      </td>
                      <td className="px-1 py-1.5 text-right font-bold text-[var(--text-primary)]">
                        {formatAdaptiveMass(total)}
                      </td>
                      <td className="px-1 py-1.5 text-right font-semibold">{total > 0 ? kgMean.toFixed(3) : "—"}</td>
                      <td className="px-1 py-1.5 text-right font-semibold">{total > 0 ? lcgMean.toFixed(3) : "—"}</td>
                      <td className="px-1 py-1.5 text-right font-semibold">{total > 0 ? tcgMean.toFixed(3) : "—"}</td>
                      <td className="px-1 py-1.5 text-right font-semibold">{sumMoments.toFixed(3)}</td>
                      <td />
                    </tr>
                  </tfoot>
                </table>
              </div>
            </div>
          )}

          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-[10.5px] font-semibold hover:bg-[var(--bg-hover)]"
              onClick={() => {
                dirtyRef.current = true;
                setUndoStatus(null);
                setRows([...rows, blank()]);
              }}
            >
              <Plus size={12} /> Add weight row
            </button>
            <div aria-live="polite" className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
              {weightsValid
                ? `${formatAdaptiveMass(total)} · KG ${kgMean.toFixed(3)} m`
                : "Incomplete weight row"}
            </div>
          </div>

          {displacement != null && displacement > 0 && weightsValid && (
            <div
              className={`rounded border px-2 py-1.5 text-[10px] font-mono tabular-nums flex flex-wrap items-center justify-between gap-1 ${
                mismatch
                  ? "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300"
                  : "border-emerald-500/35 bg-emerald-500/8 text-emerald-800 dark:text-emerald-300"
              }`}
            >
              <span>
                Total {formatAdaptiveMass(total)} vs Hydro Δ {formatAdaptiveMass(displacement)}
              </span>
              <span className="font-bold">
                {dispDiffPct !== null ? `${dispDiffPct >= 0 ? "+" : ""}${dispDiffPct.toFixed(2)}%` : "—"} ·{" "}
                {mismatch ? "Exceeds ±0.5% tolerance" : "Balanced ✓"}
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-2">
          {/* Row 1: KG paired directly with Clear KG (Unknown) */}
          <div className="grid grid-cols-[1fr_auto] items-end gap-1.5">
            <NumberField
              label="KG above keel [m]"
              value={kg}
              onChange={(v) => {
                dirtyRef.current = true;
                setUndoStatus(null);
                setKg(v);
              }}
              placeholder="Unknown (GM/GZ omitted)"
            />
            <button
              type="button"
              onClick={() => {
                dirtyRef.current = true;
                setUndoStatus(null);
                setKg("");
              }}
              title="Clear KG so vertical CG is marked Unknown (Ship dynamics will use assumed KG)"
              className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-1 px-2 text-[10.5px] font-semibold hover:bg-[var(--bg-hover)] whitespace-nowrap"
            >
              Clear KG (Unknown)
            </button>
          </div>
          {isKgUnknownView && (
            <div className="px-2 py-1 rounded border border-amber-500/35 bg-amber-500/10 text-[10px] text-amber-800 dark:text-amber-300">
              <strong>KG Unknown:</strong> Intact GM/GZ stability checks are skipped until KG is provided; Ship Dynamics falls back to an assumed KG estimate.
            </div>
          )}

          {/* Row 2: LCG & TCG paired cleanly */}
          <div className="grid grid-cols-2 gap-1.5">
            <NumberField
              label="LCG [m] (+fwd midships)"
              value={lcg}
              onChange={(v) => {
                dirtyRef.current = true;
                setUndoStatus(null);
                setLcg(v);
              }}
              placeholder="At LCB"
            />
            <NumberField
              label="TCG [m] (+starboard)"
              value={tcg}
              onChange={(v) => {
                dirtyRef.current = true;
                setUndoStatus(null);
                setTcg(v);
              }}
            />
          </div>
        </div>
      )}

      {sumMoments > 0 && Number(fsm) === 0 ? (
        <p className="font-mono tabular-nums text-[10.5px] text-[var(--text-secondary)]">
          Summed Free-Surface Moment: {Number(sumMoments.toPrecision(5))} t·m
        </p>
      ) : (
        <NumberField
          label="Total transverse free-surface moment [t·m]"
          min={0}
          value={fsm}
          onChange={(v) => {
            dirtyRef.current = true;
            setUndoStatus(null);
            setFsm(v);
          }}
        />
      )}

      <p className="text-[10px] text-[var(--text-muted)] leading-snug">
        Conventions: <strong>+LCG</strong> fwd midships · <strong>+TCG</strong> stbd · <strong>KG</strong> above keel.
      </p>

      {initial.length > 0 && !schedule && (
        <p className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-800 dark:text-amber-300">
          Warning: applying Direct CG will replace the currently saved {initial.length}-item weight schedule.
        </p>
      )}

      {validationMessages.length > 0 && (
        <div
          role="status"
          className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-800 dark:text-amber-300 space-y-0.5"
        >
          <div className="font-bold">Apply blocked — fix before applying:</div>
          {validationMessages.slice(0, 3).map((msg, i) => (
            <div key={i}>• {msg}</div>
          ))}
        </div>
      )}

      {error && (
        <p role="alert" className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10.5px] text-rose-600 dark:text-rose-400">
          {error}
        </p>
      )}

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={cannotApply}
          onClick={apply}
          className="ms-cta-execute flex-1 rounded py-1.5 px-2.5 text-[11px] font-semibold disabled:opacity-45 transition-colors"
        >
          {pending ? "Applying loading…" : "Apply loading"}
        </button>
        {(outcome || canUndo) && (
          <button
            type="button"
            disabled={pending}
            onClick={() => (outcome ? handleUndoOutcome() : onUndo?.())}
            title="Restore previous loading condition"
            className="px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold flex items-center gap-1 shrink-0"
          >
            <RotateCcw className="w-3 h-3" /> Undo
          </button>
        )}
      </div>

      {undoStatus && (
        <p
          role="status"
          data-testid="loading-undo-status"
          className="rounded border border-sky-500/40 bg-sky-500/10 px-2 py-1 text-[10.5px] text-sky-800 dark:text-sky-300 font-medium"
        >
          {undoStatus}
        </p>
      )}

      {outcome && (
        <div
          data-testid="loading-applied-outcome"
          className="rounded-md border border-emerald-500/40 bg-emerald-500/10 p-2 space-y-1 text-[10px]"
        >
          <div className="flex items-center justify-between gap-1">
            <span className="font-bold text-emerald-700 dark:text-emerald-300 flex items-center gap-1">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Applied {outcome.mode} (rev #{outcome.revision})
            </span>
            <span className="font-mono text-[var(--text-muted)]">{outcome.appliedAt}</span>
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 font-mono text-[var(--text-secondary)]">
            <span>KG: {outcome.before.kg} → <strong className="text-[var(--text-primary)]">{outcome.after.kg}</strong></span>
            <span>LCG: {outcome.before.lcg} → <strong className="text-[var(--text-primary)]">{outcome.after.lcg}</strong></span>
            <span>TCG: {outcome.before.tcg} → <strong className="text-[var(--text-primary)]">{outcome.after.tcg}</strong></span>
            <span>
              Mass:{" "}
              {outcome.before.mass_t != null ? formatAdaptiveMass(outcome.before.mass_t) : "—"} →{" "}
              <strong className="text-[var(--text-primary)]">
                {outcome.after.mass_t != null ? formatAdaptiveMass(outcome.after.mass_t) : "—"}
              </strong>
            </span>
          </div>
          {(trimDeg !== undefined || gmM != null) && (
            <div className="font-mono text-[9.5px] text-[var(--text-muted)]">
              Current equilibrium: Trim {Number(trimDeg ?? 0).toFixed(2)}°{gmM != null ? ` · GM_T ${gmM.toFixed(3)} m` : ""}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
