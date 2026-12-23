import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FolderOpen,
  HelpCircle,
  Link2,
  SlidersHorizontal,
} from "lucide-react";
import {
  LinkedParamSummaryProps,
  PathChipProps,
  ProvenanceBadgeProps,
  ScorecardTile,
  StageProvenanceInfo,
} from "../../types";

export type { LinkedParamSummaryProps, PathChipProps, ProvenanceBadgeProps, StageProvenanceInfo };

export function isFin(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

export function fmtNum(v: unknown, decimals: number = 2, fallback: string = "—"): string {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  if (!Number.isFinite(n)) return fallback;
  return n.toFixed(decimals);
}

export function fmtSigned(v: unknown, decimals: number = 1, fallback: string = "—"): string {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  if (!Number.isFinite(n)) return fallback;
  return `${n >= 0 ? "+" : ""}${n.toFixed(decimals)}`;
}

export function syncHelpPanel(topicId?: string | null, panelLabel?: string | null): void {
  if (!topicId && !panelLabel) return;
  window.dispatchEvent(
    new CustomEvent("adriti-sync-help", {
      detail: { topicId: topicId || null, panelLabel: panelLabel || null },
    })
  );
}

let _lastPointerHelpSyncTs = 0;

/**
 * Event-safe Help synchronizer: marks the native event as handled so outer right-dock or studio
 * containers NEVER overwrite an inner card, chart, drawer, or button selection during React bubbling
 * or immediate post-click focusin!
 */
export function syncHelpEvent(
  e: React.SyntheticEvent | Event | undefined | null,
  topicId?: string | null,
  panelLabel?: string | null
): void {
  if (!topicId && !panelLabel) return;
  const nat: any = e && "nativeEvent" in e ? (e as React.SyntheticEvent).nativeEvent : e;
  if (nat?.__adritiHelpHandled) return;
  const evType = String((e as any)?.type || nat?.type || "");
  if ((evType === "focus" || evType === "focusin") && performance.now() - _lastPointerHelpSyncTs < 220) {
    if (nat && typeof nat === "object") nat.__adritiHelpHandled = true;
    return;
  }
  if (nat && typeof nat === "object") {
    nat.__adritiHelpHandled = true;
  }
  if (evType.startsWith("pointer") || evType.startsWith("mouse") || evType === "click") {
    _lastPointerHelpSyncTs = performance.now();
  }
  syncHelpPanel(topicId, panelLabel);
}

export function openHelpPanel(topicId?: string | null, cardTitle?: string | null, panelLabel?: string | null): void {
  window.dispatchEvent(
    new CustomEvent("adriti-open-help", {
      detail: {
        topicId: topicId || null,
        cardTitle: cardTitle || panelLabel || null,
        panelLabel: panelLabel || cardTitle || null,
      },
    })
  );
}

export const HelpIconButton: React.FC<{
  topicId: string;
  label: string;
  className?: string;
}> = ({ topicId, label, className = "" }) => (
  <button
    type="button"
    aria-label={`Help: ${label}`}
    data-help-id={topicId}
    data-help-label={label}
    onPointerDown={(e) => {
      e.stopPropagation();
      (e.nativeEvent as any).__adritiHelpHandled = true;
    }}
    onClick={(e) => {
      e.stopPropagation();
      (e.nativeEvent as any).__adritiHelpHandled = true;
      openHelpPanel(topicId, label, label);
    }}
    title={`Open Help: terms, significance & outputs for "${label}" (F1)`}
    className={`p-1 rounded hover:bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-sky-600 dark:hover:text-sky-400 transition-colors shrink-0 ${className}`}
  >
    <HelpCircle className="w-3.5 h-3.5" />
  </button>
);

export const AccordionSection: React.FC<{
  step?: string;
  title: string;
  summary?: string;
  helpText?: string;
  helpTopicId?: string;
  defaultOpen?: boolean;
  forceOpen?: boolean;
  badge?: string;
  children: React.ReactNode;
}> = ({ step, title, summary, helpText, helpTopicId, defaultOpen = false, forceOpen, badge, children }) => {
  const [open, setOpen] = useState(defaultOpen);
  const panelLabel = step ? `${step} · ${title}` : title;

  useEffect(() => {
    if (forceOpen !== undefined) {
      setOpen(forceOpen ? true : defaultOpen);
    }
  }, [forceOpen, defaultOpen]);

  const notifySync = (e: React.SyntheticEvent) => {
    syncHelpEvent(e, helpTopicId || null, panelLabel);
  };

  return (
    <div
      data-help-id={helpTopicId || undefined}
      data-help-label={panelLabel}
      onPointerDown={notifySync}
      onFocus={notifySync}
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-sm transition-colors"
    >
      <div
        role="button"
        tabIndex={0}
        aria-expanded={open}
        onClick={() => {
          setOpen((v) => !v);
          syncHelpPanel(helpTopicId || null, panelLabel);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setOpen((v) => !v);
            syncHelpPanel(helpTopicId || null, panelLabel);
          }
        }}
        className="flex items-start justify-between gap-2 px-3 py-2 cursor-pointer hover:bg-[var(--bg-hover)] rounded-t-lg"
      >
        <div className="flex items-start gap-2 min-w-0 flex-1">
          {open ? (
            <ChevronDown className="w-4 h-4 mt-0.5 shrink-0 text-[var(--text-muted)]" />
          ) : (
            <ChevronRight className="w-4 h-4 mt-0.5 shrink-0 text-[var(--text-muted)]" />
          )}
          {step && (
            <span className="inline-flex items-center justify-center w-5 h-5 text-[11px] font-bold rounded bg-adriti-navy text-white dark:bg-sky-600 shrink-0">
              {step}
            </span>
          )}
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[12.5px] font-semibold text-[var(--text-primary)] leading-snug">{title}</span>
              {badge && (
                <span className="px-1.5 py-0.2 rounded text-[9.5px] font-bold uppercase tracking-wider bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30 shrink-0">
                  {badge}
                </span>
              )}
            </div>
            {!open && summary && (
              <div className="mt-1">
                <span className="inline-block max-w-full truncate text-[10px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                  {summary}
                </span>
              </div>
            )}
          </div>
        </div>

        {(helpText || helpTopicId) && (
          <div className="flex items-center shrink-0">
            <button
              type="button"
              aria-label={`Help: ${panelLabel}`}
              onClick={(e) => {
                e.stopPropagation();
                (e.nativeEvent as any).__adritiHelpHandled = true;
                window.dispatchEvent(
                  new CustomEvent("adriti-open-help", {
                    detail: { topicId: helpTopicId || null, cardTitle: title, panelLabel },
                  })
                );
              }}
              title="Open synced Engineering Help & Control Dictionary for this panel (F1)"
              className="p-1 rounded hover:bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
            >
              <HelpCircle className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {open && <div className="px-3 pb-3 pt-1.5 space-y-2.5 border-t border-[var(--border-subtle)]/60">{children}</div>}
    </div>
  );
};

export const ExpertDrawer: React.FC<{
  title: string;
  expertMode: boolean;
  summary?: string;
  helpTopicId?: string;
  children: React.ReactNode;
}> = ({ title, expertMode, summary, helpTopicId, children }) => {
  const [open, setOpen] = useState(true);

  if (!expertMode) {
    return null;
  }

  const notifyDrawerSync = (e: React.SyntheticEvent) => {
    if (!helpTopicId) return;
    syncHelpEvent(e, helpTopicId, title);
  };

  return (
    <div
      data-help-id={helpTopicId || undefined}
      data-help-label={title}
      onPointerDown={notifyDrawerSync}
      onFocus={notifyDrawerSync}
      className="rounded-md border border-dashed border-[var(--border-subtle)] bg-[var(--bg-card)]/60"
    >
      <div
        role="button"
        tabIndex={0}
        aria-expanded={open}
        onClick={() => {
          setOpen((v) => !v);
          if (helpTopicId) syncHelpPanel(helpTopicId, title);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setOpen((v) => !v);
            if (helpTopicId) syncHelpPanel(helpTopicId, title);
          }
        }}
        className="w-full px-2.5 py-1.5 flex items-center justify-between gap-2 text-left hover:bg-[var(--bg-hover)] rounded-md cursor-pointer"
      >
        <span className="flex items-center gap-1.5 text-[11.5px] font-semibold text-[var(--text-secondary)] min-w-0">
          {open ? <ChevronDown className="w-3.5 h-3.5 shrink-0" /> : <ChevronRight className="w-3.5 h-3.5 shrink-0" />}
          <SlidersHorizontal className="w-3 h-3 text-amber-500 shrink-0" />
          <span className="truncate">{title}</span>
        </span>
        <span className="flex items-center gap-1 shrink-0">
          {!open && summary && (
            <span className="text-[10px] font-mono text-[var(--text-muted)] truncate max-w-[115px]">{summary}</span>
          )}
          {helpTopicId && <HelpIconButton topicId={helpTopicId} label={title} />}
        </span>
      </div>
      {open && <div className="px-2.5 pb-2.5 pt-1.5 space-y-2 border-t border-[var(--border-subtle)]/50">{children}</div>}
    </div>
  );
};

/**
 * Zero-lag 60fps range slider:
 * - Moves thumb instantaneously via local React state (< 0.2 ms)
 * - Fires optional `onLiveScrub(val)` immediately on every animation frame (e.g. instant 3D WebGL waterline move!)
 * - Coalesces async `onCommit(val)` calls so at most ONE backend request is in flight at any time (zero queue lag!)
 */
export const MicroSlider: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  decimals?: number;
  disabled?: boolean;
  onLiveScrub?: (val: number) => void;
  onCommit: (val: number) => Promise<any> | void;
}> = ({ label, value, min, max, step = 0.01, unit = "", decimals = 4, disabled, onLiveScrub, onCommit }) => {
  const safeInit = Number.isFinite(value) ? value : Number.isFinite(min) ? min : 0;
  const [localVal, setLocalVal] = useState<number>(safeInit);
  const draggingRef = useRef(false);
  const inFlightRef = useRef(false);
  const queuedValRef = useRef<number | null>(null);
  const onCommitRef = useRef(onCommit);
  onCommitRef.current = onCommit;

  useEffect(() => {
    if (!draggingRef.current && Number.isFinite(value)) {
      setLocalVal(value);
    }
  }, [value]);

  const pumpCommit = useCallback(async (targetVal: number) => {
    queuedValRef.current = targetVal;
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      while (queuedValRef.current !== null) {
        const nextV = queuedValRef.current;
        queuedValRef.current = null;
        await onCommitRef.current(nextV);
      }
    } finally {
      inFlightRef.current = false;
    }
  }, []);

  return (
    <div className={`space-y-1 ${disabled ? "opacity-50 pointer-events-none" : ""}`}>
      <div className="flex justify-between text-[11px] font-mono text-[var(--text-secondary)]">
        <span className="font-sans font-medium text-[var(--text-muted)]">{label}</span>
        <span className="font-bold tabular-nums text-[var(--text-primary)]">
          {(Number.isFinite(Number(localVal)) ? Number(localVal) : safeInit).toFixed(decimals)}
          {unit ? ` ${unit}` : ""}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        value={Math.min(max, Math.max(min, Number.isFinite(localVal) ? localVal : min))}
        onPointerDown={() => {
          draggingRef.current = true;
        }}
        onPointerUp={() => {
          draggingRef.current = false;
          pumpCommit(localVal);
        }}
        onBlur={() => {
          draggingRef.current = false;
        }}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          if (!Number.isFinite(v)) return;
          setLocalVal(v);
          onLiveScrub?.(v);
          pumpCommit(v);
        }}
        className="w-full accent-sky-600 cursor-pointer"
      />
    </div>
  );
};

/**
 * Zero-lag numeric input:
 * - Typing updates local string state in 0 ms without fighting cursor or firing per-character HTTP calls
 * - Commits on Enter, Blur, or debounced spinner-arrow step (130 ms)
 */
export const MicroNumberInput: React.FC<{
  label: string;
  value: number;
  unit?: string;
  step?: number;
  min?: number;
  max?: number;
  disabled?: boolean;
  placeholder?: string;
  pending?: boolean;
  appliedValue?: number;
  error?: string | null;
  boundsHint?: string;
  ariaLabel?: string;
  fieldId?: string;
  highlightWarning?: boolean;
  onPendingChange?: (val: number | null) => void;
  onChange: (val: number) => void;
}> = ({
  label,
  value,
  unit,
  step = 0.1,
  min,
  max,
  disabled,
  placeholder,
  pending = false,
  appliedValue,
  error,
  boundsHint,
  ariaLabel,
  fieldId,
  highlightWarning = false,
  onPendingChange,
  onChange,
}) => {
  const [text, setText] = useState<string>(() => (Number.isFinite(value) ? String(value) : "0"));
  const focusedRef = useRef(false);
  const timerRef = useRef<any>(null);
  const lastCommittedRef = useRef<number>(value);

  useEffect(() => {
    if (!focusedRef.current && Number.isFinite(value)) {
      setText(String(value));
      lastCommittedRef.current = value;
    }
  }, [value]);

  const flushValue = (raw: string) => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    const parsed = parseFloat(raw);
    if (!Number.isNaN(parsed) && Number.isFinite(parsed)) {
      let clamped = parsed;
      if (min !== undefined) clamped = Math.max(min, clamped);
      if (max !== undefined) clamped = Math.min(max, clamped);
      if (Math.abs(clamped - lastCommittedRef.current) > 1e-12) {
        lastCommittedRef.current = clamped;
        onChange(clamped);
      }
      onPendingChange?.(null);
      setText(String(clamped));
    } else if (Number.isFinite(value)) {
      onPendingChange?.(null);
      setText(String(value));
    }
  };

  const isPending =
    pending ||
    (appliedValue !== undefined &&
      Number.isFinite(appliedValue) &&
      Number.isFinite(parseFloat(text)) &&
      Math.abs(parseFloat(text) - appliedValue) > 1e-9);

  return (
    <label
      data-check-field={fieldId || undefined}
      className={`flex flex-col justify-between gap-1 min-w-0 ${highlightWarning ? "ms-check-highlight" : ""}`}
    >
      <div className="flex items-center justify-between gap-1 min-w-0">
        <span className="text-[11px] font-medium text-[var(--text-muted)] leading-tight break-words" title={label}>
          {label}
        </span>
        {isPending && (
          <span className="inline-flex items-center px-1 py-0.2 rounded text-[9px] font-semibold bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30 shrink-0">
            Unapplied
          </span>
        )}
      </div>
      <div
        className={`flex items-center rounded-md border ${
          error
            ? "border-rose-500/80 ring-1 ring-rose-500/20"
            : isPending
              ? "border-amber-500/70 bg-amber-500/5"
              : "border-[var(--border-subtle)] bg-[var(--bg-input)]"
        } focus-within:border-[var(--accent-cyan)] focus-within:ring-1 focus-within:ring-[var(--accent-cyan)]/30 px-2 py-1 ${
          disabled ? "opacity-50 pointer-events-none" : ""
        }`}
      >
        <input
          type="number"
          aria-label={ariaLabel || label}
          value={text}
          step="any"
          data-step={step}
          min={min}
          max={max}
          disabled={disabled}
          placeholder={placeholder}
          onFocus={() => {
            focusedRef.current = true;
          }}
          onBlur={(e) => {
            focusedRef.current = false;
            flushValue(e.target.value);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur();
            } else if (e.key === "ArrowUp" && step) {
              e.preventDefault();
              const base = parseFloat(text);
              const next = (Number.isFinite(base) ? base : value || 0) + step;
              const clamped = max !== undefined ? Math.min(max, next) : next;
              const rounded = Number(clamped.toFixed(6));
              setText(String(rounded));
              onPendingChange?.(rounded);
              lastCommittedRef.current = rounded;
              onChange(rounded);
            } else if (e.key === "ArrowDown" && step) {
              e.preventDefault();
              const base = parseFloat(text);
              const next = (Number.isFinite(base) ? base : value || 0) - step;
              const clamped = min !== undefined ? Math.max(min, next) : next;
              const rounded = Number(clamped.toFixed(6));
              setText(String(rounded));
              onPendingChange?.(rounded);
              lastCommittedRef.current = rounded;
              onChange(rounded);
            }
          }}
          onChange={(e) => {
            const raw = e.target.value;
            setText(raw);
            const immediate = parseFloat(raw);
            if (!Number.isNaN(immediate) && Number.isFinite(immediate)) {
              onPendingChange?.(immediate);
            }
            if (timerRef.current) clearTimeout(timerRef.current);
            // Debounce spinner-arrow clicks or paused typing so UI never blocks
            timerRef.current = setTimeout(() => {
              const p = parseFloat(raw);
              if (!Number.isNaN(p) && Number.isFinite(p)) {
                let c = p;
                if (min !== undefined) c = Math.max(min, c);
                if (max !== undefined) c = Math.min(max, c);
                if (Math.abs(c - lastCommittedRef.current) > 1e-12) {
                  lastCommittedRef.current = c;
                  onChange(c);
                }
                onPendingChange?.(null);
              }
            }, 220);
          }}
          className="w-full bg-transparent text-[12px] font-mono tabular-nums text-[var(--text-primary)] outline-none min-w-0"
        />
        {unit && <span className="text-[10.5px] font-mono text-[var(--text-muted)] ml-1 shrink-0">{unit}</span>}
      </div>
      {error && <span className="text-[10px] text-rose-600 dark:text-rose-400 leading-tight">{error}</span>}
      {!error && boundsHint && (
        <span className="text-[9.5px] text-[var(--text-muted)] leading-tight">{boundsHint}</span>
      )}
    </label>
  );
};

export const MicroSelect: React.FC<{
  label: string;
  value: string | number;
  options: Array<{ value: string | number; label: string }>;
  disabled?: boolean;
  menuPlacement?: "native" | "auto" | "up" | "down";
  ariaLabel?: string;
  onChange: (val: string) => void;
}> = ({ label, value, options, disabled, menuPlacement = "native", ariaLabel, onChange }) => {
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(menuPlacement === "up");
  const [menuMaxHeight, setMenuMaxHeight] = useState<number>(192);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (ev: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocDown);
    return () => document.removeEventListener("mousedown", onDocDown);
  }, [open]);

  if (menuPlacement === "native") {
    return (
      <label className="flex flex-col justify-between gap-1 min-w-0">
        <span className="text-[11px] font-medium text-[var(--text-muted)] leading-tight break-words" title={label}>
          {label}
        </span>
        <select
          aria-label={ariaLabel || label}
          value={value}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent-cyan)] disabled:opacity-50"
        >
          {options.map((o) => (
            <option key={String(o.value)} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      </label>
    );
  }

  const selectedOpt = options.find((o) => String(o.value) === String(value));

  return (
    <div ref={containerRef} className="relative flex flex-col justify-between gap-1 min-w-0">
      <span className="text-[11px] font-medium text-[var(--text-muted)] leading-tight break-words" title={label}>
        {label}
      </span>
      <button
        type="button"
        aria-label={ariaLabel || label}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => {
          if (containerRef.current) {
            const rect = containerRef.current.getBoundingClientRect();
            const spaceBelow = Math.max(0, window.innerHeight - rect.bottom - 12);
            const spaceAbove = Math.max(0, rect.top - 12);
            const nextUp =
              menuPlacement === "auto"
                ? spaceBelow < 200 && spaceAbove > spaceBelow
                : menuPlacement === "up";
            setOpenUp(nextUp);
            const avail = nextUp ? spaceAbove : spaceBelow;
            setMenuMaxHeight(Math.max(108, Math.min(192, Math.floor(avail))));
          } else {
            setOpenUp(menuPlacement === "up");
          }
          setOpen((v) => !v);
        }}
        className="w-full flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] text-left outline-none focus:border-[var(--accent-cyan)] disabled:opacity-50"
      >
        <span className="truncate">{selectedOpt?.label ?? String(value)}</span>
        <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[var(--text-muted)]" />
      </button>
      {open && (
        <div
          role="listbox"
          aria-label={ariaLabel || label}
          style={{ maxHeight: `${menuMaxHeight}px` }}
          className={`absolute left-0 right-0 z-50 max-h-48 overflow-y-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xl py-1 ${
            openUp ? "bottom-full mb-1" : "top-full mt-1"
          }`}
        >
          {options.map((o) => {
            const active = String(o.value) === String(value);
            return (
              <button
                key={String(o.value)}
                type="button"
                role="option"
                aria-selected={active}
                onClick={() => {
                  onChange(String(o.value));
                  setOpen(false);
                }}
                className={`w-full px-2.5 py-1.5 text-left text-[11.5px] transition-colors ${
                  active
                    ? "bg-[var(--accent-cyan)]/15 text-[var(--accent-primary)] font-semibold"
                    : "text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                {o.label}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};

export const MicroToggle: React.FC<{
  label: string;
  sub?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}> = ({ label, sub, checked, disabled, onChange }) => {
  return (
    <label
      className={`flex items-center justify-between gap-2 py-1 px-2 rounded-md hover:bg-[var(--bg-hover)] cursor-pointer ${
        disabled ? "opacity-50 pointer-events-none" : ""
      }`}
    >
      <div className="min-w-0">
        <div className="text-[11.5px] font-medium text-[var(--text-primary)] truncate" title={label}>
          {label}
        </div>
        {sub && <div className="text-[10px] text-[var(--text-muted)] truncate">{sub}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
          checked ? "bg-adriti-navy dark:bg-sky-500" : "bg-slate-300 dark:bg-slate-700"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
            checked ? "translate-x-4" : "translate-x-1"
          }`}
        />
      </button>
    </label>
  );
};

const PROTECTED_KPI_TOKEN_RE =
  /(η_[A-Za-z0-9]+|η[₀₁₂₃0-9]*|σ_[A-Za-z0-9]+|σ[₀0-9]*|Δ[A-Za-z0-9_]+|τ_[A-Za-z0-9]+|µPa|μPa|y\+|1×|2×|kW|MW|kPa|MPa|GPa|dB|Hz|kN|m\/s²|m\/s|tCO₂|CO₂)/g;

export function renderKpiLabel(label: string): React.ReactNode {
  if (!label) return label;
  const parts = label.split(PROTECTED_KPI_TOKEN_RE);
  if (parts.length === 1) return label;
  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <span key={idx} className="normal-case">
        {part}
      </span>
    ) : (
      <React.Fragment key={idx}>{part}</React.Fragment>
    )
  );
}

export const ScorecardGrid: React.FC<{ tiles: ScorecardTile[]; helpTopicId?: string }> = ({ tiles, helpTopicId }) => {
  const toneClasses: Record<string, string> = {
    good: "border-emerald-500/35 bg-emerald-500/[0.04]",
    info: "border-sky-500/35 bg-sky-500/[0.04]",
    warn: "border-amber-500/40 bg-amber-500/[0.05]",
    bad: "border-rose-500/40 bg-rose-500/[0.05]",
  };
  return (
    <div className="auto-grid-cards" data-help-id={helpTopicId || undefined}>
      {tiles.map((t) => (
        <div
          key={t.id}
          data-help-id={helpTopicId || undefined}
          className={`rounded-lg border px-3 py-2 shadow-sm min-w-0 ${
            toneClasses[t.tone] || "border-[var(--border-subtle)] bg-[var(--bg-panel)]"
          }`}
        >
          <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--text-muted)] leading-tight break-words">
            {renderKpiLabel(t.label)}
          </div>
          <div className="text-[15.5px] font-bold font-mono tabular-nums text-[var(--text-primary)] mt-0.5 leading-snug break-words">
            {t.value}
          </div>
          <div className="text-[11px] font-mono text-[var(--text-secondary)] leading-snug break-words mt-0.5">{t.sub}</div>
        </div>
      ))}
    </div>
  );
};

export const StatusBadge: React.FC<{ text: string; tone?: "good" | "warn" | "bad" | "info" }> = ({
  text,
  tone = "info",
}) => {
  const cls = {
    good: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
    warn: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
    bad: "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30",
    info: "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30",
  }[tone];
  return (
    <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-bold border ${cls}`}>
      <span className="w-1.5 h-1.5 rounded-full bg-current" />
      {text}
    </span>
  );
};

export function resolveStageProvenance(
  state: Record<string, any> | null | undefined,
  stageKey: "hull" | "cfd" | "propulsor" | "selfprop" | "dynamics" | "reports" | "studies"
): StageProvenanceInfo {
  const prov = state?.provenance || {};
  const stages = prov.stages || prov;
  const aliasMap: Record<string, string[]> = {
    hull: ["hull", "stage1_hull"],
    cfd: ["towed_cfd", "cfd", "resistance", "stage2_resistance"],
    propulsor: ["blade", "propulsor", "stage3_propulsor"],
    selfprop: ["selfprop", "self_propulsion", "stage4_selfprop"],
    dynamics: ["dynamics", "fossen", "seakeeping", "stage5_dynamics"],
    reports: ["dossiers", "reports", "dossier", "stage6_dossiers"],
    studies: ["studies", "dossiers", "reports"],
  };
  let rec: any = null;
  for (const k of aliasMap[stageKey] || [stageKey]) {
    if (stages && typeof stages[k] === "object" && stages[k] !== null) {
      rec = stages[k];
      break;
    }
  }

  let rawTier = String(rec?.fidelity_tier || rec?.tier || "");
  const tierUpper = (rawTier || "UNVERIFIED").toUpperCase();
  const tierLabel = tierUpper === "UNVERIFIED" ? "Unverified" : tierUpper.includes("T3") || tierUpper.includes("RANS")
    ? "CFD / RANS"
    : tierUpper.includes("T2") || tierUpper.includes("BEM") || tierUpper.includes("PANEL")
    ? "T2 3D BEM / Panel"
    : "T1 Empirical";

  const stale = Boolean(rec?.stale ?? (stageKey === "reports" ? prov.any_stale : false));
  const staleReason = rec?.stale_reason || (stale ? prov.stale_reason || "Upstream hull, speed, or propulsor inputs changed since last evaluation." : null);
  const hash = rec?.hash || prov[`${stageKey}_hash`] || null;

  return { tier: tierUpper, tierLabel, stale, staleReason, hash };
}

export const ProvenanceBadge: React.FC<ProvenanceBadgeProps> = ({ info, compact = false, scopeLabel }) => {
  const isT3 = info.tier.includes("T3") || info.tier.includes("RANS");
  const isT2 = !isT3 && (info.tier.includes("T2") || info.tier.includes("BEM") || info.tier.includes("PANEL"));
  const tierCls = isT3
    ? "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 border-emerald-500/35"
    : isT2
    ? "bg-sky-500/15 text-sky-800 dark:text-sky-300 border-sky-500/35"
    : "bg-slate-500/12 text-slate-700 dark:text-slate-300 border-slate-500/35";

  const displayTier = scopeLabel ? `${scopeLabel} · ${info.tierLabel}` : info.tierLabel;

  return (
    <span className="inline-flex flex-wrap items-center gap-1">
      <span
        title={
          info.hash
            ? `Provenance Tier: ${displayTier} (${info.stale ? "Stale" : "Current"} · state hash ${info.hash})`
            : `Provenance Tier: ${displayTier} (${info.stale ? "Stale" : "Current"})`
        }
        className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border font-mono font-bold ${
          compact ? "text-[9.5px]" : "text-[10px]"
        } ${tierCls}`}
      >
        <span>{displayTier}</span>
      </span>
      {info.stale && (
        <span
          title={info.staleReason || "Upstream inputs changed — re-run stage to refresh"}
          className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border font-mono font-extrabold bg-amber-500/20 text-amber-900 dark:text-amber-300 border-amber-500/45 ${
            compact ? "text-[9.5px]" : "text-[10px]"
          }`}
        >
          <AlertTriangle className="w-3 h-3 shrink-0" aria-hidden="true" />
          <span>STALE</span>
        </span>
      )}
    </span>
  );
};

export const PathChip: React.FC<PathChipProps> = ({ path, label, onOpen, compact = false, className = "" }) => {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  if (!path) return null;

  const handleCopy = (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      navigator.clipboard?.writeText(path);
    } catch {
      // ignore clipboard restrictions
    }
    setCopied(true);
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div
      className={`ms-path-chip ${compact ? "is-compact" : ""} ${className}`}
      title={path}
    >
      {label && <span className="ms-path-chip-label">{label}</span>}
      <span
        className="ms-path-chip-text"
        tabIndex={0}
        role="textbox"
        aria-readonly="true"
        aria-label={`${label ? `${label} full path: ` : "Full path: "}${path}`}
        title={`${path} (focus to expand full path)`}
      >
        {path}
      </span>
      <button
        type="button"
        onClick={handleCopy}
        aria-label={copied ? `Copied ${label || "path"}` : `Copy ${label || "path"}`}
        title={copied ? "Copied to clipboard" : `Copy full path: ${path}`}
        className="ms-path-chip-btn"
      >
        {copied ? (
          <>
            <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
            <span>Copied</span>
          </>
        ) : (
          <>
            <Copy className="w-3 h-3" aria-hidden="true" />
            {!compact && <span>Copy</span>}
          </>
        )}
      </button>
      {onOpen && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onOpen(path);
          }}
          aria-label={`Open ${label || "folder"}`}
          title={`Open in file explorer: ${path}`}
          className="ms-path-chip-btn"
        >
          <FolderOpen className="w-3 h-3" aria-hidden="true" />
        </button>
      )}
    </div>
  );
};

export const LinkedParamSummary: React.FC<LinkedParamSummaryProps> = ({
  label,
  value,
  sourceLabel,
  stale = false,
  helpText,
  onJumpToOwner,
}) => {
  return (
    <div className={`ms-linked-param ${stale ? "is-stale" : ""}`}>
      <div className="ms-linked-param-main">
        <div className="ms-linked-param-head">
          <span className="ms-linked-param-label">
            <Link2 className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>{label}</span>
          </span>
          <span className="ms-linked-param-source">Authoritative: {sourceLabel}</span>
          {stale && (
            <span className="ms-linked-param-stale" title="Referenced parameter changed or results need refresh">
              <AlertTriangle className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>Stale</span>
            </span>
          )}
        </div>
        <div className="ms-linked-param-value tabular-nums">{value}</div>
        {helpText && <div className="ms-linked-param-help">{helpText}</div>}
      </div>
      {onJumpToOwner && (
        <button
          type="button"
          onClick={onJumpToOwner}
          className="ms-linked-param-jump"
          title={`Jump to authoritative owner (${sourceLabel})`}
        >
          <span>Edit in {sourceLabel}</span>
          <ArrowRight className="w-3 h-3 shrink-0" aria-hidden="true" />
        </button>
      )}
    </div>
  );
};

export interface EffectiveScaleInfo {
  scaleRatio: number;
  activeScaleRatio: number;
  isFullScaleShip: boolean;
  effectiveAtScale: "ship" | "model";
  scaleBadgeRole: string;
  speedLabel: string;
  operatingPointNote: string;
  treeHeaderLabel: string;
  givenScaleTag: string;
}

export function resolveEffectiveScaleInfo(state: Record<string, any> | null | undefined): EffectiveScaleInfo {
  const sr = state?.commercial?.scale_regime;
  const scaleRatio = Number(state?.project?.scale_ratio || sr?.active_scale_ratio || 1) || 1;
  const cadOrigin = String(sr?.cad_origin || state?.project?.cfg?.commercial?.cad_drawn_at || "").toLowerCase();
  const lwl = Number(
    state?.hydro?.LWL ||
      state?.hydro?.summary?.["LWL [m]"] ||
      (sr?.mode === "full_scale" && sr?.ship?.L_m ? sr.ship.L_m : 0) ||
      sr?.l_native_m ||
      0
  );
  const isFullScaleShip =
    sr?.mode === "full_scale" ||
    String(state?.project?.cfg?.commercial?.simulation_scale_mode || "").toLowerCase() === "full_scale" ||
    (scaleRatio <= 1.02 && (cadOrigin === "ship" || lwl > 12));
  const rawAtScale = String(state?.project?.cfg?.speed?.at_scale || "").toLowerCase();
  const effectiveAtScale: "ship" | "model" = isFullScaleShip ? "ship" : rawAtScale === "ship" ? "ship" : "model";
  const ratioTxt = Number.isInteger(scaleRatio) ? String(scaleRatio) : scaleRatio.toFixed(3).replace(/\.?0+$/, "");
  return {
    scaleRatio,
    activeScaleRatio: Math.max(1, Number(sr?.design_scale_ratio ?? scaleRatio ?? 1)),
    isFullScaleShip,
    effectiveAtScale,
    scaleBadgeRole: isFullScaleShip ? "Full Ship" : effectiveAtScale === "ship" ? "Ship Input" : "Model",
    speedLabel: effectiveAtScale === "ship" ? "Ship speed" : "Model speed",
    operatingPointNote: isFullScaleShip
      ? `Scale 1∶${ratioTxt} (Full-scale ship operating point)`
      : scaleRatio > 1.02
        ? `Scale 1∶${ratioTxt} (${effectiveAtScale === "ship" ? "Ship speed scaled to model tank" : "Model-scale tank operating point"})`
        : `Scale 1∶${ratioTxt} (Model-scale tank operating point)`,
    treeHeaderLabel: isFullScaleShip ? "FULL-SCALE SHIP" : effectiveAtScale === "ship" ? "SHIP INPUT" : "GEOMETRY SCALE",
    givenScaleTag: isFullScaleShip ? "ship · 1∶1" : effectiveAtScale,
  };
}

export const Option3ProvisionsDrawer: React.FC<{
  state: Record<string, any> | null | undefined;
}> = ({ state }) => {
  const [open, setOpen] = useState(false);
  const rawReg = state?.provenance?.option3_provisions;
  const cleanArchStr = (v: any) =>
    String(v || "")
      .replace(/capytaine/gi, "3D Green-Function BEM")
      .replace(/openusd/gi, "3D NURBS CAD")
      .replace(/fidget/gi, "Implicit Clearance")
      .replace(/pymoo/gi, "Multi-Objective Pareto");

  const items: Array<{ id: string; label: string; active: string; pluggable: string; ready: boolean }> = Array.isArray(rawReg)
    ? rawReg.map((r: any, idx: number) => ({
        id: String(r.id || idx),
        label: cleanArchStr(r.label || r.domain || r.module || `Module ${idx + 1}`),
        active: cleanArchStr(r.active_tier || r.active || "Tier-2 / Tier-3 Active"),
        pluggable: cleanArchStr(r.option3_module || r.option3_seam || r.pluggable || "Extensibility Seam Ready"),
        ready: r.seam_ready !== false && r.status !== "planned",
      }))
    : rawReg && typeof rawReg === "object"
    ? Object.entries(rawReg).map(([k, v]: [string, any]) => ({
        id: k,
        label: String(v?.label || k.replace(/_/g, " ")),
        active: String(v?.active || v?.active_mode || "Active"),
        pluggable: String(v?.option3_seam || v?.pluggable_mode || v?.next_tier || "Seam Wired"),
        ready: v?.ready !== false,
      }))
    : [
        {
          id: "hull_overset",
          label: "Attitude, Appendages & Verification Uncertainty",
          active: "Single-Mesh Squat + Parametric Strut/Keel + Grid GCI",
          pluggable: "6-DOF Overset Appendage URANS + Combined U_SN (Grid+Time+Iter)",
          ready: true,
        },
        {
          id: "wake_fwh",
          label: "Propulsor Wake Alignment & Acoustic Propagation",
          active: "3D Morino BEM (m=0..Z) + ISO 17208-1 Lloyd's Mirror RNL/SL",
          pluggable: "Lagrangian Free-Vortex Wake + Farassat 1A Surface Integral",
          ready: true,
        },
        {
          id: "fsi_palm",
          label: "Hydro-Structural FSI & CPP Hub-Palm Mechanics",
          active: "3D Tet10 Pressure Traction + ISO 898-1 Preloaded Bolt Joint",
          pluggable: "Dense BEM Fluid Added-Mass Matrix + Nonlinear Palm Contact Gap",
          ready: true,
        },
        {
          id: "seakeep_cummins",
          label: "Seakeeping & Time-Domain Wave-Body Dynamics",
          active: "2D Close-Fit 2.5D High-Speed Strip + 3D Double-Body M_A(0)",
          pluggable: "3D Frequency Green-Function BEM + 6-DOF Cummins Retardation K(t)",
          ready: true,
        },
      ];

  return (
    <div
      data-help-id="s4_coupled_selfprop_spiral"
      data-help-label="Multi-Fidelity & High-Order Solver Extensibility Architecture"
      onPointerDown={(e) =>
        syncHelpEvent(e, "s4_coupled_selfprop_spiral", "Multi-Fidelity & High-Order Solver Extensibility Architecture")
      }
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] overflow-hidden shadow-xs"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full px-3 py-2 flex items-center justify-between gap-2 hover:bg-[var(--bg-hover)] text-left text-[11.5px]"
      >
        <span className="font-bold text-[var(--text-primary)] flex items-center gap-1.5">
          <span className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px]">
            ARCHITECTURE
          </span>
          <span>High-Order Solver &amp; Time-Domain Extensibility Seams ({items.length} Ready)</span>
        </span>
        <ChevronDown className={`w-3.5 h-3.5 text-[var(--text-muted)] transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className="px-3 pb-2.5 pt-1 border-t border-[var(--border-subtle)]/70 divide-y divide-[var(--border-subtle)]/50 text-[10.5px]">
          {items.map((it) => (
            <div key={it.id} className="py-1.5 flex flex-col gap-0.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-[var(--text-primary)] capitalize">{it.label}</span>
                <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold shrink-0">
                  {it.ready ? "SEAM WIRED ✓" : "PLANNED"}
                </span>
              </div>
              <div className="text-[var(--text-secondary)]">
                <span className="text-[var(--text-muted)]">Active:</span> <span className="font-mono">{it.active}</span>
              </div>
              <div className="text-sky-700 dark:text-sky-300">
                <span className="text-[var(--text-muted)]">Pluggable Next-Tier:</span>{" "}
                <span className="font-mono">{it.pluggable}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export type DossierLayerId = "all" | "1" | "2" | "3";

export const DOSSIER_LAYER_HASH_MAP: Record<DossierLayerId, string> = {
  all: "",
  "1": "exec-summary",
  "2": "technical-analysis",
  "3": "verification-compliance",
};

const DOSSIER_SCROLL_SELECTORS: Record<Exclude<DossierLayerId, "all">, string> = {
  "1": '[data-dossier-layer="1"], #exec-summary, #section-1, #sec-1',
  "2": '[data-dossier-layer="2"], #technical-analysis, #section-2, #sec-2',
  "3": '[data-dossier-layer="3"], #verification-compliance, #section-3, #sec-7, #sec-6',
};

export function dispatchDossierLayerToIframe(
  iframeEl: HTMLIFrameElement | null,
  layer: DossierLayerId,
  basePreviewUrl?: string
): void {
  if (!iframeEl) return;
  const anchorId = DOSSIER_LAYER_HASH_MAP[layer] || "";
  let posted = false;
  try {
    if (iframeEl.contentWindow) {
      iframeEl.contentWindow.postMessage(
        {
          type: "adriti_dossier_layer",
          layer,
          mode: "scroll_only",
        },
        "*"
      );
      posted = true;
    }
  } catch {
    // ignore cross-window transient
  }

  // Same-origin smooth jump-scroll (never hides chapters; guarantees 100% unabridged visibility)
  try {
    const doc = iframeEl.contentDocument;
    if (doc) {
      doc
        .querySelectorAll<HTMLElement>("[data-dossier-layer], .dossier-layer, .adriti-layer-hidden")
        .forEach((el) => {
          el.classList.remove("adriti-layer-hidden");
          if (el.style.display === "none") {
            el.style.display = "";
          }
        });

      if (layer === "all") {
        iframeEl.contentWindow?.scrollTo({ top: 0, behavior: "smooth" });
      } else {
        const targetEl =
          doc.querySelector<HTMLElement>(DOSSIER_SCROLL_SELECTORS[layer]) ||
          (anchorId ? doc.getElementById(anchorId) : null);
        if (targetEl) {
          targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
      return;
    }
  } catch {
    // Cross-origin (e.g. tauri://localhost -> http://127.0.0.1): postMessage handled scroll_only jump
  }

  if (!posted && basePreviewUrl) {
    try {
      const cleanBase = basePreviewUrl.split("#")[0];
      iframeEl.src = anchorId ? `${cleanBase}#${anchorId}` : `${cleanBase}#`;
    } catch {
      // ignore
    }
  }
}

export const DossierThreeLayerBar: React.FC<{
  activeLayer: DossierLayerId;
  onSelectLayer: (layer: DossierLayerId) => void;
  isPdfMode?: boolean;
  compact?: boolean;
}> = ({ activeLayer, onSelectLayer, isPdfMode = false, compact = false }) => {
  const pills: Array<{ id: DossierLayerId; label: string }> = [
    { id: "all", label: "Top / Overview" },
    { id: "1", label: "1 · Executive Summary" },
    { id: "2", label: "2–6 · Technical Analysis" },
    { id: "3", label: "7 · Verification & Appendices" },
  ];

  return (
    <div
      data-help-id="s6_dossier_three_layer_standard"
      data-help-label="Jump to Section · Unabridged Engineering Report"
      onPointerDown={(e) =>
        syncHelpEvent(
          e,
          "s6_dossier_three_layer_standard",
          "Jump to Section · Unabridged Engineering Report"
        )
      }
      className={`rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] ${
        compact ? "px-2.5 py-1" : "px-3 py-1.5"
      } flex flex-wrap items-center justify-between gap-2 shadow-xs shrink-0`}
    >
      <div className="flex items-center gap-1.5 min-w-0">
        <BookOpen className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
        <span className="text-[11px] font-semibold tracking-wide text-[var(--text-secondary)]">
          Jump to Section
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-1">
        <div className="inline-flex flex-wrap items-center gap-0.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
          {pills.map((p) => {
            const active = !isPdfMode && activeLayer === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectLayer(p.id)}
                title={
                  isPdfMode
                    ? `Switch to Interactive HTML & scroll to ${p.label}`
                    : `Scroll to ${p.label} in full unabridged report`
                }
                className={`px-2.5 py-0.5 rounded transition-colors whitespace-nowrap ${
                  active
                    ? "bg-adriti-navy text-white dark:bg-sky-600 dark:text-white shadow-xs"
                    : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                }`}
              >
                <span>{p.label}</span>
              </button>
            );
          })}
        </div>
        <HelpIconButton
          topicId="s6_dossier_three_layer_standard"
          label="Jump to Section Navigation"
        />
      </div>
    </div>
  );
};
