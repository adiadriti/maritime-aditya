import React, { useEffect, useState } from "react";
import { ArrowRight, Check, ChevronRight, ClipboardCheck, Clock, Download, ExternalLink, History, Layers, Play, RefreshCw, Square, TriangleAlert } from "lucide-react";
import { api, requestJson } from "../api/client";
import type { InspectorSubjectId, StudioId, StudioJobRecord, StudioState } from "../types";
import "./Assurance.css";

type Gate = {
  status: "HOLD" | "READY";
  version: string;
  checks: { id: string; title: string; status: "PASS" | "FAIL" | "MISSING" | "REVIEW"; detail: string; action: string }[];
  report: string;
};

type Recovery = {
  status: "none" | "running" | "interrupted" | "failed" | "stopped" | "completed" | "unavailable";
  job_id?: string;
  stage?: string;
  title?: string;
  started_at?: number;
  updated_at?: number;
  message: string;
  checkpoint?: { kind: "periodic" | "final"; iteration: number; id: string; created_at: number };
  can_resume: boolean;
};

type MeshPlan = {
  levels: { name: string; factor: number; cells: number; enabled: boolean }[];
  max_cells: number;
  target_pct: number;
  auto_extend: boolean;
  message: string;
  can_apply: boolean;
  token: string;
};

type Operation = (run: () => Promise<unknown>, label?: string) => void;

function useAudit<T>(url: string, identity: string) {
  const [ticket, reread] = useState(0);
  const [response, setResponse] = useState<{ key: string; data?: T; error?: string }>();
  const key = JSON.stringify([identity, ticket]);
  useEffect(() => {
    const controller = new AbortController();
    requestJson<T>(url, { signal: controller.signal })
      .then((data) => { if (!controller.signal.aborted) setResponse({ key, data }); })
      .catch((e) => { if (!controller.signal.aborted) setResponse({ key, error: e.message }); });
    return () => controller.abort();
  }, [url, key]);
  const current = response?.key === key ? response : undefined;
  return { data: current?.data, error: current?.error, loading: !current, refresh: () => reread((n) => n + 1) };
}

export interface FluentConfirmDetails {
  resources?: string;
  outputPath?: string;
  overwriteNotice?: string;
  stopBehavior?: string;
}

// Native modal focus, Escape and inert background. Permission expires with the dialog.
export function confirmFluent(
  title: string,
  message: string,
  launch: string,
  details?: FluentConfirmDetails
): Promise<boolean> {
  if (document.querySelector("dialog.ms-license[open]")) return Promise.resolve(false);
  return new Promise((resolve) => {
    const modal = document.createElement("dialog");
    modal.className = "ms-license";
    modal.setAttribute("aria-labelledby", "ms-license-title");
    modal.setAttribute("aria-describedby", "ms-license-detail");
    const heading = document.createElement("h3");
    heading.id = "ms-license-title";
    heading.textContent = title;
    const info = document.createElement("p");
    info.id = "ms-license-detail";
    info.textContent = message + " This uses a Fluent license and workstation resources.";
    modal.append(heading, info);
    if (details && (details.resources || details.outputPath || details.overwriteNotice || details.stopBehavior)) {
      const dl = document.createElement("dl");
      dl.className = "ms-license-meta";
      const rows: Array<[string, string | undefined]> = [
        ["Estimated resources", details.resources],
        ["Output path", details.outputPath],
        ["Overwrite notice", details.overwriteNotice],
        ["Stop controls", details.stopBehavior],
      ];
      for (const [k, v] of rows) {
        if (!v) continue;
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = v;
        dl.append(dt, dd);
      }
      modal.append(dl);
    }
    const actions = document.createElement("div");
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Cancel";
    cancel.autofocus = true;
    cancel.onclick = () => modal.close();
    const go = document.createElement("button");
    go.type = "button";
    go.textContent = launch;
    go.onclick = () => modal.close("run");
    modal.onclose = () => {
      modal.remove();
      resolve(modal.returnValue === "run");
    };
    actions.append(cancel, go);
    modal.append(actions);
    document.body.append(modal);
    modal.showModal();
  });
}

export function Qualification({ revision }: { revision: number }) {
  const { data, error, loading, refresh } = useAudit<Gate>("/api/studio/qualification", String(revision));
  const [issues, filter] = useState(false);
  const blocked = data?.checks.filter((check) => check.status !== "PASS") || [];
  const ready = !!data && data.status === "READY" && data.checks.length > 0 && blocked.length === 0;
  const save = () => {
    if (!data?.report) return;
    const url = URL.createObjectURL(new Blob([data.report], { type: "text/markdown;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "maritime-qualification-" + data.version + ".md";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  return (
    <details className="ms-qualification">
      <summary>
        <ClipboardCheck aria-hidden="true" /> Release qualification
        <span className="ms-qualification-status" aria-live="polite">
          {data ? <>
            <span>{data.checks.length - blocked.length} of {data.checks.length} checks passed</span>
            <strong className={"ms-tag " + (ready ? "PASS" : "REVIEW")}>{ready ? "READY" : "HOLD"}</strong>
          </> : loading ? "Checking evidence…" : "Unavailable"}
        </span>
        <ChevronRight aria-hidden="true" />
      </summary>
      <div className="ms-qualification-body">
        <div>
          <b>{data ? "Maritime Studio " + data.version : "Release checks"}</b>
          <button className="ms-outline" onClick={refresh} disabled={loading}><RefreshCw />Recheck</button>
          <button className="ms-outline" onClick={save} disabled={!data?.report}><Download />Save report</button>
        </div>
        {error && <p role="alert">{error}</p>}
        {data && <>
          <p>Release checks cover the software and its evidence. Each benchmark below has its own numerical verdict.</p>
          <label><input type="checkbox" checked={issues} onChange={(e) => filter(e.target.checked)} /> Show open checks only ({blocked.length})</label>
          <ul>
            {(issues ? blocked : data.checks).map((c) => (
              <li key={c.id}>
                <span className={"ms-tag " + c.status}>{c.status}</span>
                <div>
                  <b>{c.title}</b>
                  <p>{c.detail}</p>
                  {c.action && c.status !== "PASS" && <div><ArrowRight aria-hidden="true" />{c.action}</div>}
                </div>
              </li>
            ))}
          </ul>
          {issues && !blocked.length && <p>No open checks.</p>}
        </>}
      </div>
    </details>
  );
}

export function useRecovery(state: StudioState) {
  const job = state.jobs.active;
  const identity = JSON.stringify([state.project.work_dir, state.project.hull_path, job?.started_at, job?.kind]);
  return useAudit<Recovery>("/api/studio/recovery", identity);
}

function formatDuration(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const whole = Math.round(seconds);
  if (whole < 60) return `${seconds < 10 ? seconds.toFixed(1) : whole} s`;
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${String(m % 60).padStart(2, "0")}m`;
}

function summarizeSnapshot(snap?: Record<string, any> | null): string[] {
  if (!snap || typeof snap !== "object") return [];
  const items: string[] = [];
  if (snap.hull_file) items.push(`Hull: ${String(snap.hull_file).split(/[/\\]/).pop()}`);
  if (snap.scale_ratio && Number(snap.scale_ratio) !== 1) items.push(`Scale 1:${snap.scale_ratio}`);
  if (snap.draft != null && Number.isFinite(Number(snap.draft))) items.push(`T=${Number(snap.draft).toFixed(3)} m`);
  if (snap.speed_ms != null && Number.isFinite(Number(snap.speed_ms))) items.push(`V=${Number(snap.speed_ms).toFixed(2)} m/s`);
  if (snap.blade_kind) items.push(`Prop: ${String(snap.blade_kind).toUpperCase()}${snap.blade_Z ? ` Z=${snap.blade_Z}` : ""}${snap.blade_D_m ? ` D=${Number(snap.blade_D_m).toFixed(3)}m` : ""}`);
  if (snap.propeller_model && !snap.blade_kind) items.push(`Wake: ${snap.propeller_model}`);
  return items;
}

export function JobPanel({ audit, state, execute, started, busy, onOpenResult }: {
  audit: ReturnType<typeof useRecovery>;
  state: StudioState;
  execute: Operation;
  started: () => Promise<void>;
  busy: boolean;
  onOpenResult?: (stage?: StudioId | string, subject?: InspectorSubjectId | string) => void;
}) {
  const { data, error, loading, refresh } = audit;
  const job = state.jobs.active;
  const last = job || state.jobs.last;
  const history: StudioJobRecord[] = Array.isArray(state.jobs.history) ? state.jobs.history : [];
  const [steps, edit] = useState("200");
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [confirmKill, setConfirmKill] = useState(false);

  useEffect(() => {
    if (!job) {
      setConfirmKill(false);
      return;
    }
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [job?.id, Boolean(job)]);

  const cp = data?.checkpoint;
  const active = !!job || busy || loading;
  const valid = Number.isInteger(+steps) && +steps > 0 && +steps <= 100000;
  const stopRequested = state.jobs.stop_requested || job?.stop_mode;

  const requestStop = (mode: "save" | "stage" | "discard" | "terminate_discard") => {
    if (!job) return;
    if (mode === "terminate_discard" && !confirmKill) {
      setConfirmKill(true);
      return;
    }
    setConfirmKill(false);
    void execute(async () => {
      await api.stopJob(mode, job.id);
      await started();
    }, mode === "terminate_discard" ? "Force killing job" : "Stopping job");
  };

  const resume = () => execute(async () => {
    if (!valid || !data?.can_resume || !cp?.id || !data.job_id || active) return;
    if (!await confirmFluent(
      "Resume resistance solve?",
      "Continue " + state.project.name + " from iteration " + cp.iteration.toLocaleString() +
      " for " + Number(steps).toLocaleString() + " more iterations. The saved checkpoint is preserved.",
      "Resume in Fluent",
    )) return;
    try {
      await requestJson("/api/studio/recovery/resume", {
        method: "POST",
        body: JSON.stringify({ job_id: data.job_id, checkpoint_id: cp.id, iterations: Number(steps) }),
      });
      await started();
    } finally {
      refresh();
    }
  }, "Resuming");

  const formatTime = (value?: number) => value ? new Date(1000 * value).toLocaleString() : "";
  const isCfdRecovery = Boolean(
    data?.can_resume ||
    data?.status === "interrupted" ||
    (data?.status === "failed" && String(data?.stage || "") === "cfd")
  );
  const panelTitle = job?.title || last?.title || (isCfdRecovery ? data?.title || "Solver recovery" : "Jobs & Run History");
  const activePhase = job?.phase || (state.jobs.progress as any)?.phase || (state.jobs.progress as any)?.task || last?.phase || null;
  const elapsedSec = job
    ? Math.max(0, nowSec - Number(job.started_at || nowSec))
    : last?.elapsed_s ?? (last?.ended_at && last?.started_at ? Math.max(0, last.ended_at - last.started_at) : null);
  const snapshotPills = summarizeSnapshot(last?.input_snapshot);
  const statusTag = job?.status || last?.status || (data?.status && data.status !== "none" ? data.status : null);

  return (
    <div className="ms-recovery" role="region" aria-label="Jobs and run history" aria-busy={loading}>
      <div className="ms-recovery-head">
        <History aria-hidden="true" />
        <strong>{panelTitle}</strong>
        {statusTag && (
          <span className={"ms-tag " + (["failed", "interrupted", "unavailable", "stopped"].includes(statusTag) ? "REVIEW" : statusTag === "completed" ? "PASS" : "")}>
            {statusTag}
          </span>
        )}
        {(job?.stage || last?.stage || data?.stage) && (
          <span className="ms-tag">{job?.stage || last?.stage || data?.stage}</span>
        )}
        {elapsedSec != null && (
          <span className="ms-job-timer" title="Elapsed job duration">
            <Clock aria-hidden="true" /> {formatDuration(elapsedSec)}
          </span>
        )}
        {!job && last?.result_target?.stage && onOpenResult && (
          <button
            type="button"
            className="ms-outline"
            onClick={() => onOpenResult(last.result_target?.stage, last.result_target?.subject)}
          >
            <ExternalLink aria-hidden="true" /> View result
          </button>
        )}
        <button type="button" className="ms-outline" disabled={active} onClick={refresh}>
          <RefreshCw aria-hidden="true" /> Check recovery
        </button>
      </div>

      {activePhase && (
        <div className="ms-job-phase">
          <span>Phase: <b>{activePhase}</b></span>
          {stopRequested && (
            <span className="ms-tag REVIEW">
              <TriangleAlert aria-hidden="true" /> Stop requested ({stopRequested})
            </span>
          )}
        </div>
      )}

      {job && (
        <div className="ms-job-controls" role="group" aria-label={`Controls for active job ${job.title}`}>
          <span>Controls for <b>{job.title}</b>:</span>
          <button type="button" className="ms-primary" disabled={Boolean(stopRequested)} onClick={() => requestStop("save")}>
            <Square aria-hidden="true" /> Stop &amp; Save
          </button>
          <button type="button" className="ms-outline" disabled={Boolean(stopRequested)} onClick={() => requestStop("stage")}>
            Finish Stage
          </button>
          <button type="button" className="ms-outline" disabled={Boolean(stopRequested)} onClick={() => requestStop("discard")}>
            Stop &amp; Discard
          </button>
          <button
            type="button"
            className="ms-danger"
            onClick={() => requestStop("terminate_discard")}
            title="Immediately terminate child solver/mesher process tree"
          >
            {confirmKill ? "Confirm Force Kill" : "Force Kill"}
          </button>
          {confirmKill && (
            <button type="button" className="ms-link" onClick={() => setConfirmKill(false)}>
              Cancel kill
            </button>
          )}
        </div>
      )}

      {snapshotPills.length > 0 && (
        <div className="ms-job-snapshot" aria-label="Job input snapshot">
          <span>Input snapshot:</span>
          {snapshotPills.map((pill) => (
            <span key={pill} className="ms-tag">{pill}</span>
          ))}
        </div>
      )}

      <div role="status">
        {loading
          ? "Checking this project's checkpoint…"
          : error || (isCfdRecovery ? data?.message : last?.error ? `Error: ${last.error}` : last?.status === "completed" ? `Completed in ${formatDuration(elapsedSec)}.` : data?.message)}
      </div>

      {cp && isCfdRecovery && <div className="ms-checkpoint">
        <span>{cp.kind === "periodic" ? "Periodic" : "Final"} save · Iteration <b>{cp.iteration.toLocaleString()}</b> · {formatTime(cp.created_at)}</span>
        {data?.can_resume && cp.id && data.job_id && <>
          <label>More iterations <input type="number" min="1" max="100000" step="1"
            value={steps} disabled={active} onChange={(e) => edit(e.target.value)} /></label>
          <button type="button" className="ms-primary" disabled={active || !valid} onClick={resume}><Play aria-hidden="true" />Resume…</button>
          {!valid && <span role="alert">Enter 1–100,000 whole iterations.</span>}
        </>}
      </div>}

      {history.length > 0 && (
        <div className="ms-job-history">
          <div className="ms-job-history-head">Durable Job History ({history.length})</div>
          <table>
            <thead>
              <tr>
                <th>Status</th>
                <th>Job</th>
                <th>Stage</th>
                <th>Duration</th>
                <th>Inputs</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              {history.slice(0, 15).map((h, idx) => {
                const pills = summarizeSnapshot(h.input_snapshot);
                const dur = h.elapsed_s ?? (h.finished_at && h.started_at ? h.finished_at - h.started_at : null);
                const st = h.status || "completed";
                return (
                  <tr key={h.id || idx}>
                    <td>
                      <span className={"ms-tag " + (st === "completed" ? "PASS" : ["failed", "stopped"].includes(st) ? "REVIEW" : "")}>
                        {st}{h.stop_mode ? ` (${h.stop_mode})` : ""}
                      </span>
                    </td>
                    <td>{h.title}</td>
                    <td>{h.stage || "—"}</td>
                    <td>{formatDuration(dur)}</td>
                    <td>{pills.slice(0, 3).join(" · ") || "—"}</td>
                    <td>
                      {h.result_target?.stage && onOpenResult ? (
                        <button
                          type="button"
                          className="ms-link"
                          onClick={() => onOpenResult(h.result_target?.stage, h.result_target?.subject)}
                        >
                          Open
                        </button>
                      ) : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {last && <details><summary>Job metadata</summary><pre>{JSON.stringify(last, null, 2)}</pre></details>}
    </div>
  );
}

export function RefinementPlanner({ state, execute, update, started, busy }: {
  state: StudioState;
  execute: Operation;
  update: (state: StudioState) => Promise<void>;
  started: () => Promise<void>;
  busy: boolean;
}) {
  const [cells, setCells] = useState("3000000");
  const [target, setTarget] = useState("2");
  const [extend, setExtend] = useState(true);
  const [preview, setPlan] = useState<MeshPlan>();
  const [applied, setApplied] = useState(false);
  const valid = Number.isInteger(+cells) && +cells >= 50000 && +cells <= 500000000 &&
    Number.isFinite(+target) && +target >= 0.1 && +target <= 10;
  const active = !!state.jobs.active || busy;
  const args = { max_cells: Number(cells), target_pct: Number(target), auto_extend: extend };
  const apply = (save: boolean) => execute(async () => {
    if (!valid || active || (save && (!preview?.can_apply || !preview.token))) return;
    setPlan(undefined);
    setApplied(false);
    const result = await requestJson<MeshPlan>("/api/studio/refinement/" + (save ? "apply" : "plan"), {
      method: "POST",
      body: JSON.stringify(save ? { ...args, token: preview?.token } : args),
    });
    setPlan(result);
    if (save) {
      await update(await api.getState());
      setApplied(true);
    }
  }, save ? "Applying mesh plan" : "Estimating mesh sizes");
  const launch = () => execute(async () => {
    if (!applied || !preview || active || !await confirmFluent(
      "Run mesh refinement?",
      "Run hydrostatics, checks, geometry, mesh refinement and reporting for " + state.project.name + ". " +
      (extend ? "A fourth level may be needed." : "Three mesh levels are planned.") +
      " The active run directory will be updated.",
      "Start refinement",
    )) return;
    await api.startCfdRun({ stages: ["hydro", "check", "geometry", "refine", "report"], dry_run: false });
    await started();
  }, "Starting refinement");
  return (
    <details className="ms-plan">
      <summary><Layers aria-hidden="true" />Mesh refinement <ChevronRight aria-hidden="true" /></summary>
      <fieldset disabled={active} onChange={() => {setPlan(undefined); setApplied(false);}}>
        <label>Cell cap per level
          <input type="number" step="1" min="50000" max="500000000" value={cells} onChange={(e) => setCells(e.target.value)} />
        </label>
        <label>Target GCI · %
          <input type="number" step="any" min="0.1" max="10" value={target} onChange={(e) => setTarget(e.target.value)} />
        </label>
        <label><input type="checkbox" checked={extend} onChange={(e) => setExtend(e.target.checked)} />Allow one extra mesh level</label>
        <p>{valid ? "Target the fine-grid convergence index for total resistance. Preview and apply use no Fluent license."
          : "Use 50,000–500,000,000 cells and a target of 0.1–10%."}</p>
        <button className="ms-outline" disabled={!valid} onClick={() => apply(false)}>
          <Layers />Preview levels
        </button>
      </fieldset>
      {preview && <div className="ms-plan-result" aria-live="polite">
        <div className="ms-plan-level"><span>Level</span><span>Factor</span><span>Est. cells</span></div>
        {preview.levels.map((r) => (
          <div key={r.name} className={"ms-plan-level" + (r.enabled ? "" : " conditional")} title={!r.enabled ? "Conditional level" : undefined}>
            <span>{r.name}{!r.enabled && "*"}</span><span>{Number(r.factor.toPrecision(4))}×</span>
            <span className={r.cells > preview.max_cells ? "over" : ""}>{r.cells.toLocaleString()}</span>
          </div>
        ))}
        {preview.levels.some((r) => !r.enabled) && <p>* Conditional level</p>}
        <p>{preview.message}</p>
        {applied ? <>
          <p><Check aria-hidden="true" /> Saved to project settings</p>
          <button className="ms-primary" disabled={active} onClick={launch}><Play />Run refinement…</button>
        </> : <button className="ms-primary" disabled={active || !preview.can_apply || !preview.token}
          onClick={() => apply(true)}>Apply mesh plan</button>}
      </div>}
    </details>
  );
}
