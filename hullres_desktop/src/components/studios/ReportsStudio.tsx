import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Archive,
  ArrowRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  ExternalLink,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Info,
  Layers,
  Loader2,
  Presentation,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { api, getFileDownloadUrl, getFilePreviewUrl } from "../../api/client";
import { validationWorkspace } from "../../features.json";
import {
  InspectorDetailMode,
  InspectorSubjectId,
  MissingEvidenceItem,
  PendingEditEntry,
  ReportsSubTabId,
  StageProvenanceInfo,
  StudioId,
  StudioState,
  ValidationFieldError,
} from "../../types";
import {
  DossierLayerId,
  DossierThreeLayerBar,
  HelpIconButton,
  PathChip,
  ProvenanceBadge,
  dispatchDossierLayerToIframe,
  resolveEffectiveScaleInfo,
  resolveStageProvenance,
  syncHelpEvent,
  syncHelpPanel,
} from "../ui/Primitives";

const SUBJECT_TO_REPORT_TAB: Record<string, ReportsSubTabId> = {
  report_unified: "unified",
  report_cfd: "cfd",
  report_propulsor: "propulsor",
  report_studies: "studies",
  report_validation: "validation",
  rep_studies: "studies",
  rep_ledger: "studies",
};

const REPORT_TAB_TO_SUBJECT: Record<ReportsSubTabId, InspectorSubjectId> = {
  unified: "report_unified",
  cfd: "report_cfd",
  propulsor: "report_propulsor",
  studies: "report_studies",
  validation: "report_validation",
};

interface NormalizedMissingReq {
  key: string;
  label: string;
  detail: string;
  targetStudio?: StudioId;
  targetSubject?: InspectorSubjectId;
  actionLabel?: string;
}

function normalizeMissingItems(rawList: unknown): NormalizedMissingReq[] {
  if (!Array.isArray(rawList)) return [];
  return rawList.map((raw, idx: number) => {
    const item = (raw || {}) as Partial<MissingEvidenceItem> & {
      detail?: string;
      target_studio?: StudioId;
      target_subject?: InspectorSubjectId;
    };
    return {
      key: String(item.key || item.label || idx),
      label: String(item.label || `Section ${idx + 1}`),
      detail: String(item.reason || item.detail || "Required upstream result missing."),
      targetStudio: (item.action_stage || item.target_studio) as StudioId | undefined,
      targetSubject: (item.action_subject || item.target_subject) as InspectorSubjectId | undefined,
      actionLabel: item.action_label ? String(item.action_label) : undefined,
    };
  });
}

export const ReportsStudio: React.FC<{
  state: StudioState;
  activeTab: ReportsSubTabId;
  onSelectTab: (tab: ReportsSubTabId) => void;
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
  onNavigateStudio: (studio: StudioId) => void;
  onOpenPath: (path: string) => void;
  onStateChange?: (st: StudioState) => void;
  onNotify?: (msg: string, tone?: "ok" | "warn") => void;
  onBuildUnified: () => Promise<void>;
  onBuildCfdReport: () => Promise<void>;
  onBuildBladeDossier: () => Promise<void>;
  onBuildStudyReport: () => Promise<void>;
}> = ({
  state,
  activeTab,
  onSelectTab,
  activeSubject,
  onSelectSubject,
  onNavigateStage,
  onNavigateStudio,
  onOpenPath,
  onStateChange,
  onNotify,
  onBuildUnified,
  onBuildCfdReport,
  onBuildBladeDossier,
  onBuildStudyReport,
}) => {
  const hub = state.reports_hub;
  const [viewFormat, setViewFormat] = useState<"html" | "pdf">("html");
  const [dossierLayer, setDossierLayer] = useState<DossierLayerId>("all");
  const dossierLayerRef = useRef<DossierLayerId>("all");
  dossierLayerRef.current = dossierLayer;
  const reportIframeRef = useRef<HTMLIFrameElement | null>(null);

  useEffect(() => {
    if (activeSubject && SUBJECT_TO_REPORT_TAB[activeSubject]) {
      const mapped = SUBJECT_TO_REPORT_TAB[activeSubject]!;
      if (mapped !== activeTab) {
        onSelectTab(mapped);
      }
    }
  }, [activeSubject]);

  useEffect(() => {
    setDossierLayer("all");
    dossierLayerRef.current = "all";
  }, [activeTab]);

  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [exportBusy, setExportBusy] = useState<string | null>(null);
  const [refreshSeq, setRefreshSeq] = useState<number>(1);
  const [selectedStudyIdx, setSelectedStudyIdx] = useState<number>(0);
  const [previewStatus, setPreviewStatus] = useState<"idle" | "checking" | "ready" | "error">("idle");
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLastModified, setPreviewLastModified] = useState<string | null>(null);
  const [lastExport, setLastExport] = useState<{
    summary: string;
    primaryPath: string;
    folderPath: string;
  } | null>(null);
  const autoBuiltProjectRef = useRef<string | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const prjSlug = String(state.project.name || "project").replace(/[^A-Za-z0-9._-]+/g, "_");

  // Automatically generate Unified Master Dossier on first visit if project has results and unified isn't written yet
  useEffect(() => {
    const prjKey = `${state.project.name}:${state.project.work_dir}`;
    if (
      hub?.unified &&
      !hub.unified.available &&
      hub.unified.can_generate &&
      autoBuiltProjectRef.current !== prjKey &&
      busyKey === null
    ) {
      autoBuiltProjectRef.current = prjKey;
      setBusyKey("unified");
      onBuildUnified()
        .then(() => setRefreshSeq((s) => s + 1))
        .finally(() => setBusyKey(null));
    }
  }, [hub?.unified?.available, hub?.unified?.can_generate, state.project.name, state.project.work_dir]);

  const allStudies = hub?.studies?.all_dossiers || [];
  const activeStudyDossier =
    allStudies.length > 0
      ? allStudies[Math.min(selectedStudyIdx, allStudies.length - 1)]
      : {
          name: hub?.studies?.study_name || "Active Study",
          path: hub?.studies?.study_path || null,
          html: hub?.studies?.html || null,
          pdf: hub?.studies?.pdf || null,
          pptx: hub?.studies?.pptx || null,
          xlsx: hub?.studies?.xlsx || null,
          csv: hub?.studies?.csv || null,
        };

  const cfdProv = resolveStageProvenance(state, "cfd");
  const propProv = resolveStageProvenance(state, "propulsor");
  const spProv = resolveStageProvenance(state, "selfprop");
  const studiesProv = resolveStageProvenance(state, "studies");
  const reportsProv = resolveStageProvenance(state, "reports");
  const anyUpstreamStale = Boolean(
    state.provenance?.any_stale || cfdProv.stale || propProv.stale || spProv.stale || studiesProv.stale
  );

  const tabsMeta: Array<{
    id: ReportsSubTabId;
    shortLabel: string;
    exportSlug: string;
    title: string;
    subtitle: string;
    available: boolean;
    canGenerate: boolean;
    inputsStale: boolean;
    staleReason: string | null;
    provInfo: StageProvenanceInfo;
    html: string | null;
    pdf: string | null;
    pptx?: string | null;
    extraFiles?: Array<{ label: string; path: string; suggestedName?: string }>;
    missingRequirements: NormalizedMissingReq[];
    sourceStudio: StudioId;
    sourceStudioLabel: string;
  }> = [
    {
      id: "unified",
      shortLabel: "★ Unified Master Dossier",
      exportSlug: `${prjSlug}_00_Unified_Ship_Propulsor_Master_Report`,
      title: "Unified End-to-End Ship–Propulsor Executive Dossier",
      subtitle: "Combined Hull & Hydrostatics + Tow-Tank VOF + 3D Propulsor + Open-Water MRF + Parametric Studies",
      available: Boolean(hub?.unified?.available),
      canGenerate: Boolean(hub?.unified?.can_generate),
      inputsStale: anyUpstreamStale,
      staleReason: anyUpstreamStale
        ? reportsProv.staleReason || "One or more upstream stages (CFD, Propulsor, Self-Propulsion, or Dynamics) changed since last build."
        : null,
      provInfo: reportsProv,
      html: hub?.unified?.html || null,
      pdf: hub?.unified?.pdf || null,
      extraFiles: hub?.portal_html
        ? [
            {
              label: "All-Reports HTML Portal Index (.html)",
              path: hub.portal_html,
              suggestedName: validationWorkspace
                ? `${prjSlug}_00_Reports_Portal_Index.html`
                : `${prjSlug}_00_Project_Reports.html`,
            },
          ]
        : [],
      missingRequirements: normalizeMissingItems(hub?.unified?.missing_requirements),
      sourceStudio: "selfprop",
      sourceStudioLabel: "Stages 1–5 Combined",
    },
    {
      id: "cfd",
      shortLabel: "Resistance & Self-Prop CFD",
      exportSlug: `${prjSlug}_01_TowTank_CFD_Report`,
      title: "Tow-Tank 2-Phase VOF Resistance & Coupled Self-Propulsion Report",
      subtitle: "Bare-hull drag breakdown, 3D Kelvin wave cuts, wall y+, nominal wake & behind-hull MRF / disk equilibrium",
      available: Boolean(hub?.cfd?.available),
      canGenerate: Boolean(hub?.cfd?.can_generate),
      inputsStale: Boolean(cfdProv.stale || spProv.stale),
      staleReason: cfdProv.stale ? cfdProv.staleReason : spProv.stale ? spProv.staleReason : null,
      provInfo: cfdProv,
      html: hub?.cfd?.html || null,
      pdf: hub?.cfd?.pdf || null,
      pptx: hub?.cfd?.pptx || null,
      extraFiles: hub?.cfd?.work_dir ? [{ label: "Open Run Folder", path: hub.cfd.work_dir }] : [],
      missingRequirements: normalizeMissingItems(hub?.cfd?.missing_requirements),
      sourceStudio: "cfd",
      sourceStudioLabel: "2 · Resistance / 4 · Self-Prop",
    },
    {
      id: "propulsor",
      shortLabel: "3D Propulsor & MRF",
      exportSlug: `${prjSlug}_02_Propulsor_3D_Engineering_Dossier`,
      title: "3D Wake-Adapted Propulsor, Cavitation/URN, Tet10 FEM & Open-Water MRF Dossier",
      subtitle: "4-quadrant naval propeller drawing, 3D Morino BEM, sheet cavitation, DNV SILENT-E URN, Campbell & 360° OW MRF",
      available: Boolean(hub?.propulsor?.available),
      canGenerate: Boolean(hub?.propulsor?.can_generate),
      inputsStale: Boolean(propProv.stale),
      staleReason: propProv.staleReason,
      provInfo: propProv,
      html: hub?.propulsor?.html || null,
      pdf: hub?.propulsor?.pdf || null,
      extraFiles: [
        ...(hub?.propulsor?.cmm_csv
          ? [{ label: "ISO 484 CMM Inspection CSV", path: hub.propulsor.cmm_csv, suggestedName: `${prjSlug}_02_Propulsor_ISO484_CMM.csv` }]
          : []),
        ...(hub?.propulsor?.offsets_xlsx
          ? [{ label: "ITTC Offsets Workbook (.xlsx)", path: hub.propulsor.offsets_xlsx, suggestedName: `${prjSlug}_02_Propulsor_ITTC_Offsets.xlsx` }]
          : []),
        ...(hub?.propulsor?.open_water_csv
          ? [{ label: "3D MRF Open-Water Curve (.csv)", path: hub.propulsor.open_water_csv, suggestedName: `${prjSlug}_02_Propulsor_3D_MRF_OpenWater.csv` }]
          : []),
        ...(state.blade?.cad_files?.running_step
          ? [{ label: "Running Blade Solid (.step)", path: state.blade.cad_files.running_step }]
          : []),
      ],
      missingRequirements: normalizeMissingItems(hub?.propulsor?.missing_requirements),
      sourceStudio: "propulsor",
      sourceStudioLabel: "3 · Propulsor 3D",
    },
    {
      id: "studies",
      shortLabel: "Studies & DB",
      exportSlug: `${prjSlug}_03_Study_${String(activeStudyDossier?.name || "Active").replace(/[^A-Za-z0-9._-]+/g, "_")}_Report`,
      title: `Parametric Study & Multi-Run Comparison Dossier${activeStudyDossier?.name ? ` — ${activeStudyDossier.name}` : ""}`,
      subtitle: "Speed / Froude curves, multi-condition loading matrices, 3-grid ITTC GCI refinement & Parametric Run Ledger",
      available: Boolean(activeStudyDossier?.html || activeStudyDossier?.pdf),
      canGenerate: Boolean(hub?.studies?.can_generate),
      inputsStale: Boolean(studiesProv.stale),
      staleReason: studiesProv.staleReason,
      provInfo: studiesProv,
      html: activeStudyDossier?.html || null,
      pdf: activeStudyDossier?.pdf || null,
      pptx: activeStudyDossier?.pptx || null,
      extraFiles: [
        ...(activeStudyDossier?.xlsx
          ? [{ label: "Study Matrix Workbook (.xlsx)", path: activeStudyDossier.xlsx, suggestedName: `${prjSlug}_03_Study_Matrix.xlsx` }]
          : []),
        ...(activeStudyDossier?.csv
          ? [{ label: "Study Matrix Table (.csv)", path: activeStudyDossier.csv, suggestedName: `${prjSlug}_03_Study_Matrix.csv` }]
          : []),
      ],
      missingRequirements: normalizeMissingItems(hub?.studies?.missing_requirements),
      sourceStudio: "studies",
      sourceStudioLabel: "6 · Studies & Ledger",
    },
    ...(validationWorkspace
      ? [
          {
            id: "validation" as const,
            shortLabel: "CFD vs. EFD Validation",
            exportSlug: `${prjSlug}_04_CFD_vs_EFD_Validation_Report`,
            title: "Experimental Tow-Tank & Cavitation-Tunnel Validation Dossier (CFD vs. EFD)",
            subtitle:
              "Ansys Fluent 2026 R1 benchmark correlation against UTokyo Wigley VOF, DTMB P4119 & MARIN Ka 4-70 + Kort 19A EFD",
            available: Boolean(hub?.validation?.available),
            canGenerate: false,
            inputsStale: false,
            staleReason: null,
            provInfo: reportsProv,
            html: hub?.validation?.html || null,
            pdf: hub?.validation?.pdf || null,
            missingRequirements: normalizeMissingItems(hub?.validation?.missing_requirements),
            sourceStudio: "studies" as const,
            sourceStudioLabel: "Benchmarks Suite",
          },
        ]
      : []),
  ];

  const getTabReadiness = (t: (typeof tabsMeta)[number]) => {
    if (!t.available) {
      return t.canGenerate
        ? {
            label: "Build",
            toneClass: "bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/35",
            icon: "build" as const,
            title: "Upstream results are available; dossier file has not been generated yet.",
          }
        : {
            label: "Pending",
            toneClass: "bg-slate-500/15 text-[var(--text-muted)] border border-[var(--border-subtle)]",
            icon: "pending" as const,
            title: "Required upstream engineering evidence is not yet complete.",
          };
    }
    if (t.inputsStale) {
      return {
        label: "File Ready · Inputs Stale",
        toneClass: "bg-amber-500/18 text-amber-900 dark:text-amber-300 border border-amber-500/45",
        icon: "warn" as const,
        title: t.staleReason || "Dossier file exists on disk, but active workspace inputs changed since last evaluation.",
      };
    }
    if (t.missingRequirements.length > 0) {
      return {
        label: "Ready (Partial)",
        toneClass: "bg-sky-500/15 text-sky-800 dark:text-sky-300 border border-sky-500/35",
        icon: "warn" as const,
        title: `Dossier file exists on disk, but ${t.missingRequirements.length} evidence section(s) are missing or incomplete.`,
      };
    }
    return {
      label: "File Ready",
      toneClass: "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 border border-emerald-500/35",
      icon: "ok" as const,
      title: "Dossier file built from current workspace inputs (separate from formal engineering sign-off).",
    };
  };

  const cur = tabsMeta.find((t) => t.id === activeTab) || tabsMeta[0];
  const curReadiness = getTabReadiness(cur);
  const effectivePreviewPath = viewFormat === "pdf" ? cur.pdf || cur.html : cur.html || cur.pdf;
  const isPreviewHtml = Boolean(effectivePreviewPath && /\.html?$/i.test(effectivePreviewPath));
  const previewSrcUrl = effectivePreviewPath ? `${getFilePreviewUrl(effectivePreviewPath)}&v=${refreshSeq}` : "";

  const scaleInfo = resolveEffectiveScaleInfo(state);
  const scaleRatio = Number(state.project?.scale_ratio || 1);
  const activeDraftModel = Number(state.hydro?.draft);
  const activeDraftShip = Number(state.commercial?.scale_regime?.ship?.T_m);
  const activeDraftEffective = Number.isFinite(activeDraftShip) && activeDraftShip > 0 ? activeDraftShip : activeDraftModel;
  const cachedBladeDraft = Number(state.blade?.inputs?.hull_T_m);
  const cachedFossenDraft = Number(state.fossen?.metadata?.T_m);
  const draftComparisons: Array<{ label: string; val: number }> = [];
  if (Number.isFinite(cachedBladeDraft) && cachedBladeDraft > 0 && Number.isFinite(activeDraftEffective)) {
    if (Math.abs(cachedBladeDraft - activeDraftEffective) > 0.02) {
      draftComparisons.push({ label: "Propulsor cached draft", val: cachedBladeDraft });
    }
  }
  if (Number.isFinite(cachedFossenDraft) && cachedFossenDraft > 0 && Number.isFinite(activeDraftModel)) {
    const fossenVsModel = Math.abs(cachedFossenDraft - activeDraftModel) > 0.02;
    const fossenVsShip = Number.isFinite(activeDraftShip) ? Math.abs(cachedFossenDraft - activeDraftShip) > 0.02 : true;
    if (fossenVsModel && fossenVsShip) {
      draftComparisons.push({ label: "Dynamics cached draft", val: cachedFossenDraft });
    }
  }

  // Propulsor case/scale/parameter comparison against active workspace propeller config
  const cfgProp = (state.project?.cfg?.propeller || {}) as Record<string, any>;
  const bladeIn = (state.blade?.inputs || {}) as Record<string, any>;
  const bladeZ = Number(bladeIn.Z ?? 0);
  const bladeD = Number(bladeIn.D_m ?? 0);
  const cfgZ = Number(cfgProp.n_blades ?? cfgProp.Z ?? 0);
  const cfgD = Number(cfgProp.diameter ?? 0);
  const cfgDForRegime = scaleInfo.isFullScaleShip || Math.abs(scaleRatio - 1) <= 0.05 ? cfgD : cfgD * scaleRatio;
  const propulsorMismatches: string[] = [];
  if (bladeZ > 0 && cfgZ > 0 && Math.round(bladeZ) !== Math.round(cfgZ)) {
    propulsorMismatches.push(`Blade count Z=${Math.round(bladeZ)} in dossier vs. Z=${Math.round(cfgZ)} in active config`);
  }
  if (bladeD > 0 && cfgDForRegime > 0 && Math.abs(bladeD - cfgDForRegime) > 0.02 && Math.abs(bladeD - cfgD) > 0.02) {
    propulsorMismatches.push(`Diameter D=${bladeD.toFixed(3)} m in propulsor dossier vs. D=${cfgDForRegime.toFixed(3)} m active`);
  }
  const propCaseLabel =
    bladeZ > 0 && bladeD > 0 ? `Z=${Math.round(bladeZ)}, D=${bladeD.toFixed(3)} m` : null;

  const activeStudyName = state.studies?.active_study?.name || activeStudyDossier?.name || null;
  const studyTotalRows = state.studies?.rows?.length ?? 0;
  const studyDoneRows = (state.studies?.rows || []).filter((r) => r.R_T_N != null).length;
  const studyEmptyRunNotice =
    cur.id === "studies" && studyTotalRows > 0 && studyDoneRows === 0
      ? `Study "${activeStudyName || "Active Study"}" has 0/${studyTotalRows} completed CFD runs — charts/waterfalls reflect unpopulated or reference state until Fluent runs finish.`
      : null;

  const activeSpeedKn = Number(state.hydro?.speed_kn);
  const activeSpeedMs = Number(state.hydro?.speed_ms);
  const activeDraftLabel =
    Number.isFinite(activeDraftShip) && activeDraftShip > 0 && Math.abs(scaleRatio - 1) > 0.05
      ? `${activeDraftShip.toFixed(2)} m ship (${activeDraftModel.toFixed(3)} m model)`
      : Number.isFinite(activeDraftModel)
      ? `${activeDraftModel.toFixed(2)} m`
      : "—";
  const activeSpeedLabel = Number.isFinite(activeSpeedKn)
    ? `${activeSpeedKn.toFixed(2)} kn (${Number.isFinite(activeSpeedMs) ? activeSpeedMs.toFixed(2) : "—"} m/s)`
    : "—";
  const lastJobTs = state.jobs?.last?.ended_at || state.jobs?.last?.started_at;
  const reportTimestampLabel =
    previewLastModified ||
    state.loaded_run_meta?.timestamp ||
    (lastJobTs ? new Date(lastJobTs * 1000).toLocaleString() : null) ||
    (cur.available ? "Saved on disk (current workspace)" : "Not generated yet");
  const sourceRevLabel =
    state.loaded_run_meta?.run_id != null
      ? `Run #${state.loaded_run_meta.run_id} (${state.loaded_run_meta.label})`
      : cur.provInfo.hash
      ? `Rev ${cur.provInfo.hash}`
      : state.provenance?.overall_label || "Live workspace";
  const primaryBuildScopeMap: Record<ReportsSubTabId, string> = {
    unified: "Master Dossier",
    cfd: "CFD Report",
    propulsor: "Propulsor Dossier",
    studies: "Study Dossier",
    validation: "Validation Report",
  };
  const primaryBuildLabel = `${cur.available ? "Rebuild" : "Build"} ${primaryBuildScopeMap[cur.id] || cur.shortLabel}`;
  const hasAnyMismatch =
    cur.inputsStale ||
    draftComparisons.length > 0 ||
    propulsorMismatches.length > 0 ||
    cur.missingRequirements.length > 0 ||
    Boolean(studyEmptyRunNotice) ||
    Boolean(state.loaded_run_meta?.diff_keys?.length);

  // Lightweight GET probe (never HEAD on @app.get!) for both HTML and PDF embedded previews (P1 - REPORT PREVIEW)
  useEffect(() => {
    if (!effectivePreviewPath || !previewSrcUrl) {
      setPreviewStatus("idle");
      setPreviewError(null);
      setPreviewLastModified(null);
      return;
    }
    const ctrl = new AbortController();
    setPreviewStatus("checking");
    setPreviewError(null);
    fetch(previewSrcUrl, {
      method: "GET",
      headers: { Range: "bytes=0-1023" },
      signal: ctrl.signal,
    })
      .then(async (res) => {
        if (ctrl.signal.aborted) return;
        const lm = res.headers.get("last-modified");
        if (lm) {
          const parsedLm = new Date(lm);
          setPreviewLastModified(Number.isNaN(parsedLm.getTime()) ? lm : parsedLm.toLocaleString());
        } else {
          setPreviewLastModified(null);
        }
        if (res.ok) {
          setPreviewStatus("ready");
          setPreviewError(null);
        } else {
          let detail = `HTTP ${res.status} ${res.statusText || ""}`.trim();
          try {
            const txt = await res.text();
            if (txt) {
              try {
                const parsed = JSON.parse(txt);
                detail = String(parsed?.detail || detail);
              } catch {
                detail = `${detail}: ${txt.slice(0, 140)}`;
              }
            }
          } catch {
            // ignore body parse failure
          }
          setPreviewStatus("error");
          setPreviewError(detail);
        }
      })
      .catch((err: any) => {
        if (ctrl.signal.aborted) return;
        setPreviewStatus("error");
        setPreviewError(err?.message || "Failed to reach local preview endpoint.");
      });
    return () => ctrl.abort();
  }, [previewSrcUrl, effectivePreviewPath]);

  const handleSelectDossierLayer = (nextLayer: DossierLayerId) => {
    setDossierLayer(nextLayer);
    dossierLayerRef.current = nextLayer;
    if (viewFormat === "pdf" && cur.html) {
      setViewFormat("html");
      return;
    }
    if (isPreviewHtml) {
      dispatchDossierLayerToIframe(reportIframeRef.current, nextLayer, previewSrcUrl);
    }
  };

  const runBuildForTab = async (tid: ReportsSubTabId) => {
    setBusyKey(tid);
    try {
      if (tid === "unified") await onBuildUnified();
      else if (tid === "cfd") await onBuildCfdReport();
      else if (tid === "propulsor") await onBuildBladeDossier();
      else if (tid === "studies") await onBuildStudyReport();
      setRefreshSeq((s) => s + 1);
    } finally {
      setBusyKey(null);
    }
  };

  const handleExportSingle = async (sourcePath: string, suggestedName?: string) => {
    const key = `single:${sourcePath}`;
    setExportBusy(key);
    try {
      const res = await api.exportSingleReport({
        source_path: sourcePath,
        suggested_name: suggestedName,
      });
      if (res.canceled) return;
      if (res.ok && res.saved_path) {
        const kb = res.size_bytes ? `${(res.size_bytes / 1024).toFixed(1)} KB` : "";
        setLastExport({
          summary: `Exported ${res.filename || res.saved_path.split(/[/\\]/).pop()}${kb ? ` (${kb})` : ""}`,
          primaryPath: res.saved_path,
          folderPath: res.folder || res.saved_path,
        });
        onNotify?.(`Exported ${res.filename || "report file"}`);
      }
    } catch (err: any) {
      onNotify?.(err?.message || "Export failed", "warn");
    } finally {
      setExportBusy(null);
    }
  };

  const handleExportBundle = async (mode: "folder" | "zip" | "workspace_hub", scope: string = "all", openAfter = false) => {
    const key = `bundle:${mode}:${scope}`;
    setExportBusy(key);
    try {
      const res = await api.exportReportsBundle({ mode, scope, open_after: openAfter });
      if (res.state && onStateChange) onStateChange(res.state);
      if (res.canceled) return;
      if (res.ok) {
        if (mode === "zip" && res.saved_path) {
          const mb = res.size_bytes ? `${(res.size_bytes / (1024 * 1024)).toFixed(2)} MB` : "";
          setLastExport({
            summary: `Exported ${res.count || 0} report & HTML files to ZIP${mb ? ` (${mb})` : ""}`,
            primaryPath: res.saved_path,
            folderPath: res.folder || res.saved_path,
          });
          onNotify?.(`Exported ${res.count || 0} reports to ${res.saved_path.split(/[/\\]/).pop()}`);
        } else if (res.exported_dir) {
          setLastExport({
            summary: `Exported ${res.count || 0} HTML & report files together in one folder`,
            primaryPath: res.portal_html || res.exported_dir,
            folderPath: res.exported_dir,
          });
          onNotify?.(`Exported ${res.count || 0} HTML & report files to ${res.exported_dir.split(/[/\\]/).pop()}`);
        }
      }
    } catch (err: any) {
      onNotify?.(err?.message || "Bundle export failed", "warn");
    } finally {
      setExportBusy(null);
    }
  };

  const jumpToBlocker = (studio?: StudioId, subject?: InspectorSubjectId) => {
    if (!studio) {
      onNavigateStudio(cur.sourceStudio);
      return;
    }
    if (onNavigateStage) {
      onNavigateStage(studio, subject);
    } else {
      onNavigateStudio(studio);
    }
  };

  const activeFiles = [
    ...(cur.html
      ? [
          {
            label: "Interactive HTML Report (.html)",
            path: cur.html,
            suggestedName: `${cur.exportSlug}.html`,
            isDir: false,
          },
        ]
      : []),
    ...(cur.pdf
      ? [
          {
            label: "Engineering PDF Report (.pdf)",
            path: cur.pdf,
            suggestedName: `${cur.exportSlug}.pdf`,
            isDir: false,
          },
        ]
      : []),
    ...(cur.pptx
      ? [
          {
            label: "Executive Slide Deck (.pptx)",
            path: cur.pptx,
            suggestedName: `${cur.exportSlug}.pptx`,
            isDir: false,
          },
        ]
      : []),
    ...(cur.extraFiles || []).map((ef) => ({
      label: ef.label,
      path: ef.path,
      suggestedName: ef.suggestedName,
      isDir: ef.label.toLowerCase().includes("folder"),
    })),
  ];

  if (activeSubject === null) {
    return (
      <div className="flex-1 flex items-center justify-center p-6 bg-[var(--bg-app)]">
        <div
          data-testid="reports-empty-selection"
          className="max-w-lg rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center space-y-3 shadow-sm"
        >
          <FileText className="w-8 h-8 text-amber-500 mx-auto opacity-85" />
          <div className="text-[13.5px] font-bold text-[var(--text-primary)]">
            No engineering dossier subject selected
          </div>
          <p className="text-[11.5px] text-[var(--text-secondary)] leading-relaxed">
            Select a dossier in the navigation tree or pick one below to preview HTML/PDF engineering evidence, missing requirements, and client handover exports.
          </p>
          <div className="flex flex-wrap justify-center gap-1.5 pt-1">
            {tabsMeta.map((tab) => {
              const r = getTabReadiness(tab);
              return (
                <button
                  key={tab.id}
                  type="button"
                  title={r.title}
                  onClick={() => {
                    onSelectTab(tab.id);
                    onSelectSubject?.(REPORT_TAB_TO_SUBJECT[tab.id]);
                  }}
                  className="px-3 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1.5"
                >
                  <span>{tab.shortLabel}</span>
                  <span className={`text-[9.5px] font-mono px-1.5 py-0.5 rounded inline-flex items-center gap-1 ${r.toneClass}`}>
                    {r.icon === "warn" && <AlertTriangle className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />}
                    {r.icon === "ok" && <CheckCircle2 className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />}
                    <span>{r.label}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      data-help-id={cur.id === "unified" ? "s5_reports_hub" : "s5_discipline_reports"}
      data-help-label={`Studio 5 · ${cur.shortLabel}`}
      onPointerDown={(e) =>
        syncHelpEvent(
          e,
          cur.id === "unified" ? "s5_reports_hub" : "s5_discipline_reports",
          `Studio 5 · ${cur.shortLabel}`
        )
      }
      className="flex-1 flex overflow-hidden min-h-0 bg-[var(--bg-app)] relative"
    >
      {/* Collapsible Left Dossier Selector & 1-Click Client Handover Dock */}
      {!sidebarCollapsed && (
        <aside className="w-[304px] shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-card)]/75 overflow-y-auto p-2.5 space-y-2.5 studio-pane relative">
          <div
            data-help-id="s5_reports_hub"
            data-help-label="Studio 5 · Engineering Reports Hub"
            className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs space-y-2"
          >
            <div className="flex items-center justify-between gap-1.5">
              <div className="text-[12px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
                <FileText className="w-4 h-4 text-amber-500 shrink-0" />
                <span>Engineering Dossiers</span>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {(() => {
                  const builtCount = tabsMeta.filter((t) => t.available).length;
                  const cleanCount = tabsMeta.filter(
                    (t) => t.available && !t.inputsStale && t.missingRequirements.length === 0
                  ).length;
                  const hasPartialOrStale = builtCount > cleanCount;
                  return (
                    <span
                      title="Files generated on disk vs. fully current & complete dossiers"
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded font-bold tabular-nums inline-flex items-center gap-1 ${
                        hasPartialOrStale
                          ? "bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/35"
                          : cleanCount > 0
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35"
                          : "bg-slate-500/15 text-[var(--text-muted)]"
                      }`}
                    >
                      {hasPartialOrStale && <AlertTriangle className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />}
                      <span>
                        {cleanCount}/{tabsMeta.length} Current
                        {builtCount > cleanCount ? ` (${builtCount} Built)` : ""}
                      </span>
                    </span>
                  );
                })()}
                <HelpIconButton topicId="s5_reports_hub" label="Engineering Reports Hub" />
                <button
                  type="button"
                  data-testid="collapse-reports-dock"
                  onClick={() => setSidebarCollapsed(true)}
                  title="Collapse Dossier Sidebar for full-screen report preview"
                  aria-label="Collapse dossier sidebar"
                  className="p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              {tabsMeta.map((t) => {
                const selected = t.id === cur.id;
                const tabTid = t.id === "unified" ? "s5_reports_hub" : "s5_discipline_reports";
                const readiness = getTabReadiness(t);
                return (
                  <button
                    key={t.id}
                    type="button"
                    title={readiness.title}
                    onPointerDown={(e) => syncHelpEvent(e, tabTid, `Studio 5 · ${t.shortLabel}`)}
                    onClick={() => {
                      syncHelpPanel(tabTid, `Studio 5 · ${t.shortLabel}`);
                      onSelectTab(t.id);
                      onSelectSubject?.(REPORT_TAB_TO_SUBJECT[t.id]);
                    }}
                    className={`w-full text-left p-2 rounded-lg border transition-all ${
                      selected
                        ? "border-sky-500 bg-sky-500/10 ring-1 ring-sky-500/35"
                        : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-[11.5px] font-bold text-[var(--text-primary)] truncate">{t.shortLabel}</span>
                      <span
                        className={`text-[9.5px] font-mono font-bold px-1.5 py-0.5 rounded shrink-0 inline-flex items-center gap-1 ${readiness.toneClass}`}
                      >
                        {readiness.icon === "warn" && <AlertTriangle className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />}
                        {readiness.icon === "ok" && <CheckCircle2 className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />}
                        <span>{readiness.label}</span>
                      </span>
                    </div>
                    <div className="mt-0.5 flex items-center justify-between text-[10px] text-[var(--text-muted)]">
                      <span className="truncate">{t.sourceStudioLabel}</span>
                      <span className="font-mono shrink-0">
                        {[t.html ? "HTML" : null, t.pdf ? "PDF" : null, t.pptx ? "PPTX" : null].filter(Boolean).join(" · ") || "—"}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Compact Sidebar Provenance & Active-Case / Draft / Scale Mismatch Check */}
            <div
              data-testid="reports-sidebar-provenance"
              className={`px-2 py-1.5 rounded border text-[10px] space-y-0.5 leading-snug ${
                hasAnyMismatch
                  ? "border-amber-500/45 bg-amber-500/10 text-amber-900 dark:text-amber-200"
                  : "border-[var(--border-subtle)] bg-[var(--bg-card)] text-[var(--text-muted)]"
              }`}
            >
              <div className="flex items-center justify-between gap-1 font-mono tabular-nums">
                <span className="truncate font-semibold text-[var(--text-primary)]">
                  {state.project?.name || "Active"} · {scaleInfo.scaleBadgeRole} ({sourceRevLabel})
                </span>
                <span className="shrink-0">T = {activeDraftLabel}</span>
              </div>
              <div className="truncate" title={reportTimestampLabel}>
                Report date: {reportTimestampLabel}{propCaseLabel ? ` · Propulsor: ${propCaseLabel}` : ""}
              </div>
              {draftComparisons.length > 0 && (
                <div className="font-semibold text-amber-800 dark:text-amber-300">
                  Draft mismatch: active {activeDraftLabel} vs{" "}
                  {draftComparisons.map((d) => `${d.label} ${d.val.toFixed(2)} m`).join(" · ")}
                </div>
              )}
              {propulsorMismatches.length > 0 && (
                <div className="font-semibold text-amber-800 dark:text-amber-300">
                  Propulsor mismatch: {propulsorMismatches.join(" · ")}
                </div>
              )}
              {studyEmptyRunNotice && (
                <div className="font-semibold text-amber-800 dark:text-amber-300">{studyEmptyRunNotice}</div>
              )}
              <div>
                Dossiers preserve explicit <strong>unavailable-evidence caveats</strong>; <span className="font-mono">CHECK REQUIRED</span> and automated screening badges are not formal engineering or class society approval.
              </div>
            </div>
          </div>

          {/* Itemized Missing-Evidence Checklist in Sidebar if any */}
          {cur.missingRequirements.length > 0 && (
            <div
              data-testid="reports-missing-evidence-sidebar"
              className="rounded-xl border border-amber-500/35 bg-[var(--bg-panel)] p-3 space-y-1.5 shadow-xs"
            >
              <div className="text-[11px] font-bold text-amber-800 dark:text-amber-300 flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>Missing / Partial Evidence ({cur.missingRequirements.length})</span>
              </div>
              <div className="space-y-1.5">
                {cur.missingRequirements.map((req) => (
                  <div
                    key={req.key}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1 text-[10.5px]"
                  >
                    <div className="font-bold text-[var(--text-primary)]">{req.label}</div>
                    <div className="text-[10px] text-[var(--text-secondary)] leading-snug">{req.detail}</div>
                    {req.targetStudio && (
                      <button
                        type="button"
                        onClick={() => jumpToBlocker(req.targetStudio, req.targetSubject)}
                        className="text-[10px] font-bold text-sky-600 dark:text-sky-400 hover:underline flex items-center gap-1"
                      >
                        <span>{req.actionLabel || `Go to ${req.targetStudio}`}</span>
                        <ArrowRight className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 1-Click Client Handover Export Pack */}
          <div
            data-help-id="s5_export_bundle"
            data-help-label="Studio 5 · Export HTML & Report Files"
            onPointerDown={(e) => syncHelpEvent(e, "s5_export_bundle", "Studio 5 · Export HTML & Report Files")}
            className="rounded-xl border border-sky-500/35 bg-[var(--bg-panel)] p-3 shadow-xs space-y-2"
          >
            <div className="flex items-center justify-between">
              <div className="text-[11.5px] font-bold text-[var(--text-primary)] flex items-center gap-1.5">
                <Download className="w-3.5 h-3.5 text-sky-500" />
                <span>Client Handover Pack</span>
              </div>
              <div className="flex items-center gap-1">
                {hub?.exported_reports_count ? (
                  <span className="text-[9.5px] font-mono px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-semibold">
                    {hub.exported_reports_count} files
                  </span>
                ) : null}
                <HelpIconButton topicId="s5_export_bundle" label="Export HTML & Report Files" />
              </div>
            </div>

            <button
              type="button"
              disabled={exportBusy !== null}
              onClick={() => handleExportBundle("folder", "all", false)}
              className="w-full py-2 px-3 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 dark:hover:bg-sky-500 disabled:opacity-50 text-white font-bold text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
            >
              {exportBusy === "bundle:folder:all" ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <FolderOpen className="w-3.5 h-3.5" />
              )}
              <span>Export All Reports to Folder…</span>
            </button>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleExportBundle("zip", "all", false)}
                className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-50 text-[10.5px] font-semibold flex items-center justify-center gap-1"
                title="Save all HTML, PDF, PPTX, XLSX & CSV reports into a single portable .zip archive"
              >
                {exportBusy === "bundle:zip:all" ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Archive className="w-3.5 h-3.5 text-amber-500" />
                )}
                <span>Export ZIP (.zip)</span>
              </button>

              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleExportBundle("workspace_hub", "all", true)}
                className="py-1.5 px-2 rounded border border-emerald-500/35 bg-emerald-500/10 hover:bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 text-[10.5px] font-semibold flex items-center justify-center gap-1"
                title={hub?.exported_reports_dir || "Sync and open project reports"}
              >
                <FolderOpen className="w-3.5 h-3.5 shrink-0" />
                <span>Open Folder</span>
              </button>
            </div>

            {hub?.exported_reports_dir && (
              <PathChip
                path={hub.exported_reports_dir}
                label="Pack Dir"
                compact
                onOpen={onOpenPath}
              />
            )}
          </div>

          {/* Progressive Drawer: Individual Deliverables & Discipline Rebuilds */}
          <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
            <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11px] font-bold text-[var(--text-primary)] select-none">
              <span>+ Files &amp; Discipline Rebuilds</span>
              <span className="font-mono text-[10px] text-[var(--text-muted)] shrink-0">
                {activeFiles.length} files ▾
              </span>
            </summary>
            <div className="p-2.5 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-2">
              <div className="space-y-1 text-[10.5px]">
                {activeFiles.map((item, idx) => (
                  <div
                    key={idx}
                    className="px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] space-y-1"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="truncate font-medium text-[var(--text-primary)]" title={item.path}>
                        {item.label}
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        {!item.isDir && (
                          <button
                            type="button"
                            disabled={exportBusy !== null}
                            onClick={() => handleExportSingle(item.path, item.suggestedName)}
                            title={`Save As (${item.suggestedName || item.path.split(/[/\\]/).pop()})`}
                            className="px-1.5 py-0.5 rounded bg-sky-500/15 hover:bg-sky-500/25 text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
                          >
                            Save
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => onOpenPath(item.path)}
                          title="Open externally on workstation"
                          className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] font-semibold text-[10px]"
                        >
                          Open
                        </button>
                      </div>
                    </div>
                    <PathChip path={item.path} compact />
                  </div>
                ))}
                {activeFiles.length === 0 && (
                  <div className="text-[10.5px] text-[var(--text-muted)] py-1">
                    No report files generated yet for this dossier.
                  </div>
                )}
              </div>

              <div className="pt-1.5 border-t border-[var(--border-subtle)]/60 grid grid-cols-1 gap-1">
                <div className="text-[9.5px] font-bold uppercase tracking-wide text-[var(--text-muted)] pb-0.5">
                  Secondary Exports &amp; Per-Discipline Rebuilds
                </div>
                <button
                  type="button"
                  disabled={exportBusy !== null}
                  onClick={() => handleExportBundle("folder", "html_only", false)}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-50 text-[10.5px] font-semibold flex items-center justify-between"
                >
                  <span className="flex items-center gap-1.5">
                    <FileCode2 className="w-3.5 h-3.5 text-sky-500" />
                    <span>Export Interactive HTMLs Only…</span>
                  </span>
                </button>
                <button
                  type="button"
                  disabled={busyKey !== null || !hub?.unified?.can_generate}
                  onClick={() => {
                    onSelectTab("unified");
                    runBuildForTab("unified");
                  }}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold flex items-center justify-between"
                >
                  <span>Rebuild Unified Master Dossier</span>
                  {busyKey === "unified" ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3 text-amber-500" />}
                </button>
                <button
                  type="button"
                  disabled={busyKey !== null || !hub?.cfd?.can_generate}
                  onClick={() => {
                    onSelectTab("cfd");
                    runBuildForTab("cfd");
                  }}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold flex items-center justify-between"
                >
                  <span>Rebuild Resistance &amp; Self-Prop CFD Report</span>
                  {busyKey === "cfd" ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3 text-sky-500" />}
                </button>
                <button
                  type="button"
                  disabled={busyKey !== null || !hub?.propulsor?.can_generate}
                  onClick={() => {
                    onSelectTab("propulsor");
                    runBuildForTab("propulsor");
                  }}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold flex items-center justify-between"
                >
                  <span>Rebuild 3D Propulsor Dossier</span>
                  {busyKey === "propulsor" ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3 text-emerald-500" />}
                </button>
                <button
                  type="button"
                  disabled={busyKey !== null || !hub?.studies?.can_generate}
                  onClick={() => {
                    onSelectTab("studies");
                    runBuildForTab("studies");
                  }}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold flex items-center justify-between"
                >
                  <span>Rebuild Active Study Dossier</span>
                  {busyKey === "studies" ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3 text-amber-500" />}
                </button>
              </div>
            </div>
          </details>
        </aside>
      )}

      {/* Right Full-Width Clean Report Viewer */}
      <section className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <div className="px-3.5 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            {sidebarCollapsed && (
              <button
                type="button"
                data-testid="expand-reports-dock"
                onClick={() => setSidebarCollapsed(false)}
                className="px-2 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-bold flex items-center gap-1 shrink-0"
              >
                <ChevronRight className="w-3.5 h-3.5" />
                <span>Dossiers</span>
              </button>
            )}
            <span className="text-[12.5px] font-bold text-[var(--text-primary)] truncate">{cur.title}</span>
            <button
              type="button"
              onClick={() => jumpToBlocker(cur.sourceStudio)}
              className="text-[10.5px] font-semibold text-sky-600 dark:text-sky-400 hover:underline shrink-0"
            >
              {cur.sourceStudioLabel} →
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            {cur.id === "studies" && allStudies.length > 1 && (
              <select
                aria-label="Select parametric study dossier"
                value={selectedStudyIdx}
                onChange={(e) => setSelectedStudyIdx(Number(e.target.value))}
                className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 text-[11px] font-semibold"
              >
                {allStudies.map((s, idx) => (
                  <option key={s.path} value={idx}>
                    Study: {s.name}
                  </option>
                ))}
              </select>
            )}

            {/* Format View Toggle */}
            {cur.html && cur.pdf && (
              <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10.5px] font-semibold">
                <button
                  type="button"
                  onClick={() => setViewFormat("html")}
                  className={`px-2 py-0.5 rounded ${
                    viewFormat === "html" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                  }`}
                >
                  Interactive HTML
                </button>
                <button
                  type="button"
                  onClick={() => setViewFormat("pdf")}
                  className={`px-2 py-0.5 rounded ${
                    viewFormat === "pdf" ? "bg-adriti-navy text-white dark:bg-sky-600" : "text-[var(--text-secondary)]"
                  }`}
                >
                  Print PDF
                </button>
              </div>
            )}

            {/* Open & Refresh Actions */}
            {effectivePreviewPath && (
              <button
                type="button"
                onClick={() => onOpenPath(effectivePreviewPath)}
                className="px-2 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
                title="Open active dossier in system browser or PDF viewer"
              >
                <ExternalLink className="w-3 h-3" /> Open
              </button>
            )}
            {cur.canGenerate && (
              <button
                type="button"
                data-testid="reports-primary-build-btn"
                disabled={busyKey !== null}
                onClick={() => runBuildForTab(cur.id)}
                title={`Generate or refresh ${cur.shortLabel} from current workspace results`}
                className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 disabled:opacity-50 text-[11px] font-bold flex items-center gap-1 shadow-xs"
              >
                {busyKey === cur.id ? <Loader2 className="w-3 h-3 animate-spin" /> : <Layers className="w-3 h-3" />}
                <span>{busyKey === cur.id ? "Building…" : primaryBuildLabel}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setRefreshSeq((s) => s + 1)}
              title="Reload embedded preview frame"
              aria-label="Reload embedded preview"
              className="p-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>

            {/* Export Actions */}
            {(cur.html || cur.pdf || cur.pptx) && (
              <span className="h-4 w-px bg-[var(--border-subtle)] mx-0.5" aria-hidden="true" />
            )}
            {cur.html && (
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleExportSingle(cur.html!, `${cur.exportSlug}.html`)}
                className="px-2.5 py-1 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white text-[11px] font-semibold flex items-center gap-1"
                title="Export standalone self-contained HTML file"
              >
                <Download className="w-3 h-3" /> Export HTML
              </button>
            )}
            {cur.pdf && (
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleExportSingle(cur.pdf!, `${cur.exportSlug}.pdf`)}
                className="px-2.5 py-1 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-slate-700 dark:hover:bg-slate-600 disabled:opacity-50 text-white text-[11px] font-semibold flex items-center gap-1"
                title="Export PDF engineering report"
              >
                <Download className="w-3 h-3" /> Export PDF
              </button>
            )}
            {cur.pptx && (
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleExportSingle(cur.pptx!, `${cur.exportSlug}.pptx`)}
                className="px-2.5 py-1 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 text-[11px] font-bold flex items-center gap-1"
                title="Export PowerPoint slide deck"
              >
                <Presentation className="w-3 h-3" /> Export PPTX
              </button>
            )}
          </div>
        </div>

        {/* Report Provenance, Active-Draft Mismatch & Approval Disclaimer Bar */}
        <div
          data-testid="report-provenance-banner"
          className="px-3.5 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-card)]/85 space-y-1.5 shrink-0"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className={`px-2 py-0.5 rounded font-mono text-[10px] font-bold inline-flex items-center gap-1 ${curReadiness.toneClass}`}>
                {curReadiness.icon === "warn" && <AlertTriangle className="w-3 h-3 shrink-0" aria-hidden="true" />}
                {curReadiness.icon === "ok" && <CheckCircle2 className="w-3 h-3 shrink-0" aria-hidden="true" />}
                <span>{curReadiness.label}</span>
              </span>
              <ProvenanceBadge info={cur.provInfo} compact scopeLabel={cur.shortLabel} />
              <span className="inline-flex items-center gap-1 text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                <Clock className="w-3 h-3 text-[var(--text-muted)] shrink-0" aria-hidden="true" />
                <span>Generated: <strong className="text-[var(--text-primary)]">{reportTimestampLabel}</strong></span>
              </span>
              <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                Source: <strong className="text-[var(--text-primary)]">{sourceRevLabel}</strong>
              </span>
              <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                Active ({scaleInfo.scaleBadgeRole}): <strong className="text-[var(--text-primary)]">{state.project?.name || "Workspace"} · T = {activeDraftLabel} · V = {activeSpeedLabel}</strong>
              </span>
              {propCaseLabel && (
                <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                  Propulsor: <strong className="text-[var(--text-primary)]">{propCaseLabel}</strong>
                </span>
              )}
              {cur.id === "studies" && activeStudyName && (
                <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                  Study: <strong className="text-[var(--text-primary)]">{activeStudyName} ({studyDoneRows}/{studyTotalRows} done)</strong>
                </span>
              )}
            </div>
            {effectivePreviewPath && (
              <div className="max-w-[340px] min-w-0">
                <PathChip path={effectivePreviewPath} label="Artifact" compact onOpen={onOpenPath} />
              </div>
            )}
          </div>

          {hasAnyMismatch && (
            <div
              data-testid="report-input-mismatch-alert"
              className="px-2.5 py-1.5 rounded-md border border-amber-500/45 bg-amber-500/12 text-amber-950 dark:text-amber-200 flex flex-wrap items-center justify-between gap-2 text-[11px]"
            >
              <div className="flex items-start gap-1.5 min-w-0 flex-1">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
                <div className="min-w-0 space-y-0.5">
                  <div className="font-semibold">
                    {draftComparisons.length > 0
                      ? `Input Mismatch: Active draft (${activeDraftLabel}) differs from cached/report evidence (${draftComparisons
                          .map((d) => `${d.label}: ${d.val.toFixed(2)} m`)
                          .join("; ")}).`
                      : propulsorMismatches.length > 0
                      ? `Case / Scale Mismatch: ${propulsorMismatches.join("; ")}.`
                      : studyEmptyRunNotice
                      ? studyEmptyRunNotice
                      : cur.inputsStale
                      ? cur.staleReason || "Active workspace inputs changed since this dossier was built."
                      : `Partial Dossier: ${cur.missingRequirements.length} evidence section(s) unavailable or incomplete.`}
                  </div>
                  {propulsorMismatches.length > 0 && draftComparisons.length > 0 && (
                    <div className="text-[10px] font-mono opacity-90">{propulsorMismatches.join(" · ")}</div>
                  )}
                  {state.loaded_run_meta?.diff_keys && state.loaded_run_meta.diff_keys.length > 0 && (
                    <div className="text-[10px] font-mono opacity-85">
                      Run #{state.loaded_run_meta.run_id} config sections restored: {state.loaded_run_meta.diff_keys.join(", ")}
                    </div>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => jumpToBlocker(cur.sourceStudio)}
                  className="px-2 py-0.5 rounded border border-amber-600/40 bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
                >
                  Review {cur.sourceStudioLabel}
                </button>
              </div>
            </div>
          )}

          {(cur.id === "propulsor" || (cur.id === "unified" && state.blade?.has_result)) && (
            <div
              data-testid="propulsor-approval-disclaimer"
              className="px-2.5 py-1 rounded border border-sky-500/35 bg-sky-500/10 text-sky-900 dark:text-sky-200 flex items-center gap-1.5 text-[10.5px]"
            >
              <Info className="w-3.5 h-3.5 text-sky-600 dark:text-sky-400 shrink-0" aria-hidden="true" />
              <span>
                <strong>Screening Dossier Notice:</strong> Any <span className="font-mono font-bold">CHECK REQUIRED</span>, <span className="font-mono font-bold">5-GATE SCREENING PASS (BEM+FEM)</span>, or <span className="font-mono font-bold">CERTIFIED</span> badge reflects automated BEM+FEM screening checks only — formal engineering sign-off and classification society approval remain separate.
              </span>
            </div>
          )}
        </div>

        {/* Export Confirmation Strip */}
        {lastExport && (
          <div className="px-4 py-1.5 bg-emerald-500/15 border-b border-emerald-500/35 flex flex-wrap items-center justify-between gap-2 text-[11.5px] shrink-0">
            <div className="flex items-center gap-2 min-w-0 flex-1">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0" />
              <span className="font-bold text-[var(--text-primary)] shrink-0">{lastExport.summary}:</span>
              <div className="min-w-0 max-w-md">
                <PathChip path={lastExport.folderPath} compact onOpen={onOpenPath} />
              </div>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => onOpenPath(lastExport.primaryPath)}
                className="px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold flex items-center gap-1"
              >
                <ExternalLink className="w-3 h-3" /> Open File
              </button>
              <button
                type="button"
                onClick={() => onOpenPath(lastExport.folderPath)}
                className="px-2 py-0.5 rounded border border-emerald-600/40 bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
              >
                <FolderOpen className="w-3 h-3 text-amber-500" /> Open Folder
              </button>
              <button
                type="button"
                onClick={() => setLastExport(null)}
                className="p-1 rounded hover:bg-emerald-500/20 text-[var(--text-muted)]"
                title="Dismiss export confirmation"
                aria-label="Dismiss export confirmation"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Embedded Live Report Preview Area */}
        <div className="flex-1 bg-slate-200/70 dark:bg-slate-950/70 p-3 overflow-hidden flex flex-col gap-2">
          {effectivePreviewPath && (cur.html || isPreviewHtml) && (
            <DossierThreeLayerBar
              activeLayer={dossierLayer}
              onSelectLayer={handleSelectDossierLayer}
              isPdfMode={viewFormat === "pdf" && !isPreviewHtml}
            />
          )}

          {effectivePreviewPath ? (
            previewStatus === "error" ? (
              <div
                data-testid="report-preview-error-fallback"
                className="flex-1 rounded-lg border border-rose-500/45 bg-[var(--bg-panel)] flex flex-col items-center justify-center p-8 text-center space-y-3"
              >
                <div className="w-12 h-12 rounded-xl bg-rose-500/15 border border-rose-500/35 flex items-center justify-center">
                  <AlertTriangle className="w-6 h-6 text-rose-500" />
                </div>
                <div className="text-[14px] font-bold text-[var(--text-primary)]">
                  Embedded {isPreviewHtml ? "HTML" : "PDF"} Preview Failed
                </div>
                <div className="px-3 py-1.5 rounded bg-rose-500/10 border border-rose-500/30 text-[11.5px] font-mono text-rose-600 dark:text-rose-400 max-w-lg">
                  {previewError || "Preview endpoint returned an error."}
                </div>
                <div className="w-full max-w-lg">
                  <PathChip path={effectivePreviewPath} label="File" onOpen={onOpenPath} />
                </div>
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => onOpenPath(effectivePreviewPath)}
                    className="px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[12px] flex items-center gap-1.5"
                  >
                    <ExternalLink className="w-3.5 h-3.5" /> Open in Browser / OS
                  </button>
                  <a
                    href={getFileDownloadUrl(effectivePreviewPath)}
                    download
                    className="px-3.5 py-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold flex items-center gap-1.5"
                  >
                    <Download className="w-3.5 h-3.5" /> Download {isPreviewHtml ? "HTML" : "PDF"}
                  </a>
                  <button
                    type="button"
                    onClick={() => setRefreshSeq((s) => s + 1)}
                    className="px-3.5 py-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold flex items-center gap-1.5"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Retry Preview
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex-1 min-h-0 flex flex-col gap-1">
                {previewStatus === "checking" && (
                  <div className="px-2.5 py-1 rounded bg-sky-500/12 border border-sky-500/30 text-[10.5px] font-mono text-sky-800 dark:text-sky-300 flex items-center gap-1.5 shrink-0">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    <span>Verifying {isPreviewHtml ? "HTML" : "PDF"} preview stream…</span>
                  </div>
                )}
                <iframe
                  ref={reportIframeRef}
                  key={`${effectivePreviewPath}:${viewFormat}:${refreshSeq}`}
                  src={previewSrcUrl}
                  onLoad={() => {
                    setPreviewStatus("ready");
                    if (isPreviewHtml && dossierLayerRef.current !== "all") {
                      dispatchDossierLayerToIframe(reportIframeRef.current, dossierLayerRef.current, previewSrcUrl);
                    }
                  }}
                  onError={() => {
                    setPreviewStatus("error");
                    setPreviewError(`Embedded ${isPreviewHtml ? "HTML" : "PDF"} frame failed to render.`);
                  }}
                  title={cur.title}
                  className="w-full flex-1 min-h-0 rounded-lg border border-[var(--border-subtle)] bg-white shadow-sm"
                />
              </div>
            )
          ) : (
            <div className="flex-1 rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-col items-center justify-center p-6 overflow-y-auto text-center space-y-3">
              <div className="w-12 h-12 rounded-xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center">
                {busyKey ? (
                  <Loader2 className="w-6 h-6 text-amber-500 animate-spin" />
                ) : (
                  <ShieldCheck className="w-6 h-6 text-amber-500" />
                )}
              </div>
              <div className="text-[14px] font-bold text-[var(--text-primary)]">{cur.title}</div>
              <p className="text-[12px] text-[var(--text-muted)] max-w-md leading-relaxed">
                {cur.canGenerate
                  ? "Underlying simulation / synthesis results are ready in this workspace. Click below to generate the formatted HTML & PDF engineering dossier."
                  : `Complete or load the required engineering stages below to populate ${cur.shortLabel}.`}
              </p>

              {/* Itemized Per-Section Missing-Evidence Checklist (P2 - STUDIES AND REVIEW) */}
              {cur.missingRequirements.length > 0 && (
                <div
                  data-testid="reports-empty-missing-checklist"
                  className="w-full max-w-lg text-left rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-3 space-y-2"
                >
                  <div className="text-[11px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Itemized Missing Evidence Checklist
                  </div>
                  <div className="divide-y divide-[var(--border-subtle)]/60">
                    {cur.missingRequirements.map((req) => (
                      <div key={req.key} className="py-2 first:pt-0 last:pb-0 flex items-start justify-between gap-2 text-[11px]">
                        <div className="min-w-0">
                          <div className="font-bold text-[var(--text-primary)]">{req.label}</div>
                          <div className="text-[10.5px] text-[var(--text-secondary)]">{req.detail}</div>
                        </div>
                        {req.targetStudio && (
                          <button
                            type="button"
                            onClick={() => jumpToBlocker(req.targetStudio, req.targetSubject)}
                            className="px-2 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-[10px] font-bold shrink-0 flex items-center gap-1"
                          >
                            <span>{req.actionLabel || "Fix"}</span>
                            <ArrowRight className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="flex items-center gap-2 pt-1">
                {cur.canGenerate && (
                  <span className="text-[11px] font-semibold text-amber-700 dark:text-amber-300 flex items-center gap-1">
                    <FileSpreadsheet className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Use <strong>{primaryBuildLabel}</strong> in the viewer toolbar above to generate.</span>
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => jumpToBlocker(cur.sourceStudio)}
                  className="px-3.5 py-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[12px] font-semibold"
                >
                  Open {cur.sourceStudioLabel}
                </button>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
