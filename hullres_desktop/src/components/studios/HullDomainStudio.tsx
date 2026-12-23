import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Calculator,
  CheckCircle2,
  Compass,
  Copy,
  Cpu,
  Eye,
  EyeOff,
  FolderOpen,
  Grid3X3,
  Link2,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { api } from "../../api/client";
import {
  AutoAssignFacesSummary,
  AutoSetupDiagnosticPayload,
  CellBudgetData,
  InspectorDetailMode,
  InspectorSubjectId,
  PendingEditEntry,
  ScorecardTile,
  StudioId,
  StudioState,
  UiComplexityTier,
  ValidationFieldError,
} from "../../types";
import { HullCommercialQualificationCard } from "./CommercialCards";
import { LoadingConditionEditor } from "./LoadingConditionEditor";
import {
  AccordionSection,
  ExpertDrawer,
  HelpIconButton,
  LinkedParamSummary,
  MicroNumberInput,
  MicroSelect,
  MicroSlider,
  MicroToggle,
  PathChip,
  ProvenanceBadge,
  ScorecardGrid,
  resolveEffectiveScaleInfo,
  resolveStageProvenance,
  syncHelpEvent,
  syncHelpPanel,
} from "../ui/Primitives";
import { MultiCurveChart } from "../charts/EngineeringCharts";

const AXES = ["+x", "-x", "+y", "-y", "+z", "-z"].map((a) => ({ value: a, label: a }));

const HULL_SUBJECTS: InspectorSubjectId[] = [
  "hull_surface",
  "waterplane",
  "appendages",
  "propeller",
  "flow_domain",
  "refinements",
  "flow_direction",
  "hull_checks",
];

const HULL_SUBJECT_META: Record<
  string,
  { title: string; subtitle: string; helpTopicId: string }
> = {
  hull_surface: {
    title: "Hull Surface & Geometry",
    subtitle: "Source CAD, source-unit reinterpretation, scale regime, principal dimensions & B-Rep faces",
    helpTopicId: "s1_geometry_hull",
  },
  waterplane: {
    title: "Waterplane, Water & Loading",
    subtitle: "Floating position mode, constant-Δ static trim, ITTC water standard & intact stability",
    helpTopicId: "s1_hydrostatics_waterline",
  },
  appendages: {
    title: "Appendages & Stabilizers",
    subtitle: "Empirical ITTC (1+k₂) appendage drag, wake shadow & roll damping B_44",
    helpTopicId: "s1_appendages_drag",
  },
  propeller: {
    title: "Stern Propeller Aperture",
    subtitle: "Nominal wake disk, shaft arrangement & shared coordinates with Resistance / Self-Propulsion",
    helpTopicId: "s1_propeller_disk_placement",
  },
  flow_domain: {
    title: "Flow Domain & Boundaries",
    subtitle: "Tank symmetry, Workshop/ITTC domain clearances, bounds & boundary roles",
    helpTopicId: "s1_domain_bois",
  },
  refinements: {
    title: "Mesh Refinements & y+ Prisms",
    subtitle: "BOI refinement zones, refinement directions, mesh quality, y+ prisms & 3D preview",
    helpTopicId: "s1_mesh_prism",
  },
  flow_direction: {
    title: "Flow Direction & Speed",
    subtitle: "Hull axes triad, drift/heel, shared design speed & wave heading convention",
    helpTopicId: "s1_boundaries_prop_plane",
  },
  hull_checks: {
    title: "Geometry & Setup Checks",
    subtitle: "Readiness checklist, watertightness & preflight diagnostics",
    helpTopicId: "s1_setup_checks",
  },
};

function formatAdaptiveDisp(dispT: number): string {
  if (!Number.isFinite(dispT) || dispT <= 0) return "0.0 kg";
  if (dispT < 0.1) {
    return `${(dispT * 1000).toFixed(1)} kg (${dispT.toFixed(4)} t)`;
  }
  if (dispT < 10) return `${dispT.toFixed(3)} t`;
  return `${dispT.toFixed(1)} t`;
}

function formatAxisLabel(ax: string): string {
  return ax.trim().toUpperCase();
}

function getCollinearWarning(lengthAxis: string, upAxis: string): string | null {
  const la = String(lengthAxis || "+x").trim().toLowerCase();
  const ua = String(upAxis || "+z").trim().toLowerCase();
  const lLetter = la.replace(/^[+-]/, "");
  const uLetter = ua.replace(/^[+-]/, "");
  if (lLetter && lLetter === uLetter) {
    return `Collinear axes invalid: Stern→Bow (${la.toUpperCase()}) and Up (${ua.toUpperCase()}) both lie on the ${uLetter.toUpperCase()} axis. Choose an orthogonal Up axis.`;
  }
  return null;
}

const CAD_UNIT_OPTIONS = [
  { id: "m", f: 1.0, label: "Metres (m)" },
  { id: "mm", f: 0.001, label: "Millimetres (mm)" },
  { id: "cm", f: 0.01, label: "Centimetres (cm)" },
  { id: "in", f: 0.0254, label: "Inches (in)" },
  { id: "ft", f: 0.3048, label: "Feet (ft)" },
] as const;

export const HullDomainInspector: React.FC<{
  state: StudioState;
  expertMode: boolean;
  uiTier?: UiComplexityTier;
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
  onChangeScaleRegime?: (payload: { mode: "model" | "full_scale"; design_scale_ratio?: number; cad_drawn_at?: string }) => Promise<void>;
  meshPreviewOpen?: boolean;
  meshPreviewSourceMode?: "auto" | "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf";
  meshPreviewGroups?: Record<string, boolean>;
  meshCutOffsets?: { x: number | null; y: number | null; z: number | null };
  meshPreviewMeta?: Record<string, any> | null;
  onToggleMeshPreview?: () => void;
  onPreviewPreMesh?: () => void;
  onChangeMeshSourceMode?: (mode: "pre_mesh" | "fluent_h5" | "openwater_mrf" | "behind_mrf") => void;
  onChangeMeshPreviewGroups?: (groups: Record<string, boolean>) => void;
  onChangeMeshCutOffsets?: (cuts: { x: number | null; y: number | null; z: number | null }) => void;
  onLiveDraftScrub: (draftVal: number) => void;
  onOpenHullDialog: () => void;
  onCheckHull: () => void;
  onReloadHull: (patch?: Record<string, any>) => void;
  onFlipAxis: () => void;
  onAutoFaces: () => Promise<any> | void;
  onUpdateBoundaries: (patch: Record<string, any>) => Promise<any> | void;
  onUpdateHydro: (patch: Record<string, any>) => Promise<any> | void;
  onUpdateAppendages?: (patch: Record<string, any>) => Promise<any> | void;
  onUpdateDomain: (patch: Record<string, any>) => Promise<any> | void;
  onUpdateCfd?: (patch: Record<string, any>) => Promise<any> | void;
  onStateChange?: (st: StudioState) => void;
  onRunStages: (stages: string[]) => void;
  onEstimateChecks: () => void;
  onNavigateStudio?: (s: StudioId) => void;
  onOpenAutoPilot?: () => void;
  onRunAutoPilotNow?: () => void;
}> = ({
  state,
  expertMode,
  uiTier = expertMode ? "expert" : "standard",
  activeSubject,
  onSelectSubject,
  detailMode,
  onDetailModeChange,
  validationErrors = [],
  pendingEdits = {},
  onUndo,
  canUndo,
  onNavigateStage,
  onChangeScaleRegime,
  meshPreviewOpen = false,
  meshPreviewSourceMode = "auto",
  meshPreviewGroups = { hull: true, centre: true, water: true },
  meshPreviewMeta = null,
  onToggleMeshPreview,
  onPreviewPreMesh,
  onChangeMeshSourceMode,
  onChangeMeshPreviewGroups,
  onLiveDraftScrub,
  onOpenHullDialog,
  onCheckHull,
  onReloadHull,
  onFlipAxis,
  onAutoFaces,
  onUpdateBoundaries,
  onUpdateHydro,
  onUpdateAppendages,
  onUpdateDomain,
  onUpdateCfd,
  onStateChange,
  onRunStages,
  onEstimateChecks,
  onNavigateStudio,
}) => {
  const prj = state.project;
  const hyd = state.hydro;
  const cfg = prj.cfg || {};
  const appCfg: Record<string, any> = state.appendages || cfg.appendages || {};
  const hullCfg = cfg.hull || {};
  const domCfg = cfg.domain || {};
  const meshCfg = cfg.mesh || {};
  const solCfg = cfg.solver || {};
  const stabCfg = cfg.stability || {};
  const waterCfg = cfg.fluids?.water || {};
  const propCfg = cfg.propeller || {};
  const hpCfg = meshCfg.hull_prisms || {};
  const iaCfg = solCfg.interface_adaption || {};
  const nbCfg = solCfg.numerical_beach || {};

  const overlays = state.scene_overlays;
  const bois: Array<Record<string, any>> = overlays?.bois || domCfg.bois || [];
  const selectedBoiName = overlays?.boi_selected || (bois[0]?.name ?? null);
  const selectedBoi = bois.find((b) => b.name === selectedBoiName) || bois[0] || null;
  const bnds = state.boundaries;
  const meshDet = state.mesh_details;
  const hullDet = state.hull_details;

  const minDraft = Math.max(0.005, 0.04 * (hyd.top_z - hyd.keel_z));
  const maxDraft = Math.max(minDraft + 0.01, 0.94 * (hyd.top_z - hyd.keel_z));
  const rawWlMode = String(hyd.waterline_mode || "draft").toLowerCase();
  const wlMode = rawWlMode === "waterline_z" ? "z_wl" : rawWlMode;
  const waterType = String(waterCfg.type || "own");

  const [showAllSections, setShowAllSections] = useState<boolean>(false);
  const [showInlineCellBudget, setShowInlineCellBudget] = useState<boolean>(false);
  const [boiRenameDraft, setBoiRenameDraft] = useState<string>(selectedBoi?.name || "");
  const [scaleUpdating, setScaleUpdating] = useState<boolean>(false);
  const [scaleError, setScaleError] = useState<string | null>(null);
  const [ratioDraft, setRatioDraft] = useState<number>(() => Number(state.commercial?.scale_regime?.design_scale_ratio ?? 1));
  const [unitPreviewTarget, setUnitPreviewTarget] = useState<{ id: string; f: number; label: string } | null>(null);
  const [prevUnitFactor, setPrevUnitFactor] = useState<number | null>(null);
  const [unitChangeStale, setUnitChangeStale] = useState<boolean>(false);
  const [hydroOpError, setHydroOpError] = useState<string | null>(null);
  const [hydroOpStatus, setHydroOpStatus] = useState<string | null>(null);
  const [faceFeedback, setFaceFeedback] = useState<{ tone: "ok" | "err"; text: string } | null>(null);
  const [autoFacesBusy, setAutoFacesBusy] = useState<boolean>(false);
  const [waterSnapshotNote, setWaterSnapshotNote] = useState<string | null>(null);
  const [axisStaleNote, setAxisStaleNote] = useState<boolean>(false);
  const [meshPreviewUpdating, setMeshPreviewUpdating] = useState<boolean>(false);
  const [hiddenBois, setHiddenBois] = useState<Record<string, boolean>>(() => {
    const cached = (window as any).__adritiHiddenBois;
    return cached && typeof cached === "object" ? { ...cached } : {};
  });
  const [checksRunHash, setChecksRunHash] = useState<string | null>(() => {
    const cached = (window as any).__adritiHullChecksRunHash;
    return typeof cached === "string" && cached ? cached : null;
  });
  const [checksRunning, setChecksRunning] = useState<boolean>(false);
  const [speedUnitDraft, setSpeedUnitDraft] = useState<string>(
    () => state.cfd_extras?.speed_unit || String(cfg.speed?.unit || "m/s")
  );
  const [speedTxError, setSpeedTxError] = useState<string | null>(null);
  const [domainOpStatus, setDomainOpStatus] = useState<string | null>(null);
  const [appendagesOpStatus, setAppendagesOpStatus] = useState<string | null>(null);
  const [speedOpStatus, setSpeedOpStatus] = useState<string | null>(null);
  const [highlightedCheckField, setHighlightedCheckField] = useState<string | null>(null);
  const [inspectedForceSection, setInspectedForceSection] = useState<"hull" | "appendages" | "domain" | "mesh" | null>(null);

  const toggleBoiVisualVisibility = (name: string) => {
    setHiddenBois((prev) => {
      const nextHidden = !prev[name];
      const nextMap = { ...prev, [name]: nextHidden };
      (window as any).__adritiHiddenBois = nextMap;
      window.dispatchEvent(
        new CustomEvent("adriti-boi-visual-visibility", {
          detail: { name, hidden: nextHidden, hiddenBois: nextMap },
        })
      );
      return nextMap;
    });
  };

  useEffect(() => {
    const onSyncBoiVis = (event: Event) => {
      const det = (event as CustomEvent<any>).detail;
      if (!det || typeof det !== "object") return;
      if (det.hiddenBois && typeof det.hiddenBois === "object") {
        setHiddenBois({ ...det.hiddenBois });
      } else if (typeof det.name === "string") {
        setHiddenBois((prev) => ({ ...prev, [det.name]: Boolean(det.hidden) }));
      }
    };
    window.addEventListener("adriti-boi-visual-visibility", onSyncBoiVis);
    return () => window.removeEventListener("adriti-boi-visual-visibility", onSyncBoiVis);
  }, []);

  useEffect(() => {
    setShowAllSections(false);
  }, [activeSubject]);

  useEffect(() => {
    const authoritativeUnit = state.cfd_extras?.speed_unit || String(cfg.speed?.unit || "m/s");
    setSpeedUnitDraft(authoritativeUnit);
  }, [state.cfd_extras?.speed_unit, cfg.speed?.unit]);

  useEffect(() => {
    setBoiRenameDraft(selectedBoi?.name || "");
  }, [selectedBoi?.name]);

  const sr = state.commercial?.scale_regime;
  useEffect(() => {
    if (sr?.design_scale_ratio != null && Number.isFinite(Number(sr.design_scale_ratio))) {
      setRatioDraft(Number(sr.design_scale_ratio));
    }
  }, [sr?.design_scale_ratio]);

  useEffect(() => {
    if (state.cfd_extras?.speed_unit) {
      setSpeedUnitDraft(state.cfd_extras.speed_unit);
    }
  }, [state.cfd_extras?.speed_unit]);

  useEffect(() => {
    if (!state.project.dirty) {
      setAxisStaleNote(false);
      setUnitChangeStale(false);
    }
  }, [state.project.dirty, state.project.work_dir, state.project.hull_path]);

  useEffect(() => {
    let clearHighlightTimer: number | null = null;
    const onInspectCheck = (event: Event) => {
      const det = (event as CustomEvent<any>).detail;
      if (!det || typeof det !== "object") return;
      const fieldKey = det.field ? String(det.field) : "";
      let targetSub = det.subject as InspectorSubjectId | undefined;
      if (!targetSub && fieldKey) {
        if (fieldKey.startsWith("domain.")) targetSub = "flow_domain";
        else if (fieldKey.startsWith("mesh.")) targetSub = "refinements";
        else if (fieldKey.startsWith("waterline.") || fieldKey.startsWith("stability.")) targetSub = "waterplane";
        else if (fieldKey.startsWith("speed.") || fieldKey.startsWith("flow_direction.")) targetSub = "flow_direction";
        else if (fieldKey.startsWith("propeller.")) targetSub = "propeller";
        else if (fieldKey.startsWith("appendages.")) targetSub = "appendages";
        else if (fieldKey.startsWith("hull.") || fieldKey.startsWith("cad_")) targetSub = "hull_surface";
      }
      if (targetSub && HULL_SUBJECTS.includes(targetSub)) {
        if (onSelectSubject && activeSubject !== targetSub) {
          onSelectSubject(targetSub);
        }
        if (targetSub === "flow_domain") setInspectedForceSection("domain");
        else if (targetSub === "refinements") setInspectedForceSection("mesh");
        else if (targetSub === "appendages") setInspectedForceSection("appendages");
        else setInspectedForceSection("hull");
      }
      if (
        fieldKey &&
        (fieldKey.startsWith("domain.") ||
          fieldKey.startsWith("mesh.") ||
          fieldKey.startsWith("stability.") ||
          fieldKey.startsWith("cad_"))
      ) {
        onDetailModeChange?.("all");
      }
      if (fieldKey) {
        setHighlightedCheckField(fieldKey);
        if (clearHighlightTimer !== null) window.clearTimeout(clearHighlightTimer);
        clearHighlightTimer = window.setTimeout(() => setHighlightedCheckField(null), 5000);
        const focusTargetEl = () => {
          const el = document.querySelector<HTMLElement>(`[data-check-field="${fieldKey}"]`);
          if (!el) return false;
          document.querySelectorAll(".ms-check-highlight").forEach((n) => n.classList.remove("ms-check-highlight"));
          el.classList.add("ms-check-highlight");
          el.scrollIntoView({ behavior: "smooth", block: "center" });
          const inp = el.querySelector<HTMLElement>("input, select, button");
          inp?.focus({ preventScroll: true });
          return true;
        };
        window.requestAnimationFrame(() => {
          if (!focusTargetEl()) {
            window.setTimeout(focusTargetEl, 120);
          }
        });
      }
    };
    window.addEventListener("studio-inspect-check", onInspectCheck);
    return () => {
      window.removeEventListener("studio-inspect-check", onInspectCheck);
      if (clearHighlightTimer !== null) window.clearTimeout(clearHighlightTimer);
    };
  }, [activeSubject, onSelectSubject, onDetailModeChange]);

  const pushAppendages = async (patch: Record<string, any>, statusLabel = "Updating empirical appendage budget…") => {
    setAppendagesOpStatus(statusLabel);
    try {
      if (onUpdateAppendages) return await Promise.resolve(onUpdateAppendages(patch));
      return await Promise.resolve(onUpdateHydro({ appendages: patch }));
    } finally {
      setAppendagesOpStatus(null);
    }
  };

  const safeUpdateDomain = async (patch: Record<string, any>, statusLabel = "Updating domain & mesh bounds…") => {
    setDomainOpStatus(statusLabel);
    try {
      return await Promise.resolve(onUpdateDomain(patch));
    } finally {
      setDomainOpStatus(null);
    }
  };

  const safeUpdateHydro = async (patch: Record<string, any>, statusLabel?: string) => {
    setHydroOpError(null);
    if (statusLabel) setHydroOpStatus(statusLabel);
    try {
      await onUpdateHydro(patch);
      setHydroOpStatus(null);
    } catch (err: any) {
      setHydroOpStatus(null);
      setHydroOpError(err?.message || String(err));
    }
  };

  const safeChangeScale = async (payload: { mode: "model" | "full_scale"; design_scale_ratio?: number; cad_drawn_at?: string }) => {
    if (!onChangeScaleRegime) return;
    setScaleError(null);
    setScaleUpdating(true);
    try {
      await onChangeScaleRegime(payload);
    } catch (err: any) {
      setScaleError(err?.message || String(err));
    } finally {
      setScaleUpdating(false);
    }
  };

  const isGuided = detailMode !== "all" && (uiTier === "guided" || detailMode === "essential");
  const autoDiag: AutoSetupDiagnosticPayload | null =
    state.auto_setup_diagnostic || prj.auto_setup_diagnostic || null;
  const isStepOrIges = /\.(step|stp|iges|igs|brep)$/i.test(String(prj.hull_path || prj.hull_name || ""));
  const activeUnitScale = Number(
    isStepOrIges ? hullCfg.cad_units_scale ?? autoDiag?.applied_units_scale ?? 1.0 : hullCfg.units_scale ?? autoDiag?.applied_units_scale ?? 1.0
  );
  const activeUnitObj =
    CAD_UNIT_OPTIONS.find((u) => Math.abs(activeUnitScale - u.f) <= u.f * 0.02) || CAD_UNIT_OPTIONS[0];

  const lwlVal = Number(autoDiag?.lwl_m ?? autoDiag?.L_m ?? hyd.summary?.["LWL [m]"] ?? 0);
  const bwlVal = Number(hyd.summary?.["BWL [m]"] ?? 0);
  const dispTVal = Number(hyd.summary?.["Displacement [t]"] ?? 0);

  const scaleAmbiguous = Boolean(
    autoDiag?.scale_ambiguous_model_vs_ship ??
      (prj.hull_loaded && lwlVal >= 0.5 && lwlVal <= 10.0 && state.commercial?.scale_regime?.cad_drawn_at === "auto")
  );
  const suggestedLambda = Number(
    autoDiag?.suggested_model_scale_lambda ?? autoDiag?.model_scale_lambda ?? sr?.design_scale_ratio ?? 25
  );

  const applyUnitScaleFactor = async (factor: number) => {
    setPrevUnitFactor(activeUnitScale);
    setUnitChangeStale(true);
    setUnitPreviewTarget(null);
    if (isStepOrIges) {
      await safeUpdateHydro({ cad_units_scale: factor }, "Reinterpreting CAD source units…");
    } else {
      await safeUpdateHydro({ units_scale: factor }, "Reinterpreting CAD source units…");
    }
  };

  const topologyText = String(
    autoDiag?.topology_label ||
      autoDiag?.topology ||
      (hyd.speed_ms <= 0.02 ? "bollard" : hyd.froude > 0.5 ? "planing" : "monohull")
  ).replace(/_/g, " ");
  const isMultiShaftDomain = ["twin", "triple", "quad"].includes(String(propCfg.arrangement || "single"));
  const appEnabledExplicit = appCfg.enabled !== undefined ? Boolean(appCfg.enabled) : isMultiShaftDomain;

  // Dynamic Wake Shadow (H8: NEVER hardcoded)
  const vStrutOn = appCfg.twin_v_struts !== undefined ? Boolean(appCfg.twin_v_struts) : Boolean(appCfg.shaft_brackets ?? isMultiShaftDomain);
  const shaftsOn = appCfg.shafts !== undefined ? Boolean(appCfg.shafts) : isMultiShaftDomain;
  const bilgeOn = appCfg.bilge_keels !== undefined ? Boolean(appCfg.bilge_keels) : true;
  const ruddersOn = appCfg.twin_rudders !== undefined ? Boolean(appCfg.twin_rudders) : isMultiShaftDomain;
  const skegOn = Boolean(appCfg.skeg);
  const finsOn = Boolean(appCfg.active_fin_stabilizer);
  const computedShadowParts: string[] = Array.isArray(appCfg.wake_shadow_components)
    ? appCfg.wake_shadow_components
    : appEnabledExplicit
    ? [
        ...(vStrutOn ? ["V-Strut"] : []),
        ...(shaftsOn ? ["Shaft"] : []),
        ...(appCfg.bossings ? ["Bossing"] : []),
        ...(skegOn ? ["Skeg"] : []),
      ]
    : [];
  const wakeShadowText = appCfg.wake_shadow_label
    ? String(appCfg.wake_shadow_label)
    : computedShadowParts.length > 0
    ? computedShadowParts.join(" + ")
    : "None";

  const rhoVal = Number(hyd.rho ?? waterCfg.density ?? 998.2);
  const muVal = Number(hyd.mu ?? waterCfg.viscosity ?? 0.001002);
  const nuVal = rhoVal > 0 ? muVal / rhoVal : 0;

  const lengthAxis = String(hullCfg.length_axis || "+x");
  const upAxis = String(hullCfg.up_axis || "+z");
  const collinearError = getCollinearWarning(lengthAxis, upAxis);

  const hullProv = resolveStageProvenance(state, "hull");
  const cfdProv = resolveStageProvenance(state, "cfd");
  const lastAssign: AutoAssignFacesSummary | null = bnds?.last_auto_assign || null;
  const bladeInputs = state.blade?.inputs || {};
  const bladeRudderMode = String(bladeInputs.rudder_mode || "none");
  const scaleInfo = resolveEffectiveScaleInfo(state);
  const activeScaleRatio = scaleInfo.activeScaleRatio;
  const isFullScaleMode = scaleInfo.isFullScaleShip;
  const hullPreflight = state.preflight?.hull;
  const checksAreStale = Boolean(checksRunHash && hullProv.hash && checksRunHash !== hullProv.hash);
  const checksHaveRun = Boolean(checksRunHash);

  const handleRunSetupChecksClick = async () => {
    setChecksRunning(true);
    try {
      await Promise.resolve(onEstimateChecks());
      const nextHash = hullProv.hash || "ran";
      (window as any).__adritiHullChecksRunHash = nextHash;
      setChecksRunHash(nextHash);
    } finally {
      setChecksRunning(false);
    }
  };

  const fieldError = (fieldKey: string) =>
    validationErrors.find((e) => e.field === fieldKey || e.field?.endsWith(`.${fieldKey}`))?.message || null;

  const jumpToStage = (stage: StudioId, subject?: InspectorSubjectId) => {
    if (onNavigateStage) onNavigateStage(stage, subject);
    else if (onNavigateStudio) onNavigateStudio(stage);
  };

  const handleTriggerPreMesh = () => {
    setMeshPreviewUpdating(true);
    window.dispatchEvent(new CustomEvent("adriti-focus-mesh-tab"));
    (onPreviewPreMesh || onToggleMeshPreview)?.();
    setTimeout(() => setMeshPreviewUpdating(false), 600);
  };

  const isScoped = activeSubject !== undefined && !showAllSections;
  const isEmptySelection = isScoped && activeSubject === null;
  const scopedSubject = isScoped && activeSubject && HULL_SUBJECTS.includes(activeSubject) ? activeSubject : null;

  // Empty Selection State
  if (isEmptySelection) {
    return (
      <div className="space-y-3 p-1" data-testid="hull-empty-selection">
        <div className="rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 text-center space-y-2.5">
          <div className="text-[12.5px] font-bold text-[var(--text-primary)]">
            No Hull &amp; Domain Subject Selected
          </div>
          <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
            Select an item in the left Project Browser (Hull surface, Waterplane, Appendages, Propeller, Flow domain, Refinements, or Flow direction) to inspect and edit its controls.
          </p>
          <div className="flex flex-wrap justify-center gap-1.5 pt-1">
            {HULL_SUBJECTS.map((sub) => (
              <button
                key={sub}
                type="button"
                onClick={() => onSelectSubject?.(sub)}
                className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
              >
                {HULL_SUBJECT_META[sub]?.title.split(" &")[0]}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setShowAllSections(true)}
            className="text-[11px] font-semibold text-sky-600 dark:text-sky-400 hover:underline pt-1"
          >
            Show all Hull &amp; Domain sections
          </button>
        </div>
      </div>
    );
  }

  // Reusable Subject Blocks for strict sequential rendering
  const renderScaleAndOriginCard = () => (
    <div
      data-help-id="s1_scale_regime"
      data-help-label="Scale Ratio & CAD Origin"
      onPointerDown={(e) => syncHelpEvent(e, "s1_scale_regime", "Scale Ratio & CAD Origin")}
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
          Scale Ratio &amp; CAD Origin
        </span>
        <div className="flex items-center gap-1">
          {scaleUpdating && (
            <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold flex items-center gap-1">
              <RefreshCw className="w-2.5 h-2.5 animate-spin" /> Updating scale/origin…
            </span>
          )}
          <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold uppercase">
            {topologyText}
          </span>
        </div>
      </div>

      {sr && (
        <div className="space-y-1.5">
          <div className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-1 text-[10px]">
            <span className="text-[var(--text-muted)]">Target Solve Scale:</span>
            <strong className="font-mono tabular-nums text-[var(--text-primary)]">
              {sr.cad_drawn_at === "auto"
                ? `Auto → ${sr.cad_origin === "model" ? `Model 1:${sr.design_scale_ratio}` : "Scale 1:1 (Full Ship)"}`
                : sr.mode === "full_scale"
                ? "Scale 1:1 (Full Ship)"
                : `Model Scale (1:${sr.design_scale_ratio})`}
            </strong>
          </div>
          <div className="px-2 py-1 rounded bg-[var(--bg-card)]/70 border border-[var(--border-subtle)]/70 flex flex-wrap items-center justify-between gap-1 text-[10px]">
            <span className="text-[var(--text-muted)]">CAD Geometry Origin:</span>
            <span className="font-mono tabular-nums text-[var(--text-secondary)] font-semibold">
              {sr.cad_drawn_at === "auto"
                ? `CAD Auto (${sr.cad_origin === "model" ? `Model 1:${sr.design_scale_ratio}` : "Full Ship 1:1"})`
                : sr.cad_drawn_at === "model"
                ? `Model CAD (1:${sr.design_scale_ratio})`
                : "Full-Ship CAD (1:1)"}
            </span>
          </div>
          <div className="text-[10px] text-[var(--text-muted)] leading-snug">
            {sr.mode === "full_scale"
              ? `1:1 Full-Scale Solve active — CAD geometry is unscaled; λ = ${Number(sr.design_scale_ratio).toFixed(3).replace(/\.?0+$/, "")} is retained only as model/extrapolation reference.`
              : `Model-Scale Solve active (1:${sr.design_scale_ratio}) — solver runs at model scale and Froude-extrapolates to full ship.`}
          </div>

          {onChangeScaleRegime && (
            <>
              <div className="grid grid-cols-3 gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[10px] font-bold">
                <button
                  type="button"
                  disabled={scaleUpdating}
                  onClick={() =>
                    safeChangeScale({
                      mode: sr.cad_origin === "model" ? "model" : "full_scale",
                      design_scale_ratio: sr.design_scale_ratio,
                      cad_drawn_at: "auto",
                    })
                  }
                  className={`py-1 px-1.5 rounded transition-colors ${
                    sr.cad_drawn_at === "auto"
                      ? "bg-sky-600 text-white shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Auto
                </button>
                <button
                  type="button"
                  disabled={scaleUpdating}
                  onClick={() =>
                    safeChangeScale({
                      mode: "model",
                      design_scale_ratio: sr.design_scale_ratio > 1 ? sr.design_scale_ratio : 25,
                      cad_drawn_at: "model",
                    })
                  }
                  className={`py-1 px-1.5 rounded transition-colors ${
                    sr.cad_drawn_at !== "auto" && sr.mode !== "full_scale"
                      ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Model 1:{sr.design_scale_ratio}
                </button>
                <button
                  type="button"
                  disabled={scaleUpdating}
                  onClick={() =>
                    safeChangeScale({
                      mode: "full_scale",
                      design_scale_ratio: sr.design_scale_ratio,
                      cad_drawn_at: "ship",
                    })
                  }
                  className={`py-1 px-1.5 rounded transition-colors ${
                    sr.cad_drawn_at !== "auto" && sr.mode === "full_scale"
                      ? "bg-emerald-600 text-white shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Full Ship 1:1
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <MicroNumberInput
                  label="Scale Ratio λ (Ship/Model)"
                  value={ratioDraft}
                  appliedValue={Number(sr.design_scale_ratio)}
                  pending={Math.abs(ratioDraft - Number(sr.design_scale_ratio)) > 1e-6}
                  step={1}
                  min={1}
                  max={200}
                  onPendingChange={(v) => {
                    if (v !== null) setRatioDraft(v);
                  }}
                  onChange={(v) => {
                    setRatioDraft(v);
                    safeChangeScale({ mode: sr.mode, design_scale_ratio: v });
                  }}
                />
                <MicroSelect
                  label="CAD Drawn At (Geometry Scale)"
                  value={String(sr.cad_drawn_at || "auto")}
                  options={[
                    {
                      value: "auto",
                      label: `CAD Auto (${sr.cad_origin === "model" ? `Model 1:${sr.design_scale_ratio}` : "Ship 1:1"})`,
                    },
                    { value: "model", label: `Model-Scale CAD (1:${sr.design_scale_ratio})` },
                    { value: "ship", label: "Scale 1:1 (Full Ship)" },
                  ]}
                  onChange={(v) => safeChangeScale({ mode: sr.mode, cad_drawn_at: v })}
                />
              </div>
              {Math.abs(ratioDraft - Number(sr.design_scale_ratio)) > 1e-6 && (
                <div className="text-[10px] font-mono text-amber-700 dark:text-amber-300">
                  Edited ratio: {ratioDraft} · Applied: {sr.design_scale_ratio}
                </div>
              )}
            </>
          )}

          {/* Scale Comparison Summary (shown only when model/ship scale differs, avoiding repeating bottom Properties strip) */}
          {(sr.mode !== "full_scale" || Number(sr.design_scale_ratio) > 1.001) && (
            <div className="grid grid-cols-2 gap-1.5 pt-1 border-t border-[var(--border-subtle)]/50 text-[10px] font-mono tabular-nums">
              <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                <div className="font-sans text-[var(--text-muted)]">Solve Frame ({sr.mode === "full_scale" ? "1:1" : `1:${sr.design_scale_ratio}`})</div>
                <div className="font-bold text-[var(--text-primary)]">
                  L {lwlVal.toFixed(3)} m · T {hyd.draft.toFixed(3)} m
                </div>
                <div className="text-[var(--text-secondary)]">Δ {formatAdaptiveDisp(dispTVal)}</div>
              </div>
              <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
                <div className="font-sans text-[var(--text-muted)]">Full-Scale Ship Ref</div>
                <div className="font-bold text-[var(--text-primary)]">
                  L {Number(sr.ship?.L_m ?? lwlVal).toFixed(2)} m · T {Number(sr.ship?.T_m ?? hyd.draft).toFixed(2)} m
                </div>
                <div className="text-[var(--text-secondary)]">Δ {formatAdaptiveDisp(Number(sr.ship?.disp_t ?? dispTVal))}</div>
              </div>
            </div>
          )}
        </div>
      )}

      {scaleError && (
        <div className="p-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-600 dark:text-rose-400">
          Scale commit error: {scaleError}
        </div>
      )}

      {scaleAmbiguous && onChangeScaleRegime && (
        <div className="p-2 rounded border border-amber-500/45 bg-amber-500/12 space-y-1.5">
          <div className="text-[10.5px] font-semibold text-amber-800 dark:text-amber-300">
            Hull length is {lwlVal.toFixed(2)} m — confirm scale:
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => safeChangeScale({ mode: "full_scale", cad_drawn_at: "ship" })}
              className="py-1 px-2 rounded font-bold text-[10px] border bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)]"
            >
              1:1 Small Craft
            </button>
            <button
              type="button"
              onClick={() =>
                safeChangeScale({
                  mode: "model",
                  design_scale_ratio: suggestedLambda > 1 ? suggestedLambda : 25,
                  cad_drawn_at: "model",
                })
              }
              className="py-1 px-2 rounded font-bold text-[10px] border bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border-[var(--border-subtle)]"
            >
              1:{suggestedLambda > 1 ? suggestedLambda : 25} Model
            </button>
          </div>
        </div>
      )}
    </div>
  );

  const renderCadUnitsReinterpretationCard = () =>
    prj.hull_loaded ? (
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            Source CAD Units (Rescales Geometry)
          </span>
          <span className="px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
            Active: {activeUnitObj.id}
          </span>
        </div>
        <div className="text-[10.5px] text-[var(--text-secondary)] leading-snug">
          <strong>Source-unit reinterpretation (rescales geometry):</strong> tells the CAD loader what unit the raw file coordinates represent (not a display-only unit). Changing this invalidates Hydrostatics, Checks, Mesh &amp; Resistance until re-evaluated.
        </div>

        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="inline-flex items-center rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-0.5 text-[10px] font-mono font-bold">
            {CAD_UNIT_OPTIONS.map((u) => {
              const active = Math.abs(activeUnitScale - u.f) <= u.f * 0.02;
              return (
                <button
                  key={u.id}
                  type="button"
                  title={`Reinterpret raw CAD coordinates as ${u.label} (×${u.f})`}
                  onClick={() => {
                    if (active) {
                      setUnitPreviewTarget(null);
                      return;
                    }
                    setUnitPreviewTarget(u);
                  }}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    active
                      ? "bg-adriti-navy text-white dark:bg-sky-600"
                      : unitPreviewTarget?.id === u.id
                      ? "bg-amber-500 text-slate-950"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {u.id}
                </button>
              );
            })}
          </div>
          {(prevUnitFactor !== null || canUndo) && (
            <button
              type="button"
              onClick={() => {
                if (prevUnitFactor !== null) {
                  const target = prevUnitFactor;
                  setPrevUnitFactor(null);
                  setUnitChangeStale(false);
                  applyUnitScaleFactor(target);
                } else {
                  onUndo?.();
                }
              }}
              className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" /> Undo CAD Unit
            </button>
          )}
        </div>

        {unitPreviewTarget && (() => {
          const factorRatio = unitPreviewTarget.f / Math.max(activeUnitScale, 1e-9);
          const nextL = lwlVal * factorRatio;
          const nextB = bwlVal * factorRatio;
          const nextT = hyd.draft * factorRatio;
          return (
            <div
              data-testid="cad-unit-preview-box"
              className="rounded-md border border-amber-500/45 bg-amber-500/12 p-2 space-y-1.5 text-[10.5px]"
            >
              <div className="font-bold text-amber-800 dark:text-amber-300 flex items-center gap-1">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>
                  Preview: {activeUnitObj.id} → {unitPreviewTarget.id} (×{factorRatio.toPrecision(4)})
                </span>
              </div>
              <div className="font-mono text-[10px] text-[var(--text-secondary)] space-y-0.5">
                <div>
                  LWL: {lwlVal.toFixed(3)} m → <strong className="text-[var(--text-primary)]">{nextL.toFixed(4)} m</strong>
                </div>
                <div>
                  BWL: {bwlVal.toFixed(3)} m → <strong className="text-[var(--text-primary)]">{nextB.toFixed(4)} m</strong> · Draft T:{" "}
                  {hyd.draft.toFixed(3)} m → <strong className="text-[var(--text-primary)]">{nextT.toFixed(4)} m</strong>
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => applyUnitScaleFactor(unitPreviewTarget.f)}
                  className="flex-1 py-1 px-2 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10.5px]"
                >
                  Apply Unit Reinterpretation
                </button>
                <button
                  type="button"
                  onClick={() => setUnitPreviewTarget(null)}
                  className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] text-[10.5px]"
                >
                  Cancel
                </button>
              </div>
            </div>
          );
        })()}

        {unitChangeStale && (
          <div className="px-2 py-1 rounded border border-amber-500/35 bg-amber-500/10 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
            STALE downstream: Hydrostatics, Checks, Mesh &amp; Resistance must be re-checked after source-unit changes.
          </div>
        )}
      </div>
    ) : null;

  const renderBrepFacesSection = () => {
    const totalBrepFaces = prj.n_faces || bnds?.hull_faces?.length || 0;
    const assignedFaces = (bnds?.hull_faces || []).filter((hf) => hf.role || hf.group).length;
    const unassignedFaces = Math.max(0, totalBrepFaces - assignedFaces);
    const specialTaggedFaces = (bnds?.hull_faces || []).filter((hf) => hf.group && hf.group !== "ship").length;
    return (
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            B-Rep Boundary Faces ({totalBrepFaces})
          </span>
          <span
            className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold ${
              totalBrepFaces > 0 && unassignedFaces === 0
                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                : totalBrepFaces > 0
                ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                : "bg-slate-500/15 text-[var(--text-muted)]"
            }`}
          >
            {totalBrepFaces === 0
              ? "No B-Rep Faces"
              : unassignedFaces === 0
              ? `${assignedFaces}/${totalBrepFaces} assigned · ${specialTaggedFaces} specialized`
              : `${unassignedFaces} unassigned`}
          </span>
        </div>

      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          disabled={autoFacesBusy || !prj.hull_loaded}
          onClick={async () => {
            setAutoFacesBusy(true);
            setFaceFeedback(null);
            try {
              const res = await onAutoFaces();
              const summary: AutoAssignFacesSummary | undefined = res?.summary || res?.boundaries?.last_auto_assign;
              setFaceFeedback({
                tone: "ok",
                text: summary?.note || "Auto-assigned B-Rep face roles. Review counts & delta below.",
              });
            } catch (err: any) {
              setFaceFeedback({ tone: "err", text: err?.message || "Auto-assign B-Rep faces failed." });
            } finally {
              setAutoFacesBusy(false);
            }
          }}
          className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-45 text-[10.5px] font-semibold flex items-center justify-center gap-1"
        >
          <Sparkles className="w-3 h-3 text-amber-500" />
          <span>{autoFacesBusy ? "Assigning…" : "Auto-Assign B-Rep"}</span>
        </button>

        <button
          type="button"
          disabled={!prj.hull_loaded}
          onClick={() => {
            window.dispatchEvent(new CustomEvent("studio-view", { detail: "pick-faces" }));
            setFaceFeedback({
              tone: "ok",
              text: "Use Pick Faces in the 3D viewport toolbar or edit individual face roles in the table below.",
            });
          }}
          className="py-1.5 px-2 rounded border border-sky-500/35 bg-sky-500/10 hover:bg-sky-500/20 disabled:opacity-45 text-sky-800 dark:text-sky-300 text-[10.5px] font-semibold flex items-center justify-center gap-1"
        >
          <Eye className="w-3 h-3" /> Pick Faces in 3D
        </button>
      </div>

      {faceFeedback && (
        <div
          role={faceFeedback.tone === "err" ? "alert" : "status"}
          className={`px-2 py-1 rounded border text-[10px] ${
            faceFeedback.tone === "err"
              ? "border-rose-500/40 bg-rose-500/10 text-rose-600 dark:text-rose-400"
              : "border-emerald-500/35 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
          }`}
        >
          {faceFeedback.text}
        </div>
      )}

      {lastAssign && (
        <div
          data-testid="brep-auto-assign-summary"
          className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1.5 text-[10px]"
        >
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="font-semibold text-[var(--text-primary)]">
              Faces: {lastAssign.assigned_faces}/{lastAssign.total_faces} tagged · Delta: {lastAssign.changed_count} changed
            </span>
            {lastAssign.previous_hull_groups && Object.keys(lastAssign.previous_hull_groups).length > 0 && (
              <button
                type="button"
                onClick={async () => {
                  await onUpdateBoundaries({ action: "restore_groups" });
                  setFaceFeedback({ tone: "ok", text: "Restored previous B-Rep face groups." });
                }}
                className="px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold flex items-center gap-1"
              >
                <RotateCcw className="w-2.5 h-2.5" /> Undo
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-1 font-mono">
            {Object.entries(lastAssign.group_counts || {}).map(([grp, cnt]) => (
              <span
                key={grp}
                className="px-1.5 py-0.5 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[9.5px]"
              >
                {grp}: <strong>{cnt}</strong>
              </span>
            ))}
          </div>
          {lastAssign.changed_faces && lastAssign.changed_faces.length > 0 && (
            <div className="text-[9.5px] font-mono text-[var(--text-secondary)] max-h-20 overflow-y-auto space-y-0.5">
              {lastAssign.changed_faces.slice(0, 10).map((cf) => (
                <div key={cf.face_index}>
                  face_{cf.face_index}: {cf.old_group} → <strong>{cf.new_group}</strong> ({cf.confidence || "med"})
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {!isGuided && bnds?.hull_faces && bnds.hull_faces.length > 0 && (
        <div className="overflow-x-auto max-h-44 overflow-y-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]">
          <table className="w-full text-[10.5px] font-mono">
            <thead className="bg-[var(--bg-panel)] text-[var(--text-muted)] border-b border-[var(--border-subtle)] sticky top-0">
              <tr>
                <th className="px-2 py-1 text-left font-sans">Face</th>
                <th className="px-1.5 py-1 text-right font-sans">Area</th>
                <th className="px-2 py-1 text-right font-sans">Role Group</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]/50">
              {bnds.hull_faces.map((hf) => (
                <tr
                  key={hf.index}
                  tabIndex={0}
                  role="button"
                  aria-label={`Highlight face ${hf.index} in the 3D view`}
                  onClick={() => window.dispatchEvent(new CustomEvent("studio-select-brep-face", { detail: hf.index }))}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      window.dispatchEvent(new CustomEvent("studio-select-brep-face", { detail: hf.index }));
                    }
                  }}
                  className="cursor-pointer hover:bg-sky-500/15 focus:bg-sky-500/15 focus:outline-none"
                >
                  <td className="px-2 py-1 truncate max-w-[110px]" title={hf.name}>
                    {hf.name}
                  </td>
                  <td className="px-1.5 py-1 text-right">{Number(hf.area_m2).toFixed(3)} m²</td>
                  <td className="px-2 py-1 text-right">
                    <select
                      aria-label={`Face group for ${hf.name}`}
                      value={hf.group}
                      onChange={(e) => onUpdateBoundaries({ action: "set_face_group", face_index: hf.index, group: e.target.value })}
                      className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[10.5px]"
                    >
                      {["ship", "transom", "deck", "bulb", "skeg", "appendage"].map((g) => (
                        <option key={g} value={g}>
                          {g}
                        </option>
                      ))}
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {isGuided && (bnds?.hull_faces?.length || 0) > 0 && (
        <div className="px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] ms-ref-stack text-[10px] text-[var(--text-muted)]">
          <span>
            B-Rep face-role editing table is in <strong>Advanced</strong> mode.
          </span>
          {onDetailModeChange && (
            <div className="ms-ref-stack-actions">
              <button
                type="button"
                onClick={() => onDetailModeChange("all")}
                className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
              >
                Switch to Advanced →
              </button>
            </div>
          )}
        </div>
      )}
    </div>
    );
  };

  const renderSimulationModeCard = () => {
    const sym = String(domCfg.symmetry || "half");
    return (
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            Simulation Body
          </span>
          <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
            {sym === "full" ? "Full simulation" : "Half-body simulation"}
          </span>
        </div>
        <MicroSelect
          label="Simulation Type"
          value={sym}
          options={[
            { value: "half", label: "Half-body simulation" },
            { value: "full", label: "Full simulation" },
          ]}
          onChange={(v) => safeUpdateDomain({ symmetry: v }, `Updating simulation type to ${v}…`)}
        />
        <div className="text-[10px] text-[var(--text-muted)] leading-snug">
          Half-body uses the centre-plane symmetry. Full simulation models both sides of the hull.
        </div>
      </div>
    );
  };

  const renderWaterplaneControls = () => (
    <div className="space-y-2.5">
      {/* Floating Position Mode */}
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            Floating Position Mode
          </span>
          <span className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
            Active: {wlMode}
          </span>
        </div>

        {!isGuided && (
          <MicroSelect
            label="Floating Position Input Mode"
            value={wlMode}
            options={[
              { value: "draft", label: "Draft from Keel + Static Trim" },
              { value: "ap_fp", label: "Draught Marks at AP & FP (T_AP, T_FP)" },
              { value: "displacement", label: "Target Displacement Δ [tonnes]" },
              { value: "z_wl", label: "Direct Waterline Coordinate z_wl" },
            ]}
            onChange={(v) => safeUpdateHydro({ waterline_mode: v }, `Switching floating mode to ${v}…`)}
          />
        )}

        <div
          data-check-field="waterline.draft"
          className={`space-y-2 ${highlightedCheckField === "waterline.draft" ? "ms-check-highlight" : ""}`}
        >
          <MicroSlider
            label="Input: Design Draft T (3-dec slider)"
            value={hyd.draft}
            min={minDraft}
            max={maxDraft}
            step={(maxDraft - minDraft) / 400}
            unit="m"
            decimals={3}
            onLiveScrub={onLiveDraftScrub}
            onCommit={(v) => safeUpdateHydro({ draft: v }, "Updating draft…")}
          />
          {!isGuided && wlMode === "draft" && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 items-start">
              <MicroNumberInput
                fieldId="waterline.draft.exact"
                label="Exact Design Draft T [m]"
                value={Number(Number(hyd.draft).toFixed(5))}
                step={0.001}
                min={minDraft}
                max={maxDraft}
                unit="m"
                highlightWarning={highlightedCheckField === "waterline.draft.exact"}
                boundsHint={`Slider shows ${hyd.draft.toFixed(3)} m · Exact: ${hyd.draft.toFixed(5)} m`}
                onChange={(v) => safeUpdateHydro({ draft: v }, "Updating exact draft…")}
              />
              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1.5 font-mono tabular-nums text-[10px] space-y-0.5">
                <div className="font-sans text-[var(--text-muted)]">Draft Precision</div>
                <div className="font-bold text-[var(--text-primary)]">
                  Exact: {hyd.draft.toFixed(5)} m
                </div>
                <div className="text-[var(--text-secondary)]">
                  3-dec summary: {hyd.draft.toFixed(3)} m
                </div>
              </div>
            </div>
          )}
        </div>

        {!isGuided && wlMode === "ap_fp" && (
          <div className="rounded border border-sky-500/30 bg-sky-500/8 p-2 space-y-1.5">
            <div className="text-[10px] font-semibold text-sky-800 dark:text-sky-300">
              Chosen Inputs: AP / FP Draught Marks
            </div>
            <div className="grid grid-cols-2 gap-2">
              <MicroNumberInput
                label="Draught AP [m]"
                value={Number((hyd.draft_ap ?? hyd.draft).toFixed(4))}
                step={0.01}
                min={0.001}
                onChange={(v) => safeUpdateHydro({ draft_ap: v, draft_fp: hyd.draft_fp ?? hyd.draft })}
              />
              <MicroNumberInput
                label="Draught FP [m]"
                value={Number((hyd.draft_fp ?? hyd.draft).toFixed(4))}
                step={0.01}
                min={0.001}
                onChange={(v) => safeUpdateHydro({ draft_ap: hyd.draft_ap ?? hyd.draft, draft_fp: v })}
              />
            </div>
            <div className="font-mono tabular-nums text-[10px] text-[var(--text-secondary)]">
              Calculated: T_mid = {hyd.draft.toFixed(4)} m · Trim = {hyd.trim_deg.toFixed(2)}° · Δ = {formatAdaptiveDisp(dispTVal)}
            </div>
          </div>
        )}

        {!isGuided && wlMode === "displacement" && (
          <div className="rounded border border-sky-500/30 bg-sky-500/8 p-2 space-y-1.5">
            <div className="text-[10px] font-semibold text-sky-800 dark:text-sky-300">
              Chosen Input: Target Displacement Δ (at ρ = {rhoVal.toFixed(1)} kg/m³)
            </div>
            <MicroNumberInput
              fieldId="waterline.displacement_t"
              label="Target Displacement Δ [t]"
              value={Number(dispTVal.toFixed(4))}
              step={dispTVal < 1 ? 0.01 : 0.1}
              min={0.0001}
              unit="t"
              error={fieldError("displacement_t")}
              highlightWarning={highlightedCheckField === "waterline.displacement_t"}
              onChange={(v) => safeUpdateHydro({ displacement_t: v }, "Solving draft for target Δ…")}
            />
            <div className="font-mono tabular-nums text-[10px] text-[var(--text-secondary)]">
              Calculated: {formatAdaptiveDisp(dispTVal)} · ∇ = {Number(hyd.summary["Volume [m³]"] || 0).toFixed(4)} m³ → T = {hyd.draft.toFixed(4)} m
            </div>
          </div>
        )}

        {!isGuided && wlMode === "z_wl" && (
          <div className="rounded border border-sky-500/30 bg-sky-500/8 p-2 space-y-1.5">
            <div className="text-[10px] font-semibold text-sky-800 dark:text-sky-300">
              Chosen Input: CAD Waterline z_wl (Keel z = {hyd.keel_z.toFixed(4)} m)
            </div>
            <MicroNumberInput
              fieldId="waterline.z_wl"
              label="Waterline z_wl [m]"
              value={Number(hyd.z_wl.toFixed(4))}
              step={0.01}
              highlightWarning={highlightedCheckField === "waterline.z_wl"}
              onChange={(v) => safeUpdateHydro({ waterline_z: v }, "Updating z_wl…")}
            />
            <div className="font-mono tabular-nums text-[10px] text-[var(--text-secondary)]">
              Calculated: T = {hyd.draft.toFixed(4)} m · Δ = {formatAdaptiveDisp(dispTVal)}
            </div>
          </div>
        )}

        {!isGuided && wlMode === "draft" && (
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput
              label="Target Displacement Δ (Solve T)"
              value={Number(dispTVal.toFixed(4))}
              step={dispTVal < 1 ? 0.01 : 0.1}
              min={0.0001}
              unit="t"
              onChange={(v) => safeUpdateHydro({ displacement_t: v })}
            />
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 flex flex-col justify-center font-mono tabular-nums text-[10px]">
              <span className="font-sans text-[var(--text-muted)]">Calculated Hydrostatic Δ</span>
              <strong className="text-[var(--text-primary)]">{formatAdaptiveDisp(dispTVal)}</strong>
            </div>
          </div>
        )}

        {hydroOpStatus && (
          <div className="text-[10px] font-mono text-sky-700 dark:text-sky-300">{hydroOpStatus}</div>
        )}
        {hydroOpError && (
          <div role="alert" className="p-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-600 dark:text-rose-400">
            {hydroOpError}
          </div>
        )}
      </div>

      {/* Static Trim & Heel (Authoritative owner of heel_deg) */}
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
        <div className="flex items-center justify-between">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            Static Trim &amp; Heel
          </span>
          <span className="px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
            Constant-Δ Trim
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MicroNumberInput
            fieldId="waterline.trim_deg"
            label="Static Trim (+Bow Down)"
            value={hyd.trim_deg}
            step={0.1}
            min={-15}
            max={15}
            unit="°"
            onChange={(v) => safeUpdateHydro({ trim_deg: v })}
          />
          {!isGuided && (
            <MicroNumberInput
              fieldId="waterline.heel_deg"
              label="Static Heel (+Stbd)"
              value={hyd.heel_deg}
              step={0.5}
              min={-30}
              max={30}
              unit="°"
              onChange={(v) => safeUpdateHydro({ heel_deg: v })}
            />
          )}
        </div>
        <div className="px-2 py-1 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] text-[var(--text-secondary)] leading-snug">
          <strong>Conventions:</strong> +Trim = bow down · +Heel = stbd down (forces Full domain) · Constant{" "}
          <span className="font-mono tabular-nums">Δ = {formatAdaptiveDisp(dispTVal)}</span> held while trim shifts Draft{" "}
          <span className="font-mono">T</span>.
        </div>
      </div>

      {/* Water Standard (ITTC) — collapsible in Quick for task-focused disclosure without deleting inputs */}
      {!isGuided && (
      <details
        open={waterType === "own"}
        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 text-[11px] shadow-xs"
      >
        <summary className="cursor-pointer list-none flex flex-wrap items-center justify-between gap-1 select-none">
          <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
            ITTC Water Standard &amp; Properties
          </span>
          <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
            {waterType === "own" ? "Custom Snapshot" : waterType === "sea" ? "ITTC 1978 Seawater" : "ITTC Fresh Water"} · ρ={rhoVal.toFixed(1)} ▾
          </span>
        </summary>
        <div className="space-y-2 pt-2 mt-2 border-t border-[var(--border-subtle)]/50">

        <div className="grid grid-cols-2 gap-2">
          <MicroSelect
            label="Water Standard"
            value={waterType}
            options={[
              { value: "sea", label: "ITTC Seawater (35 g/kg)" },
              { value: "fresh", label: "ITTC Fresh Water" },
              { value: "own", label: "Custom ρ / μ" },
            ]}
            onChange={(v) => {
              if (v === "own") {
                setWaterSnapshotNote(
                  `Carried snapshot from previous water preset: ρ = ${rhoVal.toFixed(4)} kg/m³, μ = ${muVal.toFixed(6)} Pa·s`
                );
              } else {
                setWaterSnapshotNote(null);
              }
              safeUpdateHydro({ water: { type: v, temperature_c: waterCfg.temperature_c ?? 15.0 } });
            }}
          />
          {waterType !== "own" ? (
            <MicroNumberInput
              label="Water Temp [°C]"
              value={Number(waterCfg.temperature_c ?? 15.0)}
              step={0.5}
              min={0.1}
              max={50}
              boundsHint="0.1–50 °C (ITTC formula)"
              onChange={(v) => safeUpdateHydro({ water: { temperature_c: v } })}
            />
          ) : (
            <MicroNumberInput
              label="Density ρ [kg/m³]"
              value={rhoVal}
              step={0.5}
              min={500}
              max={2000}
              boundsHint="500–2000 kg/m³"
              onChange={(v) => safeUpdateHydro({ water: { density: v } })}
            />
          )}
        </div>

        {waterType === "own" && (
          <>
            <MicroNumberInput
              label="Dynamic Viscosity μ [Pa·s]"
              value={muVal}
              step={0.00001}
              min={0.00001}
              max={0.1}
              boundsHint="1e-5–0.1 Pa·s · Temp ignored in Custom mode"
              onChange={(v) => safeUpdateHydro({ water: { viscosity: v } })}
            />
            <div className="px-2 py-1 rounded bg-amber-500/10 border border-amber-500/30 text-[10px] text-amber-800 dark:text-amber-300">
              {waterSnapshotNote || "Custom values act as an editable snapshot (ITTC temperature curve does not apply)."}
            </div>
          </>
        )}

        <div className="grid grid-cols-3 gap-1.5 font-mono tabular-nums text-[10px] pt-0.5">
          <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
            <div className="font-sans text-[var(--text-muted)]">Derived Density ρ</div>
            <strong>{rhoVal.toFixed(2)} kg/m³</strong>
          </div>
          <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
            <div className="font-sans text-[var(--text-muted)]">Dyn. Visc. μ</div>
            <strong>{muVal.toExponential(3)} Pa·s</strong>
          </div>
          <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
            <div className="font-sans text-[var(--text-muted)]">Kin. Visc. ν</div>
            <strong>{nuVal.toExponential(3)} m²/s</strong>
          </div>
        </div>
        </div>
      </details>
      )}

      {/* Loading & Stability */}
      {isGuided && (
        <div className="px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] ms-ref-stack text-[10px] text-[var(--text-muted)]">
          <span>
            Quick keeps primary draft, trim &amp; Loading Condition visible; <strong>Advanced</strong> expands water properties &amp; full Hull diagnostics.
          </span>
          {onDetailModeChange && (
            <div className="ms-ref-stack-actions">
              <button
                type="button"
                onClick={() => onDetailModeChange("all")}
                className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
              >
                Switch to Advanced →
              </button>
            </div>
          )}
        </div>
      )}
      {!isGuided && (
        <LoadingConditionEditor
          value={stabCfg}
          displacement={hyd.curves?.displacement_t ?? dispTVal}
          trimDeg={hyd.trim_deg}
          gmM={hyd.curves?.gm_m}
          onApply={(patch) => safeUpdateHydro(patch)}
          onUndo={onUndo}
          canUndo={canUndo}
        />
      )}
    </div>
  );

  const renderAppendagesContent = () => {
    const perComp: Array<Record<string, any>> = Array.isArray(appCfg.per_component)
      ? appCfg.per_component
      : [
          { id: "twin_v_struts", label: "Twin V-Strut Brackets", enabled: appEnabledExplicit && vStrutOn, S_ship_m2: 0, one_plus_k2: 3.0, R_ship_kN: 0, roll_damping_pct: 0 },
          { id: "shafts", label: "Exposed Propeller Shafts", enabled: appEnabledExplicit && shaftsOn, S_ship_m2: 0, one_plus_k2: 2.0, R_ship_kN: 0, roll_damping_pct: 0 },
          { id: "bilge_keels", label: "Bilge Keels (Port & Stbd)", enabled: appEnabledExplicit && bilgeOn, S_ship_m2: 0, one_plus_k2: 1.4, R_ship_kN: 0, roll_damping_pct: appEnabledExplicit && bilgeOn ? 38 : 0 },
          { id: "twin_rudders", label: "Twin Spade / Twisted Rudders", enabled: appEnabledExplicit && ruddersOn, S_ship_m2: 0, one_plus_k2: 2.8, R_ship_kN: 0, roll_damping_pct: 0 },
          { id: "skeg", label: "Centerline Skeg", enabled: appEnabledExplicit && skegOn, S_ship_m2: 0, one_plus_k2: 1.75, R_ship_kN: 0, roll_damping_pct: 0 },
          { id: "active_fin_stabilizer", label: "Active Fin Stabilizers", enabled: appEnabledExplicit && finsOn, S_ship_m2: 0, one_plus_k2: 1.9, R_ship_kN: 0, roll_damping_pct: appEnabledExplicit && finsOn ? 40 : 0 },
        ];

    return (
      <div className="space-y-2.5">
        <div className="rounded-md border border-sky-500/35 bg-sky-500/10 p-2 space-y-1 text-[10px]">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="font-bold text-sky-800 dark:text-sky-300">
              1 · Empirical Drag &amp; Roll-Damping Budget (ITTC 1+k₂ · NOT resolved 3D CFD)
            </span>
            <span
              className={`px-1.5 py-0.2 rounded font-mono font-bold ${
                appendagesOpStatus
                  ? "bg-sky-500/20 text-sky-800 dark:text-sky-300"
                  : cfdProv.stale
                  ? "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                  : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
              }`}
            >
              {appendagesOpStatus ? "Updating…" : cfdProv.stale ? "CFD / Self-Prop STALE" : "Empirical Current"}
            </span>
          </div>
          <div className="text-[var(--text-secondary)] leading-snug">
            Updates scalar <strong>ITTC 7.5-02-03-01.4</strong> drag (<span className="font-mono">R_app</span>), wake shadow &amp; <span className="font-mono">B_44</span> roll-damping budgets only (no 3D CAD mesh added).
          </div>
          <details className="text-[var(--text-muted)]">
            <summary className="cursor-pointer font-semibold text-sky-700 dark:text-sky-300 select-none">
              About empirical budget vs. 3D stern CAD
            </summary>
            <div className="pt-1 leading-snug">
              These switches do <strong>not</strong> add 3D geometry to the CFD mesh or viewport. Physical 3D stern rudder, shaft, and stator CAD is authored separately below in <strong>3 · Propulsor → Setup</strong>.
            </div>
          </details>
          {appendagesOpStatus && (
            <div role="status" className="font-mono text-sky-700 dark:text-sky-300 flex items-center gap-1 pt-0.5">
              <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
              <span>{appendagesOpStatus}</span>
            </div>
          )}
        </div>

        <MicroToggle
          label="Enable Hull Appendage Suite"
          sub="ITTC 7.5-02-03-01.4 empirical drag (R_app), wake shadow & B_44"
          checked={appEnabledExplicit}
          onChange={(on) => pushAppendages({ enabled: on })}
        />

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            aria-pressed={!appEnabledExplicit}
            onClick={() => pushAppendages({ enabled: false }, "Bare Hull selected — empirical appendages disabled…")}
            className={`py-1.5 px-2 rounded-md border text-[10.5px] font-semibold ${
              !appEnabledExplicit
                ? "border-emerald-500/45 bg-emerald-500/15 text-emerald-800 dark:text-emerald-300"
                : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            }`}
          >
            {!appEnabledExplicit ? "✓ Bare Hull Active" : "Use Bare Hull"}
          </button>
          <button
            type="button"
            aria-pressed={appEnabledExplicit}
            onClick={() => pushAppendages({ enabled: true }, "Appending empirical drag & damping budget…")}
            className={`py-1.5 px-2 rounded-md border text-[10.5px] font-semibold ${
              appEnabledExplicit
                ? "border-sky-500/45 bg-sky-500/15 text-sky-800 dark:text-sky-300"
                : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            }`}
          >
            {appEnabledExplicit ? "✓ Appendages Active" : "Use Appendages"}
          </button>
        </div>

        {appEnabledExplicit && (
          <>
            <div className="grid grid-cols-3 gap-1.5 text-[10px] font-mono tabular-nums">
              <div className="p-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                <div className="text-[var(--text-muted)] font-sans">Wetted Area S_app</div>
                <div className="font-bold text-[var(--text-primary)]">
                  {Number(appCfg.S_app_ship_m2 ?? appCfg.S_app_m2 ?? 0).toFixed(2)} m²
                </div>
              </div>
              <div className="p-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                <div className="text-[var(--text-muted)] font-sans">Equiv. (1+k₂)</div>
                <div className="font-bold text-sky-600 dark:text-sky-400">
                  {Number(appCfg.one_plus_k2_eq ?? 1.8).toFixed(2)}
                </div>
              </div>
              <div className="p-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                <div className="text-[var(--text-muted)] font-sans">Roll Damping</div>
                <div className="font-bold text-emerald-600 dark:text-emerald-400">
                  +{Number(appCfg.roll_damping_gain_pct ?? 35).toFixed(0)}% B_44
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-y-1">
              <MicroToggle
                label="Twin V-Struts"
                sub="Shaft-line V-brackets (1+k₂ ≈ 3.0 · wake shadow)"
                checked={vStrutOn}
                onChange={(on) => pushAppendages({ twin_v_struts: on })}
              />
              <MicroToggle
                label="Exposed Shafts"
                sub="Inclined stern shafts (1+k₂ ≈ 2.0 · wake shadow)"
                checked={shaftsOn}
                onChange={(on) => pushAppendages({ shafts: on })}
              />
              <MicroToggle
                label="Bilge Keels"
                sub="Port & stbd roll keels (1+k₂ ≈ 1.4 · +38% B_44)"
                checked={bilgeOn}
                onChange={(on) => pushAppendages({ bilge_keels: on })}
              />
              <MicroToggle
                label="Twin Rudders"
                sub="Include Twin Rudders in drag estimate (1+k₂ = 2.8)"
                checked={ruddersOn}
                onChange={(on) => pushAppendages({ twin_rudders: on })}
              />
              <MicroToggle
                label="Centerline Skeg"
                sub="Centerline directional skeg fin (1+k₂ = 1.75 · wake shadow)"
                checked={skegOn}
                onChange={(on) => pushAppendages({ skeg: on })}
              />
              <MicroToggle
                label="Active Fin Stabilizers"
                sub="Idealized active-fin B_44 roll damping only (not CFD)"
                checked={finsOn}
                onChange={(on) => pushAppendages({ active_fin_stabilizer: on })}
              />
            </div>

            {finsOn && (
              <div className="px-2 py-1 rounded border border-sky-500/30 bg-sky-500/8 text-[10px] text-[var(--text-secondary)]">
                <strong>Idealized Active-Fin Note:</strong> Active fin stabilizers contribute analytical{" "}
                <span className="font-mono">B_44</span> roll-damping gain and empirical drag only — fins are not meshed as 3D CFD geometry.
              </div>
            )}

            {!isGuided && (
              <div className="space-y-1.5 pt-1 border-t border-[var(--border-subtle)]/60">
                <div className="text-[10px] font-bold uppercase text-[var(--text-muted)]">
                  Empirical Coefficient Tuning (ITTC 7.5-02-03-01.4)
                </div>
                <div className="auto-grid-inputs-compact">
                  <MicroNumberInput
                    label="Bilge Keel L_BK / L"
                    value={Number(appCfg.bilge_keel_length_over_L ?? 0.3)}
                    step={0.02}
                    min={0.05}
                    max={0.65}
                    boundsHint="0.05–0.65 (default 0.30) · Scales bilge-keel S_app & B_44"
                    onChange={(v) => pushAppendages({ bilge_keel_length_over_L: v })}
                  />
                  <MicroNumberInput
                    label="ITTC Scale Factor β"
                    value={Number(appCfg.beta_scale_factor ?? 0.7)}
                    step={0.05}
                    min={0.4}
                    max={1.0}
                    boundsHint="0.40–1.00 (default 0.70) · Model→Ship Re extrapolation"
                    onChange={(v) => pushAppendages({ beta_scale_factor: v })}
                  />
                  <MicroNumberInput
                    label="Fin Gain Factor"
                    value={Number(appCfg.fin_damping_factor ?? 1.45)}
                    step={0.05}
                    min={1.0}
                    max={3.0}
                    boundsHint="1.00–3.00 (default 1.45) · Idealized roll-damping multiplier"
                    onChange={(v) => pushAppendages({ fin_damping_factor: v })}
                  />
                </div>
              </div>
            )}

            <div className="px-2 py-1.5 rounded bg-sky-500/10 border border-sky-500/25 text-[10px] font-mono tabular-nums text-[var(--text-secondary)] flex flex-wrap items-center justify-between gap-2">
              <span>
                R_app = <strong className="text-[var(--text-primary)]">{Number(appCfg.R_app_kN ?? 0).toFixed(2)} kN</strong> (
                {Number(appCfg.R_app_pct_of_bare ?? 0).toFixed(1)}% bare)
              </span>
              <span data-testid="appendage-wake-shadow">
                Wake Shadow:{" "}
                <strong className={computedShadowParts.length > 0 ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}>
                  {wakeShadowText}
                </strong>
              </span>
            </div>

            {/* Per-component breakdown table (H8) */}
            <div className="overflow-x-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-card)]">
              <table className="w-full min-w-[380px] text-[10.5px] font-mono tabular-nums">
                <thead className="bg-[var(--bg-panel)] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                  <tr>
                    <th className="px-2 py-1.5 text-left font-sans">Component</th>
                    <th className="px-1.5 py-1.5 text-right" title="Estimated ship-scale wetted area">S_app [m²]</th>
                    <th className="px-1.5 py-1.5 text-right" title="ITTC appendage form factor (1+k2)">(1+k₂)</th>
                    <th className="px-1.5 py-1.5 text-right" title="Ship-scale empirical appendage drag">R_app [kN]</th>
                    <th className="px-1.5 py-1.5 text-right" title="Roll-damping B_44 contribution">B_44 [%]</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]/50">
                  {perComp.map((c) => (
                    <tr key={String(c.id)} className={c.enabled ? "" : "opacity-45"}>
                      <td className="px-2 py-1.5 font-sans">{c.label}</td>
                      <td className="px-1.5 py-1.5 text-right">{Number(c.S_ship_m2 ?? 0).toFixed(2)}</td>
                      <td className="px-1.5 py-1.5 text-right">{Number(c.one_plus_k2 ?? 1).toFixed(2)}</td>
                      <td className="px-1.5 py-1.5 text-right">{Number(c.R_ship_kN ?? 0).toFixed(3)}</td>
                      <td className="px-1.5 py-1.5 text-right">
                        {Number(c.roll_damping_pct ?? 0) > 0 ? `+${Number(c.roll_damping_pct).toFixed(0)}%` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="text-[9.5px] text-[var(--text-muted)] leading-snug">
              <strong>Table metrics:</strong> S_app = wetted area [m²] · (1+k₂) = ITTC form factor [-] · R_app = ship-scale drag [kN] · B_44 = roll-damping gain [%].
            </div>
          </>
        )}

        <div className="pt-1.5 border-t border-[var(--border-subtle)]/60">
          <button
            type="button"
            onClick={() => jumpToStage("propulsor", "propulsor")}
            className="w-full rounded-md border border-sky-500/35 bg-sky-500/10 hover:bg-sky-500/20 px-2.5 py-1.5 text-left text-[10.5px] font-semibold text-sky-800 dark:text-sky-300 flex items-center justify-between gap-2"
          >
            <span>
              3D Stern Rudder System · managed in <strong>Propulsor → Setup</strong>
            </span>
            <ArrowRight className="w-3.5 h-3.5 shrink-0" />
          </button>
        </div>

        {cfdProv.stale && (
          <div className="px-2 py-1.5 rounded border border-amber-500/40 bg-amber-500/10 ms-ref-stack text-[10px] text-amber-800 dark:text-amber-300">
            <span>
              <strong>Stale downstream estimate:</strong> {cfdProv.staleReason || "Saved CFD Resistance / Self-Propulsion runs predate current setup."}
            </span>
            <div className="ms-ref-stack-actions">
              <button
                type="button"
                onClick={() => jumpToStage("cfd", "empirical_bench")}
                className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[10px]"
              >
                Refresh in Resistance →
              </button>
            </div>
          </div>
        )}

      </div>
    );
  };

  const renderPropellerSubjectContent = () => {
    const px = Number(overlays?.propeller_disks?.[0]?.cfd?.[0] ?? propCfg.x ?? 0);
    const py = Number(overlays?.propeller_disks?.[0]?.cfd?.[1] ?? propCfg.y ?? 0);
    const pz = Number(overlays?.propeller_disks?.[0]?.cfd?.[2] ?? propCfg.z ?? -0.08);
    const pDiam = Number(overlays?.propeller_disks?.[0]?.diameter ?? propCfg.diameter ?? 0.13);
    const pHubR = Number(propCfg.hub_ratio ?? 0.18);
    const immM = -pz;
    const tipSubMm = (immM - 0.5 * pDiam) * 1000;
    const frameTag = isFullScaleMode ? "Ship m" : `Model m (1:${activeScaleRatio})`;
    const propArrangement = String(propCfg.arrangement || "single");
    const isMultiShaft = propArrangement !== "single";
    const bladeD = Number(bladeInputs.D_m ?? 0);
    const bladeHubR = Number(bladeInputs.hub_ratio ?? 0.18);
    const bladeArr = String(bladeInputs.arrangement || "single");

    return (
      <div className="space-y-2.5">
        {/* Purpose 1: Nominal Wake Extraction */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-1 text-[10px]">
            <span className="font-bold uppercase tracking-wide text-[var(--text-muted)]">
              Nominal Wake Sampling (CFD Pass-1)
            </span>
            <span className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
              {frameTag}
            </span>
          </div>
          <MicroToggle
            label="Extract Nominal Wake on Propeller Disk"
            sub="Samples 3D stern inflow (w_T, tangential/radial) for Propulsor & Self-Propulsion"
            checked={Boolean(propCfg.enabled)}
            onChange={(on) => onUpdateDomain({ propeller: { enabled: on } })}
          />
        </div>

        {!propCfg.enabled && (
          <div
            data-testid="no-propeller-configured-banner"
            className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-800 dark:text-amber-300 space-y-1"
          >
            <div className="font-bold">No propeller disk configured (Bare-Hull Mode)</div>
            <div className="text-[10.5px] text-[var(--text-secondary)]">
              Enable Nominal Wake Extraction above to define stern aperture coordinates, or jump to Propulsor for standalone blade design.
            </div>
          </div>
        )}

        {/* Purpose 2: Stern Placement & Immersion */}
        {propCfg.enabled && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-2 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-1 text-[10px]">
              <span className="font-bold uppercase tracking-wide text-[var(--text-muted)]">
                Stern Placement &amp; Immersion [{frameTag}]
              </span>
              <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
                Origin: Midships / WL z=0
              </span>
            </div>
            <div className="text-[10px] text-[var(--text-muted)] leading-snug">
              Signs: <strong>+x</strong> aft toward stern · <strong>+y</strong> starboard · <strong>+z</strong> above WL (negative z = submerged).{" "}
              {isMultiShaft ? "Mirrored port/wing shafts are placed automatically across centerline." : ""}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <MicroSelect
                label="Shaft Arrangement"
                value={propArrangement}
                options={[
                  { value: "single", label: "Single Centerline (1-Shaft)" },
                  { value: "twin", label: "Twin Mirrored (2-Shaft)" },
                  { value: "triple", label: "Triple Center + Wings (3-Shaft)" },
                  { value: "quad", label: "Quad Inner + Outer (4-Shaft)" },
                ]}
                onChange={(v) =>
                  onUpdateDomain({
                    propeller: {
                      arrangement: v,
                      n_propellers: v === "quad" ? 4 : v === "triple" ? 3 : v === "twin" ? 2 : 1,
                    },
                  })
                }
              />
              <MicroNumberInput
                label="Hub Ratio d_h/D"
                value={pHubR}
                step={0.01}
                min={0.05}
                max={0.5}
                onChange={(v) => onUpdateDomain({ propeller: { hub_ratio: v } })}
              />
            </div>

            <div className="auto-grid-inputs-compact">
              <MicroNumberInput
                label={`x Aft [${isFullScaleMode ? "Ship m" : "Model m"}]`}
                value={Number(px.toFixed(4))}
                step={0.02}
                onChange={(v) => onUpdateDomain({ propeller: { x: v } })}
              />
              <MicroNumberInput
                label={`y Offset [${isFullScaleMode ? "Ship m" : "Model m"}]`}
                value={Number(py.toFixed(4))}
                step={0.02}
                onChange={(v) => onUpdateDomain({ propeller: { y: v } })}
              />
              <MicroNumberInput
                label={`z WL [${isFullScaleMode ? "Ship m" : "Model m"}]`}
                value={Number(pz.toFixed(4))}
                step={0.01}
                onChange={(v) => onUpdateDomain({ propeller: { z: v } })}
              />
              <MicroNumberInput
                fieldId="propeller.diameter"
                label={isFullScaleMode ? "Ship Diam. D [m]" : "Model Diam. D [m]"}
                value={Number(pDiam.toFixed(4))}
                step={0.01}
                min={0.01}
                boundsHint={
                  isFullScaleMode
                    ? "Ship scale [m]"
                    : `Model 1:${activeScaleRatio} [m] · Ship eq = ${(pDiam * activeScaleRatio).toFixed(3)} m`
                }
                onChange={(v) => onUpdateDomain({ propeller: { diameter: v } })}
              />
            </div>

            {/* Compact Coordinate & Immersion Diagram */}
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 space-y-1">
              <div className="flex items-center justify-between text-[10px]">
                <span className="font-semibold text-[var(--text-secondary)]">Immersion &amp; Tip Submergence</span>
                <span
                  className={`font-mono tabular-nums font-bold ${
                    tipSubMm >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
                  }`}
                >
                  {tipSubMm >= 0 ? `Tip +${tipSubMm.toFixed(1)} mm below WL` : `Tip ${tipSubMm.toFixed(1)} mm (Pierces WL!)`}
                </span>
              </div>
              <svg viewBox="0 0 240 68" className="w-full h-16">
                <line x1="10" y1="18" x2="230" y2="18" stroke="#0284c7" strokeWidth="1.5" strokeDasharray="4 2" />
                <text x="14" y="13" className="fill-sky-600 dark:fill-sky-400 text-[8.5px] font-mono">
                  WL z = 0 m
                </text>
                <path d="M 30 18 Q 100 58 175 40 L 185 18" fill="none" stroke="#64748b" strokeWidth="1.6" />
                <circle cx="192" cy="38" r="14" fill="#f59e0b" fillOpacity="0.22" stroke="#f59e0b" strokeWidth="1.5" />
                <circle cx="192" cy="38" r="2.5" fill="#f59e0b" />
                <text x="140" y="62" className="fill-slate-500 text-[8.5px] font-mono">
                  h={immM.toFixed(3)}m · D={pDiam.toFixed(3)}m
                </text>
              </svg>
            </div>

            <button
              type="button"
              onClick={() => onUpdateDomain({ propeller: { reset_auto: true } })}
              title="Recompute default stern aperture position (x, y, z, D) from hull draft and transom/stern shape"
              className="w-full py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
            >
              <RotateCcw className="w-3 h-3" /> Auto Stern Fit (Reset Aperture)
            </button>
          </div>
        )}

        <LinkedParamSummary
          label="Propulsor Sizing (D, d_h/D, Arrangement)"
          value={
            bladeD > 0
              ? `${bladeArr} · Ship D = ${bladeD.toFixed(3)} m${!isFullScaleMode && activeScaleRatio > 1.001 ? ` (Model ${(bladeD / activeScaleRatio).toFixed(4)} m)` : ""} · d_h/D = ${bladeHubR.toFixed(2)}`
              : `${bladeArr} · Ship D = Auto · d_h/D = ${bladeHubR.toFixed(2)}`
          }
          sourceLabel="Propulsor → Setup"
          helpText="Propulsor Setup owns full-scale synthesis diameter D, hub ratio, blade count & shaft arrangement; edits here update stern wake disk placement."
          onJumpToOwner={() => jumpToStage("propulsor", "propulsor")}
        />

        <button
          type="button"
          onClick={() => jumpToStage("propulsor", "propulsor")}
          className="ms-cta-nav is-primary-nav w-full py-1.5 px-2.5 rounded-md text-[11px] flex items-center justify-center gap-1.5"
        >
          <span>Open 3 · Propulsor Design</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>
    );
  };

  const renderFlowDomainSubjectContent = () => {
    const domCfd = overlays?.domain_cfd as Record<string, any> | null | undefined;
    const domModel = overlays?.domain_model as Record<string, any> | null | undefined;
    const hasCfdBounds = Boolean(domCfd && domCfd.x_in !== undefined && domCfd.x_out !== undefined);
    const hasModelBounds = Boolean(domModel && domModel.x_min !== undefined && domModel.x_max !== undefined);
    const symEff = String(domCfd?.symmetry || prj.symmetry_mode || domCfg.symmetry || "half");
    const rawDeriv = domCfd?.derivation;
    const derivationText =
      typeof rawDeriv === "string"
        ? rawDeriv.trim()
        : rawDeriv && typeof rawDeriv === "object"
        ? Object.entries(rawDeriv)
            .filter(([, v]) => v != null && String(v).trim() !== "")
            .map(([k, v]) => `${k.replace(/_/g, " ")}: ${String(v).trim()}`)
            .join(" · ")
        : "";

    return (
      <div className="space-y-2.5">
        {domainOpStatus && (
          <div
            role="status"
            data-testid="domain-updating-banner"
            className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/12 text-sky-800 dark:text-sky-300 font-mono text-[10px] flex items-center gap-1.5"
          >
            <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
            <span>{domainOpStatus}</span>
          </div>
        )}
        <div className="auto-grid-inputs">
          <MicroSelect
            label="Tank Symmetry"
            value={String(domCfg.symmetry || "half")}
            options={[
              { value: "auto", label: "Auto (Half if Upright)" },
              { value: "half", label: "Half Body (y ≥ 0)" },
              { value: "full", label: "Full Body (Port+Stbd)" },
            ]}
            onChange={(v) => safeUpdateDomain({ symmetry: v }, `Updating tank symmetry to ${v}…`)}
          />
          <MicroSelect
            label="Domain Preset"
            value={String(domCfg.preset || "custom")}
            options={[
              { value: "workshop", label: "Workshop (0.5L/1L/5T)" },
              { value: "ittc", label: "ITTC (1.5L/3L/2L/8T)" },
              { value: "custom", label: "Custom Clearances" },
            ]}
            onChange={(v) => safeUpdateDomain({ domain_preset: v }, `Applying ${v.toUpperCase()} domain preset…`)}
          />
        </div>

        {/* Effective Computed Tank Bounds (reads domain_cfd x_in/x_out/y_min/y_max/z_bottom/z_top & domain_model x_min/x_max) */}
        <div
          data-testid="computed-tank-bounds-card"
          className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 space-y-1 text-[10px]"
        >
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="font-semibold text-[var(--text-primary)]">
              Computed Tank Bounds (CFD Frame [m])
            </span>
            <span
              className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold ${
                !prj.hull_loaded
                  ? "bg-slate-500/15 text-[var(--text-muted)]"
                  : cfdProv.stale
                  ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                  : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
              }`}
            >
              {!prj.hull_loaded ? "Unavailable (Load hull)" : cfdProv.stale ? "Current · CFD Stale" : "Current"}
            </span>
          </div>

          {hasCfdBounds ? (
            <div className="font-mono tabular-nums text-[var(--text-primary)] space-y-0.5">
              <div>
                X: [{Number(domCfd!.x_in).toFixed(2)}, {Number(domCfd!.x_out).toFixed(2)}] · Y: [
                {Number(domCfd!.y_min).toFixed(2)}, {Number(domCfd!.y_max).toFixed(2)}] · Z: [
                {Number(domCfd!.z_bottom).toFixed(2)}, {Number(domCfd!.z_top).toFixed(2)}]
              </div>
              {hasModelBounds && (
                <div className="text-[9.5px] text-[var(--text-muted)]">
                  Model Frame [m]: X [{Number(domModel!.x_min).toFixed(2)}, {Number(domModel!.x_max).toFixed(2)}] · Y [
                  {Number(domModel!.y_min).toFixed(2)}, {Number(domModel!.y_max).toFixed(2)}] · Z [
                  {Number(domModel!.z_min).toFixed(2)}, {Number(domModel!.z_max).toFixed(2)}]
                </div>
              )}
            </div>
          ) : hasModelBounds ? (
            <div className="font-mono tabular-nums text-[var(--text-primary)]">
              Model Frame [m]: X: [{Number(domModel!.x_min).toFixed(2)}, {Number(domModel!.x_max).toFixed(2)}] · Y: [
              {Number(domModel!.y_min).toFixed(2)}, {Number(domModel!.y_max).toFixed(2)}] · Z: [
              {Number(domModel!.z_min).toFixed(2)}, {Number(domModel!.z_max).toFixed(2)}]
            </div>
          ) : (
            <div className="text-[var(--text-muted)]">Import a hull CAD to compute domain clearances.</div>
          )}

          <div className="text-[9.5px] text-[var(--text-muted)] font-mono tabular-nums">
            Ref: LWL = {lwlVal.toFixed(3)} m · T = {hyd.draft.toFixed(3)} m · Symmetry: {symEff}
          </div>
          {derivationText && (
            <div className="text-[9.5px] text-sky-800 dark:text-sky-300 leading-snug pt-0.5">
              <strong>Auto-sizing basis:</strong> {derivationText}
            </div>
          )}
        </div>

        {isGuided && String(domCfg.preset || "custom") !== "custom" && (
          <div className="px-2 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] ms-ref-stack text-[10px] text-[var(--text-muted)] leading-snug">
            <span>
              Quick shows symmetry, preset &amp; effective bounds. Switch to <strong>Advanced</strong> (or choose <strong>Custom Clearances</strong> above) for custom L/T clearance ratios, axis signs, and boundary roles.
            </span>
            {onDetailModeChange && (
              <div className="ms-ref-stack-actions">
                <button
                  type="button"
                  onClick={() => onDetailModeChange("all")}
                  className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
                >
                  Switch to Advanced →
                </button>
              </div>
            )}
          </div>
        )}
        {(!isGuided || String(domCfg.preset || "custom") === "custom") && (
          <>
            <div className="space-y-1.5 pt-1 border-t border-[var(--border-subtle)]/60">
              <div className="text-[10px] font-bold uppercase text-[var(--text-muted)]">
                Custom Clearance Ratios (Ref: LWL = {lwlVal.toFixed(2)} m, T = {hyd.draft.toFixed(2)} m)
              </div>
              <div className="auto-grid-inputs-compact">
                <MicroNumberInput
                  fieldId="domain.upstream_L"
                  label="Upstream"
                  value={Number(domCfg.upstream_L ?? 1.5)}
                  step={0.25}
                  min={0.1}
                  unit="×L"
                  highlightWarning={highlightedCheckField === "domain.upstream_L"}
                  onChange={(v) => safeUpdateDomain({ domain_ratios: { upstream_L: v } }, "Updating upstream clearance…")}
                />
                <MicroNumberInput
                  fieldId="domain.downstream_L"
                  label="Downstream"
                  value={Number(domCfg.downstream_L ?? 3.0)}
                  step={0.25}
                  min={0.2}
                  unit="×L"
                  highlightWarning={highlightedCheckField === "domain.downstream_L"}
                  onChange={(v) => safeUpdateDomain({ domain_ratios: { downstream_L: v } }, "Updating downstream clearance…")}
                />
                <MicroNumberInput
                  fieldId="domain.half_width_L"
                  label="Half-Width"
                  value={Number(domCfg.half_width_L ?? 2.0)}
                  step={0.25}
                  min={0.2}
                  unit="×L"
                  highlightWarning={highlightedCheckField === "domain.half_width_L"}
                  onChange={(v) => safeUpdateDomain({ domain_ratios: { half_width_L: v } }, "Updating half-width clearance…")}
                />
              </div>
              <div className="auto-grid-inputs">
                <MicroNumberInput
                  fieldId="domain.depth_T"
                  label="Water Depth Below WL"
                  value={Number(domCfg.depth_T ?? 8.0)}
                  step={0.5}
                  min={0.5}
                  unit="×T"
                  highlightWarning={highlightedCheckField === "domain.depth_T"}
                  onChange={(v) => safeUpdateDomain({ domain_ratios: { depth_T: v } }, "Updating water depth below WL…")}
                />
                <MicroNumberInput
                  fieldId="domain.air_height_T"
                  label="Air Height Above WL"
                  value={Number(domCfg.air_height_T ?? 1.5)}
                  step={0.25}
                  min={0.2}
                  unit="×T"
                  highlightWarning={highlightedCheckField === "domain.air_height_T"}
                  onChange={(v) => safeUpdateDomain({ domain_ratios: { air_height_T: v } }, "Updating air height above WL…")}
                />
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)] leading-snug">
                CFD Frame signs: <strong>−X</strong> upstream inlet (bow), <strong>+X</strong> downstream outlet (stern/wake), <strong>z=0</strong> still waterline. Half-body meshes <strong>y ≥ 0</strong> with symmetry midplane; non-zero heel/drift forces Full body.
              </div>
              {isGuided && onDetailModeChange && (
                <div className="ms-ref-stack pt-1">
                  <span className="text-[10px] text-[var(--text-muted)]">
                    Custom Clearances active. Boundary roles &amp; Fluent types are in <strong>Advanced</strong>.
                  </span>
                  <div className="ms-ref-stack-actions">
                    <button
                      type="button"
                      onClick={() => onDetailModeChange("all")}
                      className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
                    >
                      Open Advanced →
                    </button>
                  </div>
                </div>
              )}
            </div>

            {!isGuided && bnds?.domain_sides && (
              <div className="space-y-1 pt-1 border-t border-[var(--border-subtle)]/60">
                <div className="text-[10.5px] font-bold uppercase text-[var(--text-muted)]">Domain Boundary Roles</div>
                {bnds.domain_sides.map((ds) => (
                  <div key={ds.side} className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-mono truncate">
                      {ds.role} <span className="opacity-60">({ds.side})</span>
                    </span>
                    <select
                      aria-label={`Boundary condition for ${ds.role}`}
                      value={ds.fluent_type}
                      disabled={ds.choices.length <= 1}
                      onChange={(e) => onUpdateBoundaries({ action: "set_domain_type", side: ds.side, fluent_type: e.target.value })}
                      className="rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-1.5 py-0.5 text-[11px] font-mono"
                    >
                      {ds.choices.map((ch) => (
                        <option key={ch} value={ch}>
                          {ch}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    );
  };

  const renderRefinementsContent = () => {
    const targetYp = Number(hyd.prism?.target_yplus ?? hpCfg.target_yplus ?? 50);
    const firstHeightMm = hyd.prism?.first_height_mm ?? (hpCfg.first_height ? Number(hpCfg.first_height) * 1000 : null);
    const solvedYp = state.cfd_results?.headline?.yplus_mean;
    const isOverrideHeight = Boolean(hpCfg.first_height && Number(hpCfg.first_height) > 0);

    return (
      <div className="space-y-2.5">
        {domainOpStatus && (
          <div
            role="status"
            data-testid="refinements-updating-banner"
            className="px-2 py-1 rounded border border-sky-500/35 bg-sky-500/12 text-sky-800 dark:text-sky-300 font-mono text-[10px] flex items-center gap-1.5"
          >
            <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
            <span>{domainOpStatus}</span>
          </div>
        )}
        {/* 1. Refinement Zones List */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="text-[11px] font-semibold text-[var(--text-secondary)]">
              1 · Refinement Zones ({bois.length})
            </span>
            <div className="flex items-center gap-1">
              {(["box", "cylinder", "wedge"] as const).map((sh) => (
                <button
                  key={sh}
                  type="button"
                  onClick={() => onUpdateDomain({ boi_action: "add", shape: sh })}
                  className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] text-[10.5px] capitalize flex items-center gap-0.5"
                >
                  <Plus className="w-2.5 h-2.5" /> {sh === "wedge" ? "Kelvin" : sh}
                </button>
              ))}
              <button
                type="button"
                aria-label="Reset BOIs to hull defaults"
                onClick={() => onUpdateDomain({ boi_action: "reset" })}
                title="Reset BOIs to hull defaults"
                className="p-1 rounded bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)]"
              >
                <RefreshCw className="w-3 h-3" />
              </button>
            </div>
          </div>
          <div className="text-[9.5px] text-[var(--text-muted)] leading-snug">
            <strong>Eye</strong> toggles 3D visibility only · <strong>Mesh checkbox</strong> includes/excludes the zone in Fluent meshing.
          </div>

          <div className="space-y-1 max-h-36 overflow-y-auto">
            {bois.map((b: any) => {
              const active = b.name === selectedBoi?.name;
              const meshOn = b.enabled !== false;
              const isVis = !hiddenBois[String(b.name)];
              return (
                <div
                  key={b.name}
                  onClick={() => onUpdateDomain({ boi_action: "select", name: b.name })}
                  className={`flex items-center justify-between px-2 py-1 rounded border text-[11px] font-mono cursor-pointer ${
                    active
                      ? "bg-amber-500/10 border-amber-500/50 text-[var(--text-primary)]"
                      : "bg-[var(--bg-card)] border-[var(--border-subtle)] text-[var(--text-secondary)]"
                  }`}
                >
                  <div className="flex items-center gap-1.5 truncate min-w-0">
                    <input
                      type="checkbox"
                      aria-label={`Enable ${b.name} for meshing`}
                      title={meshOn ? "Active in CFD Meshing (click to disable for mesh)" : "Disabled for CFD Meshing (click to enable)"}
                      checked={meshOn}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) =>
                        safeUpdateDomain(
                          { boi_action: "update", boi: { name: b.name, enabled: e.target.checked } },
                          `${e.target.checked ? "Enabling" : "Disabling"} ${b.name} in CFD mesh…`
                        )
                      }
                      className="accent-sky-600 shrink-0"
                    />
                    <span className={`truncate ${meshOn ? "" : "opacity-65"}`} title={`${b.name} (${b.shape})`}>
                      {b.name} ({b.shape})
                    </span>
                    {!meshOn && (
                      <span className="px-1 py-0 rounded bg-slate-500/20 text-[var(--text-muted)] text-[9px] font-sans shrink-0">
                        mesh off
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <span className="text-[10px] tabular-nums text-[var(--text-muted)]">
                      {(Number(b.size_mesh || 0.04) * 1000).toFixed(1)}mm
                    </span>
                    <button
                      type="button"
                      aria-label={isVis ? `Hide ${b.name} in 3D` : `Show ${b.name} in 3D`}
                      aria-pressed={isVis}
                      title={isVis ? `Hide ${b.name} visually in 3D (keeps mesh enablement unchanged)` : `Show ${b.name} visually in 3D`}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleBoiVisualVisibility(String(b.name));
                      }}
                      className={`p-0.5 rounded hover:bg-[var(--bg-hover)] ${isVis ? "text-sky-600 dark:text-sky-400" : "text-[var(--text-muted)] opacity-50"}`}
                    >
                      {isVis ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                    </button>
                    <button
                      type="button"
                      aria-label={`Duplicate BOI ${b.name}`}
                      title="Duplicate BOI"
                      onClick={(e) => {
                        e.stopPropagation();
                        onUpdateDomain({ boi_action: "duplicate", name: b.name });
                      }}
                      className="p-0.5 hover:text-sky-500"
                    >
                      <Copy className="w-3 h-3" />
                    </button>
                    {bois.length > 1 && (
                      <button
                        type="button"
                        aria-label={`Remove BOI ${b.name}`}
                        title="Remove BOI"
                        onClick={(e) => {
                          e.stopPropagation();
                          onUpdateDomain({ boi_action: "remove", name: b.name });
                        }}
                        className="p-0.5 text-red-500 hover:text-red-400"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 2. Active Zone Geometry & Refinement Directions */}
        {selectedBoi && (
          <details open={!isGuided} className="rounded-md border border-amber-500/40 bg-amber-500/6 p-2.5 text-[11px]">
            <summary className="cursor-pointer list-none flex flex-wrap items-center justify-between gap-1.5 select-none">
              <span className="flex items-center gap-1.5 min-w-0">
                <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                <span className="font-bold text-[var(--text-primary)]">
                  2 · Edit Zone: <span className="font-mono">{selectedBoi.name}</span> ({selectedBoi.shape})
                </span>
              </span>
              <span className="text-[10px] font-mono text-amber-700 dark:text-amber-300 shrink-0">
                {(Number(selectedBoi.size_mesh || 0.04) * 1000).toFixed(1)}mm ·{" "}
                {selectedBoi.est_cells !== undefined
                  ? `~${Math.max(1, Math.round(Number(selectedBoi.est_cells) / 1000)).toLocaleString()}k`
                  : ""}{" "}
                ▾
              </span>
            </summary>
            <div className="space-y-2 pt-2 mt-2 border-t border-amber-500/25">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex items-center gap-1.5 min-w-0 flex-1">
                <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                <span className="text-[10.5px] font-bold text-[var(--text-secondary)] shrink-0">2 ·</span>
                <input
                  type="text"
                  aria-label="Selected BOI name"
                  value={boiRenameDraft}
                  title="Rename selected BOI (press Enter to apply)"
                  onChange={(e) => setBoiRenameDraft(e.target.value)}
                  onBlur={() => {
                    const trimmed = boiRenameDraft.trim();
                    if (trimmed && trimmed !== selectedBoi.name) {
                      onUpdateDomain({ boi_action: "rename", old_name: selectedBoi.name, new_name: trimmed });
                    } else {
                      setBoiRenameDraft(selectedBoi.name);
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.currentTarget.blur();
                  }}
                  className="bg-[var(--bg-input)] border border-[var(--border-subtle)] rounded px-1.5 py-0.5 text-[11.5px] font-mono font-bold text-[var(--text-primary)] min-w-0 w-32 outline-none focus:border-amber-500"
                />
                <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] shrink-0">
                  {selectedBoi.shape}
                </span>
              </div>
              {selectedBoi.est_cells !== undefined && (
                <span className="text-[10px] font-mono tabular-nums font-semibold text-amber-700 dark:text-amber-300 shrink-0">
                  ~{Math.max(1, Math.round(Number(selectedBoi.est_cells) / 1000)).toLocaleString()}k cells
                </span>
              )}
            </div>
            <div className="text-[9.5px] text-[var(--text-muted)] leading-snug">
              Zone coordinates in <strong>CFD Frame [m]</strong> (x=0 midships, z=0 WL) · Cell size in <strong>mm</strong> · Growth rate controls cell expansion outside zone (1.01–2.0).
            </div>

            {/* Refinement Direction Summary Banner */}
            <div className="px-2 py-1 rounded bg-[var(--bg-panel)] border border-[var(--border-subtle)] text-[10px] font-mono text-[var(--text-secondary)]">
              <strong className="font-sans text-[var(--text-primary)]">Refinement Direction: </strong>
              {selectedBoi.shape === "cylinder"
                ? `Cylindrical axis ${String(selectedBoi.axis || "x").toUpperCase()} (aligned with shaft/wake)`
                : selectedBoi.shape === "wedge"
                ? `Flow-aligned Kelvin wake (+X aft), half-angle α = ${Number(selectedBoi.half_angle_deg ?? 19.5).toFixed(1)}°`
                : `Box orientation yaw = ${Number(selectedBoi.yaw_deg ?? 0).toFixed(1)}° around Z`}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <MicroNumberInput
                label="Cell Size [mm]"
                value={Number((Number(selectedBoi.size_mesh || 0.04) * 1000).toFixed(2))}
                step={2}
                min={0.1}
                unit="mm"
                onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, size_mesh: v / 1000 } })}
              />
              <MicroNumberInput
                label="Growth Rate"
                value={Number(selectedBoi.growth_rate ?? 1.2)}
                step={0.02}
                min={1.01}
                max={2.0}
                onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, growth_rate: v } })}
              />
            </div>

            {(selectedBoi.shape === "box" || selectedBoi.shape === "cylinder") && selectedBoi.center && (
              <div className="grid grid-cols-3 gap-1.5">
                {["X", "Y", "Z"].map((ax, i) => (
                  <MicroNumberInput
                    key={ax}
                    label={`Center ${ax}`}
                    value={Number(Number(selectedBoi.center[i] ?? 0).toFixed(4))}
                    step={0.05}
                    unit="m"
                    onChange={(v) => {
                      const nextC = [...selectedBoi.center];
                      nextC[i] = v;
                      onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, center: nextC } });
                    }}
                  />
                ))}
              </div>
            )}

            {selectedBoi.shape === "box" && selectedBoi.size && (
              <>
                <div className="grid grid-cols-3 gap-1.5">
                  {["Lx", "Ly", "Lz"].map((lb, i) => (
                    <MicroNumberInput
                      key={lb}
                      label={`Size ${lb}`}
                      value={Number(Number(selectedBoi.size[i] ?? 1).toFixed(4))}
                      step={0.05}
                      min={0.01}
                      unit="m"
                      onChange={(v) => {
                        const nextS = [...selectedBoi.size];
                        nextS[i] = v;
                        onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, size: nextS } });
                      }}
                    />
                  ))}
                </div>
                <MicroNumberInput
                  label="Refinement Direction (Box Yaw About Z)"
                  value={Number(selectedBoi.yaw_deg ?? 0)}
                  step={1}
                  min={-180}
                  max={180}
                  unit="°"
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, yaw_deg: v } })}
                />
              </>
            )}

            {selectedBoi.shape === "cylinder" && (
              <div className="grid grid-cols-3 gap-1.5">
                <MicroNumberInput
                  label="Radius"
                  value={Number(selectedBoi.radius ?? 0.2)}
                  step={0.02}
                  min={0.01}
                  unit="m"
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, radius: v } })}
                />
                <MicroNumberInput
                  label="Height"
                  value={Number(selectedBoi.height ?? 0.5)}
                  step={0.05}
                  min={0.01}
                  unit="m"
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, height: v } })}
                />
                <MicroSelect
                  label="Refinement Axis"
                  value={String(selectedBoi.axis || "x")}
                  options={[
                    { value: "x", label: "X (Flow)" },
                    { value: "y", label: "Y (Transverse)" },
                    { value: "z", label: "Z (Vertical)" },
                  ]}
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, axis: v } })}
                />
              </div>
            )}

            {selectedBoi.shape === "wedge" && (
              <div className="grid grid-cols-2 gap-2">
                <MicroNumberInput
                  label="Apex X (CFD)"
                  value={round4(Number(selectedBoi.apex?.[0] ?? -1.5))}
                  step={0.05}
                  unit="m"
                  onChange={(v) =>
                    onUpdateDomain({
                      boi_action: "update",
                      boi: { name: selectedBoi.name, apex: [v, round4(Number(selectedBoi.apex?.[1] ?? 0))] },
                    })
                  }
                />
                <MicroNumberInput
                  label="Apex Y (CFD)"
                  value={round4(Number(selectedBoi.apex?.[1] ?? 0))}
                  step={0.05}
                  unit="m"
                  onChange={(v) =>
                    onUpdateDomain({
                      boi_action: "update",
                      boi: { name: selectedBoi.name, apex: [round4(Number(selectedBoi.apex?.[0] ?? -1.5)), v] },
                    })
                  }
                />
                <MicroNumberInput
                  label="Kelvin Half-Angle α"
                  value={Math.round(Number(selectedBoi.half_angle_deg ?? 19.5) * 100) / 100}
                  step={0.5}
                  min={2}
                  max={85}
                  unit="°"
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, half_angle_deg: v } })}
                />
                <MicroNumberInput
                  label="Flow-Aligned Length"
                  value={round4(Number(selectedBoi.length ?? 6.0))}
                  step={0.2}
                  min={0.1}
                  unit="m"
                  onChange={(v) => onUpdateDomain({ boi_action: "update", boi: { name: selectedBoi.name, length: v } })}
                />
                <MicroNumberInput
                  label="Z Bottom"
                  value={round4(Number(selectedBoi.z_range?.[0] ?? -0.2))}
                  step={0.02}
                  unit="m"
                  onChange={(v) =>
                    onUpdateDomain({
                      boi_action: "update",
                      boi: { name: selectedBoi.name, z_range: [v, round4(Number(selectedBoi.z_range?.[1] ?? 0.1))] },
                    })
                  }
                />
                <MicroNumberInput
                  label="Z Top"
                  value={round4(Number(selectedBoi.z_range?.[1] ?? 0.1))}
                  step={0.02}
                  unit="m"
                  onChange={(v) =>
                    onUpdateDomain({
                      boi_action: "update",
                      boi: { name: selectedBoi.name, z_range: [round4(Number(selectedBoi.z_range?.[0] ?? -0.2)), v] },
                    })
                  }
                />
              </div>
            )}
            </div>
          </details>
        )}

        {/* 3. Mesh Quality & y+ Prisms (H9) */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px]">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
              3 · Mesh Quality &amp; y+ Prisms
            </span>
            {isOverrideHeight && (
              <span className="px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-800 dark:text-amber-300 font-mono text-[9.5px] font-bold">
                First-Height Override Active
              </span>
            )}
          </div>

          <div className="grid grid-cols-3 gap-1">
            {(["coarse", "medium", "fine"] as const).map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onUpdateDomain({ mesh: { quality: q } })}
                className={`py-1 rounded text-[11.5px] font-bold capitalize border ${
                  meshDet?.quality === q
                    ? "bg-adriti-navy text-white border-adriti-navy dark:bg-sky-600"
                    : "bg-[var(--bg-card)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                {q}
              </button>
            ))}
          </div>

          <MicroSlider
            label="Global Size Factor (Lower = Finer)"
            value={Number(meshCfg.size_factor ?? 1.0)}
            min={0.5}
            max={2.0}
            step={0.02}
            unit="×"
            decimals={2}
            onCommit={(v) => onUpdateDomain({ mesh: { size_factor: v } })}
          />

          <div className="auto-grid-inputs">
            <MicroNumberInput
              fieldId="mesh.y_plus"
              label="Target y+ (Pre-Mesh Input)"
              value={targetYp}
              step={5}
              min={0.5}
              max={500}
              onChange={(v) => safeUpdateDomain({ mesh: { hull_prisms: { enabled: true, target_yplus: v, first_height: null } } }, "Updating target y+…")}
            />
            <MicroNumberInput
              label="Hull Prism Layers (0=Auto)"
              value={Number(hpCfg.layers ?? hpCfg.n_layers ?? hyd.prism?.n_layers ?? 0)}
              step={2}
              min={0}
              max={60}
              onChange={(v) => onUpdateDomain({ mesh: { hull_prisms: { layers: Math.round(v) || null } } })}
            />
          </div>

          {/* Target vs Basis vs Achieved (H9) */}
          <div className="grid grid-cols-2 gap-1.5 font-mono tabular-nums text-[10px]">
            <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
              <div className="font-sans text-[var(--text-muted)]">ITTC-57 Estimated h₁ / y+</div>
              <div className="font-bold text-[var(--text-primary)]">
                Target y+ {targetYp.toFixed(1)} · h₁ {firstHeightMm != null ? `${firstHeightMm.toFixed(3)} mm` : "Auto"}
              </div>
            </div>
            <div className="rounded bg-[var(--bg-card)] px-2 py-1 border border-[var(--border-subtle)]">
              <div className="font-sans text-[var(--text-muted)]">
                {solvedYp != null ? "Solved CFD Wall y+" : "Solved CFD Wall y+"}
              </div>
              <div className="font-bold text-[var(--text-primary)]">
                {solvedYp != null ? `Mean y+ ${Number(solvedYp).toFixed(1)}` : "— (Pending CFD solve)"}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              title="Applies the ITTC-57 flat-plate recommended target y+ (sets target_mode='exact' at current L, V, ρ, μ)"
              onClick={() => onUpdateDomain({ mesh: { use_recommended_yplus: true } })}
              className="py-1.5 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center justify-center gap-1"
            >
              <Wand2 className="w-3 h-3 text-amber-500" /> Use Recommended y+
            </button>
            <button
              type="button"
              onClick={(e) => {
                (e.nativeEvent as any).__adritiHelpHandled = true;
                setShowInlineCellBudget(true);
                window.dispatchEvent(new CustomEvent("adriti-focus-mesh-tab"));
                syncHelpPanel("s1_analytics_mesh", "Right Dock · Effective Mesh & y+");
                handleRunSetupChecksClick();
              }}
              className={`py-1.5 px-2 rounded-md border text-[11px] font-semibold flex items-center justify-center gap-1 transition-colors ${
                showInlineCellBudget
                  ? "bg-emerald-600 text-white border-emerald-500"
                  : "border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <Calculator className="w-3 h-3" /> Estimate Cells
            </button>
          </div>
          <div className="text-[9.5px] text-[var(--text-muted)] leading-snug">
            <strong>Recommended y+</strong> commits an ITTC-57 smooth flat-plate <span className="font-mono">target_yplus</span> at current L, V, ρ, μ. Quality &amp; size factor sync directly with <strong>Resistance → Solver physics</strong>.
          </div>
        </div>

        {/* 4. Cell Budget & Clarified Preview Controls (H10) */}
        {(showInlineCellBudget || meshDet?.cell_budget?.available) && meshDet?.cell_budget?.available && (
          <CellBudgetBreakdownCard budget={meshDet.cell_budget} compact onClose={() => setShowInlineCellBudget(false)} />
        )}

        {(onPreviewPreMesh || onToggleMeshPreview) && (
          <div className="p-2.5 rounded-md border border-sky-500/35 bg-sky-500/8 space-y-2 text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span className="font-bold text-[var(--text-primary)]">4 · Mesh Preview &amp; Generation</span>
              <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
                {(meshDet?.quality || "medium").toUpperCase()} · {Number(meshCfg.size_factor ?? 1).toFixed(2)}× ·{" "}
                {meshDet?.cell_budget?.total ? `~${formatCellCount(meshDet.cell_budget.total)}` : "est."}
              </span>
            </div>

            {meshPreviewUpdating && (
              <div className="px-2 py-1 rounded bg-sky-500/15 text-sky-800 dark:text-sky-300 font-mono text-[10px] flex items-center gap-1">
                <RefreshCw className="w-3 h-3 animate-spin" /> Updating 3D mesh preview…
              </div>
            )}

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={handleTriggerPreMesh}
                title="Preview estimated poly-hexcore BOI & prism sizing zones before running Fluent Meshing"
                className={`py-1.5 px-2 rounded-md border text-[10.5px] font-bold flex items-center justify-center gap-1 transition-colors ${
                  meshPreviewOpen && meshPreviewSourceMode !== "fluent_h5"
                    ? "bg-sky-600 text-white border-sky-500"
                    : "bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Grid3X3 className="w-3.5 h-3.5" />
                <span>{meshPreviewOpen ? "Hide Pre-Mesh Preview" : "Pre-Mesh 3D Preview"}</span>
              </button>

              <button
                type="button"
                disabled={!(meshPreviewMeta?.has_saved_h5 || meshDet?.mesh_file_exists)}
                onClick={() => {
                  onChangeMeshSourceMode?.("fluent_h5");
                  if (!meshPreviewOpen) onToggleMeshPreview?.();
                }}
                title="Inspect saved Fluent .msh.h5 volume mesh cut planes"
                className={`py-1.5 px-2 rounded-md border text-[10.5px] font-bold flex items-center justify-center gap-1 transition-colors disabled:opacity-45 ${
                  meshPreviewOpen && meshPreviewSourceMode === "fluent_h5"
                    ? "bg-emerald-600 text-white border-emerald-500"
                    : "bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border-subtle)]"
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>Generated .msh.h5</span>
              </button>
            </div>

            {meshPreviewOpen && onChangeMeshPreviewGroups && (
              <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[10.5px] pt-1 border-t border-[var(--border-subtle)]/60">
                {[
                  { k: "hull", label: "Hull Surface" },
                  { k: "centre", label: "Y-Cut (Sym)" },
                  { k: "water", label: "Z-Cut (WL)" },
                  { k: "station_x", label: "X-Station Slice" },
                  { k: "stations_rake", label: "5-Frame Rake" },
                  { k: "boi_zones", label: "BOI & Kelvin" },
                  { k: "prop_disk", label: "Propeller Disk" },
                  { k: "outer", label: "Outer Tank" },
                ].map((g) => (
                  <label key={g.k} className="flex items-center gap-1.5 cursor-pointer leading-snug" title={g.label}>
                    <input
                      type="checkbox"
                      checked={Boolean(meshPreviewGroups[g.k])}
                      onChange={(e) => onChangeMeshPreviewGroups({ ...meshPreviewGroups, [g.k]: e.target.checked })}
                      className="accent-sky-600 shrink-0"
                    />
                    <span className="break-words">{g.label}</span>
                  </label>
                ))}
              </div>
            )}

            <button
              type="button"
              onClick={() => onRunStages(["hydro", "check", "geometry", "mesh"])}
              className="w-full py-1.5 px-2 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11.5px] font-bold flex items-center justify-center gap-1.5"
            >
              <Play className="w-3 h-3 fill-current" /> Generate Fluent Mesh (.msh.h5)
            </button>
          </div>
        )}
      </div>
    );
  };

  const renderFlowDirectionContent = () => {
    const spCfg = cfg.speed || {};
    const extras = state.cfd_extras;
    const activeSpeedUnit = extras?.speed_unit || String(spCfg.unit || "m/s");
    const effectiveUnit = speedOpStatus && speedUnitDraft ? speedUnitDraft : activeSpeedUnit || "m/s";
    const shipScaleMode = scaleInfo.effectiveAtScale === "ship";
    const speedScaleFactor =
      shipScaleMode && activeScaleRatio > 1.0001 && !scaleInfo.isFullScaleShip
        ? Math.sqrt(activeScaleRatio)
        : 1;

    const speedVal = Number(
      extras?.speed_given != null && effectiveUnit === activeSpeedUnit
        ? extras.speed_given
        : effectiveUnit === "Fn"
        ? hyd.froude
        : effectiveUnit === "kn"
        ? Number(hyd.speed_kn) * speedScaleFactor
        : Number(hyd.speed_ms) * speedScaleFactor
    );

    const pushSpeedUpdate = async (patchSpeed: Record<string, any>, statusLabel = "Updating speed…") => {
      setSpeedTxError(null);
      setSpeedOpStatus(statusLabel);
      try {
        if (onUpdateCfd) {
          await Promise.resolve(onUpdateCfd({ speed: patchSpeed }));
        } else {
          const st = await api.updateCfdConfig({ speed: patchSpeed });
          if (st) onStateChange?.(st);
        }
      } catch (err: any) {
        setSpeedTxError(err?.message || "Failed to update speed.");
      } finally {
        setSpeedOpStatus(null);
        setSpeedUnitDraft("");
      }
    };

    return (
      <div className="space-y-2.5">
        {/* 1. Interactive SVG Axis Triad & Collinear Guard (H7) */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px]">
          <div className="flex items-center justify-between">
            <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
              1 · Hull Coordinate Axes Triad
            </span>
            <button
              type="button"
              onClick={() => {
                setAxisStaleNote(true);
                onFlipAxis();
              }}
              className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10px] font-semibold"
            >
              Flip Bow
            </button>
          </div>

          <div className="flex items-center gap-3 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2">
            <svg viewBox="0 0 90 70" className="w-24 h-16 shrink-0" aria-label="Hull axis triad diagram">
              <line x1="28" y1="44" x2="78" y2="44" stroke="#0284c7" strokeWidth="2" />
              <polygon points="78,44 72,40 72,48" fill="#0284c7" />
              <text x="64" y="56" className="fill-sky-600 dark:fill-sky-400 text-[8.5px] font-mono font-bold">
                Bow {formatAxisLabel(lengthAxis)}
              </text>
              <line x1="28" y1="44" x2="28" y2="10" stroke="#10b981" strokeWidth="2" />
              <polygon points="28,10 24,16 32,16" fill="#10b981" />
              <text x="33" y="15" className="fill-emerald-600 dark:fill-emerald-400 text-[8.5px] font-mono font-bold">
                Up {formatAxisLabel(upAxis)}
              </text>
              <line x1="28" y1="44" x2="10" y2="58" stroke="#f59e0b" strokeWidth="1.8" />
              <text x="4" y="67" className="fill-amber-600 dark:fill-amber-400 text-[8px] font-mono">
                Stbd
              </text>
            </svg>
            <div className="grid grid-cols-2 gap-1.5 flex-1">
              <MicroSelect
                label="Stern → Bow Axis"
                value={lengthAxis}
                options={AXES}
                onChange={(v) => {
                  const err = getCollinearWarning(v, upAxis);
                  if (err) {
                    setHydroOpError(err);
                    return;
                  }
                  setHydroOpError(null);
                  setAxisStaleNote(true);
                  safeUpdateHydro({ length_axis: v });
                }}
              />
              <MicroSelect
                label="Up Axis"
                value={upAxis}
                options={AXES}
                onChange={(v) => {
                  const err = getCollinearWarning(lengthAxis, v);
                  if (err) {
                    setHydroOpError(err);
                    return;
                  }
                  setHydroOpError(null);
                  setAxisStaleNote(true);
                  safeUpdateHydro({ up_axis: v });
                }}
              />
            </div>
          </div>

          {(collinearError || hydroOpError) && (
            <div role="alert" className="p-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-600 dark:text-rose-400">
              {collinearError || hydroOpError}
            </div>
          )}

          {axisStaleNote && (
            <div className="px-2 py-1 rounded border border-amber-500/35 bg-amber-500/10 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
              STALE impact: Changing hull orientation invalidates Hydrostatics, Domain bounds, Checks &amp; Resistance results.
            </div>
          )}
        </div>

        {/* 2. Drift / Yaw & Linked Static Heel */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px]">
          <div className="flex items-center justify-between">
            <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
              2 · Drift / Yaw &amp; Attitude
            </span>
            <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
              {Math.abs(hyd.drift_deg) > 0.01 || Math.abs(hyd.heel_deg) > 0.01 ? "Forces Full Domain" : "Symmetry Ready"}
            </span>
          </div>
          <MicroNumberInput
            label="Drift / Yaw β [°]"
            value={hyd.drift_deg}
            step={0.5}
            min={-45}
            max={45}
            onChange={(v) => safeUpdateHydro({ drift_deg: v })}
          />
          <LinkedParamSummary
            label="Static Heel φ"
            value={`${hyd.heel_deg.toFixed(2)}° (${Math.abs(hyd.heel_deg) > 0.01 ? "Heeled · Forces Full Body" : "Upright"})`}
            sourceLabel="Waterplane"
            helpText="Static heel is edited in Waterplane so hydrostatics and flow symmetry stay consistent."
            onJumpToOwner={() => onSelectSubject?.("waterplane")}
          />
        </div>

        {/* 3. Design Speed (Shared with Resistance) */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px]">
          <div className="ms-ref-stack">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                3 · Design Speed ({scaleInfo.scaleBadgeRole})
              </span>
              <span className="px-1.5 py-0.2 rounded bg-slate-500/12 text-[var(--text-muted)] font-mono text-[9.5px]">
                Shared Quick/Advanced
              </span>
            </div>
            <div className="ms-ref-stack-actions">
              <span className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-semibold text-[9.5px] inline-flex items-center gap-1">
                <Link2 className="w-2.5 h-2.5" /> Shared live with Resistance → Speed &amp; waves
              </span>
            </div>
          </div>
          {speedOpStatus && (
            <div role="status" className="px-2 py-1 rounded bg-sky-500/12 border border-sky-500/30 font-mono text-[10px] text-sky-800 dark:text-sky-300 flex items-center gap-1">
              <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
              <span>{speedOpStatus}</span>
            </div>
          )}
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput
              fieldId="speed.value"
              label={scaleInfo.speedLabel}
              value={Number((Number.isFinite(speedVal) ? speedVal : 0).toFixed(4))}
              step={effectiveUnit === "Fn" ? 0.02 : 0.2}
              min={0}
              highlightWarning={highlightedCheckField === "speed.value"}
              onChange={(v) => pushSpeedUpdate({ value: v, unit: effectiveUnit }, "Updating design speed…")}
            />
            <MicroSelect
              label="Speed Unit (Display)"
              value={effectiveUnit}
              options={[
                { value: "m/s", label: "m/s" },
                { value: "kn", label: "Knots [kn]" },
                { value: "Fn", label: "Froude [Fn]" },
              ]}
              onChange={(u) => {
                setSpeedUnitDraft(u);
                pushSpeedUpdate({ unit: u }, `Converting speed display unit to ${u}…`);
              }}
            />
          </div>
          {speedTxError && (
            <div className="px-2 py-1 rounded border border-rose-500/40 bg-rose-500/10 text-[10px] text-rose-600 dark:text-rose-400">
              {speedTxError}
            </div>
          )}
          <div className="px-2 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[10px] font-mono tabular-nums text-[var(--text-secondary)] leading-snug space-y-0.5">
            <div>
              Given: <strong className="text-[var(--text-primary)]">{Number((Number.isFinite(speedVal) ? speedVal : 0).toFixed(3))} {effectiveUnit}</strong> ({shipScaleMode ? "ship" : `model 1:${activeScaleRatio}`})
            </div>
            <div>
              {scaleInfo.isFullScaleShip ? "Solve (1:1 Ship)" : `Tank (Model 1:${activeScaleRatio})`}:{" "}
              <strong className="text-[var(--text-primary)]">{hyd.speed_ms.toFixed(3)} m/s</strong> ·{" "}
              {hyd.speed_kn.toFixed(3)} kn ({hyd.speed_kn.toFixed(2)} kn rounded)
              {activeScaleRatio > 1.0001 && !isFullScaleMode
                ? ` · Ship eq (1:1): ${(hyd.speed_kn * Math.sqrt(activeScaleRatio)).toFixed(2)} kn`
                : ""}{" "}
              · Fn {hyd.froude.toFixed(3)}
            </div>
          </div>
          {cfdProv.stale && !axisStaleNote && (
            <div className="px-2 py-1 rounded border border-amber-500/35 bg-amber-500/10 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
              STALE downstream: {cfdProv.staleReason || "Saved Resistance & Self-Propulsion runs predate current operating-point edits."}
            </div>
          )}
          <div className="px-2 py-1 rounded border border-sky-500/25 bg-sky-500/8 text-[9.5px] text-[var(--text-secondary)] leading-snug">
            <strong>Impact:</strong> Editing physical speed updates <strong>2 · Resistance</strong> &amp; <strong>4 · Self-Propulsion</strong> live and marks saved CFD runs stale; changing <strong>Speed Unit (Display)</strong> preserves physical speed without invalidating results or orientation.
          </div>
        </div>

        {/* 4. Wave Heading & Flow Glyph Legend (collapsible in Quick) */}
        <details
          open={!isGuided}
          className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 text-[10px] text-[var(--text-secondary)]"
        >
          <summary className="cursor-pointer list-none font-semibold text-[var(--text-primary)] flex items-center justify-between gap-1 select-none">
            <span className="flex items-center gap-1">
              <Compass className="w-3.5 h-3.5 text-sky-500 shrink-0" />
              <span>4 · Flow &amp; Wave Heading Conventions</span>
            </span>
            <span className="font-mono text-[9.5px] text-[var(--text-muted)]">180° Head / 90° Beam / 0° Follow ▾</span>
          </summary>
          <div className="space-y-1 pt-1.5 mt-1.5 border-t border-[var(--border-subtle)]/50">
            <div>
              • <strong>3D Cyan Flow Glyph:</strong> Inflow velocity vector <span className="font-mono">U∞</span> (not a computed CFD wake).
            </div>
            <div>
              • <strong>Wave Heading β_w:</strong> <span className="font-mono">180°</span> Head Seas · <span className="font-mono">90°</span> Beam Seas · <span className="font-mono">0°</span> Following Seas.
            </div>
          </div>
        </details>
      </div>
    );
  };

  // STRICT SELECTION-SCOPED VIEW (Hull & geometry subjects)
  if (scopedSubject) {
    const meta = HULL_SUBJECT_META[scopedSubject] || {
      title: scopedSubject,
      subtitle: "",
      helpTopicId: "s1_geometry_hull",
    };

    const subjectSummaryChip =
      scopedSubject === "hull_surface"
        ? `${prj.hull_name || "No hull"} · ${prj.watertight ? "Closed" : "Open"}`
        : scopedSubject === "waterplane"
        ? `T ${hyd.draft.toFixed(3)} m · Δ ${formatAdaptiveDisp(dispTVal)}`
        : scopedSubject === "appendages"
        ? appEnabledExplicit
          ? `+${Number(appCfg.R_app_pct_of_bare ?? 0).toFixed(1)}% R_T · Shadow: ${wakeShadowText}`
          : "Bare Hull"
        : scopedSubject === "propeller"
        ? propCfg.enabled
          ? `${propCfg.arrangement || "single"} · D ${Number(overlays?.propeller_disks?.[0]?.diameter ?? propCfg.diameter ?? 0.13).toFixed(3)} m`
          : "No propeller configured"
        : scopedSubject === "flow_domain"
        ? `${prj.symmetry_mode.toUpperCase()} · ${String(domCfg.preset || "custom").toUpperCase()}`
        : scopedSubject === "refinements"
        ? `${(meshDet?.quality || "medium").toUpperCase()} · ${bois.length} zones · y+ ${hyd.prism?.target_yplus ?? 50}`
        : scopedSubject === "flow_direction"
        ? `Bow ${formatAxisLabel(lengthAxis)} · Up ${formatAxisLabel(upAxis)} · ${hyd.speed_kn.toFixed(1)} kn`
        : !checksHaveRun
        ? "Checks not run"
        : checksAreStale
        ? "Checks stale"
        : hullPreflight?.blockers?.length
        ? `${hullPreflight.blockers.length} blocker(s)`
        : `${hullDet?.warnings?.length || 0} CAD advisory`;

    return (
      <div
        className="space-y-2.5"
        data-testid={`scoped-inspector-${scopedSubject}`}
        data-help-id={meta.helpTopicId}
        data-help-label={meta.title}
        onPointerDown={(e) => syncHelpEvent(e, meta.helpTopicId, meta.title)}
      >
        {/* Scoped Subject Header + Summary + Full View Toggle */}
        <div className="rounded-lg border border-sky-500/35 bg-[var(--bg-panel)] p-2.5 space-y-1.5 shadow-xs">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[12.5px] font-bold text-[var(--text-primary)]">{meta.title}</span>
                <ProvenanceBadge info={hullProv} compact />
              </div>
              <div className="text-[10.5px] text-[var(--text-secondary)] mt-0.5">{meta.subtitle}</div>
            </div>
            <HelpIconButton topicId={meta.helpTopicId} label={meta.title} />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-1.5 pt-1 border-t border-[var(--border-subtle)]/60">
            <span
              title={subjectSummaryChip}
              tabIndex={0}
              className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)] break-words max-w-full focus:whitespace-normal focus:outline-none focus:ring-1 focus:ring-sky-500"
            >
              {subjectSummaryChip}
            </span>
            {scopedSubject !== "appendages" && (
              <button
                type="button"
                onClick={() => setShowAllSections(true)}
                className="text-[10.5px] font-semibold text-sky-600 dark:text-sky-400 hover:underline shrink-0"
              >
                Show all Hull &amp; Domain sections
              </button>
            )}
          </div>
        </div>

        {/* Active Pending Edits / Validation Errors Banner */}
        {(Object.keys(pendingEdits).length > 0 || validationErrors.length > 0) && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 space-y-1 text-[10.5px]">
            {Object.values(pendingEdits).map((pe) => (
              <div key={pe.key} className="font-mono text-amber-800 dark:text-amber-300">
                Pending {pe.label}: {String(pe.applied)} → <strong>{String(pe.pending)}</strong>
              </div>
            ))}
            {validationErrors.map((ve, idx) => (
              <div key={idx} className="text-rose-600 dark:text-rose-400 font-semibold">
                • {ve.message}
              </div>
            ))}
          </div>
        )}

        {/* Subject 1: hull_surface */}
        {scopedSubject === "hull_surface" && (
          <div className="space-y-2.5">
            {/* CAD file/path & watertight status */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                  Source CAD File &amp; Watertightness
                </span>
                <span
                  className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold ${
                    prj.hull_loaded
                      ? prj.watertight
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/20 text-amber-800 dark:text-amber-300"
                      : "bg-slate-500/15 text-[var(--text-muted)]"
                  }`}
                >
                  {prj.hull_loaded ? (prj.watertight ? "Geometry Ready (Closed)" : "Open Surface") : "No Hull"}
                </span>
              </div>

              {prj.hull_path && <PathChip path={prj.hull_path} label="CAD" compact />}
              {prj.hull_name && (
                <div className="text-[10px] font-mono text-[var(--text-secondary)] break-all" title={prj.hull_path || prj.hull_name}>
                  File: <strong className="text-[var(--text-primary)]">{prj.hull_name}</strong>
                </div>
              )}

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={onOpenHullDialog}
                  className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 dark:hover:bg-sky-500 text-white text-[11px] font-semibold"
                >
                  <FolderOpen className="w-3.5 h-3.5" /> Open Hull CAD…
                </button>
                <button
                  type="button"
                  onClick={() => onReloadHull()}
                  title="Reload hull file from disk"
                  aria-label="Reload hull file from disk"
                  className="px-2 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px]"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={onCheckHull}
                  title="Verify solid watertightness / heal"
                  className="px-2 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold flex items-center gap-1"
                >
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" /> Check
                </button>
              </div>

              {hullDet?.check_summary && (
                <div className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-500/25 text-[10px] font-mono text-[var(--text-secondary)]">
                  {hullDet.check_summary}
                </div>
              )}
            </div>

            {/* Scale Ratio & CAD Origin */}
            {renderScaleAndOriginCard()}

            {renderSimulationModeCard()}

            {/* Source CAD Units (Advanced only to keep Quick focused; unit-change stale warning preserved) */}
            {!isGuided ? (
              renderCadUnitsReinterpretationCard()
            ) : (
              prj.hull_loaded && (
                <div className="px-2.5 py-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] ms-ref-stack text-[10px] text-[var(--text-muted)] leading-snug">
                  <span>
                    Source CAD units: <strong className="font-mono text-[var(--text-primary)]">{activeUnitObj.id}</strong>. Switch to <strong>Advanced</strong> to reinterpret raw CAD units or inspect individual B-Rep faces.
                  </span>
                  {onDetailModeChange && (
                    <div className="ms-ref-stack-actions">
                      <button
                        type="button"
                        onClick={() => onDetailModeChange("all")}
                        className="px-2 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-sky-700 dark:text-sky-300 font-semibold text-[10px]"
                      >
                        Switch to Advanced →
                      </button>
                    </div>
                  )}
                </div>
              )
            )}

            {/* Geometry & Import Readiness Checklist (avoids duplicating bottom Properties dimensions) */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2 text-[11px] shadow-xs">
              <div className="flex items-center justify-between">
                <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                  CAD &amp; Mesh Readiness Checklist
                </span>
                <span className="font-mono text-[9.5px] text-[var(--text-muted)]">
                  Dims in Properties strip ↓
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1 text-[10px] pt-0.5">
                <span className={prj.hull_loaded ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}>
                  {prj.hull_loaded ? "✓" : "○"} CAD Loaded
                </span>
                <span className={prj.watertight ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"}>
                  {prj.watertight ? "✓" : "!"} Watertight Solid
                </span>
                <span className={!collinearError ? "text-emerald-600 dark:text-emerald-400" : "text-rose-500"}>
                  {!collinearError ? "✓" : "✕"} Orthogonal Axes
                </span>
                <span className={(bnds?.hull_faces?.length || 0) > 0 ? "text-emerald-600 dark:text-emerald-400" : "text-[var(--text-muted)]"}>
                  {(bnds?.hull_faces?.length || 0) > 0 ? "✓" : "○"} {prj.n_faces || 0} B-Rep Faces
                </span>
              </div>
              {hullDet?.warnings && hullDet.warnings.length > 0 && (
                <div className="p-2 rounded bg-amber-500/10 border border-amber-500/35 text-amber-800 dark:text-amber-300 text-[10px] space-y-0.5">
                  {hullDet.warnings.map((w, i) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}
            </div>

            {/* B-Rep Boundary Faces */}
            {renderBrepFacesSection()}
          </div>
        )}

        {/* Subject 2: waterplane */}
        {scopedSubject === "waterplane" && renderWaterplaneControls()}

        {/* Subject 3: appendages */}
        {scopedSubject === "appendages" && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-xs">
            {renderAppendagesContent()}
          </div>
        )}

        {/* Subject 4: propeller */}
        {scopedSubject === "propeller" && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-xs">
            {renderPropellerSubjectContent()}
          </div>
        )}

        {/* Subject 5: flow_domain */}
        {scopedSubject === "flow_domain" && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 shadow-xs">
            {renderFlowDomainSubjectContent()}
          </div>
        )}

        {/* Subject 6: refinements */}
        {scopedSubject === "refinements" && renderRefinementsContent()}

        {/* Subject 7: flow_direction */}
        {scopedSubject === "flow_direction" && renderFlowDirectionContent()}

        {/* Subject 8: hull_checks */}
        {scopedSubject === "hull_checks" && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-2.5 text-[11px] shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-bold text-[var(--text-primary)]">Setup &amp; Geometry Checks</span>
                <span
                  className={`px-1.5 py-0.2 rounded font-mono text-[9.5px] font-bold border ${
                    checksRunning
                      ? "bg-sky-500/20 text-sky-800 dark:text-sky-300 border-sky-500/35"
                      : !checksHaveRun
                      ? "bg-slate-500/15 text-[var(--text-secondary)] border-dashed border-slate-400/60"
                      : checksAreStale
                      ? "bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/40"
                      : hullPreflight?.blockers?.length
                      ? "bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35"
                      : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35"
                  }`}
                >
                  {checksRunning
                    ? "Running…"
                    : !checksHaveRun
                    ? "Not Run (Pending)"
                    : checksAreStale
                    ? "Stale (Inputs Changed)"
                    : hullPreflight?.blockers?.length
                    ? "Issues Found"
                    : "Evaluated"}
                </span>
              </div>
              <span className="px-1.5 py-0.2 rounded bg-slate-500/12 text-[var(--text-muted)] font-mono text-[9.5px]">
                Unified View
              </span>
            </div>

            <div className="text-[10px] text-[var(--text-secondary)] leading-snug">
              <strong>Run Setup Checks</strong> invokes the same preflight suite as <strong>Check setup</strong> in the bottom <strong>Checks</strong> dock.{" "}
              <span className="font-mono">{prj.hull_loaded ? (prj.watertight ? "GEOM READY" : "GEOM OPEN") : "NO HULL"}</span> only indicates CAD state—never a clean check pass.
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={checksRunning}
                onClick={handleRunSetupChecksClick}
                className="ms-cta-execute py-1.5 px-2 rounded text-[10.5px] flex items-center justify-center gap-1"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>{checksRunning ? "Checking…" : "Run Setup Checks"}</span>
              </button>
              <button
                type="button"
                onClick={() => window.dispatchEvent(new CustomEvent("adriti-open-dock", { detail: { dock: "Checks" } }))}
                className="ms-cta-nav py-1.5 px-2 rounded text-[10.5px] flex items-center justify-center gap-1"
              >
                <span>Open Checks Dock</span>
                <ArrowRight className="w-3 h-3" />
              </button>
            </div>

            {hullDet?.check_summary && (
              <div className="p-2 rounded bg-emerald-500/10 border border-emerald-500/25 text-[10px] space-y-0.5">
                <div className="font-semibold text-[var(--text-primary)]">CAD Watertightness / Geometry Check:</div>
                <div className="font-mono">{hullDet.check_summary}</div>
              </div>
            )}

            {hullPreflight?.blockers && hullPreflight.blockers.length > 0 && (
              <div className="p-2 rounded bg-rose-500/10 border border-rose-500/35 text-rose-700 dark:text-rose-300 text-[10.5px] space-y-1">
                <div className="font-bold">Blockers ({hullPreflight.blockers.length}):</div>
                {hullPreflight.blockers.map((b, i) => (
                  <div key={i} className="flex items-center justify-between gap-1">
                    <span>• {b.message}</span>
                    {b.fix_subject && (
                      <button
                        type="button"
                        onClick={() => onSelectSubject?.(b.fix_subject!)}
                        className="text-[10px] font-bold underline shrink-0"
                      >
                        Fix →
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            {hullDet?.warnings && hullDet.warnings.length > 0 && (
              <div className="p-2 rounded bg-amber-500/10 border border-amber-500/35 text-amber-800 dark:text-amber-300 text-[10.5px] space-y-1">
                <div className="font-bold">CAD Orientation / Symmetry Advisories:</div>
                {hullDet.warnings.map((w, i) => (
                  <div key={i}>• {w}</div>
                ))}
              </div>
            )}

            <div className="space-y-1 pt-1 border-t border-[var(--border-subtle)]/60">
              <div className="text-[10px] font-bold uppercase text-[var(--text-muted)]">Jump to Setup Subject</div>
              <div className="flex flex-wrap gap-1">
                {(
                  [
                    ["hull_surface", "Hull Surface"],
                    ["waterplane", "Waterplane"],
                    ["propeller", "Propeller"],
                    ["flow_domain", "Flow Domain"],
                    ["refinements", "Refinements"],
                    ["flow_direction", "Flow Direction"],
                  ] as const
                ).map(([sub, lbl]) => (
                  <button
                    key={sub}
                    type="button"
                    onClick={() => onSelectSubject?.(sub)}
                    className="px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[10.5px] font-semibold"
                  >
                    {lbl} →
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  // FULL / BACKWARD-COMPATIBLE VIEW (when activeSubject is undefined / not scoped / Show all clicked)
  return (
    <div className="space-y-2.5">
      {showAllSections && activeSubject && (
        <div className="px-2.5 py-1.5 rounded-md border border-sky-500/35 bg-sky-500/10 flex items-center justify-between text-[10.5px]">
          <span className="font-semibold text-sky-800 dark:text-sky-300">Showing all Hull &amp; Domain sections</span>
          <button
            type="button"
            onClick={() => setShowAllSections(false)}
            className="font-bold text-sky-700 dark:text-sky-300 hover:underline"
          >
            Back to {HULL_SUBJECT_META[activeSubject]?.title || activeSubject}
          </button>
        </div>
      )}

      {/* Compact Scale & Units Banner */}
      {renderScaleAndOriginCard()}
      {renderCadUnitsReinterpretationCard()}
      {renderSimulationModeCard()}

      {/* 1. Essential Hull CAD, Design Draft & Trim */}
      <AccordionSection
        step="1"
        title="Hull & Draft Setup"
        summary={`T ${hyd.draft.toFixed(2)} m · ${formatAdaptiveDisp(dispTVal)} · ${prj.hull_name || "No hull"}`}
        helpTopicId="s1_hull_cad"
        helpText="Load STEP/IGES solids or STL/OBJ meshes, verify watertightness, and adjust design draft T, displacement, and trim."
        defaultOpen
      >
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onOpenHullDialog}
            className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-md bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 dark:hover:bg-sky-500 text-white text-[11.5px] font-semibold"
          >
            <FolderOpen className="w-3.5 h-3.5" /> Open Hull CAD…
          </button>
          <button
            type="button"
            onClick={() => onReloadHull()}
            title="Reload hull file from disk"
            aria-label="Reload hull file from disk"
            className="px-2 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11.5px]"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onCheckHull}
            title="Verify solid watertightness"
            className="px-2 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11.5px] font-semibold flex items-center gap-1"
          >
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" /> Check
          </button>
        </div>

        {hullDet?.check_summary && (
          <div className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-500/25 text-[10px] font-mono text-[var(--text-secondary)]">
            {hullDet.check_summary}
          </div>
        )}

        {renderWaterplaneControls()}

        {/* Axes & B-Rep */}
        <details className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)]/60 text-[11px]">
          <summary className="cursor-pointer list-none px-2.5 py-1.5 font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center justify-between select-none">
            <span>+ CAD Axes Triad &amp; B-Rep Face Groups</span>
            <span className="text-[10px] font-mono text-[var(--text-muted)]">▾</span>
          </summary>
          <div className="p-2.5 pt-1.5 border-t border-[var(--border-subtle)]/60 space-y-2">
            {renderFlowDirectionContent()}
            {renderBrepFacesSection()}
          </div>
        </details>
      </AccordionSection>

      {/* 2. Naval Appendages & Roll-Damping Surfaces */}
      <AccordionSection
        step="2"
        title="Appendages & Stabilizers"
        summary={
          appEnabledExplicit
            ? `+${Number(appCfg.R_app_pct_of_bare ?? 0).toFixed(1)}% R_T · Shadow: ${wakeShadowText}`
            : "Bare Hull"
        }
        helpTopicId="s1_naval_appendages"
        helpText="Configure hull appendages (struts, shafts, bossings, bilge keels, skeg, rudders, and active fin stabilizers) for ITTC (1+k2) appendage drag, β_scale extrapolation, stern wake shadow, and Stage 5 roll damping B_44."
        defaultOpen={false}
      >
        {renderAppendagesContent()}
      </AccordionSection>

      {/* 3. Domain Presets, BOI Shapes & Propeller Disk */}
      {!isGuided && (
        <AccordionSection
          step="3"
          title="CFD Tank & BOI Zones"
          summary={`${prj.symmetry_mode.toUpperCase()} · ${bois.length} BOIs`}
          helpTopicId="s1_domain_bois"
          helpText="Configure Workshop/ITTC domain presets, all 5 domain clearances, Box/Cylinder/Kelvin-Wedge BOI refinement volumes, boundary types, and stern actuator-disk placement."
          defaultOpen={false}
          forceOpen={inspectedForceSection === "domain"}
        >
          {renderFlowDomainSubjectContent()}

          <div className="pt-2 border-t border-[var(--border-subtle)]/60">
            {renderPropellerSubjectContent()}
          </div>
        </AccordionSection>
      )}

      {/* 4. Mesh Quality, Prism y+ Calculator, VOF Adaption, Numerical Beach & GCI */}
      <AccordionSection
        step={isGuided ? "3" : "4"}
        title="Mesh Sizing & y+ Prisms"
        summary={`${(meshDet?.quality || "medium").toUpperCase()} · y+ ${hyd.prism?.target_yplus ?? 50}`}
        helpTopicId="s1_mesh_yplus_gci"
        helpText="Full v1 mesh sizing control: Coarse/Medium/Fine presets, 9 base sizes, automatic recommended y+ prism calculator, live 3D Pre-Mesh Sizing Preview before meshing, and 3-level ITTC GCI study."
        defaultOpen={false}
        forceOpen={inspectedForceSection === "mesh"}
      >
        {renderRefinementsContent()}

        <ExpertDrawer title="All 9 Base Sizes, Free-Surface Prisms & Cores" helpTopicId="s1_mesh_advanced_gci" expertMode={expertMode}>
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput
              label="Surface Min Size"
              value={Number(meshCfg.min_size ?? 0.002)}
              step={0.001}
              min={0.00001}
              unit="m"
              onChange={(v) => onUpdateDomain({ mesh: { min_size: v } })}
            />
            <MicroNumberInput
              label="Surface Max Size"
              value={Number(meshCfg.max_size ?? 0.25)}
              step={0.02}
              min={0.001}
              unit="m"
              onChange={(v) => onUpdateDomain({ mesh: { max_size: v } })}
            />
            <MicroNumberInput
              label="Hull Face Size"
              value={Number(meshCfg.face_size_ship ?? 0.015)}
              step={0.002}
              min={0.0001}
              unit="m"
              onChange={(v) => onUpdateDomain({ mesh: { face_size_ship: v } })}
            />
            <MicroNumberInput
              label="Default BOI Size"
              value={Number(meshCfg.boi_size ?? 0.03)}
              step={0.005}
              min={0.0005}
              unit="m"
              onChange={(v) => onUpdateDomain({ mesh: { boi_size: v } })}
            />
            <MicroNumberInput
              label="FS Prism First Height"
              value={Number(meshCfg.prism_first_height ?? 0.002)}
              step={0.0005}
              min={0.00001}
              unit="m"
              onChange={(v) => onUpdateDomain({ mesh: { prism_first_height: v } })}
            />
            <MicroNumberInput
              label="FS Prism Layers"
              value={Number(meshCfg.prism_layers ?? 12)}
              step={2}
              min={1}
              max={200}
              onChange={(v) => onUpdateDomain({ mesh: { prism_layers: Math.round(v) } })}
            />
            <MicroNumberInput
              label="FS Prism Growth"
              value={Number(meshCfg.prism_growth ?? 1.2)}
              step={0.02}
              min={1.01}
              max={2.0}
              onChange={(v) => onUpdateDomain({ mesh: { prism_growth: v } })}
            />
            <MicroNumberInput
              label="Volume Growth Rate"
              value={Number(meshCfg.growth_rate ?? 1.2)}
              step={0.02}
              min={1.01}
              max={2.0}
              onChange={(v) => onUpdateDomain({ mesh: { growth_rate: v } })}
            />
            <MicroNumberInput
              label="Curvature Angle"
              value={Number(meshCfg.curvature_normal_angle ?? 12)}
              step={1}
              min={2}
              max={90}
              unit="°"
              onChange={(v) => onUpdateDomain({ mesh: { curvature_normal_angle: v } })}
            />
            <MicroNumberInput
              label="Meshing Processes"
              value={Number(meshCfg.processor_count ?? 8)}
              step={2}
              min={1}
              max={256}
              onChange={(v) => onUpdateDomain({ mesh: { processor_count: Math.round(v) } })}
            />
          </div>

          <MicroToggle
            label="Scale Base Sizes with LWL / 3.014 m"
            checked={meshCfg.scale_with_length !== false}
            onChange={(on) => onUpdateDomain({ mesh: { scale_with_length: on } })}
          />
          <MicroToggle
            label="Imprint Midplane Finer Band (Half Domain)"
            checked={meshCfg.midplane_finer !== false}
            disabled={prj.symmetry_mode === "full"}
            onChange={(on) => onUpdateDomain({ mesh: { midplane_finer: on } })}
          />
          <MicroToggle
            label="Grow Hull Boundary-Layer Prisms"
            checked={hpCfg.enabled !== false}
            onChange={(on) => onUpdateDomain({ mesh: { hull_prisms: { enabled: on } } })}
          />
          <MicroToggle
            label="Keep Exact Target y+ (Lock Across Quality)"
            checked={String(hpCfg.target_mode || "auto") === "exact"}
            onChange={(on) => onUpdateDomain({ mesh: { hull_prisms: { target_mode: on ? "exact" : "auto" } } })}
          />
          <div className="grid grid-cols-2 gap-2">
            <MicroNumberInput
              label="Hull Prism Growth"
              value={Number(hpCfg.growth ?? 1.2)}
              step={0.02}
              min={1.01}
              max={2.0}
              onChange={(v) => onUpdateDomain({ mesh: { hull_prisms: { growth: v } } })}
            />
            <MicroNumberInput
              label="First Height Override (0=y+)"
              value={Number(hpCfg.first_height ? hpCfg.first_height * 1000 : 0)}
              step={0.05}
              min={0}
              unit="mm"
              onChange={(v) => onUpdateDomain({ mesh: { hull_prisms: { first_height: v > 0 ? v / 1000 : null } } })}
            />
          </div>
        </ExpertDrawer>

        <ExpertDrawer
          title="VOF Interface Adaption, Beach & GCI Study"
          helpTopicId="s1_mesh_advanced_gci"
          expertMode={expertMode}
          summary={nbCfg.enabled !== false ? `Beach ${nbCfg.wavelengths ?? 2}λ` : "Beach off"}
        >
          <MicroToggle
            label="Steady VOF Interface Mesh Adaption"
            checked={Boolean(iaCfg.enabled)}
            onChange={(on) => onUpdateDomain({ mesh: { interface_adaption: { enabled: on } } })}
          />
          {iaCfg.enabled && (
            <div className="grid grid-cols-2 gap-2">
              <MicroNumberInput
                label="Every N Iterations"
                value={Number(iaCfg.frequency ?? 100)}
                step={25}
                min={5}
                onChange={(v) => onUpdateDomain({ mesh: { interface_adaption: { frequency: Math.round(v) } } })}
              />
              <MicroNumberInput
                label="Max Refine Level"
                value={Number(iaCfg.max_level ?? 2)}
                step={1}
                min={1}
                max={4}
                onChange={(v) => onUpdateDomain({ mesh: { interface_adaption: { max_level: Math.round(v) } } })}
              />
              <MicroNumberInput
                label="Min Cell Length (0=Auto)"
                value={Number(iaCfg.min_cell_length ? iaCfg.min_cell_length * 1000 : 0)}
                step={0.5}
                min={0}
                unit="mm"
                onChange={(v) =>
                  onUpdateDomain({ mesh: { interface_adaption: { min_cell_length: v > 0 ? v / 1000 : null } } })
                }
              />
              <MicroNumberInput
                label="Freeze After Iter (0=Never)"
                value={Number(iaCfg.stop_after_iteration ?? 0)}
                step={100}
                min={0}
                onChange={(v) =>
                  onUpdateDomain({ mesh: { interface_adaption: { stop_after_iteration: v > 0 ? Math.round(v) : null } } })
                }
              />
            </div>
          )}

          <MicroToggle
            label="Outlet Numerical Wave-Damping Beach"
            checked={nbCfg.enabled !== false}
            onChange={(on) => onUpdateDomain({ mesh: { numerical_beach: { enabled: on } } })}
          />
          {nbCfg.enabled !== false && (
            <MicroNumberInput
              label="Beach Length [Kelvin Wavelengths]"
              value={Number(nbCfg.wavelengths ?? 2.0)}
              step={0.25}
              min={0.5}
              max={5.0}
              unit="×λ"
              onChange={(v) => onUpdateDomain({ mesh: { numerical_beach: { wavelengths: v } } })}
            />
          )}

          <div className="pt-1 border-t border-[var(--border-subtle)]/50 space-y-1.5">
            <div className="text-[10.5px] font-bold uppercase text-[var(--text-muted)]">ITTC 3-Grid GCI Refinement Study</div>
            {(meshDet?.refinement_rows || []).map((r) => (
              <div key={r.name} className="flex items-center justify-between text-[11px] font-mono">
                <label className="flex items-center gap-1.5 cursor-pointer capitalize">
                  <input
                    type="checkbox"
                    checked={r.enabled}
                    onChange={(e) => {
                      const curLevels: Record<string, number> = {};
                      const runLvls: string[] = [];
                      for (const row of meshDet?.refinement_rows || []) {
                        curLevels[row.name] = row.factor;
                        const on = row.name === r.name ? e.target.checked : row.enabled;
                        if (on) runLvls.push(row.name);
                      }
                      onUpdateDomain({ mesh: { refinement: { levels: curLevels, run_levels: runLvls } } });
                    }}
                    className="accent-sky-600"
                  />
                  <span>{r.name}</span>
                </label>
                <span>×{r.factor}</span>
              </div>
            ))}
            <button
              type="button"
              onClick={() => onRunStages(["hydro", "check", "geometry", "refine", "report"])}
              className="w-full py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px]"
            >
              Run 3-Level GCI Refinement Study
            </button>
          </div>
        </ExpertDrawer>
      </AccordionSection>

      {onNavigateStudio && (
        <button
          type="button"
          onClick={() => onNavigateStudio("cfd")}
          className="ms-cta-nav is-primary-nav w-full py-2 px-3 rounded-md text-[11.5px] flex items-center justify-center gap-1.5 shadow-xs"
        >
          <span>Continue to 2 · Resistance</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );
};

function formatCellCount(n?: number): string {
  const v = Number(n || 0);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 10_000) return `${Math.round(v / 1000).toLocaleString()}k`;
  return v.toLocaleString();
}

const CellBudgetBreakdownCard: React.FC<{
  budget: CellBudgetData;
  compact?: boolean;
  onClose?: () => void;
}> = ({ budget, compact = false, onClose }) => {
  const tot = Math.max(Number(budget.total || 0), 1);
  const parts = [
    { key: "boi", label: "BOI Volumes", count: Number(budget.boi || 0), color: "#f59e0b" },
    { key: "fs", label: "Free-Surface Prisms", count: Number(budget.free_surface_prisms || 0), color: "#0ea5e9" },
    { key: "hp", label: "Hull BL Prisms", count: Number(budget.hull_prisms || 0), color: "#10b981" },
    { key: "core", label: "Hexcore Far-Field", count: Number(budget.core || 0), color: "#6366f1" },
  ];

  return (
    <div className="rounded-lg border border-emerald-500/45 bg-[var(--bg-panel)] p-2.5 shadow-sm space-y-2 text-[11px]">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-bold text-[12px] text-[var(--text-primary)]">
          <Calculator className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
          <span>Est. Poly-Hexcore Mesh: ~{formatCellCount(budget.total)} cells</span>
        </div>
        {onClose ? (
          <button
            type="button"
            onClick={onClose}
            className="text-[10px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            Hide
          </button>
        ) : (
          <span className="text-[10px] font-mono text-emerald-600 dark:text-emerald-400">
            Fluent {budget.calibration ?? 1.5}× Calibrated
          </span>
        )}
      </div>

      {/* Stacked Proportional Cell Bar */}
      <div className="w-full h-2.5 rounded-full overflow-hidden flex bg-[var(--bg-card)] border border-[var(--border-subtle)]">
        {parts.map((p) => {
          const pct = Math.max(0, (100 * p.count) / tot);
          if (pct < 0.5) return null;
          return (
            <div
              key={p.key}
              title={`${p.label}: ${p.count.toLocaleString()} cells (${pct.toFixed(0)}%)`}
              style={{ width: `${pct}%`, backgroundColor: p.color }}
            />
          );
        })}
      </div>

      {/* 4-Zone Breakdown */}
      <div className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[10.5px]">
        {parts.map((p) => (
          <div key={p.key} className="flex items-center justify-between gap-1">
            <span className="flex items-center gap-1 truncate text-[var(--text-secondary)]">
              <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: p.color }} />
              <span className="truncate font-sans">{p.label}</span>
            </span>
            <span className="font-semibold text-[var(--text-primary)]">{formatCellCount(p.count)}</span>
          </div>
        ))}
      </div>

      {/* RAM & NVIDIA RTX GPU VRAM Readiness */}
      <div className="pt-1.5 border-t border-[var(--border-subtle)]/60 flex flex-wrap items-center justify-between gap-1.5 text-[10.5px] font-mono">
        <span>RAM: ~{Number(budget.memory_gb || 0).toFixed(1)} GB</span>
        <span className="flex items-center gap-1">
          <Cpu className="w-3 h-3 text-amber-500" />
          <span>GPU DP: ~{Number(budget.vram_dp_gb || 0).toFixed(1)} GB</span>
          {budget.gpu_vram_avail_gb ? (
            <span
              className={`px-1.5 py-0.2 rounded font-bold text-[9.5px] ${
                budget.gpu_fits
                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  : "bg-amber-500/20 text-amber-700 dark:text-amber-300"
              }`}
            >
              {budget.gpu_fits ? `Fits ${budget.gpu_vram_avail_gb}GB ✓` : `> ${budget.gpu_vram_avail_gb}GB (CPU MPI)`}
            </span>
          ) : null}
        </span>
      </div>

      {/* 3-Grid ITTC GCI Preview */}
      {!compact && budget.gci_levels && (
        <div className="pt-1.5 border-t border-[var(--border-subtle)]/60 grid grid-cols-3 gap-1.5 text-center font-mono text-[10px]">
          <div className="p-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
            <div className="text-[var(--text-muted)] font-sans">GCI Coarse</div>
            <div className="font-bold text-[var(--text-primary)]">{formatCellCount(budget.gci_levels.coarse)}</div>
          </div>
          <div className="p-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
            <div className="text-[var(--text-muted)] font-sans">GCI Medium</div>
            <div className="font-bold text-[var(--text-primary)]">{formatCellCount(budget.gci_levels.medium)}</div>
          </div>
          <div className="p-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)]">
            <div className="text-[var(--text-muted)] font-sans">GCI Fine</div>
            <div className="font-bold text-[var(--text-primary)]">{formatCellCount(budget.gci_levels.fine)}</div>
          </div>
        </div>
      )}
    </div>
  );
};

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

export const HullDomainAnalytics: React.FC<{
  state: StudioState;
  expertMode: boolean;
  uiTier?: UiComplexityTier;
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
  onUpdateCommercial?: (patch: Record<string, any>) => Promise<void>;
  layoutMode?: "split" | "3d_focus" | "quad_analytics";
  checks?: Array<Record<string, any>> | null;
  onNavigateStudio?: (s: StudioId) => void;
  onOpenAutoPilot?: () => void;
}> = ({
  state,
  expertMode,
  uiTier = expertMode ? "expert" : "standard",
  activeSubject,
  onUpdateCommercial,
  layoutMode = "split",
  checks = null,
  onNavigateStudio,
}) => {
  const [subTab, setSubTab] = useState<"hydro" | "curves" | "features" | "mesh">(
    activeSubject === "refinements" ? "mesh" : "hydro"
  );
  const [curveView, setCurveView] = useState<"sac" | "gz" | "holtrop">("sac");
  const hyd = state.hydro;
  const s = hyd.summary || {};
  const hullDet = state.hull_details;
  const meshDet = state.mesh_details;
  const hCurves = hyd.curves;

  useEffect(() => {
    if (activeSubject === "refinements") {
      setSubTab("mesh");
    } else if (activeSubject === "waterplane") {
      setSubTab("curves");
    }
  }, [activeSubject]);

  useEffect(() => {
    const onFocusMesh = () => setSubTab("mesh");
    window.addEventListener("adriti-focus-mesh-tab", onFocusMesh);
    return () => window.removeEventListener("adriti-focus-mesh-tab", onFocusMesh);
  }, []);

  const dispTVal = Number(s["Displacement [t]"] || 0);
  const tiles: ScorecardTile[] = [
    {
      id: "lwl",
      label: "Waterline Length LWL",
      value: `${Number(s["LWL [m]"] || 0).toFixed(3)} m`,
      sub: `BWL ${Number(s["BWL [m]"] || 0).toFixed(3)}m · T ${hyd.draft.toFixed(3)}m`,
      tone: "good",
    },
    {
      id: "disp",
      label: "Displacement Δ",
      value: formatAdaptiveDisp(dispTVal),
      sub: `∇ = ${Number(s["Volume [m³]"] || 0).toFixed(4)} m³`,
      tone: "good",
    },
    {
      id: "wsa",
      label: "Wetted Surface WSA",
      value: `${Number(s["WSA [m²]"] || 0).toFixed(3)} m²`,
      sub: `AWP = ${Number(s["AWP [m²]"] || 0).toFixed(3)} m²`,
      tone: "good",
    },
    {
      id: "cb",
      label: "Form Coefficients",
      value: `CB ${Number(s["CB"] || 0).toFixed(3)}`,
      sub: `CP ${Number(s["CP"] || 0).toFixed(3)} · CM ${Number(s["CM"] || 0).toFixed(3)}`,
      tone: "good",
    },
    {
      id: "fn",
      label: "Froude & Reynolds",
      value: `Fn ${hyd.froude.toFixed(3)}`,
      sub: `Re ${hyd.reynolds.toExponential(2)}`,
      tone: hyd.froude <= 0.55 ? "good" : "warn",
    },
    {
      id: "prism",
      label: "Boundary-Layer Prism",
      value: hyd.prism ? `y₁ ${hyd.prism.first_height_mm.toFixed(3)} mm` : "Auto",
      sub: hyd.prism ? `y+ ${hyd.prism.target_yplus} · ${hyd.prism.n_layers} layers` : "Load hull",
      tone: "good",
    },
  ];

  const hc = hyd.holtrop_curve || [];

  if (layoutMode === "quad_analytics") {
    return (
      <div className="h-full overflow-y-auto p-3 space-y-3">
        <ScorecardGrid tiles={tiles} />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div className="h-[265px]">
            {hc.length > 1 ? (
              <MultiCurveChart
                title="Holtrop–Mennen (1984) Baseline Resistance R_T(V)"
                xLabel="Speed [knots]"
                yLabel="Total Resistance R_T [N]"
                xValues={hc.map((p) => p.speed_kn)}
                series={[{ name: "R_T [N]", values: hc.map((p) => p.R_T_N), color: "#0284c7" }]}
              />
            ) : (
              <div className="h-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] flex items-center justify-center text-[12px] text-[var(--text-muted)]">
                Load a hull to compute Holtrop–Mennen R_T(V)
              </div>
            )}
          </div>
          <div className="h-[265px]">
            {hc.length > 1 ? (
              <MultiCurveChart
                title="Effective Tow Power P_E(V) vs Speed"
                xLabel="Speed [knots]"
                yLabel="Effective Power P_E [W]"
                xValues={hc.map((p) => p.speed_kn)}
                series={[{ name: "P_E [W]", values: hc.map((p) => p.P_E_W), color: "#0d9488" }]}
              />
            ) : null}
          </div>
          <div className="h-[265px]">
            {hCurves?.available && hCurves.draft_m && hCurves.disp_kg ? (
              <MultiCurveChart
                title="Hydrostatic Displacement vs Draught T"
                xLabel="Draught T [m]"
                yLabel="Displacement [kg]"
                xValues={hCurves.draft_m}
                series={[{ name: "Δ [kg]", values: hCurves.disp_kg, color: "#d97706" }]}
                markerPoint={{ x: hyd.draft, y: Number(s["Displacement [t]"] || 0) * 1000, label: `Design T=${hyd.draft.toFixed(3)}m` }}
              />
            ) : null}
          </div>
          <div className="h-[265px]">
            {hCurves?.available && hCurves.heel_deg?.length && hCurves.gz_m?.length ? (
              <MultiCurveChart
                title={`Fixed-trim GZ(φ) · GM = ${hCurves.gm_m?.toFixed(3) ?? "—"} m`}
                xLabel="Heel Angle φ [deg]"
                yLabel="Righting Arm GZ [m]"
                xValues={hCurves.heel_deg}
                series={[{ name: "GZ [m]", values: hCurves.gz_m, color: "#10b981" }]}
              />
            ) : null}
          </div>
        </div>
      </div>
    );
  }

  const s1TabHelp: Record<"hydro" | "curves" | "features" | "mesh", [string, string]> = {
    hydro: ["s1_analytics_hydro", "Right Dock · Hull Summary"],
    curves: ["s1_waterline_stability", "Right Dock · Hydrostatic & Stability Curves"],
    features: ["s1_analytics_features", "Right Dock · Hull Features"],
    mesh: ["s1_analytics_mesh", "Right Dock · Mesh & y+"],
  };

  const lwlM = Number(s["LWL [m]"] || 0);
  const bwlM = Number(s["BWL [m]"] || 0);
  const dispT = Number(s["Displacement [t]"] || 0);
  const volM3 = Number(s["Volume [m³]"] || 0);
  const wsaM2 = Number(s["WSA [m²]"] || 0);
  const cbVal = Number(s["CB"] || 0);
  const cpVal = Number(s["CP"] || 0);
  const stability = state.commercial?.hull_qualification?.pillars?.quality_gate;
  const gmVal = stability?.gm_ship_m;
  const imoGmOk = stability?.imo_gm_compliant === true;
  const designHoltrop =
    hc.length > 0
      ? hc.reduce((best, p) => (Math.abs(p.speed_kn - hyd.speed_kn) < Math.abs(best.speed_kn - hyd.speed_kn) ? p : best), hc[0])
      : null;
  const warnCount = (checks || []).filter((c) => {
    const lvl = String(c.level || c.status || "ok").toLowerCase();
    return lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
  }).length;

  return (
    <div
      data-help-id={s1TabHelp[subTab][0]}
      data-help-label={s1TabHelp[subTab][1]}
      onPointerDown={(e) => {
        const [tid, lbl] = s1TabHelp[subTab];
        syncHelpEvent(e, tid, lbl);
      }}
      className="h-full flex flex-col overflow-hidden studio-pane"
    >
      <div className="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11.5px] font-bold text-[var(--text-secondary)]">
            Hull &amp; Stability
          </span>
          <ProvenanceBadge info={resolveStageProvenance(state, "hull")} compact />
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-card)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[11px] font-semibold">
            {(
              [
                { id: "hydro", label: "Summary" },
                { id: "curves", label: "Curves" },
                { id: "features", label: "Features" },
                { id: "mesh", label: "Mesh & y+" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onPointerDown={(e) => {
                  const [tid, lbl] = s1TabHelp[t.id];
                  syncHelpEvent(e, tid, lbl);
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  setSubTab(t.id);
                  const [tid, lbl] = s1TabHelp[t.id];
                  syncHelpPanel(tid, lbl);
                }}
                className={`px-2 py-0.5 rounded ${
                  subTab === t.id
                    ? "bg-adriti-navy text-white dark:bg-sky-600"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
          <HelpIconButton topicId={s1TabHelp[subTab][0]} label={s1TabHelp[subTab][1]} />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {subTab === "hydro" && (
          <div className="space-y-3" data-testid="hull-clean-summary">
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-xs flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[12.5px] font-bold text-[var(--text-primary)] truncate">
                    {state.project.hull_name || "Hull Geometry"}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                    {state.project.hull_loaded ? "GEOMETRY READY" : "LOAD HULL"}
                  </span>
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)]">
                  {state.commercial?.scale_regime?.mode === "full_scale"
                    ? `1:1 Full-Scale Ship · Seawater ${(hyd.rho ?? 1025).toFixed(0)} kg/m³`
                    : `Model Scale (1:${state.commercial?.scale_regime?.design_scale_ratio ?? state.project.scale_ratio})`}
                </div>
              </div>
              {onNavigateStudio && (
                <button
                  type="button"
                  onClick={() => onNavigateStudio("cfd")}
                  className="ms-cta-nav px-2.5 py-1 rounded-md text-[10.5px] flex items-center gap-1 shadow-xs shrink-0"
                >
                  <span>2 · Resistance</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>

            <div data-testid="hull-plain-kpi-grid" className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Hull Dimensions
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                    LWL
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {lwlM >= 10 ? `${lwlM.toFixed(1)} m` : `${lwlM.toFixed(3)} m`}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  Beam {bwlM.toFixed(2)} m · Draft {hyd.draft.toFixed(2)} m
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Displacement &amp; Form
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono text-[9.5px] font-bold">
                    C_B {cbVal.toFixed(3)}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {formatAdaptiveDisp(dispT)}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  Vol {volM3 >= 100 ? volM3.toFixed(0) : volM3.toFixed(3)} m³ · C_P {cpVal.toFixed(3)}
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Intact Stability (GM)
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-mono text-[9.5px] font-bold ${
                      imoGmOk
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {stability?.status ?? "Unknown"}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {gmVal != null ? `${gmVal.toFixed(2)} m` : "—"}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)] font-mono">
                  Wetted Area {wsaM2 >= 100 ? wsaM2.toFixed(1) : wsaM2.toFixed(3)} m² · Trim {hyd.trim_deg.toFixed(1)}°
                </div>
              </div>

              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 space-y-1 shadow-xs">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-muted)]">
                    Baseline Drag Estimate
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 font-mono text-[9.5px] font-bold">
                    Fn {hyd.froude.toFixed(3)}
                  </span>
                </div>
                <div className="text-[17px] font-black font-mono text-[var(--text-primary)]">
                  {designHoltrop
                    ? designHoltrop.R_T_N >= 1000
                      ? `${(designHoltrop.R_T_N / 1000).toFixed(1)} kN`
                      : `${designHoltrop.R_T_N.toFixed(1)} N`
                    : `${hyd.speed_kn.toFixed(1)} kn`}
                </div>
                <div className="text-[10.5px] text-[var(--text-secondary)]">
                  {hyd.speed_kn.toFixed(1)} kn design speed · Holtrop–Mennen reference (T1 Empirical)
                </div>
              </div>
            </div>

            <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
              <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                <span>Hydrostatic Particulars &amp; Stability Table</span>
                <span className="font-mono text-[10px] text-[var(--text-muted)]">
                  {Object.keys(s).length} metrics ▾
                </span>
              </summary>
              <div className="p-3 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-3">
                <div
                  data-help-id="s1_analytics_hydro"
                  data-help-label="Hydrostatic Particulars & Form Coefficients"
                  className="divide-y divide-[var(--border-subtle)]/50 text-[11px]"
                >
                  {Object.entries(s)
                    .slice(0, expertMode ? 30 : 14)
                    .map(([k, v]) => (
                      <div key={k} className="flex justify-between py-1 gap-2">
                        <span className="text-[var(--text-muted)]">{k}</span>
                        <span className="font-mono tabular-nums font-medium text-[var(--text-primary)] text-right">{String(v)}</span>
                      </div>
                    ))}
                </div>
                <div
                  data-help-id="s1_waterline_stability"
                  data-help-label="Intact Stability & Equilibrium"
                  className="pt-2 border-t border-[var(--border-subtle)] divide-y divide-[var(--border-subtle)]/50 text-[11px]"
                >
                  {hyd.stability_rows.map((r) => (
                    <div key={r.metric} className="flex justify-between py-1 gap-2">
                      <span className="text-[var(--text-muted)] truncate">{r.metric}</span>
                      <span className="font-mono tabular-nums font-medium text-[var(--text-primary)] text-right">{r.value}</span>
                    </div>
                  ))}
                </div>
                {hyd.stability_warnings?.length > 0 && (
                  <div className="p-2 rounded bg-amber-500/10 border border-amber-500/30 text-[11px] text-amber-700 dark:text-amber-300">
                    {hyd.stability_warnings.join(" · ")}
                  </div>
                )}
              </div>
            </details>

            {onUpdateCommercial && (
              <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                  <span>Resistance and stability basis</span>
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                    {state.commercial?.hull_qualification?.grade_label ?? "View basis"} ▾
                  </span>
                </summary>
                <div className="p-2.5 border-t border-[var(--border-subtle)]/70">
                  <HullCommercialQualificationCard
                    state={state}
                    uiTier={uiTier}
                    stageScope="bare_hull"
                    onNavigateSelfProp={onNavigateStudio ? () => onNavigateStudio("selfprop") : undefined}
                    onUpdateCommercial={onUpdateCommercial}
                  />
                </div>
              </details>
            )}

            {checks && checks.length > 0 && (
              <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-xs">
                <summary className="cursor-pointer list-none px-3 py-2.5 flex items-center justify-between gap-2 text-[11.5px] font-bold text-[var(--text-primary)] select-none">
                  <span>ITTC &amp; Mesh Preflight Checks ({checks.length})</span>
                  <span
                    className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                      warnCount === 0
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {warnCount === 0 ? "All Passed ✓ ▾" : `${warnCount} Advisory ▾`}
                  </span>
                </summary>
                <div className="px-3 pb-3 pt-1.5 border-t border-[var(--border-subtle)]/70 space-y-1 max-h-48 overflow-y-auto">
                  {checks.map((c, idx) => {
                    const lvl = String(c.level || c.status || "ok").toLowerCase();
                    const isWarn = lvl.includes("warn") || lvl.includes("fail") || lvl.includes("err");
                    return (
                      <div key={idx} className="flex items-start gap-2 p-1.5 rounded bg-[var(--bg-card)] text-[11px]">
                        {isWarn ? (
                          <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-500" />
                        ) : (
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5 text-emerald-500" />
                        )}
                        <div>
                          <span className="font-semibold">{c.title || c.name || "Check"}: </span>
                          <span className="text-[var(--text-secondary)]">{c.detail || c.message || ""}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </details>
            )}
          </div>
        )}

        {subTab === "curves" && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-1 bg-[var(--bg-panel)] p-1 rounded-lg border border-[var(--border-subtle)] text-[11px] font-semibold">
              {(
                [
                  { id: "sac", label: "Sectional Area A(x)" },
                  { id: "gz", label: "Stability GZ(φ)" },
                  { id: "holtrop", label: "Speed–Drag Baseline" },
                ] as const
              ).map((cv) => (
                <button
                  key={cv.id}
                  type="button"
                  onClick={() => setCurveView(cv.id)}
                  className={`flex-1 py-1 px-2 rounded transition-colors whitespace-nowrap ${
                    curveView === cv.id
                      ? "bg-adriti-navy text-white dark:bg-sky-600 shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {cv.label}
                </button>
              ))}
            </div>

            {curveView === "sac" &&
              (hCurves?.available && hCurves.sac_x_norm && hCurves.sac_area_m2 && hCurves.sac_x_norm.length > 2 ? (
                <div className="h-[290px]">
                  <MultiCurveChart
                    title={`Sectional Area A(x) · A_M = ${hCurves.am_m2?.toFixed(1) ?? "—"} m² · LCB ${((hCurves.lcb_norm ?? 0) * 100).toFixed(1)}%`}
                    xLabel="Normalized Station x / LWL (-0.5 .. +0.5)"
                    yLabel="Submerged Section Area A_x [m²]"
                    helpTopicId="s1_analytics_hydro"
                    xValues={hCurves.sac_x_norm}
                    series={[{ name: "A_x [m²]", values: hCurves.sac_area_m2, color: "#0d9488" }]}
                  />
                </div>
              ) : (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                  Load a hull geometry to inspect its longitudinal sectional area distribution.
                </div>
              ))}

            {curveView === "gz" &&
              (hCurves?.available && hCurves.heel_deg?.length && hCurves.gz_m?.length && hCurves.heel_deg.length > 2 ? (
                <div className="h-[290px]">
                  <MultiCurveChart
                    title={`Fixed-trim GZ(φ) · GM_T = ${hCurves.gm_m?.toFixed(2) ?? "—"} m`}
                    xLabel="Heel Angle φ [deg]"
                    yLabel="Righting Arm GZ [m]"
                    helpTopicId="s1_waterline_stability"
                    xValues={hCurves.heel_deg}
                    referenceLines={[
                      ...(lwlM >= 24
                        ? [{ axis: "y" as const, value: 0.2, label: "IMO IS Code GZ ≥ 0.20 m", color: "#f59e0b" }]
                        : []),
                      { axis: "x" as const, value: 25.0, label: "φ = 25°", color: "#64748b" },
                    ]}
                    series={[{ name: "GZ [m]", values: hCurves.gz_m, color: "#10b981" }]}
                  />
                </div>
              ) : (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                  Use a closed hull with a known KG and a matching loading condition to preview GZ.
                </div>
              ))}

            {curveView === "holtrop" &&
              (hc.length > 1 ? (
                <div className="h-[290px]">
                  <MultiCurveChart
                    title="Holtrop–Mennen (1984) Baseline Speed–Resistance Curve"
                    xLabel="Speed V [knots]"
                    yLabel="Total Resistance R_T [N]"
                    helpTopicId="th_hydro_holtrop"
                    xValues={hc.map((p) => p.speed_kn)}
                    series={[{ name: "R_T [N]", values: hc.map((p) => p.R_T_N), color: "#0284c7" }]}
                  />
                </div>
              ) : (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-6 text-center text-[12px] text-[var(--text-muted)]">
                  Load a hull geometry to compute the baseline speed–resistance curve.
                </div>
              ))}
          </div>
        )}

        {subTab === "features" && (
          <div className="space-y-3">
            {hullDet?.warnings && hullDet.warnings.length > 0 && (
              <div className="p-2.5 rounded-lg bg-amber-500/15 border border-amber-500/40 text-[11.5px] font-semibold text-amber-800 dark:text-amber-200">
                {hullDet.warnings.join(" ")}
              </div>
            )}

            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm">
              <div className="text-[12px] font-bold mb-2">Detected Naval-Architectural Hull Features</div>
              <div className="divide-y divide-[var(--border-subtle)]/50 text-[11.5px]">
                {(hullDet?.detected_features || []).map((r) => (
                  <div key={r.metric} className="flex justify-between gap-3 py-1.5">
                    <span className="text-[var(--text-muted)] shrink-0">{r.metric}</span>
                    <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm">
              <div className="text-[12px] font-bold mb-2">Loaded CAD / Mesh Envelope</div>
              <div className="divide-y divide-[var(--border-subtle)]/50 text-[11.5px]">
                {(hullDet?.dims_rows || []).map((r) => (
                  <div key={r.metric} className="flex justify-between gap-3 py-1.5">
                    <span className="text-[var(--text-muted)]">{r.metric}</span>
                    <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {subTab === "mesh" && (
          <div className="space-y-3">
            {meshDet?.cell_budget?.available && <CellBudgetBreakdownCard budget={meshDet.cell_budget} />}

            {meshDet?.yplus_reco_text && (
              <div className="p-2.5 rounded-lg bg-sky-500/10 border border-sky-500/30 text-[11.5px] text-[var(--text-secondary)]">
                <CheckCircle2 className="w-3.5 h-3.5 inline mr-1.5 text-sky-500" />
                {meshDet.yplus_reco_text}
              </div>
            )}

            {meshDet?.quality_rows && meshDet.quality_rows.length > 0 && (
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm">
                <div className="text-[12px] font-bold mb-2">Mesh Preset &amp; Domain Summary ({meshDet.quality.toUpperCase()})</div>
                <div className="divide-y divide-[var(--border-subtle)]/50 text-[11.5px]">
                  {meshDet.quality_rows.map((r) => (
                    <div key={r.metric} className="flex justify-between gap-3 py-1">
                      <span className="text-[var(--text-muted)] shrink-0">{r.metric}</span>
                      <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm">
              <div className="text-[12px] font-bold mb-2">Effective Mesh Sizes Derived for This Hull</div>
              <div className="divide-y divide-[var(--border-subtle)]/50 text-[11.5px]">
                {(meshDet?.effective_rows || []).map((r) => (
                  <div key={r.metric} className="flex justify-between gap-3 py-1.5">
                    <span className="text-[var(--text-muted)] shrink-0">{r.metric}</span>
                    <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                  </div>
                ))}
              </div>
            </div>

            {meshDet?.yplus_table && meshDet.yplus_table.length > 0 && (
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 shadow-sm">
                <div className="text-[12px] font-bold mb-2">ITTC-57 Turbulent Boundary-Layer y+ Calculator</div>
                <div className="divide-y divide-[var(--border-subtle)]/50 text-[11.5px]">
                  {meshDet.yplus_table.map((r) => (
                    <div key={r.metric} className="flex justify-between gap-3 py-1">
                      <span className="text-[var(--text-muted)]">{r.metric}</span>
                      <span className="font-mono text-right text-[var(--text-primary)]">{r.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
