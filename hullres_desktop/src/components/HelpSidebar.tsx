import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  HelpCircle,
  Info,
  Link2,
  RefreshCw,
  Search,
  ShieldCheck,
  X,
} from "lucide-react";
import { HelpCatalogResponse, HelpTopic, StudioId } from "../types";

function renderFormattedHelpText(raw: string): React.ReactNode {
  if (!raw) return null;
  // Tokenize inline `code` and **bold** spans cleanly so zero raw backticks or markdown asterisks show in UI
  const parts = raw.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={idx}
          className="px-1 py-0.2 rounded bg-[var(--bg-hover)] border border-[var(--border-subtle)]/70 font-mono text-[10.8px] font-semibold text-[var(--text-primary)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={idx} className="font-bold text-[var(--text-primary)]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

const FALLBACK_REALISTIC_ENVELOPE_TOPIC: HelpTopic = {
  id: "s3_realistic_system_envelope",
  group: "3 · Propulsor & CPP Studio",
  raw_group: "3 · Propulsor & CPP Studio",
  title: "Realistic Propulsion System Envelope (7-Archetype Shipyard Law)",
  keys: ["realistic_envelope_mode", "lock_user_diameter", "D/T", "AE/A0", "Flank MCR", "SMCR", "CIS"],
  what: "Automatic first-principles classifier that inspects dimensionless hull geometry (`L/B`, `B/T`, `C_B`, `Fn`, draft `T`, appendages) and mission regime to enforce shipyard diameter/clearance bounds (`D/T`, `c_tip/D`), `100% MCR` blade area and structural scantlings, foundry outer `t/c` floors, and quiet service/cruise cavitation and URN targets.",
  why: "Marine propulsors cannot be sized solely at a single calm-water cruise speed: naval combatants, patrol vessels, tugs, and ice-class ships must survive `100% Flank MCR`, bollard pull, or ice-torque loads structurally while remaining quiet and cavitation-free at cruise.",
  outputs: [
    "Detected vessel archetype & dual-point vs. SMCR sizing summary",
    "Enforced `D/T` diameter ceiling and stern tip clearance `c_tip/D`",
    "`100% MCR` Burrill `AE/A0`, `DNV/ABS/LR` + `Tet10` FEM scantlings, and outer foil `t/c` floor",
    "Service/Cruise `1xBPF` hull pressure pulse, `URN` margin, and viscous Tip-Vortex `CIS`",
  ],
  read: "Verify the detected archetype badge at the top of `3 · Propulsor`. Confirm that `100% MCR` structural safety factors (`SF >= 1.5`) and Cruise acoustic margins (`1xBPF` pulse, `URN >= 0 dB`, and Tip-Vortex `CIS` above quiet cruise speed) are simultaneously satisfied.",
  where: "3 · Propulsor -> Step 1 (Vessel & Mission Envelope Law) & Right Analytics Banner",
  related: ["s3_operating_point", "s3_cpp_combinator_servo", "s3_class_ice_optimizer"],
  inputs: [
    ["realistic_envelope_mode", "`auto` (default) or Expert archetype / `manual_strict`", "Selects automatic 7-archetype shipyard law or manual Expert override."],
    ["lock_user_diameter", "Boolean (`Expert` mode)", "Preserves manually entered `D_m` even when `D/T` exceeds archetype stern/keel clearance ceilings."],
  ],
  cards: [
    {
      card: "7-Archetype Realistic Envelopes",
      rows: [
        ["Naval Combatant", "`D/T = 0.78-0.85`, `c_tip/D >= 0.28`", "Dual-point `100% Flank MCR` (`AE/A0`, `t/c_outer >= 0.040`, FEM & servo) + Stealth Cruise (`DNV SILENT-E`, `1xBPF <= 1.8 kPa`)."],
        ["Naval OPV / Survey", "`D/T = 0.74-0.82`, `c_tip/D >= 0.26`", "Pursuit MCR scantlings (`t/c_outer >= 0.038`) + Patrol/Research acoustic optimization."],
        ["Merchant Slow / Fast", "`D/T = 0.62-0.76`, `+0.04 D` keel margin", "`100% SMCR` (`+15%` sea + `+10%` engine margin) area & scantlings + wake-adapted service efficiency."],
        ["Tug / Ice / Pumpjet", "Bollard `J = 0`, `IC..IA Super`, `Pumpjet 33`", "Dual-point static pull, ice-torque pyramid (`t/c_0.9R >= 0.052`, `skew <= 20 deg`), or rotor-stator immersion `CIS`."],
      ],
    },
  ],
};

const FALLBACK_AUTOPILOT_TOPICS: HelpTopic[] = [
  {
    id: "ws_autopilot_closed_loop",
    group: "0 · Workspace & Getting Started",
    raw_group: "0 · Workspace & Getting Started",
    title: "Closed-Loop Stage 1 → 6 Autonomous Ship & Propulsion Designer",
    keys: ["auto_synthesize", "Auto-Design", "Stage 1 -> 6", "Closed-Loop Spiral"],
    what: "Deterministic 6-stage closed-loop controller that ingests any arbitrary hull CAD (`.step`, `.iges`, `.stl`, `.obj`), normalizes units/axes/symmetry/waterline/speed, evaluates multi-regime resistance, runs a discrete propulsor architecture tournament (`1..4` shafts, `FPP/CPP`, `Open/Kort 19A/37/Pumpjet/Waterjet`, `Z=3..7`, `(RPM, D)`, `ESDs`), converges coupled self-propulsion, auto-remediates 6-DOF IMO maneuvering & seakeeping gates, and builds the Unified Master Dossier.",
    why: "Eliminates manual trial-and-error parameter guessing across disconnected tabs and guarantees physically consistent, regulatory-compliant ship–propulsor equilibrium.",
    outputs: [
      "Stage 1 auto-setup diagnostic (`detected_units`, `topology`, `inferred_draft_m`, `inferred_speed_kn`)",
      "Ranked multi-architecture tournament matrix & global compliant winner",
      "Settled Stage 3 <-> Stage 4 self-propulsion point & Stage 5 6-DOF gate sign-off",
      "Synchronized HTML & PDF Unified Ship–Propulsor Dossier",
    ],
    read: "Open via **Auto-Design** in the TopBar, Stage 1 Setup Card, or `Ctrl+K`. Leave parameter locks unchecked for global optimization, or lock specific inputs (`Draft`, `Speed`, `Diameter`) to receive a dual-track minimum upgrade recommendation if physically infeasible.",
    where: "TopBar -> Auto-Design · Guided Wizard · Stage 1 Setup Card",
    related: ["s1_auto_setup_card", "s3_architecture_tournament", "s3_system_upgrade_advisor", "s5_auto_remediation"],
    inputs: [
      ["run_cfd_signoff", "Boolean (`false` default)", "Optionally launches full 3D Free-Surface RANS CFD verification after fast BEM/FEM synthesis."],
      ["lock_*", "Optional user locks", "Preserves user-specified `Draft`, `Speed`, `Scale`, `Shafts`, or `Diameter` during optimization."],
    ],
    cards: [],
  },
  {
    id: "s1_auto_setup_card",
    group: "1 · Hull, Appendages & Stability",
    raw_group: "1 · Hull, Appendages & Stability",
    title: "Auto-Inferred CAD Orientation, Scale & Operating Envelope",
    keys: ["detected_units", "topology", "scale_ambiguous_model_vs_ship", "Flip Bow", "T_design"],
    what: "Inspects bounding-box dimensions, principal inertia, deck flatness vs. keel rocker, stem/transom asymmetry, and transverse waterplane splits to auto-detect units (`mm`, `cm`, `in`, `ft`, `m`), `Up`/`Bow` axes, centerline `y_sym`, vessel topology (`monohull`, `catamaran`, `trimaran`, `swath`, `planing`, `barge`, `submerged`), design draft `T`, and service speed `V_S`.",
    why: "Prevents `1000x` unit errors on millimetre CAD exports, sideways `Y-up` meshes, off-centerline false catamarans, and submerged superstructure waterlines.",
    outputs: ["1-click unit (`m/mm/cm/in/ft`) & axis (`Z-Up/Y-Up`, `Flip Bow`) pills", "`1:1` Craft vs `1:λ` Tow-Tank Model prompt when `0.5 <= L <= 10 m`"],
    read: "Confirm the green topology badge and `Draft T` / `Speed V_S` upon hull import, or click any unit/axis/scale pill to override immediately.",
    where: "1 · Hull -> Left Inspector (Top Card)",
    related: ["s1_hull_cad", "s1_scale_regime", "ws_autopilot_closed_loop"],
    inputs: [],
    cards: [],
  },
  {
    id: "s3_architecture_tournament",
    group: "3 · Propulsor & CPP Studio",
    raw_group: "3 · Propulsor & CPP Studio",
    title: "Ranked Multi-Architecture Propulsor Trade-Off Matrix",
    keys: ["architecture_tournament", "1..4 shafts", "FPP vs CPP", "Kort 19A/37", "Pumpjet 33", "Waterjet", "ESDs"],
    what: "Screens candidate discrete propulsion system families across shaft count (`1..4`), pitch control (`FPP` vs `CPP`), shrouding (`Open`, `Kort 19A`, `Kort 37`, `Pumpjet 33`, `Waterjet`), wake-harmonic blade count `Z = 3..7`, joint `(RPM, D)` matching, and energy-saving devices (`PBCF`, `Pre-Swirl Stator`, `Twisted Rudder + Costa Bulb`).",
    why: "Finds the global propulsive efficiency `η_D` optimum that simultaneously passes `100% MCR` `DNV/ABS` solid strength, cavitation `ERI`, `1xBPF` hull pulse, and `URN` acoustic limits.",
    outputs: ["Ranked architecture table with `η_D`, `P_D`, `Δp_1BPF`, `ERI`, `URN`, `SF`, and 1-click `Apply`"],
    read: "Compare compliant (`PASS`) vs. bottlenecked (`LIMIT`) system families and click **Apply** on any row to synthesize and inspect its 3D stern assembly.",
    where: "3 · Propulsor -> Right Analytics Dock",
    related: ["s3_realistic_system_envelope", "s3_system_upgrade_advisor"],
    inputs: [],
    cards: [],
  },
  {
    id: "s3_system_upgrade_advisor",
    group: "3 · Propulsor & CPP Studio",
    raw_group: "3 · Propulsor & CPP Studio",
    title: "Dual-Track Minimum System Upgrade Advisor",
    keys: ["recommended_system_upgrade", "bottleneck_gates", "apply_patch"],
    what: "When user-locked parameters (`Diameter`, `RPM`, `1-Shaft`, `Unshrouded`) make simultaneous cavitation, pressure-pulse, URN, or FEM compliance physically impossible, computes the minimum system relaxation (`unlock RPM`, `widen D`, `add Kort 19A`, or `split 1 -> 2 shafts`) that passes all gates.",
    why: "Never leaves an engineer stranded with an opaque `non-converged` warning — shows both the closest buildable locked blade and a 1-click certified upgrade.",
    outputs: ["Bottleneck gate tags, parameter delta chips, projected compliant KPIs, and 1-click apply"],
    read: "Review the highlighted bottleneck gate(s) and click **Apply Minimum Upgrade & Re-Synthesize** to adopt the certified relaxation.",
    where: "3 · Propulsor -> Top of Right Analytics Dock",
    related: ["s3_architecture_tournament", "s3_realistic_system_envelope"],
    inputs: [],
    cards: [],
  },
  {
    id: "s5_auto_remediation",
    group: "5 · 6-DOF Maneuvering & Seakeeping",
    raw_group: "5 · 6-DOF Maneuvering & Seakeeping",
    title: "Closed-Loop IMO Maneuvering & Seakeeping Auto-Remediation",
    keys: ["remediation_summary", "IMO MSC.137(76)", "STANAG 4154", "NORDFORSK", "Rudder A_R", "CPP Slew"],
    what: "Automatically optimizes minimum-drag rudder area/aspect/type for IMO turning & zig-zag compliance, tunes `CPP` reversal slew / astern braking for `4Q` crash-stop reach, and sizes non-protruding bilge keels or active fin stabilizers for `360°` seakeeping operability.",
    why: "Turns Stage 5 from a passive pass/fail checker into a closed-loop naval control-surface & appendage synthesis tool.",
    outputs: ["Before -> After KPI deltas, applied sizing actions, and safe heavy-weather `(V_opt, heading)` envelope"],
    read: "Click **Auto-Remediate & Certify** in Stage 5 whenever turning, zig-zag, crash-stop, or roll operability requires margin improvement.",
    where: "5 · Dynamics -> Header & Remediation Banner",
    related: ["s2_fossen_maneuvering", "s2_crash_stop_4q", "s2_seakeeping_polar_360"],
    inputs: [],
    cards: [],
  },
  {
    id: "s6_dossier_three_layer_standard",
    group: "6 · Master Dossiers, Studies & Run Ledger",
    raw_group: "6 · Master Dossiers, Studies & Run Ledger",
    title: "Jump to Section · Unabridged Report Navigation",
    keys: ["Top / Overview", "1 · Executive Summary", "2–6 · Technical Analysis", "7 · Verification & Appendices", "ITTC 7.5-03"],
    what: "Every Adriti engineering report and dossier renders all chapters continuously from top to bottom as a complete, unabridged monograph. The **Jump to Section** bar smooth-scrolls directly to **Top / Overview**, **1 · Executive Summary**, **2–6 · Technical Analysis**, or **7 · Verification & Appendices** without hiding any chapter.",
    why: "Allows technical directors, naval architects, and classification surveyors to jump rapidly across multi-chapter reports while keeping 100% of prose, equations, figures, and tables continuously accessible.",
    outputs: [
      "`Top / Overview` smooth-scrolls to the cover block, table of contents, and principal particulars",
      "`1 · Executive Summary` jumps to project-specific synthesis paragraphs and baseline-vs-synthesized performance deltas",
      "`2–6 · Technical Analysis` jumps to hydrostatics, VOF CFD resistance & wake, 3D propulsor synthesis, solid FEM, and 6-DOF dynamics chapters",
      "`7 · Verification & Appendices` jumps to `ITTC 7.5-03`, `ISO 484`, `DNV/ABS`, `IMO`, and `STANAG` compliance matrices and provenance ledgers",
    ],
    read: "Click any button in the **Jump to Section** bar above the embedded dossier in `6 · Dossiers` or `3 · Propulsor` to smooth-scroll directly to that chapter inside the full unabridged report.",
    where: "6 · Dossiers -> Top of Report Viewer · 3 · Propulsor -> Propulsor Report Tab",
    related: ["s5_reports_hub", "s5_discipline_reports", "s5_export_bundle"],
    inputs: [],
    cards: [],
  },
];

export const HelpSidebar: React.FC<{
  open: boolean;
  catalog: HelpCatalogResponse | null;
  activeStudio: StudioId;
  syncedTopicId?: string | null;
  syncedPanelLabel?: string | null;
  syncSeq?: number;
  requestedTopicId: string | null;
  requestedCardTitle: string | null;
  reqSeq?: number;
  onClose: () => void;
  onRefreshRequirements: () => void;
  onOpenDoctor: () => void;
}> = ({
  open,
  catalog,
  activeStudio,
  syncedTopicId = null,
  syncedPanelLabel = null,
  syncSeq = 0,
  requestedTopicId,
  requestedCardTitle,
  reqSeq = 0,
  onClose,
  onRefreshRequirements,
  onOpenDoctor,
}) => {
  const [tab, setTab] = useState<"guide" | "requirements">("guide");
  const [autoSyncPanel, setAutoSyncPanel] = useState<boolean>(true);
  const [filterStudio, setFilterStudio] = useState<boolean>(true);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [currentTopicId, setCurrentTopicId] = useState<string>("s1_hull_cad");
  const [history, setHistory] = useState<string[]>(["s1_hull_cad"]);
  const [histIdx, setHistIdx] = useState<number>(0);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  const [width, setWidth] = useState<number>(376);
  const [dragging, setDragging] = useState<boolean>(false);
  const readerRef = useRef<HTMLDivElement | null>(null);
  const treeRef = useRef<HTMLDivElement | null>(null);

  const topicsById = useMemo(() => {
    const map = new Map<string, HelpTopic>();
    for (const t of catalog?.topics || []) {
      map.set(t.id, t);
    }
    if (!map.has("s3_realistic_system_envelope")) {
      const s3Grp = map.get("s3_operating_point")?.group || FALLBACK_REALISTIC_ENVELOPE_TOPIC.group;
      map.set("s3_realistic_system_envelope", {
        ...FALLBACK_REALISTIC_ENVELOPE_TOPIC,
        group: s3Grp,
        raw_group: s3Grp,
      });
    }
    for (const fb of FALLBACK_AUTOPILOT_TOPICS) {
      if (!map.has(fb.id)) {
        map.set(fb.id, fb);
      }
    }
    return map;
  }, [catalog]);

  const resolveTopicFromTitle = (title?: string | null): string | null => {
    if (!catalog || !title) return null;
    const norm = title.trim().toUpperCase();
    const direct = catalog.card_topics?.[norm];
    if (direct && topicsById.has(direct)) return direct;
    const partial = Object.entries(catalog.card_topics || {}).find(
      ([k]) => norm.includes(k) || k.includes(norm)
    )?.[1];
    return partial && topicsById.has(partial) ? partial : null;
  };

  const navigateTopic = (tid: string, pushHistory: boolean = true) => {
    if (!tid || !topicsById.has(tid)) return;
    setCurrentTopicId(tid);
    if (pushHistory) {
      setHistory((prev) => {
        const sliced = prev.slice(0, histIdx + 1);
        if (sliced[sliced.length - 1] === tid) return sliced;
        const next = [...sliced, tid].slice(-40);
        setHistIdx(next.length - 1);
        return next;
      });
    }
  };

  // Auto-sync whenever the engineer clicks/selects ANY panel, card, drawer, right tab, or 3D toolbar,
  // or re-opens the Help Sidebar (F1 / TopBar '? Help') after selecting a section!
  useEffect(() => {
    if (!catalog || !autoSyncPanel) return;
    const resolved =
      (syncedTopicId && topicsById.has(syncedTopicId) ? syncedTopicId : null) ||
      resolveTopicFromTitle(syncedPanelLabel) ||
      catalog.studio_overview_topic?.[activeStudio] ||
      null;
    if (resolved && topicsById.has(resolved)) {
      const grp = topicsById.get(resolved)?.group;
      if (grp) {
        setCollapsedGroups((prev) => (prev[grp] ? { ...prev, [grp]: false } : prev));
      }
      navigateTopic(resolved, true);
    }
  }, [open, syncSeq, syncedTopicId, syncedPanelLabel, activeStudio, autoSyncPanel, Boolean(catalog)]);

  // Explicit '?' button click on any card ALWAYS jumps immediately, clears search filter, and switches to Guide tab
  useEffect(() => {
    if (!catalog || reqSeq === 0) return;
    const resolved =
      (requestedTopicId && topicsById.has(requestedTopicId) ? requestedTopicId : null) ||
      resolveTopicFromTitle(requestedCardTitle) ||
      (syncedTopicId && topicsById.has(syncedTopicId) ? syncedTopicId : null) ||
      resolveTopicFromTitle(syncedPanelLabel);
    if (resolved) {
      setTab("guide");
      setSearchQuery("");
      const grp = topicsById.get(resolved)?.group;
      if (grp) {
        setCollapsedGroups((prev) => (prev[grp] ? { ...prev, [grp]: false } : prev));
      }
      navigateTopic(resolved, true);
    }
  }, [reqSeq, requestedTopicId, requestedCardTitle, Boolean(catalog)]);

  // Scroll reader to top and keep active tree item visible whenever the active topic changes
  useEffect(() => {
    if (!open) return;
    readerRef.current?.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
    const activeBtn = treeRef.current?.querySelector('[data-help-active="true"]') as HTMLElement | null;
    activeBtn?.scrollIntoView({ block: "nearest" });
  }, [currentTopicId, open, tab]);

  const filteredTopics = useMemo(() => {
    const baseTopics = catalog?.topics || [];
    const hasEnvTopic = baseTopics.some((t) => t.id === "s3_realistic_system_envelope");
    const fallbackTopic = topicsById.get("s3_realistic_system_envelope");
    const all = !hasEnvTopic && fallbackTopic ? [fallbackTopic, ...baseTopics] : baseTopics;
    const q = searchQuery.trim().toLowerCase();
    if (!q) {
      if (!filterStudio) return all;
      const allowed = new Set(catalog?.studio_groups?.[activeStudio] || []);
      if (allowed.size === 0) return all;
      return all.filter((t) => allowed.has(t.group) || t.id === currentTopicId);
    }
    const words = q.split(/\s+/).filter(Boolean);
    return all.filter((t) => {
      const hay = [
        t.title,
        t.group,
        t.what,
        t.why,
        t.read,
        t.where,
        ...(t.keys || []),
        ...(t.outputs || []),
        ...(t.cards || []).flatMap((c) => [c.card, ...c.rows.map((r) => `${r[0]} ${r[1]} ${r[2]}`)]),
      ]
        .join(" ")
        .toLowerCase();
      return words.every((w) => hay.includes(w));
    });
  }, [catalog, searchQuery, filterStudio, activeStudio, currentTopicId]);

  const groupedTopics = useMemo(() => {
    const out: Array<{ group: string; items: HelpTopic[] }> = [];
    const byGrp = new Map<string, HelpTopic[]>();
    for (const t of filteredTopics) {
      const arr = byGrp.get(t.group) || [];
      arr.push(t);
      byGrp.set(t.group, arr);
    }
    const order =
      filterStudio && catalog?.studio_groups?.[activeStudio]?.length
        ? catalog.studio_groups[activeStudio]
        : catalog?.groups || [];
    for (const g of order) {
      const arr = byGrp.get(g);
      if (arr && arr.length > 0) {
        out.push({ group: g, items: arr });
        byGrp.delete(g);
      }
    }
    for (const [g, arr] of byGrp.entries()) {
      out.push({ group: g, items: arr });
    }
    return out;
  }, [filteredTopics, catalog, filterStudio, activeStudio]);

  if (!open) return null;

  const activeTopic = topicsById.get(currentTopicId) || filteredTopics[0] || catalog?.topics?.[0] || null;
  const reqs = catalog?.live_requirements || [];
  const warnCount = reqs.filter((r) => r.status === "warn").length;

  return (
    <div className="flex h-full shrink-0 z-20" data-help-sidebar-ignore="true">
      {/* Left Resize Splitter for Docked Help Sidebar */}
      <div
        title="Drag to resize Help & Reference Dock (double-click to reset)"
        onDoubleClick={() => setWidth(376)}
        onPointerDown={(e) => {
          e.preventDefault();
          const startX = e.clientX;
          const startW = width;
          setDragging(true);
          const onMove = (ev: PointerEvent) => {
            setWidth(Math.min(620, Math.max(310, startW + (startX - ev.clientX))));
          };
          const onUp = () => {
            setDragging(false);
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
          };
          window.addEventListener("pointermove", onMove);
          window.addEventListener("pointerup", onUp);
        }}
        className={`pane-splitter-v ${dragging ? "dragging" : ""}`}
      />

      <aside
        aria-label="Engineering Help and Requirements"
        style={{ width: `${width}px` }}
        className="h-full flex flex-col bg-[var(--bg-panel)] border-l border-[var(--border-subtle)] shadow-xl overflow-hidden"
      >
        {/* Header Bar */}
        <div className="px-3 py-2 bg-adriti-navy text-white flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <BookOpen className="w-4 h-4 text-amber-400 shrink-0" />
            <div className="truncate">
              <div className="text-[12.5px] font-bold leading-tight">Studio Help, Terms &amp; Outputs Guide</div>
              <div className="text-[10px] text-sky-200/85">
                {catalog
                  ? `5-Tab Live Sync · ${catalog.topics.length} sections, terms & output guides (F1)`
                  : "Loading Studio guide…"}
              </div>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close Help Sidebar"
            onClick={onClose}
            title="Close Help Sidebar (F1)"
            className="p-1 rounded hover:bg-white/15 text-white/85 hover:text-white"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Mode Switcher: Panel & Theory Guide vs Workstation Requirements */}
        <div className="px-2.5 py-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-card)] flex items-center justify-between gap-1.5 shrink-0">
          <div className="flex items-center gap-1 bg-[var(--bg-panel)] p-0.5 rounded-md border border-[var(--border-subtle)] text-[11px] font-semibold flex-1">
            <button
              type="button"
              onClick={() => setTab("guide")}
              className={`flex-1 py-1 px-2 rounded flex items-center justify-center gap-1 ${
                tab === "guide"
                  ? "bg-adriti-navy text-white dark:bg-sky-600"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <HelpCircle className="w-3.5 h-3.5" />
              <span>Panel &amp; Theory Guide</span>
            </button>
            <button
              type="button"
              onClick={() => setTab("requirements")}
              className={`flex-1 py-1 px-2 rounded flex items-center justify-center gap-1 ${
                tab === "requirements"
                  ? "bg-adriti-navy text-white dark:bg-sky-600"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>Requirements</span>
              {warnCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500 text-slate-950 text-[9.5px] font-bold">
                  {warnCount}
                </span>
              )}
            </button>
          </div>
        </div>

        {tab === "guide" ? (
          <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
            {/* Search + Back/Forward + Live Panel Selection Sync Controls */}
            <div className="p-2.5 border-b border-[var(--border-subtle)] space-y-1.5 shrink-0 bg-[var(--bg-panel)]">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  aria-label="Previous help topic"
                  disabled={histIdx <= 0}
                  onClick={() => {
                    if (histIdx > 0) {
                      const nextIdx = histIdx - 1;
                      setHistIdx(nextIdx);
                      setCurrentTopicId(history[nextIdx]);
                    }
                  }}
                  title="Previous topic"
                  className="p-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  aria-label="Next help topic"
                  disabled={histIdx >= history.length - 1}
                  onClick={() => {
                    if (histIdx < history.length - 1) {
                      const nextIdx = histIdx + 1;
                      setHistIdx(nextIdx);
                      setCurrentTopicId(history[nextIdx]);
                    }
                  }}
                  title="Next topic"
                  className="p-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
                >
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>

                <div className="flex-1 flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-1">
                  <Search className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search BOI, y+, K_T, Cavitation, GZ, ERI…"
                    className="w-full bg-transparent text-[11.5px] text-[var(--text-primary)] outline-none"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      aria-label="Clear help search"
                      onClick={() => setSearchQuery("")}
                      className="text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 text-[11px]">
                <label className="flex items-center gap-1.5 cursor-pointer text-[var(--text-primary)] font-medium">
                  <input
                    type="checkbox"
                    checked={autoSyncPanel}
                    onChange={(e) => setAutoSyncPanel(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  <span>Sync to selected panel</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer text-[var(--text-secondary)]">
                  <input
                    type="checkbox"
                    checked={filterStudio}
                    onChange={(e) => setFilterStudio(e.target.checked)}
                    className="accent-sky-600"
                  />
                  <span>Active Studio ({filteredTopics.length})</span>
                </label>
              </div>

              {/* Live Selected-Panel Indicator Pill */}
              <div
                className={`px-2 py-1 rounded-md border text-[10.5px] flex items-center gap-1.5 truncate ${
                  autoSyncPanel
                    ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-800 dark:text-emerald-300"
                    : "bg-[var(--bg-card)] border-[var(--border-subtle)] text-[var(--text-muted)]"
                }`}
              >
                <Link2 className="w-3 h-3 shrink-0" />
                <span className="font-semibold shrink-0">{autoSyncPanel ? "Synced Panel:" : "Sync Paused:"}</span>
                <span className="font-mono truncate">
                  {syncedPanelLabel || activeTopic?.title || activeStudio.toUpperCase()}
                </span>
              </div>
            </div>

            {/* Compact Collapsible Studio & Panel Tree (Top) */}
            <div
              ref={treeRef}
              className="max-h-40 overflow-y-auto border-b border-[var(--border-subtle)] bg-[var(--bg-card)]/60 p-1.5 space-y-1 shrink-0"
            >
              {groupedTopics.map((grp) => {
                const isCollapsed = Boolean(collapsedGroups[grp.group]) && !searchQuery.trim();
                return (
                  <div key={grp.group} className="rounded border border-[var(--border-subtle)]/60 bg-[var(--bg-panel)]">
                    <button
                      type="button"
                      onClick={() =>
                        setCollapsedGroups((prev) => ({
                          ...prev,
                          [grp.group]: !prev[grp.group],
                        }))
                      }
                      className="w-full px-2 py-1 flex items-center justify-between text-[10.5px] font-bold uppercase tracking-wider text-[var(--text-muted)] hover:bg-[var(--bg-hover)]"
                    >
                      <span className="flex items-center gap-1 truncate">
                        {isCollapsed ? <ChevronRight className="w-3 h-3 shrink-0" /> : <ChevronDown className="w-3 h-3 shrink-0" />}
                        <span className="truncate">{grp.group}</span>
                      </span>
                      <span className="font-mono text-[9.5px] shrink-0">{grp.items.length}</span>
                    </button>
                    {!isCollapsed && (
                      <div className="px-1 pb-1 space-y-0.5">
                        {grp.items.map((t) => {
                          const isCur = activeTopic?.id === t.id;
                          return (
                            <button
                              key={t.id}
                              type="button"
                              data-help-active={isCur ? "true" : undefined}
                              onClick={() => navigateTopic(t.id, true)}
                              className={`w-full text-left px-2 py-1 rounded text-[11.5px] truncate transition-colors ${
                                isCur
                                  ? "bg-adriti-navy text-white dark:bg-sky-600 font-semibold"
                                  : "text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                              }`}
                            >
                              {t.title}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Rich Studio Section, Terms, Significance & Outputs Reader (Bottom) */}
            <div ref={readerRef} className="flex-1 overflow-y-auto p-3.5 space-y-3 text-[12px] leading-relaxed">
              {activeTopic ? (
                <>
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-wider text-sky-600 dark:text-sky-400">
                      {activeTopic.group}
                    </div>
                    <h3 className="text-[14.5px] font-bold text-[var(--text-primary)] mt-0.5 leading-snug">
                      {activeTopic.title}
                    </h3>
                  </div>

                  {activeTopic.where && (
                    <div className="text-[11px] font-mono px-2.5 py-1.5 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                      <span className="font-sans font-bold text-[var(--text-primary)]">Section / Button Location: </span>
                      {renderFormattedHelpText(activeTopic.where)}
                    </div>
                  )}

                  {activeTopic.what && (
                    <div className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-1">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                        What This Section Does
                      </div>
                      <p className="text-[var(--text-primary)] whitespace-pre-line">{renderFormattedHelpText(activeTopic.what)}</p>
                    </div>
                  )}

                  {activeTopic.why && (
                    <div className="p-2.5 rounded-lg bg-amber-500/8 border border-amber-500/25 space-y-1">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-amber-700 dark:text-amber-400">
                        Engineering Significance — Why It Matters
                      </div>
                      <p className="text-[var(--text-primary)] whitespace-pre-line text-[11.5px]">{renderFormattedHelpText(activeTopic.why)}</p>
                    </div>
                  )}

                  {activeTopic.outputs && activeTopic.outputs.length > 0 && (
                    <div className="p-2.5 rounded-lg bg-emerald-500/8 border border-emerald-500/30 space-y-1.5">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-emerald-700 dark:text-emerald-400 flex items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                        <span>Outputs &amp; Deliverables Gained</span>
                      </div>
                      <ul className="space-y-1 text-[11.5px] text-[var(--text-primary)]">
                        {activeTopic.outputs.map((outItem, oIdx) => (
                          <li key={oIdx} className="flex items-start gap-1.5 leading-snug">
                            <span className="text-emerald-600 dark:text-emerald-400 font-bold mt-0.5 shrink-0">•</span>
                            <span>{renderFormattedHelpText(outItem)}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {activeTopic.read && (
                    <div className="p-2.5 rounded-lg bg-sky-500/8 border border-sky-500/25 space-y-1">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-sky-700 dark:text-sky-300">
                        Recommended Workflow &amp; Typical Values
                      </div>
                      <div className="text-[var(--text-primary)] whitespace-pre-line text-[11.5px]">{renderFormattedHelpText(activeTopic.read)}</div>
                    </div>
                  )}

                  {/* Complete Section Terms, Parameters & Readouts Dictionary */}
                  {activeTopic.cards &&
                    activeTopic.cards.map((cardEntry) => (
                      <div key={cardEntry.card} className="space-y-1.5 pt-1">
                        <div className="text-[11px] font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400">
                          All Terms, Parameters &amp; Readouts Explained · {cardEntry.card}
                        </div>
                        <div className="rounded-lg border border-[var(--border-subtle)] overflow-hidden divide-y divide-[var(--border-subtle)]/60">
                          {cardEntry.rows.map(([field, fullName, meaning], idx) => (
                            <div key={idx} className="p-2 bg-[var(--bg-card)]/50 space-y-0.5 text-[11.5px]">
                              <div className="flex flex-wrap items-center justify-between gap-1.5">
                                <span className="font-bold text-[var(--text-primary)]">{renderFormattedHelpText(field)}</span>
                                {fullName && (
                                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-amber-500/12 text-amber-700 dark:text-amber-300">
                                    {fullName.replace(/`/g, "")}
                                  </span>
                                )}
                              </div>
                              <div className="text-[11px] text-[var(--text-secondary)] leading-relaxed">{renderFormattedHelpText(meaning)}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}

                  {/* Related Clickable Topics */}
                  {activeTopic.related && activeTopic.related.length > 0 && (
                    <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1.5">
                      <div className="text-[10.5px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
                        Related Panels &amp; Theory
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {activeTopic.related.map((rid) => {
                          const rt = topicsById.get(rid);
                          if (!rt) return null;
                          return (
                            <button
                              key={rid}
                              type="button"
                              onClick={() => navigateTopic(rid, true)}
                              className="px-2 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-sky-700 dark:text-sky-300 text-left"
                            >
                              {rt.title} →
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="text-[var(--text-muted)] text-center py-8">
                  No help topics match &ldquo;{searchQuery}&rdquo;.
                </div>
              )}
            </div>
          </div>
        ) : (
          /* Live Workstation, Software, Licensing & Hull CAD Requirements Tab */
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3 text-[12px]">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[13px] font-bold text-[var(--text-primary)]">
                  Workstation &amp; Solver Readiness
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  Live hardware, RAM/VRAM, Ansys license, local SSD &amp; air-gapped wheelhouse checks
                </div>
              </div>
              <button
                type="button"
                aria-label="Refresh workstation readiness checks"
                onClick={onRefreshRequirements}
                title="Re-run workstation readiness checks"
                className="p-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:bg-[var(--bg-hover)]"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="space-y-2">
              {reqs.map((r, idx) => {
                const Icon =
                  r.status === "ok" ? CheckCircle2 : r.status === "warn" ? AlertTriangle : Info;
                const iconCol =
                  r.status === "ok"
                    ? "text-emerald-500"
                    : r.status === "warn"
                    ? "text-amber-500"
                    : "text-sky-500";
                return (
                  <div
                    key={idx}
                    className={`p-2.5 rounded-lg border space-y-1 ${
                      r.status === "warn"
                        ? "border-amber-500/45 bg-amber-500/8"
                        : "border-[var(--border-subtle)] bg-[var(--bg-card)]"
                    }`}
                  >
                    <div className="flex items-start gap-2">
                      <Icon className={`w-4 h-4 shrink-0 mt-0.5 ${iconCol}`} />
                      <div className="min-w-0 flex-1">
                        <div className="font-bold text-[12px] text-[var(--text-primary)]">{r.name}</div>
                        <div className="font-mono text-[10.5px] text-[var(--text-secondary)] break-words mt-0.5">
                          {r.detail}
                        </div>
                        {r.fix && (
                          <div className="text-[11px] text-amber-700 dark:text-amber-300 mt-1 font-medium">
                            Action: {r.fix}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Minimum & Recommended Hardware + CAD Rules Reference Card */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-3 space-y-2">
              <div className="flex items-center gap-1.5 font-bold text-[12px] text-[var(--text-primary)]">
                <Cpu className="w-3.5 h-3.5 text-sky-500" />
                <span>Recommended Workstation &amp; CAD Specifications</span>
              </div>
              <div className="divide-y divide-[var(--border-subtle)]/60 text-[11px]">
                <div className="py-1.5 flex justify-between gap-2">
                  <span className="text-[var(--text-muted)]">Standalone Hydro + 3D Propulsor + CAD</span>
                  <span className="font-mono text-right">Win 10/11 x64 · ≥ 8 GB RAM · No Ansys license needed</span>
                </div>
                <div className="py-1.5 flex justify-between gap-2">
                  <span className="text-[var(--text-muted)]">Tow-Tank VOF &amp; 3D MRF RANS</span>
                  <span className="font-mono text-right">Check the solver installation, license and mesh memory estimate.</span>
                </div>
                <div className="py-1.5 flex justify-between gap-2">
                  <span className="text-[var(--text-muted)]">NVIDIA CUDA / RTX GPU Solver</span>
                  <span className="font-mono text-right">~3.8 GB VRAM / 1M DP cells (~2.5 GB SP)</span>
                </div>
                <div className="py-1.5 flex justify-between gap-2">
                  <span className="text-[var(--text-muted)]">Work Folder Storage</span>
                  <span className="font-mono text-right">≥ 20 GB local NVMe/SSD (outside OneDrive/Dropbox)</span>
                </div>
                <div className="py-1.5 flex justify-between gap-2">
                  <span className="text-[var(--text-muted)]">Hull Geometry Input</span>
                  <span className="font-mono text-right">Closed watertight STEP AP242 (.step) or manifold STL</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    setTab("guide");
                    navigateTopic("req_hull_cad_rules", true);
                  }}
                  className="py-1.5 px-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:bg-[var(--bg-hover)] text-[11px] font-semibold"
                >
                  Hull CAD Rules →
                </button>
                <button
                  type="button"
                  onClick={onOpenDoctor}
                  className="py-1.5 px-2 rounded bg-adriti-navy hover:bg-adriti-navyLight dark:bg-sky-600 text-white text-[11px] font-bold"
                >
                  Open Env Doctor…
                </button>
              </div>
            </div>
          </div>
        )}
      </aside>
    </div>
  );
};
