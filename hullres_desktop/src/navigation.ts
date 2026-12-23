import { validationWorkspace } from "./features.json";
import type { InspectorSubjectId, SceneLayerKey, StudioId, StudioState, WorkModeId, WorkTabId } from "./types";

export type { WorkTabId };

// Older sessions returned demonstration YAMLs and validation archives together.
// Only offer the demonstrations while the internal workspace is disabled.
export function projectExamples(project?: StudioState["project"]) {
  const examples = project?.validated_benchmarks ?? [];
  return validationWorkspace ? examples : examples.filter(({ path }) => /\.ya?ml$/i.test(path));
}

export interface PipelineSubjectNode {
  id: InspectorSubjectId;
  label: string;
  shortLabel?: string;
  studio: StudioId;
  helpTopicId: string;
  layers: SceneLayerKey[];
  modes?: WorkModeId[];
  expertOnly?: boolean;
}

export interface PipelineStageSpec {
  id: string;
  step: string;
  label: string;
  studio: StudioId;
  defaultSubject: InspectorSubjectId;
  modes: WorkModeId[];
  subjects: PipelineSubjectNode[];
}

export const WORK_MODE_META: Record<WorkModeId, { label: string; description: string }> = {
  design: {
    label: "Design",
    description: "Geometry, hydrostatics, propulsor synthesis, and vessel concept setup",
  },
  cfd: {
    label: "CFD",
    description: "Fluid domain, poly-hexcore mesh, Fluent resistance & self-propulsion solves",
  },
  post: {
    label: "Post",
    description: "Flow fields, forces, explorer DOE, maneuvering, and verification analytics",
  },
  reports: {
    label: "Reports",
    description: "Unabridged naval architectural, CFD, propulsor, study & validation dossiers",
  },
};

export const PIPELINE_TREE_SPEC: PipelineStageSpec[] = [
  {
    id: "hull_domain",
    step: "1",
    label: "Geometry Setup",
    studio: "hull",
    defaultSubject: "hull_surface",
    modes: ["design", "cfd"],
    subjects: [
      {
        id: "hull_surface",
        label: "Hull surface",
        studio: "hull",
        helpTopicId: "s1_hull_cad",
        layers: ["hull"],
        modes: ["design", "cfd"],
      },
      {
        id: "waterplane",
        label: "Waterplane",
        studio: "hull",
        helpTopicId: "s1_waterline_stability",
        layers: ["hull", "waterplane"],
        modes: ["design", "cfd"],
      },
      {
        id: "propeller",
        label: "Propeller",
        studio: "hull",
        helpTopicId: "s1_boundaries_prop_plane",
        layers: ["hull", "propulsor", "waterplane"],
        modes: ["design", "cfd"],
      },
      {
        id: "appendages",
        label: "Appendages",
        studio: "hull",
        helpTopicId: "s1_naval_appendages",
        layers: ["hull", "appendages", "waterplane"],
        modes: ["design", "cfd"],
      },
      {
        id: "flow_domain",
        label: "Flow domain",
        studio: "hull",
        helpTopicId: "s1_domain_bois",
        layers: ["hull", "domain", "waterplane"],
        modes: ["cfd"],
      },
      {
        id: "refinements",
        label: "Refinements",
        studio: "hull",
        helpTopicId: "s1_mesh_yplus_gci",
        layers: ["hull", "domain", "mesh"],
        modes: ["cfd"],
      },
      {
        id: "flow_direction",
        label: "Flow direction",
        studio: "hull",
        helpTopicId: "s1_boundaries_prop_plane",
        layers: ["hull", "domain"],
        modes: ["cfd"],
      },
      {
        id: "hull_checks",
        label: "Geometry checks",
        studio: "hull",
        helpTopicId: "s1_auto_setup_card",
        layers: ["hull", "domain", "waterplane"],
        modes: ["design", "cfd"],
      },
    ],
  },
  {
    id: "resistance",
    step: "2",
    label: "Resistance",
    studio: "cfd",
    defaultSubject: "speed_waves",
    modes: ["design", "cfd", "post"],
    subjects: [
      {
        id: "speed_waves",
        label: "Speed & waves",
        studio: "cfd",
        helpTopicId: "s2_speed_motion_waves",
        layers: ["hull", "domain", "waterplane"],
        modes: ["design", "cfd"],
      },
      {
        id: "solver_physics",
        label: "Solver physics",
        studio: "cfd",
        helpTopicId: "s2_solver_numerics_queue",
        layers: ["hull", "domain", "mesh"],
        modes: ["cfd"],
      },
      {
        id: "resistance_results",
        label: "CFD forces & wake",
        studio: "cfd",
        helpTopicId: "s2_analytics_results",
        layers: ["hull", "flowfield", "waterplane"],
        modes: ["post", "cfd"],
      },
      {
        id: "empirical_bench",
        label: "Empirical estimate",
        studio: "cfd",
        helpTopicId: "th_hydro_holtrop",
        layers: ["hull", "waterplane"],
        modes: ["design", "post"],
      },
    ],
  },
  {
    id: "studies",
    step: "3",
    label: "Explorer",
    studio: "studies",
    defaultSubject: "explorer",
    modes: ["design", "cfd", "post"],
    subjects: [
      {
        id: "explorer",
        label: "DOE & Run DB",
        studio: "studies",
        helpTopicId: "s4_active_study",
        layers: ["hull", "waterplane"],
        modes: ["design", "cfd", "post"],
      },
    ],
  },
  {
    id: "propulsion",
    step: "4",
    label: "Propulsion",
    studio: "propulsor",
    defaultSubject: "propulsor",
    modes: ["design", "cfd", "post"],
    subjects: [
      {
        id: "propulsor",
        label: "Propulsor",
        studio: "propulsor",
        helpTopicId: "s3_operating_point",
        layers: ["hull", "propulsor", "appendages"],
        modes: ["design", "cfd"],
      },
      {
        id: "blade_sections",
        label: "Radial sections",
        studio: "propulsor",
        helpTopicId: "s3_foil_skew_nozzle_esd",
        layers: ["propulsor"],
        modes: ["design"],
      },
      {
        id: "parametric_curves",
        label: "Parametric curves",
        studio: "propulsor",
        helpTopicId: "s3_analytics_nurbs",
        layers: ["propulsor"],
        modes: ["design"],
      },
      {
        id: "propulsor_verification",
        label: "Open-water & MRF",
        studio: "propulsor",
        helpTopicId: "s3_openwater_mrf_signoff",
        layers: ["propulsor", "flowfield"],
        modes: ["cfd", "post"],
      },
      {
        id: "self_propulsion",
        label: "Self-propulsion",
        studio: "selfprop",
        helpTopicId: "s4_coupled_selfprop_spiral",
        layers: ["hull", "propulsor", "flowfield", "waterplane"],
        modes: ["cfd", "post"],
      },
    ],
  },
  {
    id: "dynamics",
    step: "5",
    label: "Dynamics",
    studio: "dynamics",
    defaultSubject: "maneuvering_turning",
    modes: ["design", "post"],
    subjects: [
      {
        id: "maneuvering_turning",
        label: "Turning circle",
        studio: "dynamics",
        helpTopicId: "s2_fossen_maneuvering",
        layers: ["hull", "waterplane"],
        modes: ["design", "post"],
      },
      {
        id: "maneuvering_zigzag",
        label: "Zig-zag 10/10 & 20/20",
        studio: "dynamics",
        helpTopicId: "s2_fossen_maneuvering",
        layers: ["hull", "waterplane"],
        modes: ["design", "post"],
      },
      {
        id: "crash_stop",
        label: "Crash-stop",
        studio: "dynamics",
        helpTopicId: "s2_crash_stop_4q",
        layers: ["hull", "propulsor"],
        modes: ["design", "post"],
      },
      {
        id: "autopilot",
        label: "Mission autopilot",
        studio: "dynamics",
        helpTopicId: "s2_ilos_autopilot_replay",
        layers: ["hull", "waterplane"],
        modes: ["post"],
      },
      {
        id: "seakeeping",
        label: "Seakeeping & SHOL",
        studio: "dynamics",
        helpTopicId: "s2_seakeeping_polar_360",
        layers: ["hull", "waterplane"],
        modes: ["design", "post"],
      },
    ],
  },
  {
    id: "reports",
    step: "6",
    label: "Reports",
    studio: "reports",
    defaultSubject: "report_unified",
    modes: ["reports", "post"],
    subjects: [
      {
        id: "report_unified",
        label: "Master dossier",
        studio: "reports",
        helpTopicId: "s5_reports_hub",
        layers: ["hull", "propulsor", "waterplane"],
        modes: ["reports", "post"],
      },
      {
        id: "report_cfd",
        label: "CFD resistance",
        studio: "reports",
        helpTopicId: "s5_discipline_reports",
        layers: ["hull", "flowfield"],
        modes: ["reports"],
      },
      {
        id: "report_propulsor",
        label: "Propulsor",
        studio: "reports",
        helpTopicId: "s5_discipline_reports",
        layers: ["propulsor"],
        modes: ["reports"],
      },
      {
        id: "report_studies",
        label: "Studies DOE",
        studio: "reports",
        helpTopicId: "s4_analytics_rundb",
        layers: ["hull"],
        modes: ["reports"],
      },
      {
        id: "report_validation",
        label: "EFD validation",
        studio: "reports",
        helpTopicId: "s5_reports_hub",
        layers: ["hull"],
        modes: ["reports"],
        expertOnly: true,
      },
    ],
  },
];

export const SUBJECT_HELP_TOPIC: Record<InspectorSubjectId, string> = PIPELINE_TREE_SPEC.reduce(
  (acc, stage) => {
    for (const sub of stage.subjects) {
      acc[sub.id] = sub.helpTopicId;
    }
    return acc;
  },
  {} as Record<InspectorSubjectId, string>
);

export const SUBJECT_LAYER_KEYS: Record<InspectorSubjectId, SceneLayerKey[]> = PIPELINE_TREE_SPEC.reduce(
  (acc, stage) => {
    for (const sub of stage.subjects) {
      acc[sub.id] = sub.layers;
    }
    return acc;
  },
  {} as Record<InspectorSubjectId, SceneLayerKey[]>
);

export const SUBJECT_STAGE_MAP: Record<InspectorSubjectId, StudioId> = PIPELINE_TREE_SPEC.reduce(
  (acc, stage) => {
    for (const sub of stage.subjects) {
      acc[sub.id] = sub.studio;
    }
    return acc;
  },
  {} as Record<InspectorSubjectId, StudioId>
);

export const DEFAULT_SUBJECT_BY_STAGE: Partial<Record<StudioId, InspectorSubjectId>> = {
  cfd: "speed_waves",
  studies: "explorer",
  propulsor: "propulsor",
  selfprop: "self_propulsion",
  dynamics: "maneuvering_turning",
  reports: "report_unified",
};

export const REVIEW_CAPABLE_SUBJECTS: ReadonlySet<InspectorSubjectId> = new Set<InspectorSubjectId>([
  "hull_surface",
  "hull_checks",
  "resistance_results",
  "empirical_bench",
  "propulsor",
  "blade_sections",
  "parametric_curves",
  "propulsor_verification",
  "self_propulsion",
  "maneuvering_turning",
  "maneuvering_zigzag",
  "crash_stop",
  "autopilot",
  "seakeeping",
  "report_unified",
  "report_cfd",
  "report_propulsor",
  "report_studies",
  "report_validation",
]);

export function isReviewCapableSubject(subject?: InspectorSubjectId | null): boolean {
  return Boolean(subject && REVIEW_CAPABLE_SUBJECTS.has(subject));
}

export function getPreferredSetupTabForSubject(subject?: InspectorSubjectId | null): Exclude<WorkTabId, "Validation" | "Review" | "Explorer"> {
  if (!subject) return "Design";
  const st = SUBJECT_STAGE_MAP[subject];
  if (st === "cfd" || st === "selfprop") {
    return subject === "speed_waves" || subject === "solver_physics" || subject === "self_propulsion" ? "Solve" : "Design";
  }
  return "Design";
}

