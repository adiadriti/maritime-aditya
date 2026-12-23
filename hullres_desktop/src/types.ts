export type StudioId = "hull" | "cfd" | "propulsor" | "selfprop" | "dynamics" | "reports" | "studies";
export type UiComplexityTier = "guided" | "standard" | "expert";
export type ReportsSubTabId = "unified" | "cfd" | "propulsor" | "studies" | "validation";
export type WorkspaceLayoutMode = "split" | "3d_focus" | "quad_analytics";

export type WorkModeId = "design" | "cfd" | "post" | "reports";
export type WorkTabId = "Design" | "Solve" | "Review" | "Explorer" | "Validation";
export type InspectorDetailMode = "essential" | "all";
export type InspectorSubjectId =
  | "hull_surface"
  | "waterplane"
  | "appendages"
  | "propeller"
  | "flow_domain"
  | "refinements"
  | "flow_direction"
  | "hull_checks"
  | "speed_waves"
  | "solver_physics"
  | "resistance_results"
  | "explorer"
  | "empirical_bench"
  | "propulsor"
  | "blade_sections"
  | "parametric_curves"
  | "propulsor_verification"
  | "self_propulsion"
  | "maneuvering_turning"
  | "maneuvering_zigzag"
  | "crash_stop"
  | "autopilot"
  | "seakeeping"
  | "report_unified"
  | "report_cfd"
  | "report_propulsor"
  | "report_studies"
  | "report_validation";

export type SceneLayerKey =
  | "hull"
  | "domain"
  | "waterplane"
  | "propulsor"
  | "appendages"
  | "flowfield"
  | "mesh";

export type PipelineStageStatus = "blocked" | "ready" | "running" | "done" | "stale";

export interface ValidationFieldError {
  field: string;
  code: string;
  message: string;
  fix_stage?: StudioId;
  fix_subject?: InspectorSubjectId;
}

export interface StagePreflightItem {
  status: PipelineStageStatus;
  ready: boolean;
  blockers: ValidationFieldError[];
  warnings: ValidationFieldError[];
}

export interface PendingEditEntry {
  key: string;
  label: string;
  applied: number | string | boolean;
  pending: number | string | boolean;
}

export interface AsyncActionState {
  status: "idle" | "running" | "error" | "done";
  label?: string;
  error?: string;
}

export interface SubjectInspectorProps {
  state: StudioState;
  activeSubject?: InspectorSubjectId | null;
  onSelectSubject?: (subject: InspectorSubjectId | null) => void;
  detailMode?: InspectorDetailMode;
  onDetailModeChange?: (mode: InspectorDetailMode) => void;
  workTab?: Exclude<WorkTabId, "Validation">;
  validationErrors?: ValidationFieldError[];
  pendingEdits?: Record<string, PendingEditEntry>;
  onPendingEdit?: (key: string, entry: PendingEditEntry | null) => void;
  onUndo?: () => void;
  canUndo?: boolean;
  onOpenHelp?: (topicId?: string | null, label?: string | null) => void;
  onNavigateStage?: (stage: StudioId, subject?: InspectorSubjectId) => void;
}

export interface StageProvenanceInfo {
  tier: "T1_EMPIRICAL" | "T2_PANEL_BEM" | "T3_RANS_CERTIFIED" | string;
  tierLabel: string;
  stale: boolean;
  staleReason: string | null;
  hash?: string | null;
}

export interface PathChipProps {
  path: string;
  label?: string;
  onOpen?: (path: string) => void;
  compact?: boolean;
  className?: string;
}

export interface LinkedParamSummaryProps {
  label: string;
  value: string;
  sourceLabel: string;
  stale?: boolean;
  helpText?: string;
  onJumpToOwner?: () => void;
}

export interface ProvenanceBadgeProps {
  info: StageProvenanceInfo;
  compact?: boolean;
  scopeLabel?: string;
}

export interface ViewportVisibilityProps {
  layers: Record<SceneLayerKey, boolean>;
  onToggleLayer: (layer: SceneLayerKey) => void;
  onFocusSubject?: (subject: InspectorSubjectId) => void;
}

export interface AutoAssignFaceDelta {
  face_index: number;
  old_group: string;
  new_group: string;
  confidence?: string;
}

export interface AutoAssignFacesSummary {
  total_faces: number;
  assigned_faces: number;
  changed_count: number;
  changed_faces: AutoAssignFaceDelta[];
  group_counts: Record<string, number>;
  previous_hull_groups: Record<string, number[] | string>;
  confidence?: string;
  note?: string;
}

export interface MissingEvidenceItem {
  key: string;
  label: string;
  reason: string;
  action_stage?: StudioId;
  action_subject?: InspectorSubjectId;
  action_label?: string;
}

export interface LoadedRunMeta {
  run_id: number;
  label: string;
  kind: string;
  R_T_N?: number | null;
  work_dir?: string;
  work_dir_R_T_N?: number | null;
  cells?: number | null;
  mesh_factor?: number | null;
  timestamp?: string;
  source_name?: string;
  diff_keys?: string[];
  note?: string;
}

export interface StudioPreflightMap {
  can_solve_resistance?: boolean;
  can_estimate_empirical?: boolean;
  can_design_propulsor?: boolean;
  can_run_selfprop_surrogate?: boolean;
  can_run_selfprop_cfd?: boolean;
  can_build_reports?: boolean;
  hull?: StagePreflightItem;
  cfd?: StagePreflightItem;
  studies?: StagePreflightItem;
  propulsor?: StagePreflightItem;
  selfprop?: StagePreflightItem;
  dynamics?: StagePreflightItem;
  reports?: StagePreflightItem;
  [key: string]: StagePreflightItem | boolean | undefined;
}

export type HubShapeId =
  | "cylindrical"
  | "conical_tapered"
  | "spherical_barrel_cpp"
  | "flared_pod"
  | "pumpjet_flow_guide";

export type BossCapShapeId =
  | "ogive_dome"
  | "conical_naval"
  | "truncated_vortex_damping"
  | "costa_bulb"
  | "pbcf_finned";

export type RealisticEnvelopeMode =
  | "auto"
  | "naval_combatant"
  | "naval_opv_survey"
  | "merchant_slow_full"
  | "merchant_fast_fine"
  | "tug_offshore_workboat"
  | "ice_polar_vessel"
  | "subsurface_pumpjet"
  | "manual_strict";

export interface RealisticEnvelopePayload {
  available?: boolean;
  archetype?: string;
  archetype_id?: string;
  archetype_label?: string;
  classification_reason?: string;
  mode?: RealisticEnvelopeMode | string;
  scale_regime?: string;
  enforced?: boolean;
  badge_summary?: string;
  badge_text?: string;
  invariants?: Record<string, any>;
  diameter_law?: {
    D_over_T_min?: number;
    D_over_T_target?: number;
    D_over_T_max?: number;
    D_user_m?: number | null;
    D_recommended_m?: number;
    D_applied_m?: number;
    D_over_T_applied?: number;
    diameter_adjusted?: boolean;
    lock_user_diameter?: boolean;
  };
  clearances?: {
    tip_clearance_over_D_min?: number;
    keel_clearance_over_D_min?: number;
    z_shaft_recommended_m?: number;
    shaft_immersion_m?: number;
    tip_clearance_m?: number;
    tip_clearance_over_D?: number;
  };
  mcr_structural_point?: {
    label?: string;
    speed_ms?: number;
    speed_kn?: number;
    Fn_mcr?: number;
    thrust_per_shaft_N?: number;
    thrust_per_shaft_kN?: number;
    V_A_mcr_ms?: number;
    rpm_mcr?: number;
    P_D_mcr_per_shaft_kW?: number;
    P_B_mcr_per_shaft_kW?: number;
    P_D_mcr_total_MW?: number;
    sigma_07R_mcr?: number;
    ae_a0_burrill_keller_mcr?: number;
    ae_a0_min?: number;
    ae_a0_max?: number;
    ae_a0_target?: number;
    toc_outer_floor?: number;
    t_tip_over_D_floor?: number;
  };
  service_cruise_point?: {
    label?: string;
    speed_ms?: number;
    speed_kn?: number;
    Fn_service?: number;
    thrust_per_shaft_N?: number;
    thrust_per_shaft_kN?: number;
    rpm_service?: number;
    P_D_service_per_shaft_kW?: number;
    max_pressure_pulse_kPa?: number;
    skew_min_deg?: number;
    skew_max_deg?: number;
    recommended_Z?: number;
  };
  [key: string]: any;
}

export interface PropulsorShaftInstance {
  index: number;
  id: string;
  label: string;
  cfd_m?: [number, number, number] | number[];
  model_m?: [number, number, number] | number[];
  ship_cfd_m?: [number, number, number] | number[];
  hand?: "right" | "left" | string;
  mirror_y_from_primary?: boolean;
  delta_from_primary_model_m?: [number, number, number] | number[];
}

export interface PropulsorShaftLayout {
  n_propellers: number;
  arrangement: "single" | "twin_outward" | "twin_inward" | "twin_auto" | "triple" | "quad" | string;
  y_sym_model?: number;
  shafts: PropulsorShaftInstance[];
}

export interface PropulsorTournamentCandidate {
  rank: number;
  id: string;
  is_winner?: boolean;
  label: string;
  n_propellers: number;
  arrangement?: string;
  kind: "fpp" | "cpp" | string;
  propulsor_family?: string;
  nozzle_enabled?: boolean;
  nozzle_profile?: "none" | "19A" | "37" | "33" | "pumpjet_33" | "waterjet" | string;
  Z: number;
  D_m: number;
  rpm: number;
  P_D_07?: number;
  AE_A0?: number;
  esd_summary?: string;
  esd_flags?: {
    pbcf?: boolean;
    pss?: boolean;
    twisted_rudder?: boolean;
    costa_bulb?: boolean;
  };
  eta_0?: number;
  eta_D: number;
  eta_BP?: number;
  bollard_pull_t?: number | null;
  P_D_per_shaft_kW?: number;
  P_D_total_kW: number;
  dp_1BPF_kPa: number;
  eri: number;
  urn_margin_dB: number;
  cis_kn?: number;
  sf_min: number;
  compliant: boolean;
  bottleneck_gates?: string[];
  failed_gates?: string[];
  rationale?: string;
  apply_patch?: Record<string, any>;
  [key: string]: any;
}

export interface PropulsorArchitectureTournament {
  available?: boolean;
  enabled?: boolean;
  archetype?: string;
  hull_topology?: string;
  high_speed_regime?: "propeller_or_duct" | "pumpjet" | "waterjet_recommended" | string;
  waterjet_assessment?: {
    recommended?: boolean;
    V_S_knots?: number;
    Fn?: number;
    eta_D_waterjet_est?: number;
    P_D_total_waterjet_kW?: number;
    rationale?: string;
  } | null;
  evaluated_count?: number;
  n_evaluated?: number;
  compliant_count?: number;
  n_compliant?: number;
  selection_rationale?: string;
  winner_id?: string;
  winner_label?: string;
  winner_patch?: Record<string, any>;
  candidates: PropulsorTournamentCandidate[];
  [key: string]: any;
}

export interface RecommendedSystemUpgradePayload {
  available?: boolean;
  needed?: boolean;
  severity?: "action_required" | "advisory" | string;
  headline?: string;
  summary?: string;
  bottleneck_gates?: string[];
  relaxations_applied?: string[];
  changes?: Array<{ param: string; from: any; to: any; label: string }>;
  projected_kpis?: Record<string, any>;
  locked_kpis?: Record<string, any>;
  upgraded_kpis?: Record<string, any>;
  apply_patch?: Record<string, any>;
  [key: string]: any;
}

export interface AutoSetupDiagnosticPayload {
  available?: boolean;
  hull_filename?: string;
  detected_units?: string;
  units_detected?: string;
  units_label?: string;
  applied_units_scale?: number;
  units_scale_applied?: number;
  cad_units_scale_applied?: number;
  detected_up_axis?: string;
  up_axis_detected?: string;
  detected_length_axis?: string;
  length_axis_detected?: string;
  bow_flipped?: boolean;
  y_centerline_shift_m?: number;
  y_symmetry_m?: number;
  symmetry_mode?: string;
  symmetry_kind?: string;
  centered_transverse?: boolean;
  topology?: string;
  topology_label?: string;
  archetype?: string;
  operating_regime?: string;
  regime_label?: string;
  n_hulls?: number;
  b_demi_m?: number | null;
  y_demi_m?: number | null;
  native_length_m?: number;
  lwl_m?: number;
  bwl_m?: number;
  L_m?: number;
  B_m?: number;
  H_m?: number;
  inferred_draft_m?: number;
  T_design_m?: number;
  inferred_speed_ms?: number;
  V_service_ms?: number;
  inferred_speed_kn?: number;
  V_service_kn?: number;
  inferred_froude?: number;
  Fn_target?: number;
  water_type?: string;
  bollard_mode?: boolean;
  submerged_mode?: boolean;
  scale_regime?: "model" | "full_scale" | string;
  scale_ambiguous_model_vs_ship?: boolean;
  suggested_scale_mode?: "model" | "full_scale" | string;
  suggested_model_scale_lambda?: number;
  model_scale_lambda?: number;
  scale_rationale?: string;
  recommended_n_propellers?: number;
  recommended_arrangement?: string;
  notes?: string[];
  rationale?: string;
  override_presets?: {
    full_scale_patch?: Record<string, any>;
    model_scale_patch?: Record<string, any>;
    [key: string]: any;
  };
  [key: string]: any;
}

export interface DynamicsRemediationSummary {
  available?: boolean;
  enabled?: boolean;
  needed?: boolean;
  applied?: boolean;
  auto_remediated?: boolean;
  remediated?: boolean;
  all_gates_passed?: boolean;
  criteria_profile?: string;
  criteria_selected?: string;
  regime_detected?: string;
  summary?: string;
  actions_applied?: string[];
  parameter_updates?: Record<string, any>;
  before_kpis?: Record<string, any>;
  after_kpis?: Record<string, any>;
  recommended_rudder_upgrade?: Record<string, any> | null;
  safe_envelope?: {
    recommended_speed_kn?: number;
    V_opt_kn?: number;
    preferred_heading_sector?: string;
    heading_sector?: string;
    [key: string]: any;
  } | null;
  safe_operating_envelope?: {
    V_opt_kn?: number;
    recommended_heading_sector_deg?: [number, number] | number[];
    [key: string]: any;
  } | null;
  [key: string]: any;
}

export interface AutoPilotLiveProgress {
  stage: number;
  stage_id: string;
  title: string;
  detail: string;
  pct: number;
  pass_num?: number;
}

export interface AutoSynthesizeStageStep {
  stage?: number | string;
  id?: string;
  label?: string;
  title?: string;
  status?: "pass" | "remediated" | "warn" | string;
  summary?: string;
  detail?: string;
  kpis?: Record<string, any>;
  [key: string]: any;
}

export interface AutoSynthesizeRequest {
  run_cfd_signoff?: boolean;
  use_gpu?: boolean;
  lock_speed?: boolean;
  lock_draft?: boolean;
  lock_scale_regime?: boolean;
  lock_arrangement?: boolean;
  lock_diameter?: boolean;
  max_spiral_passes?: number;
  auto_remediate_dynamics?: boolean;
  build_unified_dossier?: boolean;
  [key: string]: any;
}

export interface AutoSynthesizeResponse {
  ok: boolean;
  converged?: boolean;
  overall_verdict?: "CERTIFIED" | "UPGRADE_RECOMMENDED" | string;
  elapsed_s?: number;
  spiral_passes?: number;
  summary?: string;
  stage_log?: Array<string | AutoSynthesizeStageStep>;
  auto_setup_diagnostic?: AutoSetupDiagnosticPayload | null;
  architecture_tournament?: PropulsorArchitectureTournament | null;
  recommended_system_upgrade?: RecommendedSystemUpgradePayload | null;
  spiral_convergence?: Record<string, any> | null;
  dynamics_remediation?: DynamicsRemediationSummary | null;
  unified_dossier?: { html?: string | null; pdf?: string | null } | null;
  state: StudioState;
  [key: string]: any;
}

export interface ScorecardTile {
  id: string;
  label: string;
  value: string;
  sub: string;
  tone: "good" | "warn" | "bad";
}

export interface ParetoCandidate {
  id: string;
  design_id: string;
  stage: string;
  is_winner?: boolean;
  is_pareto?: boolean;
  feasible?: boolean;
  Z: number;
  AE_A0: number;
  P_D_07R: number;
  skew_tip_deg: number;
  P_D_kW: number;
  dp_1BPF_kPa: number;
  back_cavitation_pct: number;
  eta_0: number;
  params: Record<string, any>;
}

export interface CavityPolarData {
  side: "back" | "face";
  hub_ratio: number;
  theta_deg: number[];
  r_over_R: number[];
  delta_mm: number[][];
  peak_delta_mm: number;
  max_area_pct: number;
  eri: number;
  risk_class: string;
  blade_outlines: Array<{ blade_index: number; primary: boolean; points: number[][] }>;
}

export interface URNData {
  available: boolean;
  notation?: string;
  oaspl_dB?: number;
  rnl_oaspl_dB?: number;
  sl_oaspl_dB?: number;
  lloyds_mirror_applied?: boolean;
  margin_dB?: number;
  compliant?: boolean;
  f_hz?: number[];
  spl_total_dB?: number[];
  rnl_dB?: number[];
  sl_dB?: number[];
  tip_vortex_dB?: number[];
  sheet_collapse_dB?: number[];
  bpm_te_dB?: number[];
  bpf_hz?: number[];
  bpf_dB?: number[];
  limits?: Record<string, number[]>;
}

export interface RadialNurbsData {
  available: boolean;
  engine?: string;
  params: {
    Z: number;
    D_m: number;
    hub_ratio: number;
    rpm: number;
    pd_07: number;
    ae_a0: number;
    kaplan_duct: boolean;
    pitch_ctrl: number[];
    chord_shape_ctrl: number[];
    chord_weights: number[];
    skew_ctrl_deg: number[];
    rake_total_over_D_ctrl: number[];
    thickness_over_D_ctrl: number[];
    camber_f_over_c_ctrl: number[];
    fillet: {
      enabled: boolean;
      r_le_over_t: number;
      r_mid_suction_over_t: number;
      r_mid_pressure_over_t: number;
      r_te_over_t: number;
      compound_r2_over_r1: number;
    };
  };
  greville_u: number[];
  greville_r_over_R: number[];
  curves: {
    r_over_R: number[];
    u: number[];
    pitch_over_D: number[];
    d2pd_du2: number[];
    c_over_D: number[];
    d2c_du2: number[];
    skew_deg: number[];
    d2skew_du2: number[];
    rake_total_over_D: number[];
    t_over_D: number[];
    f_over_c: number[];
  };
  variable_fillet: {
    spec: Record<string, any>;
    xi: number[];
    r_suction_mm: number[];
    r_pressure_mm: number[];
    r_mean_mm: number[];
    r2_skirt_mm: number[];
    t_root_mm: number;
    c_root_mm: number;
  };
  fairness: {
    fairness_ok: boolean;
    fairness_penalty: number;
    chord_slope_flips: number;
    pitch_inflections: number;
    skew_inflections: number;
    thickness_monotone: boolean;
    tip_hook_free: boolean;
    bending_energy: number;
    surface_curvature?: Record<string, number>;
  };
}

export interface CampbellData {
  Z: number;
  design_rpm: number;
  max_rpm: number;
  f_wet_hz: number[];
  f_dry_hz: number[];
  f_1bpf_hz: number;
  min_separation_pct: number;
  resonance_free_15pct: boolean;
}

export interface ProjectInspectionInfo {
  path: string;
  filename: string;
  format: "amsproj" | "yaml";
  file_size_bytes: number;
  project_name: string;
  studio_version: string;
  saved_at?: string | null;
  include_results_saved: boolean;
  has_hull_cad: boolean;
  hull_name?: string | null;
  has_cfd_results: boolean;
  has_blade_results: boolean;
  has_studies: boolean;
  has_any_results: boolean;
  summary?: Record<string, any>;
}

export type ProjectMenuAction =
  | "new"
  | "open_hull"
  | "demo"
  | "demo_transom"
  | "open_modal"
  | "open_with_results"
  | "open_without_results"
  | "save_modal"
  | "save_with_results"
  | "save_without_results"
  | "clear_results"
  | "clear_recent";

export interface HelpTopic {
  id: string;
  group: string;
  raw_group: string;
  title: string;
  keys: string[];
  what: string;
  why: string;
  outputs?: string[];
  read: string;
  where: string;
  related: string[];
  inputs: Array<[string, string, string]>;
  cards: Array<{ card: string; rows: Array<[string, string, string]> }>;
}

export interface LiveRequirementItem {
  name: string;
  status: "ok" | "warn" | "info";
  detail: string;
  fix: string | null;
}

export interface HelpCatalogResponse {
  groups: string[];
  topics: HelpTopic[];
  card_topics: Record<string, string>;
  studio_groups: Record<string, string[]>;
  studio_overview_topic: Record<string, string>;
  live_requirements: LiveRequirementItem[];
}

export interface CellBudgetData {
  available: boolean;
  total?: number;
  boi?: number;
  free_surface_prisms?: number;
  hull_prisms?: number;
  core?: number;
  calibration?: number;
  memory_gb?: number;
  vram_dp_gb?: number;
  vram_sp_gb?: number;
  gpu_vram_avail_gb?: number | null;
  gpu_fits?: boolean;
  gci_levels?: {
    coarse: number;
    medium: number;
    fine: number;
  };
}

export interface SeaTrialWaveComponent {
  amp_m: number;
  omega_rad_s: number;
  omega_e_rad_s: number;
  omega_e_signed_rad_s?: number;
  phase_sign?: number;
  k_rad_m: number;
  heading_deg: number;
  phase_rad: number;
}

export interface SeaTrialReplayPayload {
  title: string;
  kind?: "turning_circle" | "zigzag" | "crash_stop" | "autopilot" | "seakeeping" | "maneuver" | string;
  L_m: number;
  U0_ms: number;
  n0_rps: number;
  is_cpp?: boolean;
  propulsor_kind?: string;
  cpp_mode?: string;
  n_propellers?: number;
  Z_blades?: number;
  D_prop_m?: number | null;
  phi_07_design_deg?: number;
  markers?: Record<string, any>;
  wave_components?: SeaTrialWaveComponent[];
  bow_acc_g?: number[];
  waypoints_m: Array<[number, number]>;
  t_s: number[];
  x_m: number[];
  y_m: number[];
  z_m: number[];
  phi_deg: number[];
  theta_deg: number[];
  psi_deg: number[];
  u_ms: number[];
  v_ms: number[];
  n_rps: number[];
  pitch_norm: number[];
  cpp_pitch_deg?: number[];
  delta_deg: number[];
  frames?: Array<{ cpp_pitch_deg?: number; [key: string]: any }>;
}

export interface FossenCrashStopData {
  machinery_mode_requested: string;
  machinery_mode: string;
  machinery_label: string;
  modes_available: Array<{ id: string; label: string }>;
  astern_rpm_ratio: number;
  rudder_hold_deg: number;
  cpp_slew_time_s?: number;
  cpp_ahead_pitch_deg?: number;
  cpp_astern_pitch_deg?: number;
  single_screw_walk_active: boolean;
  imo_track_reach_limit_L: number;
  track_reach_pass: boolean;
  track_reach_m: number;
  track_reach_over_L: number;
  head_reach_m: number;
  head_reach_over_L: number;
  lateral_deviation_m: number;
  lateral_deviation_over_L: number;
  final_heading_deg: number;
  stop_time_s: number;
  shaft_reversal_time_s: number;
  peak_astern_thrust_N: number;
  t_s: number[];
  x_over_L: number[];
  y_over_L: number[];
  u_over_U0: number[];
  n_over_n0: number[];
  pitch_norm: number[];
  cpp_pitch_deg?: number[];
  X_prop_N: number[];
  psi_deg: number[];
  replay_3d?: SeaTrialReplayPayload;
}

export interface FossenAutopilotData {
  mission_id: string;
  mission_label: string;
  propulsor_kind?: string;
  cpp_mode?: string;
  presets: Array<{ id: string; label: string; waypoints_over_L: Array<[number, number]> }>;
  waypoints_over_L: Array<[number, number]>;
  environment: {
    current_speed_kn: number;
    current_dir_deg: number;
    wind_speed_kn: number;
    wind_dir_deg: number;
    include_waves: boolean;
    lookahead_L: number;
  };
  gains: {
    Kp: number;
    Kd_s: number;
    Ki_1_s: number;
    kappa_ilos: number;
  };
  metrics: {
    cross_track_rms_L: number;
    cross_track_rms_m: number;
    cross_track_max_L: number;
    mean_crab_angle_deg: number;
    max_rudder_deg: number;
    mission_duration_s: number;
    waypoints_completed: number;
    waypoints_total: number;
  };
  t_s: number[];
  x_over_L: number[];
  y_over_L: number[];
  psi_deg: number[];
  psi_cmd_deg: number[];
  delta_deg: number[];
  cross_track_over_L: number[];
  crab_deg: number[];
  u_over_U0: number[];
  cpp_pitch_deg?: number[];
  replay_3d?: SeaTrialReplayPayload;
}

export interface FossenSeakeepingData {
  available: boolean;
  replay_3d?: SeaTrialReplayPayload;
  criteria_id: string;
  criteria_label: string;
  solver_tier?: string;
  solver_tier_requested?: string;
  solver_tier_status?: string;
  solver_method_label?: string;
  section_method?: string;
  close_fit_2p5d?: boolean;
  cummins_ready?: boolean;
  cummins_kernel?: Record<string, any> | null;
  mii_per_min?: number;
  slams_per_hour?: number;
  wetnesses_per_hour?: number;
  shol_operable?: boolean;
  shol_vert_vel_rms_ms?: number;
  shol_lat_acc_g?: number;
  presets: Array<{ id: string; label: string }>;
  limits: Record<string, any>;
  sea_state: {
    Hs_m: number;
    Tp_s: number;
    gamma: number;
    active_heading_deg: number;
    L_ship_m: number;
    U0_ship_kn: number;
  };
  operability_index_pct: number;
  design_point: {
    operable: boolean;
    max_utilization_pct: number;
    governing_criterion: string;
    heave_rms_m: number;
    roll_rms_deg: number;
    pitch_rms_deg: number;
    bridge_vert_acc_g: number;
    bridge_lat_acc_g: number;
    fp_vert_acc_g: number;
    msi_2h_pct: number;
    mii_per_min?: number;
    slamming_prob_pct: number;
    slams_per_hour?: number;
    deck_wetness_prob_pct: number;
    wetnesses_per_hour?: number;
    prop_emergence_prob_pct: number;
    shol_operable?: boolean;
    shol_vert_vel_rms_ms?: number;
    shol_lat_acc_g?: number;
  };
  rao_curves: {
    omega_rad_s: number[];
    lam_over_L: number[];
    S_wave_m2s: number[];
    heave_m_per_m: number[];
    roll_deg_per_m: number[];
    pitch_deg_per_m: number[];
    bow_acc_g_per_m: number[];
  };
  polar_360: {
    headings_deg: number[];
    speed_rings_kn: number[];
    cells: Array<
      Array<{
        util_pct: number;
        operable: boolean;
        governing: string;
        roll_rms_deg: number;
        pitch_rms_deg: number;
      }>
    >;
    limiting_Hs_m: number[];
    limiting_governing: string[];
    min_limiting_Hs_m: number;
    max_limiting_Hs_m: number;
  };
  shol_polar?: {
    available?: boolean;
    spot_label?: string;
    spot_xyz_m?: number[];
    operability_index_pct?: number;
    headings_deg: number[];
    speed_rings_kn: number[];
    cells: Array<
      Array<{
        util_pct: number;
        operable: boolean;
        governing: string;
        roll_rms_deg: number;
        pitch_rms_deg: number;
      }>
    >;
    limiting_Hs_m: number[];
    limiting_governing: string[];
    min_limiting_Hs_m: number;
    max_limiting_Hs_m: number;
    design_point?: Record<string, any>;
  } | null;
  polar_shol?: Record<string, any> | null;
}

export interface ParametricCurvesPayload {
  available?: boolean;
  engine?: string;
  Z?: number;
  D_m?: number;
  R_m?: number;
  hub_ratio?: number;
  hand?: string;
  kind?: string;
  kaplan_duct?: boolean;
  ice_class?: string;
  laws?: {
    pitch?: {
      p_hub_ratio?: number;
      p_07_over_D?: number;
      p_tip_ratio?: number;
      r_max_pitch?: number;
      root_unload_exp?: number;
      tip_unload_exp?: number;
    };
    chord?: {
      expanded_area_ratio?: number;
      r_cmax_over_R?: number;
      c_hub_over_cmax?: number;
      c_tip_over_cmax?: number;
      tip_roundness_kaplan?: number;
      kaplan_duct?: boolean;
    };
    skew?: {
      skew_tip_deg?: number;
      r_zero_cross?: number;
      forward_belly_deg?: number;
      tip_sweep_exponent?: number;
    };
    rake_kappel?: {
      rake_deg?: number;
      tip_rake_over_D?: number;
      tip_rake_start_r?: number;
      tip_rake_exponent?: number;
    };
    thickness?: {
      t_hub_over_D?: number;
      t_07_over_D?: number;
      t_tip_over_D?: number;
      taper_exponent?: number;
    };
    camber?: {
      f_hub_over_c?: number;
      f_07_over_c?: number;
      f_tip_over_c?: number;
      r_fmax?: number;
      camber_scale?: number;
    };
    foil_2d?: {
      foil_root_family?: string;
      foil_tip_family?: string;
      r_blend_center?: number;
      x_tmax?: number;
      x_fmax?: number;
      r_le_scale?: number;
      te_thickness_over_c?: number;
    };
  };
  control_polygons?: Record<string, { r_cp: number[]; val_cp: number[] }>;
  sampled_curves?: Record<string, number[]>;
  foil_sections?: Record<string, Record<string, any>>;
  c2_fairness?: {
    c2_smooth_ok?: boolean;
    thickness_monotone?: boolean;
    working_span_toc_monotone?: boolean;
    chord_unimodal?: boolean;
    chord_slope_flips?: number;
    ae_a0_target?: number;
    ae_a0_integrated?: number;
  };
}

export interface DesignProcedureStageItem {
  stage: number;
  id?: string;
  title: string;
  method?: string;
  metric: string;
  status: string;
}

export interface ParametricCurveOptimizationSnapshot {
  pd_kw?: number;
  eta_0?: number;
  dp_1bpf_kpa?: number;
  cis_kn?: number;
  cis_tip_vortex_kn?: number;
  urn_oaspl_db?: number;
  eri?: number;
  tip_rake_over_D?: number;
  tip_rake_start_r?: number;
  ae_a0?: number;
  p_07_over_D?: number;
  skew_tip_deg?: number;
  hard_gates_passed?: boolean;
}

export interface ParametricCurveOptimizationPayload {
  available?: boolean;
  engine?: string;
  objective_focus?: "balanced" | "min_power" | "cavitation_stealth" | string;
  objective_label?: string;
  include_tip_rake?: boolean;
  kaplan_duct?: boolean;
  n_candidates_evaluated?: number;
  n_finalists_bem3d?: number;
  n_feasible_5gate?: number;
  winner_id?: string;
  improved_vs_baseline?: boolean;
  post_bem_immutable_sha256?: string;
  baseline?: ParametricCurveOptimizationSnapshot;
  optimized?: ParametricCurveOptimizationSnapshot;
  deltas?: {
    power_saved_kw?: number;
    power_saved_pct?: number;
    pd_delta_kw?: number;
    pd_delta_pct?: number;
    eta_0_gain_abs?: number;
    eta_0_gain_rel_pct?: number;
    dp_1bpf_delta_kpa?: number;
    dp_1bpf_delta_pct?: number;
    cis_gain_kn?: number;
    cis_tip_vortex_gain_kn?: number;
    urn_delta_db?: number;
    eri_delta?: number;
    tip_rake_delta_over_D?: number;
  };
  pareto_front?: Array<Record<string, any>>;
}

export interface FoilSection2DPayload {
  available: boolean;
  foil_family?: string;
  hub_ratio: number;
  D_m: number;
  planform: Array<{
    r_over_R: number;
    c_over_R: number;
    skew_over_R: number;
    x_le_over_R: number;
    x_te_over_R: number;
  }>;
  sections: Array<{
    r_over_R: number;
    chord_mm: number;
    phi_deg: number;
    t_over_c: number;
    f_over_c: number;
    x_up: number[];
    y_up: number[];
    x_lo: number[];
    y_lo: number[];
  }>;
}

export interface StudioState {
  project: {
    name: string;
    config_path: string | null;
    archive_path?: string | null;
    work_dir: string;
    dirty: boolean;
    has_cfd_results?: boolean;
    has_blade_results?: boolean;
    has_any_results?: boolean;
    hull_loaded: boolean;
    hull_name: string | null;
    hull_path: string | null;
    hull_kind: string | null;
    n_faces: number;
    watertight: boolean;
    symmetry: { kind: string; side: string | null };
    symmetry_mode: string;
    scale_ratio: number;
    recent_projects: string[];
    templates: Array<{ id: string; name: string; description: string }>;
    validated_benchmarks?: Array<{ id: string; name: string; subtitle: string; path: string; size_kb?: number }>;
    validation_reports?: { html?: string | null; pdf?: string | null };
    auto_setup_diagnostic?: AutoSetupDiagnosticPayload | null;
    cfg: Record<string, any>;
  };
  hardware: {
    gpu: { available: boolean; name: string | null; vram_mib: number; label: string };
    ansys_installations: Array<{
      code: number;
      dotted: string;
      label: string;
      fluent_label: string;
      env_var: string;
      root_path: string;
      fluent_ok: boolean;
    }>;
    active_fluent_label: string;
    cpu_count: number;
  };
  hull_details?: {
    dims_rows: Array<{ metric: string; value: string }>;
    detected_features: Array<{ metric: string; value: string }>;
    warnings: string[];
    check_summary: string | null;
  };
  boundaries?: {
    domain_sides: Array<{ side: string; role: string; fluent_type: string; choices: string[]; area_m2: number | null }>;
    hull_faces: Array<{ index: number; name: string; group: string; role: string; fluent_type: string; area_m2: number }>;
    last_auto_assign?: AutoAssignFacesSummary | null;
  };
  scene_overlays?: {
    domain_model: Record<string, number> | null;
    domain_cfd: Record<string, any> | null;
    symmetry_is_half?: boolean;
    y_sym_model?: number;
    bois: Array<Record<string, any>>;
    boi_selected: string | null;
    propeller_disks: Array<Record<string, any>>;
  };
  mesh_details?: {
    quality: string;
    size_factor: number;
    quality_rows: Array<{ metric: string; value: string }>;
    effective_rows: Array<{ metric: string; value: string }>;
    cell_budget?: CellBudgetData;
    yplus_recommended: number | null;
    yplus_reco_text: string;
    yplus_table: Array<{ metric: string; value: string }>;
    refinement_rows: Array<{ name: string; factor: number; enabled: boolean }>;
    mesh_file_exists: boolean;
  };
  hydro: {
    z_wl: number;
    keel_z: number;
    top_z: number;
    draft: number;
    waterline_mode?: string;
    draft_ap?: number;
    draft_fp?: number;
    lpp?: number | null;
    trim_deg: number;
    heel_deg: number;
    drift_deg: number;
    rho?: number;
    mu?: number;
    speed_ms: number;
    speed_kn: number;
    froude: number;
    reynolds: number;
    kg_unknown?: boolean;
    summary: Record<string, number | string>;
    stability_rows: Array<{ metric: string; value: string }>;
    stability_warnings: string[];
    holtrop_curve: Array<{ speed_kn: number; R_T_N: number; P_E_W: number; C_T: number; Fn: number }>;
    curves?: {
      available: boolean;
      draft_m?: number[];
      disp_kg?: number[];
      wsa_m2?: number[];
      heel_deg?: number[];
      gz_m?: number[];
      gm_m?: number | null;
      displacement_t?: number;
      gz_method?: string | null;
      sac_x_norm?: number[];
      sac_area_m2?: number[];
      lcb_norm?: number;
      am_m2?: number;
    };
    prism: {
      target_yplus: number;
      first_height_mm: number;
      n_layers: number;
      growth: number;
      total_thickness_mm: number;
    } | null;
  };
  waves_preview: {
    enabled: boolean;
    preset_id?: string;
    presets?: Array<{ id: string; short: string; label: string; kind: string }>;
    is_irregular?: boolean;
    scale_ratio?: number;
    wavelength_m?: number;
    wavelength_over_L?: number;
    steepness_H_over_lambda?: number;
    breaking_risk?: boolean;
    breaking_ratio?: number;
    added_resistance_est_N?: number;
    added_resistance_ship_kN?: number;
    sea_margin_wave_pct?: number;
    wave_height_m?: number;
    wave_period_model_s?: number;
    wave_height_ship_m?: number;
    wave_period_ship_s?: number;
    f_encounter_hz?: number;
    T_encounter_s?: number;
    heading_deg?: number;
    spectrum?: string;
    spectral?: {
      omega_rad_s: number[];
      S_m2s: number[];
      rao_kN_per_m2: number[];
    } | null;
  };
  cfd_extras?: {
    speed_unit: string;
    speed_given: number;
    attitude_mode?: string;
    form_factor_mode?: string;
    sweep_guard_warning?: string | null;
    sweep_preview: Array<{ idx: number; V_ms: number; V_kn: number; Fn: number; yplus_est: number | null }>;
    propeller_summary?: Record<string, any>;
    continue_available: boolean;
    run_queue: { describe: string; jobs: Array<Record<string, any>> };
    post_pictures: Array<{ key: string; title: string; path: string }>;
  };
  cfd_results: {
    available: boolean;
    work_dir: string;
    headline: Record<string, any> | null;
    sweep_points: Array<Record<string, any>>;
    refinement?: Record<string, any> | null;
    interactive_charts?: Record<
      string,
      {
        title: string;
        traces: Array<{ name: string; type: string; yaxis: string; x: number[]; y: number[] }>;
      }
    >;
    theory_groups?: Array<{
      id: string;
      title: string;
      intro?: string;
      rows: Array<{ quantity: string; theory: string; cfd: string; compare?: string; source?: string }>;
    }>;
    reports: Record<string, string>;
  };
  blade: {
    inputs: Record<string, any>;
    has_result: boolean;
    pending_resynth?: boolean;
    auto_reset_notices?: string[];
    multifidelity?: {
      enabled: boolean;
      release_qualified: false;
      fidelity_label: string;
      live_cfd_count: number;
      proxy_evaluations: number;
      n_lf_evaluated: number;
      n_hf_evaluated: number;
      forecast_check?: {
        count: number;
        level: number;
        rmse_kW: number | null;
        coverage: number | null;
        calibrated: boolean;
      };
      recommendation: string;
      validation_scope: string;
    } | null;
    is_imported?: boolean;
    rating?: {
      source: string;
      rpm: number;
      thrust_N: number;
      torque_Nm: number;
      delivered_power_W: number;
      J?: number;
      KT?: number;
      KQ?: number;
      eta_0?: number;
      basis: string;
      thrust_error_pct: number;
      matched: boolean;
      [key: string]: unknown;
    } | null;
    converged?: boolean;
    status_pill?: string;
    active_candidate_id?: string;
    headline?: string;
    warnings?: string[];
    scorecards?: ScorecardTile[];
    kpi_rows?: Array<{ metric: string; value: string }>;
    stations?: Array<Record<string, number>>;
    foil_sections_2d?: FoilSection2DPayload | null;
    pareto?: { pulse_limit_kPa: number; candidates: ParetoCandidate[] };
    cavity_polar_back?: CavityPolarData;
    cavity_polar_face?: CavityPolarData;
    urn?: URNData;
    campbell?: CampbellData;
    open_water?: {
      J: number[];
      KT: number[];
      KQ10: number[];
      eta_0: number[];
      design_J: number;
      rans_point: {
        J: number;
        KT: number;
        KQ10: number;
        eta_0: number;
        mesh_cells: number;
        mrf_mode?: string;
        min_oq?: number;
        T_N?: number;
        Q_Nm?: number;
        KT_err_pct?: number;
        KQ10_err_pct?: number;
        has_mrf_mesh?: boolean;
        operating_points?: Array<Record<string, any>>;
      } | null;
      rans_curve?: {
        J: number[];
        KT: number[];
        KQ10: number[];
        eta_0: number[];
      } | null;
      bseries_curve?: {
        label: string;
        design_J: number;
        J: number[];
        KT: number[];
        KQ10: number[];
        eta_0: number[];
      } | null;
    };
    wake_vs_openwater?: {
      available: boolean;
      reason?: string;
      power_method?: "matched_thrust_lifting_line";
      wake_basis?: "circumferential_mean" | "uniform_mean";
      stock_acoustics_available?: boolean;
      adriti_label?: string;
      openwater_label?: string;
      openwater_short?: string;
      power_unit?: string;
      summary?: {
        Z_adriti: number;
        Z_ow: number;
        D_m: number;
        T_req_N: number;
        w_eff: number;
        pd07_adriti: number;
        pd_ow: number;
        ae_adriti: number;
        ae_ow: number;
        skew_adriti_deg: number;
        skew_ow_deg: number;
        rpm_adriti: number;
        rpm_ow: number;
        thrust_adriti_N?: number;
        thrust_ow_N?: number;
        eta0_adriti_pct: number;
        eta0_ow_pct: number;
        eta_behind_adriti_pct: number;
        eta_behind_ow_pct: number;
        eta_R_adriti: number;
        eta_R_ow: number;
        behind_eff_gain_pct: number;
        pd_adriti_disp: number;
        pd_ow_disp: number;
        power_saved_disp: number;
        power_saved_pct: number;
        pulse_adriti_kpa: number | null;
        pulse_ow_kpa: number | null;
        pulse_cut_pct: number | null;
        cav_pct_adriti: number | null;
        cav_pct_ow: number | null;
        eri_adriti: number | null;
        eri_ow: number | null;
      };
      radial_profiles?: {
        r_over_R: number[];
        wake_w_r: number[];
        P_D_adriti: number[];
        P_D_openwater: number[];
        G100_adriti: number[];
        G100_openwater_in_wake: number[];
        c_D_adriti: number[];
        c_D_openwater: number[];
        skew_adriti_deg: number[];
        skew_openwater_deg: number[];
      };
    };
    cpp_workflow?: Record<string, any> | null;
    cpp_combinator?: Record<string, any> | null;
    bollard?: Record<string, any> | null;
    rudder?: Record<string, any> | null;
    realistic_envelope?: RealisticEnvelopePayload | null;
    architecture_tournament?: PropulsorArchitectureTournament | null;
    recommended_system_upgrade?: RecommendedSystemUpgradePayload | null;
    shaft_layout?: PropulsorShaftLayout | null;
    bottleneck_gates?: string[];
    radial_nurbs?: RadialNurbsData | null;
    parametric_curves?: ParametricCurvesPayload | null;
    parametric_curve_optimization?: ParametricCurveOptimizationPayload | null;
    design_procedure_stages?: DesignProcedureStageItem[] | null;
    pumpjet_stator?: Record<string, any> | null;
    sdf_audit?: Record<string, any> | null;
    openusd_stern?: Record<string, any> | null;
    cad_files?: Record<string, string>;
  };
  studies: {
    studies: Array<{ path: string; name: string; kind: string; run: string; n_designs: number }>;
    active_path: string | null;
    active_study: Record<string, any> | null;
    rows: Array<Record<string, any>>;
    reports?: Record<string, string>;
    rundb_filter?: string;
    rundb_path?: string;
    run_history: Array<Record<string, any>>;
  };
  reports_hub?: {
    unified: {
      available: boolean;
      can_generate: boolean;
      html: string | null;
      pdf: string | null;
      missing_requirements?: MissingEvidenceItem[];
    };
    cfd: {
      available: boolean;
      can_generate: boolean;
      html: string | null;
      pdf: string | null;
      pptx: string | null;
      work_dir?: string;
      missing_requirements?: MissingEvidenceItem[];
    };
    propulsor: {
      available: boolean;
      can_generate: boolean;
      html: string | null;
      pdf: string | null;
      cmm_csv: string | null;
      offsets_xlsx: string | null;
      open_water_csv: string | null;
      rans_json: string | null;
      blade_dir?: string;
      missing_requirements?: MissingEvidenceItem[];
    };
    studies: {
      available: boolean;
      can_generate: boolean;
      study_name?: string | null;
      study_path?: string | null;
      html: string | null;
      pdf: string | null;
      pptx: string | null;
      xlsx: string | null;
      csv: string | null;
      missing_requirements?: MissingEvidenceItem[];
      all_dossiers?: Array<{
        name: string;
        path: string;
        html: string | null;
        pdf: string | null;
        pptx: string | null;
        xlsx: string | null;
        csv: string | null;
      }>;
    };
    validation?: {
      available: boolean;
      html: string | null;
      pdf: string | null;
      missing_requirements?: MissingEvidenceItem[];
    };
    exported_reports_dir?: string;
    exported_reports_ready?: boolean;
    exported_reports_count?: number;
    portal_html?: string | null;
  };
  commercial?: {
    scale_regime: {
      mode: "model" | "full_scale";
      mode_label: string;
      design_scale_ratio: number;
      active_scale_ratio: number;
      cad_origin: "model" | "ship";
      cad_drawn_at: "auto" | "model" | "ship" | string;
      l_native_m: number;
      extrapolation_method: string;
      model: {
        L_m: number;
        T_m: number;
        disp_kg: number;
        V_ms: number;
        Fn: number;
        Re: number;
        R_T_N?: number | null;
      };
      ship: {
        L_m: number;
        B_m: number;
        T_m: number;
        disp_t: number;
        dwt_est_t: number;
        V_kn: number;
        V_ms: number;
        Fn: number;
        Re: number;
        R_TS_kN: number;
        P_E_kW: number;
        P_D_kW: number | null;
        P_B_service_kW: number | null;
        C_TS: number;
      };
    };
    hull_qualification: {
      cfd_verified: boolean;
      cfd_used: boolean;
      source_label: string;
      vessel_class_id: string;
      vessel_class_label: string;
      overall_score: number | null;
      grade: string;
      grade_label: string;
      grade_tone: "good" | "info" | "warn" | "bad" | string;
      plain_verdict: string;
      commercial_settings: {
        vessel_class: string;
        sfoc_g_kwh: number;
        sea_margin_pct: number;
        sea_days_per_year: number;
      };
      pillars: {
        hydro_fleet: {
          R_bare_kN: number;
          R_TS_kN: number;
          R_fleet_kN: number | null;
          drag_vs_fleet_pct: number | null;
          admiralty_coeff: number | null;
          admiralty_ref: number | null;
          eta_D: number | null;
          status: string;
          tone: string;
        };
        imo_regulatory: {
          reason: string;
          status: string;
          eedi_attained: number | null;
          eedi_required: number | null;
          eedi_margin_pct: number | null;
          eedi_compliant: boolean | null;
          cii_rating: string | null;
          cii_tone: string;
        };
        service_powering: {
          eta_D_source: string;
          P_D_calm_kW: number | null;
          P_B_service_kW: number | null;
          power_saved_vs_fleet_kW: number | null;
          fuel_t_per_day: number | null;
          fuel_kg_per_nm: number | null;
          fuel_t_per_year: number | null;
          annual_co2_t: number | null;
          annual_co2_saved_t: number | null;
        };
        quality_gate: {
          status: string;
          kg_ship_m: number | null;
          free_surface_correction_ship_m: number | null;
          submerged: boolean;
          gm_ship_m: number | null;
          imo_gm_compliant: boolean | null;
          yplus_mean?: number | null;
          yplus_ok: boolean | null;
          cfd_settled: boolean | null;
        };
      };
    };
    propeller_benchmark: {
      available: boolean;
      is_client_currently_loaded?: boolean;
      has_pinned_client?: boolean;
      has_client_comparison?: boolean;
      pinned_client_summary?: Record<string, any> | null;
      qualification?: {
        overall_score: number | null;
        grade: string;
        grade_label: string;
        grade_tone: string;
        specs: string;
        eta_0_pct: number | null;
        eta_bseries_ref_pct: number | null;
        efficiency_metric: "eta_0" | "eta_BP";
        bseries_ref_label: string;
        eta_ideal_ceiling_pct: number;
        pct_of_physics_ceiling: number | null;
        pulse_kpa: number | null;
        pulse_limit_kpa: number | null;
        iso_pulse_ok: boolean | null;
        urn_margin_db: number | null;
        urn_ok: boolean | null;
        eri: number | null;
        eri_ok: boolean | null;
        sf_fem: number | null;
        class_sf_ok: boolean | null;
      };
      baseline_kind?: string;
      their_label?: string;
      their_specs?: string;
      our_label?: string;
      our_specs?: string;
      D_ship_m?: number;
      eta_theirs_pct?: number;
      eta_ours_pct?: number;
      eta_with_upgrades_pct?: number | null;
      eta_ideal_ceiling_pct?: number;
      pct_of_physics_ceiling?: number | null;
      efficiency_gain_rel_pct?: number;
      pb_theirs_kw?: number;
      pb_ours_kw?: number;
      power_saved_kw?: number;
      fuel_saved_t_d?: number;
      fuel_saved_t_yr?: number;
      co2_saved_t_yr?: number;
      pulse_theirs_kpa?: number | null;
      pulse_ours_kpa?: number | null;
      pulse_reduction_pct?: number | null;
      urn_cur_margin_db?: number | null;
      eri_theirs?: number | null;
      eri_ours?: number | null;
      what_if_upgrades?: Array<{
        id: string;
        title: string;
        eta_target_pct: number;
        extra_gain_pct: number;
        extra_power_cut_fmt: string;
        patch: Record<string, any>;
      }>;
      ladder?: Array<{
        rung: number;
        label: string;
        eta_pct: number;
        power_kw: number;
        tag: string;
      }>;
    };
    vessel_classes: Array<{ id: string; label: string }>;
  };
  jobs: {
    active: StudioJobRecord | null;
    last?: StudioJobRecord | null;
    history?: StudioJobRecord[];
    stop_requested?: string | null;
    progress: Record<string, any>;
    rans_live: Array<Record<string, any>>;
    logs: string[];
  };
  preflight?: StudioPreflightMap | null;
  loaded_run_meta?: LoadedRunMeta | null;
  fossen?: FossenModelPayload;
  appendages?: Record<string, any> | null;
  provenance?: Record<string, any> | null;
  spiral?: Record<string, any> | null;
  auto_setup_diagnostic?: AutoSetupDiagnosticPayload | null;
  auto_pilot_last?: Record<string, any> | null;
}

export interface StudioJobRecord {
  id?: string;
  kind: string;
  title: string;
  stage?: StudioId | string | null;
  status?: "running" | "stopping" | "completed" | "stopped" | "failed" | string;
  started_at: number;
  ended_at?: number;
  finished_at?: number;
  elapsed_s?: number;
  phase?: string | null;
  error?: string;
  stopped?: string;
  stop_mode?: string | null;
  stages?: string[];
  dry_run?: boolean;
  mode?: string;
  work_dir?: string;
  input_snapshot?: Record<string, any>;
  result_target?: {
    stage?: StudioId | string;
    subject?: InspectorSubjectId | string;
    tab?: string;
  } | null;
  succeeded?: number;
  failed?: number;
}

export interface FossenModelPayload {
  available: boolean;
  reason?: string;
  vessel_name?: string;
  regime_label?: string;
  added_mass_method?: string;
  double_body_3d?: Record<string, any> | null;
  twin_asymmetry?: Record<string, any> | null;
  twin_diff_rpm_pct?: number;
  rudder_jam_deg?: number;
  scale_ratio?: number;
  evaluated_scale_factor?: number;
  frame?: {
    name: string;
    origin: string;
    axes: string;
    T_cfd_to_fossen_3x3: number[][];
    det_T: number;
  };
  metadata?: {
    L_wl_m: number;
    B_wl_m: number;
    T_m: number;
    WSA_m2: number;
    AWP_m2: number;
    VOLM_m3: number;
    mass_kg: number;
    CB: number;
    rho_kg_m3: number;
    g_m_s2: number;
    U0_ms: number;
    U0_kn: number;
    Fn: number;
    r_g_m: number[];
    GM_T_m: number;
    GM_L_m: number;
    T_heave_s: number;
    T_roll_s: number;
    T_pitch_s: number;
    gyradius_ratios: number[];
    n_stations: number;
    lamb_k1: number;
    lamb_k2: number;
    lamb_k_prime: number;
    omega_enc_rad_s: number;
  };
  provenance?: {
    hydrostatics: string;
    kg_assumed?: boolean;
    kg_m?: number;
    kg_source?: string;
    free_surface_correction_m?: number;
    added_mass: string;
    surge_damping: string;
    surge_tier: string;
    surge_r2: number;
    sway_yaw_drift: string;
    drift_cfd_points: number;
    drift_r2: number | null;
    sway_yaw_rotary: string;
    rotary_cfd_points: number;
    rotary_r2: number | null;
    propulsor: string;
    rudder: string;
  };
  matrices_6dof?: {
    dof_labels: string[];
    M_RB: number[][];
    M_A_zero_freq: number[][];
    M_A_wave_freq: number[][];
    M_total_maneuvering: number[][];
    C_RB_at_U0: number[][];
    C_A_at_U0: number[][];
    D_L: number[][];
    G: number[][];
  };
  matrices_4dof?: {
    dof_labels: string[];
    M_RB: number[][];
    M_A: number[][];
    D_L: number[][];
    G: number[][];
  };
  matrices_3dof?: {
    dof_labels: string[];
    M_RB: number[][];
    M_A: number[][];
    D_L: number[][];
  };
  nonlinear?: {
    surge: {
      X_u: number;
      X_uu: number;
      X_uuu: number;
      R_T_at_U0_N: number;
      r2: number;
      source: string;
      tier: string;
    };
    gz_poly_rad: number[];
    roll_quad_K_pp: number;
    crossflow_scale: number;
    Y_vv_prime: number;
    N_vv_prime: number;
    Y_rr_prime: number;
    N_rr_prime: number;
  };
  actuators?: {
    propeller_source: string;
    rudder_source: string;
    n_propellers: number;
    D_m: number;
    x_p_m: number;
    y_p_m: number;
    z_p_m: number;
    t_deduction: number;
    w_wake: number;
    n0_rps: number;
    n0_rpm: number;
    J0: number;
    KT0: number;
    KQ0: number;
    KT_poly: number[];
    KQ_poly: number[];
    A_rudder_m2: number;
    x_R_m: number;
    z_R_m: number;
    a_H: number;
    Y_delta_N_rad: number;
    N_delta_Nm_rad: number;
    K_delta_Nm_rad: number;
    X_deltadelta_N_rad2: number;
    delta_max_deg: number;
    delta_stall_deg: number;
    delta_rate_max_deg_s: number;
  };
  wave_loads?: Record<string, any>;
  sname_prime?: Array<{
    symbol: string;
    dof: string;
    value: number;
    dim_value: number;
    unit: string;
    source: string;
  }>;
  nomoto?: {
    course_stable: boolean;
    stability_index_C_prime: number;
    K_1_s: number;
    K_prime: number;
    T_s: number;
    T_prime: number;
    T1_s: number;
    T2_s: number;
    T3_s: number;
  };
  imo_maneuvers?: {
    standard: string;
    overall_pass: boolean;
    L_over_V_ship_s: number;
    turning_35: {
      advance_m: number;
      advance_over_L: number;
      imo_advance_limit_L: number;
      advance_pass: boolean;
      transfer_over_L: number;
      tactical_diameter_m: number;
      tactical_diameter_over_L: number;
      imo_tactical_limit_L: number;
      tactical_pass: boolean;
      steady_radius_over_L: number;
      speed_loss_pct: number;
      steady_heel_deg: number;
      x_over_L: number[];
      y_over_L: number[];
      t_s: number[];
      u_over_U0: number[];
      phi_deg: number[];
      replay_3d?: SeaTrialReplayPayload;
    };
    zigzag_10_10: {
      overshoot_1_deg: number;
      overshoot_2_deg: number;
      initial_turning_L: number;
      imo_ov1_limit_deg: number;
      imo_ov2_limit_deg: number;
      pass: boolean;
      t_s: number[];
      t_over_Tchar: number[];
      psi_deg: number[];
      delta_deg: number[];
      phi_deg: number[];
      replay_3d?: SeaTrialReplayPayload;
    };
    zigzag_20_20: {
      overshoot_1_deg: number;
      overshoot_2_deg: number;
      initial_turning_L: number;
      imo_ov1_limit_deg: number;
      pass: boolean;
      t_s: number[];
      t_over_Tchar: number[];
      psi_deg: number[];
      delta_deg: number[];
      phi_deg: number[];
      replay_3d?: SeaTrialReplayPayload;
    };
    crash_stop?: FossenCrashStopData;
  };
  autopilot?: FossenAutopilotData;
  seakeeping?: FossenSeakeepingData;
  remediation_summary?: DynamicsRemediationSummary | null;
  recommended_rudder_upgrade?: Record<string, any> | null;
  stations?: Array<{
    x_b_m: number;
    x_over_L: number;
    B_m: number;
    T_m: number;
    A_m2: number;
    sigma_s: number;
    H0: number;
    lewis_a1: number;
    lewis_a3: number;
    lewis_Ms: number;
    cd_2d: number;
  }>;
}

export interface LiveCfdTelemetry {
  available: boolean;
  source: "none" | "live_stream" | "solver_files" | string;
  is_running?: boolean;
  phase1_end?: number | null;
  iterations: number[];
  forces: {
    R_T_N?: Array<number | null>;
    R_T_mean_N?: Array<number | null>;
    R_F_N?: Array<number | null>;
    R_P_N?: Array<number | null>;
    yplus_avg?: Array<number | null>;
    v_max?: Array<number | null>;
  };
  residual_iterations?: number[];
  residuals: Record<string, Array<number | null>>;
  attitude?: {
    cz_vertical?: Array<number | null>;
    cm_pitch?: Array<number | null>;
  };
  wall_s_per_iter?: Array<number | null>;
  selfprop: Array<{
    update?: number;
    iteration: number;
    rpm: number;
    T_N: number;
    T_req_N: number;
    Q_Nm?: number;
    J?: number;
    V_A?: number;
    balance_pct?: number;
    settled?: boolean;
  }>;
  latest: {
    iteration?: number;
    max_iterations?: number | null;
    stage?: string;
    task?: string;
    R_T_N?: number | null;
    R_T_mean_N?: number | null;
    R_F_N?: number | null;
    R_P_N?: number | null;
    yplus_avg?: number | null;
    v_max?: number | null;
    continuity?: number | null;
    vf_water?: number | null;
    band_pct?: number | null;
    numerical_converged?: boolean;
    engineering_converged?: boolean;
    rate_s_per_iter?: number | null;
    eta?: string | null;
    elapsed?: string | null;
    percent?: number;
    rpm?: number | null;
    T_N?: number | null;
    T_req_N?: number | null;
    balance_pct?: number | null;
    stopped_mode?: string | null;
    stop_requested?: string | null;
  };
}
