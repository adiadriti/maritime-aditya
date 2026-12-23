export const MULTIFIDELITY = "multifidelity_cokriging";
export const VISCOUS_PROXY = "rans_calibrated_viscous";

// One budget for the inspector, confirmation dialog and solver request.
export function bladeSearch(inputs: Record<string, unknown>) {
  const integer = (v: unknown, fallback: number, lo: number, hi: number) =>
    v != null && Number.isFinite(Number(v)) ? Math.min(hi, Math.max(lo, Math.round(Number(v)))) : fallback;
  const enabled = inputs.opt_mode === MULTIFIDELITY;
  const live = enabled && inputs.mf_hf_mode === "live_fluent";
  const infill = integer(inputs.tsearch_iters, 8, 1, 8);
  const samples = integer(inputs.sobol_samples, 28, 4, 64);
  const unsupported = enabled && ((inputs.operating_regime || "transit") !== "transit" ||
    String(inputs.kind || "fpp").toLowerCase() !== "fpp" || (inputs.nozzle_profile || "none") !== "none" ||
    inputs.rudder_mode === "steerable_nozzle");
  const positive = (v: unknown) => Number.isFinite(Number(v)) && Number(v) >= 0.05;
  const reason = !enabled ? "" : unsupported
    ? "Use an open fixed-pitch propeller in transit or choose another search method."
    : inputs.pbcf_enabled || inputs.pss_enabled
      ? "Turn off PBCF and PSS for multi-fidelity search."
      : !positive(inputs.ship_speed_ms) || !positive(inputs.thrust_req_kN)
        ? "Set speed and required thrust explicitly (at least 0.05 m/s and 0.05 kN)."
        : "";
  return {
    enabled, live, infill, samples, reason, blocked: !!reason, runs: 4 + infill,
    patch: enabled ? {
      mf_hf_mode: live ? "live_fluent" : VISCOUS_PROXY,
      sobol_samples: samples,
      tsearch_iters: infill,
      auto_select_architecture: false,
      auto_run_mrf: false,
      auto_inject_vof: false,
    } : {},
  };
}
