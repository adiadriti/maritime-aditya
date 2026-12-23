"""Built-in calibrated marine propulsion engineering presets for PropForge."""

from __future__ import annotations

from typing import Callable, Dict, List

from .models import (
    DuctSpec,
    FilletSpec,
    FoilFamilySpec,
    HubSpec,
    MaterialSpec,
    OperatingPointSpec,
    PropellerSpec,
    RadialLawsBundle,
    RadialLawSpec,
    StatorSpec,
)


def high_skew_5blade_merchant() -> PropellerSpec:
    """High-Skew 5-Blade Container/Merchant Propeller (D=6.2m, 42 deg tip skew, Cu3 NAB, NACA 66 a=0.8 mod)."""
    return PropellerSpec(
        name="High-Skew 5-Blade Merchant",
        preset_id="high_skew_5blade_merchant",
        description="6.2m 5-blade balanced high-skew (42 deg) container vessel propeller in Cu3 Ni-Al-Bronze.",
        kind="fpp",
        Z=5,
        D_m=6.20,
        hand="right",
        disk_center_cfd_m=(0.0, 0.0, 0.0),
        operating_point=OperatingPointSpec(
            V_s_ms=10.30,
            wake_fraction_w=0.25,
            thrust_req_N=950_000.0,
            shaft_rpm=104.0,
            immersion_depth_m=6.4,
            material=MaterialSpec.cu3_nab(),
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=RadialLawSpec.from_values(
                "pitch_over_D", [0.88, 1.03, 1.09, 1.04, 0.90], units="-", min_val=0.55, max_val=1.55
            ),
            rake_over_D=RadialLawSpec.from_values(
                "rake_over_D", [0.000, 0.012, 0.026, 0.042, 0.055], units="-", min_val=-0.08, max_val=0.14, lock_ends=(True, False)
            ),
            skew_deg=RadialLawSpec.from_values(
                "skew_deg", [0.0, -5.5, 9.0, 26.5, 42.0], units="deg", min_val=-15.0, max_val=55.0, lock_ends=(True, False)
            ),
            chord_over_D=RadialLawSpec.from_values(
                "chord_over_D", [0.185, 0.305, 0.365, 0.305, 0.115], units="-", min_val=0.06, max_val=0.52, all_locked=True
            ),
            thickness_over_c=RadialLawSpec.from_values(
                "thickness_over_c", [0.185, 0.115, 0.068, 0.042, 0.026], units="-", min_val=0.018, max_val=0.26
            ),
            camber_over_c=RadialLawSpec.from_values(
                "camber_over_c", [0.018, 0.027, 0.026, 0.020, 0.011], units="-", min_val=0.00, max_val=0.065
            ),
            tip_rake_over_D=RadialLawSpec.from_values(
                "tip_rake_over_D", [0.0, 0.0, 0.0, 0.004, 0.016], units="-", min_val=-0.04, max_val=0.06, all_locked=True
            ),
        ),
        foil_family=FoilFamilySpec(
            family="naca66_a08",
            t_te_over_c=0.008,
            t_te_min_m=0.0025,
            n_chord=57,
            n_radial=39,
        ),
        hub=HubSpec(
            hub_ratio=0.19,
            axial_fwd_over_D=0.22,
            axial_aft_over_D=0.20,
            boss_cap_length_over_D=0.18,
            clocked_seams=True,
        ),
        duct=DuctSpec(enabled=False),
        stator=StatorSpec(enabled=False),
        fillet=FilletSpec(enabled=True, r_f_mid_over_t_root=0.55, beta=1.35),
    )


def low_noise_auv_propulsor() -> PropellerSpec:
    """Low-Noise 7-Blade CFRP Autonomous Underwater Vehicle (AUV) Propulsor with CST hydrofoil sections."""
    return PropellerSpec(
        name="Low-Noise AUV Propulsor",
        preset_id="low_noise_auv_propulsor",
        description="0.34m 7-blade ultra-quiet CFRP AUV propulsor with CST sections, unloaded tip, and CLT tip-rake.",
        kind="fpp",
        Z=7,
        D_m=0.34,
        hand="right",
        disk_center_cfd_m=(0.0, 0.0, 0.0),
        operating_point=OperatingPointSpec(
            V_s_ms=3.60,
            wake_fraction_w=0.18,
            thrust_req_N=410.0,
            shaft_rpm=640.0,
            immersion_depth_m=45.0,
            material=MaterialSpec.cfrp(),
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=RadialLawSpec.from_values(
                "pitch_over_D", [0.96, 1.12, 1.18, 1.06, 0.84], units="-", min_val=0.60, max_val=1.60
            ),
            rake_over_D=RadialLawSpec.from_values(
                "rake_over_D", [0.000, 0.006, 0.015, 0.025, 0.032], units="-", min_val=-0.05, max_val=0.10, lock_ends=(True, False)
            ),
            skew_deg=RadialLawSpec.from_values(
                "skew_deg", [0.0, -3.5, 11.0, 25.0, 38.0], units="deg", min_val=-12.0, max_val=50.0, lock_ends=(True, False)
            ),
            chord_over_D=RadialLawSpec.from_values(
                "chord_over_D", [0.145, 0.215, 0.245, 0.195, 0.082], units="-", min_val=0.05, max_val=0.38, all_locked=True
            ),
            thickness_over_c=RadialLawSpec.from_values(
                "thickness_over_c", [0.175, 0.118, 0.076, 0.052, 0.035], units="-", min_val=0.022, max_val=0.25
            ),
            camber_over_c=RadialLawSpec.from_values(
                "camber_over_c", [0.020, 0.030, 0.028, 0.019, 0.008], units="-", min_val=0.00, max_val=0.06
            ),
            tip_rake_over_D=RadialLawSpec.from_values(
                "tip_rake_over_D", [0.0, 0.0, 0.002, 0.010, 0.026], units="-", min_val=-0.03, max_val=0.05, all_locked=True
            ),
        ),
        foil_family=FoilFamilySpec(
            family="cst",
            cst_thickness_weights=[0.195, 0.240, 0.210, 0.145],
            cst_camber_weights=[0.15, 0.22, 0.19, 0.11],
            t_te_over_c=0.012,
            t_te_min_m=0.0005,
            n_chord=57,
            n_radial=39,
        ),
        hub=HubSpec(
            hub_ratio=0.22,
            axial_fwd_over_D=0.24,
            axial_aft_over_D=0.22,
            boss_cap_length_over_D=0.22,
            clocked_seams=True,
        ),
        duct=DuctSpec(enabled=False),
        stator=StatorSpec(enabled=False),
        fillet=FilletSpec(enabled=True, r_f_mid_over_t_root=0.48, beta=1.40),
    )


def kort_nozzle_ducted_thruster() -> PropellerSpec:
    """4-Blade Kaplan-Style Ducted Thruster inside an Accelerating Kort 19A Nozzle Shroud."""
    return PropellerSpec(
        name="Kort-Nozzle Ducted Thruster",
        preset_id="kort_nozzle_ducted_thruster",
        description="2.4m 4-blade wide-tip ducted tug/offshore thruster paired with a clocked-seam Kort 19A nozzle.",
        kind="fpp",
        Z=4,
        D_m=2.40,
        hand="right",
        disk_center_cfd_m=(0.0, 0.0, 0.0),
        operating_point=OperatingPointSpec(
            V_s_ms=4.80,
            wake_fraction_w=0.22,
            thrust_req_N=265_000.0,
            shaft_rpm=210.0,
            immersion_depth_m=3.8,
            material=MaterialSpec.cu3_nab(),
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=RadialLawSpec.from_values(
                "pitch_over_D", [0.96, 1.08, 1.12, 1.10, 1.05], units="-", min_val=0.60, max_val=1.55
            ),
            rake_over_D=RadialLawSpec.from_values(
                "rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0], units="-", min_val=-0.04, max_val=0.05, all_locked=True
            ),
            skew_deg=RadialLawSpec.from_values(
                "skew_deg", [0.0, 2.0, 7.5, 13.5, 18.0], units="deg", min_val=-8.0, max_val=32.0, lock_ends=(True, False)
            ),
            chord_over_D=RadialLawSpec.from_values(
                "chord_over_D", [0.225, 0.305, 0.355, 0.380, 0.335], units="-", min_val=0.14, max_val=0.48, all_locked=True
            ),
            thickness_over_c=RadialLawSpec.from_values(
                "thickness_over_c", [0.190, 0.125, 0.078, 0.050, 0.034], units="-", min_val=0.020, max_val=0.26
            ),
            camber_over_c=RadialLawSpec.from_values(
                "camber_over_c", [0.022, 0.031, 0.030, 0.025, 0.018], units="-", min_val=0.00, max_val=0.065
            ),
            tip_rake_over_D=RadialLawSpec.from_values(
                "tip_rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0], units="-", min_val=-0.02, max_val=0.02, all_locked=True
            ),
        ),
        foil_family=FoilFamilySpec(
            family="naca66_a08",
            t_te_over_c=0.009,
            t_te_min_m=0.0018,
            n_chord=57,
            n_radial=39,
        ),
        hub=HubSpec(
            hub_ratio=0.20,
            axial_fwd_over_D=0.24,
            axial_aft_over_D=0.22,
            boss_cap_length_over_D=0.18,
            clocked_seams=True,
        ),
        duct=DuctSpec(
            enabled=True,
            profile="accelerating_19a",
            length_over_D=0.50,
            tip_gap_over_D=0.0085,
            chord_angle_deg=10.2,
            max_thickness_over_c=0.15,
            camber_over_c=0.068,
            axial_center_over_D=0.01,
            te_thickness_over_c=0.018,
        ),
        stator=StatorSpec(enabled=False),
        fillet=FilletSpec(enabled=True, r_f_mid_over_t_root=0.55, beta=1.30),
    )


def rotor_stator_pumpjet() -> PropellerSpec:
    """7-Blade Rotor + 9-Vane Post-Swirl Stator Pump-Jet inside a Decelerating Shroud."""
    return PropellerSpec(
        name="Rotor-Stator Pump-Jet",
        preset_id="rotor_stator_pumpjet",
        description="1.15m 7-blade rotor + 9-vane post-swirl stator pump-jet with decelerating cavitation-suppressing duct.",
        kind="fpp",
        Z=7,
        D_m=1.15,
        hand="right",
        disk_center_cfd_m=(0.0, 0.0, 0.0),
        operating_point=OperatingPointSpec(
            V_s_ms=9.50,
            wake_fraction_w=0.20,
            thrust_req_N=68_000.0,
            shaft_rpm=480.0,
            immersion_depth_m=25.0,
            material=MaterialSpec.cu3_nab(),
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=RadialLawSpec.from_values(
                "pitch_over_D", [1.08, 1.22, 1.28, 1.24, 1.15], units="-", min_val=0.70, max_val=1.75
            ),
            rake_over_D=RadialLawSpec.from_values(
                "rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0], units="-", min_val=-0.04, max_val=0.04, all_locked=True
            ),
            skew_deg=RadialLawSpec.from_values(
                "skew_deg", [0.0, -2.0, 8.0, 19.0, 28.0], units="deg", min_val=-10.0, max_val=42.0, lock_ends=(True, False)
            ),
            chord_over_D=RadialLawSpec.from_values(
                "chord_over_D", [0.165, 0.225, 0.260, 0.255, 0.215], units="-", min_val=0.10, max_val=0.40, all_locked=True
            ),
            thickness_over_c=RadialLawSpec.from_values(
                "thickness_over_c", [0.215, 0.145, 0.095, 0.068, 0.048], units="-", min_val=0.022, max_val=0.26
            ),
            camber_over_c=RadialLawSpec.from_values(
                "camber_over_c", [0.020, 0.028, 0.027, 0.022, 0.016], units="-", min_val=0.00, max_val=0.06
            ),
            tip_rake_over_D=RadialLawSpec.from_values(
                "tip_rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0], units="-", min_val=-0.02, max_val=0.02, all_locked=True
            ),
        ),
        foil_family=FoilFamilySpec(
            family="cst",
            cst_thickness_weights=[0.185, 0.235, 0.215, 0.150],
            cst_camber_weights=[0.14, 0.20, 0.18, 0.12],
            t_te_over_c=0.010,
            t_te_min_m=0.0012,
            n_chord=57,
            n_radial=39,
        ),
        hub=HubSpec(
            hub_ratio=0.26,
            axial_fwd_over_D=0.24,
            axial_aft_over_D=0.34,
            boss_cap_length_over_D=0.22,
            clocked_seams=True,
        ),
        duct=DuctSpec(
            enabled=True,
            profile="decelerating_pumpjet",
            length_over_D=0.66,
            tip_gap_over_D=0.007,
            chord_angle_deg=-3.5,
            max_thickness_over_c=0.13,
            camber_over_c=-0.025,
            axial_center_over_D=0.08,
            te_thickness_over_c=0.016,
        ),
        stator=StatorSpec(
            enabled=True,
            position="post_swirl",
            n_vanes=9,
            axial_offset_over_D=0.24,
            chord_over_D=0.125,
            thickness_over_c=0.095,
            camber_over_c=0.036,
            swirl_angle_root_deg=17.0,
            swirl_angle_tip_deg=11.5,
        ),
        fillet=FilletSpec(enabled=True, r_f_mid_over_t_root=0.45, beta=1.35),
    )


PRESET_REGISTRY: Dict[str, Callable[[], PropellerSpec]] = {
    "high_skew_5blade_merchant": high_skew_5blade_merchant,
    "low_noise_auv_propulsor": low_noise_auv_propulsor,
    "kort_nozzle_ducted_thruster": kort_nozzle_ducted_thruster,
    "rotor_stator_pumpjet": rotor_stator_pumpjet,
}


def list_presets() -> List[Dict[str, str]]:
    """Return metadata summaries for all 4 built-in presets."""
    items: List[Dict[str, str]] = []
    for pid, fn in PRESET_REGISTRY.items():
        spec = fn()
        items.append(
            {
                "id": pid,
                "name": spec.name,
                "description": spec.description,
                "Z": str(spec.Z),
                "D_m": f"{spec.D_m:.2f}",
                "foil": spec.foil_family.family,
                "ducted": str(spec.duct.enabled).lower(),
            }
        )
    return items


def get_preset(preset_id: str) -> PropellerSpec:
    """Load a fresh copy of a built-in PropForge preset by ID."""
    key = str(preset_id).strip().lower()
    if key not in PRESET_REGISTRY:
        raise KeyError(f"Unknown preset '{preset_id}'. Available: {sorted(PRESET_REGISTRY)}")
    return PRESET_REGISTRY[key]()
