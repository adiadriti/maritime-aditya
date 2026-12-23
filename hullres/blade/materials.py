"""
materials.py — Certified marine propeller alloy database per IACS UR W24 / W27, ISO 24379, DNV-RU-SHIP Pt.4 Ch.5,
and ABS Marine Vessel Rules Pt.4 Ch.3 Sec.1.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Union


@dataclass(frozen=True)
class PropellerMaterial:
    """Certified mechanical, fatigue, and classification-society properties of a marine propeller alloy."""

    code: str
    name: str
    standard: str
    density_kg_m3: float
    youngs_modulus_Pa: float
    poisson_ratio: float
    yield_rp02_MPa: float
    tensile_rm_MPa: float
    seawater_fatigue_1e8_MPa: float
    dnv_f_mat: float
    abs_f_mat: float
    min_elongation_pct: float

    @property
    def shear_modulus_Pa(self) -> float:
        """Isotropic elastic shear modulus G = E / (2 * (1 + nu)) [Pa]."""
        return float(self.youngs_modulus_Pa) / (2.0 * (1.0 + float(self.poisson_ratio)))

    @property
    def lr_f_mat(self) -> float:
        """Lloyd's Register Pt.5 Ch.7 Sec.4 propeller material factor ``U`` [MPa-scale]."""
        lr_map = {
            "Cu3_NAB": 58.0,
            "Cu4_MAB": 54.0,
            "Cu1_MnBronze": 42.0,
            "Cu2_MnNiBronze": 45.0,
            "SS_12Cr4Ni": 56.0,
            "SS_CF3M": 44.0,
        }
        return float(lr_map.get(self.code, 0.98 * float(self.dnv_f_mat)))

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PropellerMaterial":
        base_code = str(d.get("code", "Cu3_NAB"))
        base = ALLOY_DATABASE.get(base_code, ALLOY_DATABASE["Cu3_NAB"])
        kw: Dict[str, Any] = base.as_dict()
        for f in dataclasses.fields(cls):
            k = f.name
            if k in d and d[k] is not None:
                kw[k] = str(d[k]) if f.type in ("str", str) else float(d[k])
        return cls(**kw)


ALLOY_DATABASE: Dict[str, PropellerMaterial] = {
    "Cu3_NAB": PropellerMaterial(
        code="Cu3_NAB",
        name="Nickel-Aluminum Bronze (CuAl10Fe5Ni5-C)",
        standard="IACS UR W24 Cu3 / ISO 24379 Cu3 / UNS C95800",
        density_kg_m3=7600.0,
        youngs_modulus_Pa=120.0e9,
        poisson_ratio=0.33,
        yield_rp02_MPa=260.0,
        tensile_rm_MPa=650.0,
        seawater_fatigue_1e8_MPa=115.0,
        dnv_f_mat=58.0,
        abs_f_mat=2.37,
        min_elongation_pct=16.0,
    ),
    "Cu4_MAB": PropellerMaterial(
        code="Cu4_MAB",
        name="Manganese-Aluminum Bronze (CuMn11Al8Fe3Ni3-C)",
        standard="IACS UR W24 Cu4 / ISO 24379 Cu4 / UNS C95700",
        density_kg_m3=7500.0,
        youngs_modulus_Pa=117.0e9,
        poisson_ratio=0.33,
        yield_rp02_MPa=275.0,
        tensile_rm_MPa=630.0,
        seawater_fatigue_1e8_MPa=100.0,
        dnv_f_mat=54.0,
        abs_f_mat=2.25,
        min_elongation_pct=18.0,
    ),
    "Cu1_MnBronze": PropellerMaterial(
        code="Cu1_MnBronze",
        name="High-Tensile Brass / Manganese Bronze (CuZn35Al2Mn2Fe1-C)",
        standard="IACS UR W24 Cu1 / ISO 24379 Cu1 / UNS C86500",
        density_kg_m3=8300.0,
        youngs_modulus_Pa=105.0e9,
        poisson_ratio=0.34,
        yield_rp02_MPa=175.0,
        tensile_rm_MPa=440.0,
        seawater_fatigue_1e8_MPa=65.0,
        dnv_f_mat=44.0,
        abs_f_mat=2.10,
        min_elongation_pct=20.0,
    ),
    "Cu2_MnNiBronze": PropellerMaterial(
        code="Cu2_MnNiBronze",
        name="Manganese-Nickel Bronze (CuZn33Mn4Ni3Al2Fe1-C)",
        standard="IACS UR W24 Cu2 / ISO 24379 Cu2",
        density_kg_m3=8000.0,
        youngs_modulus_Pa=108.0e9,
        poisson_ratio=0.34,
        yield_rp02_MPa=195.0,
        tensile_rm_MPa=490.0,
        seawater_fatigue_1e8_MPa=75.0,
        dnv_f_mat=46.0,
        abs_f_mat=2.13,
        min_elongation_pct=20.0,
    ),
    "SS_12Cr4Ni": PropellerMaterial(
        code="SS_12Cr4Ni",
        name="Martensitic Stainless Steel 13Cr-4Ni (GX4CrNi13-4 / CA6NM)",
        standard="IACS UR W27 / EN 10283 / ASTM A743 CA6NM",
        density_kg_m3=7700.0,
        youngs_modulus_Pa=200.0e9,
        poisson_ratio=0.29,
        yield_rp02_MPa=550.0,
        tensile_rm_MPa=750.0,
        seawater_fatigue_1e8_MPa=120.0,
        dnv_f_mat=56.0,
        abs_f_mat=2.37,
        min_elongation_pct=15.0,
    ),
    "SS_CF3M": PropellerMaterial(
        code="SS_CF3M",
        name="Austenitic 316L Cast Stainless Steel (GX2CrNiMo19-11-2 / CF3M)",
        standard="IACS UR W27 / ASTM A743 CF3M",
        density_kg_m3=7900.0,
        youngs_modulus_Pa=193.0e9,
        poisson_ratio=0.30,
        yield_rp02_MPa=205.0,
        tensile_rm_MPa=480.0,
        seawater_fatigue_1e8_MPa=85.0,
        dnv_f_mat=45.0,
        abs_f_mat=2.10,
        min_elongation_pct=30.0,
    ),
}

_ALIASES: Dict[str, str] = {
    "cu3": "Cu3_NAB",
    "nab": "Cu3_NAB",
    "cu3_nab": "Cu3_NAB",
    "nialbr": "Cu3_NAB",
    "cu4": "Cu4_MAB",
    "mab": "Cu4_MAB",
    "cu4_mab": "Cu4_MAB",
    "cu1": "Cu1_MnBronze",
    "mnbronze": "Cu1_MnBronze",
    "cu1_mnbronze": "Cu1_MnBronze",
    "htb": "Cu1_MnBronze",
    "cu2": "Cu2_MnNiBronze",
    "cu2_mnnibronze": "Cu2_MnNiBronze",
    "ss_12cr4ni": "SS_12Cr4Ni",
    "12cr4ni": "SS_12Cr4Ni",
    "13cr4ni": "SS_12Cr4Ni",
    "ca6nm": "SS_12Cr4Ni",
    "ss_cf3m": "SS_CF3M",
    "cf3m": "SS_CF3M",
    "316l": "SS_CF3M",
}


def get_material(
    key_or_dict: Optional[Union[str, Mapping[str, Any], PropellerMaterial]] = None,
) -> PropellerMaterial:
    """Resolve a material code, alias, override mapping, or :class:`PropellerMaterial` instance."""
    if key_or_dict is None:
        return ALLOY_DATABASE["Cu3_NAB"]
    if isinstance(key_or_dict, PropellerMaterial):
        return key_or_dict
    if isinstance(key_or_dict, Mapping):
        return PropellerMaterial.from_dict(key_or_dict)
    raw = str(key_or_dict).strip()
    if raw in ALLOY_DATABASE:
        return ALLOY_DATABASE[raw]
    norm = raw.lower().replace("-", "_").replace(" ", "_")
    if norm in _ALIASES:
        return ALLOY_DATABASE[_ALIASES[norm]]
    for k, v in ALLOY_DATABASE.items():
        if k.lower() == norm:
            return v
    raise KeyError(
        f"Unknown propeller material {key_or_dict!r}; valid codes: {sorted(ALLOY_DATABASE.keys())}"
    )


def list_materials() -> List[PropellerMaterial]:
    """Return all certified propeller alloys in deterministic order."""
    return list(ALLOY_DATABASE.values())
