from copy import deepcopy
from pathlib import Path

import pytest

from hullres.device_check import CASE, HASHES, compare_devices, verify_pair


def matched():
    rows = [dict(iteration=n, thrust_N=250.0, torque_Nm=100.0) for n in range(440, 446)]
    return dict(
        code=261,
        precision="double",
        sha256=HASHES,
        runs=[
            dict(
                samples=deepcopy(rows),
                device=d,
                sha256=HASHES,
                verified_device=True,
                ranks=1,
                cells=575_332,
                version="26.1.0",
            )
            for d in ("cpu", "gpu")
        ],
    )


def test_offline_pair():
    verify_pair(Path(__file__).resolve().parents[1] / CASE)


def test_comparison_recomputes_every_load_and_fails_closed():
    a = matched()
    assert compare_devices(a, 261)["status"] == "PASS"
    a["runs"][1]["samples"][3]["torque_Nm"] = 102.0
    assert compare_devices(a, 261)["status"] == "FAIL"
    a["runs"][1]["samples"][3]["torque_Nm"] = float("nan")
    with pytest.raises(ValueError):
        compare_devices(a, 261)


@pytest.mark.parametrize(
    "defect", ["rank", "device", "both_grids", "truthy", "build", "grid", "counter", "start", "year"]
)
def test_reject_false_evidence(defect):
    data = matched()
    gpu = data["runs"][1]
    if defect == "both_grids":
        for run in data["runs"]:
            run["cells"] = 42
    if defect == "truthy":
        gpu["verified_device"] = "false"
    if defect == "rank":
        gpu["ranks"] = 2
    if defect == "device":
        gpu["verified_device"] = False
    if defect == "build":
        gpu["version"] = "27.1.0"
    if defect == "grid":
        gpu["cells"] = 101
    if defect == "counter":
        gpu["samples"].pop()
    if defect == "start":
        gpu["samples"][0]["torque_Nm"] = 91
    with pytest.raises(ValueError):
        compare_devices(data, 271 if defect == "year" else 261)
