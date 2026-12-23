"""Automated verification for the Pre-Mesh Preview ('Preview Mesh' button before creating a mesh)."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from hullres_api.binary_mesh import unpack_binary_bundle
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parents[1]


def test_pre_mesh_preview_on_fresh_hull_without_msh_h5(tmp_path: Path) -> None:
    """Before any Fluent .msh.h5 mesh exists, Preview Mesh must synthesize adaptive hexcore, BOI & prism cuts."""
    sess = StudioSession(ROOT)
    sess.prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.step", preserve_config=False)
    sess.prj.cfg["work_dir"] = str(tmp_path / "fresh_unmeshed_run")
    app = create_app(sess)
    client = TestClient(app)

    r_med = client.get(
        "/api/mesh/fluent_preview?groups=hull,centre,water,station_x,boi_zones,prop_disk&source_mode=pre_mesh"
    )
    assert r_med.status_code == 200
    meta_med, bufs_med = unpack_binary_bundle(r_med.content)
    assert meta_med["available"] is True
    assert meta_med["source_mode"] == "pre_mesh"
    assert meta_med["has_saved_h5"] is False
    assert meta_med["pre_mesh_budget"]["est_cells"] > 50_000
    assert {"hull", "centre", "water", "station_x", "boi_zones", "prop_disk"} <= set(meta_med["groups"].keys())
    assert len(bufs_med["centre_edges"]) > 100
    assert len(bufs_med["station_x_edges"]) > 100

    # Changing quality from medium -> fine BEFORE meshing must immediately increase estimated cells & hull triangles!
    sess.update_domain_and_mesh({"mesh": {"quality": "fine"}})
    r_fine = client.get("/api/mesh/fluent_preview?groups=hull,centre,water&source_mode=pre_mesh")
    meta_fine, _ = unpack_binary_bundle(r_fine.content)
    assert meta_fine["pre_mesh_budget"]["est_cells"] > int(1.6 * meta_med["pre_mesh_budget"]["est_cells"])
    assert meta_fine["groups"]["hull"]["n_faces"] >= meta_med["groups"]["hull"]["n_faces"]


def test_pre_mesh_mode_overrides_saved_h5_and_reports_toggle() -> None:
    """Even when an older .msh.h5 exists in work_dir, source_mode=pre_mesh previews live setup changes."""
    sess = StudioSession(ROOT)
    yaml_p = ROOT / "wigley_converged_selfprop_3000.yaml"
    if yaml_p.is_file():
        sess.prj.open(str(yaml_p), load_hull=True)
        app = create_app(sess)
        client = TestClient(app)

        r_pre = client.get("/api/mesh/fluent_preview?groups=hull,centre,water&source_mode=pre_mesh")
        meta_pre, _ = unpack_binary_bundle(r_pre.content)
        assert meta_pre["source_mode"] == "pre_mesh"
        assert meta_pre["has_saved_h5"] is True

        r_h5 = client.get("/api/mesh/fluent_preview?groups=hull,centre&source_mode=fluent_h5")
        meta_h5, _ = unpack_binary_bundle(r_h5.content)
        assert meta_h5["source_mode"] == "fluent_h5"
        assert meta_h5["source"] == "fluent_h5"

    s1_tsx = (ROOT / "hullres_desktop" / "src" / "components" / "studios" / "HullDomainStudio.tsx").read_text(encoding="utf-8")
    s2_tsx = (ROOT / "hullres_desktop" / "src" / "components" / "studios" / "TowTankCfdStudio.tsx").read_text(encoding="utf-8")
    vp_tsx = (ROOT / "hullres_desktop" / "src" / "components" / "Viewport3D.tsx").read_text(encoding="utf-8")
    assert "Preview Mesh (Before Meshing)" in s1_tsx
    assert "Preview Mesh" in s2_tsx
    assert "Create Mesh" in vp_tsx
