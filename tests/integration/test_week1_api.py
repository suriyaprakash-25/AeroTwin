"""Week 1 Integration Tests: FastAPI /api/v1 health, turbine blade geometry, upload, and PyTorch T(x,y,z,t) predict."""

from __future__ import annotations

from fastapi.testclient import TestClient

from aerotwin.core.config import ConfigManager
from aerotwin.main import create_app
from aerotwin.meshing.parsers import BladeGeometryGenerator


def test_week1_api_workflow(isolated_config: ConfigManager) -> None:
    app = create_app(isolated_config)
    with TestClient(app) as client:
        # 1. Frontend React/Three.js page and static modules are served
        home = client.get("/")
        assert home.status_code == 200
        assert "AeroTwin" in home.text
        assert client.get("/js/app.js").status_code == 200
        assert client.get("/js/bladeViewport.js").status_code == 200
        assert client.get("/css/styles.css").status_code == 200

        # 2. Versioned health endpoint
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["api_version"] == "v1"

        # 3. Auto-provisioned turbine blade mesh & Three.js geometry buffer
        meshes = client.get("/api/v1/meshes")
        assert meshes.status_code == 200
        mesh_list = meshes.json()
        assert len(mesh_list) >= 1
        default_mesh_id = mesh_list[0]["mesh_id"]

        geom = client.get(f"/api/v1/meshes/{default_mesh_id}/geometry")
        assert geom.status_code == 200
        geom_json = geom.json()
        assert geom_json["vertex_count"] > 100
        assert len(geom_json["vertices"]) == geom_json["vertex_count"] * 3

        # 4. Upload custom STL blade mesh & verify RFC 7807 validation error on bad extension
        stl_bytes = BladeGeometryGenerator.to_ascii_stl(BladeGeometryGenerator.generate_turbine_blade(8, 16))
        uploaded = client.post(
            "/api/v1/meshes",
            data={"name": "Custom-Blade"},
            files={"file": ("custom_blade.stl", stl_bytes, "application/octet-stream")},
        )
        assert uploaded.status_code == 201
        assert uploaded.json()["source_format"] == "stl"

        bad_upload = client.post(
            "/api/v1/meshes",
            data={"name": "Bad"},
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert bad_upload.status_code == 422
        assert bad_upload.json()["title"] == "Validation Error"

        # 5. Week 1 PyTorch Heat-PINN T(x, y, z, t) prediction + 3D/2D PDE residual
        for pde in ("HEAT_3D_TRANSIENT", "HEAT_2D_TRANSIENT"):
            pred = client.post(
                "/api/v1/models/heat-pinn/predict",
                json={
                    "pde_type": pde,
                    "coords_xyzt": [[0.1, -0.2, 0.5, 2.0], [0.0, 0.0, 0.0, 0.0]],
                    "thermal_diffusivity": 0.08,
                },
            )
            assert pred.status_code == 200
            pred_json = pred.json()
            assert pred_json["pde_type"] == pde
            assert pred_json["count"] == 2
            assert len(pred_json["predictions_k"]) == 2
            assert len(pred_json["pde_residuals"]) == 2

        bad_coords = client.post(
            "/api/v1/models/heat-pinn/predict",
            json={"pde_type": "HEAT_3D_TRANSIENT", "coords_xyzt": [[0.1, 0.2]]},
        )
        assert bad_coords.status_code == 422
