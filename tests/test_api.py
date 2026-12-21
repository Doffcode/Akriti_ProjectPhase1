"""FastAPI route and module toggle tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.app.server import create_app


def test_health_and_module_toggles() -> None:
    app = create_app()
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert set(body["modules"].keys()) == {"weapon", "expression", "movement"}
    assert body["modules"]["expression"]["backend"] == "hsemotion"

    t_res = client.post("/api/modules/toggle", json={"module": "expression", "enabled": False})
    assert t_res.status_code == 200
    assert t_res.json()["enabled"] is False

    bad_res = client.post("/api/modules/toggle", json={"module": "unknown_mod", "enabled": True})
    assert bad_res.status_code == 400

    inc_res = client.get("/api/incidents")
    assert inc_res.status_code == 200
    assert "incidents" in inc_res.json()
