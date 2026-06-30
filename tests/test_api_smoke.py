"""Smoke test de l'API FastAPI : l'app se construit et les routes de base repondent.

Verifie que le backend du dashboard demarre (imports, middleware, routes) sans
toucher au GPU ni entrainer quoi que ce soit. Necessite httpx (dependance de
TestClient) — present dans requirements-dev / l'install CI.
"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from apps.api.main import app  # noqa: E402

client = TestClient(app)


def test_health_ok():
    resp = client.get("/api/health")
    assert resp.status_code == 200


def test_train_state_route():
    resp = client.get("/api/train/state")
    assert resp.status_code == 200
    assert isinstance(resp.json(), dict)


def test_checkpoints_route():
    resp = client.get("/api/checkpoints")
    assert resp.status_code == 200
    # liste de checkpoints (ou objet structure) — on verifie juste un JSON exploitable
    assert isinstance(resp.json(), (list, dict))


def test_unknown_route_404():
    assert client.get("/api/does-not-exist").status_code == 404
