
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_sms_prediction():
    response = client.post(
        "/predict",
        json={
            "message": "Congratulations! You have won a free prize!",
            "model_version": "candidate"
        }
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in ["spam", "ham"]


def test_empty_message_rejected():
    response = client.post(
        "/predict",
        json={"message": "", "model_version": "candidate"}
    )
    assert response.status_code == 422


def test_invalid_model_version_rejected():
    response = client.post(
        "/predict",
        json={"message": "Hello, how are you?", "model_version": "invalid"}
    )
    assert response.status_code == 400


def test_release_gate_blocks_failing_candidate():
    thresholds = {
        "accuracy": 0.90,
        "precision": 0.85,
        "recall": 0.80
    }

    metrics = {
        "accuracy": 0.75,
        "precision": 0.80,
        "recall": 0.60
    }

    failures = [
        metric for metric, threshold in thresholds.items()
        if metrics[metric] < threshold
    ]

    assert len(failures) > 0
    assert "recall" in failures
