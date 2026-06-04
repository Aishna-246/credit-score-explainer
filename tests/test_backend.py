"""API tests for the Credit Score Explainer FastAPI backend."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Allow imports when running pytest from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import BAND_RANK, app

VALID_BANDS = ["Poor", "Standard", "Good"]


@pytest.fixture
def client():
    """Return TestClient for the FastAPI app."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def good_payload():
    """High income, zero debt, perfect payment history → should predict Good."""
    return {
        "age": 35,
        "annual_income": 150000,
        "outstanding_debt": 1000,
        "credit_utilization_ratio": 10,
        "num_of_delayed_payment": 0,
        "credit_history_age": 10,
        "monthly_balance": 20000,
        "num_credit_card": 3,
        "interest_rate": 8,
        "delay_from_due_date": 0,
    }


@pytest.fixture
def poor_payload():
    """Low income, high debt, many late payments → should predict Poor."""
    return {
        "age": 22,
        "annual_income": 15000,
        "outstanding_debt": 80000,
        "credit_utilization_ratio": 90,
        "num_of_delayed_payment": 15,
        "credit_history_age": 1,
        "monthly_balance": 500,
        "num_credit_card": 8,
        "interest_rate": 35,
        "delay_from_due_date": 30,
    }


# --- Health ---


def test_health_endpoint_returns_ok(client):
    """GET /health should return status ok and model_loaded true."""
    response = client.get("/health")
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    data = response.json()
    assert data["status"] == "ok", f"Expected status ok, got {data['status']}"
    assert data["model_loaded"] is True, (
        f"Expected model_loaded true, got {data['model_loaded']}"
    )


# --- Predict ---


def test_predict_returns_valid_band(client, good_payload):
    """POST /predict should return a score band in Poor, Standard, or Good."""
    response = client.post("/predict", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    band = response.json()["score_band"]
    assert band in VALID_BANDS, f"Expected band in {VALID_BANDS}, got {band}"


def test_probabilities_sum_to_one(client, good_payload):
    """POST /predict probabilities should sum to approximately 1.0."""
    response = client.post("/predict", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    probabilities = response.json()["probabilities"]
    total = sum(probabilities.values())
    assert abs(total - 1.0) < 0.001, f"Expected probabilities to sum to 1.0, got {total}"


def test_good_profile_not_poor(client, good_payload):
    """A strong credit profile should not be classified as Poor."""
    response = client.post("/predict", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    band = response.json()["score_band"]
    assert band != "Poor", f"Expected Good or Standard, got {band}"


def test_poor_profile_not_good(client, poor_payload):
    """A weak credit profile should not be classified as Good."""
    response = client.post("/predict", json=poor_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    band = response.json()["score_band"]
    assert band != "Good", f"Expected Poor or Standard, got {band}"


def test_confidence_is_max_probability(client, good_payload):
    """Confidence should equal the highest class probability."""
    response = client.post("/predict", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    data = response.json()
    max_probability = max(data["probabilities"].values())
    assert abs(data["confidence"] - max_probability) < 0.001, (
        f"Expected confidence {max_probability}, got {data['confidence']}"
    )


# --- Explain ---


def test_explain_returns_all_features(client, good_payload):
    """POST /explain should return SHAP values for all 10 model features."""
    response = client.post("/explain", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    shap_values = response.json()["shap_values"]
    assert len(shap_values) == 10, f"Expected 10 features, got {len(shap_values)}"


def test_explain_directions_are_valid(client, good_payload):
    """Each SHAP entry direction should be either helps or hurts."""
    response = client.post("/explain", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    valid_directions = {"helps", "hurts"}
    for item in response.json()["shap_values"]:
        assert item["direction"] in valid_directions, (
            f"Expected helps or hurts, got {item['direction']}"
        )


def test_explain_plain_english_is_string(client, good_payload):
    """POST /explain should include a non-empty plain_english string."""
    response = client.post("/explain", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    plain_english = response.json()["plain_english"]
    assert isinstance(plain_english, str), (
        f"Expected plain_english to be a string, got {type(plain_english)}"
    )
    assert len(plain_english) > 0, "Expected plain_english to be non-empty"


# --- Simulate ---


def test_simulate_no_changes_same_band(client, good_payload):
    """Simulation without changes should keep the same score band."""
    response = client.post("/simulate", json=good_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    data = response.json()
    assert data["original_band"] == data["simulated_band"], (
        f"Expected same band, got {data['original_band']} -> {data['simulated_band']}"
    )


def test_simulate_zero_debt_maintains_or_improves(client, poor_payload):
    """Reducing debt to zero should not worsen the simulated score band."""
    simulate_payload = {
        **poor_payload,
        "new_outstanding_debt": 0,
    }
    response = client.post("/simulate", json=simulate_payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"

    data = response.json()
    original_rank = BAND_RANK[data["original_band"]]
    simulated_rank = BAND_RANK[data["simulated_band"]]
    assert simulated_rank >= original_rank, (
        f"Expected band to stay same or improve, got "
        f"{data['original_band']} -> {data['simulated_band']}"
    )


# --- Validation ---


def test_age_below_18_rejected(client, good_payload):
    """Age below 18 should be rejected with HTTP 422."""
    payload = {**good_payload, "age": 17}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"Expected 422, got {response.status_code}"


def test_age_above_100_rejected(client, good_payload):
    """Age above 100 should be rejected with HTTP 422."""
    payload = {**good_payload, "age": 101}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"Expected 422, got {response.status_code}"


def test_negative_income_rejected(client, good_payload):
    """Non-positive annual income should be rejected with HTTP 422."""
    payload = {**good_payload, "annual_income": -1000}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"Expected 422, got {response.status_code}"


def test_utilisation_above_100_rejected(client, good_payload):
    """Credit utilisation above 100 should be rejected with HTTP 422."""
    payload = {**good_payload, "credit_utilization_ratio": 101}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"Expected 422, got {response.status_code}"


def test_missing_required_field_rejected(client, good_payload):
    """Missing required fields should be rejected with HTTP 422."""
    payload = {key: value for key, value in good_payload.items() if key != "age"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"Expected 422, got {response.status_code}"
