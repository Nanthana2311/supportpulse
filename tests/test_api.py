from fastapi.testclient import TestClient

from app.main import app


VALID_QUEUES = {
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
    "Human Resources",
    "General Inquiry",
}

VALID_PRIORITIES = {
    "low",
    "medium",
    "high",
}


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "SupportPulse API"
    assert response.json()["documentation"] == "/docs"


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "models_loaded": True,
    }


def test_prediction_endpoint():
    request_data = {
        "subject": "Charged twice for my subscription",
        "body": (
            "I was charged twice for my monthly subscription. "
            "Please refund the extra payment."
        ),
    }

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=request_data,
        )

    assert response.status_code == 200

    prediction = response.json()

    assert prediction["predicted_queue"] in VALID_QUEUES
    assert prediction["predicted_priority"] in VALID_PRIORITIES
    assert prediction["queue_confidence_margin"] >= 0
    assert prediction["priority_confidence_margin"] >= 0
    assert (
        prediction["model_type"]
        == "word_char_tfidf_linear_svm"
    )


def test_short_body_is_rejected():
    request_data = {
        "subject": "Help",
        "body": "Too short",
    }

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=request_data,
        )

    assert response.status_code == 422


def test_missing_body_is_rejected():
    request_data = {
        "subject": "Unable to access account",
    }

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=request_data,
        )

    assert response.status_code == 422