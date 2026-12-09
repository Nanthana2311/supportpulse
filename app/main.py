from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_FOLDER = Path("models")
QUEUE_MODEL_FILE = MODEL_FOLDER / "queue_model.joblib"
PRIORITY_MODEL_FILE = MODEL_FOLDER / "priority_model.joblib"

queue_model = None
priority_model = None


class TicketRequest(BaseModel):
    """Information supplied for one customer-support ticket."""

    subject: str = Field(
        default="",
        max_length=300,
        description="Short summary of the customer issue",
    )
    body: str = Field(
        min_length=20,
        max_length=10000,
        description="Full customer-support message",
    )


class PredictionResponse(BaseModel):
    """Predictions returned by SupportPulse."""

    predicted_queue: str
    queue_confidence_margin: float
    predicted_priority: str
    priority_confidence_margin: float
    model_type: str


def load_models():
    """Load the trained pipelines from the models folder."""

    global queue_model
    global priority_model

    missing_files = [
        str(path)
        for path in [QUEUE_MODEL_FILE, PRIORITY_MODEL_FILE]
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required model files are missing: "
            + ", ".join(missing_files)
            + ". Run: python scripts\\compare_models.py"
        )

    queue_model = joblib.load(QUEUE_MODEL_FILE)
    priority_model = joblib.load(PRIORITY_MODEL_FILE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once when the API starts."""

    load_models()
    yield


app = FastAPI(
    title="SupportPulse API",
    description=(
        "Predicts the support queue and priority of an English "
        "customer-support ticket."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def create_model_text(subject: str, body: str) -> str:
    """Create text in the same format used during model training."""

    clean_subject = " ".join(subject.split())
    clean_body = " ".join(body.split())

    if clean_subject:
        return f"Subject: {clean_subject} Body: {clean_body}"

    return f"Body: {clean_body}"


def predict_with_margin(model, text: str):
    """
    Return the predicted class and its decision margin.

    The margin is the difference between the highest and
    second-highest Linear SVM decision scores. It is not a probability.
    """

    predicted_class = str(model.predict([text])[0])
    decision_scores = np.asarray(model.decision_function([text]))[0]

    if decision_scores.ndim == 0:
        margin = abs(float(decision_scores))
    else:
        sorted_scores = np.sort(decision_scores)
        margin = float(sorted_scores[-1] - sorted_scores[-2])

    return predicted_class, round(margin, 4)


@app.get("/")
def root():
    """Return basic information about the API."""

    return {
        "name": "SupportPulse API",
        "version": "0.1.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    """Confirm that the service and models are available."""

    models_loaded = (
        queue_model is not None
        and priority_model is not None
    )

    if not models_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction models are not loaded.",
        )

    return {
        "status": "healthy",
        "models_loaded": True,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_ticket(ticket: TicketRequest):
    """Predict the queue and priority of one support ticket."""

    if queue_model is None or priority_model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction models are not loaded.",
        )

    model_text = create_model_text(
        subject=ticket.subject,
        body=ticket.body,
    )

    predicted_queue, queue_margin = predict_with_margin(
        queue_model,
        model_text,
    )

    predicted_priority, priority_margin = predict_with_margin(
        priority_model,
        model_text,
    )

    return PredictionResponse(
        predicted_queue=predicted_queue,
        queue_confidence_margin=queue_margin,
        predicted_priority=predicted_priority,
        priority_confidence_margin=priority_margin,
        model_type="word_char_tfidf_linear_svm",
    )