
import re
import math
import joblib
import numpy as np
import json
import time
import uuid

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# Load saved model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sms_spam_model.pkl"

model = joblib.load(MODEL_PATH)

vocabulary = model["vocabulary"]
word_to_index = model["word_to_index"]
idf = model["idf"]

class_prior = model["class_prior"]
ham_word_prob = model["ham_word_prob"]
spam_word_prob = model["spam_word_prob"]

log_ham_prior = np.log(class_prior[0])
log_spam_prior = np.log(class_prior[1])

log_ham_word_prob = np.log(ham_word_prob)
log_spam_word_prob = np.log(spam_word_prob)

THRESHOLDS = {
    "baseline": 0.50,
    "candidate": 0.20
}
ACTIVE_MODEL_VERSION = "baseline"

app = FastAPI(
    title="SMS Spam Detection API",
    description="An AI service for classifying SMS messages.",
    version="1.0.0"
)


# Monitoring log file
LOG_DIR = BASE_DIR / "reports"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "api_requests.jsonl"


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # Capture model version from request body
    model_version = "unknown"

    if request.url.path == "/predict":
        try:
            body = await request.json()
            model_version = body.get("model_version", "candidate")
        except Exception:
            pass

    response = await call_next(request)

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "model_version": model_version,
        "status_code": response.status_code,
        "latency_ms": latency_ms
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(log_entry) + "\n")

    response.headers["X-Request-ID"] = request_id

    return response

class SMSRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    model_version: str | None = None

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = text.translate(str.maketrans('', '', '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())


def calculate_tf(tokens):
    counts = Counter(tokens)
    total = len(tokens)

    if total == 0:
        return {}

    return {
        word: count / total
        for word, count in counts.items()
    }


def predict_sms(message, threshold):
    cleaned = clean_text(message)
    tokens = tokenize(cleaned)

    vector = np.zeros(len(vocabulary))

    tf = calculate_tf(tokens)

    for word, tf_value in tf.items():
        if word in word_to_index:
            index = word_to_index[word]
            vector[index] = tf_value * idf[word]

    ham_score = (
        log_ham_prior +
        np.sum(vector * log_ham_word_prob)
    )

    spam_score = (
        log_spam_prior +
        np.sum(vector * log_spam_word_prob)
    )

    max_score = max(ham_score, spam_score)

    ham_exp = np.exp(ham_score - max_score)
    spam_exp = np.exp(spam_score - max_score)

    spam_probability = spam_exp / (ham_exp + spam_exp)

    prediction = (
        "spam" if spam_probability >= threshold else "ham"
    )

    return {
        "prediction": prediction,
        "spam_probability": round(float(spam_probability), 4)
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "sms-spam-detection",
        "version": app.version,
        "active_model_version": ACTIVE_MODEL_VERSION
    }


@app.post("/predict")
def predict(request: SMSRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=422,
            detail="Message cannot contain only whitespace."
        )

    selected_version = request.model_version or ACTIVE_MODEL_VERSION

    if selected_version not in THRESHOLDS:
        raise HTTPException(
            status_code=400,
            detail="model_version must be baseline or candidate."
        )

    result = predict_sms(
        request.message,
        THRESHOLDS[selected_version]
    )

    return {
        "message": request.message,
        "prediction": result["prediction"],
        "spam_probability": result["spam_probability"],
        "model_version": selected_version
    }
