# SMS Spam Detection — MLOps Practical Assignment

## Overview

An SMS spam classification service built using a manually implemented TF-IDF pipeline and a Naive Bayes-style classifier.

This project demonstrates the MLOps lifecycle: data preparation, model evaluation, experiment tracking, release gating, API monitoring, drift detection, automated testing, versioning and rollback.

## Features

- SMS cleaning and exploratory data analysis.
- Manual TF-IDF implementation with a 5,000-word vocabulary.
- Naive Bayes-style classifier using TF-IDF features.
- Baseline and candidate configurations.
- Golden dataset containing 20 hand-written examples.
- MLflow experiment tracking with two runs.
- FastAPI prediction and health endpoints.
- Request IDs, status codes and latency monitoring.
- PSI-based simulated input-drift detection.
- Release gate with approved and blocked candidate demonstrations.
- Pytest tests and GitHub Actions CI.
- Rollback from candidate to baseline configuration.

## Model configurations

| Configuration | Threshold |
|---|---:|
| Baseline | 0.50 |
| Candidate | 0.20 |

Both configurations use the same trained model with different decision thresholds. They are not independently trained models.

## Evaluation results

Recorded exploratory held-out test results at threshold 0.20:

| Metric | Result |
|---|---:|
| Accuracy | 98.07% |
| Precision | 95.12% |
| Recall | 89.31% |
| F1-score | 92.13% |

Threshold selection was explored against the test split, so these are development results rather than an untouched final benchmark.

Both configurations scored 100% on the 20-example golden dataset. This small hand-written dataset is demonstration evidence, not proof of generalization.

## Project structure

```text
assignment/
├── .github/workflows/tests.yml
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
├── .gitignore
├── README.md
├── RELEASE_NOTES.md
└── requirements.txt
```

## Setup

Use Python 3.12 or newer, subject to dependency compatibility.

From the assignment directory:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the API

From the assignment directory:

```bash
uvicorn src.main:app --reload
```

Swagger documentation:

http://127.0.0.1:8000/docs

### Health endpoint

`GET /health`

### Prediction endpoint

`POST /predict`

Example:

```json
{
  "message": "Congratulations! You have won a free prize!"
}
```

You can optionally specify `"model_version": "baseline"` or `"candidate"`. If omitted, the API uses `ACTIVE_MODEL_VERSION` in `src/main.py`.

## Run tests

```bash
python -m pytest tests -v
```

## MLflow

The notebook records baseline and candidate experiment runs in the `SMS_Spam_Detection` experiment.

From the assignment directory, the current tracking database can be opened with:

```bash
mlflow ui --backend-store-uri sqlite:///notebooks/mlflow.db --port 5000
```

Open http://127.0.0.1:5000.

Use the exact tracking database path configured in the notebook if it differs.

## Monitoring and drift

Request records are written to `reports/api_requests.jsonl`. Monitoring metrics and the simulated drift results are saved in the reports directory.

The drift demonstration uses an intentionally shifted batch of long promotional messages. It is a simulated stress test, not evidence of naturally occurring production drift.

## Release gate and rollback

The release gate checks candidate metrics against configured thresholds. The project demonstrates both an approved candidate and a deliberately failing candidate that is blocked.

To roll back the default configuration, change:

```python
ACTIVE_MODEL_VERSION = "candidate"
```

to:

```python
ACTIVE_MODEL_VERSION = "baseline"
```

Save `src/main.py`, then verify `/health` reports `baseline`. Send a prediction without specifying `model_version` and verify that the response also reports `baseline`.

## Reproducibility and limitations

- The saved model is stored in `models/sms_spam_model.pkl`.
- The golden dataset is small and hand-written.
- Monitoring requests and drift are simulated for assignment evidence.
- Classifier scores have not been established as calibrated probabilities.
- Keep the required model artifact, datasets, tests and reports in the repository.
- Never publish API keys, passwords or private information.

## Author

PSEB AI Engineering Bootcamp — Module 9 Practical Assignment.
