# Machine Failure Predictor

![CI](https://github.com/YOUR-USERNAME/machine-failure-predictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A predictive maintenance system that reads machine sensor data (temperature, speed, torque, tool wear) and **warns before a production machine breaks down**. It includes a trained model, a REST API, a live sensor simulator, an alert dashboard and Docker deployment.

<!-- After running it, take a screenshot of the dashboard, save it as docs/dashboard.png and uncomment:
![Dashboard](docs/dashboard.png)
-->

**Why it matters:** unplanned downtime on a production line is expensive. Lost output, rush repairs and scrapped material add up fast. Catching a failing machine early turns an emergency stop into a planned maintenance job.

## Architecture

```mermaid
flowchart LR
    A[AI4I 2020 dataset] --> B[Training pipeline<br/>scikit-learn]
    B --> C[(model.joblib)]
    S[Sensor simulator<br/>6 virtual machines] -- POST /readings --> D[FastAPI service]
    C --> D
    D --> E[Risk score + limit checks]
    E --> F[Alert monitor<br/>de-duplicated alerts]
    F --> G[Live dashboard]
```

1. **Explore** the data (`predictor/eda.py`, `notebooks/01_exploration.ipynb`).
2. **Train**: compare 3 models × 2 feature sets with cross-validation, tune the alert threshold and evaluate on a held-out test set (`predictor/train.py`).
3. **Serve** predictions through a FastAPI endpoint (`predictor/api.py`).
4. **Simulate** live sensor readings, including faults that develop gradually (`predictor/simulator.py`).
5. **Alert** on a dashboard that shows risk per machine, history and an alert feed (`dashboard/`).

## Quick start

### Option A: Docker (one command)

```bash
docker compose up --build
```

Open **http://localhost:8000**. The image downloads the dataset and trains the model during the build. A second container streams simulated sensor data, so alerts appear within about a minute.

### Option B: Local Python

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python scripts/download_data.py     # 1. get the data   -> data/ai4i2020.csv
python -m predictor.eda             # 2. explore        -> reports/eda/
python -m predictor.train           # 3. train          -> models/model.joblib + reports/metrics.md
uvicorn predictor.api:app --reload  # 4. serve          -> http://localhost:8000
```

In a **second terminal** (with the venv activated):

```bash
python -m predictor.simulator       # 5. stream live readings to the API
```

Interactive API docs: **http://localhost:8000/docs**

## Results

The training script writes a full report to [`reports/metrics.md`](reports/metrics.md), with figures in `reports/figures/`.

<!-- Copy the headline numbers from reports/metrics.md after training on the real dataset -->
| Metric (held-out test set) | Value |
|---|---|
| Selected model | _fill in_ |
| PR-AUC | _fill in_ |
| ROC-AUC | _fill in_ |
| Recall at alert threshold | _fill in_ |
| Precision at alert threshold | _fill in_ |

## How it works: design decisions

**No data leakage.** The dataset has columns `TWF, HDF, PWF, OSF, RNF` that say *which* type of failure happened. They are only known after a failure, so using them as inputs would let the model "cheat". They are excluded from the features and only used to analyse which failure types the model catches. `UDI` and `Product ID` are row identifiers and are excluded too.

**Imbalanced data → the right metric.** Only about 3% of rows are failures. A model that always predicts "no failure" scores 97% accuracy and is useless. Models are ranked by **PR-AUC** (average precision), and recall and precision are reported at the chosen threshold.

**Feature engineering from physics.** Three features are derived from the raw sensors:

| Feature | Formula | Why |
|---|---|---|
| Temperature gap | process temp − air temp | small gap = machine can't shed heat |
| Power | torque × rotational speed (rad/s) | too low or too high power stresses the drive |
| Strain | tool wear × torque | a worn tool under high load breaks |

`train.py` measures whether these features help by training every model with and without them.

**Model selection.** Logistic regression (baseline), random forest and histogram gradient boosting are compared with stratified 5-fold cross-validation on the training set. The test set is used exactly once, at the end.

**Threshold tuning instead of 0.5.** A missed breakdown costs far more than an extra inspection. The alert threshold is chosen on out-of-fold predictions to maximise **F2** (recall weighted twice as much as precision). The report compares this with the default 0.5 threshold.

**Explainable alerts.** Alongside the ML probability, the API checks each reading against the operating limits documented for the dataset (heat dissipation, power window, overstrain, tool life). The operator sees *what* is wrong, for example "Poor cooling: temp gap 7.9 K at 1310 rpm", not only a score.

**Alert de-duplication.** A machine hovering near the threshold would flap between OK and critical and flood the operator. The monitor raises one alert per incident and only escalates (warning → critical). An incident closes after 5 consecutive healthy readings.

**Realistic simulation.** Simulated machines drift normally and develop faults gradually (cooling degradation, overload, belt slip). When a machine stays critical, a simulated maintenance crew repairs it, so the dashboard shows the full detect → alert → fix → recover loop.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and model status |
| GET | `/model/info` | Model type, features, threshold, test metrics |
| POST | `/predict` | Score one reading (stateless) |
| POST | `/predict/batch` | Score up to 1000 readings |
| POST | `/readings` | Ingest a live reading from a machine; may raise an alert |
| GET | `/machines` | Latest state and risk history per machine |
| GET | `/alerts` | Recent alerts |
| POST | `/alerts/{id}/ack` | Acknowledge an alert |
| GET | `/summary` | Fleet counts for the dashboard |
| POST | `/reset` | Clear live state |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"machine_type": "L", "air_temperature_k": 301.5, "process_temperature_k": 309.4,
       "rotational_speed_rpm": 1310, "torque_nm": 54.0, "tool_wear_min": 140}'
```

```json
{
  "failure_probability": 0.97,
  "risk_level": "critical",
  "will_fail": true,
  "derived": {"temp_diff_k": 7.9, "power_w": 7408.0, "strain_min_nm": 7560.0},
  "findings": [{"code": "HDF", "severity": "critical", "message": "Poor cooling: temp gap 7.9 K at 1310 rpm"}]
}
```

(The exact probability depends on the trained model.)

## Project structure

```
├── predictor/
│   ├── config.py        # paths, column names, domain limits
│   ├── data.py          # loading, cleaning, feature engineering
│   ├── eda.py           # exploratory analysis -> reports/eda/
│   ├── train.py         # model comparison, threshold tuning, evaluation
│   ├── model.py         # loads the model and scores readings
│   ├── rules.py         # explainable operating-limit checks
│   ├── schemas.py       # API request/response validation (Pydantic)
│   ├── monitor.py       # live machine state + alert de-duplication
│   ├── api.py           # FastAPI app (also serves the dashboard)
│   └── simulator.py     # virtual machines streaming sensor data
├── dashboard/           # HTML/CSS/JS dashboard, no build step
├── notebooks/           # exploration notebook
├── scripts/download_data.py
├── tests/               # pytest suite (runs offline on synthetic data)
├── reports/             # generated metrics and figures
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Testing

```bash
pytest          # 19 tests: data, features, leakage, model, API, simulator
ruff check .    # lint
```

The tests use a small **synthetic** dataset generated with the same rules as AI4I 2020 (`tests/synthetic.py`). They run offline in about 10 seconds and check that the pipeline works. All model results reported above come from the real dataset.

GitHub Actions runs lint and tests on every push, then builds the Docker image and smoke-tests the running container.

## Limitations and next steps

- **The dataset is synthetic.** AI4I 2020 was generated to reflect real milling machines, and its failure rules are relatively clean. Real plant data is noisier, so performance would be lower and more feature work would be needed.
- **Each reading is scored independently.** Real sensors stream time series; rolling-window features (trends, rate of change) would catch slow degradation earlier.
- **In-memory state.** Production would use a message broker (MQTT or Kafka) for sensor data, a time-series database for history, and authentication on the API.
- **Model lifecycle.** Add drift monitoring and scheduled retraining (for example with MLflow), and send alerts to the maintenance team's tools (email, Teams, CMMS tickets).

## Dataset

AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Licensed under CC BY 4.0. See [`data/README.md`](data/README.md).
