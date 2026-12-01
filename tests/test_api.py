from predictor.simulator import build_fleet
from tests.conftest import NORMAL, RISKY


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "version": "1.0.0"}


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["model_name"] in {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert 0 < info["alert_threshold"] < 1


def test_predict_normal_vs_risky(client):
    normal = client.post("/predict", json=NORMAL).json()
    risky = client.post("/predict", json=RISKY).json()
    assert risky["failure_probability"] > normal["failure_probability"]
    assert any(f["code"] == "HDF" for f in risky["findings"])


def test_predict_rejects_invalid_input(client):
    assert client.post("/predict", json={**NORMAL, "machine_type": "X"}).status_code == 422
    assert client.post("/predict", json={**NORMAL, "torque_nm": -5}).status_code == 422
    missing = {k: v for k, v in NORMAL.items() if k != "tool_wear_min"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_predict(client):
    res = client.post("/predict/batch", json={"readings": [NORMAL, RISKY]})
    assert res.status_code == 200 and len(res.json()) == 2


def test_readings_create_alert_once_per_incident(client):
    first = client.post("/readings", json={**RISKY, "machine_id": "CNC-01"}).json()
    assert first["alert"] is not None
    # Same machine still in trouble: no duplicate alert
    second = client.post("/readings", json={**RISKY, "machine_id": "CNC-01"}).json()
    assert second["alert"] is None

    alerts = client.get("/alerts").json()
    assert len(alerts) == 1 and alerts[0]["machine_id"] == "CNC-01"

    acked = client.post(f"/alerts/{alerts[0]['id']}/ack").json()
    assert acked["acknowledged"] is True
    assert client.get("/summary").json()["open_alerts"] == 0
    assert client.post("/alerts/9999/ack").status_code == 404


def test_machines_endpoint_tracks_history(client):
    for _ in range(3):
        client.post("/readings", json={**NORMAL, "machine_id": "CNC-02"})
    machines = client.get("/machines").json()
    assert machines[0]["machine_id"] == "CNC-02"
    assert len(machines[0]["history"]) == 3


def test_simulator_readings_are_accepted_by_api(client):
    fleet = build_fleet(4, seed=1, fault_rate=0.2)
    for _ in range(30):
        for machine in fleet:
            res = client.post("/readings", json=machine.step())
            assert res.status_code == 200, res.text
            machine.feedback(res.json()["risk_level"])
    assert client.get("/summary").json()["machines"] == 4


def test_dashboard_is_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "Machine health" in res.text
    assert client.get("/static/app.js").status_code == 200
