import io
import json
import uuid
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def _make_student_payload():
    return {
        "name": f"Test Student {uuid.uuid4().hex[:6]}",
        "email": f"test_{uuid.uuid4().hex[:6]}@school.com",
        "grade_level": 10,
        "attendance_rate": 88.5,
        "study_hours_per_week": 12.0,
        "previous_score": 72.0,
        "class_participation": 80.0,
        "assignment_completion": 90.0,
        "behavioral_score": 85.0,
        "sleep_hours": 7.5,
        "practice_tests_completed": 6,
    }


def test_health_check():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"


def test_student_prediction_advice_report_flow():
    # Create student
    student_payload = _make_student_payload()
    resp = client.post("/api/v1/students/", json=student_payload)
    assert resp.status_code == 201
    student = resp.json()
    student_id = student["id"]

    # Predict
    resp_pred = client.post("/api/v1/predictions/", json={"student_id": student_id})
    assert resp_pred.status_code == 200
    prediction = resp_pred.json()
    for key in ["predicted_score", "predicted_risk_level", "confidence_score"]:
        assert key in prediction

    # Analytics
    resp_analytics = client.get(f"/api/v1/predictions/analytics/{student_id}")
    assert resp_analytics.status_code == 200
    analytics = resp_analytics.json()
    assert analytics["student_id"] == student_id

    # Tutor advice
    resp_advice = client.post("/api/v1/tutor/advice", json={"student_id": student_id})
    assert resp_advice.status_code == 200
    advice = resp_advice.json()
    assert "message" in advice

    # Report
    resp_report = client.get(f"/api/v1/report/{student_id}")
    assert resp_report.status_code == 200
    report = resp_report.json()
    assert report["student_id"] == student_id
    assert "analytics" in report


def test_dataset_upload_csv():
    csv_content = "attendance_rate,study_hours_per_week,previous_score,class_participation,assignment_completion,behavioral_score,sleep_hours,practice_tests_completed\n"
    csv_content += "90,15,80,85,92,88,7,5\n"
    file_data = io.BytesIO(csv_content.encode())
    resp = client.post(
        "/api/v1/upload/",
        files={"file": ("sample.csv", file_data, "text/csv")},
    )
    assert resp.status_code == 201
    payload = resp.json()
    assert "dataset_id" in payload
    assert payload["rows"] >= 1


def test_trigger_training_job_monkeypatched(monkeypatch):
    # Monkeypatch Celery delay to avoid broker requirement
    calls = {}

    def fake_delay(job_id, dataset_id=None):
        calls["called"] = True
        calls["job_id"] = job_id
        calls["dataset_id"] = dataset_id
        return None

    from app.tasks import training_tasks

    monkeypatch.setattr(training_tasks.train_models_task, "delay", fake_delay)

    resp = client.post("/api/v1/train/")
    assert resp.status_code == 202
    data = resp.json()
    assert data["job_id"]
    assert data["status"] == "pending"
    assert calls.get("called") is True
