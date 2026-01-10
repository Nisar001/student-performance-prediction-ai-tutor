"""Pytest configuration and shared fixtures."""

import sys
from pathlib import Path
import time
import uuid
import pytest
import requests

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Common API settings for tests
BASE_URL = "http://localhost:8000/api/v1"
HEADERS = {"Content-Type": "application/json"}
TIMEOUT = 15


@pytest.fixture(scope="session")
def student_id() -> str:
	"""Create a test student once and return the student ID.

	Ensures downstream tests that depend on a student have a valid ID.
	"""

	# Quick health check to fail fast if server is down
	try:
		resp = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
		if resp.status_code != 200:
			pytest.fail(f"Health endpoint failed: {resp.status_code} {resp.text}")
	except Exception as e:
		pytest.fail(f"Unable to reach API health endpoint: {e}")

	# Create a unique student
	unique_email = f"pytest.student.{uuid.uuid4().hex[:12]}@example.com"
	payload = {
		"name": "PyTest Student",
		"email": unique_email,
		"grade_level": 10,
		"attendance_rate": 85.0,
		"study_hours_per_week": 15.0,
		"previous_score": 80.0,
		"class_participation": 75.0,
		"assignment_completion": 90.0,
		"behavioral_score": 85.0,
		"sleep_hours": 8.0,
		"practice_tests_completed": 5,
	}

	try:
		resp = requests.post(
			f"{BASE_URL}/students/", json=payload, headers=HEADERS, timeout=TIMEOUT
		)
	except Exception as e:
		pytest.fail(f"Failed to create student: {e}")

	if resp.status_code not in (200, 201):
		pytest.fail(f"Create student failed: {resp.status_code} {resp.text}")

	data = resp.json()
	sid = data.get("id")
	if not sid:
		pytest.fail(f"Create student response missing 'id': {data}")

	return sid
