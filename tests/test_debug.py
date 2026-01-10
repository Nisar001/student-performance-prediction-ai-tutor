#!/usr/bin/env python
"""Debug test to see detailed error messages from server."""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_create_student_debug():
    """Test creating a student with detailed error output."""
    
    student_data = {
        "name": "Test Student",
        "email": f"test.student.{int(time.time())}@example.com",
        "grade_level": 10,
        "attendance_rate": 85.0,
        "study_hours_per_week": 15.0,
        "previous_score": 80.0,
        "class_participation": 75.0,
        "assignment_completion": 90.0,
        "behavioral_score": 85.0,
        "sleep_hours": 8.0,
        "practice_tests_completed": 5
    }
    
    print("\n" + "="*70)
    print("CREATING STUDENT")
    print("="*70)
    print(f"Request Data: {json.dumps(student_data, indent=2)}")
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/v1/students/",
            json=student_data,
            timeout=30
        )
        
        print(f"\nStatus Code: {response.status_code}")
        print(f"Response Headers: {dict(response.headers)}")
        print(f"Response Body: {response.text}")
        
        if response.status_code == 201:
            print("\n✅ SUCCESS: Student created")
            data = response.json()
            assert data.get("id") is not None
            assert True
        else:
            print(f"\n❌ ERROR: HTTP {response.status_code}")
            try:
                print(f"Error Details: {json.dumps(response.json(), indent=2)}")
            except:
                print(f"Raw Response: {response.text}")
            assert False, f"HTTP {response.status_code}: {response.text}"
            
    except requests.exceptions.ConnectionError as e:
        print(f"\n❌ CONNECTION ERROR: {e}")
        assert False, f"Connection error: {e}"
    except requests.exceptions.Timeout as e:
        print(f"\n❌ TIMEOUT: {e}")
        assert False, f"Timeout: {e}"
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {type(e).__name__}: {e}")
        assert False, f"Unexpected error: {e}"

if __name__ == "__main__":
    test_create_student_debug()
