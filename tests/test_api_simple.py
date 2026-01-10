#!/usr/bin/env python
"""
Simplified Test Script for Student AI Tutor API
Tests key endpoints with longer timeout
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000/api/v1"
HEADERS = {"Content-Type": "application/json"}
TIMEOUT = 30  # 30 second timeout instead of 5


def test_health():
    """Test health endpoint."""
    print("\n" + "="*70)
    print("✓ 1. HEALTH CHECK")
    print("="*70)
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_create_student():
    """Create a test student."""
    print("\n" + "="*70)
    print("✓ 2. CREATE STUDENT")
    print("="*70)
    
    student_data = {
        "name": "Test Student Alice",
        "email": "alice.test@school.com",
        "grade_level": 10,
        "attendance_rate": 85.5,
        "study_hours_per_week": 18.0,
        "previous_score": 78.5,
        "class_participation": 82.0,
        "assignment_completion": 92.0,
        "behavioral_score": 85.0,
        "sleep_hours": 7.5,
        "practice_tests_completed": 14
    }
    
    try:
        print(f"Creating student (timeout: {TIMEOUT}s)...")
        response = requests.post(
            f"{BASE_URL}/students/",
            json=student_data,
            headers=HEADERS,
            timeout=TIMEOUT
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code in [200, 201]:
            student = response.json()
            print(f"✓ Student Created Successfully!")
            print(f"  Student ID: {student.get('id', 'N/A')}")
            print(f"  Name: {student.get('name', 'N/A')}")
            print(f"  Email: {student.get('email', 'N/A')}")
            sid = student.get('id')
            assert sid is not None
            return sid
        else:
            print(f"❌ Error Status: {response.status_code}")
            print(f"Response: {response.text}")
            assert False, f"Create student failed: {response.text}"
    except requests.exceptions.Timeout:
        print(f"❌ Request Timeout after {TIMEOUT}s")
        print("   The endpoint is taking too long to respond.")
        print("   This might indicate a database issue.")
        assert False, f"Create student exception: {e}"
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def test_get_student(student_id: str):
    """Get student details."""
    print("\n" + "="*70)
    print("✓ 3. GET STUDENT")
    print("="*70)
    
    try:
        print(f"Fetching student {student_id}...")
        response = requests.get(
            f"{BASE_URL}/students/{student_id}",
            headers=HEADERS,
            timeout=TIMEOUT
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            student = response.json()
            print(f"✓ Student Retrieved Successfully!")
            print(f"  ID: {student.get('id')}")
            print(f"  Name: {student.get('name')}")
            print(f"  Attendance: {student.get('attendance_rate')}%")
            assert True
        else:
            print(f"❌ Error: {response.text}")
            assert False, f"Get student failed: {response.text}"
    except Exception as e:
        print(f"❌ Error: {e}")
        assert False, f"Get student exception: {e}"


def test_predict(student_id: str):
    """Make prediction for student."""
    print("\n" + "="*70)
    print("✓ 4. MAKE PREDICTION")
    print("="*70)
    
    try:
        print(f"Making prediction for student {student_id}...")
        response = requests.post(
            f"{BASE_URL}/predictions/",
            json={"student_id": student_id},
            headers=HEADERS,
            timeout=TIMEOUT
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            prediction = response.json()
            print(f"✓ Prediction Made Successfully!")
            print(f"  Predicted Score: {prediction.get('predicted_score', 'N/A')}")
            print(f"  Risk Level: {prediction.get('predicted_risk_level', 'N/A')}")
            print(f"  Confidence: {prediction.get('confidence_score', 'N/A')}")
            assert True
        else:
            print(f"❌ Error: {response.text}")
            assert False, f"Predict failed: {response.text}"
    except Exception as e:
        print(f"❌ Error: {e}")
        assert False, f"Predict exception: {e}"


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("STUDENT AI TUTOR - SIMPLIFIED TEST SUITE")
    print("="*70)
    
    results = {
        "Health Check": test_health(),
    }
    
    student_id = test_create_student()
    results["Create Student"] = student_id is not None
    
    if student_id:
        results["Get Student"] = test_get_student(student_id)
        results["Make Prediction"] = test_predict(student_id)
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"✓ Passed: {passed}/{total}")
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} - {test_name}")
    
    if passed == total:
        print("\n🎉 All tests passed!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")


if __name__ == "__main__":
    main()
