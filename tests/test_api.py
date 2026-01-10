#!/usr/bin/env python
"""
End-to-End Test Script for Student AI Tutor API
Tests complete workflow: Create Student -> Predict -> Analytics -> AI Chat
"""

import requests
import json
from typing import Dict, Any

BASE_URL = "http://localhost:8000/api/v1"
HEADERS = {"Content-Type": "application/json"}


def test_health_check():
    """Test health check endpoint."""
    print("\n" + "="*60)
    print("1. HEALTH CHECK")
    print("="*60)
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_create_student() -> str:
    """Create a test student."""
    print("\n" + "="*60)
    print("2. CREATE STUDENT")
    print("="*60)
    
    student_data = {
        "name": "Alice Johnson",
        "email": f"alice.johnson.{hash('alice') % 10000}@school.com",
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
        response = requests.post(
            f"{BASE_URL}/students/",
            json=student_data,
            headers=HEADERS,
            timeout=5
        )
        print(f"Status: {response.status_code}")
        if response.status_code in [200, 201]:
            student = response.json()
            print(f"✓ Student Created")
            print(f"  Student ID: {student['id']}")
            print(f"  Name: {student['name']}")
            print(f"  Email: {student['email']}")
            assert True
        else:
            print(f"Error: {response.text}")
            assert False, f"Create student failed: {response.text}"
    except Exception as e:
        print(f"Error: {e}")
        assert False, f"Create student error: {e}"


def test_predict_performance(student_id: str):
    """Make performance prediction for student."""
    print("\n" + "="*60)
    print("3. PREDICT PERFORMANCE")
    print("="*60)
    
    try:
        response = requests.post(
            f"{BASE_URL}/predictions/",
            json={"student_id": student_id},
            headers=HEADERS,
            timeout=5
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            prediction = response.json()
            print(f"✓ Prediction Made")
            print(f"  Predicted Score: {prediction['predicted_score']:.2f}/100")
            print(f"  Risk Level: {prediction['predicted_risk_level'].upper()}")
            print(f"  Confidence: {prediction['confidence_score']:.2%}")
            print(f"  Message: {prediction['message']}")
            assert True
        else:
            print(f"Error: {response.text}")
            assert False, f"Prediction failed: {response.text}"
    except Exception as e:
        print(f"Error: {e}")
        assert False, f"Prediction exception: {e}"


def test_get_analytics(student_id: str):
    """Get educational analytics for student."""
    print("\n" + "="*60)
    print("4. GET ANALYTICS")
    print("="*60)
    
    try:
        response = requests.get(
            f"{BASE_URL}/predictions/analytics/{student_id}",
            timeout=5
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            analytics = response.json()
            print(f"✓ Analytics Retrieved")
            print(f"  Average Score: {analytics['average_score']:.2f}/100")
            print(f"  Score Trend: {analytics['score_trend'].capitalize()}")
            print(f"  Weak Areas: {', '.join(analytics['weak_subjects'])}")
            print(f"  Strong Areas: {', '.join(analytics['strong_areas'])}")
            print(f"  Recommendation: {analytics['recommendation']}")
            assert True
        else:
            print(f"Error: {response.text}")
            assert False, f"Analytics failed: {response.text}"
    except Exception as e:
        print(f"Error: {e}")
        assert False, f"Analytics exception: {e}"


def test_ai_tutor_chat(student_id: str):
    """Test AI tutor chat functionality."""
    print("\n" + "="*60)
    print("5. AI TUTOR CHAT")
    print("="*60)
    
    chat_message = {
        "student_id": student_id,
        "message": "How can I improve my study habits to score better in exams?"
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/tutor/chat",
            json=chat_message,
            headers=HEADERS,
            timeout=10
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            chat_response = response.json()
            print(f"✓ AI Response Received")
            print(f"\n  User Message: {chat_response['user_message']}")
            print(f"\n  AI Response:\n{'-'*50}")
            print(f"  {chat_response['ai_response'][:300]}...")
            print(f"{'-'*50}")
            assert True
        else:
            print(f"Error: {response.text}")
            assert False, f"AI chat failed: {response.text}"
    except Exception as e:
        print(f"Error: {e}")
        assert False, f"AI chat exception: {e}"


def test_get_personalized_feedback(student_id: str):
    """Get personalized feedback from AI."""
    print("\n" + "="*60)
    print("6. PERSONALIZED FEEDBACK")
    print("="*60)
    
    try:
        response = requests.post(
            f"{BASE_URL}/tutor/feedback/{student_id}?predicted_score=80.5&risk_level=low",
            timeout=10
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            feedback = response.json()
            print(f"✓ Personalized Feedback Generated")
            print(f"\n  Feedback:\n{'-'*50}")
            print(f"  {feedback['feedback'][:300]}...")
            print(f"{'-'*50}")
            assert True
        else:
            print(f"Error: {response.text}")
            assert False, f"Feedback failed: {response.text}"
    except Exception as e:
        print(f"Error: {e}")
        assert False, f"Feedback exception: {e}"


def main():
    """Run complete end-to-end test."""
    print("\n" + "="*60)
    print("STUDENT AI TUTOR - END-TO-END TEST")
    print("="*60)
    
    results = {}
    
    # 1. Health Check
    results['health'] = test_health_check()
    if not results['health']:
        print("\n❌ Server is not running. Please start the server first:")
        print("   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000")
        return
    
    # 2. Create Student
    student_id = test_create_student()
    if not student_id:
        print("\n❌ Failed to create student")
        return
    results['create_student'] = True
    
    # 3. Predict Performance
    results['predict'] = test_predict_performance(student_id)
    
    # 4. Get Analytics
    results['analytics'] = test_get_analytics(student_id)
    
    # 5. AI Tutor Chat
    results['ai_chat'] = test_ai_tutor_chat(student_id)
    
    # 6. Get Personalized Feedback
    results['feedback'] = test_get_personalized_feedback(student_id)
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name.replace('_', ' ').title():.<40} {status}")
    
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
    else:
        print("\n⚠️  Some tests failed. Check errors above.")


if __name__ == "__main__":
    main()
