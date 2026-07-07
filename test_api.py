"""
Test script for FastAPI Heart Disease Prediction API
Run AFTER: python train_model.py
Run AFTER: uvicorn app:app --reload
"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    print("Testing health endpoint...")
    r = requests.get(f"{BASE_URL}/")
    print(f"Status: {r.status_code}")
    print(f"Response: {r.json()}")
    print()

def test_features():
    print("Testing features endpoint...")
    r = requests.get(f"{BASE_URL}/features")
    print(f"Status: {r.status_code}")
    print(f"Features: {r.json()['features']}")
    print()

def test_predict():
    print("Testing prediction endpoint...")

    # High risk patient
    data1 = {
        "age": 65, "sex": 1, "cp": 3, "trestbps": 150,
        "chol": 280, "fbs": 1, "restecg": 2, "thalach": 120,
        "exang": 1, "oldpeak": 3.5, "slope": 2, "ca": 2, "thal": 2
    }

    # Low risk patient
    data2 = {
        "age": 30, "sex": 0, "cp": 0, "trestbps": 110,
        "chol": 180, "fbs": 0, "restecg": 0, "thalach": 190,
        "exang": 0, "oldpeak": 0.5, "slope": 0, "ca": 0, "thal": 0
    }

    for i, data in enumerate([data1, data2], 1):
        r = requests.post(f"{BASE_URL}/predict", json=data)
        print(f"Test case {i}: Status {r.status_code}")
        print(f"Response: {json.dumps(r.json(), indent=2)}")
        print()

if __name__ == "__main__":
    print("=" * 50)
    print("  API Testing Script")
    print("=" * 50)
    print()

    try:
        test_health()
        test_features()
        test_predict()
        print("All tests passed!")
    except requests.exceptions.ConnectionError:
        print("ERROR: Cannot connect to server.")
        print("Make sure FastAPI is running: uvicorn app:app --reload")
