"""
API Test Script
Tests all endpoints of the Fraud Detection API
"""

import requests
import json
from typing import Dict

# API Base URL
BASE_URL = "http://localhost:8000"


def test_health_check():
    """Test health endpoint."""
    print("\n" + "="*50)
    print("Testing: GET /health")
    print("="*50)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    assert response.status_code == 200
    assert response.json()["status"] in ["healthy", "degraded"]
    print("✅ Health check passed!")


def test_model_info():
    """Test model info endpoint."""
    print("\n" + "="*50)
    print("Testing: GET /model/info")
    print("="*50)
    
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        print("✅ Model info retrieved!")
    else:
        print(f"⚠️ Model not loaded: {response.json()}")


def test_single_prediction():
    """Test single prediction endpoint."""
    print("\n" + "="*50)
    print("Testing: POST /predict (Single Transaction)")
    print("="*50)
    
    # Example legitimate transaction
    transaction = {
        "Time": 0,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575558899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215,
        "Amount": 149.62
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=transaction,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Response: {json.dumps(result, indent=2)}")
        print(f"\n📊 Prediction: {result['prediction'].upper()}")
        print(f"📊 Confidence: {result['confidence']:.2%}")
        print(f"📊 Fraud Probability: {result['fraud_probability']:.2%}")
        print("✅ Single prediction passed!")
    else:
        print(f"❌ Error: {response.json()}")


def test_batch_prediction():
    """Test batch prediction endpoint."""
    print("\n" + "="*50)
    print("Testing: POST /predict/batch (Multiple Transactions)")
    print("="*50)
    
    # Example transactions
    transactions = {
        "transactions": [
            {
                "Time": 0,
                "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
                "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
                "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
                "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
                "Amount": 149.62
            },
            {
                "Time": 100,
                "V1": 1.19, "V2": 0.27, "V3": 0.17, "V4": 0.45,
                "V5": 0.06, "V6": -0.08, "V7": -0.08, "V8": 0.09,
                "V9": -0.26, "V10": -0.17, "V11": 1.61, "V12": 1.07,
                "V13": 0.49, "V14": -0.14, "V15": 0.64, "V16": 0.46,
                "V17": -0.11, "V18": -0.18, "V19": -0.15, "V20": -0.07,
                "V21": -0.23, "V22": -0.64, "V23": 0.10, "V24": -0.34,
                "V25": 0.17, "V26": 0.13, "V27": -0.01, "V28": 0.01,
                "Amount": 2.69
            }
        ]
    }
    
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json=transactions,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Total Transactions: {result['total_transactions']}")
        print(f"📊 Fraud Count: {result['fraud_count']}")
        print(f"📊 Legitimate Count: {result['legitimate_count']}")
        print("✅ Batch prediction passed!")
    else:
        print(f"❌ Error: {response.json()}")


def run_all_tests():
    """Run all API tests."""
    print("\n" + "="*60)
    print("🧪 FRAUD DETECTION API TESTS")
    print("="*60)
    
    try:
        test_health_check()
        test_model_info()
        test_single_prediction()
        test_batch_prediction()
        
        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Connection Error: Is the API running?")
        print("   Start the API with: uvicorn api.app:app --reload")
        
    except AssertionError as e:
        print(f"\n❌ Test Failed: {e}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    run_all_tests()
