from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True

def test_predict_endpoint():
    payload = {
        "order_id": "ORD01507",
        "product_category": "Electronics",
        "original_price_inr": 8160.73,
        "discount_amount_inr": 1547.20,
        "promised_delivery_days": 2,
        "actual_delivery_days": 8,
        "historical_customer_rating": 2.63,
        "previous_orders": 48,
        "previous_returns": 5,
        "payment_method": "COD"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["risk_tier"] == "High"

def test_predict_invalid_data():
    # Test negative price validation
    payload = {
        "order_id": "BAD_ORDER",
        "original_price_inr": -500, 
        "promised_delivery_days": 2,
        "actual_delivery_days": 2,
        "historical_customer_rating": 4.0,
        "previous_orders": 5,
        "previous_returns": 0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Unprocessable Entity
def test_version_endpoint():
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json()["version"] == "2.0.0"
    assert response.json()["new_feature"] is True