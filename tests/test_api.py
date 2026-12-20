from fastapi.testclient import TestClient
from api.main import app, invoice_lookup

client = TestClient(app)
SAMPLE_INVOICE_ID = str(invoice_lookup.index[0])


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True


def test_get_invoice_valid():
    resp = client.get(f"/invoice/{SAMPLE_INVOICE_ID}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["invoice_id"] == SAMPLE_INVOICE_ID
    assert 0.0 <= data["late_probability"] <= 1.0
    assert data["risk_category"] in {"LOW", "MEDIUM", "HIGH"}


def test_get_invoice_not_found():
    resp = client.get("/invoice/NON-EXISTENT-999999")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_customers_risk_filter():
    resp = client.get("/customers/risk?tier=HIGH&limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["customers"]) <= 5
    for c in data["customers"]:
        assert c["customer_risk_tier"] == "HIGH"


def test_customers_risk_invalid_tier():
    resp = client.get("/customers/risk?tier=INVALID")
    assert resp.status_code == 422


def test_cashflow_forecast():
    resp = client.get("/cashflow?horizon=30")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["horizons"]) == 1
    assert data["horizons"][0]["horizon_days"] == 30


def test_explain_invoice():
    resp = client.get(f"/explain/{SAMPLE_INVOICE_ID}?top_k=4")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["top_reasons"]) == 4
    assert len(data["top_features"]) == 4