## Week 7: Explainable AI (SHAP) & FastAPI Service

### Overview
Week 7 adds **SHAP explainability** to the calibrated LightGBM late-payment model and exposes all InvoiceIQ predictions, customer risk scores, 30/60/90-day cash-flow forecasts, and plain-language explanations via a production-ready **FastAPI** service with Pydantic validation and `pytest` coverage.

### Setup & Installation (Windows PowerShell)
```powershell
# Install required packages directly into the project .venv
.\.venv\Scripts\python.exe -m pip install shap fastapi uvicorn pydantic pytest httpx
