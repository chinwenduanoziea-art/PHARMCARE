# PHARMCARE Backend API

FastAPI microservice for intelligent medication search, generic alternative lookup, NAFDAC Registration Number (NRN) safety verification, survey market insights, and pharmacy offer ranking.

## Setup & Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run locally

```powershell
uvicorn app.main:app --reload --port 8000
```

Available endpoints:

- `GET /health`
- `POST /rank-pharmacies`
- `GET /verify-drug`
- `POST /verify-drug`
- `GET /market-insights`

Drug verification is a check against the bundled point-in-time catalog. It is not a live NAFDAC response and must not be represented as one.
