# UPI Shield frontend and API integration

## Run locally

Start the backend from the repository root in one PowerShell window:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload
```

In another PowerShell window:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://127.0.0.1:5173`).
The development server proxies the API paths to `http://127.0.0.1:8000`, so
local development does not require permissive CORS settings. The frontend API
base can be changed with `VITE_API_BASE_URL` in `frontend/.env`; leave it blank
to use the Vite proxy or same-origin API paths.
If you set a different API origin, configure FastAPI CORS for that specific
frontend origin; the default local setup does not require CORS.
Production builds use `frontend/.env.production` to call the deployed Render API;
update that value if the backend URL changes.

To serve the production build through FastAPI, run `npm run build` in
`frontend/`, then start or restart the backend. FastAPI serves
`frontend/dist/index.html` at `/` and its built assets under `/assets`.
The Render deployment builds the frontend and backend into one Docker service,
and its configured API base points back to that same service.

## Frontend-to-backend mapping

| Frontend | Method and path | Request | Backend output used |
| --- | --- | --- | --- |
| API status | `GET /health` | None | `status`, `project` |
| URL analysis | `POST /analyze-url` | JSON `{ "url": "..." }` | Hybrid URL classification and component probabilities in `url_analysis`; `risk_assessment`; CatBoost `shap_explanation`; threat-intelligence status |
| QR analysis | `POST /scan-qr` | Multipart field `file` (PNG/JPG/JPEG) | `qr_type`, `extracted_content`, `prediction`, `risk_assessment`; URL model output for website QR codes; UPI fields and risk explanation for payment QR codes |
| Message analysis | `POST /analyze-message` | JSON `{ "message": "..." }` | `prediction`, scam/ham probabilities, heuristic `risk_level`, and `indicators` |
| Message explanation | `POST /explain-message` | JSON `{ "message": "..." }` | Message prediction plus an on-demand LIME explanation with word contributions for the predicted class |

`POST /analyze-url` returns HTTP 422 with `No URL found.` when the input is not
a web URL. `POST /scan-qr` returns HTTP 422 with `No QR found in the uploaded
image.` when an otherwise valid image contains no readable QR code.

`POST /analyze-message` is a thin API adapter around the existing message
detector; it does not add classification logic. It returns HTTP 503 with a
specific message when the trained model or its Python dependencies are absent.
`POST /explain-message` runs LIME only when requested, so ordinary message
predictions do not incur explanation latency. Production frontend requests use
the Render API base URL. The Vercel frontend is a static SPA and does not bundle
the Python backend or its model dependencies.
Message `risk_level` uses 30% and 70% scam-probability thresholds; it is a
heuristic band, not a calibrated fraud-risk estimate. LIME is a separate
feature-attribution explanation and does not determine the risk band.
The model is not included in this repository; see
[`models/MODEL_DOWNLOAD_INSTRUCTIONS.md`](../models/MODEL_DOWNLOAD_INSTRUCTIONS.md)
to obtain it.

## Data availability and limitations

- The backend has no analytics or persistent scan-history endpoint. Dashboard
  counts and charts, and history rows, are derived only from successful scans
  made in the current page session; refreshing clears them. Session IDs are
  generated locally because the API returns no scan IDs.
- The URL detector returns CatBoost, URLNet, and hybrid probabilities, plus a
  project risk score and risk category. The risk score is not a calibrated
  fraud probability.
- URL CatBoost SHAP contributions and UPI risk-rule SHAP contributions are
  returned when available. Message LIME explanations are optional and describe
  model contributions, not proof that a message is safe or fraudulent. Message
  predictions do not include a risk category or suspicious-phrase indicators.
- Message analysis cannot complete until the multilingual model described
  above is present. The interface reports the backend's 503 response instead
  of showing a placeholder detection.
