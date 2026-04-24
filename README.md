# Real Estate Price Prediction & Analytics Platform

End-to-end machine learning system for real estate valuation with a production-ready Flask API and React dashboard.

## Stack
- Python, Pandas, Scikit-learn for data processing and model training
- Flask API for real-time predictions
- React + Vite frontend for interactive analytics dashboard
- Docker and Render deployment support

## Project Structure

```text
backend/
  app.py                # Flask API
  train_model.py        # Data prep + feature engineering + CV + tuning
  eda.py                # Exploratory data analysis script
  requirements.txt
frontend/
  src/App.jsx           # Dashboard UI and prediction form
  src/api.js            # API client
docker-compose.yml      # Local full-stack orchestration
render.yaml             # Render deployment blueprint
```

## Features
- Data cleaning with missing value handling and duplicate removal
- Feature engineering (`property_age` from `year_built`)
- Model optimization with `GridSearchCV` and 5-fold cross-validation
- Evaluation metrics (`MAE`, `RMSE`, `R2`)
- REST endpoints for predictions and model diagnostics
- Responsive React dashboard for live pricing inference

## Backend Setup

Python `3.11.x` is required for the pinned ML dependencies in this starter (the project includes `backend/runtime.txt` set to `3.11.9`).

```bash
cd backend
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Backend runs on `http://localhost:5000`.

### API Endpoints
- `GET /health`
- `GET /model-metrics`
- `POST /predict`

Sample prediction payload:

```json
{
  "city": "Austin",
  "neighborhood": "Downtown",
  "property_type": "Condo",
  "condition": "Good",
  "sqft": 1200,
  "bedrooms": 2,
  "bathrooms": 2,
  "lot_size": 1800,
  "year_built": 2012,
  "distance_city_center_km": 4.2,
  "nearby_schools_rating": 8.1
}
```

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on `http://localhost:5173`.

Set API base URL in `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:5000
```

## Run Full Stack with Docker

```bash
docker compose up --build
```

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:5000`

## Deployment

### Option A: Render (Backend + Static Frontend)
1. Push this repository to GitHub.
2. Create a new Render Blueprint and point to this repository.
3. Render will detect `render.yaml` and create:
   - `real-estate-api` (Flask web service)
   - `real-estate-dashboard` (static React site)
4. After deploy, update `VITE_API_BASE_URL` in Render static site env vars to your real backend URL.
5. Set `FRONTEND_ORIGIN` in backend service to your frontend URL.

### Option B: Split Deploy (Render + Vercel)
1. Deploy backend folder to Render web service.
2. Deploy frontend folder to Vercel.
3. Set:
   - `VITE_API_BASE_URL=https://<your-render-backend-url>` in Vercel
   - `FRONTEND_ORIGIN=https://<your-vercel-frontend-url>` in Render

## EDA Artifacts

Generate EDA outputs:

```bash
cd backend
python eda.py
```

Files are saved to `backend/reports`.

## Suggested Next Improvements
- Replace generated sample data with real local market data
- Add model versioning and experiment tracking (MLflow)
- Add authentication and rate limiting to API
- Add unit/integration tests for API and training pipeline
