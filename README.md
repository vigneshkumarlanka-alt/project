# FireSight AI

FireSight AI is a comprehensive dashboard for predicting fire spread and managing fire response, featuring NASA FIRMS integration and ML-powered spread prediction.

This project is divided into two main parts:
- **Backend:** A FastAPI server handling ML models, data fetching, and API endpoints.
- **Frontend:** A React + Vite dashboard for visualizing the fire data.

## Getting Started

Follow these steps to run the complete application locally.

### 1. Backend Setup

Open a terminal and navigate to the `backend` directory:
```bash
cd backend
```

**Create and activate a Python virtual environment:**
- **Mac/Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
- **Windows:**
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Configuration (.env):**
Copy the example configuration file:
```bash
cp .env.example .env
```
*(On Windows: `copy .env.example .env`)*

By default, `.env.example` sets `USE_MOCK_DATA=true`, which means you can run the app immediately with sample data without needing any API keys. 
If you want to use live NASA FIRMS data, edit `.env` and set `USE_MOCK_DATA=false` and provide your `FIRMS_MAP_KEY` (Register for free at https://firms.modaps.eosdis.nasa.gov/api/map_key/).

**Start the Backend Server:**
```bash
uvicorn app.main:app --reload --port 8000
```
Keep this terminal open and running.

### 2. Frontend Setup

Open a **new** terminal and navigate to the `frontend` directory:
```bash
cd frontend
```

**Install dependencies:**
```bash
npm install
```

**Start the Frontend Development Server:**
```bash
npm run dev
```
Keep this terminal open and running.

### 3. Open the Application

Now that both servers are running, you can access the application in your web browser:

- **Frontend Dashboard:** [http://localhost:5173/](http://localhost:5173/)
- **Backend API Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Backend Base URL:** [http://localhost:8000/](http://localhost:8000/)

## Testing the API

You can quickly test if the backend is running by visiting:
[http://localhost:8000/api/health](http://localhost:8000/api/health)

Enjoy testing FireSight AI!
