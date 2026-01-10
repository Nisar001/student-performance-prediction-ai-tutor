# Student Performance Prediction AI Tutor

A FastAPI-based ML + analytics service that predicts student performance, provides explainable insights, and generates personalized study guidance.

## Prerequisites
- Python 3.11+ (tested on 3.14.2)
- Git
- Optional: Redis (background jobs), PostgreSQL (production). Local dev uses SQLite.

## Setup
```bash
# Clone and enter
git clone https://github.com/Nisar001/student-performance-prediction-ai-tutor.git
cd student-performance-prediction-ai-tutor

# Create venv
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# Install deps
pip install -r requirements.txt
```

## Configure Environment
Create `.env` with the essentials (SQLite by default):
```env
DATABASE_URL=sqlite:///./student_ai_tutor.db
API_HOST=0.0.0.0
API_PORT=8000
API_DEBUG=True
# Optional
GEMINI_API_KEY=your_google_api_key_here
REDIS_URL=redis://localhost:6379/0
```

## Run the API
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- API base: http://localhost:8000/api/v1
- Docs: http://localhost:8000/api/v1/docs (Swagger), http://localhost:8000/api/v1/redoc

## Quick Health Check
```bash
curl http://localhost:8000/api/v1/health
# {"status":"healthy","message":"API is running successfully","version":"1.0.0"}
```

## Core Workflow (Quick Demo)
1) Create a student
```bash
curl -X POST http://localhost:8000/api/v1/students/ \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Test Student",
    "email": "test@example.com",
    "grade_level": 10,
    "attendance_rate": 85.0,
    "study_hours_per_week": 15.0,
    "previous_score": 80.0,
    "class_participation": 75.0,
    "assignment_completion": 90.0,
    "behavioral_score": 85.0,
    "sleep_hours": 8.0,
    "practice_tests_completed": 5
  }'
```
2) Make a prediction
```bash
curl -X POST http://localhost:8000/api/v1/predictions/ \
  -H "Content-Type: application/json" \
  -d '{"student_id":"<UUID_FROM_CREATE>"}'
```

## Testing
```bash
# Run all tests
pytest -v

# Run endpoints tests
pytest tests/test_endpoints.py -v
```
Notes:
- On Windows, connect clients to `localhost` (not `0.0.0.0`).
- If using PostgreSQL in Docker Compose, the app will override `DATABASE_URL` internally; for local dev, keep SQLite in `.env`.

## Common Issues
- Server not reachable: ensure Uvicorn is running; use `localhost:8000` from clients.
- SQLite file lock: stop the server and delete `student_ai_tutor.db`, then restart.
- Gemini warnings: the legacy `google.generativeai` package is deprecated; code gracefully falls back if no API key.

## Project Highlights
- FastAPI + SQLAlchemy + Pydantic (v2)
- ML: scikit-learn models for score and risk; explainability helpers
- EDA routes for quick dataset analysis; report generation
- Background tasks ready via Celery + Redis (optional)

## Advanced (Docker & Celery)
### Docker (single container)
```bash
docker build -t student-ai-tutor:latest .
docker run -d \
  --name student-ai-tutor \
  -p 8000:8000 \
  --env-file .env \
  -v %cd%/data:/app/data \
  -v %cd%/models:/app/models \
  -v %cd%/logs:/app/logs \
  student-ai-tutor:latest
```

### Docker Compose (full stack, if `docker-compose.yml` present)
```bash
docker-compose up -d --build
docker-compose logs -f api
docker-compose down
```

### Celery Worker (background training jobs)
```bash
celery -A app.tasks.training_tasks worker --loglevel=info
```
Start Redis if not running: `redis-server` (or a local service).

## Production Tips
- Set `API_DEBUG=False` and prefer PostgreSQL over SQLite.
- Run behind a reverse proxy (Nginx) with HTTPS.
- Use Gunicorn with multiple workers; enable connection pooling.
- Configure log rotation and central aggregation (e.g., ELK/Splunk).

## License
Proprietary – Educational use only.
