from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.config import settings, setup_logging, get_logger
from app.database.connection import init_db, engine
from app.api import api_router
from app.routes.eda_routes import router as eda_router
from app.routes.model_routes import router as model_router
from app.routes.xai_routes import router as xai_router
from app.routes.tutor_reporting_routes import tutor_router, reporting_router
from app.ml.training import model_trainer
from datetime import datetime
import os
from pathlib import Path

# Setup logging
setup_logging(settings.log_level, settings.log_file)
logger = get_logger(__name__)

# Create FastAPI app
def lifespan(app: FastAPI):
    """FastAPI lifespan context for startup/shutdown."""
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        # Startup
        logger.info("=" * 50)
        logger.info("Starting Student AI Tutor Application")
        logger.info(f"Environment: {settings.api_debug and 'Development' or 'Production'}")
        logger.info("=" * 50)

        # Ensure required directories exist
        for path in [settings.ml_model_path, settings.dataset_upload_path, settings.reports_path, os.path.dirname(settings.log_file)]:
            if path:
                Path(path).mkdir(parents=True, exist_ok=True)

        # Initialize database
        try:
            init_db()
            logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")

        # Initialize ML models
        try:
            logger.info("Initializing ML models...")
            model_trainer.load_models()

            # If models don't exist, train them
            if model_trainer.regression_model is None:
                logger.info("Models not found. Training new models...")
                metrics = model_trainer.train()
                logger.info(f"Model training completed. Metrics: {metrics}")
            else:
                logger.info("ML models loaded successfully")

        except Exception as e:
            logger.error(f"ML model initialization failed: {e}")

        logger.info("Application startup completed")

        try:
            yield
        finally:
            # Shutdown
            logger.info("Application shutting down...")
            logger.info("Goodbye!")

    return _lifespan(app)


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="AI-powered student performance prediction and tutoring system",
    openapi_url="/api/v1/openapi.json",
    docs_url="/api/v1/docs",
    redoc_url="/api/v1/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "timestamp": datetime.utcnow().isoformat()
        }
    )


# Register all routes
app.include_router(api_router, prefix="")  # Legacy routes
app.include_router(eda_router)  # EDA & Insights endpoints
app.include_router(model_router)  # ML Model endpoints
app.include_router(xai_router)  # Explainable AI endpoints
app.include_router(tutor_router)  # AI Tutor endpoints
app.include_router(reporting_router)  # Reporting & Analytics endpoints


# Startup/shutdown handled by lifespan


# (Removed duplicate api_router include to avoid double registration)


# Health check root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Student AI Tutor API",
        "version": settings.api_version,
        "docs": "/api/v1/docs",
        "status": "running"
    }


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower()
    )
