"""
FastAPI Main Application.

Medical Prediction System API with image enhancement and multi-module prediction.
"""

import os
import time
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

from medical_prediction_system.api.routes import enhance, predict
from medical_prediction_system.api.schemas.responses import HealthResponse, ErrorResponse
from medical_prediction_system.common.config import load_config
from medical_prediction_system.common.logging import get_logger


logger = get_logger(__name__)

# Global state
app_state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Medical Prediction System API...")
    app_state["start_time"] = time.time()

    # Load configuration
    try:
        config = load_config("configs/base.yaml")
        app_state["config"] = config
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load config: {e}")
        app_state["config"] = {}

    # Initialize models lazily on first request
    app_state["models_loaded"] = {}

    yield

    # Shutdown
    logger.info("Shutting down Medical Prediction System API...")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""

    app = FastAPI(
        title="Medical Prediction System API",
        description="""
        AI-Powered Multi-Modal Medical Prediction System with Image Enhancement.

        ## Features
        - **Image Enhancement**: Denoising (NLM/DnCNN/U-Net), CLAHE contrast, Unsharp masking
        - **Multi-Module Prediction**: Chest X-ray, Retinopathy, Kidney, ECG
        - **Explainability**: Grad-CAM heatmaps for model decisions
        - **Patient-Level Splits**: No data leakage in evaluation

        ## Pipeline
        `/predict/{module}` runs: Enhance → Predict → Grad-CAM (all in one call)

        ## Modules
        - `chest_xray`: 14 pathologies (multi-label)
        - `retinopathy`: 5 severity levels (multi-class) - *Coming Soon*
        - `kidney`: 5 conditions (multi-class) - *Coming Soon*
        - `ecg`: 5 arrhythmia types (multi-class) - *Coming Soon*
        """,
        version="0.1.0",
        docs_url=None,  # Custom docs
        redoc_url=None,
        lifespan=lifespan,
    )

    # CORS middleware - allow all origins for development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Gzip compression
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # Request timing middleware
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        return response

    # Exception handlers
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error=exc.detail, code=exc.status_code).model_dump(),
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="Internal server error",
                detail=str(exc) if os.getenv("DEBUG") else None,
                code=500,
            ).model_dump(),
        )

    # Include routers
    app.include_router(enhance.router)
    app.include_router(predict.router)

    # Health check
    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Health check",
        description="Check API health and model loading status.",
    )
    async def health_check() -> HealthResponse:
        """Health check endpoint."""
        uptime = time.time() - app_state.get("start_time", time.time())

        return HealthResponse(
            status="healthy",
            version="0.1.0",
            models_loaded=app_state.get("models_loaded", {}),
        )

    # Root endpoint
    @app.get("/", response_class=HTMLResponse)
    async def root():
        """API landing page."""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Medical Prediction System API</title>
            <style>
                body { font-family: system-ui, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
                h1 { color: #2c3e50; }
                .endpoint { background: #f8f9fa; padding: 15px; margin: 10px 0; border-radius: 5px; }
                .method { color: #fff; padding: 3px 8px; border-radius: 3px; font-weight: bold; }
                .get { background: #28a745; }
                .post { background: #007bff; }
                code { background: #f1f1f1; padding: 2px 5px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <h1>🏥 Medical Prediction System API</h1>
            <p>AI-Powered Multi-Modal Medical Prediction with Image Enhancement</p>

            <h2>Endpoints</h2>

            <div class="endpoint">
                <span class="method get">GET</span> <code>/health</code> - Health check
            </div>

            <div class="endpoint">
                <span class="method post">POST</span> <code>/enhance</code> - Enhance medical image
            </div>

            <div class="endpoint">
                <span class="method post">POST</span> <code>/predict/{module}</code> - Predict with enhancement & Grad-CAM
            </div>

            <div class="endpoint">
                <span class="method get">GET</span> <code>/predict/modules</code> - List available modules
            </div>

            <div class="endpoint">
                <span class="method get">GET</span> <code>/docs</code> - API Documentation (Swagger UI)
            </div>

            <h2>Modules</h2>
            <ul>
                <li><strong>chest_xray</strong> - 14 pathologies (multi-label)</li>
                <li><strong>retinopathy</strong> - 5 severity levels (multi-class) *Coming Soon*</li>
                <li><strong>kidney</strong> - 5 conditions (multi-class) *Coming Soon*</li>
                <li><strong>ecg</strong> - 5 arrhythmia types (multi-class) *Coming Soon*</li>
            </ul>

            <h2>Pipeline</h2>
            <p><code>/predict/{module}</code> runs: <strong>Enhance → Predict → Grad-CAM</strong> in one call</p>
            <ol>
                <li>Denoising (NLM/DnCNN/U-Net)</li>
                <li>CLAHE Contrast Enhancement</li>
                <li>Unsharp Masking</li>
                <li>Model Inference</li>
                <li>Grad-CAM Heatmap Generation</li>
            </ol>
        </body>
        </html>
        """

    # Custom Swagger UI
    @app.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="Medical Prediction System API - Swagger UI",
            swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
            swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
        )

    @app.get("/openapi.json", include_in_schema=False)
    async def get_openapi_schema():
        return get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "medical_prediction_system.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )