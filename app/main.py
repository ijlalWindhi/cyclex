from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.db.session import init_db
from app.api.routes import auth, user, upload, file_management, report, dashboard
from app.services.storage import test_minio_connection
from app.utils.logger import setup_logging, get_logger

settings = get_settings()
logger = get_logger(__name__)
API_V1_PREFIX = "/api/v1"

setup_logging()
app = FastAPI(title="CycleX Gen-AI SGN", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=settings.cors_methods,
    allow_headers=settings.cors_headers,
)

@app.on_event("startup")
def on_startup():
    try:
        init_db()
        logger.info("Database connected successfully.")
        test_minio_connection()
        logger.info("MinIO connected successfully.")
    except Exception as e:
        logger.exception(f"init_db failed; API will still start. Please fix DB connectivity. Error: {e}")

app.include_router(upload.router, prefix=API_V1_PREFIX)
app.include_router(file_management.router, prefix=API_V1_PREFIX)
app.include_router(report.router, prefix=API_V1_PREFIX)
app.include_router(dashboard.router, prefix=API_V1_PREFIX)
app.include_router(auth.router, prefix=API_V1_PREFIX)
app.include_router(user.router, prefix=API_V1_PREFIX)

@app.get(f"{API_V1_PREFIX}/healthz")
def health():
    return {"status": "ok", "env": settings.app_env}
