from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.db.session import init_db
from app.api.routes import auth, user, upload, file_management, report
import logging
from app.services.storage import test_minio_connection, debug_endpoint, test_simple_connection

settings = get_settings()
API_V1_PREFIX = "/api/v1"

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
        logging.info("Database connected successfully.")
        test_minio_connection()
        debug_endpoint()
        test_simple_connection()
    except Exception as e:
        logging.exception("init_db failed; API will still start. Please fix DB connectivity.")

app.include_router(upload.router, prefix=API_V1_PREFIX)
app.include_router(file_management.router, prefix=API_V1_PREFIX)
app.include_router(auth.router, prefix=API_V1_PREFIX)
app.include_router(user.router, prefix=API_V1_PREFIX)
app.include_router(report.router, prefix=API_V1_PREFIX)

@app.get(f"{API_V1_PREFIX}/healthz")
def health():
    return {"status": "ok", "env": settings.app_env}
