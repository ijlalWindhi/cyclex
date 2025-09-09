from fastapi import FastAPI
from app.core.config import get_settings
from app.db.session import init_db
from app.api.routes import auth, user, upload
import logging

settings = get_settings()

app = FastAPI(title="CycleX Gen-AI SGN", version="0.1.0")

@app.on_event("startup")
def on_startup():
    try:
        init_db()
    except Exception as e:
        logging.exception("init_db failed; API will still start. Please fix DB connectivity.")

app.include_router(upload.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1")
app.include_router(user.router, prefix="/api/v1")

@app.get("/api/v1/healthz")
def health():
    return {"status": "ok", "env": settings.app_env}
