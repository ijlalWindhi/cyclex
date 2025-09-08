from fastapi import FastAPI
from app.core.config import get_settings
from app.db.session import init_db
from app.api.routes.upload import router as upload_router
import logging

settings = get_settings()

app = FastAPI(title="CycleX Gen-AI SGN", version="0.1.0")

@app.on_event("startup")
def on_startup():
    try:
        init_db()
    except Exception as e:
        logging.exception("init_db failed; API will still start. Please fix DB connectivity.")

app.include_router(upload_router)

@app.get("/healthz")
def health():
    return {"status": "ok", "env": settings.app_env}
