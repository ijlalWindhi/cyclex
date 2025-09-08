from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class Settings(BaseSettings):
    app_env: str = Field(default="dev", alias="APP_ENV")
    secret: str = Field(default="dev", alias="APP_SECRET")

    # DB
    pg_user: str = Field(default="appuser", alias="PG_USER")
    pg_password: str = Field(default="apppass", alias="PG_PASSWORD")
    pg_db: str = Field(default="ragdb", alias="PG_DB")
    pg_host: str = Field(default="postgres", alias="PG_HOST")
    pg_port: int = Field(default=5432, alias="PG_PORT")

    # MinIO
    minio_endpoint: str = Field(default="minio:9000", alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="minioadmin", alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="minioadmin", alias="MINIO_SECRET_KEY")
    minio_bucket: str = Field(default="cane-images", alias="MINIO_BUCKET")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")

    # Qdrant
    qdrant_host: str = Field(default="qdrant", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="sgn_docs", alias="QDRANT_COLLECTION")
    qdrant_url: str | None = Field(default=None, alias="QDRANT_URL")
    qdrant_img_collection: str = Field(default="sgn_cane_img", alias="QDRANT_IMG_COLLECTION")

    # RabbitMQ / Celery
    celery_broker: str = Field(default="amqp://guest:guest@rabbitmq:5672//", alias="CELERY_BROKER")
    celery_backend: str = Field(default="db+postgresql+psycopg://appuser:apppass@postgres:5432/ragdb", alias="CELERY_BACKEND")

    # OCR
    ocr_lang: str = Field(default="eng+ind", alias="OCR_LANG")

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def sqlalchemy_database_uri(self) -> str:
        return f"postgresql+psycopg://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"

@lru_cache
def get_settings() -> Settings:
    return Settings()
