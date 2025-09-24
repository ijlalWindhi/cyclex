from pydantic_settings import BaseSettings
from pydantic import Field, EmailStr
from functools import lru_cache
from sqlalchemy.engine import URL

class Settings(BaseSettings):
    app_env: str = Field(default="prod", alias="APP_ENV")
    secret: str = Field(default="CycleXDev-J3S1c4", alias="APP_SECRET")

    # DB
    pg_user: str = Field(default="postgres", alias="PG_USER")
    pg_password: str = Field(default="jesica2024D3vOps!", alias="PG_PASSWORD")
    pg_db: str = Field(default="cyclexdev", alias="PG_DB")
    pg_host: str = Field(default="103.147.3.195", alias="PG_HOST")
    pg_port: int = Field(default=5432, alias="PG_PORT")

    # MinIO
    minio_endpoint: str = Field(default="minio.jesica.id", alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="minio", alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="MinioJesica0..", alias="MINIO_SECRET_KEY")
    minio_bucket: str = Field(default="sgn", alias="MINIO_BUCKET")
    minio_secure: bool = Field(default=True, alias="MINIO_SECURE")

    # Qdrant
    qdrant_host: str = Field(default="qdrant.jesica.id", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=443, alias="QDRANT_PORT")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="sgn_docs", alias="QDRANT_COLLECTION")
    qdrant_url: str | None = Field(default=None, alias="QDRANT_URL")
    qdrant_https: bool = Field(default=True, alias="QDRANT_HTTPS")
    qdrant_img_collection: str = Field(default="sgn_cane_img", alias="QDRANT_IMG_COLLECTION")

    # RabbitMQ / Celery
    celery_broker: str = Field(default="amqp://jesica:5r4F937eFmhN@103.147.3.195:5672//", alias="CELERY_BROKER")
    celery_backend: str = Field(default="db+postgresql+psycopg://postgres:jesica2024D3vOps!@103.147.3.195:5432/cyclexdev", alias="CELERY_BACKEND")

    # OCR
    ocr_lang: str = Field(default="eng+ind", alias="OCR_LANG")

    # JWT
    jwt_secret: str = Field(default="CycleXDev-J3S1c4", alias="JWT_SECRET")
    jwt_alg: str = Field(default="HS256", alias="JWT_ALG")
    jwt_access_ttl_min: int = Field(default=15, alias="JWT_ACCESS_TTL_MIN")
    jwt_refresh_ttl_days: int = Field(default=7, alias="JWT_REFRESH_TTL_DAYS")

    # OTP
    otp_length: int = Field(default=6, alias="OTP_LENGTH")
    otp_ttl_min: int = Field(default=5, alias="OTP_TTL_MIN")
    otp_resend_cooldown_sec: int = Field(default=60, alias="OTP_RESEND_COOLDOWN_SEC")
    otp_max_attempts: int = Field(default=5, alias="OTP_MAX_ATTEMPTS")

    # Email / SMTP
    smtp_host: str = Field(default="smtp.gmail.com", alias="SMTP_HOST")
    smtp_port: int = Field(default=587, alias="SMTP_PORT")
    smtp_user: str = Field(default="jesica.devops@gmail.com", alias="SMTP_USER")
    smtp_password: str = Field(default="zspzbdcgorvfcvif", alias="SMTP_PASSWORD")
    smtp_tls: bool = Field(default=True, alias="SMTP_TLS")
    mail_from: EmailStr = Field(default="SGN GenAI <no-reply@example.com>", alias="MAIL_FROM")
    app_name: str = Field(default="SGN GenAI", alias="APP_NAME")

    # CORS
    cors_origins: list[str] = Field(default=["http://localhost:3000"], alias="CORS_ORIGINS")
    cors_methods: list[str] = Field(default=["GET","POST","PUT","PATCH","DELETE","OPTIONS"], alias="CORS_METHODS")
    cors_headers: list[str] = Field(default=["Authorization","Content-Type","Accept","X-Requested-With"], alias="CORS_HEADERS")

    # OpenRouter
    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="mistralai/mistral-small-24b-instruct:free", alias="OPENROUTER_MODEL")
    openrouter_vision_model: str = Field(default="meta-llama/llama-3.2-11b-vision-instruct:free", alias="OPENROUTER_VISION_MODEL")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")
    openrouter_site_url: str = Field(default="http://localhost", alias="OPENROUTER_SITE_URL")
    openrouter_app_name: str = Field(default="CycleX Gen-AI SGN", alias="OPENROUTER_APP_NAME")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_text_model: str = Field(default="deepseek-r1:8b", alias="OLLAMA_TEXT_MODEL")
    ollama_vision_model: str = Field(default="qwen2.5vl:latest", alias="OLLAMA_VISION_MODEL")

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def sqlalchemy_database_uri(self) -> str:
        return f"postgresql+psycopg://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"

    @property
    def sqlalchemy_url(self):
        return URL.create(
            "postgresql+psycopg",
            username=self.pg_user,
            password=self.pg_password,
            host=self.pg_host,
            port=self.pg_port,
            database=self.pg_db,
        )

    @property
    def celery_backend_url(self):
        return "db+" + self.sqlalchemy_url.render_as_string(hide_password=False)

@lru_cache
def get_settings() -> Settings:
    return Settings()
