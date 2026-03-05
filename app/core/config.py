# =============================================================================
# app/core/config.py
# All environment variables are read once here via pydantic-settings.
# Every other module imports `settings` from this file — never reads os.environ
# directly. This ensures a single source of truth for configuration.
# =============================================================================

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    APP_ENV: str = Field(default="development")
    SECRET_KEY: str = Field(default="change-me-in-production")

    # -------------------------------------------------------------------------
    # Redis / Celery
    # -------------------------------------------------------------------------
    REDIS_URL: str = Field(default="redis://redis:6379/0")
    CELERY_BROKER_URL: str = Field(default="redis://redis:6379/0")
    CELERY_RESULT_BACKEND: str = Field(default="redis://redis:6379/1")
    CELERY_QUEUE_NAME: str = Field(default="ocr_queue")
    CELERY_WORKER_CONCURRENCY: int = Field(default=1)
    CELERY_TASK_SOFT_TIME_LIMIT: int = Field(default=600)
    CELERY_TASK_TIME_LIMIT: int = Field(default=720)

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------
    DATABASE_URL: str = Field(
        default="postgresql+psycopg2://postgres:password@host.docker.internal:5432/student_vault_db"
    )

    # -------------------------------------------------------------------------
    # File storage paths (inside container — mapped to ocr_data Docker volume)
    # -------------------------------------------------------------------------
    DATA_DIR: str = Field(default="/data")
    UPLOAD_DIR: str = Field(default="/data/uploads")
    RESULTS_DIR: str = Field(default="/data/results")
    TEMP_DIR: str = Field(default="/data/temp")
    MODEL_CACHE_DIR: str = Field(default="/data/models")

    # -------------------------------------------------------------------------
    # Upload constraints
    # -------------------------------------------------------------------------
    MAX_UPLOAD_SIZE_MB: int = Field(default=20)
    ALLOWED_EXTENSIONS: str = Field(default="pdf,jpg,jpeg,png")

    # -------------------------------------------------------------------------
    # OCR model
    # -------------------------------------------------------------------------
    OCR_MODEL_ID: str = Field(default="PaddlePaddle/PaddleOCR-VL-1.5")
    HF_HOME: str = Field(default="/data/models")
    OCR_USE_GPU: int = Field(default=1)
    OCR_GPU_DEVICE: int = Field(default=0)
    OCR_PRECISION: str = Field(default="fp16")
    OCR_MAX_IMAGE_SIZE: int = Field(default=1920)

    # -------------------------------------------------------------------------
    # PDF conversion
    # -------------------------------------------------------------------------
    PDF_DPI: int = Field(default=300)
    PDF_IMAGE_FORMAT: str = Field(default="PNG")

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FILE: str = Field(default="/data/logs/ocr_backend.log")

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    @property
    def allowed_extensions_list(self) -> list[str]:
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",")]

    model_config = {
        # Reads from .env file at project root (mounted into container)
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        # Ignore extra variables that exist in .env but aren't declared above
        "extra": "ignore",
    }


# Single import-ready instance — `from app.core.config import settings`
settings = Settings()
