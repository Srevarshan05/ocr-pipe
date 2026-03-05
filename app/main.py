# =============================================================================
# app/main.py
#
# FastAPI application entry point.
# docker-compose starts this with:
#   uvicorn app.main:app --host 0.0.0.0 --port 8000
#
# Current routes (minimal working set):
#   GET  /health                    → container health check
#   GET  /                          → service info
#   POST /upload-document           → stub (will be implemented next step)
#   POST /start-batch-processing    → enqueues one Celery task per user
#   GET  /results/{user_id}         → retrieves task result from Redis
# =============================================================================

import os
import json
from datetime import datetime, timezone
from pathlib import Path

import redis as redis_client
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.celery_app import celery_app
from app.tasks.ocr_task import process_user_documents


# =============================================================================
# App instance
# =============================================================================

app = FastAPI(
    title="Student Document Vault — OCR Backend",
    description=(
        "GPU-accelerated OCR pipeline for student document processing. "
        "Processes Aadhaar, marksheets, certificates and extracts structured fields."
    ),
    version="1.0.0",
    docs_url="/docs",       # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc at http://localhost:8000/redoc
)


# =============================================================================
# Redis client
# Used directly by the API to check task results without going through Celery.
# =============================================================================

def get_redis():
    """Return a Redis client connected to the broker."""
    return redis_client.from_url(settings.REDIS_URL, decode_responses=True)


# =============================================================================
# Startup / shutdown events
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """
    Runs once when the FastAPI container starts.
    Verifies Redis is reachable and data directories exist.
    """
    # Ensure all data directories exist inside the container
    for directory in [
        settings.UPLOAD_DIR,
        settings.RESULTS_DIR,
        settings.TEMP_DIR,
        settings.MODEL_CACHE_DIR,
        "/data/logs",
    ]:
        Path(directory).mkdir(parents=True, exist_ok=True)

    # Ping Redis — fail fast if broker is unreachable
    try:
        r = get_redis()
        r.ping()
    except Exception as exc:
        # Log the error but don't crash — Docker healthcheck will catch it
        print(f"[STARTUP WARNING] Redis not reachable: {exc}")


# =============================================================================
# Routes
# =============================================================================

# -----------------------------------------------------------------------------
# GET /
# -----------------------------------------------------------------------------
@app.get("/", tags=["Info"])
def root():
    """Service information endpoint."""
    return {
        "service": "Student Document Vault — OCR Backend",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


# -----------------------------------------------------------------------------
# GET /health
# Used by docker-compose healthcheck:
#   test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
#
# Returns 200 when:
#   - FastAPI is up
#   - Redis is reachable
# Returns 503 when Redis is down (containers will show unhealthy)
# -----------------------------------------------------------------------------
@app.get("/health", tags=["Health"])
def health_check():
    """
    Health check endpoint.
    Verifies FastAPI is running and Redis broker is reachable.
    """
    redis_status = "unreachable"
    redis_ok = False

    try:
        r = get_redis()
        r.ping()
        redis_status = "ok"
        redis_ok = True
    except Exception as exc:
        redis_status = f"error: {exc}"

    # Check if GPU is available (PaddlePaddle)
    gpu_available = False
    gpu_info = "not checked"
    try:
        import paddle
        gpu_available = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        if gpu_available:
            gpu_info = paddle.device.cuda.get_device_name(0)
        else:
            gpu_info = "no GPU detected"
    except ImportError:
        gpu_info = "paddle not imported yet (worker only)"
    except Exception as exc:
        gpu_info = f"error: {exc}"

    status_code = 200 if redis_ok else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ok" if redis_ok else "degraded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "services": {
                "api": "ok",
                "redis": redis_status,
            },
            "gpu": {
                "available": gpu_available,
                "info": gpu_info,
            },
            "environment": settings.APP_ENV,
        }
    )


# -----------------------------------------------------------------------------
# POST /upload-document
# Accepts a file upload and saves it to /data/uploads/{user_id}/
#
# CURRENT STATE: Fully working file save logic.
# The file is stored using the provided doc_type as the filename stem,
# preserving the original extension.
# -----------------------------------------------------------------------------
@app.post("/upload-document", tags=["Documents"])
async def upload_document(
    user_id: str = Form(..., description="Student user ID"),
    doc_type: str = Form(..., description=(
        "Document type: aadhaar | pan | tenth_marksheet | hsc_marksheet | "
        "transfer_cert | community_cert | abc_id | srmjee"
    )),
    file: UploadFile = File(..., description="PDF, JPG, or PNG file"),
):
    """
    Upload a document for a student.

    Saves the file to /data/uploads/{user_id}/{doc_type}.{ext}
    so the OCR worker can find it during batch processing.
    """

    # Validate file extension
    original_name = file.filename or ""
    ext = Path(original_name).suffix.lower().lstrip(".")
    if ext not in settings.allowed_extensions_list:
        raise HTTPException(
            status_code=400,
            detail=f"File type '.{ext}' not allowed. Accepted: {settings.ALLOWED_EXTENSIONS}",
        )

    # Validate doc_type
    valid_doc_types = {
        "aadhaar", "pan", "tenth_marksheet", "hsc_marksheet",
        "transfer_cert", "community_cert", "abc_id", "srmjee",
    }
    if doc_type not in valid_doc_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid doc_type '{doc_type}'. Valid types: {sorted(valid_doc_types)}",
        )

    # Create user upload directory
    user_dir = Path(settings.UPLOAD_DIR) / user_id
    user_dir.mkdir(parents=True, exist_ok=True)

    # Save file as {doc_type}.{ext} — e.g. aadhaar.pdf, tenth_marksheet.jpg
    dest_path = user_dir / f"{doc_type}.{ext}"
    content = await file.read()

    # Enforce max upload size
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB}MB",
        )

    with open(dest_path, "wb") as f:
        f.write(content)

    return {
        "status": "uploaded",
        "user_id": user_id,
        "doc_type": doc_type,
        "saved_as": str(dest_path),
        "size_bytes": len(content),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }


# -----------------------------------------------------------------------------
# POST /start-batch-processing
# Enqueues one Celery task per user that has uploaded documents.
# Discovers users by listing subdirectories under UPLOAD_DIR.
#
# Call this once in the evening to trigger the full batch OCR run.
# -----------------------------------------------------------------------------
@app.post("/start-batch-processing", tags=["Batch"])
def start_batch_processing():
    """
    Trigger evening batch OCR processing.

    Scans /data/uploads/ for user directories.
    Enqueues one `process_user_documents` Celery task per user.
    Tasks are processed strictly one at a time (concurrency=1 worker).
    """

    upload_root = Path(settings.UPLOAD_DIR)

    if not upload_root.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Upload directory not found: {settings.UPLOAD_DIR}",
        )

    # Each subdirectory name = one user_id
    user_dirs = [d for d in upload_root.iterdir() if d.is_dir()]

    if not user_dirs:
        return {
            "status": "no_users_found",
            "message": "No user upload directories found. Nothing to process.",
            "queued": 0,
        }

    queued_tasks = []
    for user_dir in sorted(user_dirs):   # sorted for deterministic queue order
        user_id = user_dir.name

        # Enqueue the Celery task — returns an AsyncResult immediately
        task = process_user_documents.apply_async(
            args=[user_id],
            queue=settings.CELERY_QUEUE_NAME,
        )

        queued_tasks.append({
            "user_id": user_id,
            "task_id": task.id,
            "queued_at": datetime.now(timezone.utc).isoformat(),
        })

    return {
        "status": "batch_started",
        "total_users_queued": len(queued_tasks),
        "tasks": queued_tasks,
        "note": (
            "Tasks are queued and will be processed one user at a time. "
            f"Monitor progress at http://localhost:5555 (Flower UI)"
        ),
    }


# -----------------------------------------------------------------------------
# GET /results/{user_id}
# Retrieves the OCR result for a user from the Celery result backend (Redis).
# -----------------------------------------------------------------------------
@app.get("/results/{user_id}", tags=["Results"])
def get_results(user_id: str):
    """
    Retrieve OCR extraction results for a student.

    Results are stored in Redis after the Celery task completes.
    Also checks /data/results/{user_id}/result.json as a fallback.

    Returns:
        - status: pending | completed | failed | not_found
        - Full structured OCR result JSON if completed
    """

    # First check the file system results directory (written by worker)
    result_file = Path(settings.RESULTS_DIR) / user_id / "result.json"
    if result_file.exists():
        with open(result_file) as f:
            return JSONResponse(content=json.load(f))

    # Fall back to Celery's Redis result backend
    # Try to find the most recent task result for this user_id
    # (We'd normally store task_id → user_id mapping in DB, but for now
    #  we scan Redis keys with the user_id pattern)
    try:
        r = get_redis()
        # Celery stores results under keys like: celery-task-meta-{task_id}
        # We can also check if there's a direct user_id key we set
        # For now return a pending response
        return JSONResponse(
            status_code=202,
            content={
                "status": "pending_or_not_found",
                "user_id": user_id,
                "message": (
                    "No result found yet. Either the task has not been queued, "
                    "is still processing, or the user_id is incorrect. "
                    "Check Flower UI for task status."
                ),
                "flower_url": "http://localhost:5555",
            }
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Result backend unavailable: {exc}",
        )
