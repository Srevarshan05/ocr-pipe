# =============================================================================
# app/ocr/engine.py
#
# PaddleOCRVL pipeline — singleton loader.
#
# Design contract:
#   - The pipeline is instantiated ONCE at Celery worker startup via
#     get_ocr_pipeline().
#   - Every subsequent call to get_ocr_pipeline() returns the same cached
#     instance — no re-loading, no re-downloading.
#   - The model is NEVER loaded inside a per-document loop. Loading takes
#     ~30-60s and consumes a fixed ~4GB VRAM block. Loading per-document
#     would exhaust VRAM within the first user's batch.
#   - Thread safety: Python's GIL and Celery's solo pool (single thread,
#     single process) mean no locking is required here.
#
# VRAM budget on RTX 4050 (6GB):
#   PaddleOCRVL fp16 model weights       ≈ 1.8 GB
#   Layout detection model               ≈ 0.3 GB
#   Activation / KV-cache during infer   ≈ 1.5–2.0 GB
#   OS + driver overhead                 ≈ 0.3 GB
#   ─────────────────────────────────────────────────────
#   Total at peak                        ≈ 4.0–4.4 GB  ✓ safe
# =============================================================================

import os
import threading
from typing import Optional

from loguru import logger

from app.core.config import settings

# ---------------------------------------------------------------------------
# Module-level singleton state
# ---------------------------------------------------------------------------
_pipeline = None                        # The PaddleOCRVL instance
_pipeline_lock = threading.Lock()       # Guards initialisation (belt-and-suspenders)
_pipeline_ready = False                 # Set to True after first successful load


def get_ocr_pipeline():
    """
    Return the shared PaddleOCRVL pipeline instance, initialising it on first
    call.

    This function is safe to call from:
      - The Celery task (primary consumer)
      - Health check endpoints (returns None if not yet loaded)

    Returns:
        PaddleOCRVL instance — ready for .predict() calls.

    Raises:
        RuntimeError: if the pipeline fails to initialise (GPU OOM, missing
                      dependencies, etc.).
    """
    global _pipeline, _pipeline_ready

    if _pipeline_ready:
        return _pipeline

    with _pipeline_lock:
        # Double-checked locking — in case two callers race to this point
        if _pipeline_ready:
            return _pipeline

        logger.info("=" * 60)
        logger.info("Initialising PaddleOCRVL pipeline (first call) ...")
        logger.info(f"  Model cache dir : {settings.MODEL_CACHE_DIR}")
        logger.info(f"  GPU device      : gpu:{settings.OCR_GPU_DEVICE}")
        logger.info(f"  Precision       : {settings.OCR_PRECISION}")
        logger.info("=" * 60)

        # Tell HuggingFace / PaddleX where to cache downloaded model weights.
        # This maps to the /data/models Docker volume so weights survive
        # container restarts.
        os.environ["HF_HOME"] = settings.MODEL_CACHE_DIR
        os.environ["PADDLEX_HOME"] = settings.MODEL_CACHE_DIR
        os.environ["HOME"] = settings.MODEL_CACHE_DIR   # PaddleX fallback

        try:
            from paddleocr import PaddleOCRVL  # deferred — only in worker

            _pipeline = PaddleOCRVL(
                # ----------------------------------------------------------------
                # Device — always GPU 0 (RTX 4050 is the only GPU on this machine)
                # "gpu:0" syntax is the documented PaddleOCR device string.
                # ----------------------------------------------------------------
                device=f"gpu:{settings.OCR_GPU_DEVICE}",

                # ----------------------------------------------------------------
                # Precision — fp16 halves VRAM vs fp32 with negligible accuracy
                # loss on document OCR tasks. Critical for 6GB VRAM budget.
                # ----------------------------------------------------------------
                precision=settings.OCR_PRECISION,   # "fp16"

                # ----------------------------------------------------------------
                # Pipeline version — "v1.5" selects PaddleOCR-VL-1.5 (latest).
                # This is the default but we pin it explicitly so the code is
                # robust to future defaults changing.
                # ----------------------------------------------------------------
                pipeline_version="v1.5",

                # ----------------------------------------------------------------
                # Layout detection — ENABLED (default True).
                # Layout detection partitions the document into semantic blocks
                # (text, table, formula, image, seal) before VL inference, which
                # dramatically improves structured field extraction accuracy on
                # Indian government documents that mix printed labels and handwriting.
                # ----------------------------------------------------------------
                use_layout_detection=True,

                # ----------------------------------------------------------------
                # Document orientation classification — ENABLED.
                # Students often upload scanned documents that are rotated 90°.
                # This module auto-corrects orientation before OCR runs.
                # ----------------------------------------------------------------
                use_doc_orientation_classify=True,

                # ----------------------------------------------------------------
                # Document unwarping — DISABLED.
                # Unwarping adds ~0.5GB VRAM and ~3s per page for curved/warped
                # document correction. Student uploads are typically flat scans
                # or phone photos without extreme warping. Enable if needed.
                # ----------------------------------------------------------------
                use_doc_unwarping=False,

                # ----------------------------------------------------------------
                # Seal recognition — ENABLED.
                # Community certificates and transfer certificates often carry
                # government seals that contain certificate numbers and authority
                # names — exactly the fields we need.
                # ----------------------------------------------------------------
                use_seal_recognition=True,

                # ----------------------------------------------------------------
                # Chart recognition — DISABLED (no charts in student documents).
                # Disabled to save VRAM and inference time.
                # ----------------------------------------------------------------
                use_chart_recognition=False,

                # ----------------------------------------------------------------
                # Internal async queues — DISABLED for our use case.
                # use_queues=True is optimal for directories with hundreds of
                # files because it overlaps PDF rendering, layout detection, and
                # VLM inference in separate threads.
                # We process documents sequentially per-user at the task level,
                # so the queue overhead is unnecessary and adds complexity.
                # ----------------------------------------------------------------
                use_queues=False,
            )

            _pipeline_ready = True
            logger.success("PaddleOCRVL pipeline ready ✓")
            _log_gpu_memory()
            return _pipeline

        except Exception as exc:
            logger.error(f"Failed to initialise PaddleOCRVL pipeline: {exc}")
            raise RuntimeError(f"OCR engine init failed: {exc}") from exc


def is_pipeline_ready() -> bool:
    """Return True if the pipeline has been successfully initialised."""
    return _pipeline_ready


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_gpu_memory():
    """Log current VRAM usage after model load — useful for tuning."""
    try:
        import paddle
        if paddle.device.cuda.device_count() > 0:
            # paddle.device.cuda.memory_allocated returns bytes
            allocated_mb = paddle.device.cuda.memory_allocated(0) / (1024 ** 2)
            reserved_mb  = paddle.device.cuda.memory_reserved(0)  / (1024 ** 2)
            logger.info(
                f"VRAM after model load — "
                f"allocated: {allocated_mb:.0f} MB | "
                f"reserved: {reserved_mb:.0f} MB"
            )
    except Exception:
        pass  # Non-critical — don't crash worker if this fails
