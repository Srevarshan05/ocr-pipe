# =============================================================================
# app/core/celery_app.py
#
# This module creates the Celery application instance.
# docker-compose starts the worker with:
#   celery -A app.core.celery_app worker --pool=solo --concurrency=1
#
# The `-A app.core.celery_app` argument tells Celery to import THIS file and
# look for either:
#   - A variable named `app`  (Celery instance), OR
#   - A variable named `celery` (also accepted)
#
# We use `celery_app` as the variable name and also assign it to `app` at the
# bottom so both `-A app.core.celery_app` and `-A app.core.celery_app:app`
# work correctly.
# =============================================================================

from celery import Celery
from kombu import Queue

from app.core.config import settings


def create_celery() -> Celery:
    """
    Factory function that builds and configures the Celery instance.
    Called once at module import time.
    """

    celery_instance = Celery(
        # The "main" name — used as the default prefix for task names
        # when no explicit name is given to @celery_app.task(name=...)
        main="ocr_backend",
        broker=settings.CELERY_BROKER_URL,
        backend=settings.CELERY_RESULT_BACKEND,
        # Auto-discover tasks from this list of modules.
        # Celery will import app.tasks.ocr_task and register any
        # function decorated with @celery_app.task automatically.
        include=["app.tasks.ocr_task"],
    )

    # -------------------------------------------------------------------------
    # Celery configuration — applied as a dict so it is easy to audit
    # -------------------------------------------------------------------------
    celery_instance.conf.update(

        # --- Serialization ---------------------------------------------------
        # JSON is safe, human-readable, and works across Python versions.
        # Do NOT use pickle — it allows arbitrary code execution.
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],

        # --- Timezone --------------------------------------------------------
        timezone="Asia/Kolkata",
        enable_utc=True,

        # --- Queue routing ---------------------------------------------------
        # All OCR tasks are sent to the dedicated `ocr_queue`.
        # This allows adding other workers/queues in the future (e.g. a
        # separate notification queue) without interference.
        task_default_queue=settings.CELERY_QUEUE_NAME,
        task_queues=(
            Queue(
                settings.CELERY_QUEUE_NAME,
                routing_key=settings.CELERY_QUEUE_NAME,
            ),
        ),

        # --- Worker behavior -------------------------------------------------
        # CRITICAL: concurrency=1 enforced here AND in docker-compose command.
        # RTX 4050 has 6GB VRAM. PaddleOCR-VL-1.5 uses ~4GB.
        # A second concurrent worker would cause an OOM crash.
        worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,  # = 1

        # Solo pool is required for GPU models.
        # The default prefork pool forks the process AFTER model load,
        # which corrupts the CUDA context. Solo pool runs in-process.
        worker_pool="solo",

        # Restart worker after N tasks to prevent memory leaks from
        # accumulating across hundreds of documents in a batch.
        worker_max_tasks_per_child=50,

        # --- Task time limits ------------------------------------------------
        # Soft limit: raises SoftTimeLimitExceeded inside the task so it can
        # clean up (close file handles, release GPU memory) before being killed.
        task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,  # 600s

        # Hard limit: SIGKILL — task is forcibly terminated at this point.
        task_time_limit=settings.CELERY_TASK_TIME_LIMIT,            # 720s

        # --- Result storage --------------------------------------------------
        # Keep results in Redis for 24 hours so GET /results/{user_id}
        # can retrieve them even after the task completes.
        result_expires=86400,  # 24 hours in seconds

        # --- Reliability -----------------------------------------------------
        # Acknowledge the task AFTER it completes, not when it is received.
        # This means if the worker crashes mid-task, the task is re-queued
        # and retried rather than silently lost.
        task_acks_late=True,

        # Reject and re-queue tasks if the worker is killed unexpectedly.
        task_reject_on_worker_lost=True,

        # --- Broker connection -----------------------------------------------
        # Retry connecting to Redis on startup (handles race condition where
        # Redis container starts slightly after the worker container).
        broker_connection_retry_on_startup=True,
    )

    return celery_instance


# Create the single shared instance
celery_app = create_celery()

# Alias so `-A app.core.celery_app` resolves correctly
# (Celery looks for a module-level `app` attribute as fallback)
app = celery_app
