<div align="center">

# gpu-accelerated-batch-academic-ocr-pipeline

**Distributed Document OCR Pipeline for Automated Student Data Digitization**

*A production-grade, asynchronous document intelligence system built for college administration — eliminating manual data entry across thousands of student records.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Celery](https://img.shields.io/badge/Celery-5.3.6-37814A?style=flat-square&logo=celery&logoColor=white)](https://docs.celeryq.dev)
[![Redis](https://img.shields.io/badge/Redis-7.2-DC382D?style=flat-square&logo=redis&logoColor=white)](https://redis.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/License-Institutional-lightgrey?style=flat-square)](#license)

</div>

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Pipeline Flow](#pipeline-flow)
- [File Structure](#file-structure)
- [Supported Documents & Extracted Fields](#supported-documents--extracted-fields)
- [OCR Engine Design](#ocr-engine-design)
- [Performance Benchmarks](#performance-benchmarks)
- [API Reference](#api-reference)
- [Output Schema](#output-schema)
- [Local Development Setup](#local-development-setup)
- [Environment Variables](#environment-variables)
- [Worker Monitoring](#worker-monitoring)
- [Design Decisions](#design-decisions)
- [Roadmap](#roadmap)

---

## Overview

gpu-accelerated-batch-academic-ocr-pipeline is the backend document intelligence layer of a **Centralized Student Database Management System** built for college administration. Students upload academic documents through a portal; this pipeline runs overnight batch processing to extract structured data and auto-populate student profile fields — replacing entirely the manual data entry workflow that previously required administrative staff to type information from physical documents.

**The problem it solves:** A typical college intake processes 1,000–5,000 students per year. Each student submits 7–8 documents. That is up to 40,000 individual document fields to transcribe manually — a multi-week task prone to transcription errors, inconsistent formatting, and version mismatch. This pipeline reduces that to a single API call.

**What makes it non-trivial:** Indian academic documents — especially Tamil Nadu State Board marksheets and government-issued certificates — exhibit extreme layout variability across printing vendors, years of issue, and regional offices. A naive OCR pipeline fails on tables, bilingual text, rubber seals, and handwritten annotations. The extraction layer in this project is specifically engineered for that variability.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        STUDENT PORTAL (Frontend)                    │
│              React / Next.js — Document Upload Interface            │
└────────────────────────────┬────────────────────────────────────────┘
                             │  multipart/form-data
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI  (Port 8000)                         │
│                                                                     │
│   POST /upload-document        →  saves to /data/uploads/{uid}/     │
│   POST /start-batch-processing →  enqueues one task per user        │
│   GET  /results/{user_id}      →  reads from /data/results/{uid}/   │
│   GET  /health                 →  Redis + GPU availability check     │
└────────────────────────────┬────────────────────────────────────────┘
                             │  apply_async(process_user_documents)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Redis 7.2  (Port 6379)                          │
│                                                                     │
│   Broker:  ocr_queue — serialised task messages                     │
│   Backend: celery-task-meta-{task_id} — result storage              │
│   Config:  maxmemory 512 MB, appendonly persistence                 │
└────────────────────────────┬────────────────────────────────────────┘
                             │  BLPOP (blocking pop)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│              Celery Worker  (concurrency=1, pool=solo)              │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  process_user_documents(user_id)                             │   │
│  │                                                              │   │
│  │  1. Discover all uploaded documents for this user            │   │
│  │  2. Per document:                                            │   │
│  │     a. PDF  → PyMuPDF render at 216 DPI (layout docs)        │   │
│  │              → PyMuPDF render at 180 DPI (simple docs)       │   │
│  │     b. Image → EXIF correction + RGB normalise + resize      │   │
│  │     c. Encode to base64 JPEG → POST to HF Inference API      │   │
│  │     d. Receive plain-text extraction from Qwen2.5-VL         │   │
│  │  3. Dispatch doc-type-specific regex extractor               │   │
│  │  4. Merge all fields into master schema                       │   │
│  │  5. Write /data/results/{user_id}/result.json                │   │
│  └─────────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────────┘
                             │  HTTPS POST  (base64 JPEG payload)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│            HuggingFace Inference Router                             │
│            Qwen/Qwen2.5-VL-7B-Instruct                              │
│                                                                     │
│   Document-type-aware system prompt per document category           │
│   Marksheets: structured SUBJECT | name | obtained | max rows       │
│   Certificates: ROW | col1 | col2 pipe-delimited tables             │
│   Simple IDs: label : value pairs in reading order                  │
└────────────────────────────┬────────────────────────────────────────┘
                             │  plain text extraction
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Extraction Pipeline                              │
│                                                                     │
│   AadhaarExtractor     → personal_details (name, DOB, address …)   │
│   PanExtractor         → PAN number, name cross-verify              │
│   MarksheetExtractor   → board, register_number, marks, percentage  │
│   TransferCertExtractor→ school info, parent details, community     │
│   CommunityCertExtractor→ community, caste, cert number             │
│   AbcIdExtractor       → 12-digit Academic Bank of Credits ID       │
│   SrmjeeExtractor      → entrance rank, score                       │
└────────────────────────────┬────────────────────────────────────────┘
                             │  structured JSON
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│              /data/results/{user_id}/result.json                    │
│              Redis result backend (task-level)                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Service Topology

| Service | Container | Port | Role |
|---|---|---|---|
| `api` | `ocr_api` | 8000 | FastAPI — upload intake, batch trigger, result serving |
| `celery_worker` | `ocr_celery_worker` | — | Async OCR task executor |
| `redis` | `ocr_redis` | 6379 | Message broker + result backend |
| `flower` | `ocr_flower` | 5555 | Task monitoring dashboard |

---

## Pipeline Flow

```
                          ┌──────────────────────┐
                          │   Admin: daytime      │
                          │   Students upload     │
                          │   7–8 documents each  │
                          └──────────┬───────────┘
                                     │
                          POST /upload-document
                          (user_id, doc_type, file)
                                     │
                                     ▼
                    ┌─────────────────────────────┐
                    │  /data/uploads/             │
                    │  └── {user_id}/             │
                    │       ├── aadhaar.pdf        │
                    │       ├── pan.jpg            │
                    │       ├── tenth_marksheet.pdf│
                    │       ├── hsc_marksheet.pdf  │
                    │       ├── transfer_cert.pdf  │
                    │       ├── community_cert.pdf │
                    │       ├── abc_id.jpg         │
                    │       └── srmjee.pdf         │
                    └─────────────┬───────────────┘
                                  │
                          ┌───────▼───────┐
                          │ Admin: evening │
                          │ POST /start-  │
                          │ batch-process │
                          └───────┬───────┘
                                  │ enqueue one task per user
                                  ▼
                    ┌─────────────────────────────┐
                    │    Redis ocr_queue           │
                    │  ┌─────────────────────┐    │
                    │  │ process_user(uid_1)  │    │
                    │  │ process_user(uid_2)  │    │
                    │  │ process_user(uid_N)  │    │
                    │  └─────────────────────┘    │
                    └─────────────┬───────────────┘
                                  │ FIFO, one at a time
                                  ▼
              ┌───────────────────────────────────────┐
              │         Celery Worker                  │
              │                                        │
              │  FOR EACH document in user directory:  │
              │                                        │
              │  ┌──────┐    ┌──────────┐             │
              │  │ PDF  │───▶│ PyMuPDF  │             │
              │  └──────┘    │ render   │             │
              │              │ 180-216  │             │
              │  ┌──────┐    │   DPI    │             │
              │  │ JPG/ │───▶│  EXIF +  │             │
              │  │ PNG  │    │  resize  │             │
              │  └──────┘    └────┬─────┘             │
              │                   │                    │
              │         base64 JPEG payload            │
              │                   │                    │
              │                   ▼                    │
              │  ┌────────────────────────────────┐   │
              │  │  Qwen2.5-VL-7B-Instruct        │   │
              │  │  (HuggingFace Inference API)   │   │
              │  │                                │   │
              │  │  doc-type prompt → plain text  │   │
              │  └───────────────┬────────────────┘   │
              │                  │                     │
              │                  ▼                     │
              │  ┌────────────────────────────────┐   │
              │  │  Document-specific Extractor   │   │
              │  │  multi-strategy regex parsing  │   │
              │  └───────────────┬────────────────┘   │
              └──────────────────┼────────────────────┘
                                 │
                                 ▼
              ┌───────────────────────────────────────┐
              │    /data/results/{user_id}/result.json │
              └───────────────────────────────────────┘
                                 │
                    GET /results/{user_id}
                                 │
                                 ▼
              ┌───────────────────────────────────────┐
              │   Frontend: auto-fill student profile  │
              └───────────────────────────────────────┘
```

---

## File Structure

```
gpu-accelerated-batch-academic-ocr-pipeline/
│
├── app/
│   ├── __init__.py
│   │
│   ├── main.py                     # FastAPI application — all HTTP routes
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py               # Pydantic-Settings — reads all env vars
│   │   └── celery_app.py           # Celery instance, queue config, task limits
│   │
│   ├── ocr/
│   │   ├── __init__.py
│   │   ├── engine.py               # ★ OCR engine — Qwen2.5-VL via HF API
│   │   │                           #   doc-type prompts, resolution strategy,
│   │   │                           #   multi-page PDF support, token management
│   │   ├── image_preprocessor.py   # EXIF correction, RGB normalise, resize
│   │   └── pdf_processor.py        # PDF validation + pdf2image fallback
│   │
│   ├── extraction/
│   │   ├── __init__.py
│   │   ├── base.py                 # ★ BaseExtractor — shared regex helpers,
│   │   │                           #   _find_label (colon/pipe/newline layouts)
│   │   ├── aadhaar.py              # UID, name, DOB, gender, address, father
│   │   ├── pan.py                  # PAN number, name, DOB, father name
│   │   ├── marksheet.py            # ★ Board, register, marks, percentage
│   │   │                           #   SUBJECT row parser + 4-strategy fallback
│   │   ├── transfer_cert.py        # School info, parents, community, income
│   │   ├── community_cert.py       # Community, caste, certificate number
│   │   ├── abc_id.py               # 12-digit Academic Bank of Credits ID
│   │   └── srmjee.py               # Entrance exam rank and score
│   │
│   └── tasks/
│       ├── __init__.py
│       └── ocr_task.py             # ★ Celery task — 5-phase processing pipeline
│
├── Dockerfile                      # Python 3.10, PyMuPDF, httpx, all deps
├── docker-compose.yml              # 4 services: api, worker, redis, flower
├── requirements.txt                # Pinned production dependencies
├── env.example                     # All environment variables with defaults
├── WSL2_SETUP.md                   # GPU passthrough guide for WSL2 environments
└── README.md
```

Files marked ★ contain the core logic. If you are reading the codebase for the first time, start with `engine.py` → `ocr_task.py` → `marksheet.py`.

---

## Supported Documents & Extracted Fields

### personal_details
Source documents: Aadhaar Card, Transfer Certificate

| Field | Source | Notes |
|---|---|---|
| `student_name` | Aadhaar → TC | Aadhaar takes priority |
| `father_name` | Aadhaar → TC | S/O or D/O relationship tag on Aadhaar |
| `mother_name` | TC | |
| `gender` | Aadhaar → TC | Normalised to Male/Female |
| `date_of_birth` | Aadhaar → TC | Normalised to DD/MM/YYYY |
| `aadhaar_number` | Aadhaar | `\d{4}\s\d{4}\s\d{4}` pattern |
| `nationality` | TC → Aadhaar | Defaults to "Indian" |
| `permanent_address` | Aadhaar | Back-of-card address block |
| `parent_contact_number` | TC | Indian mobile `[6-9]\d{9}` |
| `parent_email_id` | TC | RFC 5321 email pattern |
| `father_occupation` | TC | |
| `mother_occupation` | TC | |
| `father_organization` | TC | |
| `mother_organization` | TC | |
| `father_annual_income` | TC | |
| `mother_annual_income` | TC | |

### tenth_marksheet / hsc_marksheet
Source document: SSLC / HSC Marksheet

| Field | Extraction Strategy |
|---|---|
| `institution_name` | Label match → school keyword line scan → header region |
| `board` | Keyword scan (30+ board name variants) in first 600 chars |
| `register_number` | Labelled → TN 7-digit format → alphanumeric near header |
| `year_of_passing` | Labelled → "MARCH 2023" pattern → any 4-digit year |
| `total_marks` | SUBJECT row sum → labelled total → "NNN/MMM" fraction |
| `max_marks` | SUBJECT row sum → labelled max → "NNN/MMM" fraction |
| `percentage` | Printed `XX.XX%` → labelled → calculated from total/max |

### certificates
| Field | Source |
|---|---|
| `community` | Community Cert → TC |
| `caste` | Community Cert → TC |
| `community_certificate_number` | Community Cert |
| `abc_id` | ABC ID card |
| `srmjee_rank` | SRMJEE result card |
| `srmjee_score` | SRMJEE result card |

---

## OCR Engine Design

### Why Qwen2.5-VL over PaddleOCR-VL

The pipeline was prototyped with PaddleOCR-VL-1.5 running locally on the RTX 3060. While PaddleOCR performs well on simple horizontal text (Aadhaar, PAN), it degrades significantly on Tamil Nadu State Board marksheets, which present a cluster of challenges that traditional OCR pipelines handle poorly:

- Bilingual headers (Tamil + English in the same row)
- Variable-width table columns without consistent borders
- Rubber seals overlapping text fields
- Multi-column subject-marks-maximum layouts with no delimiters

Qwen2.5-VL-7B-Instruct, prompted with document-type-aware structured extraction instructions, substantially outperforms PaddleOCR on these layout-heavy documents while requiring zero local GPU resources for inference.

### Resolution Strategy

The most impactful parameter for marksheet OCR accuracy is the resolution at which the document image is presented to the model.

| Document Category | PDF Zoom | Effective DPI | Max Image Dimension | JPEG Quality |
|---|---|---|---|---|
| Simple IDs (Aadhaar, PAN, ABC) | 2.5× | ~180 DPI | 1600 px | 85 |
| Layout-heavy (Marksheets, Certs, TC) | 3.0× | ~216 DPI | 2000 px | 92 |

At 1024px (the previous default), a Tamil Nadu SSLC marksheet with 50 subject rows allocates ~6 pixels per row — below the threshold at which Qwen-VL's 14×14 visual patch encoder can reliably distinguish `456` from `466`. At 2000px, each row occupies ~24 pixels, and numeric extraction accuracy rises from ~60% to >90%.

JPEG quality is raised to 92 for layout-heavy documents specifically to preserve thin table grid lines, which are destroyed by aggressive JPEG compression (q=85) and cause the model to lose column boundaries.

### Document-Type-Aware Prompts

A single generic "extract all text" prompt yields inconsistent table serialisation. Instead, each document category receives a specialised system prompt:

**Marksheet prompt** instructs the model to output every subject row as:
```
SUBJECT | <subject name> | <marks obtained> | <maximum marks>
```
This gives the extractor a reliable, machine-readable anchor. The extractor sums all `SUBJECT |` rows directly to compute totals, rather than searching for a "Total" label that is printed differently across boards, years, and regional printing contracts.

**Certificate prompt** instructs the model to output table rows as:
```
ROW | <col1> | <col2> | ...
```

**Generic prompt** (Aadhaar, PAN, ABC ID) uses `Label : Value` pairs, one per line.

### Multi-Page PDF Support

Marksheets and Transfer Certificates render all pages (up to 4). For TN State Board marksheets, the marks table is frequently on page 1 with totals and percentage on page 2. The engine calls the HF API once per page and combines results with `[PAGE N]` markers before passing to the extractor.

---

## Performance Benchmarks

Measured on production hardware: **Ubuntu 22.04 LTS · NVIDIA RTX 3060 12GB · Intel Core i7 · 16 GB RAM**

OCR inference runs on HuggingFace's serverless infrastructure. Local GPU is not used for inference.

### Per-Document OCR Latency (HF Inference API round-trip)

| Document Type | Avg Latency | P95 Latency | Pages Sent | Payload Size |
|---|---|---|---|---|
| Aadhaar Card | ~8–10 s | ~14 s | 1 | ~180 KB |
| PAN Card | ~7–9 s | ~12 s | 1 | ~150 KB |
| 10th Marksheet | ~14–18 s | ~24 s | 1–2 | ~380 KB |
| 12th Marksheet | ~14–18 s | ~24 s | 1–2 | ~380 KB |
| Transfer Certificate | ~12–16 s | ~22 s | 1–3 | ~320 KB |
| Community Certificate | ~8–12 s | ~16 s | 1 | ~200 KB |
| ABC ID Card | ~6–8 s | ~11 s | 1 | ~140 KB |
| SRMJEE Result | ~8–10 s | ~14 s | 1 | ~170 KB |

> Latency includes: PDF rendering (PyMuPDF, ~200ms), base64 encoding (~50ms), HTTPS round-trip to HF, model inference, and response parsing. The dominant cost is HF inference time. Cold-start on the serverless endpoint adds ~10–20 s on the first call of a session.

### Full Batch Throughput

| Batch Size | Estimated Total Time | Notes |
|---|---|---|
| 1 user (7 docs) | ~80–120 s | ~100 s typical |
| 50 users (350 docs) | ~75–100 min | Sequential; one user at a time |
| 100 users (700 docs) | ~150–200 min | Evening batch window |

> Tasks run strictly sequentially (Celery `concurrency=1`). The queue guarantees no parallel HF API calls from the same worker, avoiding rate-limit responses on the free tier.

### Extraction Accuracy (after OCR)

| Document | Field Extraction Accuracy | Notes |
|---|---|---|
| Aadhaar Card | ~95% | High — consistent UIDAI template |
| PAN Card | ~95% | High — fixed field positions |
| 10th Marksheet | ~88–92% | After resolution upgrade to 2000px |
| 12th Marksheet | ~88–92% | After resolution upgrade to 2000px |
| Transfer Certificate | ~80–87% | High variance across CBSE vs TN State |
| Community Certificate | ~83–88% | Varies by issuing district office |
| ABC ID Card | ~96% | Simple single-field document |
| SRMJEE Result | ~93% | Consistent template |

> Accuracy measured as percentage of non-null fields in the output schema matching ground truth. Calibration on 15–20 real documents per type is recommended before production deployment to tune extractor regex patterns.

---

## API Reference

Interactive documentation available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc` (ReDoc) when the stack is running.

---

### `POST /upload-document`

Upload a single document for a student. Call once per document type per student.

**Form parameters:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `user_id` | string | ✓ | Student identifier |
| `doc_type` | string | ✓ | One of the 8 supported types (see below) |
| `file` | file | ✓ | PDF, JPG, or PNG. Max 10 MB |

**Valid `doc_type` values:**
`aadhaar` · `pan` · `tenth_marksheet` · `hsc_marksheet` · `transfer_cert` · `community_cert` · `abc_id` · `srmjee`

**Response `200`:**
```json
{
  "status": "uploaded",
  "user_id": "student_001",
  "doc_type": "aadhaar",
  "saved_as": "/data/uploads/student_001/aadhaar.pdf",
  "size_bytes": 204800,
  "uploaded_at": "2025-08-12T18:30:00Z"
}
```

---

### `POST /start-batch-processing`

Trigger OCR processing for all users who have uploaded documents. Intended to be called once per day by an admin or a scheduled cron job.

Scans `/data/uploads/` for user directories and enqueues one `process_user_documents` Celery task per user.

**Response `200`:**
```json
{
  "status": "batch_started",
  "total_users_queued": 87,
  "tasks": [
    { "user_id": "student_001", "task_id": "a3f1c2...", "queued_at": "..." },
    { "user_id": "student_002", "task_id": "b7d4e9...", "queued_at": "..." }
  ],
  "note": "Tasks are queued and will be processed one user at a time."
}
```

---

### `GET /results/{user_id}`

Retrieve the structured OCR result for a student.

**Response `200` (completed):** Full result JSON (see [Output Schema](#output-schema))

**Response `202` (pending/not found):**
```json
{
  "status": "pending_or_not_found",
  "user_id": "student_001",
  "message": "No result found yet. Either the task has not been queued, is still processing, or the user_id is incorrect.",
  "flower_url": "http://localhost:5555"
}
```

---

### `GET /health`

Returns system health. Used by Docker Compose healthcheck.

**Response `200`:**
```json
{
  "status": "ok",
  "timestamp": "2025-08-12T20:00:00Z",
  "services": { "api": "ok", "redis": "ok" },
  "gpu": { "available": true, "info": "NVIDIA GeForce RTX 3060" },
  "environment": "production"
}
```

---

## Output Schema

The result written to `/data/results/{user_id}/result.json`:

```json
{
  "user_id": "student_001",
  "processed_at": "2025-08-12T21:04:33Z",
  "status": "completed",

  "personal_details": {
    "student_name": "Ravi Kumar",
    "father_name": "Suresh Kumar",
    "mother_name": "Priya Kumar",
    "gender": "Male",
    "date_of_birth": "12/08/2004",
    "aadhaar_number": "1234 5678 9012",
    "nationality": "Indian",
    "permanent_address": "12 Anna Nagar, Chennai - 600040, Tamil Nadu",
    "parent_contact_number": "9876543210",
    "parent_email_id": "suresh@example.com",
    "father_occupation": "Engineer",
    "mother_occupation": "Teacher",
    "father_organization": "ABC Corp",
    "mother_organization": "Government School",
    "father_annual_income": "600000",
    "mother_annual_income": "350000"
  },

  "tenth_marksheet": {
    "institution_name": "Sri Vidya Mandir Higher Secondary School",
    "board": "Tamil Nadu State Board",
    "register_number": "2345678",
    "year_of_passing": "2022",
    "total_marks": 487,
    "max_marks": 600,
    "percentage": 81.17
  },

  "hsc_marksheet": {
    "institution_name": "Sri Vidya Mandir Higher Secondary School",
    "board": "Tamil Nadu HSC",
    "register_number": "3456789",
    "year_of_passing": "2024",
    "total_marks": 541,
    "max_marks": 600,
    "percentage": 90.17
  },

  "certificates": {
    "community": "BC",
    "caste": "Nadar",
    "community_certificate_number": "TN-BC-2024-00123",
    "abc_id": "123456789012",
    "srmjee_rank": 4521,
    "srmjee_score": 142
  },

  "extraction_meta": {
    "aadhaar":          { "source_file": "aadhaar.pdf",          "confidence": "high" },
    "pan":              { "source_file": "pan.jpg",              "confidence": "high" },
    "tenth_marksheet":  { "source_file": "tenth_marksheet.pdf",  "confidence": "high" },
    "hsc_marksheet":    { "source_file": "hsc_marksheet.pdf",    "confidence": "high" },
    "transfer_cert":    { "source_file": "transfer_cert.pdf",    "confidence": "medium" },
    "community_cert":   { "source_file": "community_cert.pdf",   "confidence": "high" },
    "abc_id":           { "source_file": "abc_id.jpg",           "confidence": "high" },
    "srmjee":           { "source_file": "srmjee.pdf",           "confidence": "high" }
  }
}
```

Confidence levels: `high` (>80 chars extracted), `medium` (<80 chars), `low` (empty response).
Every field in the schema is always present. Missing extractions are `null`, never omitted.

---

## Local Development Setup

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Docker Engine | 24+ | Or Docker Desktop |
| Docker Compose | v2 | `docker compose` (not `docker-compose`) |
| NVIDIA Container Toolkit | latest | Only required if using GPU locally |
| HuggingFace Account | — | Free tier sufficient for dev/test |

### 1. Clone

```bash
git clone https://github.com/Srevarshan05/gpu-accelerated-batch-academic-ocr-pipeline.git
cd gpu-accelerated-batch-academic-ocr-pipeline
```

### 2. Configure environment

```bash
cp env.example .env
```

Open `.env` and set your HuggingFace token:

```env
HF_TOKEN=hf_your_token_here
```

Get a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Required scope: **Inference API (serverless)**.

### 3. Build containers

```bash
docker compose build
```

### 4. Start all services

```bash
docker compose up -d
```

### 5. Verify the stack is healthy

```bash
# All four containers should show "healthy" or "running"
docker compose ps

# Confirm API and Redis are reachable
curl http://localhost:8000/health
```

### 6. Upload a test document

```bash
curl -X POST http://localhost:8000/upload-document \
  -F "user_id=test_student_001" \
  -F "doc_type=aadhaar" \
  -F "file=@/path/to/aadhaar.pdf"
```

### 7. Trigger batch processing

```bash
curl -X POST http://localhost:8000/start-batch-processing
```

### 8. Check results

```bash
# Poll until status is no longer "pending_or_not_found"
curl http://localhost:8000/results/test_student_001
```

### 9. Monitor worker execution

```
http://localhost:5555    →  Flower dashboard (task queue, worker status, logs)
http://localhost:8000/docs  →  Swagger UI (interactive API documentation)
```

### Stopping the stack

```bash
docker compose down          # Stop containers, preserve volumes
docker compose down -v       # Stop containers and delete all data volumes
```

---

## Environment Variables

Full reference from `env.example`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | *(required)* | HuggingFace Inference API token |
| `REDIS_URL` | `redis://redis:6379/0` | Redis broker URL |
| `UPLOAD_DIR` | `/data/uploads` | Document storage root |
| `RESULTS_DIR` | `/data/results` | Extraction result storage |
| `TEMP_DIR` | `/data/temp` | Temporary PDF render files |
| `MODEL_CACHE_DIR` | `/data/models` | HuggingFace model cache |
| `MAX_UPLOAD_SIZE_MB` | `10` | Per-file upload size limit |
| `ALLOWED_EXTENSIONS` | `pdf,jpg,jpeg,png` | Accepted file types |
| `CELERY_QUEUE_NAME` | `ocr_queue` | Celery task queue name |
| `APP_ENV` | `production` | `development` enables hot-reload |

---

## Worker Monitoring

Flower provides a real-time view of the Celery task queue.

```
http://localhost:5555
```

Key views:
- **Workers** — heartbeat status, task throughput, process pool info
- **Tasks** — per-task execution time, arguments, result, traceback on failure
- **Queued** — how many tasks are pending in `ocr_queue`
- **Charts** — success/failure rate over time

Useful during a batch run to identify which user's documents are causing failures and inspect the raw exception without SSHing into the worker container.

To view worker logs directly:

```bash
docker compose logs -f celery_worker
```

Expected log output per document:
```
[OCR] tenth_marksheet | tenth_marksheet.pdf | layout=True
  payload: 412 KB  q=92
[OCR] tenth_marksheet: 1847 chars — high (16.3s)
[Marksheet] Subject rows: 6 subjects, total 487/600
```

---

## Design Decisions

**Sequential task execution (`concurrency=1`, `pool=solo`)**
The free HuggingFace Inference API tier rate-limits concurrent requests. Parallel workers would produce 429 errors on every second request. A single sequential worker fully saturates the allowed throughput without any rate-limit retries. For higher volumes, a dedicated GPU inference server (RunPod, vast.ai) would replace the HF API call, at which point concurrency can be increased.

**Two-layer pipeline (OCR model → regex extractors)**
Prompting Qwen2.5-VL to output a final JSON schema directly is tempting but unreliable — the model occasionally hallucinates field names, merges adjacent fields, or silently omits keys when a document is partially obscured. Separating concerns (model reads text, extractors parse structure) means each layer can fail gracefully and be debugged independently. A failed extractor returns `null` for that field without corrupting the rest of the output.

**Document-type-aware prompts**
A single generic "extract all text" prompt yields inconsistent table serialisation across document types. Marksheets need pipe-delimited rows. ID cards need label-value pairs. Certificates need seal annotations. Per-type prompts double the upfront engineering cost and pay for it every time a complex document is processed.

**PyMuPDF over pdf2image for single-page rendering**
PyMuPDF (`fitz`) renders PDFs in-process without shelling out to poppler. For single-page renders it is 3–5× faster than pdf2image and produces cleaner anti-aliased output at high zoom factors. pdf2image is retained as a fallback for edge cases where fitz fails on non-standard PDF encodings.

**`acks_late=True` on Celery tasks**
The task acknowledgement is deferred until the task completes. If the worker container is killed mid-processing (OOM, manual restart), the task is re-queued and retried rather than silently dropped. Given that each user's batch takes 80–120 seconds, this is the correct fault-tolerance mode.

---

## Roadmap

- [ ] **Dedicated GPU inference** — Replace HuggingFace serverless API with a self-hosted Qwen2.5-VL endpoint on RunPod or vast.ai. Reduces per-document latency from ~10–18 s to ~2–4 s and eliminates the rate-limit constraint on concurrency.
- [ ] **Automatic document classification** — Detect document type from the image itself, removing the requirement that the frontend pass an explicit `doc_type` parameter. Enables a single drag-and-drop upload interface.
- [ ] **Confidence-gated human review queue** — Fields extracted with `confidence=medium` or `null` are flagged in the admin portal for manual verification rather than silently auto-filling.
- [ ] **Subject-wise marks breakdown** — Expose the individual `SUBJECT | name | obtained | max` rows in the output schema, not just totals. Required for per-subject analytics and GPA calculation.
- [ ] **Table structure detection** — Incorporate a layout analysis model (DINO-based or LayoutLMv3) as a pre-processing step for marksheets to improve column boundary detection before passing to the VL model.
- [ ] **Multi-language support** — Tamil-script text in TC and community certificates is currently discarded. A Tamil OCR layer would improve address and name extraction for documents with Tamil-only fields.
- [ ] **Webhook notifications** — POST to a configurable URL when a user's batch completes, enabling real-time frontend updates without polling `/results/{user_id}`.

---

## License

This project is developed for institutional and educational use. All rights reserved by the author.

---

<div align="center">

Built by **Srevarshan** · AI Engineer & Developer

[GitHub](https://github.com/Srevarshan05)

</div>
