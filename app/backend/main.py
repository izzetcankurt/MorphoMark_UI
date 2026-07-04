"""
MorphoMark — FastAPI backend.

Serves the single-page frontend, accepts a .ply upload, runs the landmark
prediction pipeline (model loaded once at startup) in a threadpool and returns
the 23 landmarks as JSON.

Run from this directory:
    cd app/backend && uvicorn main:app --reload --port 8000
Then open http://localhost:8000
"""

import os
import sys
import uuid
import traceback
from contextlib import asynccontextmanager

# macOS (Cocoa/VTK) requires rendering on the main thread, so we cannot offload
# prediction to a worker thread there. Everywhere else (headless Linux, etc.)
# we keep the event loop responsive by using a threadpool. Override with
# MORPHOMARK_THREADPOOL=1/0 if needed.
_env = os.environ.get("MORPHOMARK_THREADPOOL")
if _env is not None:
    _ALLOW_THREADPOOL = _env == "1"
else:
    _ALLOW_THREADPOOL = sys.platform != "darwin"

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

import pipeline        # noqa: E402  (sets up sys.path / cwd on import)
import classifier      # noqa: E402  (skeletal class — Fold 2 Logistic Regression)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
APP_DIR = os.path.join(pipeline.REPO_ROOT, "app")
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
FRONTEND_DIR = os.path.join(APP_DIR, "frontend")
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Lifespan: load the model exactly once, before serving requests.
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[MorphoMark] Model yükleniyor...")
    try:
        await run_in_threadpool(pipeline.load_model)
        print(f"[MorphoMark] Model yüklendi. Cihaz: {pipeline.get_device()}")
    except Exception as exc:  # pragma: no cover - startup failure is fatal
        traceback.print_exc()
        print(f"[MorphoMark] HATA: Model yüklenemedi: {exc}")

    # Skeletal-class classifier (Fold 2 Logistic Regression) — small + fast.
    print("[MorphoMark] Sınıflandırma modeli (Fold 2 LogReg) yükleniyor...")
    try:
        await run_in_threadpool(classifier.load_models)
        print("[MorphoMark] Sınıflandırma modeli yüklendi.")
    except Exception as exc:  # pragma: no cover
        traceback.print_exc()
        print(f"[MorphoMark] HATA: Sınıflandırma modeli yüklenemedi: {exc}")

    yield


app = FastAPI(title="MorphoMark", lifespan=lifespan)

# CORS — open for local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# API routes (registered BEFORE the catch-all static mount)
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health():
    return {
        "status": "ok" if pipeline.is_loaded() else "loading",
        "device": pipeline.get_device(),
        "classifier": "ok" if classifier.is_loaded() else "loading",
    }


# --- Skeletal-class classification (Fold 2 Logistic Regression) -------------
class _Landmark(BaseModel):
    name: str
    x: float
    y: float
    z: float


class ClassifyRequest(BaseModel):
    landmarks: list[_Landmark]
    gender: str  # "M" or "F"


@app.post("/api/classify")
async def classify_endpoint(req: ClassifyRequest):
    gender = (req.gender or "").strip().upper()
    if gender not in ("M", "F"):
        raise HTTPException(status_code=400, detail="Cinsiyet 'M' (Erkek) veya 'F' (Kadın) olmalı.")

    if len(req.landmarks) != 23:
        raise HTTPException(
            status_code=400,
            detail=f"23 landmark bekleniyor, {len(req.landmarks)} geldi.",
        )

    if not classifier.is_loaded():
        raise HTTPException(status_code=503, detail="Sınıflandırma modeli henüz yüklenmedi.")

    landmarks = [lm.model_dump() for lm in req.landmarks]
    try:
        result = await run_in_threadpool(classifier.classify, landmarks, gender)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Eksik landmark: {exc}")
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Sınıflandırma sırasında hata: {exc}")
    return result


@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if not pipeline.is_loaded():
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi, birkaç saniye sonra tekrar deneyin.")

    filename = (file.filename or "").lower()
    if not filename.endswith(".ply"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir .ply dosyası yükleyin.")

    uid = uuid.uuid4().hex
    dest = os.path.join(UPLOAD_DIR, uid + ".ply")

    # Stream the upload to disk in chunks (face scans can be tens of MB).
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dosya kaydedilemedi: {exc}")

    if os.path.getsize(dest) == 0:
        os.remove(dest)
        raise HTTPException(status_code=400, detail="Yüklenen dosya boş.")

    # Run the prediction.
    #
    # NOTE on threading: VTK uses a Cocoa render window on macOS, and Cocoa
    # *requires* its render window to be created on the main thread
    # ("NSWindow should only be instantiated on the main thread"). FastAPI's
    # run_in_threadpool would execute this on a worker thread and crash the
    # process. We therefore run the prediction synchronously on the event-loop
    # (main) thread. It blocks the loop for the duration of one prediction
    # (~7 s on this CPU), which is fine for a local single-user tool; the
    # frontend shows a loading screen meanwhile.
    #
    # On a headless Linux/GPU server (no Cocoa) you can switch this back to
    #     landmarks = await run_in_threadpool(pipeline.predict, dest)
    # to keep the event loop responsive under concurrent use.
    try:
        landmarks = await run_in_threadpool(pipeline.predict, dest) if _ALLOW_THREADPOOL \
            else pipeline.predict(dest)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Tahmin sırasında hata oluştu: {exc}")

    return {
        "mesh_url": f"/uploads/{uid}.ply",
        "landmarks": landmarks,
    }


# ---------------------------------------------------------------------------
# Static mounts — uploads first, then the SPA at root (catch-all, must be last).
# ---------------------------------------------------------------------------
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
