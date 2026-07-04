"""
MorphoMark prediction pipeline wrapper.

Loads the trained MVLM model + config ONCE (global singleton) and exposes a
thread-safe `predict()` that returns the 23 craniofacial landmarks for a .ply
mesh, in the mesh's own coordinate space.

The underlying pipeline (predict_custom.CustomDeepMVLM, parse_config,
utils3d, ...) lives at the repository root, so we make sure the repo root is on
sys.path and is the working directory (the config uses relative paths such as
"saved/").
"""

import os
import sys
import argparse
import threading

# ---------------------------------------------------------------------------
# Repo layout: <repo_root>/app/backend/pipeline.py  -> repo root is 3 levels up.
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
# The pipeline expects to be run from the repo root (config references "saved/"
# and the checkpoint pickles a ConfigParser that resolves relative paths).
os.chdir(REPO_ROOT)

CONFIG_PATH = os.environ.get("MORPHOMARK_CONFIG", os.path.join(REPO_ROOT, "Custom-Landmarks_C.json"))
MODEL_PATH = os.environ.get("MORPHOMARK_MODEL", os.path.join(REPO_ROOT, "model_best.pth"))

# Output indices 0..22 -> anatomical names for THIS checkpoint (ConfigC).
#
# IMPORTANT: this order was NOT taken from the original task prompt (whose order
# turned out to be for a different model and is wrong here). It was derived
# EMPIRICALLY and verified against the project's own ground-truth files:
# we predicted on 4 scans in data/raw/, optimally matched (Hungarian) each
# predicted point to its nearest ground-truth landmark, and confirmed the same
# index->label mapping on every scan (21/23 indices were 100% consistent).
# Naming matches the project's GT files / compare_landmarks.py (Col, End_R/L).
#   - "Col"          == prompt's "C"     (Columella)
#   - "End_R/End_L"  == prompt's "En_*"  (Endocanthion / inner eye corner)
# Note: indices 2 (Pg) and 3 (Gn) are adjacent chin points only a few mm apart;
# the model's own error is comparable, so the Pg/Gn ordering is the majority
# result across scans (3/4) rather than a hard certainty.
LANDMARK_NAMES = [
    "Tr", "G", "Pg", "Gn", "Me", "Ex_R", "End_R", "End_L", "Ex_L", "Al_R",
    "Al_L", "Ch_R", "N", "Ch_L", "Go_R", "Go_L", "Prn", "Col", "Sn", "Phi",
    "Ls", "Stm", "Li",
]

# Prediction runs VTK off-screen rendering + a torch model; neither is safe to
# run concurrently from multiple threads, so we serialise predictions.
_lock = threading.Lock()
_model = None
_device = "cpu"


def _build_config(config_path):
    """Construct a ConfigParser without going through the real CLI.

    ConfigParser internally calls `args.parse_args()` (reading sys.argv), so we
    temporarily swap sys.argv to point at our config file.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default=None, type=str)
    parser.add_argument("-d", "--device", default=None, type=str)

    old_argv = sys.argv
    sys.argv = ["morphomark", "-c", config_path]
    try:
        from parse_config import ConfigParser
        return ConfigParser(parser)
    finally:
        sys.argv = old_argv


def load_model():
    """Load config + checkpoint once. Safe to call multiple times (idempotent)."""
    global _model, _device
    if _model is not None:
        return _model
    from predict_custom import CustomDeepMVLM
    cfg = _build_config(CONFIG_PATH)
    model = CustomDeepMVLM(cfg, MODEL_PATH)
    _model = model
    _device = str(model.device)
    return _model


def is_loaded():
    return _model is not None


def get_device():
    return _device


def predict(ply_path):
    """Predict 23 landmarks for the given .ply file.

    Returns a list of dicts: {"index", "name", "x", "y", "z"} in mesh coords.
    """
    import numpy as np

    if _model is None:
        raise RuntimeError("Model henüz yüklenmedi.")

    with _lock:
        landmarks = _model.predict_one_file(ply_path)

    arr = np.asarray(landmarks, dtype=float)
    if arr.shape != (len(LANDMARK_NAMES), 3):
        raise RuntimeError(
            f"Beklenmeyen landmark çıktısı şekli: {arr.shape} "
            f"(beklenen {(len(LANDMARK_NAMES), 3)})"
        )

    result = []
    for i, name in enumerate(LANDMARK_NAMES):
        x, y, z = arr[i]
        result.append({"index": i, "name": name, "x": float(x), "y": float(y), "z": float(z)})
    return result
