"""
MorphoMark — class-identifier v3 Logistic Regression classifier.

Preprocessing flow (mirrors the class-identifier train_pipeline):
  1.  landmarks -> (23, 3) array in LANDMARK_ORDER
  2.  normalize_landmarks : nasion-centred, interocular-distance scaled
  3.  engineer_features(include_flatten=True) -> 640-d feature vector
        = extract_morphological_features (571) + flattened norm. coords (69)
  4.  pipeline.predict / predict_proba  (StandardScaler -> SelectKBest -> LR)

Model artifact:
  classification_models/other_classification_model/
      class_identifier_logistic_regression.joblib  (sklearn Pipeline)
"""

import os
import threading
import warnings

import pipeline  # ensures REPO_ROOT / sys.path are set up
import numpy as np

REPO_ROOT  = pipeline.REPO_ROOT
MODEL_PATH = os.path.join(
    REPO_ROOT,
    "classification_models",
    "other_classification_model",
    "class_identifier_logistic_regression.joblib",
)

CLASS_LABELS = ["Class1", "Class2", "Class3"]

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

_lock   = threading.Lock()
_pipe   = None   # sklearn Pipeline once loaded


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    """Load the class-identifier Pipeline once. Idempotent."""
    global _pipe
    if _pipe is not None:
        return _pipe

    import joblib
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"class-identifier model bulunamadı: {MODEL_PATH}"
        )
    _pipe = joblib.load(MODEL_PATH)
    return _pipe


def is_loaded():
    return _pipe is not None


# ── Preprocessing helpers ─────────────────────────────────────────────────────

def _coords_from_landmarks(landmarks):
    """Convert list-of-dicts landmarks to ordered (23,3) array.

    landmarks: [{"name","x","y","z"}, ...]  from pipeline.predict()
    Returns np.ndarray shape (23, 3).
    """
    import predict_class as pc

    coords = {}
    for lm in landmarks:
        name = pc.standardize_landmark_name(lm["name"])
        coords[name] = np.array([float(lm["x"]), float(lm["y"]), float(lm["z"])])

    return pc.coords_dict_to_array(coords)   # raises KeyError if landmark missing


def normalize_landmarks(lm_arr):
    """Nasion-centred, interocular-distance-scaled normalisation.

    Args:
        lm_arr: (23, 3) float array in LANDMARK_ORDER order.

    Returns:
        (23, 3) normalised array where N is at the origin and the
        exocanthion distance (Ex_L <-> Ex_R) equals 1.0.
    """
    import predict_class as pc

    lm_idx = {name: i for i, name in enumerate(pc.LANDMARK_ORDER)}

    # Centre on Nasion
    nasion   = lm_arr[lm_idx["N"]].copy()
    centered = lm_arr - nasion

    # Scale by interocular (exocanthion) distance
    iod = np.linalg.norm(
        centered[lm_idx["Ex_R"]] - centered[lm_idx["Ex_L"]]
    )
    if iod < 1e-6:
        iod = 1.0

    return centered / iod


def engineer_features(lm_arr_norm, gender_val, include_flatten=True):
    """Extract the 640-d feature vector used by the class-identifier model.

    Args:
        lm_arr_norm : (23, 3) normalised landmark array (output of
                      normalize_landmarks).
        gender_val  : 1.0 (male) or 0.0 (female).
        include_flatten : if True, appends the 23×3=69 flattened normalised
                          coordinates (required to reach 640 features).

    Returns:
        np.ndarray of shape (1, 640).
    """
    import predict_class as pc

    # 571 geometric / ratio features (same function used by fold-2 model)
    geom = pc.extract_morphological_features(lm_arr_norm, gender_val)  # (571,)

    if include_flatten:
        flat = lm_arr_norm.flatten()                                     # (69,)
        feat = np.concatenate([geom, flat])                              # (640,)
    else:
        feat = geom

    return feat[np.newaxis, :]   # (1, N)


# ── Public classify function ──────────────────────────────────────────────────

def classify(landmarks, gender):
    """Predict skeletal class using the class-identifier v3 pipeline.

    Args:
        landmarks : list of {"name","x","y","z"} dicts (23 anatomical points).
        gender    : "M" or "F".

    Returns:
        {
          "predicted_class" : "Class2",
          "predicted_index" : 1,
          "probabilities"   : {"Class1": .., "Class2": .., "Class3": ..},
          "model"           : "class-identifier-v3",
          "classifier"      : "LogisticRegression",
        }
    """
    g = (gender or "").strip().upper()
    if g not in ("M", "F"):
        raise ValueError("gender 'M' veya 'F' olmalı.")

    pipe = load_model()
    gender_val = 1.0 if g == "M" else 0.0

    with _lock:
        lm_arr      = _coords_from_landmarks(landmarks)          # (23, 3)
        lm_norm     = normalize_landmarks(lm_arr)                 # (23, 3)
        features    = engineer_features(lm_norm, gender_val)     # (1, 640)

        pred_index  = int(pipe.predict(features)[0])
        pred_prob   = pipe.predict_proba(features)[0]

    probabilities = {
        label: float(p) for label, p in zip(CLASS_LABELS, pred_prob)
    }
    return {
        "predicted_class" : CLASS_LABELS[pred_index],
        "predicted_index" : pred_index,
        "probabilities"   : probabilities,
        "model"           : "class-identifier-v3",
        "classifier"      : "LogisticRegression",
    }
