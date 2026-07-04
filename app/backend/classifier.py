"""
MorphoMark — Skeletal class (Class 1 / 2 / 3) classification wrapper.

Loads the **Fold 2 Logistic Regression** model and its 5 preprocessors ONCE
(global singleton) and exposes `classify(landmarks, gender)` which returns the
predicted orthodontic skeletal class and per-class probabilities.

The feature-engineering / preprocessing flow is intentionally NOT re-implemented
here — we import the exact functions from the project's reference script
`predict_class.py` (repo root) so the web app produces *bit-for-bit identical*
results to the CLI:

    predict_class.project_to_mid_sagittal_plane
    predict_class.align_shapes_to_reference
    predict_class.extract_morphological_features
    predict_class.extract_gpa_features
    predict_class.coords_dict_to_array / standardize_landmark_name

Model artifacts live in <repo_root>/classification_models/ :
    fold2_LogisticRegression.joblib            (classifier)
    fold2_gpa_ref_shape.joblib                 (GPA reference shape, 23x3)
    fold2_LogisticRegression_scaler.joblib     (RobustScaler)
    fold2_LogisticRegression_pca.joblib        (coordinate PCA)
    fold2_LogisticRegression_selector.joblib   (SelectKBest)
    fold2_LogisticRegression_poly.joblib       (PolynomialFeatures, clinical)
"""

import os
import threading
import warnings

# pipeline.py has already inserted REPO_ROOT into sys.path and chdir'd there
# when it was imported by main.py, so `import predict_class` and the model dir
# resolve correctly. We re-derive REPO_ROOT defensively in case this module is
# imported standalone.
import pipeline  # noqa: F401  (ensures sys.path / cwd are set up)

REPO_ROOT = pipeline.REPO_ROOT
MODEL_DIR = os.environ.get(
    "MORPHOMARK_CLASSIFIER_DIR", os.path.join(REPO_ROOT, "classification_models")
)

# The Fold 2 Logistic Regression model was selected as the best performer.
FOLD_PREFIX = "fold2"
CLF_NAME = "LogisticRegression"

CLASS_LABELS = ["Class1", "Class2", "Class3"]

# Suppress sklearn's InconsistentVersionWarning noise (models pinned to 1.8.0).
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

_lock = threading.Lock()
_models = None  # dict once loaded


def _path(suffix):
    return os.path.join(MODEL_DIR, f"{FOLD_PREFIX}_{suffix}")


def load_models():
    """Load the classifier + all preprocessors once. Idempotent."""
    global _models
    if _models is not None:
        return _models
    import joblib

    paths = {
        "clf": _path(f"{CLF_NAME}.joblib"),
        "ref_shape": _path("gpa_ref_shape.joblib"),
        "scaler": _path(f"{CLF_NAME}_scaler.joblib"),
        "pca": _path(f"{CLF_NAME}_pca.joblib"),
        "selector": _path(f"{CLF_NAME}_selector.joblib"),
        "poly": _path(f"{CLF_NAME}_poly.joblib"),
    }
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Sınıflandırma modeli dosyaları bulunamadı: " + ", ".join(missing)
        )

    _models = {k: joblib.load(v) for k, v in paths.items()}
    return _models


def is_loaded():
    return _models is not None


def _coords_from_landmarks(landmarks):
    """Build the {name: np.array([x, y, z])} dict that predict_class expects.

    `landmarks` is the list of dicts produced by pipeline.predict():
        {"index", "name", "x", "y", "z"}  in mesh coordinate space (mm).
    Names already use the project's standard spelling (Col, End_R/End_L), but we
    pass them through standardize_landmark_name() anyway for safety.
    """
    import numpy as np
    import predict_class as pc

    coords = {}
    for lm in landmarks:
        name = pc.standardize_landmark_name(lm["name"])
        coords[name] = np.array([float(lm["x"]), float(lm["y"]), float(lm["z"])])
    return coords


def classify(landmarks, gender):
    """Predict skeletal class for a set of 23 landmarks.

    Args:
        landmarks: list of {"name","x","y","z"} dicts (23 anatomical points).
        gender: "M" or "F".

    Returns a dict:
        {
          "predicted_class": "Class2",
          "predicted_index": 1,
          "probabilities": {"Class1": .., "Class2": .., "Class3": ..},
          "fold": "fold2", "classifier": "LogisticRegression"
        }

    The numerical flow mirrors predict_class.main() step for step:
      1. landmarks -> ordered (23,3) array
      2. Mid-Sagittal Plane projection
      3. GPA alignment to fold2_gpa_ref_shape
      4. morphological (clinical) features  +  GPA depth features
      5. PCA on aligned coordinates
      6. concat -> polynomial interactions (first 18 clinical feats) -> scaler
         -> SelectKBest -> LogisticRegression predict / predict_proba
    """
    import numpy as np
    import predict_class as pc

    g = (gender or "").strip().upper()
    if g not in ("M", "F"):
        raise ValueError("gender 'M' veya 'F' olmalı.")

    m = load_models()

    with _lock:
        coords = _coords_from_landmarks(landmarks)
        lm_arr = pc.coords_dict_to_array(coords)  # raises KeyError if a point is missing

        # 1. shape (1, 23, 3)
        shape_3d = lm_arr[np.newaxis, ...]

        # 2. Mid-Sagittal Plane projection
        shape_proj = pc.project_to_mid_sagittal_plane(shape_3d)

        # 3. GPA alignment to the fold2 reference shape
        shape_aligned = pc.align_shapes_to_reference(shape_proj, m["ref_shape"])

        # 4. Feature extraction
        gender_val = 1.0 if g == "M" else 0.0
        morph_feats = pc.extract_morphological_features(shape_proj[0], gender_val)[np.newaxis, ...]
        gpa_feats = pc.extract_gpa_features(shape_aligned)
        depths = gpa_feats[:, :10]
        coords_flat = gpa_feats[:, 10:]

        # 5. PCA on aligned coordinates
        shape_pca = m["pca"].transform(coords_flat)

        # 6. Concatenate -> poly -> scale -> select -> predict
        features = np.hstack([morph_feats, depths, shape_pca])

        clinical_poly = m["poly"].transform(features[:, :18])
        features = np.hstack([clinical_poly, features[:, 18:]])

        features_scaled = m["scaler"].transform(features)
        features_final = m["selector"].transform(features_scaled)

        pred_index = int(m["clf"].predict(features_final)[0])
        pred_prob = m["clf"].predict_proba(features_final)[0]

    probabilities = {
        label: float(p) for label, p in zip(CLASS_LABELS, pred_prob)
    }
    return {
        "predicted_class": CLASS_LABELS[pred_index],
        "predicted_index": pred_index,
        "probabilities": probabilities,
        "fold": FOLD_PREFIX,
        "classifier": CLF_NAME,
    }
