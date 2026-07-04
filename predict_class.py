#!/usr/bin/env python3
"""
Prediction script for Orthodontic Skeletal Class (Class 1, 2, 3) Classification.
Loads the final trained v4 models (StackingEnsemble, LogisticRegression, etc.)
and predicts the skeletal class of a patient scan based on its 3D landmark file.
"""

import os
import sys
import argparse
import numpy as np
import joblib
from sklearn.preprocessing import PolynomialFeatures

# ── Landmark definitions and ordering ──
LANDMARK_ORDER = [
    "Al_L", "Al_R", "Ch_L", "Ch_R", "Col",
    "End_L", "End_R", "Ex_L", "Ex_R", "G",
    "Gn", "Go_L", "Go_R", "Li", "Ls",
    "Me", "N", "Pg", "Phi", "Prn",
    "Sn", "Stm", "Tr"
]

LABEL_ORDER_IN_FILE = [
    "Tr", "G", "N", "Prn", "Col", "Sn", "Phi", "Ls", "Stm", "Li",
    "Pg", "Gn", "Me", "Ex_R", "End_R", "End_L", "Ex_L", "Al_R", "Al_L", "Ch_R", "Ch_L", "Go_R", "Go_L"
]

def standardize_landmark_name(name):
    mapping = {
        "C": "Col",
        "En_L": "End_L",
        "En_R": "End_R",
    }
    return mapping.get(name, name)

def load_landmarks(file_path):
    coords = {}
    with open(file_path) as f:
        lines = [line.strip() for line in f if line.strip()]
        
    is_csv = ',' in lines[0]
    
    for idx, line in enumerate(lines):
        if is_csv:
            parts = line.split(",")
            label = parts[0].strip()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            if label.startswith("Point #"):
                pt_idx = int(label.replace("Point #", ""))
                label = LABEL_ORDER_IN_FILE[pt_idx]
            elif label.isdigit():
                label = LABEL_ORDER_IN_FILE[idx]
        else:
            parts = line.split()
            if len(parts) == 4:
                label = parts[0].strip()
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                if label.startswith("Point #"):
                    pt_idx = int(label.replace("Point #", ""))
                    label = LABEL_ORDER_IN_FILE[pt_idx]
                elif label.isdigit():
                    label = LABEL_ORDER_IN_FILE[idx]
            else:
                # The landmark localization model outputs landmarks sorted alphabetically by label: Point #0, #1, #10, #11, ...
                point_indices = [0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2, 20, 21, 22, 3, 4, 5, 6, 7, 8, 9]
                pt_idx = point_indices[idx]
                label = LABEL_ORDER_IN_FILE[pt_idx]
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                
        label = standardize_landmark_name(label)
        coords[label] = np.array([x, y, z])
        
    return coords


def coords_dict_to_array(coords_dict):
    arr = []
    for lm in LANDMARK_ORDER:
        if lm not in coords_dict:
            raise KeyError(f"Landmark '{lm}' not found. Available: {sorted(coords_dict.keys())}")
        arr.append(coords_dict[lm])
    return np.array(arr)

# ── Mid-Sagittal Plane Projection ──
def project_to_mid_sagittal_plane(shapes):
    n_samples, n_landmarks, _ = shapes.shape
    lm_to_idx = {name: i for i, name in enumerate(LANDMARK_ORDER)}
    
    bilateral_pairs = [
        ("Ex_L", "Ex_R"),
        ("End_L", "End_R"),
        ("Al_L", "Al_R"),
        ("Ch_L", "Ch_R"),
        ("Go_L", "Go_R")
    ]
    
    projected_shapes = np.zeros_like(shapes)
    
    for i in range(n_samples):
        shape = shapes[i]
        normals = []
        for left_name, right_name in bilateral_pairs:
            left_pt = shape[lm_to_idx[left_name]]
            right_pt = shape[lm_to_idx[right_name]]
            v = right_pt - left_pt
            norm_v = np.linalg.norm(v)
            if norm_v > 1e-5:
                normals.append(v / norm_v)
                
        if len(normals) > 0:
            n = np.mean(normals, axis=0)
            n = n / np.linalg.norm(n)
        else:
            n = np.array([1.0, 0.0, 0.0])
            
        ex_l_pt = shape[lm_to_idx["Ex_L"]]
        ex_r_pt = shape[lm_to_idx["Ex_R"]]
        origin = (ex_l_pt + ex_r_pt) / 2.0
        
        shape_centered = shape - origin
        dot_products = np.dot(shape_centered, n)
        projections = shape_centered - np.outer(dot_products, n)
        projected_shapes[i] = projections + origin
        
    return projected_shapes

# ── Feature Engineering ──
def extract_morphological_features(lm_arr, gender):
    lm_to_idx = {name: i for i, name in enumerate(LANDMARK_ORDER)}

    def get_pt(name):
        return lm_arr[lm_to_idx[name]]

    def calc_angle(p1, p2, p3):
        v1 = p1 - p2
        v2 = p3 - p2
        cos_val = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_val = np.clip(cos_val, -1.0, 1.0)
        return np.arccos(cos_val) * (180.0 / np.pi)

    # 1. Orthodontic Angles
    angles = [
        calc_angle(get_pt("G"), get_pt("Sn"), get_pt("Pg")),
        calc_angle(get_pt("Col"), get_pt("Sn"), get_pt("Ls")),
        calc_angle(get_pt("N"), get_pt("Prn"), get_pt("Sn")),
        calc_angle(get_pt("Ls"), get_pt("Stm"), get_pt("Li")),
        calc_angle(get_pt("N"), get_pt("Sn"), get_pt("Pg")),
    ]

    # Face height
    face_height = np.linalg.norm(get_pt("N") - get_pt("Me"))
    if face_height < 1e-5:
        face_height = 1.0

    # 2. 13 Ratios
    ratios = [
        np.linalg.norm(get_pt("N") - get_pt("Gn")) / face_height,
        np.linalg.norm(get_pt("Sn") - get_pt("Me")) / face_height,
        np.linalg.norm(get_pt("N") - get_pt("Prn")) / face_height,
        np.linalg.norm(get_pt("Al_L") - get_pt("Al_R")) / face_height,
        np.linalg.norm(get_pt("Ch_L") - get_pt("Ch_R")) / face_height,
        np.linalg.norm(get_pt("End_L") - get_pt("Ex_L")) / face_height,
        np.linalg.norm(get_pt("End_R") - get_pt("Ex_R")) / face_height,
        np.linalg.norm(get_pt("N") - get_pt("Stm")) / face_height,
        np.linalg.norm(get_pt("N") - get_pt("Sn")) / face_height,
        np.linalg.norm(get_pt("Sn") - get_pt("Prn")) / face_height,
        np.linalg.norm(get_pt("Go_L") - get_pt("Go_R")) / face_height,
        np.linalg.norm(get_pt("Sn") - get_pt("Stm")) / face_height,
        np.linalg.norm(get_pt("Ls") - get_pt("Stm")) / face_height,
        np.linalg.norm(get_pt("Stm") - get_pt("Li")) / face_height,
    ]

    # 3. Pairwise distances
    pairwise_dists = []
    n_lms = len(LANDMARK_ORDER)
    for i in range(n_lms):
        for j in range(i + 1, n_lms):
            d = np.linalg.norm(lm_arr[i] - lm_arr[j]) / face_height
            pairwise_dists.append(d)

    # 4. Advanced Geometric Features from class-identifier
    
    # Helper for signed point-to-plane distance
    def signed_point_plane_dist(pt, plane_a, plane_b, plane_c):
        normal = np.cross(plane_b - plane_a, plane_c - plane_a)
        norm = np.linalg.norm(normal)
        if norm <= 1e-12:
            return 0.0
        normal = normal / norm
        return float(np.dot(pt - plane_a, normal))

    # A. Depth relative to orbital plane (defined by N, Ex_R, Ex_L)
    orbital_depths = []
    p_n = get_pt("N")
    p_ex_r = get_pt("Ex_R")
    p_ex_l = get_pt("Ex_L")
    depth_targets = ["Prn", "Sn", "Ls", "Li", "Pg", "Gn", "Me"]
    for name in depth_targets:
        pt = get_pt(name)
        d_signed = signed_point_plane_dist(pt, p_n, p_ex_r, p_ex_l)
        d_signed_norm = d_signed / face_height
        orbital_depths.extend([d_signed_norm, abs(d_signed_norm)])

    # B. Bilateral symmetry features (scaled by face_height)
    symmetry_feats = []
    midline_refs = ["N", "Gn", "Me"]
    bilateral_pairs = [
        ("Ex_L", "Ex_R"),
        ("End_L", "End_R"),
        ("Al_L", "Al_R"),
        ("Ch_L", "Ch_R"),
        ("Go_L", "Go_R")
    ]
    for r_name in midline_refs:
        p_ref = get_pt(r_name)
        for l_name, r_pair_name in bilateral_pairs:
            p_left = get_pt(l_name)
            p_right = get_pt(r_pair_name)
            d_left = np.linalg.norm(p_left - p_ref) / face_height
            d_right = np.linalg.norm(p_right - p_ref) / face_height
            diff = abs(d_left - d_right)
            ratio = d_left / (d_right + 1e-8)
            symmetry_feats.extend([d_left, d_right, diff, ratio])

    # C. Midpoint features (scaled by face_height)
    midpoint_feats = []
    central_lms = ["Tr", "G", "N", "Prn", "Sn", "Ls", "Stm", "Li", "Pg", "Gn", "Me"]
    for l_name, r_pair_name in bilateral_pairs:
        p_left = get_pt(l_name)
        p_right = get_pt(r_pair_name)
        midpoint = 0.5 * (p_left + p_right)
        for c_name in central_lms:
            p_c = get_pt(c_name)
            d_mid = np.linalg.norm(midpoint - p_c) / face_height
            midpoint_feats.append(d_mid)
        dev_x = abs(midpoint[0] - p_n[0]) / face_height
        midpoint_feats.append(dev_x)

    # D. Profile chain curvature and slopes (scaled by face_height)
    profile_feats = []
    profile_lms = ["Tr", "G", "N", "Prn", "Col", "Sn", "Ls", "Stm", "Li", "Pg", "Gn", "Me"]
    n_prof = len(profile_lms)
    
    # 3D depth differences (dz) along profile chain
    for i in range(n_prof):
        for j in range(i + 1, n_prof):
            p_i = get_pt(profile_lms[i])
            p_j = get_pt(profile_lms[j])
            dz = (p_i[2] - p_j[2]) / face_height
            profile_feats.extend([dz, abs(dz)])

    # Sagittal slopes in (y, z) for adjacent profile points
    for i in range(n_prof - 1):
        p_i = get_pt(profile_lms[i])
        p_j = get_pt(profile_lms[i+1])
        dy = p_j[1] - p_i[1]
        dz = p_j[2] - p_i[2]
        slope = dz / (dy + 1e-8)
        profile_feats.extend([slope, abs(slope)])

    # Local profile curvature angles
    for i in range(1, n_prof - 1):
        p_prev = get_pt(profile_lms[i-1])
        p_curr = get_pt(profile_lms[i])
        p_next = get_pt(profile_lms[i+1])
        curv = calc_angle(p_prev, p_curr, p_next)
        profile_feats.append(curv)

    features = (
        angles 
        + ratios 
        + pairwise_dists 
        + orbital_depths 
        + symmetry_feats 
        + midpoint_feats 
        + profile_feats 
        + [float(gender)]
    )
    return np.array(features)


def align_shapes_to_reference(shapes, reference_shape):
    n_samples = shapes.shape[0]
    aligned = np.zeros_like(shapes)
    for i in range(n_samples):
        shape = shapes[i]
        centroid = shape.mean(axis=0)
        centered = shape - centroid
        size = np.sqrt((centered**2).sum())
        if size < 1e-5:
            size = 1.0
        scaled = centered / size
        k = np.dot(scaled.T, reference_shape)
        u, s, vt = np.linalg.svd(k)
        r = np.dot(u, vt)
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = np.dot(u, vt)
        aligned[i] = np.dot(scaled, r)
    return aligned

def extract_gpa_features(aligned_shapes):
    n_samples = aligned_shapes.shape[0]
    lm_to_idx = {name: i for i, name in enumerate(LANDMARK_ORDER)}
    
    sn_idx = lm_to_idx["Sn"]
    profile_lms = ["G", "N", "Prn", "Col", "Ls", "Stm", "Li", "Pg", "Gn", "Me"]
    profile_indices = [lm_to_idx[name] for name in profile_lms]
    
    gpa_feats = []
    for i in range(n_samples):
        shape = aligned_shapes[i]
        sn_z = shape[sn_idx, 2]
        rel_depths = [shape[idx, 2] - sn_z for idx in profile_indices]
        coords_flat = shape.flatten()
        gpa_feats.append(rel_depths + coords_flat.tolist())
        
    return np.array(gpa_feats)

def main():
    parser = argparse.ArgumentParser(description="Predict skeletal class for a new scan using v4 models")
    parser.add_argument("-i", "--input", required=True, help="Path to predicted landmarks text file")
    parser.add_argument("-g", "--gender", required=True, choices=["M", "F"], help="Gender of the subject (M or F)")
    parser.add_argument("-c", "--classifier", default="StackingEnsemble", 
                        choices=["LogisticRegression", "LinearSVM", "RbfSVM", "RandomForest", "XGBoost", "MLPClassifier", "CatBoost", "StackingEnsemble"],
                        help="Which classifier to use")
    parser.add_argument("-f", "--fold", default="final", choices=["1", "2", "3", "4", "5", "final"],
                        help="Fold model to use (1-5), or 'final' (trained on all 300 patients)")
    default_model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    parser.add_argument("-m", "--model_dir", default=default_model_dir, help="Directory where models are saved")
    args = parser.parse_args()


    clf_name = args.classifier
    model_dir = args.model_dir
    fold_prefix = f"fold{args.fold}" if args.fold != "final" else "final"

    # Paths to required model files
    clf_path = os.path.join(model_dir, f"{fold_prefix}_{clf_name}.joblib")
    ref_shape_path = os.path.join(model_dir, f"{fold_prefix}_gpa_ref_shape.joblib")
    scaler_path = os.path.join(model_dir, f"{fold_prefix}_{clf_name}_scaler.joblib")
    pca_path = os.path.join(model_dir, f"{fold_prefix}_{clf_name}_pca.joblib")
    selector_path = os.path.join(model_dir, f"{fold_prefix}_{clf_name}_selector.joblib")
    poly_path = os.path.join(model_dir, f"{fold_prefix}_{clf_name}_poly.joblib")

    # Check existence
    for path in [clf_path, ref_shape_path, scaler_path, pca_path]:
        if not os.path.exists(path):
            print(f"Error: Required model file not found: {path}")
            sys.exit(1)

    print(f"Loading {clf_name} model ({fold_prefix}) and preprocessors...")
    clf = joblib.load(clf_path)
    ref_shape = joblib.load(ref_shape_path)
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    
    poly = None
    if os.path.exists(poly_path):
        poly = joblib.load(poly_path)
    
    selector = None
    if os.path.exists(selector_path) and clf_name != "StackingEnsemble":
        selector = joblib.load(selector_path)



    # 1. Load landmarks
    print(f"Loading landmarks from: {args.input}")
    try:
        lm_dict = load_landmarks(args.input)
        lm_arr = coords_dict_to_array(lm_dict)
    except Exception as e:
        print(f"Error loading landmarks: {e}")
        sys.exit(1)

    # Convert to shape (1, 23, 3) for projection and alignment
    shape_3d = lm_arr[np.newaxis, ...]

    # 2. Mid-Sagittal Projection
    shape_proj = project_to_mid_sagittal_plane(shape_3d)

    # 3. GPA Alignment
    shape_aligned = align_shapes_to_reference(shape_proj, ref_shape)

    # 4. Feature Extraction
    gender_val = 1.0 if args.gender == "M" else 0.0
    morph_feats = extract_morphological_features(shape_proj[0], gender_val)[np.newaxis, ...]
    
    gpa_feats = extract_gpa_features(shape_aligned)
    depths = gpa_feats[:, :10]
    coords = gpa_feats[:, 10:]

    # 5. Apply PCA on shape coordinates
    shape_pca = pca.transform(coords)

    # 6. Concatenate all features
    features = np.hstack([morph_feats, depths, shape_pca])

    # 6.5 Apply feature interactions if poly transformer is available
    if poly is not None:
        clinical_poly = poly.transform(features[:, :18])
        features = np.hstack([clinical_poly, features[:, 18:]])

    # 7. Scaling
    features_scaled = scaler.transform(features)


    # 8. Feature selection (if applicable)
    if selector is not None:
        features_final = selector.transform(features_scaled)
    else:
        features_final = features_scaled

    # 9. Predict class and probabilities
    pred_class = clf.predict(features_final)[0]
    pred_prob = clf.predict_proba(features_final)[0]

    classes = ["Class1", "Class2", "Class3"]
    predicted_label = classes[pred_class]

    print("\n" + "="*50)
    print("  🦴 SKELETAL CLASS PREDICTION RESULT")
    print("="*50)
    print(f"  Predicted Class:  {predicted_label}")
    print("  Probabilities:")
    for label, prob in zip(classes, pred_prob):
        print(f"    - {label}: {prob*100:.2f}%")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()