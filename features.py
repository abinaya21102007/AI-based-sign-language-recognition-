"""
features.py
Extracts translation-, scale-, and orientation-invariant geometric features
from 21 3D hand landmarks (x, y, z) following the MediaPipe Hands 21-keypoint topology.
"""

import numpy as np
import pandas as pd

# MediaPipe 21-landmark hand skeleton connections for visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17)              # Palm arch
]

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
FINGER_INDICES = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]


def extract_landmark_features(landmarks: np.ndarray) -> np.ndarray:
    """
    Converts a (21, 3) array of raw (x, y, z) hand coordinates into a rich
    78-dimensional invariant feature vector:
      - 63 wrist-centered, palm-scale normalized (x, y, z) coordinates
      - 5 fingertip-to-wrist normalized Euclidean distances
      - 5 finger flexion angles (cosine similarity between proximal and distal segments)
      - 5 inter-fingertip normalized spread distances (thumb-index, index-middle, etc.)
    """
    pts = np.asarray(landmarks, dtype=np.float64).reshape(21, 3)

    # 1. Translate so wrist (index 0) is at the origin
    wrist = pts[0]
    rel_pts = pts - wrist

    # 2. Scale normalize using wrist-to-middle-MCP (index 9) distance
    palm_size = np.linalg.norm(rel_pts[9])
    if palm_size < 1e-6:
        palm_size = np.max(np.linalg.norm(rel_pts, axis=1)) + 1e-6
    norm_pts = rel_pts / palm_size

    # Flattened normalized coordinates (21 * 3 = 63 features)
    coord_features = norm_pts.flatten()

    # 3. Fingertip-to-wrist distances (5 features)
    tip_indices = [4, 8, 12, 16, 20]
    tip_distances = np.array([np.linalg.norm(norm_pts[idx]) for idx in tip_indices])

    # 4. Finger flexion cosines (5 features)
    flexion_cosines = []
    for chain in FINGER_INDICES:
        v1 = norm_pts[chain[1]] - norm_pts[chain[0]]
        v2 = norm_pts[chain[3]] - norm_pts[chain[2]]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
        flexion_cosines.append(np.dot(v1, v2) / denom)
    flexion_cosines = np.array(flexion_cosines)

    # 5. Pairwise adjacent fingertip spread + thumb-to-pinky span (5 features)
    spread_pairs = [(4, 8), (8, 12), (12, 16), (16, 20), (4, 20)]
    spread_distances = np.array([
        np.linalg.norm(norm_pts[a] - norm_pts[b]) for a, b in spread_pairs
    ])

    return np.concatenate([
        coord_features,
        tip_distances,
        flexion_cosines,
        spread_distances,
    ])


def transform_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Batch-extracts feature vectors from a DataFrame with columns x0..z20."""
    coord_cols = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    raw_coords = df[coord_cols].to_numpy(dtype=np.float64)
    features = [extract_landmark_features(row.reshape(21, 3)) for row in raw_coords]
    return np.vstack(features)
