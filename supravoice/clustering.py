"""Reusable speaker embedding clustering algorithms."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("embeddings must be a 2D matrix with a non-empty feature dimension")
    if matrix.shape[0] == 0:
        raise ValueError("embeddings must contain at least one row")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings contain NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("embeddings contain a zero vector")
    return matrix / norms


def cluster_embeddings(embeddings: np.ndarray, threshold: float) -> np.ndarray:
    """Average-linkage clustering using cosine distance and a distance threshold."""
    matrix = _normalize_rows(embeddings)
    if not np.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError("threshold must be in the cosine-distance range [0, 2]")
    if len(matrix) == 1:
        return np.ones(1, dtype=int)

    similarity = np.clip(matrix @ matrix.T, -1.0, 1.0)
    distance = np.clip(1.0 - similarity, 0.0, 2.0)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    return fcluster(
        linkage(squareform(distance, checks=False), method="average"),
        threshold,
        criterion="distance",
    )


def cluster_two_stage(
    embeddings: np.ndarray,
    durations: np.ndarray,
    threshold: float,
    short_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster long turns first, then attach short turns to the nearest centroid.

    Returns integer cluster labels and cosine similarity to each selected cluster
    centroid. A short turn is not allowed to create a cluster by itself.
    """
    matrix = _normalize_rows(embeddings)
    lengths = np.asarray(durations, dtype=np.float64).reshape(-1)
    if len(lengths) != len(matrix):
        raise ValueError("durations length must equal the number of embeddings")
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("durations must be finite and positive")
    if not np.isfinite(short_seconds) or short_seconds < 0:
        raise ValueError("short_seconds must be finite and non-negative")

    if short_seconds == 0 or not np.any(lengths >= short_seconds):
        labels = cluster_embeddings(matrix, threshold)
        centers = {
            cluster_id: matrix[labels == cluster_id].mean(axis=0)
            for cluster_id in sorted(set(labels.tolist()))
        }
        normalized_centers = {
            key: value / np.linalg.norm(value) for key, value in centers.items()
        }
        similarities = np.asarray([
            float(matrix[index] @ normalized_centers[int(label)])
            for index, label in enumerate(labels)
        ])
        return labels, similarities

    long_indices = np.where(lengths >= short_seconds)[0]
    long_labels = cluster_embeddings(matrix[long_indices], threshold)
    labels = np.zeros(len(matrix), dtype=int)
    labels[long_indices] = long_labels
    cluster_ids = sorted(set(long_labels.tolist()))
    centers = np.stack([
        matrix[long_indices][long_labels == cluster_id].mean(axis=0)
        for cluster_id in cluster_ids
    ])
    center_norms = np.linalg.norm(centers, axis=1, keepdims=True)
    if np.any(center_norms <= 1e-12):
        raise ValueError("A cluster centroid collapsed to a zero vector")
    centers = centers / center_norms

    similarities = np.zeros(len(matrix), dtype=np.float64)
    id_to_position = {cluster_id: position for position, cluster_id in enumerate(cluster_ids)}
    for index, embedding in enumerate(matrix):
        scores = centers @ embedding
        if lengths[index] < short_seconds:
            labels[index] = cluster_ids[int(np.argmax(scores))]
        similarities[index] = scores[id_to_position[int(labels[index])]]
    return labels, similarities
