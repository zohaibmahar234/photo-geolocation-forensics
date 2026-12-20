"""
Turn (lat, lon) coordinates into geographic cells via k-means on the globe,
and turn predicted cell probabilities back into a single (lat, lon) point.

Clustering on raw (lat, lon) degrees is wrong near the poles and across the
180th meridian, because degrees aren't a flat, uniform space. We cluster on
unit-sphere xyz coordinates instead.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans

EARTH_RADIUS_KM = 6371.0


def to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def xyz_to_latlon(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    lat = np.degrees(np.arcsin(xyz[..., 2]))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class GeoCells:
    """k-means cells fit on training coordinates; class labels <-> cell centers."""

    def __init__(self, n_cells: int = 1000, seed: int = 0):
        self.n_cells = n_cells
        self.km = MiniBatchKMeans(n_clusters=n_cells, batch_size=10_000,
                                   random_state=seed, n_init="auto")
        self.cell_lat = None
        self.cell_lon = None

    def fit(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        labels = self.km.fit_predict(to_xyz(lat, lon))
        centers = self.km.cluster_centers_
        self.cell_lat, self.cell_lon = xyz_to_latlon(centers)
        return labels

    def transform(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Assign existing coordinates to their nearest fitted cell (for eval sets)."""
        return self.km.predict(to_xyz(lat, lon))

    def predict_point(self, probs: np.ndarray, k: int = 5, radius_km: float = 500.0):
        """Weighted-average the top-k cells that are close to the single best cell.

        probs: (n_cells,) softmax output for one example.
        """
        top = np.argsort(probs)[::-1][:k]
        d = haversine_km(self.cell_lat[top[0]], self.cell_lon[top[0]],
                          self.cell_lat[top], self.cell_lon[top])
        near = top[d < radius_km]
        xyz = (to_xyz(self.cell_lat[near], self.cell_lon[near]) * probs[near, None]).sum(0)
        lat, lon = xyz_to_latlon(xyz)
        return float(lat), float(lon)


def geoscore(distance_km: np.ndarray) -> float:
    """GeoGuessr-style score: 5000 * exp(-d / 1492.7), averaged over examples."""
    return float(np.mean(5000.0 * np.exp(-distance_km / 1492.7)))
