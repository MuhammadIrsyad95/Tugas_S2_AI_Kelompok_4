"""Tiga algoritma clustering. Label -1 = noise.

Semua fungsi menerima koordinat dalam radian (kolom: lat, lon) dan memakai jarak haversine.
"""
import numpy as np
import pandas as pd
import hdbscan
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

from config import config as cfg


def to_radians(df):
    return np.radians(df[["latitude", "longitude"]].to_numpy(dtype=float))


def to_seconds(df):
    """Waktu kejadian (UTC) dalam detik sejak 1970-01-01."""
    return (df["time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def run_dbscan(coords_rad):
    """DBSCAN: kepadatan berdasarkan jarak spasial saja."""
    model = DBSCAN(eps=cfg.DBSCAN_EPS_KM / cfg.EARTH_RADIUS_KM, min_samples=cfg.DBSCAN_MIN_SAMPLES,
                   metric="haversine", algorithm="ball_tree")
    return model.fit_predict(coords_rad)


def run_hdbscan(coords_rad):
    """HDBSCAN: cluster hierarkis dengan kepadatan bervariasi (tanpa eps)."""
    model = hdbscan.HDBSCAN(min_cluster_size=cfg.HDBSCAN_MIN_CLUSTER_SIZE, min_samples=cfg.HDBSCAN_MIN_SAMPLES,
                            metric="haversine")
    return model.fit_predict(coords_rad)


def run_st_dbscan(coords_rad, times_sec):
    """ST-DBSCAN sederhana: dua titik bertetangga jika jarak spasial <= eps_km
    DAN selisih waktu <= eps_days. Selebihnya sama dengan DBSCAN."""
    n = len(coords_rad)
    tree = BallTree(coords_rad, metric="haversine")
    near = tree.query_radius(coords_rad, r=cfg.ST_EPS_KM / cfg.EARTH_RADIUS_KM)
    max_dt = cfg.ST_EPS_DAYS * 86400
    neighbours = [idx[np.abs(times_sec[idx] - times_sec[i]) <= max_dt] for i, idx in enumerate(near)]

    labels = np.full(n, -1, dtype=int)
    cluster_id = 0
    for i in range(n):
        if labels[i] != -1 or len(neighbours[i]) < cfg.ST_MIN_SAMPLES:
            continue  # sudah masuk cluster, atau bukan core point
        labels[i] = cluster_id
        stack = [i]
        while stack:
            p = stack.pop()
            if len(neighbours[p]) < cfg.ST_MIN_SAMPLES:
                continue  # border point: ikut cluster tetapi tidak memperluas
            for q in neighbours[p]:
                if labels[q] == -1:
                    labels[q] = cluster_id
                    stack.append(q)
        cluster_id += 1
    return labels
