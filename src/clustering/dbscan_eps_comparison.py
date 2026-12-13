"""Eksperimen DIAGNOSTIK tambahan: DBSCAN dengan eps 20, 30, 50 km (min_samples tetap 5).

Bukan bagian hasil utama. eps 50 km tetap parameter penelitian; hasil utama tidak diubah.
Jalankan dari root:  python -m src.clustering.dbscan_eps_comparison
Output: results/diagnostics/dbscan_eps_comparison/
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from config import config as cfg
from src.clustering.algorithms import to_radians
from src.utils import load_events

EPS_LIST_KM = [20, 30, 50]
OUT = cfg.ROOT / "results" / "diagnostics" / "dbscan_eps_comparison"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_events(cfg.PROCESSED_CSV)
    coords = to_radians(df)
    g = cfg.GRID_DEG
    cell = (np.floor((df["latitude"] + 90) / g).astype(int).astype(str) + "_" +
            np.floor((df["longitude"] + 180) / g).astype(int).astype(str))
    n_cells = cell.nunique()  # sel grid 0,5° yang berisi minimal satu kejadian

    rows = []
    for eps in EPS_LIST_KM:
        labels = DBSCAN(eps=eps / cfg.EARTH_RADIUS_KM, min_samples=cfg.DBSCAN_MIN_SAMPLES,
                        metric="haversine", algorithm="ball_tree").fit_predict(coords)
        clustered = labels != -1
        sizes = pd.Series(labels[clustered]).value_counts()
        big = df[labels == sizes.index[0]]
        rows.append({
            "eps_km": eps,
            "n_clusters": len(sizes),
            "n_noise": int((~clustered).sum()),
            "noise_pct": round((~clustered).mean() * 100, 2),
            "size_min": int(sizes.min()), "size_median": float(sizes.median()), "size_max": int(sizes.max()),
            "largest_cluster_share_pct": round(sizes.iloc[0] / clustered.sum() * 100, 1),
            "clusters_ge_20_events": int((sizes >= 20).sum()),
            "largest_lon_span_deg": round(big["longitude"].max() - big["longitude"].min(), 2),
            "largest_lat_span_deg": round(big["latitude"].max() - big["latitude"].min(), 2),
            "grid_cells_covered_pct": round(cell[clustered].nunique() / n_cells * 100, 1),
        })
        print(rows[-1])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "dbscan_eps_comparison.csv", index=False)

    # konsistensi: eps 50 km di sini harus sama dengan hasil utama
    main_labels = pd.read_csv(cfg.CLUSTERED_CSV)["cluster_dbscan"]
    r50 = table[table.eps_km == 50].iloc[0]
    print("Konsisten dengan hasil utama:", r50.n_clusters == main_labels[main_labels != -1].nunique()
          and r50.n_noise == (main_labels == -1).sum())

    # satu grafik, 4 panel
    panels = [("n_clusters", "Jumlah cluster"), ("noise_pct", "Noise (%)"),
              ("largest_cluster_share_pct", "Porsi cluster terbesar\n(% dari event ber-cluster)"),
              ("grid_cells_covered_pct", "Sel grid 0,5° tercakup cluster (%)")]
    colors = ["#9ecae1", "#4292c6", "#08306b"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    labels_x = [f"{e} km" + ("\n(utama)" if e == 50 else "") for e in table["eps_km"]]
    for ax, (col, title) in zip(axes, panels):
        bars = ax.bar(labels_x, table[col], color=colors, width=0.6)
        ax.bar_label(bars, fmt="%g", padding=2, fontsize=9)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_ylim(0, table[col].max() * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Diagnostik DBSCAN: pengaruh eps (min_samples = 5, n = %s)" % f"{len(df):,}", weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "dbscan_eps_comparison.png", dpi=300)
    print("Tersimpan di:", OUT)


if __name__ == "__main__":
    main()
