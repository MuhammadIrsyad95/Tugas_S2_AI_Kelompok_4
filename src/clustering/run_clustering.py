"""Tahap 3: jalankan DBSCAN, ST-DBSCAN, HDBSCAN pada dataset yang sama dan bandingkan hasilnya."""
import pandas as pd

from config import config as cfg
from src.clustering.algorithms import run_dbscan, run_hdbscan, run_st_dbscan, to_radians, to_seconds
from src.utils import load_events

MODELS = {"DBSCAN": "cluster_dbscan", "ST-DBSCAN": "cluster_st_dbscan", "HDBSCAN": "cluster_hdbscan"}


def cluster_details(df, model, col):
    """Satu baris per cluster: ukuran dan karakteristik waktu kejadian."""
    clustered = df[df[col] != -1]
    g = clustered.groupby(col)
    out = pd.DataFrame({
        "n_events": g.size(),
        "start": g["time"].min(),
        "end": g["time"].max(),
        "mean_mag": g["mag"].mean().round(2),
        "max_mag": g["mag"].max(),
    })
    out["duration_days"] = (out["end"] - out["start"]).dt.total_seconds() / 86400
    out.insert(0, "model", model)
    return out.reset_index(names="cluster")


def main():
    df = load_events(cfg.PROCESSED_CSV)
    cfg.RESULTS_CLUSTERING.mkdir(parents=True, exist_ok=True)
    print(f"Data: {len(df):,} kejadian ({df['time'].min().date()} s.d. {df['time'].max().date()})")

    coords = to_radians(df)
    print("DBSCAN ...")
    df["cluster_dbscan"] = run_dbscan(coords)
    print("ST-DBSCAN ...")
    df["cluster_st_dbscan"] = run_st_dbscan(coords, to_seconds(df))
    print("HDBSCAN ...")
    df["cluster_hdbscan"] = run_hdbscan(coords)
    df.to_csv(cfg.CLUSTERED_CSV, index=False)

    comparison, details, time_rows = [], [], []
    for model, col in MODELS.items():
        d = cluster_details(df, model, col)
        details.append(d)
        noise = int((df[col] == -1).sum())
        sizes = d["n_events"]
        comparison.append({
            "model": model,
            "n_clusters": len(d),
            "n_noise": noise,
            "noise_pct": round(noise / len(df) * 100, 2),
            "n_clustered": len(df) - noise,
            "size_min": int(sizes.min()) if len(d) else 0,
            "size_median": float(sizes.median()) if len(d) else 0,
            "size_max": int(sizes.max()) if len(d) else 0,
        })
        time_rows.append({
            "model": model,
            "median_duration_days": round(d["duration_days"].median(), 1) if len(d) else None,
            "mean_duration_days": round(d["duration_days"].mean(), 1) if len(d) else None,
            "max_duration_days": round(d["duration_days"].max(), 1) if len(d) else None,
            "clusters_within_30_days": int((d["duration_days"] <= cfg.ST_EPS_DAYS).sum()),
            "first_clustered_event": df.loc[df[col] != -1, "time"].min(),
            "last_clustered_event": df.loc[df[col] != -1, "time"].max(),
        })

    pd.DataFrame(comparison).to_csv(cfg.CLUSTER_COMPARISON_CSV, index=False)
    pd.concat(details).to_csv(cfg.CLUSTER_DETAILS_CSV, index=False)
    pd.DataFrame(time_rows).to_csv(cfg.CLUSTER_TIME_SUMMARY_CSV, index=False)

    print("\nPerbandingan:\n" + pd.DataFrame(comparison).to_string(index=False))
    print("\nKarakteristik waktu cluster:\n" + pd.DataFrame(time_rows).to_string(index=False))
    print("\nTersimpan di:", cfg.RESULTS_CLUSTERING)


if __name__ == "__main__":
    main()
