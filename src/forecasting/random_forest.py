"""Tahap 4: Random Forest spatial forecasting + evaluasi hit rate.

Desain (sederhana, tanpa data leakage):
  * Wilayah dibagi menjadi sel grid 0,5° x 0,5° (seluruh sel di dalam bounding box).
  * Satuan waktu = 1 tahun. Satu baris data = (sel, tahun T).
  * Target  : 1 jika ada gempa M >= 4,5 di sel tersebut selama tahun T, selain itu 0.
  * Fitur   : dihitung HANYA dari kejadian sebelum tahun T (riwayat kumulatif: jumlah kejadian, magnitudo maksimum, kedalaman rata-rata).
  * Training: tahun <= 2015. Testing: tahun >= 2016. Model tidak pernah melihat data test.
  * Pembanding: sel yang berisi cluster DBSCAN / HDBSCAN yang dibangun dari data training saja.
"""
import numpy as np
import pandas as pd
import shapely
from sklearn.ensemble import RandomForestClassifier

from config import config as cfg
from src.clustering.algorithms import run_dbscan, run_hdbscan, to_radians
from src.utils import get_study_area, load_events

FEATURES = ["n_events_hist", "max_mag_hist", "mean_depth_hist"]


# ---------------------------------------------------------------- grid
def build_grid(area):
    g = cfg.GRID_DEG
    minx, miny, maxx, maxy = area.bounds
    lon0, lat0 = np.floor(minx / g) * g, np.floor(miny / g) * g
    nj, ni = int(np.ceil((maxx - lon0) / g)), int(np.ceil((maxy - lat0) / g))
    rows = []
    for i in range(ni):
        for j in range(nj):
            box = shapely.box(lon0 + j * g, lat0 + i * g, lon0 + (j + 1) * g, lat0 + (i + 1) * g)
            if box.intersects(area):
                rows.append((i, j, lat0 + (i + 0.5) * g, lon0 + (j + 0.5) * g))
    grid = pd.DataFrame(rows, columns=["i", "j", "lat_c", "lon_c"])
    grid["cell_id"] = np.arange(len(grid))
    return grid, lat0, lon0, ni, nj


def event_cell_index(df, lat0, lon0, ni, nj):
    g = cfg.GRID_DEG
    i = np.floor((df["latitude"].to_numpy() - lat0) / g).astype(int)
    j = np.floor((df["longitude"].to_numpy() - lon0) / g).astype(int)
    # kejadian tepat di tepi atas bounding box (lat -5 / lon 115) dimasukkan ke sel terakhir
    return np.clip(i, 0, ni - 1), np.clip(j, 0, nj - 1)


# ---------------------------------------------------------------- fitur
def build_dataset(events, grid, lat0, lon0, ni, nj):
    """Tabel (sel, tahun) berisi 3 fitur historis dan target.

    Fitur tahun T = ringkasan SEMUA kejadian di sel tersebut sebelum tahun T (tanpa kebocoran).
    Penanganan data kosong (sederhana dan konsisten):
      * magnitudo kosong -> tetap dihitung sebagai kejadian, tidak dianggap M >= 4,5,
        dan tidak ikut magnitudo maksimum.
      * kedalaman kosong -> tidak ikut rata-rata; sel tanpa riwayat kedalaman diisi rata-rata
        kedalaman seluruh sel pada data sebelum tahun T.
    """
    years = np.arange(events["time"].dt.year.min(), events["time"].dt.year.max() + 1)
    ny = len(years)
    ei, ej = event_cell_index(events, lat0, lon0, ni, nj)
    ey = events["time"].dt.year.to_numpy() - years[0]
    mag = events["mag"].fillna(0).to_numpy()  # mag kosong -> 0 -> bukan target
    depth = events["depth"].to_numpy()
    has_depth = ~np.isnan(depth)

    cnt_all = np.zeros((ny, ni, nj))
    cnt_big = np.zeros((ny, ni, nj))
    max_mag = np.zeros((ny, ni, nj))
    depth_sum = np.zeros((ny, ni, nj))
    depth_cnt = np.zeros((ny, ni, nj))
    np.add.at(cnt_all, (ey, ei, ej), 1)
    big = mag >= cfg.TARGET_MAG
    np.add.at(cnt_big, (ey[big], ei[big], ej[big]), 1)
    np.maximum.at(max_mag, (ey, ei, ej), mag)
    d = has_depth
    np.add.at(depth_sum, (ey[d], ei[d], ej[d]), depth[d])
    np.add.at(depth_cnt, (ey[d], ei[d], ej[d]), 1)

    gi, gj = grid["i"].to_numpy(), grid["j"].to_numpy()
    frames = []
    for t in range(1, ny):
        if years[t] < cfg.TRAIN_START_YEAR:
            continue
        d_cnt = depth_cnt[:t].sum(axis=0)  # hanya tahun < T
        d_sum = depth_sum[:t].sum(axis=0)
        global_mean = d_sum.sum() / max(d_cnt.sum(), 1)  # rata-rata seluruh sel, hanya data < T
        mean_depth = np.where(d_cnt > 0, d_sum / np.maximum(d_cnt, 1), global_mean)
        frames.append(pd.DataFrame({
            "year": years[t],
            "cell_id": grid["cell_id"],
            "lat_c": grid["lat_c"],
            "lon_c": grid["lon_c"],
            "n_events_hist": cnt_all[:t].sum(axis=0)[gi, gj],
            "max_mag_hist": max_mag[:t].max(axis=0)[gi, gj],
            "mean_depth_hist": mean_depth[gi, gj],
            "n_target_events": cnt_big[t][gi, gj],  # jumlah kejadian M>=4,5 pada tahun target
        }))
    data = pd.concat(frames, ignore_index=True)
    data["target"] = (data["n_target_events"] > 0).astype(int)
    return data


# ---------------------------------------------------------------- evaluasi
def evaluate(name, test, alarm):
    """alarm: boolean per baris test (sel-tahun yang ditandai berpeluang tinggi).

    hit_rate_pct   = kejadian M>=4,5 periode test di sel alarm / seluruh kejadian M>=4,5 test x 100
    alarm_area_pct = sel-tahun yang ditandai / seluruh sel-tahun test x 100
    """
    total_events = test["n_target_events"].sum()
    hits = test.loc[alarm, "n_target_events"].sum()
    return {
        "method": name,
        "hit_rate_pct": round(hits / total_events * 100, 2) if total_events else np.nan,
        "alarm_area_pct": round(alarm.mean() * 100, 2),
        "events_hit": int(hits),
        "events_total": int(total_events),
    }


def cluster_alarm(labels, train_events, grid, lat0, lon0, ni, nj):
    """Sel yang memuat minimal satu kejadian ber-cluster (non-noise) pada data training."""
    ei, ej = event_cell_index(train_events, lat0, lon0, ni, nj)
    clustered = labels != -1
    lookup = np.full((ni, nj), -1)
    lookup[grid["i"], grid["j"]] = grid["cell_id"]
    cells = set(lookup[ei[clustered], ej[clustered]]) - {-1}
    return grid["cell_id"].isin(cells).to_numpy()


# ---------------------------------------------------------------- main
def main():
    events = load_events(cfg.PROCESSED_CSV)
    cfg.RESULTS_FORECASTING.mkdir(parents=True, exist_ok=True)
    grid, lat0, lon0, ni, nj = build_grid(get_study_area())
    print(f"Grid {cfg.GRID_DEG}°: {len(grid)} sel")

    data = build_dataset(events, grid, lat0, lon0, ni, nj)
    train_end_year = int(cfg.TRAIN_END[:4])
    test_start_year = int(cfg.TEST_START[:4])
    train = data[data["year"] <= train_end_year]
    test = data[data["year"] >= test_start_year].copy()
    print(f"Training: {train['year'].min()}-{train['year'].max()} ({len(train):,} baris, "
          f"{train['target'].mean() * 100:.1f}% positif)")
    print(f"Testing : {test['year'].min()}-{test['year'].max()} ({len(test):,} baris, "
          f"{test['target'].mean() * 100:.1f}% positif)")
    if test["year"].max() == pd.Timestamp.now(tz="UTC").year:
        print("Catatan: tahun terakhir mungkin belum lengkap.")

    # --- Random Forest
    rf = RandomForestClassifier(n_estimators=cfg.RF_N_ESTIMATORS, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                class_weight="balanced", random_state=cfg.RANDOM_SEED, n_jobs=-1)
    rf.fit(train[FEATURES], train["target"])
    test["prob"] = rf.predict_proba(test[FEATURES])[:, 1]
    test["rf_alarm"] = test["prob"] >= cfg.RF_THRESHOLD

    # --- Pembanding: cluster dari data training saja (tanpa leakage)
    train_events = events[events["time"] < pd.Timestamp(cfg.TEST_START, tz="UTC")]  # hanya data training
    coords = to_radians(train_events)
    alarms = {
        "DBSCAN (cluster training)": cluster_alarm(run_dbscan(coords), train_events, grid, lat0, lon0, ni, nj),
        "HDBSCAN (cluster training)": cluster_alarm(run_hdbscan(coords), train_events, grid, lat0, lon0, ni, nj),
    }

    rows = [evaluate("Random Forest", test, test["rf_alarm"])]
    cell_table = grid[["cell_id", "lat_c", "lon_c"]].copy()
    cell_table["rf_mean_prob"] = cell_table["cell_id"].map(test.groupby("cell_id")["prob"].mean())
    cell_table["rf_alarm_share"] = cell_table["cell_id"].map(test.groupby("cell_id")["rf_alarm"].mean())
    for name, cell_flag in alarms.items():
        flagged = dict(zip(grid["cell_id"], cell_flag))
        rows.append(evaluate(name, test, test["cell_id"].map(flagged)))
        cell_table[name.split()[0].lower() + "_alarm"] = cell_flag
    cell_table["test_m45_events"] = cell_table["cell_id"].map(test.groupby("cell_id")["n_target_events"].sum())

    comparison = pd.DataFrame(rows)
    comparison.to_csv(cfg.FORECAST_COMPARISON_CSV, index=False)
    test[["year", "cell_id", "lat_c", "lon_c", "prob", "rf_alarm", "target", "n_target_events"]] \
        .to_csv(cfg.RF_PREDICTIONS_CSV, index=False)
    pd.DataFrame({"feature": FEATURES, "importance": rf.feature_importances_.round(4)}) \
        .sort_values("importance", ascending=False).to_csv(cfg.RF_IMPORTANCE_CSV, index=False)
    cell_table.to_csv(cfg.ALARM_CELLS_CSV, index=False)

    print("\nPerbandingan forecasting (data test):\n" + comparison.to_string(index=False))
    print("\nCatatan: keluaran adalah perkiraan PELUANG aktivitas gempa M >= 4,5 per sel grid per tahun,"
          "\nbukan prediksi pasti kapan, di mana, atau berapa magnitudonya, dan bukan peta bahaya seismik resmi."
          f"\nThreshold {cfg.RF_THRESHOLD} adalah keputusan implementasi, bukan parameter dari laporan UTS.")
    print("Tersimpan di:", cfg.RESULTS_FORECASTING)


if __name__ == "__main__":
    main()
