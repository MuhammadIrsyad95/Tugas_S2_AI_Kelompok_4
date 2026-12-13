"""Konfigurasi terpusat. Parameter dibaca dari config/params.yaml; semua path
diturunkan dari ROOT (folder 'UTS AI') sehingga script bisa dijalankan dari mana saja."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_p = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))

# ---------- Sumber (read-only, di luar workspace) ----------
GLOBAL_CSV = (ROOT / _p["source"]["global_csv"]).resolve()
SOURCE_BOUNDARY = (ROOT / _p["source"]["boundary"]).resolve()
SOURCE_CONTEXT_LAND = (ROOT / _p["source"]["context_land"]).resolve()
CHUNK_SIZE = _p["source"]["chunk_size"]

# ---------- Path output (semua di dalam UTS AI) ----------
DATA_BOUNDARY = ROOT / "data" / "boundary"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_CLUSTERING = ROOT / "results" / "clustering"
RESULTS_FORECASTING = ROOT / "results" / "forecasting"
RESULTS_FIGURES = ROOT / "results" / "figures"

BOUNDARY_FILE = DATA_BOUNDARY / "java_provinces.geojson"  # salinan boundary 6 provinsi (untuk peta)
CONTEXT_LAND_FILE = DATA_BOUNDARY / "context_land.geojson"  # latar daratan non-Jawa (visualisasi)
PROCESSED_CSV = DATA_PROCESSED / "earthquakes_java.csv"
QUALITY_REPORT_CSV = DATA_PROCESSED / "quality_report.csv"
CLUSTERED_CSV = RESULTS_CLUSTERING / "earthquakes_clustered.csv"
CLUSTER_COMPARISON_CSV = RESULTS_CLUSTERING / "cluster_comparison.csv"
CLUSTER_DETAILS_CSV = RESULTS_CLUSTERING / "cluster_details.csv"
CLUSTER_TIME_SUMMARY_CSV = RESULTS_CLUSTERING / "cluster_time_summary.csv"
RF_PREDICTIONS_CSV = RESULTS_FORECASTING / "rf_predictions.csv"
RF_IMPORTANCE_CSV = RESULTS_FORECASTING / "rf_feature_importance.csv"
ALARM_CELLS_CSV = RESULTS_FORECASTING / "alarm_cells.csv"
FORECAST_COMPARISON_CSV = RESULTS_FORECASTING / "forecast_comparison.csv"

# ---------- Wilayah penelitian ----------
JAVA_PROVINCE_ISO = set(_p["study_area"]["province_iso"])
BBOX = _p["study_area"]["bbox"]  # lon_min, lon_max, lat_min, lat_max

# ---------- Clustering ----------
EARTH_RADIUS_KM = _p["clustering"]["earth_radius_km"]
DBSCAN_EPS_KM = _p["clustering"]["dbscan"]["eps_km"]
DBSCAN_MIN_SAMPLES = _p["clustering"]["dbscan"]["min_samples"]
ST_EPS_KM = _p["clustering"]["st_dbscan"]["eps_km"]
ST_EPS_DAYS = _p["clustering"]["st_dbscan"]["eps_days"]
ST_MIN_SAMPLES = _p["clustering"]["st_dbscan"]["min_samples"]
HDBSCAN_MIN_CLUSTER_SIZE = _p["clustering"]["hdbscan"]["min_cluster_size"]
HDBSCAN_MIN_SAMPLES = _p["clustering"]["hdbscan"]["min_samples"]

# ---------- Forecasting ----------
_f = _p["forecasting"]
GRID_DEG = _f["grid_deg"]
TRAIN_END = _f["train_end"]
TEST_START = _f["test_start"]
TARGET_MAG = _f["target_mag"]
TRAIN_START_YEAR = _f["train_start_year"]
RF_N_ESTIMATORS = _f["rf_n_estimators"]
RF_MIN_SAMPLES_LEAF = _f["rf_min_samples_leaf"]
RF_THRESHOLD = _f["rf_threshold"]
RANDOM_SEED = _f["random_seed"]
