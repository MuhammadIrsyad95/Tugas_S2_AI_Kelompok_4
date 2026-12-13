"""Fungsi bantu yang dipakai beberapa tahap."""
import geopandas as gpd
import pandas as pd
import shapely

from config import config as cfg


def load_boundary():
    """Salinan boundary enam provinsi Jawa (EPSG:4326)."""
    if not cfg.BOUNDARY_FILE.exists():
        raise FileNotFoundError(f"{cfg.BOUNDARY_FILE} belum ada. Jalankan: python main.py --steps boundary")
    return gpd.read_file(cfg.BOUNDARY_FILE).to_crs("EPSG:4326")


def get_study_area():
    """Wilayah penelitian sebagai kotak (bounding box) lon/lat dari config."""
    b = cfg.BBOX
    return shapely.box(b["lon_min"], b["lat_min"], b["lon_max"], b["lat_max"])


def load_events(path):
    """Baca CSV gempa dan ubah kolom time menjadi datetime UTC."""
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="mixed")
    return df
