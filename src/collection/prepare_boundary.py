"""Tahap 0: salin boundary enam provinsi Jawa dari file yang SUDAH ADA di DATA GEMPA.

  * Boundary sumber hanya dibaca; salinannya disimpan di data/boundary/.
  * Boundary divalidasi (6 provinsi, CRS, geometri). Jika tidak sesuai, program berhenti.
  * Dipakai hanya sebagai garis peta pada visualisasi; filtering wilayah memakai bounding box.
Tidak ada boundary yang diunduh atau dibuat pengganti.
"""
import geopandas as gpd

from config import config as cfg


def validate(gdf):
    problems = []
    if gdf.crs is None:
        problems.append("CRS tidak terdefinisi")
    if "shapeISO" not in gdf.columns:
        problems.append("kolom 'shapeISO' tidak ada")
    elif len(gdf) != 6 or set(gdf["shapeISO"]) != cfg.JAVA_PROVINCE_ISO:
        problems.append(f"provinsi tidak sesuai. Diharapkan {sorted(cfg.JAVA_PROVINCE_ISO)}, "
                        f"ditemukan {sorted(gdf['shapeISO'])}")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        problems.append("ada geometri kosong")
    if not problems:
        minx, miny, maxx, maxy = gdf.to_crs("EPSG:4326").total_bounds
        if not (104 <= minx and maxx <= 117 and -9.5 <= miny and maxy <= -5):
            problems.append(f"extent di luar perkiraan Jawa: {(minx, miny, maxx, maxy)}")
    if problems:
        raise SystemExit("BOUNDARY TIDAK VALID, proses dihentikan:\n- " + "\n- ".join(problems))


def make_context_land():
    """Latar daratan untuk peta (Sumatra, Bali, dst.) dari ADM1 yang sudah ada; hanya untuk visualisasi."""
    if not cfg.SOURCE_CONTEXT_LAND.exists():
        print("Latar daratan sumber tidak ada; peta hanya menampilkan enam provinsi.")
        return
    gdf = gpd.read_file(cfg.SOURCE_CONTEXT_LAND).to_crs("EPSG:4326")
    gdf = gdf[~gdf["shapeISO"].isin(cfg.JAVA_PROVINCE_ISO)]
    gdf = gdf.clip((102.5, -12.0, 117.5, -3.0))  # sekitar bounding box penelitian
    gdf["geometry"] = gdf.geometry.simplify(0.003)
    gdf[["shapeName", "geometry"]].to_file(cfg.CONTEXT_LAND_FILE, driver="GeoJSON")
    print("Tersimpan:", cfg.CONTEXT_LAND_FILE)


def main():
    if not cfg.SOURCE_BOUNDARY.exists():
        raise SystemExit(f"Boundary sumber tidak ditemukan: {cfg.SOURCE_BOUNDARY}")
    print("Boundary sumber (read-only):", cfg.SOURCE_BOUNDARY)

    gdf = gpd.read_file(cfg.SOURCE_BOUNDARY)
    validate(gdf)
    n_invalid = int((~gdf.geometry.is_valid).sum())
    print(f"CRS asli: {gdf.crs} | geometri tidak valid: {n_invalid}")
    print("Provinsi:", ", ".join(sorted(gdf["shapeName"])))

    cfg.DATA_BOUNDARY.mkdir(parents=True, exist_ok=True)
    gdf = gdf.to_crs("EPSG:4326")
    gdf.to_file(cfg.BOUNDARY_FILE, driver="GeoJSON")

    print("Tersimpan:", cfg.BOUNDARY_FILE)
    make_context_land()


if __name__ == "__main__":
    main()