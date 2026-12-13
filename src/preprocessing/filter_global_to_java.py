"""Tahap 1: buat dataset Jawa dari dataset USGS global yang sudah ada (tanpa download ulang).

  1. Baca file global per chunk (pandas chunksize) -> RAM kecil.
  2. Simpan kejadian yang berada di dalam bounding box (lon/lat dari config/params.yaml).
  3. Pertahankan hanya type == 'earthquake'; hapus duplikat id USGS, periksa koordinat, waktu, magnitudo, kedalaman.
  4. Simpan dataset + laporan kualitas.

File global hanya DIBACA. Output hanya ditulis di dalam UTS AI.
Magnitudo/kedalaman kosong TIDAK dibuang: clustering hanya memakai lokasi dan waktu.
"""
import pandas as pd

from config import config as cfg


def main():
    box = cfg.BBOX
    print(f"Wilayah penelitian: bounding box lon {box['lon_min']}..{box['lon_max']}, lat {box['lat_min']}..{box['lat_max']}")
    if not cfg.GLOBAL_CSV.exists():
        raise SystemExit(f"Dataset global tidak ditemukan: {cfg.GLOBAL_CSV}")
    print("Sumber (read-only):", cfg.GLOBAL_CSV)

    # --- baca bertahap & filter bounding box
    total = 0
    kept = []
    for n, chunk in enumerate(pd.read_csv(cfg.GLOBAL_CSV, chunksize=cfg.CHUNK_SIZE, low_memory=False), 1):
        total += len(chunk)
        lat = pd.to_numeric(chunk["latitude"], errors="coerce")
        lon = pd.to_numeric(chunk["longitude"], errors="coerce")
        inside = lat.between(box["lat_min"], box["lat_max"]) & lon.between(box["lon_min"], box["lon_max"])
        kept.append(chunk[inside])
        print(f"chunk {n}: {total:,} baris dibaca, {sum(len(k) for k in kept):,} di dalam bounding box")
    java = pd.concat(kept, ignore_index=True)
    n_inside = len(java)

    # --- hanya gempa bumi (kolom type); tipe lain (explosion, quarry blast, dst.) dibuang
    type_counts = java["type"].value_counts().to_dict()
    java = java[java["type"] == "earthquake"]
    n_non_eq = n_inside - len(java)

    # --- pembersihan sederhana
    n_dup = int(java.duplicated("id").sum())
    java = java.drop_duplicates(subset="id", keep="last")
    n_id_missing = int(java["id"].isna().sum())

    java["time"] = pd.to_datetime(java["time"], utc=True, format="mixed", errors="coerce")
    for col in ["latitude", "longitude", "depth", "mag"]:
        java[col] = pd.to_numeric(java[col], errors="coerce")
    n_bad_time = int(java["time"].isna().sum())
    java = java.dropna(subset=["time"])  # waktu wajib untuk ST-DBSCAN & forecasting
    java = java.sort_values("time").reset_index(drop=True)

    # --- laporan kualitas
    report = {
        "sumber_dataset": str(cfg.GLOBAL_CSV),
        "wilayah": f"bounding box lon {box['lon_min']}..{box['lon_max']}, lat {box['lat_min']}..{box['lat_max']}",
        "record_sumber": total,
        "record_di_dalam_bbox": n_inside,
        "tipe_kejadian_di_bbox": "; ".join(f"{k}={v}" for k, v in type_counts.items()),
        "record_bukan_earthquake_dibuang": n_non_eq,
        "record_duplikat_id": n_dup,
        "id_kosong": n_id_missing,
        "waktu_tidak_valid_dibuang": n_bad_time,
        "record_akhir": len(java),
        "waktu_awal": java["time"].min(),
        "waktu_akhir": java["time"].max(),
        "magnitudo_kosong": int(java["mag"].isna().sum()),
        "magnitudo_aneh(<0 atau >10)": int(((java["mag"] < 0) | (java["mag"] > 10)).sum()),
        "kedalaman_kosong": int(java["depth"].isna().sum()),
        "kedalaman_negatif": int((java["depth"] < 0).sum()),
        "jumlah_kolom": len(java.columns),
        "kolom": ", ".join(java.columns),
    }

    cfg.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    java.to_csv(cfg.PROCESSED_CSV, index=False)
    pd.DataFrame({"item": list(report), "nilai": [str(v) for v in report.values()]}) \
        .to_csv(cfg.QUALITY_REPORT_CSV, index=False)

    print("\n=== LAPORAN KUALITAS ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    print("\nTersimpan:", cfg.PROCESSED_CSV)
    print("Laporan  :", cfg.QUALITY_REPORT_CSV)


if __name__ == "__main__":
    main()
