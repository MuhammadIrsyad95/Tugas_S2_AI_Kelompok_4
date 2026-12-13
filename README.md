# UTS/UAS AI — DBSCAN, ST-DBSCAN, HDBSCAN & Random Forest Spatial Forecasting (Gempa Jawa)

**Judul:** Analisis Komparatif Algoritma DBSCAN, ST-DBSCAN, dan HDBSCAN serta Forecasting Spasial
Berbasis Random Forest untuk Identifikasi Pola Spasial-Temporal Kejadian Gempa Bumi di Pulau Jawa
dan Sekitarnya Menggunakan Data USGS.

Implementasi sengaja sederhana (tugas kuliah). Tidak ada parameter search, metrik evaluasi clustering
internal, maupun sensitivity analysis.

## Sumber data (hanya dibaca, tidak disalin/diubah)
- Dataset global USGS: `C:\S2\TESIS\DATA GEMPA\usgs_earthquake_data\earthquakes_global_all.csv`
- Boundary 6 provinsi: `C:\S2\TESIS\DATA GEMPA\usgs_earthquake_data\java_boundary.geojson`
  (Banten, DKI Jakarta, Jawa Barat, Jawa Tengah, DI Yogyakarta, Jawa Timur; GeoBoundaries ADM1).

Path sumber diatur di `config/params.yaml`. Tidak ada kode yang menulis ke DATA GEMPA.

## Instalasi
```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Menjalankan (dari direktori mana pun)
```powershell
python main.py --list                       # daftar tahap
python main.py --steps boundary             # salin & validasi boundary 6 provinsi (garis peta)
python main.py --steps filter               # filter dataset global -> data/processed/earthquakes_java.csv
python main.py --steps cluster              # DBSCAN, ST-DBSCAN, HDBSCAN + tabel perbandingan
python main.py --steps forecast             # Random Forest + hit rate
python main.py --steps visualize            # peta & grafik
```
`python main.py` tanpa argumen menjalankan semua tahap berurutan.

## Hasil
Ringkasan hasil eksperimen aktual: [results/ringkasan_hasil.md](results/ringkasan_hasil.md).

Gambar final di `results/figures/` (300 DPI):
`01_distribusi_gempa`, `02_hasil_dbscan`, `03_hasil_st_dbscan`, `04_hasil_hdbscan`, `05_probabilitas_random_forest`,
`06_perbandingan_area_forecasting`, `07_perbandingan_hasil_clustering`, `08_perbandingan_forecasting` (semua `.png`).
Peta memakai bounding box penelitian, batas 6 provinsi Jawa, dan latar daratan provinsi lain (`data/boundary/context_land.geojson`,
hanya visualisasi, dibuat dari ADM1 yang sama oleh tahap `boundary`).

Diagnostik tambahan (bukan hasil utama): DBSCAN eps 20/30/50 km di `results/diagnostics/dbscan_eps_comparison/`
(`python -m src.clustering.dbscan_eps_comparison`).

## Struktur
```text
UTS AI/
├── main.py                      # menjalankan tahap pipeline
├── config/params.yaml           # semua parameter
├── config/config.py             # path & konstanta (turunan ROOT)
├── src/collection/prepare_boundary.py      # tahap boundary
├── src/preprocessing/filter_global_to_java.py  # tahap filter (chunked) + laporan kualitas
├── src/clustering/algorithms.py            # DBSCAN, ST-DBSCAN, HDBSCAN
├── src/clustering/run_clustering.py        # jalankan + ringkasan perbandingan
├── src/forecasting/random_forest.py        # grid, fitur, RF, hit rate
├── src/visualization/make_figures.py       # semua peta & grafik
├── data/{raw,boundary,processed}/
├── results/{clustering,forecasting,figures}/
└── JAWA/, usgs_earthquake_data/, visualisasi_java/   # arsip, jangan diubah
```

## Metodologi
- **Wilayah:** bounding box lon 104°–115°, lat −10° sampai −5° (diatur di `config/params.yaml`).
  Boundary 6 provinsi hanya dipakai sebagai garis peta, bukan untuk filtering.
- **Filter data:** kolom `type == earthquake`; filter dilakukan per chunk.
- **Clustering** (parameter awal laporan UTS; hanya lat/lon/waktu yang dipakai untuk clustering):
  DBSCAN eps 50 km, min_samples 5; ST-DBSCAN eps 50 km + 30 hari, min_samples 5;
  HDBSCAN min_cluster_size 10, min_samples 5. DBSCAN/HDBSCAN memakai jarak haversine.
- **Duplikat:** id USGS yang sama dibuang.
- **Magnitudo kosong:** event tetap dipakai untuk clustering. Pada forecasting, event tanpa magnitudo
  dihitung sebagai aktivitas tetapi tidak dianggap M ≥ 4,5.
- **Forecasting:** grid 0,5°, langkah waktu 1 tahun, target = ada gempa M ≥ 4,5 pada sel di tahun itu.
  Training sampai 31-12-2015, testing mulai 1-1-2016 (split temporal). Tiga fitur historis, dihitung hanya dari
  kejadian SEBELUM tahun target: jumlah kejadian, magnitudo maksimum, kedalaman rata-rata.
  Di periode test fitur diperbarui dengan kejadian tahun-tahun sebelumnya (forecast satu tahun ke depan);
  model hanya dilatih pada data ≤ 2015.
- **Threshold 0,5:** sel/tahun dengan probabilitas Random Forest ≥ 0,5 ditandai "peluang tinggi".
  Ini keputusan implementasi (konfigurasi awal), bukan parameter yang ditetapkan dalam laporan UTS.
- **Hit rate** = kejadian M ≥ 4,5 periode test yang jatuh di sel yang ditandai ÷ seluruh kejadian M ≥ 4,5 periode test × 100.
  **Luas wilayah ditandai** = sel-tahun yang ditandai ÷ seluruh sel-tahun test × 100. Hit rate dibandingkan dengan luas ini
  (hit rate jauh di atas luas = area yang ditandai lebih informatif daripada menandai sel secara acak).
  Untuk DBSCAN dan HDBSCAN, sel yang ditandai = sel yang memuat kejadian ber-cluster dari data training (≤ 2015) saja.
- Hasil adalah **perkiraan peluang aktivitas per sel grid**, bukan prediksi pasti kapan, di mana, atau berapa magnitudo
  gempa, dan bukan peta bahaya seismik resmi.

## Catatan hasil: DBSCAN menghasilkan satu cluster
Dengan eps 50 km dan min_samples 5, DBSCAN menghasilkan **satu cluster**. Ini akibat *density chaining* (rantai kepadatan),
bukan bug: implementasi diverifikasi identik dengan perhitungan brute-force dari matriks jarak haversine (ARI 1,0), satuan jarak
benar, dan 99,6% titik adalah core point yang seluruhnya terhubung. Hasil ditampilkan apa adanya.

## Catatan
- Katalog USGS tidak seragam kelengkapannya sepanjang 1900–sekarang (bahas sebagai keterbatasan).
- Tahun terakhir periode test bisa belum lengkap.
