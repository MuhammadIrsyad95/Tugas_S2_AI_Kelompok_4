# Ringkasan Hasil Eksperimen (dari eksekusi aktual)

Wilayah: bounding box lon 104°–115°, lat −10° sampai −5°. Sumber: USGS global (4.911.355 record), hanya `type == earthquake`.
Parameter sesuai konfigurasi UTS tanpa tuning. Rincian tabel ada di `results/clustering/` dan `results/forecasting/`.

## Data
- Record hasil filter: **5.333** (1903-02-27 s.d. 2026-10-13); duplikat id 0; magnitudo kosong 200; kedalaman kosong 1.

## Clustering
| Model | Cluster | Noise | Noise (%) | Ukuran min / median / maks |
|---|---|---|---|---|
| DBSCAN (50 km, 5) | 1 | 11 | 0,21 | 5.322 / 5.322 / 5.322 |
| ST-DBSCAN (50 km, 30 hari, 5) | 63 | 4.451 | 83,46 | 4 / 6 / 377 |
| HDBSCAN (10, 5) | 60 | 1.789 | 33,55 | 10 / 22 / 641 |

Waktu: durasi median cluster ST-DBSCAN 34,2 hari (maks 97,3 hari); HDBSCAN median 19.654 hari; DBSCAN satu cluster
mencakup seluruh periode data. Cluster ST-DBSCAN hanya muncul sejak 1984 (rapatnya katalog modern).

Catatan (hasil audit implementasi): tidak ditemukan bug. DBSCAN menghasilkan **satu cluster** karena karakteristik data, bukan kesalahan kode:
- Implementasi DBSCAN dan ST-DBSCAN identik dengan perhitungan brute-force dari matriks jarak haversine penuh (ARI 1,0; noise identik);
  HDBSCAN hampir identik dengan versi matriks jarak eksplisit (ARI 0,98; noise 1.789 vs 1.785, selisih tie-breaking algoritma).
- Satuan benar: koordinat dalam radian, eps = 50/6371,0088 rad; 1° lintang = 111,2 km; jarak sklearn = rumus haversine manual.
- Kepadatan: jarak ke tetangga ke-4 terdekat bermedian 7,9 km (persentil 90 = 16,7 km); 99,6% titik adalah core point (median 132 tetangga dalam 50 km).
  Seluruh 5.312 core point membentuk satu komponen terhubung, sehingga satu cluster tak terhindarkan (efek chaining sepanjang zona subduksi).
- DBSCAN hanya memakai lokasi dan menumpuk 124 tahun kejadian. Diagnostik (bukan hasil penelitian, tidak dipakai): eps 5/10/20/30 km menghasilkan 147/87/15/7 cluster.
- ST-DBSCAN: ambang 30 hari diterapkan benar; durasi cluster >30 hari (maks 97) wajar karena cluster tumbuh lewat rantai tetangga.
Parameter penelitian tidak diubah dan clustering tidak dijalankan ulang.

Diagnostik tambahan DBSCAN (min_samples 5; `results/diagnostics/dbscan_eps_comparison/`, bukan hasil utama):

| eps | Cluster | Noise (%) | Cluster terbesar (% event ber-cluster) | Sel grid tercakup |
|---|---|---|---|---|
| 20 km | 15 | 3,02 | 94,0 | 84,5% |
| 30 km | 7 | 0,84 | 95,1 | 92,0% |
| 50 km (utama) | 1 | 0,21 | 100 | 96,5% |

Di ketiga eps cluster terbesar mencakup seluruh bounding box; eps 20 km paling sedikit terkena chaining.
Parameter utama tetap eps 50 km sesuai laporan UTS.

## Random Forest (grid 0,5°, 220 sel, langkah tahunan)
- Training 1973–2015 (9.460 sel-tahun, 14,5% positif); testing 2016–2026 (2.420 sel-tahun, 18,2% positif; 2026 belum penuh).
- Kejadian M ≥ 4,5 pada periode test: 702.

| Metode | Hit rate (%) | Luas area ditandai (%) | Kejadian kena / total |
|---|---|---|---|
| Random Forest (threshold 0,5) | 83,19 | 43,88 | 584 / 702 |
| DBSCAN (cluster training) | 100,00 | 85,91 | 702 / 702 |
| HDBSCAN (cluster training) | 91,88 | 62,73 | 645 / 702 |

Interpretasi: hit rate cluster DBSCAN tinggi karena menandai ±86% wilayah (satu cluster raksasa); hit rate harus dibaca
bersama luas area. Random Forest menandai area terkecil dengan hit rate 83%. Threshold 0,5 adalah keputusan implementasi,
bukan parameter dari laporan UTS. Fitur terpenting: kedalaman rata-rata historis 0,36; jumlah kejadian 0,32; magnitudo maks 0,32.

Hasil adalah perkiraan peluang aktivitas per sel, bukan prediksi pasti kapan/di mana/berapa magnitudo gempa dan bukan peta bahaya seismik resmi.

## Keterbatasan
- Kelengkapan katalog USGS tidak seragam sepanjang 1903–2026 (jarang sebelum ~1970).
- Fitur hanya 3 variabel historis dan bersifat kumulatif, sehingga sebagian sinyal kemungkinan hanya mencerminkan "sel yang selalu aktif".
- Satu pembagian train/test, tanpa pengulangan atau uji signifikansi.

## Daftar gambar (`results/figures/`, 300 DPI)
1. `01_distribusi_gempa.png` – distribusi 5.333 kejadian menurut kelas magnitudo.
2. `02_hasil_dbscan.png` – DBSCAN (1 cluster, 11 noise).
3. `03_hasil_st_dbscan.png` – ST-DBSCAN (63 cluster, 4.451 noise); 10 cluster terbesar diberi warna berbeda.
4. `04_hasil_hdbscan.png` – HDBSCAN (60 cluster, 1.789 noise); 10 cluster terbesar diberi warna berbeda.
5. `05_probabilitas_random_forest.png` – rata-rata probabilitas per sel grid 0,5° periode uji.
6. `06_perbandingan_area_forecasting.png` – sel alarm Random Forest vs DBSCAN vs HDBSCAN.
7. `07_perbandingan_hasil_clustering.png` – jumlah cluster, komposisi noise, ukuran dan durasi cluster.
8. `08_perbandingan_forecasting.png` – hit rate dan luas area ditandai.
Angka pada gambar dibaca langsung dari CSV hasil eksperimen (kode memeriksa kecocokan jumlah cluster, noise, dan jumlah kejadian uji).
