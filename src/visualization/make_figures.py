"""Tahap 5: delapan gambar hasil (peta dan grafik) dengan gaya seragam.

Semua angka dibaca dari CSV hasil eksperimen di results/ dan data/processed/ (tidak ada perhitungan ulang
clustering/forecasting). Peta memakai bounding box penelitian dan boundary 6 provinsi Jawa.
"""
import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

from config import config as cfg
from src.clustering.run_clustering import MODELS
from src.utils import load_boundary, load_events

# ------------------------------------------------------------------ gaya
DPI = 300
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
OCEAN, LAND_CTX, LAND_JAVA = "#e9f1f7", "#e3e0d6", "#f6f3ea"
EDGE_CTX, EDGE_JAVA, BBOX_EDGE = "#a9a69b", "#4a5560", "#6b7785"
C_NOISE, C_OTHER = "#c4c4c4", "#4d5b66"
C_CLUSTER = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
             "#56B4E9", "#6A3D9A", "#8C510A", "#00A7A7", "#B2182B"]  # 10 cluster terbesar (ramah buta warna)
C_HIT, C_AREA, C_ALARM = "#0072B2", "#E69F00", "#D55E00"
SHORT = {"ID-BT": "Banten", "ID-JK": "DKI", "ID-JB": "Jawa Barat", "ID-JT": "Jawa Tengah",
         "ID-YO": "DIY", "ID-JI": "Jawa Timur"}
LABEL_SHIFT = {"ID-JK": (0.0, 0.30), "ID-YO": (0.0, -0.45), "ID-BT": (-0.15, 0.0)}
SOURCE_NOTE = ("Sumber: USGS FDSN Event Catalog; batas administratif: GeoBoundaries ADM1. "
               "Wilayah analisis: lon 104°–115°BT, lat 10°–5°LS.")


def idn(x, nd=0):
    """Format angka gaya Indonesia: 5.333 dan 83,19."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def idn_fmt(nd=0):
    return FuncFormatter(lambda v, _: idn(v, nd))


# ------------------------------------------------------------------ peta dasar
_cache = {}


def layers():
    if not _cache:
        _cache["java"] = load_boundary()
        _cache["ctx"] = gpd.read_file(cfg.CONTEXT_LAND_FILE) if cfg.CONTEXT_LAND_FILE.exists() else None
    return _cache["java"], _cache["ctx"]


def lon_fmt(v, _):
    return f"{abs(v):g}°{'BT' if v >= 0 else 'BB'}"


def lat_fmt(v, _):
    return f"{abs(v):g}°{'LS' if v <= 0 else 'LU'}"


def draw_base(ax, labels=True, scale=True):
    """Laut, daratan, 6 provinsi, bounding box, graticule, panah utara, skala 100 km."""
    java, ctx = layers()
    b = cfg.BBOX
    ax.set_facecolor(OCEAN)
    if ctx is not None:
        ctx.plot(ax=ax, facecolor=LAND_CTX, edgecolor=EDGE_CTX, linewidth=0.4, zorder=1)
    java.plot(ax=ax, facecolor=LAND_JAVA, edgecolor=EDGE_JAVA, linewidth=0.7, zorder=2)
    java.boundary.plot(ax=ax, color=EDGE_JAVA, linewidth=0.9, zorder=7)  # batas provinsi tetap terlihat di atas sel/titik
    ax.add_patch(Rectangle((b["lon_min"], b["lat_min"]), b["lon_max"] - b["lon_min"], b["lat_max"] - b["lat_min"],
                           fill=False, edgecolor=BBOX_EDGE, linewidth=1.0, linestyle=(0, (5, 3)), zorder=9))
    ax.set_xlim(b["lon_min"] - 0.25, b["lon_max"] + 0.25)
    ax.set_ylim(b["lat_min"] - 0.45, b["lat_max"] + 0.25)
    ax.set_aspect(1 / np.cos(np.radians(7.5)))  # proporsi sesuai lintang tengah wilayah
    ax.set_xticks(range(104, 116, 2))
    ax.set_yticks(range(-10, -4, 1))
    ax.xaxis.set_major_formatter(FuncFormatter(lon_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_fmt))
    ax.grid(color="white", alpha=0.7, linewidth=0.5, zorder=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#8a96a3")
    ax.tick_params(length=3, color="#8a96a3")
    if labels:
        for _, r in java.iterrows():
            iso = r["shapeISO"]
            pt = r.geometry.representative_point()
            dx, dy = LABEL_SHIFT.get(iso, (0, 0))
            ax.text(pt.x + dx, pt.y + dy, SHORT[iso], fontsize=6.5, style="italic", color="#33414d", ha="center",
                    va="center", zorder=8, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    if scale:
        km_deg = 100 / (111.32 * np.cos(np.radians(7.5)))  # 100 km pada lintang tengah
        x0, y0 = b["lon_min"] + 0.15, b["lat_min"] - 0.28
        ax.plot([x0, x0 + km_deg], [y0, y0], color="black", linewidth=2.2, solid_capstyle="butt", zorder=10)
        ax.text(x0 + km_deg / 2, y0 + 0.05, "100 km", ha="center", va="bottom", fontsize=7.5, zorder=10,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    nx = b["lon_max"] - 0.20  # panah utara di sudut kanan atas
    ax.annotate("", xy=(nx, b["lat_max"] - 0.10), xytext=(nx, b["lat_max"] - 0.60),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3), zorder=10)
    ax.text(nx, b["lat_max"] - 0.06, "U", ha="center", va="bottom", fontsize=8, weight="bold", zorder=10,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def new_map_figure(title, subtitle, width=11.0, height=5.0):
    """Peta di kiri, panel keterangan di kanan."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.065, 0.13, 0.70, 0.72])
    side = fig.add_axes([0.775, 0.13, 0.215, 0.72])
    side.axis("off")
    fig.text(0.065, 0.955, title, fontsize=13, weight="bold", ha="left", va="top")
    fig.text(0.065, 0.905, subtitle, fontsize=9, color="#4a5560", ha="left", va="top")
    fig.text(0.065, 0.025, SOURCE_NOTE, fontsize=7, color="#6b7785", ha="left", va="bottom")
    draw_base(ax)
    return fig, ax, side


def stat_box(side, lines, y=0.0):
    side.text(0.0, y, "\n".join(lines), transform=side.transAxes, fontsize=8.5, va="bottom", ha="left",
              linespacing=1.5, bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#c8d0d8", lw=0.8))


def save(fig, name):
    cfg.RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.RESULTS_FIGURES / name, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("Tersimpan:", cfg.RESULTS_FIGURES / name)


# ------------------------------------------------------------------ 01 distribusi
def fig_distribution(df):
    n = len(df)
    fig, ax, side = new_map_figure("Distribusi Kejadian Gempa Bumi di Pulau Jawa dan Sekitarnya",
                                   f"Katalog USGS {df['time'].min().year}–{df['time'].max().year}  |  n = {idn(n)} kejadian",
                                   )
    classes = [("M < 4,0", -np.inf, 4.0, "#9ecae1", 5), ("M 4,0–4,9", 4.0, 5.0, "#fdae61", 11),
               ("M 5,0–5,9", 5.0, 6.0, "#e34a33", 24), ("M ≥ 6,0", 6.0, np.inf, "#7f0000", 60)]
    unk = df["mag"].isna()
    handles = []
    ax.scatter(df.loc[unk, "longitude"], df.loc[unk, "latitude"], s=9, facecolors="none", edgecolors="#6b6b6b",
               linewidths=0.5, zorder=3)
    for label, lo, hi, color, size in classes:
        m = (df["mag"] >= lo) & (df["mag"] < hi)
        ax.scatter(df.loc[m, "longitude"], df.loc[m, "latitude"], s=size, c=color, alpha=0.8, edgecolors="white",
                   linewidths=0.25, zorder=4 + size / 100)
        handles.append(Line2D([], [], marker="o", ls="", markersize=np.sqrt(size) * 1.1, markerfacecolor=color,
                              markeredgecolor="white", label=f"{label}  (n = {idn(int(m.sum()))})"))
    handles.append(Line2D([], [], marker="o", ls="", markersize=4, markerfacecolor="none", markeredgecolor="#6b6b6b",
                          label=f"Magnitudo kosong  (n = {idn(int(unk.sum()))})"))
    side.legend(handles=handles, title="Magnitudo", loc="upper left", bbox_to_anchor=(0, 1.0), alignment="left")
    stat_box(side, ["Periode:", f"{df['time'].min():%Y-%m-%d} s.d.", f"{df['time'].max():%Y-%m-%d}"])
    save(fig, "01_distribusi_gempa.png")


# ------------------------------------------------------------------ 02-04 clustering
def fig_cluster(df, model, col, comp_row, params, filename, number):
    labels = df[col].to_numpy()
    noise = labels == -1
    sizes = pd.Series(labels[~noise]).value_counts()
    top = list(sizes.index[:10])
    n_clusters = len(sizes)
    fig, ax, side = new_map_figure(
        f"({number}) Hasil Clustering {model}",
        f"{params}  |  n = {idn(len(df))}  |  {n_clusters} cluster  |  noise {idn(int(noise.sum()))} ({idn(comp_row.noise_pct, 2)}%)")
    ax.scatter(df.loc[noise, "longitude"], df.loc[noise, "latitude"], s=5, c=C_NOISE, alpha=0.7, linewidths=0, zorder=3)
    other = (~noise) & ~np.isin(labels, top)
    if other.any():
        ax.scatter(df.loc[other, "longitude"], df.loc[other, "latitude"], s=11, c=C_OTHER, alpha=0.9,
                   edgecolors="white", linewidths=0.2, zorder=4)
    handles = []
    for rank, cid in enumerate(top):
        m = labels == cid
        ax.scatter(df.loc[m, "longitude"], df.loc[m, "latitude"], s=13, c=C_CLUSTER[rank], edgecolors="white",
                   linewidths=0.25, zorder=5)
        handles.append(Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_CLUSTER[rank],
                              markeredgecolor="white", label=f"Cluster {rank + 1}  (n = {idn(int(sizes[cid]))})"))
    if n_clusters > 10:
        handles.append(Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_OTHER, markeredgecolor="white",
                              label=f"{n_clusters - 10} cluster lain  (n = {idn(int(other.sum()))})"))
    handles.append(Line2D([], [], marker="o", ls="", markersize=4, markerfacecolor=C_NOISE, markeredgecolor="none",
                          label=f"Noise  (n = {idn(int(noise.sum()))})"))
    title = "Cluster (urut ukuran)" if n_clusters > 1 else "Cluster"
    side.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(0, 1.0), alignment="left")
    note = ["Warna = peringkat ukuran", "cluster dalam model ini;", "tidak sebanding antar model."] \
        if n_clusters > 1 else ["Seluruh titik ber-cluster", "tergabung dalam satu", "cluster (density chaining)."]
    stat_box(side, note)
    save(fig, filename)


# ------------------------------------------------------------------ 05 probabilitas RF
def grid_array(cells, col):
    lats, lons = np.sort(cells["lat_c"].unique()), np.sort(cells["lon_c"].unique())
    arr = np.full((len(lats), len(lons)), np.nan)
    ii = np.searchsorted(lats, cells["lat_c"])
    jj = np.searchsorted(lons, cells["lon_c"])
    arr[ii, jj] = cells[col].to_numpy()
    h = cfg.GRID_DEG / 2
    return lons - h, lats - h, np.append(lons - h, lons[-1] + h), np.append(lats - h, lats[-1] + h), arr


def test_events_m45(events):
    return events[(events["mag"] >= cfg.TARGET_MAG) & (events["time"] >= pd.Timestamp(cfg.TEST_START, tz="UTC"))]


def fig_rf(cells, test_events, years):
    fig, ax, side = new_map_figure(
        "(5) Probabilitas Random Forest: Gempa M ≥ 4,5 per Sel Grid 0,5°",
        f"Rata-rata probabilitas tahunan periode uji {years[0]}–{years[1]}  |  {len(cells)} sel  |  threshold alarm = {idn(cfg.RF_THRESHOLD, 1)}")
    _, _, xe, ye, arr = grid_array(cells, "rf_mean_prob")
    vmax = float(np.ceil(np.nanmax(arr) * 10) / 10)
    mesh = ax.pcolormesh(xe, ye, arr, cmap="YlOrRd", vmin=0, vmax=vmax, alpha=0.88, zorder=3, edgecolors="white", linewidth=0.3)
    ax.scatter(test_events["longitude"], test_events["latitude"], s=6, c="black", alpha=0.65, linewidths=0, zorder=6)
    cax = fig.add_axes([0.80, 0.50, 0.025, 0.34])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("Rata-rata probabilitas", fontsize=8.5)
    cb.ax.yaxis.set_major_formatter(idn_fmt(1))
    cb.ax.tick_params(labelsize=8)
    side.legend(handles=[Line2D([], [], marker="o", ls="", markersize=3.5, markerfacecolor="black", markeredgecolor="none",
                                label=f"Gempa M ≥ 4,5 periode uji\n(n = {idn(len(test_events))})")],
                loc="lower left", bbox_to_anchor=(0, 0.20), alignment="left")
    stat_box(side, ["Probabilitas = peluang ada", "gempa M ≥ 4,5 pada sel", "dalam satu tahun; bukan", "prediksi pasti kejadian."])
    save(fig, "05_probabilitas_random_forest.png")


# ------------------------------------------------------------------ 06 area forecasting
def fig_forecast_areas(cells, test_events, comp):
    fig = plt.figure(figsize=(15.5, 4.9))
    panels = [("Random Forest", cells["rf_alarm_share"] >= 0.5, "Random Forest"),
              ("DBSCAN (cluster data training)", cells["dbscan_alarm"].astype(bool), "DBSCAN (cluster training)"),
              ("HDBSCAN (cluster data training)", cells["hdbscan_alarm"].astype(bool), "HDBSCAN (cluster training)")]
    fig.text(0.02, 0.965, "(6) Perbandingan Area Forecasting: Random Forest, DBSCAN, dan HDBSCAN", fontsize=13,
             weight="bold", ha="left", va="top")
    fig.text(0.02, 0.915, f"Sel grid 0,5° yang ditandai berpeluang tinggi dan gempa M ≥ 4,5 periode uji "
                          f"({cfg.TEST_START[:4]}–akhir data, n = {idn(len(test_events))})", fontsize=9, color="#4a5560",
             ha="left", va="top")
    for k, (name, flag, key) in enumerate(panels):
        ax = fig.add_axes([0.05 + k * 0.318, 0.22, 0.29, 0.55])
        draw_base(ax, labels=False, scale=(k == 0))
        _, _, xe, ye, arr = grid_array(cells.assign(f=flag.astype(float)), "f")
        arr = np.where(arr > 0, 1.0, np.nan)
        ax.pcolormesh(xe, ye, arr, cmap=matplotlib.colors.ListedColormap([C_ALARM]), alpha=0.55, zorder=3,
                      edgecolors="white", linewidth=0.3)
        ax.scatter(test_events["longitude"], test_events["latitude"], s=3.5, c="black", alpha=0.6, linewidths=0, zorder=6)
        r = comp[comp["method"] == key].iloc[0]
        ax.set_title(f"{name}\n{int(flag.sum())} dari {len(cells)} sel ({idn(flag.mean() * 100, 1)}% sel)\n"
                     f"Hit rate {idn(r.hit_rate_pct, 2)}%  |  Area {idn(r.alarm_area_pct, 2)}%", fontsize=9.5, loc="left")
        ax.tick_params(labelsize=7)
        if k > 0:
            ax.set_yticklabels([])
    fig.legend(handles=[Patch(facecolor=C_ALARM, alpha=0.55, label="Sel ditandai berpeluang tinggi"),
                        Line2D([], [], marker="o", ls="", markersize=3.5, markerfacecolor="black", markeredgecolor="none",
                               label=f"Gempa M ≥ 4,5 periode uji (n = {idn(len(test_events))})")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.085), fontsize=9)
    fig.text(0.02, 0.03, "Catatan: Random Forest pada peta = sel yang ditandai ≥ 50% tahun uji; hit rate dan luas area di judul "
                         "dihitung per sel-tahun (lihat gambar 08). Cluster dibangun hanya dari data ≤ 31-12-2015.\n" + SOURCE_NOTE,
             fontsize=7, color="#6b7785", ha="left", va="bottom")
    save(fig, "06_perbandingan_area_forecasting.png")


# ------------------------------------------------------------------ 07 perbandingan clustering
def fig_cluster_comparison(comp, details, tsum):
    models = list(comp["model"])
    colors = ["#0072B2", "#D55E00", "#009E73"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("(7) Perbandingan Hasil Clustering: DBSCAN, ST-DBSCAN, dan HDBSCAN", fontsize=13, weight="bold",
                 x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.935, f"Dataset yang sama (n = {idn(int(comp.n_clustered[0] + comp.n_noise[0]))} kejadian); parameter awal laporan UTS",
             fontsize=9, color="#4a5560", ha="left")

    ax = axes[0, 0]
    bars = ax.bar(models, comp["n_clusters"], color=colors, width=0.55)
    ax.bar_label(bars, labels=[idn(v) for v in comp["n_clusters"]], padding=3, fontsize=9)
    ax.set_title("(a) Jumlah cluster", loc="left", weight="bold")
    ax.set_ylim(0, comp["n_clusters"].max() * 1.15)

    ax = axes[0, 1]
    tot = comp["n_clustered"] + comp["n_noise"]
    ax.bar(models, comp["n_clustered"] / tot * 100, color=colors, width=0.55, label="Ber-cluster")
    ax.bar(models, comp["n_noise"] / tot * 100, bottom=comp["n_clustered"] / tot * 100, color=C_NOISE, width=0.55, label="Noise")
    for i, r in comp.iterrows():
        cl = r.n_clustered / tot[i] * 100
        ax.text(i, cl / 2 if cl > 12 else cl + 3, f"{idn(cl, 1)}%\n({idn(r.n_clustered)})", ha="center", va="center",
                fontsize=8.5, color="white" if cl > 12 else "black", weight="bold")
        ax.text(i, 100 - (100 - cl) / 2 if 100 - cl > 12 else 103, f"{idn(r.noise_pct, 1)}%\n({idn(r.n_noise)})",
                ha="center", va="center" if 100 - cl > 12 else "bottom", fontsize=8.5)
    ax.set_title("(b) Komposisi event: ber-cluster vs noise (%)", loc="left", weight="bold")
    ax.set_ylim(0, 112)
    ax.legend(handles=[Patch(color="#7a7a7a", label="Ber-cluster (warna model)"), Patch(color=C_NOISE, label="Noise")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    ax = axes[1, 0]
    for i, m in enumerate(models):
        s = details[details["model"] == m]["n_events"]
        ax.plot([i, i], [s.min(), s.max()], color=colors[i], lw=2.2, zorder=2)
        ax.scatter([i, i], [s.min(), s.max()], marker="_", s=420, color=colors[i], zorder=3, linewidths=2)
        ax.scatter([i], [s.median()], marker="o", s=55, color="white", edgecolors=colors[i], linewidths=1.8, zorder=4)
        ax.text(i + 0.12, s.max(), f"maks {idn(s.max())}", va="center", fontsize=8.5)
        if len(s) > 1:
            ax.text(i + 0.12, s.median() * 1.15, f"median {idn(s.median())}", va="bottom", fontsize=8.5)
            ax.text(i + 0.12, s.min() * 0.9, f"min {idn(s.min())}", va="top", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_xlim(-0.5, len(models) - 0.3)
    ax.set_ylim(2, 2e4)
    ax.yaxis.set_major_formatter(idn_fmt())
    ax.set_title("(c) Ukuran cluster (jumlah event, skala log)", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    bars = ax.bar(models, tsum["median_duration_days"], color=colors, width=0.55)
    ax.bar_label(bars, labels=[idn(v) + " hari" for v in tsum["median_duration_days"]], padding=3, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(10, tsum["median_duration_days"].max() * 4)
    ax.yaxis.set_major_formatter(idn_fmt())
    ax.axhline(cfg.ST_EPS_DAYS, color="#555555", ls=(0, (4, 3)), lw=1)
    ax.set_title(f"(d) Median durasi cluster (skala log)\ngaris putus = ambang waktu ST-DBSCAN ({cfg.ST_EPS_DAYS} hari)",
                 loc="left", weight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=9)
    fig.text(0.02, 0.012, "DBSCAN: satu cluster mencakup seluruh periode data (density chaining). Sumber: results/clustering/.",
             fontsize=7, color="#6b7785", ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    save(fig, "07_perbandingan_hasil_clustering.png")


# ------------------------------------------------------------------ 08 perbandingan forecasting
def fig_forecast_comparison(comp):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    methods = ["Random Forest", "DBSCAN\n(cluster training)", "HDBSCAN\n(cluster training)"]
    x = np.arange(len(comp))
    w = 0.36
    b1 = ax.bar(x - w / 2, comp["hit_rate_pct"], w, color=C_HIT, label="Hit rate (% kejadian M ≥ 4,5 uji yang tertangkap)")
    b2 = ax.bar(x + w / 2, comp["alarm_area_pct"], w, color=C_AREA, label="Luas area ditandai (% sel-tahun uji)")
    ax.bar_label(b1, labels=[f"{idn(v, 2)}%" for v in comp["hit_rate_pct"]], padding=3, fontsize=9, weight="bold")
    ax.bar_label(b2, labels=[f"{idn(v, 2)}%" for v in comp["alarm_area_pct"]], padding=3, fontsize=9, weight="bold")
    for i, r in comp.iterrows():
        ax.text(i - w / 2, 3, f"{idn(r.events_hit)}/{idn(r.events_total)}\nkejadian", ha="center", va="bottom",
                fontsize=7.5, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 118)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.suptitle("(8) Perbandingan Forecasting: Hit Rate dan Luas Area yang Ditandai", fontsize=13, weight="bold",
                 x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.915, f"Periode uji {cfg.TEST_START[:4]}–akhir data; target gempa M ≥ {idn(cfg.TARGET_MAG, 1)}; "
                          f"grid {idn(cfg.GRID_DEG, 1)}°; threshold RF = {idn(cfg.RF_THRESHOLD, 1)}",
             fontsize=9, color="#4a5560", ha="left")
    fig.text(0.02, 0.012, "Hit rate dibaca bersama luas area: hit rate tinggi pada area sangat luas kurang informatif.",
             fontsize=7.5, color="#6b7785", ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.91))
    save(fig, "08_perbandingan_forecasting.png")


# ------------------------------------------------------------------ main
def main():
    events = load_events(cfg.PROCESSED_CSV)
    fig_distribution(events)

    clustered = load_events(cfg.CLUSTERED_CSV)
    comp = pd.read_csv(cfg.CLUSTER_COMPARISON_CSV).set_index("model", drop=False)
    params = {"DBSCAN": f"eps = {cfg.DBSCAN_EPS_KM} km, min_samples = {cfg.DBSCAN_MIN_SAMPLES}",
              "ST-DBSCAN": f"eps = {cfg.ST_EPS_KM} km, Δt ≤ {cfg.ST_EPS_DAYS} hari, min_samples = {cfg.ST_MIN_SAMPLES}",
              "HDBSCAN": f"min_cluster_size = {cfg.HDBSCAN_MIN_CLUSTER_SIZE}, min_samples = {cfg.HDBSCAN_MIN_SAMPLES}"}
    files = {"DBSCAN": ("02_hasil_dbscan.png", 2), "ST-DBSCAN": ("03_hasil_st_dbscan.png", 3),
             "HDBSCAN": ("04_hasil_hdbscan.png", 4)}
    for model, col in MODELS.items():
        row = comp.loc[model]
        # pemeriksaan konsistensi: jumlah cluster/noise pada CSV hasil = pada kolom label
        lab = clustered[col]
        assert row.n_noise == (lab == -1).sum() and row.n_clusters == lab[lab != -1].nunique(), model
        fig_cluster(clustered, model, col, row, params[model], *files[model])

    cells = pd.read_csv(cfg.ALARM_CELLS_CSV)
    fcomp = pd.read_csv(cfg.FORECAST_COMPARISON_CSV)
    test_events = test_events_m45(events)
    assert len(test_events) == int(fcomp["events_total"].iloc[0]), "jumlah kejadian uji tidak cocok dengan hasil forecasting"
    pred = pd.read_csv(cfg.RF_PREDICTIONS_CSV)
    fig_rf(cells, test_events, (int(pred["year"].min()), int(pred["year"].max())))
    fig_forecast_areas(cells, test_events, fcomp)
    fig_cluster_comparison(comp.reset_index(drop=True), pd.read_csv(cfg.CLUSTER_DETAILS_CSV),
                           pd.read_csv(cfg.CLUSTER_TIME_SUMMARY_CSV))
    fig_forecast_comparison(fcomp)


if __name__ == "__main__":
    main()
