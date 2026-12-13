"""Menjalankan pipeline dari root workspace UTS AI, dari direktori mana pun:

    python main.py --list
    python main.py --steps boundary
    python main.py --steps filter cluster forecast visualize
    python main.py                      # semua tahap berurutan
"""
import argparse
import importlib

STEPS = {
    "boundary": "src.collection.prepare_boundary",        # salin boundary 6 provinsi (untuk peta)
    "filter": "src.preprocessing.filter_global_to_java",  # dataset global -> dataset Jawa
    "cluster": "src.clustering.run_clustering",           # DBSCAN, ST-DBSCAN, HDBSCAN
    "forecast": "src.forecasting.random_forest",          # Random Forest + hit rate
    "visualize": "src.visualization.make_figures",        # peta dan grafik
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline UTS AI: clustering & forecasting gempa Jawa")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--list", action="store_true", help="tampilkan daftar tahap")
    args = parser.parse_args()
    if args.list:
        for name, module in STEPS.items():
            print(f"{name:10s} -> {module}")
        return
    for name in args.steps:
        print(f"\n===== {name} =====")
        importlib.import_module(STEPS[name]).main()


if __name__ == "__main__":
    main()
