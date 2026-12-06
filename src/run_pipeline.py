"""End-to-end pipeline runner for the Bridge Deterioration & 10-Year Repair Planning project."""

from __future__ import annotations

import argparse

from src.data_download import download_all_georgia_nbi, inspect_raw_files
from src.eda import run_eda
from src.data_cleaning import clean_georgia_nbi
from src.preprocessing import run_bridge_type_selection_and_filter
from src.model_evaluation import run_validation_and_generate_charts
from src.maintenance_optimization import run_maintenance_optimization
from src.visualization import generate_maintenance_charts


def main(skip_download: bool = False) -> None:
    if not skip_download:
        downloaded = download_all_georgia_nbi(1992, 2022)
        inspect_raw_files(downloaded)
    else:
        inspect_raw_files()

    run_eda()
    clean_georgia_nbi()
    run_bridge_type_selection_and_filter()
    run_validation_and_generate_charts()
    run_maintenance_optimization()
    generate_maintenance_charts()
    print("\nAll pipeline stages completed successfully!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full Bridge Deterioration & Maintenance Planning pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded files in data/raw/fhwa_ga/")
    args = parser.parse_args()
    main(skip_download=args.skip_download)
