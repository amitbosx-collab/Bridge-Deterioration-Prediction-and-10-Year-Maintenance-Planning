"""Exploratory Data Analysis (EDA) for Georgia NBI Historical Data (1992-2022).

Produces statistical summaries and all required visualizations in outputs/eda/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_OUTPUT_DIR, RAW_DATA_DIR
from src.fhwa_codes import CONDITION_RATING_LABELS, DESIGN_TYPE_MAP, MATERIAL_FAMILY_MAP, MATERIAL_KIND_MAP

sns.set_theme(style="whitegrid", context="notebook")

CORE_COLUMNS = [
    "STATE_CODE_001",
    "STRUCTURE_NUMBER_008",
    "RECORD_TYPE_005A",
    "COUNTY_CODE_003",
    "MAINTENANCE_021",
    "OWNER_022",
    "FUNCTIONAL_CLASS_026",
    "YEAR_BUILT_027",
    "ADT_029",
    "YEAR_ADT_030",
    "OPEN_CLOSED_POSTED_041",
    "SERVICE_ON_042A",
    "SERVICE_UND_042B",
    "STRUCTURE_KIND_043A",
    "STRUCTURE_TYPE_043B",
    "MAIN_UNIT_SPANS_045",
    "MAX_SPAN_LEN_MT_048",
    "STRUCTURE_LEN_MT_049",
    "ROADWAY_WIDTH_MT_051",
    "DECK_WIDTH_MT_052",
    "DECK_COND_058",
    "SUPERSTRUCTURE_COND_059",
    "SUBSTRUCTURE_COND_060",
    "CHANNEL_COND_061",
    "CULVERT_COND_062",
    "DATE_OF_INSPECT_090",
    "INSPECT_FREQ_MONTHS_091",
    "HIGHWAY_SYSTEM_104",
    "YEAR_RECONSTRUCTED_106",
    "DECK_STRUCTURE_TYPE_107",
    "PERCENT_ADT_TRUCK_109",
    "LAT_016",
    "LONG_017",
]


def load_raw_georgia_nbi(use_core_cols: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Load all annual Georgia NBI delimited files from data/raw/fhwa_ga/ without altering raw files."""
    ga_dir = RAW_DATA_DIR / "fhwa_ga"
    files = sorted(ga_dir.glob("GA*_*.txt"))
    if not files:
        raise FileNotFoundError(f"No Georgia NBI files found in {ga_dir}. Run data_download.py first.")

    frames: List[pd.DataFrame] = []
    schema_info: Dict[int, Dict] = {}

    for path in files:
        m = re.search(r"_(\d{4})\.txt$", path.name)
        if not m:
            continue
        file_year = int(m.group(1))
        header_cols = [c.strip() for c in pd.read_csv(path, nrows=0, encoding="latin-1").columns]
        if use_core_cols:
            cols_to_read = [c for c in CORE_COLUMNS if c in header_cols]
        else:
            cols_to_read = header_cols

        df_yr = pd.read_csv(
            path,
            usecols=cols_to_read,
            dtype=str,
            low_memory=False,
            encoding="latin-1",
            on_bad_lines="skip",
        )
        df_yr.columns = [c.strip() for c in df_yr.columns]
        df_yr["NBI_FILE_YEAR"] = file_year
        schema_info[file_year] = {
            "rows": int(len(df_yr)),
            "total_columns_in_file": len(header_cols),
            "loaded_columns": len(df_yr.columns),
        }
        frames.append(df_yr)

    combined = pd.concat(frames, ignore_index=True)
    return combined, schema_info


def _parse_inspection_year(val: object) -> float:
    """Parse FHWA Item 90 (MMYY) into a 4-digit year."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s or not s.isdigit():
        return np.nan
    s = s.zfill(4)
    if len(s) != 4:
        return np.nan
    mm = int(s[:2])
    yy = int(s[2:])
    if mm < 1 or mm > 12:
        return np.nan
    return float(1900 + yy if yy >= 50 else 2000 + yy)


def _parse_rating(series: pd.Series) -> pd.Series:
    """Convert raw NBI rating characters to numeric (keeping NaN for N/blank/invalid)."""
    cleaned = series.astype(str).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def run_eda() -> Dict:
    """Execute full exploratory data analysis and save charts and summaries in outputs/eda/."""
    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading raw Georgia NBI files (1992-2022)...", flush=True)
    df, schema_info = load_raw_georgia_nbi(use_core_cols=True)

    # Parse key numeric & diagnostic fields (without modifying raw files on disk)
    df["STRUCTURE_ID_CLEAN"] = df["STRUCTURE_NUMBER_008"].astype(str).str.strip()
    df["INSPECT_YEAR"] = df["DATE_OF_INSPECT_090"].apply(_parse_inspection_year)
    df["YEAR_BUILT_NUM"] = pd.to_numeric(df["YEAR_BUILT_027"], errors="coerce")
    df["YEAR_RECON_NUM"] = pd.to_numeric(df["YEAR_RECONSTRUCTED_106"], errors="coerce")
    df["ADT_NUM"] = pd.to_numeric(df["ADT_029"], errors="coerce")
    df["LEN_MT_NUM"] = pd.to_numeric(df["STRUCTURE_LEN_MT_049"], errors="coerce")
    df["DECK_W_MT_NUM"] = pd.to_numeric(df["DECK_WIDTH_MT_052"], errors="coerce")
    df["KIND_43A_NUM"] = pd.to_numeric(df["STRUCTURE_KIND_043A"], errors="coerce")
    df["TYPE_43B_NUM"] = pd.to_numeric(df["STRUCTURE_TYPE_043B"], errors="coerce")

    for col in ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]:
        df[f"{col}_NUM"] = _parse_rating(df[col])

    # Identify invalid condition values (non-N, non-empty, outside 0-9)
    invalid_counts = {}
    for col in ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]:
        raw_s = df[col].fillna("").astype(str).str.strip()
        num_s = df[f"{col}_NUM"]
        non_na_mask = ~raw_s.isin(["", "N", "n", "NA", "nan", "None"])
        invalid_mask = non_na_mask & (num_s.isna() | (num_s < 0) | (num_s > 9))
        invalid_vals = raw_s[invalid_mask].value_counts().head(10).to_dict()
        invalid_counts[col] = {
            "count": int(invalid_mask.sum()),
            "n_count": int(raw_s.isin(["N", "n"]).sum()),
            "blank_count": int(raw_s.isin(["", "nan", "None", "NA"]).sum()),
            "sample_invalid_values": invalid_vals,
        }

    # Bridge age based on NBI_FILE_YEAR - YEAR_BUILT_NUM
    df["AGE_FILE_YR"] = df["NBI_FILE_YEAR"] - df["YEAR_BUILT_NUM"]

    # Lowest component condition rating (for bridges with numeric ratings in 0-9)
    valid_comp = df[["DECK_COND_058_NUM", "SUPERSTRUCTURE_COND_059_NUM", "SUBSTRUCTURE_COND_060_NUM"]].where(
        lambda x: (x >= 0) & (x <= 9)
    )
    df["LOWEST_RATING"] = valid_comp.min(axis=1)

    # Duplicate checks
    exact_dup_rows = int(df.duplicated().sum())
    id_fileyr_dups = int(df.duplicated(subset=["STRUCTURE_ID_CLEAN", "NBI_FILE_YEAR"]).sum())
    id_inspyr_dups = int(
        df.dropna(subset=["INSPECT_YEAR"]).duplicated(subset=["STRUCTURE_ID_CLEAN", "INSPECT_YEAR"]).sum()
    )

    # Missing value summary across core raw columns
    avail_core = [c for c in CORE_COLUMNS if c in df.columns]
    raw_missing_pct = pd.Series(
        {
            c: (df[c].isna() | (df[c].astype(str).str.strip().isin(["", "nan", "None"]))).mean() * 100
            for c in avail_core
        }
    )
    missing_df = pd.DataFrame(
        {
            "column": raw_missing_pct.index,
            "missing_or_blank_pct": raw_missing_pct.values.round(2),
            "dtype": [str(df[c].dtype) for c in raw_missing_pct.index],
        }
    ).sort_values("missing_or_blank_pct", ascending=False)
    missing_df.to_csv(EDA_OUTPUT_DIR / "missing_values_summary.csv", index=False)

    # Statistical summary for numeric fields
    num_summary_cols = ["YEAR_BUILT_NUM", "AGE_FILE_YR", "ADT_NUM", "LEN_MT_NUM", "DECK_W_MT_NUM",
                        "DECK_COND_058_NUM", "SUPERSTRUCTURE_COND_059_NUM", "SUBSTRUCTURE_COND_060_NUM",
                        "CULVERT_COND_062_NUM", "LOWEST_RATING", "INSPECT_YEAR"]
    stats_df = df[num_summary_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.round(3)
    stats_df.to_csv(EDA_OUTPUT_DIR / "numeric_summary_statistics.csv")

    # Material and Design summaries
    df["MATERIAL_NAME"] = df["KIND_43A_NUM"].map(MATERIAL_KIND_MAP).fillna("Unknown")
    df["MATERIAL_FAMILY"] = df["KIND_43A_NUM"].map(MATERIAL_FAMILY_MAP).fillna("Other/Unknown")
    df["DESIGN_NAME"] = df["TYPE_43B_NUM"].map(DESIGN_TYPE_MAP).fillna("Unknown")
    df["IS_CULVERT"] = df["TYPE_43B_NUM"] == 19

    # ---------------- VISUALIZATIONS ----------------
    # 1. Distribution of bridge condition ratings (Deck, Super, Sub, Lowest)
    fig, ax = plt.subplots(figsize=(10, 5))
    rating_counts = pd.DataFrame({
        "Deck (058)": valid_comp["DECK_COND_058_NUM"].value_counts().sort_index(),
        "Superstructure (059)": valid_comp["SUPERSTRUCTURE_COND_059_NUM"].value_counts().sort_index(),
        "Substructure (060)": valid_comp["SUBSTRUCTURE_COND_060_NUM"].value_counts().sort_index(),
        "Lowest Component": df["LOWEST_RATING"].value_counts().sort_index(),
    }).fillna(0)
    rating_counts.plot(kind="bar", ax=ax, width=0.8)
    ax.axvline(x=4.5, color="red", linestyle="--", linewidth=1.5, label="Poor Threshold (<= 4)")
    ax.set_title("Distribution of Bridge Condition Ratings (Georgia NBI, 1992-2022)", fontsize=13, fontweight="bold")
    ax.set_xlabel("FHWA Condition Rating (0 = Failed, 9 = Excellent)")
    ax.set_ylabel("Number of Inspection Records")
    ax.legend()
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "01_condition_rating_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Bridge age distribution
    valid_age = df["AGE_FILE_YR"].dropna()
    valid_age = valid_age[(valid_age >= 0) & (valid_age <= 150)]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(valid_age, bins=40, kde=True, color="#2a6f97", ax=ax)
    ax.axvline(valid_age.median(), color="crimson", linestyle="--", label=f"Median Age: {valid_age.median():.0f} yrs")
    ax.set_title("Bridge Age Distribution Across Historical Records (0-150 yrs)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Bridge Age at Submission Year (Years)")
    ax.set_ylabel("Record Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "02_bridge_age_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Distribution of traffic values (ADT)
    valid_adt = df["ADT_NUM"].dropna()
    valid_adt_pos = valid_adt[valid_adt > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(valid_adt_pos.clip(upper=valid_adt_pos.quantile(0.99)), bins=40, color="#2b9348", ax=axes[0])
    axes[0].set_title("ADT Distribution (Clipped at 99th Percentile)")
    axes[0].set_xlabel("Average Daily Traffic (Vehicles/Day)")
    axes[0].set_ylabel("Record Count")
    sns.histplot(np.log10(valid_adt_pos), bins=40, color="#55a630", ax=axes[1])
    axes[1].set_title("Log10(ADT) Distribution (ADT > 0)")
    axes[1].set_xlabel("log10(ADT)")
    axes[1].set_ylabel("Record Count")
    fig.suptitle("Traffic Volume (ADT) Distribution in Georgia NBI", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "03_traffic_adt_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Missing-value heatmap across submission years for key columns
    key_missing_cols = [
        "STRUCTURE_NUMBER_008", "YEAR_BUILT_027", "ADT_029", "STRUCTURE_KIND_043A",
        "STRUCTURE_TYPE_043B", "STRUCTURE_LEN_MT_049", "DECK_WIDTH_MT_052",
        "DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060",
        "CULVERT_COND_062", "DATE_OF_INSPECT_090", "YEAR_RECONSTRUCTED_106",
        "PERCENT_ADT_TRUCK_109", "HIGHWAY_SYSTEM_104",
    ]
    miss_by_yr = pd.DataFrame(index=sorted(df["NBI_FILE_YEAR"].unique()))
    for c in key_missing_cols:
        is_miss = df[c].isna() | (df[c].astype(str).str.strip().isin(["", "N", "n"]))
        miss_by_yr[c] = is_miss.groupby(df["NBI_FILE_YEAR"]).mean() * 100.0
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(miss_by_yr.T, cmap="YlOrRd", vmin=0, vmax=100, cbar_kws={"label": "Missing / Blank / N (%)"}, ax=ax)
    ax.set_title("Missing, Blank, or 'N' Rate (%) by Submission Year & Key NBI Fields", fontsize=13, fontweight="bold")
    ax.set_xlabel("NBI Submission Year")
    ax.set_ylabel("NBI Field")
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "04_missing_value_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Condition rating trends over time
    trend = df.groupby("NBI_FILE_YEAR")[
        ["DECK_COND_058_NUM", "SUPERSTRUCTURE_COND_059_NUM", "SUBSTRUCTURE_COND_060_NUM", "LOWEST_RATING"]
    ].mean()
    poor_share = (df["LOWEST_RATING"] <= 4).groupby(df["NBI_FILE_YEAR"]).mean() * 100.0
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    trend.rename(columns={
        "DECK_COND_058_NUM": "Deck (058)",
        "SUPERSTRUCTURE_COND_059_NUM": "Superstructure (059)",
        "SUBSTRUCTURE_COND_060_NUM": "Substructure (060)",
        "LOWEST_RATING": "Lowest Component",
    }).plot(ax=axes[0], marker="o", markersize=4)
    axes[0].set_title("Mean Bridge Condition Ratings Over Time (Non-Culvert Bridges)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Mean Rating (0-9)")
    axes[0].legend(loc="best")
    axes[1].plot(poor_share.index, poor_share.values, color="crimson", marker="s", markersize=4)
    axes[1].set_title("Share of Bridges Rated Poor (Lowest Rating <= 4) Over Time", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("% Poor Bridges")
    axes[1].set_xlabel("NBI Submission Year")
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "05_condition_trends_over_time.png", dpi=150)
    plt.close(fig)

    # 6. Distribution of bridge materials
    latest_yr = df["NBI_FILE_YEAR"].max()
    mat_counts = df[df["NBI_FILE_YEAR"] == latest_yr]["MATERIAL_NAME"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=mat_counts.values, y=mat_counts.index, palette="viridis", hue=mat_counts.index, legend=False, ax=ax)
    ax.set_title(f"Distribution of Bridge Materials in Georgia ({latest_yr} Inventory)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Structures")
    ax.set_ylabel("FHWA Item 43A Material Type")
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "06_bridge_materials_distribution.png", dpi=150)
    plt.close(fig)

    # 7. Number of bridges inspected per year (by actual Item 90 Inspection Year and by NBI File Year)
    file_yr_counts = df.groupby("NBI_FILE_YEAR")["STRUCTURE_ID_CLEAN"].nunique()
    insp_yr_counts = df[(df["INSPECT_YEAR"] >= 1985) & (df["INSPECT_YEAR"] <= 2023)].groupby("INSPECT_YEAR")["STRUCTURE_ID_CLEAN"].nunique()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(file_yr_counts.index, file_yr_counts.values, label="Unique Structures in Annual NBI File", marker="o", linewidth=2)
    ax.bar(insp_yr_counts.index, insp_yr_counts.values, alpha=0.55, color="#4ea8de", label="Unique Structures with Item 90 Inspection in Year")
    ax.set_title("Georgia Structures in NBI Files vs. Actual Inspection Year (Item 90)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Unique Structures")
    ax.legend()
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "07_bridges_inspected_per_year.png", dpi=150)
    plt.close(fig)

    # 8. Deck, superstructure, and substructure rating comparisons
    comp_df = valid_comp.rename(columns={
        "DECK_COND_058_NUM": "Deck",
        "SUPERSTRUCTURE_COND_059_NUM": "Superstructure",
        "SUBSTRUCTURE_COND_060_NUM": "Substructure",
    }).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=comp_df, palette="Set2", ax=axes[0])
    axes[0].set_title("Component Rating Spread Comparison")
    axes[0].set_ylabel("Condition Rating (0-9)")
    corr = comp_df.corr()
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, ax=axes[1])
    axes[1].set_title("Component Rating Correlation Matrix")
    fig.suptitle("Deck vs. Superstructure vs. Substructure Condition Ratings", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EDA_OUTPUT_DIR / "08_component_rating_comparison.png", dpi=150)
    plt.close(fig)

    # Save structured EDA report
    eda_summary = {
        "total_rows": int(len(df)),
        "total_columns_loaded": int(len(df.columns)),
        "unique_structures_raw_stripped": int(df["STRUCTURE_ID_CLEAN"].nunique()),
        "nbi_file_years": [int(df["NBI_FILE_YEAR"].min()), int(df["NBI_FILE_YEAR"].max())],
        "num_file_years": int(df["NBI_FILE_YEAR"].nunique()),
        "exact_duplicate_rows": exact_dup_rows,
        "duplicate_structure_file_year": id_fileyr_dups,
        "duplicate_structure_inspect_year": id_inspyr_dups,
        "culvert_records_pct": round(float(df["IS_CULVERT"].mean() * 100), 2),
        "invalid_rating_diagnostics": invalid_counts,
        "latest_year": int(latest_yr),
        "latest_year_material_counts": {str(k): int(v) for k, v in mat_counts.items()},
        "age_median_years": round(float(valid_age.median()), 2),
        "adt_median": round(float(valid_adt.median()), 2),
        "poor_records_pct_non_culvert": round(float((df["LOWEST_RATING"].dropna() <= 4).mean() * 100), 2),
    }
    (EDA_OUTPUT_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    print(f"EDA complete! Total rows={len(df):,}, Unique IDs={df['STRUCTURE_ID_CLEAN'].nunique():,}", flush=True)
    return eda_summary


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))
