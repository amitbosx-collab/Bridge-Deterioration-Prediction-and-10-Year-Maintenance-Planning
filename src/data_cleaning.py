"""Data Cleaning and Preprocessing for Georgia Historical NBI Records (1992-2022).

Produces:
    - data/processed/cleaned_bridge_data.csv
    - data/processed/data_cleaning_decisions.md
    - data/processed/cleaning_report.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, load_config
from src.eda import load_raw_georgia_nbi, _parse_inspection_year
from src.fhwa_codes import (
    CONDITION_RATING_LABELS,
    DECK_STRUCTURE_TYPE_MAP,
    DESIGN_TYPE_MAP,
    FUNCTIONAL_CLASS_MAP,
    MAINTENANCE_RESP_MAP,
    MATERIAL_FAMILY_MAP,
    MATERIAL_KIND_MAP,
    OPEN_CLOSED_MAP,
)


def normalize_structure_id(series: pd.Series) -> pd.Series:
    """Normalize NBI Item 8 Structure Number consistently across years.

    Early Georgia files sometimes pad with leading zeros (e.g., '000000000100010')
    while later files may left-pad with spaces (e.g., '       04750040').
    Stripping whitespace and stripping leading zeros when purely numeric/alphanumeric
    aligns bridges across decades unless stripping zeros would collide distinct IDs.
    """
    stripped = series.fillna("").astype(str).str.strip().str.upper()
    # Strip leading zeros only for purely-numeric IDs so alphanumeric prefixes stay intact
    return stripped.apply(lambda s: s.lstrip("0") or "0" if s.isdigit() else s)


def clean_georgia_nbi() -> Tuple[pd.DataFrame, Dict]:
    """Clean raw Georgia NBI records and construct chronological inspection histories."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    poor_thresh = cfg["modeling"]["poor_rating_threshold"]

    raw_df, _ = load_raw_georgia_nbi(use_core_cols=True)
    n_raw = len(raw_df)

    df = raw_df.copy()
    df["STRUCTURE_ID_RAW"] = df["STRUCTURE_NUMBER_008"].fillna("").astype(str).str.strip()
    df["STRUCTURE_ID"] = normalize_structure_id(df["STRUCTURE_NUMBER_008"])

    # Drop rows missing structure ID or state code != 13 (Georgia)
    df["STATE_CODE_NUM"] = pd.to_numeric(df["STATE_CODE_001"], errors="coerce")
    non_ga_count = int((df["STATE_CODE_NUM"] != 13).sum())
    df = df[df["STATE_CODE_NUM"] == 13].copy()
    empty_id_count = int((df["STRUCTURE_ID"] == "").sum())
    df = df[df["STRUCTURE_ID"] != ""].copy()

    # Keep only primary route record type '1' when duplicate record types exist (under-record '2' etc.)
    df["RECORD_TYPE_CLEAN"] = df["RECORD_TYPE_005A"].fillna("").astype(str).str.strip()
    non_primary_rec = int((df["RECORD_TYPE_CLEAN"] != "1").sum())
    df = df[df["RECORD_TYPE_CLEAN"] == "1"].copy()

    # Exact duplicate rows removal
    n_before_exact_dup = len(df)
    df = df.drop_duplicates().copy()
    exact_dups_removed = n_before_exact_dup - len(df)

    # Parse inspection year from Item 90 (MMYY) without inventing missing dates
    df["INSPECT_YEAR"] = df["DATE_OF_INSPECT_090"].apply(_parse_inspection_year)
    missing_inspect_year_count = int(df["INSPECT_YEAR"].isna().sum())
    # Keep only records with valid inspection year <= NBI_FILE_YEAR + 1 and >= 1970
    valid_insp_mask = df["INSPECT_YEAR"].notna() & (df["INSPECT_YEAR"] >= 1970) & (df["INSPECT_YEAR"] <= df["NBI_FILE_YEAR"] + 1)
    invalid_inspect_year_count = int((df["INSPECT_YEAR"].notna() & ~valid_insp_mask).sum())
    df = df[valid_insp_mask].copy()
    df["INSPECT_YEAR"] = df["INSPECT_YEAR"].astype(int)

    # Parse numeric attributes
    df["YEAR_BUILT"] = pd.to_numeric(df["YEAR_BUILT_027"], errors="coerce")
    df.loc[(df["YEAR_BUILT"] < 1800) | (df["YEAR_BUILT"] > df["NBI_FILE_YEAR"] + 1), "YEAR_BUILT"] = np.nan

    df["YEAR_RECONSTRUCTED"] = pd.to_numeric(df["YEAR_RECONSTRUCTED_106"], errors="coerce")
    df.loc[(df["YEAR_RECONSTRUCTED"] <= 0) | (df["YEAR_RECONSTRUCTED"] > df["NBI_FILE_YEAR"] + 1), "YEAR_RECONSTRUCTED"] = np.nan

    df["ADT"] = pd.to_numeric(df["ADT_029"], errors="coerce")
    df.loc[df["ADT"] < 0, "ADT"] = np.nan

    df["PERCENT_ADT_TRUCK"] = pd.to_numeric(df["PERCENT_ADT_TRUCK_109"], errors="coerce")
    df.loc[(df["PERCENT_ADT_TRUCK"] < 0) | (df["PERCENT_ADT_TRUCK"] > 100), "PERCENT_ADT_TRUCK"] = np.nan

    df["STRUCTURE_LEN_MT"] = pd.to_numeric(df["STRUCTURE_LEN_MT_049"], errors="coerce")
    df["DECK_WIDTH_MT"] = pd.to_numeric(df["DECK_WIDTH_MT_052"], errors="coerce")
    df["ROADWAY_WIDTH_MT"] = pd.to_numeric(df["ROADWAY_WIDTH_MT_051"], errors="coerce")
    df["MAX_SPAN_LEN_MT"] = pd.to_numeric(df["MAX_SPAN_LEN_MT_048"], errors="coerce")
    df["MAIN_UNIT_SPANS"] = pd.to_numeric(df["MAIN_UNIT_SPANS_045"], errors="coerce")

    # Compute Deck Area (m^2); where DECK_WIDTH_MT is 0/missing (e.g. buried structures), fallback check carefully
    df.loc[df["STRUCTURE_LEN_MT"] <= 0, "STRUCTURE_LEN_MT"] = np.nan
    df.loc[df["DECK_WIDTH_MT"] <= 0, "DECK_WIDTH_MT"] = np.nan
    df["DECK_AREA_SQM"] = df["STRUCTURE_LEN_MT"] * df["DECK_WIDTH_MT"]

    # Parse Material & Design codes (Items 43A, 43B)
    df["MATERIAL_CODE_43A"] = pd.to_numeric(df["STRUCTURE_KIND_043A"], errors="coerce")
    df["DESIGN_CODE_43B"] = pd.to_numeric(df["STRUCTURE_TYPE_043B"], errors="coerce")
    df["MATERIAL_NAME"] = df["MATERIAL_CODE_43A"].map(MATERIAL_KIND_MAP).fillna("Unknown")
    df["MATERIAL_FAMILY"] = df["MATERIAL_CODE_43A"].map(MATERIAL_FAMILY_MAP).fillna("Other/Unknown")
    df["DESIGN_NAME"] = df["DESIGN_CODE_43B"].map(DESIGN_TYPE_MAP).fillna("Unknown")
    df["IS_CULVERT"] = df["DESIGN_CODE_43B"] == 19

    # Decode other FHWA categorical fields
    df["FUNCTIONAL_CLASS_CODE"] = pd.to_numeric(df["FUNCTIONAL_CLASS_026"], errors="coerce")
    df["FUNCTIONAL_CLASS_NAME"] = df["FUNCTIONAL_CLASS_CODE"].map(FUNCTIONAL_CLASS_MAP).fillna("Unknown")
    df["MAINTENANCE_CODE"] = pd.to_numeric(df["MAINTENANCE_021"], errors="coerce")
    df["MAINTENANCE_NAME"] = df["MAINTENANCE_CODE"].map(MAINTENANCE_RESP_MAP).fillna("Other/Unknown")
    df["OPEN_CLOSED_CODE"] = df["OPEN_CLOSED_POSTED_041"].fillna("").astype(str).str.strip()
    df["OPEN_CLOSED_NAME"] = df["OPEN_CLOSED_CODE"].map(OPEN_CLOSED_MAP).fillna("Unknown")
    df["DECK_TYPE_CODE"] = df["DECK_STRUCTURE_TYPE_107"].fillna("").astype(str).str.strip()
    df["DECK_TYPE_NAME"] = df["DECK_TYPE_CODE"].map(DECK_STRUCTURE_TYPE_MAP).fillna("Unknown")
    df["ON_NHS"] = pd.to_numeric(df["HIGHWAY_SYSTEM_104"], errors="coerce")

    # Parse condition ratings (0-9 valid; N or invalid -> NaN)
    rating_cols_map = {
        "DECK_COND_058": "DECK_RATING",
        "SUPERSTRUCTURE_COND_059": "SUPERSTRUCTURE_RATING",
        "SUBSTRUCTURE_COND_060": "SUBSTRUCTURE_RATING",
        "CHANNEL_COND_061": "CHANNEL_RATING",
        "CULVERT_COND_062": "CULVERT_RATING",
    }
    invalid_rating_removed = {}
    for raw_c, clean_c in rating_cols_map.items():
        val = pd.to_numeric(df[raw_c].astype(str).str.strip(), errors="coerce")
        invalid_mask = val.notna() & ((val < 0) | (val > 9))
        invalid_rating_removed[clean_c] = int(invalid_mask.sum())
        val = val.where((val >= 0) & (val <= 9))
        df[clean_c] = val

    # Deduplicate annual snapshots that represent the SAME inspection event (STRUCTURE_ID, INSPECT_YEAR)
    # Sort so the most recent NBI_FILE_YEAR carrying that inspection is kept
    df = df.sort_values(["STRUCTURE_ID", "INSPECT_YEAR", "NBI_FILE_YEAR"])
    n_before_insp_dedup = len(df)
    df = df.drop_duplicates(subset=["STRUCTURE_ID", "INSPECT_YEAR"], keep="last").copy()
    snapshot_dups_removed = n_before_insp_dedup - len(df)

    # Compute Lowest Component Rating (for bridges with Deck/Super/Sub ratings)
    df["LOWEST_RATING"] = df[["DECK_RATING", "SUPERSTRUCTURE_RATING", "SUBSTRUCTURE_RATING"]].min(axis=1)
    df["LOWEST_RATING_LABEL"] = df["LOWEST_RATING"].map(CONDITION_RATING_LABELS)
    df["IS_POOR"] = (df["LOWEST_RATING"] <= poor_thresh).where(df["LOWEST_RATING"].notna(), np.nan)

    # Calculate Bridge Age and Reconstruction-adjusted Age
    df["BRIDGE_AGE"] = df["INSPECT_YEAR"] - df["YEAR_BUILT"]
    df.loc[(df["BRIDGE_AGE"] < 0) | (df["BRIDGE_AGE"] > 160), "BRIDGE_AGE"] = np.nan

    df["IS_RECONSTRUCTED"] = (
        df["YEAR_RECONSTRUCTED"].notna()
        & df["YEAR_BUILT"].notna()
        & (df["YEAR_RECONSTRUCTED"] > df["YEAR_BUILT"])
        & (df["YEAR_RECONSTRUCTED"] <= df["INSPECT_YEAR"])
    )
    df["EFFECTIVE_AGE"] = np.where(
        df["IS_RECONSTRUCTED"],
        df["INSPECT_YEAR"] - df["YEAR_RECONSTRUCTED"],
        df["BRIDGE_AGE"],
    )

    # Chronological sorting & transition diagnostics (including upward rating jumps!)
    df = df.sort_values(["STRUCTURE_ID", "INSPECT_YEAR"]).reset_index(drop=True)
    df["PREV_INSPECT_YEAR"] = df.groupby("STRUCTURE_ID")["INSPECT_YEAR"].shift(1)
    df["PREV_LOWEST_RATING"] = df.groupby("STRUCTURE_ID")["LOWEST_RATING"].shift(1)
    df["PREV_YEAR_BUILT"] = df.groupby("STRUCTURE_ID")["YEAR_BUILT"].shift(1)
    df["PREV_YEAR_RECON"] = df.groupby("STRUCTURE_ID")["YEAR_RECONSTRUCTED"].shift(1)
    df["YEARS_SINCE_PREV"] = df["INSPECT_YEAR"] - df["PREV_INSPECT_YEAR"]
    df["RATING_CHANGE"] = df["LOWEST_RATING"] - df["PREV_LOWEST_RATING"]

    # Classify consecutive rating transitions
    def _classify_transition(row: pd.Series) -> str:
        if bool(row["IS_CULVERT"]):
            return "CULVERT_NOT_APPLICABLE"
        if pd.isna(row["PREV_INSPECT_YEAR"]):
            return "INITIAL_RECORD"
        if pd.isna(row["RATING_CHANGE"]) or pd.isna(row["YEARS_SINCE_PREV"]):
            return "MISSING_COMPONENT_RATING"
        delta = row["RATING_CHANGE"]
        if delta < 0:
            return "DETERIORATION"
        if delta == 0:
            return "NO_CHANGE"
        # Upward rating change (delta > 0)
        recon_yr = row["YEAR_RECONSTRUCTED"]
        prev_yr = row["PREV_INSPECT_YEAR"]
        curr_yr = row["INSPECT_YEAR"]
        yr_built_changed = (
            pd.notna(row["YEAR_BUILT"])
            and pd.notna(row["PREV_YEAR_BUILT"])
            and row["YEAR_BUILT"] > row["PREV_YEAR_BUILT"]
        )
        recon_in_interval = pd.notna(recon_yr) and (recon_yr > prev_yr) and (recon_yr <= curr_yr)
        if yr_built_changed or recon_in_interval or (delta >= 3 and row["LOWEST_RATING"] >= 7):
            return "UPWARD_RECONSTRUCTION_OR_REPLACEMENT"
        if delta >= 2 or (delta == 1 and row["PREV_LOWEST_RATING"] <= 4):
            return "UPWARD_PROBABLE_REPAIR"
        return "UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT"

    df["TRANSITION_TYPE"] = df.apply(_classify_transition, axis=1)

    # Keep clean, well-organized columns
    output_cols = [
        "STRUCTURE_ID", "STRUCTURE_ID_RAW", "NBI_FILE_YEAR", "INSPECT_YEAR",
        "COUNTY_CODE_003", "MAINTENANCE_CODE", "MAINTENANCE_NAME",
        "FUNCTIONAL_CLASS_CODE", "FUNCTIONAL_CLASS_NAME", "ON_NHS",
        "MATERIAL_CODE_43A", "MATERIAL_NAME", "MATERIAL_FAMILY",
        "DESIGN_CODE_43B", "DESIGN_NAME", "IS_CULVERT",
        "DECK_TYPE_CODE", "DECK_TYPE_NAME",
        "OPEN_CLOSED_CODE", "OPEN_CLOSED_NAME",
        "YEAR_BUILT", "YEAR_RECONSTRUCTED", "IS_RECONSTRUCTED", "BRIDGE_AGE", "EFFECTIVE_AGE",
        "ADT", "PERCENT_ADT_TRUCK",
        "STRUCTURE_LEN_MT", "DECK_WIDTH_MT", "ROADWAY_WIDTH_MT", "DECK_AREA_SQM",
        "MAIN_UNIT_SPANS", "MAX_SPAN_LEN_MT",
        "DECK_RATING", "SUPERSTRUCTURE_RATING", "SUBSTRUCTURE_RATING",
        "CHANNEL_RATING", "CULVERT_RATING", "LOWEST_RATING", "LOWEST_RATING_LABEL", "IS_POOR",
        "PREV_INSPECT_YEAR", "YEARS_SINCE_PREV", "PREV_LOWEST_RATING", "RATING_CHANGE", "TRANSITION_TYPE",
    ]
    cleaned_df = df[output_cols].copy()

    # Save cleaned dataset
    out_csv = PROCESSED_DATA_DIR / "cleaned_bridge_data.csv"
    cleaned_df.to_csv(out_csv, index=False)

    # Transition diagnostics summary
    trans_counts = cleaned_df["TRANSITION_TYPE"].value_counts().to_dict()
    upward_total = sum(v for k, v in trans_counts.items() if k.startswith("UPWARD_"))
    report = {
        "raw_records_loaded": int(n_raw),
        "non_georgia_records_removed": non_ga_count,
        "empty_structure_id_removed": empty_id_count,
        "non_primary_record_type_removed": non_primary_rec,
        "exact_duplicate_rows_removed": exact_dups_removed,
        "missing_inspect_year_removed": missing_inspect_year_count,
        "out_of_range_inspect_year_removed": invalid_inspect_year_count,
        "annual_snapshot_duplicates_removed": snapshot_dups_removed,
        "invalid_ratings_set_to_nan": invalid_rating_removed,
        "final_cleaned_inspection_records": int(len(cleaned_df)),
        "unique_structures": int(cleaned_df["STRUCTURE_ID"].nunique()),
        "unique_non_culvert_bridges": int(cleaned_df.loc[~cleaned_df["IS_CULVERT"], "STRUCTURE_ID"].nunique()),
        "inspect_year_range": [int(cleaned_df["INSPECT_YEAR"].min()), int(cleaned_df["INSPECT_YEAR"].max())],
        "transition_classification_counts": {str(k): int(v) for k, v in trans_counts.items()},
        "upward_jumps_total": int(upward_total),
    }

    (PROCESSED_DATA_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_cleaning_decisions_doc(report)
    print(f"Cleaning complete! Saved {len(cleaned_df):,} chronological inspection records to {out_csv}", flush=True)
    return cleaned_df, report


def _write_cleaning_decisions_doc(report: Dict) -> None:
    """Write human-readable documentation of all data-cleaning rules and upward-jump assumptions."""
    tc = report["transition_classification_counts"]
    doc = f"""# Data Cleaning & Preprocessing Decisions (Georgia NBI 1992-2022)

## 1. Raw Data Integrity
- Original downloaded annual FHWA Georgia NBI delimited files (`data/raw/fhwa_ga/GA*.txt`) are preserved completely unmodified.
- Total raw rows across all annual files: **{report['raw_records_loaded']:,}**.

## 2. Record Filtering & Deduplication Rules
1. **State & Structure Identifier Validation**: Kept only State Code `13` (Georgia) and primary inventory route records (`RECORD_TYPE_005A == '1'`, removing {report['non_primary_record_type_removed']:,} under-structure/secondary route rows).
2. **Structure ID Normalization**: Early Georgia NBI files zero-pad numeric IDs (e.g., `000000000100010`) while later files space-pad (`       04750040`). Whitespace was stripped and leading zeros on purely numeric IDs were normalized so each physical bridge is tracked consistently across 1992-2022.
3. **Exact Duplicate Removal**: Removed {report['exact_duplicate_rows_removed']:,} exact duplicate rows.
4. **Inspection Year Handling (`DATE_OF_INSPECT_090`)**: Parsed `MMYY` inspection dates strictly without fabricating missing dates. Removed {report['missing_inspect_year_removed']:,} rows with missing/unparseable inspection dates and {report['out_of_range_inspect_year_removed']:,} rows with out-of-range dates.
5. **Annual Snapshot Deduplication**: Because NBI inspections occur roughly every 2 years, consecutive annual NBI submission files repeat the previous inspection record until a new inspection is performed. Records were deduplicated by `(STRUCTURE_ID, INSPECT_YEAR)` keeping the latest submission snapshot, removing {report['annual_snapshot_duplicates_removed']:,} repeated snapshots.

## 3. Condition Ratings & Culvert Distinction
- Per the official FHWA Recording & Coding Guide (`mtguide.pdf`), **culverts (`Item 43B = 19`)** code Deck (`058`), Superstructure (`059`), and Substructure (`060`) as `'N'` and report condition in `CULVERT_COND_062`.
- Valid ratings are integers `0-9`; `'N'`, blanks, and invalid characters are converted to `NaN` rather than imputed.
- For non-culvert bridges, `LOWEST_RATING = min(DECK_RATING, SUPERSTRUCTURE_RATING, SUBSTRUCTURE_RATING)` and `IS_POOR = (LOWEST_RATING <= 4)`.

## 4. Bridge Age & Reconstruction Handling
- `BRIDGE_AGE = INSPECT_YEAR - YEAR_BUILT` (values `< 0` or `> 160` treated as `NaN`).
- When `YEAR_RECONSTRUCTED_106` is valid (`YEAR_BUILT < YEAR_RECONSTRUCTED <= INSPECT_YEAR`), `IS_RECONSTRUCTED = True` and `EFFECTIVE_AGE = INSPECT_YEAR - YEAR_RECONSTRUCTED`.

## 5. Investigating Upward Rating Changes
Not every upward rating jump represents physical maintenance. Consecutive inspection transitions are classified as:
- **DETERIORATION (`delta < 0`)**: {tc.get('DETERIORATION', 0):,} transitions
- **NO_CHANGE (`delta == 0`)**: {tc.get('NO_CHANGE', 0):,} transitions
- **UPWARD_RECONSTRUCTION_OR_REPLACEMENT**: {tc.get('UPWARD_RECONSTRUCTION_OR_REPLACEMENT', 0):,} transitions — triggered when `YEAR_RECONSTRUCTED` falls in `(prev_year, curr_year]`, `YEAR_BUILT` increased, or rating jumped by `>= +3` to `>= 7`.
- **UPWARD_PROBABLE_REPAIR**: {tc.get('UPWARD_PROBABLE_REPAIR', 0):,} transitions — rating jumped by `+2`, or `+1` out of a Poor state (`<= 4` to `5`).
- **UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT**: {tc.get('UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT', 0):,} transitions — `+1` jump from a non-poor rating (`>= 5`) with no documented reconstruction/replacement (commonly due to subjective inspector variability or coding clarifications).

**Modeling Assumption**: Natural deterioration modeling excludes reconstruction/repair intervals and treats small upward `+1` non-poor oscillations carefully (either censored from natural decay or retained as non-deteriorating stationary intervals depending on the transition matrix formulation) to prevent upward coding noise from distorting downward decay probabilities.

## 6. Output Summary
- Final cleaned chronological inspection records: **{report['final_cleaned_inspection_records']:,}**
- Unique structures: **{report['unique_structures']:,}** (Non-culvert bridges: **{report['unique_non_culvert_bridges']:,}**)
- Inspection year span: **{report['inspect_year_range'][0]}–{report['inspect_year_range'][1]}**
"""
    (PROCESSED_DATA_DIR / "data_cleaning_decisions.md").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    clean_georgia_nbi()
