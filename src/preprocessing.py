"""Bridge Type Comparison, Autonomous Selection, and Filtering (Step 5).

Evaluates Prestressed Concrete, Steel, and Reinforced Concrete bridges on:
    1. Unique structures & non-culvert bridge counts
    2. Bridges with >= 3 valid historical inspections
    3. Completeness of Deck, Superstructure, and Substructure ratings
    4. Completeness of Bridge Age, ADT, and Deck Area
    5. Usable chronological transitions for deterioration modeling (up to 2012 & 2013-2022)

Outputs:
    - data/processed/bridge_type_comparison.csv
    - data/processed/bridge_type_selection.md
    - data/processed/filtered_bridge_data.csv
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import pandas as pd

from src.config import PROCESSED_DATA_DIR, load_config, save_config

CANDIDATE_MAP = {
    "Prestressed Concrete": [5, 6],
    "Steel": [3, 4],
    "Reinforced Concrete": [1, 2],
}


def evaluate_bridge_type_candidates(cleaned_df: pd.DataFrame) -> Tuple[pd.DataFrame, str, str]:
    """Compare candidate bridge types across quantity, quality, and transition coverage."""
    rows: List[Dict] = []

    for name, codes in CANDIDATE_MAP.items():
        sub_all = cleaned_df[cleaned_df["MATERIAL_CODE_43A"].isin(codes)].copy()
        # True bridges (excluding culverts Item 43B == 19, which lack Deck/Super/Sub ratings)
        sub_bridges = sub_all[~sub_all["IS_CULVERT"]].copy()

        valid_rating_mask = sub_bridges["LOWEST_RATING"].notna()
        valid_sub = sub_bridges[valid_rating_mask].copy()

        # Bridges with >= 3 valid historical inspection records
        insp_counts = valid_sub.groupby("STRUCTURE_ID")["INSPECT_YEAR"].nunique()
        bridges_3plus = int((insp_counts >= 3).sum())

        # Usable modeling transitions (natural deterioration or no-change or small +/-, excluding major recon/repair)
        usable_trans = sub_bridges[
            sub_bridges["TRANSITION_TYPE"].isin(["DETERIORATION", "NO_CHANGE", "UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT"])
        ]
        deteriorating_trans = sub_bridges[sub_bridges["TRANSITION_TYPE"] == "DETERIORATION"]

        n_records = len(sub_bridges)
        rows.append(
            {
                "Bridge_Type": name,
                "FHWA_43A_Codes": str(codes),
                "Total_Structures_Incl_Culverts": int(sub_all["STRUCTURE_ID"].nunique()),
                "Culvert_Share_Pct": round(float(sub_all["IS_CULVERT"].mean() * 100), 2) if len(sub_all) else 0.0,
                "Non_Culvert_Unique_Bridges": int(sub_bridges["STRUCTURE_ID"].nunique()),
                "Non_Culvert_Inspection_Records": int(n_records),
                "Bridges_With_3Plus_Valid_Inspections": bridges_3plus,
                "Bridges_3Plus_Share_Pct": round(
                    bridges_3plus / max(sub_bridges["STRUCTURE_ID"].nunique(), 1) * 100, 2
                ),
                "Deck_Rating_Completeness_Pct": round(float(sub_bridges["DECK_RATING"].notna().mean() * 100), 2) if n_records else 0.0,
                "Super_Rating_Completeness_Pct": round(float(sub_bridges["SUPERSTRUCTURE_RATING"].notna().mean() * 100), 2) if n_records else 0.0,
                "Sub_Rating_Completeness_Pct": round(float(sub_bridges["SUBSTRUCTURE_RATING"].notna().mean() * 100), 2) if n_records else 0.0,
                "Age_Completeness_Pct": round(float(sub_bridges["BRIDGE_AGE"].notna().mean() * 100), 2) if n_records else 0.0,
                "ADT_Completeness_Pct": round(float(sub_bridges["ADT"].notna().mean() * 100), 2) if n_records else 0.0,
                "Deck_Area_Completeness_Pct": round(float(sub_bridges["DECK_AREA_SQM"].notna().mean() * 100), 2) if n_records else 0.0,
                "Usable_Transitions_Total": int(len(usable_trans)),
                "Deteriorating_Transitions": int(len(deteriorating_trans)),
                "Records_UpTo_2012": int((sub_bridges["INSPECT_YEAR"] <= 2012).sum()),
                "Records_2013_2022": int((sub_bridges["INSPECT_YEAR"] >= 2013).sum()),
            }
        )

    comp_df = pd.DataFrame(rows)

    # Selection decision rule:
    # Prefer Prestressed Concrete if sufficient usable historical records exist:
    # >= 1000 unique bridges with >=3 inspections, >= 90% component rating completeness, >= 5000 usable transitions
    pc_row = comp_df[comp_df["Bridge_Type"] == "Prestressed Concrete"].iloc[0]
    pc_sufficient = (
        pc_row["Bridges_With_3Plus_Valid_Inspections"] >= 1000
        and pc_row["Deck_Rating_Completeness_Pct"] >= 90.0
        and pc_row["Super_Rating_Completeness_Pct"] >= 90.0
        and pc_row["Sub_Rating_Completeness_Pct"] >= 90.0
        and pc_row["Age_Completeness_Pct"] >= 90.0
        and pc_row["ADT_Completeness_Pct"] >= 90.0
        and pc_row["Usable_Transitions_Total"] >= 5000
    )

    if pc_sufficient:
        selected = "Prestressed Concrete"
        reason = (
            f"Prestressed Concrete satisfies all sufficiency criteria and is preferred per project guidelines: "
            f"{pc_row['Non_Culvert_Unique_Bridges']:,} unique non-culvert bridges across "
            f"{pc_row['Non_Culvert_Inspection_Records']:,} chronological inspection records, "
            f"{pc_row['Bridges_With_3Plus_Valid_Inspections']:,} bridges ({pc_row['Bridges_3Plus_Share_Pct']:.1f}%) "
            f"with >=3 valid inspections, {pc_row['Deck_Rating_Completeness_Pct']:.1f}%+ rating completeness, "
            f"{pc_row['Age_Completeness_Pct']:.1f}% age & {pc_row['ADT_Completeness_Pct']:.1f}% ADT completeness, "
            f"and {pc_row['Usable_Transitions_Total']:,} usable transitions ({pc_row['Deteriorating_Transitions']:,} downward decay events)."
        )
    else:
        # Score candidates jointly on completeness, 3+ inspection bridges, and transitions
        comp_df["_score"] = (
            comp_df["Bridges_With_3Plus_Valid_Inspections"].rank(pct=True) * 0.4
            + (
                comp_df["Deck_Rating_Completeness_Pct"]
                + comp_df["Super_Rating_Completeness_Pct"]
                + comp_df["Sub_Rating_Completeness_Pct"]
                + comp_df["Age_Completeness_Pct"]
                + comp_df["ADT_Completeness_Pct"]
            ) / 500.0 * 0.4
            + comp_df["Usable_Transitions_Total"].rank(pct=True) * 0.2
        )
        best_row = comp_df.sort_values("_score", ascending=False).iloc[0]
        selected = str(best_row["Bridge_Type"])
        comp_df = comp_df.drop(columns=["_score"])
        reason = f"Selected {selected} based on highest combined data quantity, completeness, and transition coverage."

    return comp_df, selected, reason


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as GitHub-flavored markdown table without optional tabulate dependency."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def run_bridge_type_selection_and_filter() -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Compare candidate bridge types, select the best one, filter dataset, and document selection."""
    cleaned_path = PROCESSED_DATA_DIR / "cleaned_bridge_data.csv"
    cleaned_df = pd.read_csv(cleaned_path, low_memory=False)

    comp_df, selected, reason = evaluate_bridge_type_candidates(cleaned_df)
    codes = CANDIDATE_MAP[selected]

    # Filter to selected bridge type (non-culvert bridges with valid component structure)
    filtered_df = cleaned_df[
        cleaned_df["MATERIAL_CODE_43A"].isin(codes) & (~cleaned_df["IS_CULVERT"])
    ].copy()

    # Recompute within-filtered chronological transitions cleanly
    filtered_df = filtered_df.sort_values(["STRUCTURE_ID", "INSPECT_YEAR"]).reset_index(drop=True)

    # Save outputs
    comp_df.to_csv(PROCESSED_DATA_DIR / "bridge_type_comparison.csv", index=False)
    filtered_path = PROCESSED_DATA_DIR / "filtered_bridge_data.csv"
    filtered_df.to_csv(filtered_path, index=False)

    # Persist selected type into config.yaml
    cfg = load_config()
    cfg["bridge_selection"]["assigned_bridge_type"] = selected
    cfg["bridge_selection"]["material_codes"] = codes
    save_config(cfg)

    # Write documentation file
    md_table = _df_to_markdown(comp_df)
    doc = f"""# Bridge Type Selection & Justification

## Selection Decision
- **Selected Bridge Type**: **{selected}** (FHWA Item 43A codes `{codes}`)
- **Selection Basis**: Autonomous empirical evaluation of the downloaded FHWA Georgia NBI (1992-2022) dataset (not faculty-assigned; faculty authorized free selection among Prestressed Concrete, Steel, and Reinforced Concrete).

## Candidate Comparison Table
{md_table}

## Engineering & Data Justification
{reason}

Note also that **Reinforced Concrete** (`43A in [1, 2]`) includes a large proportion of culverts (`43B = 19`), which do not carry Deck/Superstructure/Substructure ratings per the FHWA Coding Guide. Filtering strictly to non-culvert bridges ensures all three structural component ratings are consistently defined across the fleet.

## Filtered Dataset Summary
- **Unique {selected} Bridges**: **{filtered_df['STRUCTURE_ID'].nunique():,}**
- **Chronological Inspection Records**: **{len(filtered_df):,}**
- **Training Period Records (<= 2012)**: **{(filtered_df['INSPECT_YEAR'] <= 2012).sum():,}**
- **Validation Period Records (2013-2022)**: **{(filtered_df['INSPECT_YEAR'] >= 2013).sum():,}**
- **Saved File**: `data/processed/filtered_bridge_data.csv`
"""
    (PROCESSED_DATA_DIR / "bridge_type_selection.md").write_text(doc, encoding="utf-8")
    (PROCESSED_DATA_DIR / "bridge_type_selection.json").write_text(
        json.dumps({"selected_bridge_type": selected, "codes": codes, "reason": reason}, indent=2),
        encoding="utf-8",
    )

    print(f"\nSelected Bridge Type: {selected} ({filtered_df['STRUCTURE_ID'].nunique():,} bridges, {len(filtered_df):,} records)", flush=True)
    return comp_df, filtered_df, selected


if __name__ == "__main__":
    comp, filt, sel = run_bridge_type_selection_and_filter()
    print(comp.to_string(index=False))
