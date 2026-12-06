"""Generate README.md with verified project metrics, methodology, and under-5-command quickstart."""

from __future__ import annotations

import json
import pandas as pd

from src.config import (
    EDA_OUTPUT_DIR,
    EVAL_OUTPUT_DIR,
    PLAN_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    load_config,
)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def build_readme() -> None:
    cfg = load_config()
    sel_type = cfg["bridge_selection"]["assigned_bridge_type"]
    inv_df = pd.read_csv(RAW_DATA_DIR / "dataset_inventory.csv")
    eda_sum = json.loads((EDA_OUTPUT_DIR / "eda_summary.json").read_text())
    clean_rep = json.loads((PROCESSED_DATA_DIR / "cleaning_report.json").read_text())
    sel_comp = pd.read_csv(PROCESSED_DATA_DIR / "bridge_type_comparison.csv")
    sel_meta = json.loads((PROCESSED_DATA_DIR / "bridge_type_selection.json").read_text())
    eval_sum = json.loads((EVAL_OUTPUT_DIR / "evaluation_summary.json").read_text())
    opt_sum = json.loads((PLAN_OUTPUT_DIR / "optimization_summary.json").read_text())
    scen_df = pd.read_csv(PLAN_OUTPUT_DIR / "strategy_and_budget_comparison.csv")

    r87 = eval_sum["rating_8_to_7_analysis"]
    metrics_df = pd.DataFrame(eval_sum["fleet_distribution_metrics"])
    pair_m = eval_sum["individual_transition_metrics"]
    fleet_m = opt_sum["fleet_metadata"]
    costs_m = opt_sum["cost_assumptions_hypothetical_usd"]
    tc = clean_rep["transition_classification_counts"]

    comp_md = _df_to_markdown(sel_comp)
    metrics_md = _df_to_markdown(metrics_df)
    scen_md = _df_to_markdown(scen_df)

    readme = f"""# Bridge Deterioration Prediction and 10-Year Maintenance Planning

An end-to-end, reproducible AI/ML and Operations Research case study analyzing **Georgia Historical National Bridge Inventory (NBI) inspection records ({inv_df['year'].min()}–{inv_df['year'].max()})** to model structural deterioration and optimize a 10-year repair and replacement plan under annual budget constraints.

---

## 1. Problem Statement & Objectives

Highway bridges deteriorate gradually due to aging, traffic volume, material fatigue, and environmental exposure. Every bridge is inspected roughly every 2 years on **Deck (Item 58)**, **Superstructure (Item 59)**, and **Substructure (Item 60)** using the FHWA `0–9` scale (`9 = Excellent`, `0 = Failed`). A bridge is classified as **Poor** when its lowest component rating is `<= 4`.

This project answers five core engineering & decision questions:
1. **How do bridge condition ratings deteriorate over time?**
2. **What is the annual transition probability (e.g., Rating 8 → Rating 7) derived from ~2-year inspections?**
3. **How accurately can we forecast condition distributions out-of-time (train `<= 2012`, test `2013–2022`)?**
4. **How many bridges will become Poor in 10 years if no maintenance is performed?**
5. **Which bridges should be repaired or replaced each year within a strict annual budget?**

---

## 2. Dataset Source & Download Instructions

- **Source**: Official **FHWA National Bridge Inventory (NBI) Historical Delimited Archive** for **Georgia (FIPS 13)**:
  `https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm`
  *(Selected directly after the Kaggle NBI Georgia 1990–2022 link was unavailable; all raw files are stored unmodified in `data/raw/fhwa_ga/`.)*
- **Coding Guide**: Official FHWA *Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges* (`data/raw/docs/mtguide.pdf`).
- **Scope Loaded**: **{len(inv_df)} annual Georgia files** ({inv_df['year'].min()}–{inv_df['year'].max()}), totaling **{eda_sum['total_rows']:,} raw rows** across **134 NBI fields**.

---

## 3. Technologies Used

- **Data Engineering & EDA**: Python 3.13, Pandas, NumPy, Matplotlib, Seaborn
- **Deterioration Modeling**: SciPy (`scipy.linalg`, `scipy.optimize`), Scikit-learn (`StandardScaler`, `LogisticRegression`)
- **Maintenance Optimization**: SciPy HiGHS Binary Integer Linear Programming (`scipy.optimize.milp`)
- **Interactive Demo & Reporting**: Streamlit, Plotly, Jupyter Notebooks (`nbformat`/`nbconvert`), `python-pptx`

---

## 4. Project Structure

```text
bridge_deterioration_project/
├── config.yaml                         # Configurable bridge type, hypothetical USD costs & budgets
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                            # Unmodified FHWA Georgia NBI files & mtguide.pdf
│   └── processed/                      # Cleaned data, bridge-type selection docs, baseline fleet
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_deterioration_model.ipynb
│   └── 04_maintenance_optimization.ipynb
├── src/
│   ├── config.py
│   ├── fhwa_codes.py
│   ├── data_download.py
│   ├── eda.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── deterioration_model.py
│   ├── model_evaluation.py
│   ├── maintenance_optimization.py
│   ├── visualization.py
│   ├── run_pipeline.py
│   └── build_presentation.py
├── dashboard/
│   └── app.py                          # 8-section interactive Streamlit app + Bridge Inspector
└── outputs/
    ├── eda/                            # 8 EDA plots + statistical summaries
    ├── evaluation/                     # Transition matrices + 2013-2022 validation charts
    ├── maintenance/                    # Strategy & budget sensitivity charts + summaries
    ├── 10_year_repair_plan.csv         # Primary Medium (5%) 10-year action schedule
    └── Bridge_Deterioration_10Yr_Planning.pptx
```

---

## 5. Installation & How to Run (Under 5 Commands)

```bash
# 1. Create/activate virtual environment and install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (download if missing, EDA, cleaning, modeling, validation, optimization)
python -m src.run_pipeline --skip-download

# 3. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```
*(Omit `--skip-download` if running from a fresh empty `data/raw/` folder to download Georgia NBI files from `fhwa.dot.gov`.)*

---

## 6. Data Cleaning & Autonomous Bridge Type Selection

### Key Cleaning & Chronology Rules (`data/processed/data_cleaning_decisions.md`)
- Normalized `STRUCTURE_NUMBER_008` across decades (handling zero-padded vs. space-padded IDs).
- Kept State `13` (Georgia) primary route records (`RECORD_TYPE_005A == '1'`).
- Parsed `DATE_OF_INSPECT_090` (`MMYY`) without inventing missing dates and deduplicated repeated annual snapshots sharing `(STRUCTURE_ID, INSPECT_YEAR)`, removing **{clean_rep['annual_snapshot_duplicates_removed']:,}** duplicate snapshots.
- Separated culverts (`Item 43B == 19`), which code Deck/Super/Sub as `'N'` per FHWA rules.
- Investigated **{clean_rep['upward_jumps_total']:,}** upward rating jumps:
  - Reconstruction / Replacement: **{tc.get('UPWARD_RECONSTRUCTION_OR_REPLACEMENT', 0):,}**
  - Probable Repair: **{tc.get('UPWARD_PROBABLE_REPAIR', 0):,}**
  - Possible Inspector Disagreement (`+1` non-poor without recon): **{tc.get('UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT', 0):,}**

### Autonomous Bridge Type Selection (`{sel_type}`)
{comp_md}

**Justification**: {sel_meta['reason']}

---

## 7. Deterioration Model & Validation Results (2013–2022)

### Mathematical Methodology
1. **Why NOT divide 2-year probability by 2?** Staying at rating $r$ for 2 years requires surviving Year 1 and Year 2: $P(\\text{{stay 2 yrs}}) = (1 - q_r)^2 \\implies q_r = 1 - \\sqrt{{P(\\text{{stay 2 yrs}})}}$.
   - **Rating 8 → 7 Case Study** (`<= 2012` training, $n = {r87['n_2yr_observations_from_8']:,}$ 2-yr pairs):
     - Observed 2-year $P(8 \\to 7)$: **{r87['observed_2yr_8_to_7_prob']*100:.2f}%** ($P(8 \\to \\le 7) = {r87['observed_2yr_8_to_le7_prob']*100:.2f}\\%$)
     - Survival-root annual rate $q_8$: **{r87['annual_8_to_le7_survival_root']*100:.2f}%/yr**
     - Matrix MLE annual $P(8 \\to 7)$ (all $\\Delta t$): **{r87['annual_8_to_7_mle_all_dt']*100:.2f}%/yr**
2. **Age + Traffic Covariate Annual Hazard Model**: For each state $r \\in \\{{9,\\dots,1\\}}$, annual decay hazard $h_r(\\text{{Age}}, \\text{{ADT}}) = \\sigma(w_0 + w_1 z_{{\\text{{Age}}}} + w_2 z_{{\\log \\text{{ADT}}}})$ is fitted by maximizing exact multi-year likelihood $\\prod (1 - h_r)^{{\\Delta t}}$, handling irregular/missing inspection intervals cleanly.

### Out-of-Time Evaluation (Fit `<= 2012` → Forecast `2013–2022`)
{metrics_md}

- **Bridge-Level Pair Accuracy (`2013–2022`, $n = {pair_m.get('n_test_pairs', 0):,}$ pairs)**: Covariate MAE = **{pair_m.get('covariate_pair_mae', 0):.4f}**, Top-1 Accuracy = **{pair_m.get('covariate_top1_accuracy_pct', 0):.2f}%**, Within-±1 Rating Accuracy = **{pair_m.get('covariate_within1_accuracy_pct', 0):.2f}%**.

---

## 8. 10-Year Maintenance Optimization & Hypothetical Cost Disclosure

> **Important Academic Disclosure**: All unit prices and annual budget percentages below are **hypothetical academic modeling assumptions in USD ($)**, NOT official FHWA or Georgia DOT market prices. All values are configurable in `config.yaml`.

- **Active Baseline Fleet**: **{fleet_m['fleet_size']:,} {sel_type} bridges** (Initial Poor: **{fleet_m['initial_poor_bridges']:,}**, Total Deck Area: **{fleet_m['total_deck_area_sqm']:,.0f} m²**).
- **Hypothetical Unit Costs**: Repair = **`${costs_m['repair_cost_per_sqm']:,.0f}/m²`** (20% of replacement; raises rating by `+2` capped at `8`); Replacement = **`${costs_m['replacement_cost_per_sqm']:,.0f}/m²`** (resets rating to `9` and effective age to `0`).
- **Total Replacement Value**: **`${costs_m['total_replacement_value_usd']:,.0f}`** (`${costs_m['total_replacement_value_usd']/1e9:,.2f}B`).
- **Budget Scenarios**: Low (3% = `${costs_m['low_annual_budget_3pct_usd']/1e6:,.2f}M/yr`), Medium Primary (5% = `${costs_m['medium_annual_budget_5pct_usd']/1e6:,.2f}M/yr`), High (10% = `${costs_m['high_annual_budget_10pct_usd']/1e6:,.2f}M/yr`).

### Strategy & Budget Sensitivity Results
{scen_md}

---

## 9. Case Study Design Question: Indian State with 3,000 Irregularly/Never Inspected Bridges

If starting in a state with 3,000 bridges and sparse/irregular inspection records:
1. **Risk-Stratified Baseline Survey**: Triage rapid physical inspections by age, traffic/freight corridor importance, span length, and waterway scour exposure to establish initial ratings for high-consequence structures first.
2. **Transfer Learning / Empirical-Bayes Priors**: Initialize transition matrices using prior hazards learned from comparable concrete/steel inventories (e.g., NBI Prestressed/RC priors), then update with local observations via Bayesian shrinkage as inspections arrive.
3. **Interval-Aware Likelihood Modeling**: Use continuous-time / variable-$\\Delta t$ hazard models ($[1 - h(x)]^{{\\Delta t}}$) rather than fixed 2-year grids so irregular 3–7 year gaps are modeled without imputation bias.
4. **Preventive Triage + Mobile Digital Inspection**: Allocate early budget to low-cost preventive repairs on high-ADT bridges while mandating standardized mobile-app 2-year inspections.

---

## 10. Limitations & Future Improvements

- Visual NBI ratings carry inspector subjectivity (`+/-1` noise) and do not always log routine preventive treatments in Item 106.
- Uniform `$/m²` unit costs ignore site mobilization, bridge height, and user detour delay costs.
- Future work should incorporate climate/freeze-thaw/coastal chloride covariates, coupled component-level decay, and agency-specific bid pricing.
"""
    (PROJECT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    print("Generated README.md with verified results.", flush=True)


if __name__ == "__main__":
    build_readme()
