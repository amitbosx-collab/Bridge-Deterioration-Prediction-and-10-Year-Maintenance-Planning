# Bridge Deterioration Prediction and 10-Year Maintenance Planning

An end-to-end, reproducible AI/ML and Operations Research case study analyzing **Georgia Historical National Bridge Inventory (NBI) inspection records (1992–2022)** to model structural deterioration and optimize a 10-year repair and replacement plan under annual budget constraints.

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
- **Scope Loaded**: **31 annual Georgia files** (1992–2022), totaling **494,883 raw rows** across **134 NBI fields**.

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
- Parsed `DATE_OF_INSPECT_090` (`MMYY`) without inventing missing dates and deduplicated repeated annual snapshots sharing `(STRUCTURE_ID, INSPECT_YEAR)`, removing **216,809** duplicate snapshots.
- Separated culverts (`Item 43B == 19`), which code Deck/Super/Sub as `'N'` per FHWA rules.
- Investigated **9,336** upward rating jumps:
  - Reconstruction / Replacement: **646**
  - Probable Repair: **2,365**
  - Possible Inspector Disagreement (`+1` non-poor without recon): **6,325**

### Autonomous Bridge Type Selection (`Prestressed Concrete`)
| Bridge_Type | FHWA_43A_Codes | Total_Structures_Incl_Culverts | Culvert_Share_Pct | Non_Culvert_Unique_Bridges | Non_Culvert_Inspection_Records | Bridges_With_3Plus_Valid_Inspections | Bridges_3Plus_Share_Pct | Deck_Rating_Completeness_Pct | Super_Rating_Completeness_Pct | Sub_Rating_Completeness_Pct | Age_Completeness_Pct | ADT_Completeness_Pct | Deck_Area_Completeness_Pct | Usable_Transitions_Total | Deteriorating_Transitions | Records_UpTo_2012 | Records_2013_2022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prestressed Concrete | [5, 6] | 3717 | 0.07 | 3711 | 32562 | 3047 | 82.11 | 99.98 | 99.99 | 100.0 | 99.99 | 99.96 | 100.0 | 29394 | 3150 | 18931 | 13631 |
| Steel | [3, 4] | 5848 | 13.03 | 5086 | 59948 | 4581 | 90.07 | 100.0 | 100.0 | 99.99 | 100.0 | 99.98 | 99.99 | 53478 | 5036 | 45199 | 14749 |
| Reinforced Concrete | [1, 2] | 9518 | 59.72 | 4218 | 52325 | 3899 | 92.44 | 99.95 | 99.95 | 99.97 | 99.99 | 99.99 | 99.98 | 47150 | 4449 | 38230 | 14095 |

**Justification**: Prestressed Concrete satisfies all sufficiency criteria and is preferred per project guidelines: 3,711 unique non-culvert bridges across 32,562 chronological inspection records, 3,047 bridges (82.1%) with >=3 valid inspections, 100.0%+ rating completeness, 100.0% age & 100.0% ADT completeness, and 29,394 usable transitions (3,150 downward decay events).

---

## 7. Deterioration Model & Validation Results (2013–2022)

### Mathematical Methodology
1. **Why NOT divide 2-year probability by 2?** Staying at rating $r$ for 2 years requires surviving Year 1 and Year 2: $P(\text{stay 2 yrs}) = (1 - q_r)^2 \implies q_r = 1 - \sqrt{P(\text{stay 2 yrs})}$.
   - **Rating 8 → 7 Case Study** (`<= 2012` training, $n = 3,613$ 2-yr pairs):
     - Observed 2-year $P(8 \to 7)$: **26.38%** ($P(8 \to \le 7) = 27.82\%$)
     - Survival-root annual rate $q_8$: **15.04%/yr**
     - Matrix MLE annual $P(8 \to 7)$ (all $\Delta t$): **15.94%/yr**
2. **Age + Traffic Covariate Annual Hazard Model**: For each state $r \in \{9,\dots,1\}$, annual decay hazard $h_r(\text{Age}, \text{ADT}) = \sigma(w_0 + w_1 z_{\text{Age}} + w_2 z_{\log \text{ADT}})$ is fitted by maximizing exact multi-year likelihood $\prod (1 - h_r)^{\Delta t}$, handling irregular/missing inspection intervals cleanly.

### Out-of-Time Evaluation (Fit `<= 2012` → Forecast `2013–2022`)
| model | mean_rating_mae | mean_rating_rmse | poor_share_mae_pct_pts | avg_distribution_tvd_pct | final_2022_tvd_pct | avg_distribution_rmse_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Age_Traffic_Covariate_Markov | 0.1998 | 0.2693 | 1.082 | 13.853 | 35.108 | 5.291 |
| Markov_MLE_1yr | 0.1631 | 0.2285 | 1.129 | 12.172 | 30.658 | 4.572 |
| Markov_MatrixRoot_1yr | 0.1518 | 0.2177 | 1.084 | 12.306 | 30.62 | 4.618 |

- **Bridge-Level Pair Accuracy (`2013–2022`, $n = 10,043$ pairs)**: Covariate MAE = **0.1482**, Top-1 Accuracy = **91.57%**, Within-±1 Rating Accuracy = **99.80%**.

---

## 8. 10-Year Maintenance Optimization & Hypothetical Cost Disclosure

> **Important Academic Disclosure**: All unit prices and annual budget percentages below are **hypothetical academic modeling assumptions in USD ($)**, NOT official FHWA or Georgia DOT market prices. All values are configurable in `config.yaml`.

- **Active Baseline Fleet**: **3,483 Prestressed Concrete bridges** (Initial Poor: **18**, Total Deck Area: **4,879,828 m²**).
- **Hypothetical Unit Costs**: Repair = **`$500/m²`** (20% of replacement; raises rating by `+2` capped at `8`); Replacement = **`$2,500/m²`** (resets rating to `9` and effective age to `0`).
- **Total Replacement Value**: **`$12,199,569,250`** (`$12.20B`).
- **Budget Scenarios**: Low (3% = `$365.99M/yr`), Medium Primary (5% = `$609.98M/yr`), High (10% = `$1,219.96M/yr`).

### Strategy & Budget Sensitivity Results
| BUDGET_SCENARIO | STRATEGY | ANNUAL_BUDGET_USD | TOTAL_10YR_SPEND_USD | TOTAL_REPAIRS | TOTAL_REPLACEMENTS | YEAR10_EXPECTED_POOR_BRIDGES | YEAR10_POOR_PCT | YEAR10_MEAN_RATING |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none (0%) | No Maintenance | 0.0 | 0.0 | 0 | 0 | 48.66 | 1.4 | 6.541 |
| low (3%) | Worst-First | 365987077.5 | 354351775.0 | 800 | 6 | 11.4 | 0.33 | 6.7351 |
| low (3%) | Proposed ILP Optimal | 365987077.5 | 590666210.0 | 257 | 393 | 10.78 | 0.31 | 6.792 |
| medium (5%) | Worst-First | 609978462.5 | 354351775.0 | 800 | 6 | 11.4 | 0.33 | 6.7351 |
| medium (5%) | Proposed ILP Optimal | 609978462.5 | 635032640.0 | 231 | 416 | 10.73 | 0.31 | 6.7939 |
| high (10%) | Worst-First | 1219956925.0 | 354351775.0 | 800 | 6 | 11.4 | 0.33 | 6.7351 |
| high (10%) | Proposed ILP Optimal | 1219956925.0 | 635032640.0 | 231 | 416 | 10.73 | 0.31 | 6.7939 |

---

## 9. Case Study Design Question: Indian State with 3,000 Irregularly/Never Inspected Bridges

If starting in a state with 3,000 bridges and sparse/irregular inspection records:
1. **Risk-Stratified Baseline Survey**: Triage rapid physical inspections by age, traffic/freight corridor importance, span length, and waterway scour exposure to establish initial ratings for high-consequence structures first.
2. **Transfer Learning / Empirical-Bayes Priors**: Initialize transition matrices using prior hazards learned from comparable concrete/steel inventories (e.g., NBI Prestressed/RC priors), then update with local observations via Bayesian shrinkage as inspections arrive.
3. **Interval-Aware Likelihood Modeling**: Use continuous-time / variable-$\Delta t$ hazard models ($[1 - h(x)]^{\Delta t}$) rather than fixed 2-year grids so irregular 3–7 year gaps are modeled without imputation bias.
4. **Preventive Triage + Mobile Digital Inspection**: Allocate early budget to low-cost preventive repairs on high-ADT bridges while mandating standardized mobile-app 2-year inspections.

---

## 10. Limitations & Future Improvements

- Visual NBI ratings carry inspector subjectivity (`+/-1` noise) and do not always log routine preventive treatments in Item 106.
- Uniform `$/m²` unit costs ignore site mobilization, bridge height, and user detour delay costs.
- Future work should incorporate climate/freeze-thaw/coastal chloride covariates, coupled component-level decay, and agency-specific bid pricing.
