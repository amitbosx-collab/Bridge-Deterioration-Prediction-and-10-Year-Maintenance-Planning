"""Build the 15-slide academic PowerPoint presentation from actual pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.config import (
    EDA_OUTPUT_DIR,
    EVAL_OUTPUT_DIR,
    OUTPUTS_DIR,
    PLAN_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    load_config,
)


NAVY = RGBColor(20, 45, 76)
TEAL = RGBColor(38, 120, 125)
DARK = RGBColor(40, 40, 40)
MUTED = RGBColor(100, 110, 120)


def _add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    t = slide.shapes.title
    s = slide.placeholders[1]
    t.text = title
    t.text_frame.paragraphs[0].font.color.rgb = NAVY
    t.text_frame.paragraphs[0].font.bold = True
    t.text_frame.paragraphs[0].font.size = Pt(34)
    s.text = subtitle
    s.text_frame.paragraphs[0].font.color.rgb = TEAL
    s.text_frame.paragraphs[0].font.size = Pt(18)


def _add_bullet_slide(prs: Presentation, title: str, bullets: List[str], image_path: Path = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_shape = slide.shapes.title
    title_shape.text = title
    title_shape.text_frame.paragraphs[0].font.color.rgb = NAVY
    title_shape.text_frame.paragraphs[0].font.bold = True
    title_shape.text_frame.paragraphs[0].font.size = Pt(24)

    text_width = Inches(5.8) if (image_path and image_path.exists()) else Inches(11.8)
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(1.25), text_width, Inches(5.7))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(14 if image_path else 16)
        p.font.color.rgb = DARK
        p.space_after = Pt(8)

    if image_path and image_path.exists():
        slide.shapes.add_picture(str(image_path), Inches(6.55), Inches(1.35), width=Inches(6.2))


def _add_two_image_slide(prs: Presentation, title: str, caption: str, img1: Path, img2: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_shape = slide.shapes.title
    title_shape.text = title
    title_shape.text_frame.paragraphs[0].font.color.rgb = NAVY
    title_shape.text_frame.paragraphs[0].font.bold = True
    title_shape.text_frame.paragraphs[0].font.size = Pt(24)

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(1.1), Inches(12.0), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = caption
    p.font.size = Pt(13)
    p.font.color.rgb = MUTED

    if img1.exists():
        slide.shapes.add_picture(str(img1), Inches(0.5), Inches(1.85), width=Inches(6.0))
    if img2.exists():
        slide.shapes.add_picture(str(img2), Inches(6.8), Inches(1.85), width=Inches(6.0))


def build_presentation() -> Path:
    cfg = load_config()
    sel_type = cfg["bridge_selection"]["assigned_bridge_type"]
    eda_sum = json.loads((EDA_OUTPUT_DIR / "eda_summary.json").read_text())
    clean_rep = json.loads((PROCESSED_DATA_DIR / "cleaning_report.json").read_text())
    sel_meta = json.loads((PROCESSED_DATA_DIR / "bridge_type_selection.json").read_text())
    eval_sum = json.loads((EVAL_OUTPUT_DIR / "evaluation_summary.json").read_text())
    opt_sum = json.loads((PLAN_OUTPUT_DIR / "optimization_summary.json").read_text())

    r87 = eval_sum["rating_8_to_7_analysis"]
    cov_m = eval_sum["fleet_distribution_metrics"][0]
    pair_m = eval_sum["individual_transition_metrics"]
    fleet_m = opt_sum["fleet_metadata"]
    costs_m = opt_sum["cost_assumptions_hypothetical_usd"]
    scen_df = pd.DataFrame(opt_sum["scenario_comparison"])

    none_y10 = scen_df[scen_df["STRATEGY"] == "No Maintenance"].iloc[0]
    ilp_med = scen_df[(scen_df["BUDGET_SCENARIO"].str.startswith("medium")) & (scen_df["STRATEGY"] == "Proposed ILP Optimal")].iloc[0]
    wf_med = scen_df[(scen_df["BUDGET_SCENARIO"].str.startswith("medium")) & (scen_df["STRATEGY"] == "Worst-First")].iloc[0]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Project Title
    _add_title_slide(
        prs,
        "Bridge Deterioration Prediction & 10-Year Maintenance Planning",
        f"AI/ML Case Study 4 | Georgia Historical NBI Data (1992–2022) | Bridge Type: {sel_type}",
    )

    # 2. Problem Statement
    _add_bullet_slide(
        prs,
        "2. Problem Statement",
        [
            "Highway bridges degrade over decades under traffic loading, aging, and environmental exposure.",
            "Every bridge is inspected ~every 2 years on Deck (058), Superstructure (059), and Substructure (060) from 9 (Excellent) to 0 (Failed).",
            "A bridge is classified as POOR when its lowest structural component rating is 4 or below.",
            "Core challenge: agencies cannot rebuild every aging bridge at once—budgets are strictly capped each year.",
            "Decision question: How many bridges become Poor in 10 years if we do nothing, and which repairs/replacements minimize Poor bridges within budget?",
        ],
    )

    # 3. Project Objectives
    _add_bullet_slide(
        prs,
        "3. Project Objectives",
        [
            "1. Quantify how Georgia bridge condition ratings deteriorate over 30+ years of inspection history.",
            "2. Convert ~2-year NBI inspection transitions (e.g., Rating 8 → 7) into mathematically valid annual transition probabilities.",
            "3. Incorporate bridge age and traffic (ADT) into a covariate-dependent Markov deterioration model.",
            "4. Validate strictly out-of-time: train on records ≤ 2012 and forecast 2013–2022 condition distributions.",
            "5. Optimize a 10-year Repair & Replacement plan via Integer Linear Programming (SciPy HiGHS) and benchmark against 'Worst-First'.",
        ],
    )

    # 4. Dataset Description
    _add_bullet_slide(
        prs,
        "4. Dataset Description (Official FHWA Georgia NBI)",
        [
            "Source: Official FHWA National Bridge Inventory (NBI) historical delimited archives for Georgia (FIPS 13), 1992–2022.",
            f"Raw inventory records loaded across {eda_sum['num_file_years']} annual files: {eda_sum['total_rows']:,} rows.",
            f"Unique structures identified (normalized Item 8): {clean_rep['unique_structures']:,} ({clean_rep['unique_non_culvert_bridges']:,} non-culvert bridges).",
            "Key FHWA Coding Guide fields decoded: Material (43A), Design (43B), Year Built (027), Year Reconstructed (106), ADT (029), Length (049), Deck Width (052), Inspection Date (090).",
            "Culvert separation: FHWA Item 43B=19 codes Deck/Super/Sub as 'N' (rated under Item 62) and is excluded from bridge deck/super/sub modeling.",
        ],
        EDA_OUTPUT_DIR / "06_bridge_materials_distribution.png",
    )

    # 5. Exploratory Data Analysis
    _add_two_image_slide(
        prs,
        "5. Exploratory Data Analysis (EDA)",
        f"Georgia NBI Fleet: Median age {eda_sum['age_median_years']:.0f} yrs | Median ADT {eda_sum['adt_median']:,.0f} | Poor share (non-culvert records): {eda_sum['poor_records_pct_non_culvert']:.2f}%",
        EDA_OUTPUT_DIR / "01_condition_rating_distribution.png",
        EDA_OUTPUT_DIR / "05_condition_trends_over_time.png",
    )

    # 6. Data Cleaning and Preprocessing
    tc = clean_rep["transition_classification_counts"]
    _add_bullet_slide(
        prs,
        "6. Data Cleaning, Chronology & Upward-Jump Investigation",
        [
            f"Removed {clean_rep['annual_snapshot_duplicates_removed']:,} repeated annual snapshots sharing the same (STRUCTURE_ID, INSPECT_YEAR) and {clean_rep['missing_inspect_year_removed']:,} rows missing valid Item 90 inspection dates.",
            f"Final cleaned chronological records: {clean_rep['final_cleaned_inspection_records']:,} ({clean_rep['inspect_year_range'][0]}–{clean_rep['inspect_year_range'][1]}).",
            "Upward rating jumps investigated rather than blindly treated as repairs:",
            f"  - Natural Deterioration: {tc.get('DETERIORATION', 0):,} | No Change: {tc.get('NO_CHANGE', 0):,}",
            f"  - Reconstruction / Replacement: {tc.get('UPWARD_RECONSTRUCTION_OR_REPLACEMENT', 0):,}",
            f"  - Probable Repair: {tc.get('UPWARD_PROBABLE_REPAIR', 0):,}",
            f"  - Possible Inspector Disagreement (+1 non-poor without recon): {tc.get('UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT', 0):,}",
            f"Autonomous Bridge Type Selected: {sel_type} — {sel_meta['reason']}",
        ],
    )

    # 7. Methodology
    _add_bullet_slide(
        prs,
        "7. End-to-End Methodology & Irregular-Data Design",
        [
            "Strict Chronological Pipeline: Clean → Filter Selected Bridge Type → Train (≤ 2012) → Validate (2013–2022) → Full-History Fit → 10-Yr ILP Optimization.",
            "Avoiding Data Leakage: Model parameters, scalers, and medians for validation are learned strictly from ≤ 2012 observations.",
            "Case Study Design Q (Indian State with 3,000 Irregularly Inspected Bridges):",
            "  - Start with a rapid risk-stratified baseline survey (high-ADT corridors, oldest spans, river/scour crossings) to seed initial condition states.",
            "  - Use empirical-Bayes / regional prior transition hazards (transfer learning from NBI/similar climates) + multi-interval MLE capable of handling uneven inspection gaps (Δt = 1..5+ yrs).",
            "  - Prioritize low-cost preventive repairs on high-traffic Fair/Satisfactory bridges while scheduling systematic 2-year digital inspections.",
        ],
    )

    # 8. Deterioration Model
    _add_bullet_slide(
        prs,
        "8. Deterioration Model & 2-Year → Annual Conversion",
        [
            "Why NOT divide 2-year probability by 2? Surviving 2 years requires surviving Year 1 AND Year 2: P(stay 2 yrs) = (1 - q)^2.",
            f"Rating 8 → 7 Case Study (Train ≤ 2012, n = {r87['n_2yr_observations_from_8']:,} two-year observations):",
            f"  - Observed 2-yr P(8 → 7): {r87['observed_2yr_8_to_7_prob']*100:.2f}% | P(8 → ≤7): {r87['observed_2yr_8_to_le7_prob']*100:.2f}%",
            f"  - Annual Survival Root q_8 = 1 - sqrt(P_stay_2yr): {r87['annual_8_to_le7_survival_root']*100:.2f}%/yr",
            f"  - Annual Matrix MLE (all Δt intervals) P(8 → 7): {r87['annual_8_to_7_mle_all_dt']*100:.2f}%/yr",
            "Covariate Model: Annual hazard h_r(Age, ADT) = sigmoid(w0 + w1*z_age + w2*z_logADT) fitted via exact multi-year likelihood (1 - h_r)^Δt.",
        ],
        EVAL_OUTPUT_DIR / "00_transition_matrix_heatmap.png",
    )

    # 9. Model Training
    _add_bullet_slide(
        prs,
        "9. Model Training (Chronological Fit ≤ 2012)",
        [
            f"Training Period: {eval_sum['train_period']} ({eval_sum['train_transition_pairs']:,} natural transition pairs).",
            f"Out-of-Time Test Period: {eval_sum['test_period']} ({eval_sum['test_transition_pairs']:,} test transition pairs across {eval_sum['cohort_2012_size']:,} baseline 2012 bridges).",
            "Three comparable Markov formulations evaluated:",
            "  1. Homogeneous 2-Year Matrix Root: P_1 = exp(0.5 * log(P_2))",
            "  2. Homogeneous Variable-Interval MLE: maximizes sum log([P_1^Δt]_{i,j}) across Δt = 1..10",
            "  3. Age + Traffic Covariate Annual Hazard Markov: captures accelerated wear on older & heavily trafficked bridges.",
        ],
        EVAL_OUTPUT_DIR / "00_age_traffic_deterioration_curves.png",
    )

    # 10. Model Evaluation
    _add_two_image_slide(
        prs,
        "10. Out-of-Time Model Evaluation (2013–2022)",
        f"Age+Traffic Markov (2013–2022): Mean Rating MAE = {cov_m['mean_rating_mae']:.3f}, RMSE = {cov_m['mean_rating_rmse']:.3f}, Avg Distribution TVD = {cov_m['avg_distribution_tvd_pct']:.2f}% | Pair Within-±1 Acc = {pair_m.get('covariate_within1_accuracy_pct', 0):.1f}%",
        EVAL_OUTPUT_DIR / "02_actual_vs_predicted_trends.png",
        EVAL_OUTPUT_DIR / "01_predicted_vs_actual_distribution_2022.png",
    )

    # 11. 10-Year Maintenance Strategy
    _add_bullet_slide(
        prs,
        "11. 10-Year Maintenance Strategy & Hypothetical Cost Assumptions",
        [
            "IMPORTANT DISCLOSURE: Unit costs and budget percentages are hypothetical academic modeling assumptions (USD), NOT official FHWA or GDOT prices.",
            f"Active Fleet Evaluated: {fleet_m['fleet_size']:,} {sel_type} bridges (Initial Poor: {fleet_m['initial_poor_bridges']:,}; Total Deck Area: {fleet_m['total_deck_area_sqm']:,.0f} m²).",
            f"Unit Costs: Repair = ${costs_m['repair_cost_per_sqm']:,.0f}/m² (20% of replacement); Replacement = ${costs_m['replacement_cost_per_sqm']:,.0f}/m².",
            f"Total Fleet Replacement Value: ${costs_m['total_replacement_value_usd']/1e9:,.2f}B USD.",
            f"Annual Budget Scenarios: Low (3%) = ${costs_m['low_annual_budget_3pct_usd']/1e6:,.1f}M/yr | Medium (5%, Primary) = ${costs_m['medium_annual_budget_5pct_usd']/1e6:,.1f}M/yr | High (10%) = ${costs_m['high_annual_budget_10pct_usd']/1e6:,.1f}M/yr.",
            "Optimization Method: Rolling-Horizon Binary Integer Linear Programming (SciPy HiGHS MILP) maximizing Year-10 Poor-bridge reduction per dollar.",
        ],
    )

    # 12. Results and Visualizations
    _add_two_image_slide(
        prs,
        "12. Optimization Results: ILP Optimal vs. Worst-First & Sensitivity",
        f"Year-10 Expected Poor Bridges (Medium 5%): No Maintenance = {none_y10['YEAR10_EXPECTED_POOR_BRIDGES']:.1f} | Worst-First = {wf_med['YEAR10_EXPECTED_POOR_BRIDGES']:.1f} | Proposed ILP = {ilp_med['YEAR10_EXPECTED_POOR_BRIDGES']:.1f}",
        PLAN_OUTPUT_DIR / "01_poor_bridges_strategy_comparison.png",
        PLAN_OUTPUT_DIR / "05_budget_sensitivity_analysis.png",
    )

    # 13. Limitations
    _add_bullet_slide(
        prs,
        "13. Limitations",
        [
            "NBI ratings (0–9) are visual ordinal assessments subject to inspector subjectivity (+1/-1 oscillation).",
            "Unrecorded routine preventive maintenance (cleaning, joint sealing, overlays) is not always captured in FHWA Item 106.",
            "Cost model uses uniform hypothetical $/m² rates; real projects vary by span type, site access, mobilization, and traffic control.",
            "Markov assumption models future decay from current rating, age, and ADT without full multi-decade path-dependence.",
            "Some historical FHWA records lack exact deck width/length and required historical lookup or median imputation.",
        ],
    )

    # 14. Future Scope
    _add_bullet_slide(
        prs,
        "14. Future Scope",
        [
            "Incorporate climate/environmental covariates (freeze-thaw cycles, coastal chloride exposure, precipitation, scour).",
            "Model Deck, Superstructure, and Substructure as coupled multi-component semi-Markov / survival processes.",
            "Integrate real Georgia DOT unit bid pricing, work-zone user delay costs, and detour length penalties.",
            "Apply Stochastic Dynamic Programming or Multi-Year Deep Reinforcement Learning for multi-bridge corridor bundling.",
            "Augment visual NBI ratings with automated drone/crack-width computer vision inspection scores.",
        ],
    )

    # 15. Conclusion
    _add_bullet_slide(
        prs,
        "15. Conclusion",
        [
            f"Analyzed {eda_sum['total_rows']:,} historical Georgia NBI records (1992–2022) and isolated {fleet_m['fleet_size']:,} active {sel_type} bridges.",
            f"Derived mathematically sound annual deterioration rates (e.g., Rating 8→7 annual probability ~{r87['annual_8_to_7_mle_all_dt']*100:.2f}%) incorporating Age and Traffic.",
            f"Out-of-time 2013–2022 backtesting confirmed strong fleet-level forecasting (Mean Rating MAE {cov_m['mean_rating_mae']:.3f}, Distribution TVD {cov_m['avg_distribution_tvd_pct']:.2f}%).",
            f"Without maintenance, expected Poor bridges grow from {fleet_m['initial_poor_bridges']:,} to {none_y10['YEAR10_EXPECTED_POOR_BRIDGES']:.1f} over 10 years.",
            f"Under the Primary 5% budget, Proposed ILP reduces Year-10 Poor bridges to {ilp_med['YEAR10_EXPECTED_POOR_BRIDGES']:.1f} (outperforming Worst-First: {wf_med['YEAR10_EXPECTED_POOR_BRIDGES']:.1f}) by prioritizing cost-effective preventive repairs.",
        ],
        PLAN_OUTPUT_DIR / "04_repairs_and_replacements_per_year.png",
    )

    out_pptx = OUTPUTS_DIR / "Bridge_Deterioration_10Yr_Planning.pptx"
    prs.save(out_pptx)
    print(f"Saved 15-slide presentation to {out_pptx}", flush=True)
    return out_pptx


if __name__ == "__main__":
    build_presentation()
