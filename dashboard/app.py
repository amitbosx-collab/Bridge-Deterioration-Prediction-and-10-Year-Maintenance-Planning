"""Interactive Streamlit Dashboard: Bridge Deterioration Prediction & 10-Year Maintenance Planning."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EDA_OUTPUT_DIR,
    EVAL_OUTPUT_DIR,
    OUTPUTS_DIR,
    PLAN_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    load_config,
)
from src.deterioration_model import (
    CovariateDeteriorationModel,
    STATES,
    STATE_TO_IDX,
    build_transition_pairs,
)

st.set_page_config(
    page_title="Bridge Deterioration & 10-Year Repair Planner",
    page_icon="🌉",
    layout="wide",
)


@st.cache_data
def load_artifacts():
    cfg = load_config()
    inv_df = pd.read_csv(RAW_DATA_DIR / "dataset_inventory.csv") if (RAW_DATA_DIR / "dataset_inventory.csv").exists() else pd.DataFrame()
    clean_report = json.loads((PROCESSED_DATA_DIR / "cleaning_report.json").read_text()) if (PROCESSED_DATA_DIR / "cleaning_report.json").exists() else {}
    sel_comp = pd.read_csv(PROCESSED_DATA_DIR / "bridge_type_comparison.csv") if (PROCESSED_DATA_DIR / "bridge_type_comparison.csv").exists() else pd.DataFrame()
    sel_meta = json.loads((PROCESSED_DATA_DIR / "bridge_type_selection.json").read_text()) if (PROCESSED_DATA_DIR / "bridge_type_selection.json").exists() else {}
    eda_sum = json.loads((EDA_OUTPUT_DIR / "eda_summary.json").read_text()) if (EDA_OUTPUT_DIR / "eda_summary.json").exists() else {}
    eval_sum = json.loads((EVAL_OUTPUT_DIR / "evaluation_summary.json").read_text()) if (EVAL_OUTPUT_DIR / "evaluation_summary.json").exists() else {}
    opt_sum = json.loads((PLAN_OUTPUT_DIR / "optimization_summary.json").read_text()) if (PLAN_OUTPUT_DIR / "optimization_summary.json").exists() else {}
    filtered_df = pd.read_csv(PROCESSED_DATA_DIR / "filtered_bridge_data.csv", low_memory=False)
    baseline_fleet = pd.read_csv(PROCESSED_DATA_DIR / "baseline_fleet_2022.csv", low_memory=False)
    plan_df = pd.read_csv(OUTPUTS_DIR / "10_year_repair_plan.csv", low_memory=False)
    med_ann = pd.read_csv(PLAN_OUTPUT_DIR / "annual_summary_medium.csv")
    all_ann = pd.read_csv(PLAN_OUTPUT_DIR / "all_scenarios_annual_summary.csv")
    comp_scen = pd.read_csv(PLAN_OUTPUT_DIR / "strategy_and_budget_comparison.csv")
    return {
        "cfg": cfg,
        "inv_df": inv_df,
        "clean_report": clean_report,
        "sel_comp": sel_comp,
        "sel_meta": sel_meta,
        "eda_sum": eda_sum,
        "eval_sum": eval_sum,
        "opt_sum": opt_sum,
        "filtered_df": filtered_df,
        "baseline_fleet": baseline_fleet,
        "plan_df": plan_df,
        "med_ann": med_ann,
        "all_ann": all_ann,
        "comp_scen": comp_scen,
    }


@st.cache_resource
def load_fitted_model(_filtered_df: pd.DataFrame) -> CovariateDeteriorationModel:
    pairs = build_transition_pairs(_filtered_df, exclude_repairs_and_recon=True)
    return CovariateDeteriorationModel().fit(pairs)


def main():
    data = load_artifacts()
    cfg = data["cfg"]
    sel_type = cfg["bridge_selection"]["assigned_bridge_type"]

    st.title("🌉 Bridge Deterioration Prediction & 10-Year Maintenance Planning")
    st.caption(
        f"Georgia Historical NBI (1992–2022) | Assigned Bridge Type: **{sel_type}** | "
        "Note: Maintenance costs ($500/m² repair, $2,500/m² replacement) and budgets are hypothetical academic USD assumptions."
    )

    section = st.sidebar.radio(
        "Navigation",
        [
            "1. Project Overview",
            "2. Dataset Overview",
            "3. Exploratory Data Analysis",
            "4. Bridge Deterioration Analysis",
            "5. Deterioration Prediction (Bridge Inspector)",
            "6. Model Evaluation (2013–2022)",
            "7. 10-Year Maintenance Planning",
            "8. Strategy & Budget Comparison",
        ],
    )

    # 1. PROJECT OVERVIEW
    if section == "1. Project Overview":
        st.header("1. Project Overview")
        opt_meta = data["opt_sum"].get("fleet_metadata", {})
        costs = data["opt_sum"].get("cost_assumptions_hypothetical_usd", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Bridge Type", sel_type)
        c2.metric("Active Baseline Fleet", f"{opt_meta.get('fleet_size', 0):,}")
        c3.metric("Initial Poor Bridges (<=4)", f"{opt_meta.get('initial_poor_bridges', 0):,}")
        c4.metric(
            "Medium Annual Budget (5%)",
            f"${costs.get('medium_annual_budget_5pct_usd', 0) / 1e6:,.1f}M",
        )

        st.markdown(
            """
            ### Problem Statement & Core Research Questions
            1. **How do bridge condition ratings deteriorate over time?** — Modeled via chronological inspection histories (1992–2022).
            2. **What is the annual transition probability (e.g., Rating 8 → 7)?** — Derived from multi-year observations using survival root, matrix logarithm/MLE, and Age + Traffic hazard regression.
            3. **How accurately can we predict bridge condition ratings?** — Validated out-of-time on 2013–2022 using models fitted strictly on ≤ 2012 records.
            4. **How many bridges become Poor in 10 years with No Maintenance?** — Simulated across the active fleet.
            5. **Which bridges should be repaired or replaced each year within budget?** — Solved via Rolling-Horizon Binary Integer Linear Programming (`scipy.optimize.milp` HiGHS).
            """
        )

    # 2. DATASET OVERVIEW
    elif section == "2. Dataset Overview":
        st.header("2. Dataset Overview & Bridge Type Selection")
        eda_sum = data["eda_sum"]
        clean_rep = data["clean_report"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Georgia Records", f"{eda_sum.get('total_rows', 0):,}")
        c2.metric("Cleaned Inspection Records", f"{clean_rep.get('final_cleaned_inspection_records', 0):,}")
        c3.metric("Unique Structures (All)", f"{clean_rep.get('unique_structures', 0):,}")
        c4.metric("Non-Culvert Bridges", f"{clean_rep.get('unique_non_culvert_bridges', 0):,}")

        st.subheader("Autonomous Bridge Type Comparison")
        if not data["sel_comp"].empty:
            st.dataframe(data["sel_comp"], use_container_width=True)
        st.info(data["sel_meta"].get("reason", ""))

        with st.expander("Annual Raw FHWA NBI Files Inventory"):
            st.dataframe(data["inv_df"], use_container_width=True)

    # 3. EXPLORATORY DATA ANALYSIS
    elif section == "3. Exploratory Data Analysis":
        st.header("3. Exploratory Data Analysis (Georgia NBI 1992–2022)")
        eda_charts = sorted(EDA_OUTPUT_DIR.glob("*.png"))
        for i in range(0, len(eda_charts), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                if i + j < len(eda_charts):
                    col.image(str(eda_charts[i + j]), caption=eda_charts[i + j].name, use_container_width=True)

    # 4. BRIDGE DETERIORATION ANALYSIS
    elif section == "4. Bridge Deterioration Analysis":
        st.header("4. Bridge Deterioration Analysis & Transition Probabilities")
        r87 = data["eval_sum"].get("rating_8_to_7_analysis", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("2-Yr Obs from Rating 8", f"{r87.get('n_2yr_observations_from_8', 0):,}")
        c2.metric("2-Yr Prob (8 → 7)", f"{r87.get('observed_2yr_8_to_7_prob', 0) * 100:.2f}%")
        c3.metric("Annual 8 → ≤7 (Survival Root)", f"{r87.get('annual_8_to_le7_survival_root', 0) * 100:.2f}%")
        c4.metric("Annual 8 → 7 (MLE All Δt)", f"{r87.get('annual_8_to_7_mle_all_dt', 0) * 100:.2f}%")
        st.info(r87.get("explanation", ""))

        for fname in ["00_transition_matrix_heatmap.png", "00_age_traffic_deterioration_curves.png"]:
            p = EVAL_OUTPUT_DIR / fname
            if p.exists():
                st.image(str(p), use_container_width=True)

    # 5. DETERIORATION PREDICTION (INTERACTIVE BRIDGE INSPECTOR)
    elif section == "5. Deterioration Prediction (Bridge Inspector)":
        st.header("5. Individual Bridge Inspector & 10-Year Deterioration Forecast")
        fleet = data["baseline_fleet"]
        filtered_df = data["filtered_df"]
        plan_df = data["plan_df"]
        cov_model = load_fitted_model(filtered_df)

        # Prioritize showing bridges with scheduled actions or poor/fair conditions first in selector
        action_ids = set(plan_df.loc[plan_df["ACTION"] != "DO_NOTHING", "STRUCTURE_ID"].astype(str))
        fleet_ids = fleet["STRUCTURE_ID"].astype(str).tolist()
        fleet_ids_sorted = sorted(fleet_ids, key=lambda s: (0 if s in action_ids else 1, s))

        selected_id = st.selectbox("Select Bridge Structure ID (bridges with planned actions listed first):", fleet_ids_sorted)

        hist = filtered_df[filtered_df["STRUCTURE_ID"].astype(str) == selected_id].sort_values("INSPECT_YEAR")
        b_row = fleet[fleet["STRUCTURE_ID"].astype(str) == selected_id].iloc[0]
        b_plan = plan_df[(plan_df["STRUCTURE_ID"].astype(str) == selected_id) & (plan_df["ACTION"] != "DO_NOTHING")]

        curr_rating = int(b_row["LOWEST_RATING"])
        is_poor = curr_rating <= 4
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Latest Inspection Year", int(b_row["INSPECT_YEAR"]))
        c2.metric("Current Lowest Rating", f"{curr_rating} ({b_row.get('LOWEST_RATING_LABEL', '')})")
        c3.metric("Classification", "POOR" if is_poor else "Not Poor", delta="Action Needed" if is_poor else None, delta_color="inverse")
        c4.metric("Effective Age (yrs)", f"{b_row['BASE_AGE']:.0f}")
        c5.metric("Deck Area (m²) / ADT", f"{b_row['DECK_AREA_SQM']:.0f} m² | {int(b_row['BASE_ADT']):,}")

        # Historical ratings chart
        fig_hist = go.Figure()
        for col_name, lbl in [
            ("DECK_RATING", "Deck (058)"),
            ("SUPERSTRUCTURE_RATING", "Superstructure (059)"),
            ("SUBSTRUCTURE_RATING", "Substructure (060)"),
            ("LOWEST_RATING", "Lowest Rating"),
        ]:
            fig_hist.add_trace(go.Scatter(x=hist["INSPECT_YEAR"], y=hist[col_name], mode="lines+markers", name=lbl))
        fig_hist.add_hline(y=4, line_dash="dash", line_color="red", annotation_text="Poor Threshold (4)")
        fig_hist.update_layout(title=f"Historical Condition Ratings for Bridge {selected_id}", yaxis_range=[0, 9.5], xaxis_title="Inspection Year", yaxis_title="Condition Rating")
        st.plotly_chart(fig_hist, use_container_width=True)

        # 10-year predicted no-action trajectory for this specific bridge
        probs = np.zeros(len(STATES))
        probs[STATE_TO_IDX[curr_rating]] = 1.0
        base_age = float(b_row["BASE_AGE"])
        adt_val = float(b_row["BASE_ADT"])
        base_yr = int(fleet["INSPECT_YEAR"].max())
        pred_rows = [{"Year": base_yr, "Expected_Rating": float(curr_rating), "Prob_Poor_Pct": 100.0 if curr_rating <= 4 else 0.0}]
        for step in range(1, 11):
            nxt = np.zeros_like(probs)
            nxt[STATE_TO_IDX[0]] += probs[STATE_TO_IDX[0]]
            for sr in range(9, 0, -1):
                idx = STATE_TO_IDX[sr]
                if probs[idx] == 0:
                    continue
                h = float(cov_model.predict_annual_hazard(sr, np.array([base_age + step - 1]), np.array([adt_val]))[0])
                d1, d2 = cov_model.drop_probs.get(sr, (1.0, 0.0))
                nxt[idx] += probs[idx] * (1.0 - h)
                if sr >= 2:
                    nxt[idx + 1] += probs[idx] * h * d1
                    nxt[idx + 2] += probs[idx] * h * d2
                else:
                    nxt[idx + 1] += probs[idx] * h
            probs = nxt
            pred_rows.append({
                "Year": base_yr + step,
                "Expected_Rating": float(np.dot(probs, np.array(STATES, dtype=float))),
                "Prob_Poor_Pct": float(probs[STATE_TO_IDX[4]:].sum() * 100.0),
            })
        pred_b_df = pd.DataFrame(pred_rows)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_pred = px.line(pred_b_df, x="Year", y="Expected_Rating", markers=True, title="Predicted 10-Year Rating (If No Maintenance)")
            fig_pred.add_hline(y=4, line_dash="dash", line_color="red")
            fig_pred.update_yaxes(range=[0, 9.5])
            st.plotly_chart(fig_pred, use_container_width=True)
        with col_r:
            fig_poor = px.area(pred_b_df, x="Year", y="Prob_Poor_Pct", title="Predicted Probability of Being Poor (<=4) (%)")
            fig_poor.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_poor, use_container_width=True)

        st.subheader("Recommended Maintenance Action (Primary 5% Budget ILP Plan)")
        if not b_plan.empty:
            st.success(f"Scheduled intervention(s) found for Bridge {selected_id}:")
            st.dataframe(b_plan, use_container_width=True)
        else:
            st.info(f"Bridge {selected_id} is assigned **DO_NOTHING** under the optimal 10-year 5% budget plan.")

        with st.expander("Full Historical Inspection Table"):
            st.dataframe(hist[["INSPECT_YEAR", "DECK_RATING", "SUPERSTRUCTURE_RATING", "SUBSTRUCTURE_RATING", "LOWEST_RATING", "BRIDGE_AGE", "ADT", "TRANSITION_TYPE"]], use_container_width=True)

    # 6. MODEL EVALUATION
    elif section == "6. Model Evaluation (2013–2022)":
        st.header("6. Out-of-Time Model Evaluation (Train ≤ 2012 → Test 2013–2022)")
        metrics_df = pd.DataFrame(data["eval_sum"].get("fleet_distribution_metrics", []))
        st.subheader("Fleet Distribution Forecast Metrics (2013–2022)")
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader("Bridge-Level Transition Pair Metrics (2013–2022)")
        st.json(data["eval_sum"].get("individual_transition_metrics", {}))

        for fname in [
            "01_predicted_vs_actual_distribution_2022.png",
            "02_actual_vs_predicted_trends.png",
            "03_forecast_error_over_time.png",
            "04_yearly_condition_distributions_2013_2022.png",
        ]:
            p = EVAL_OUTPUT_DIR / fname
            if p.exists():
                st.image(str(p), caption=fname, use_container_width=True)

    # 7. 10-YEAR MAINTENANCE PLANNING
    elif section == "7. 10-Year Maintenance Planning":
        st.header("7. 10-Year Maintenance Plan (Primary Medium 5% Budget)")
        ilp_med = data["med_ann"][data["med_ann"]["STRATEGY"] == "ilp_optimal"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total 10-Yr Spend", f"${ilp_med['ANNUAL_COST_USD'].sum() / 1e6:,.1f}M")
        c2.metric("Total Repairs", f"{int(ilp_med['NUM_REPAIRED'].sum()):,}")
        c3.metric("Total Replacements", f"{int(ilp_med['NUM_REPLACED'].sum()):,}")
        c4.metric("Year-10 Poor Bridges", f"{ilp_med.iloc[-1]['EXPECTED_POOR_BRIDGES']:.1f}")

        st.subheader("Annual Budget & Action Summary (ILP Optimal)")
        st.dataframe(ilp_med, use_container_width=True)

        st.subheader("Bridge-Level Action Schedule (`outputs/10_year_repair_plan.csv`)")
        actions_only = data["plan_df"][data["plan_df"]["ACTION"] != "DO_NOTHING"]
        yr_filter = st.multiselect("Filter by Simulation Year", sorted(actions_only["SIM_YEAR"].unique()), default=sorted(actions_only["SIM_YEAR"].unique())[:3])
        st.dataframe(actions_only[actions_only["SIM_YEAR"].isin(yr_filter)], use_container_width=True)

    # 8. STRATEGY & BUDGET COMPARISON
    elif section == "8. Strategy & Budget Comparison":
        st.header("8. Strategy Comparison & Budget Sensitivity Analysis")
        st.dataframe(data["comp_scen"], use_container_width=True)

        for fname in [
            "01_poor_bridges_strategy_comparison.png",
            "02_poor_bridges_panels.png",
            "03_annual_expenditure.png",
            "04_repairs_and_replacements_per_year.png",
            "05_budget_sensitivity_analysis.png",
        ]:
            p = PLAN_OUTPUT_DIR / fname
            if p.exists():
                st.image(str(p), caption=fname, use_container_width=True)


if __name__ == "__main__":
    main()
