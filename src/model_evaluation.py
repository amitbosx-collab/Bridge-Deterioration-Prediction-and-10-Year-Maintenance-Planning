"""Model Validation and Out-of-Time Testing (2013-2022) (Step 7).

Trains strictly on historical records <= 2012 (zero future leakage), forecasts 2013-2022
for the baseline 2012 bridge cohort, compares against actual observed conditions,
and saves metrics and charts to outputs/evaluation/.
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EVAL_OUTPUT_DIR, PROCESSED_DATA_DIR, load_config
from src.deterioration_model import (
    CovariateDeteriorationModel,
    STATES,
    STATE_TO_IDX,
    build_transition_pairs,
    compute_empirical_2yr_matrix,
    compute_rating_8_to_7_case_study,
    convert_2yr_to_1yr_matrix,
    fit_mle_annual_markov,
    simulate_homogeneous_markov,
)

sns.set_theme(style="whitegrid", context="notebook")


def build_cohort_actuals_2013_2022(
    filtered_df: pd.DataFrame,
    cohort_ids: np.ndarray,
    start_year: int = 2013,
    end_year: int = 2022,
) -> pd.DataFrame:
    """Compute actual condition distribution for the baseline 2012 cohort in each year 2013-2022.

    Because bridges are inspected roughly every 2 years, for each year t in 2013..2022
    we take each cohort bridge's most recent observed inspection on or before year t
    (among bridges still present in the post-2012 inventory).
    """
    cohort_df = filtered_df[filtered_df["STRUCTURE_ID"].isin(cohort_ids)].copy()
    cohort_df = cohort_df[cohort_df["LOWEST_RATING"].notna()].sort_values(["STRUCTURE_ID", "INSPECT_YEAR"])

    rows = []
    for yr in range(start_year, end_year + 1):
        # Latest observed rating as of year `yr` for cohort bridges observed in or after 2011
        up_to_yr = cohort_df[cohort_df["INSPECT_YEAR"] <= yr]
        latest = up_to_yr.groupby("STRUCTURE_ID", as_index=False).tail(1)
        ratings = latest["LOWEST_RATING"].astype(int)
        counts = ratings.value_counts(normalize=True)
        row = {
            "YEAR": yr,
            "N_BRIDGES": int(len(latest)),
            "MEAN_RATING": float(ratings.mean()),
            "POOR_SHARE": float((ratings <= 4).mean()),
        }
        for s in STATES:
            row[f"SHARE_{s}"] = float(counts.get(s, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_distribution_metrics(actual_df: pd.DataFrame, pred_df: pd.DataFrame, model_name: str) -> Tuple[pd.DataFrame, Dict]:
    """Calculate year-by-year and aggregate forecast errors."""
    merged = actual_df.merge(pred_df, on="YEAR", suffixes=("_ACTUAL", "_PRED"))
    yearly_rows = []
    for _, row in merged.iterrows():
        act_dist = np.array([row[f"SHARE_{s}_ACTUAL"] for s in STATES])
        pred_dist = np.array([row[f"SHARE_{s}_PRED"] for s in STATES])
        tvd = 0.5 * float(np.sum(np.abs(act_dist - pred_dist)))
        dist_rmse = float(np.sqrt(np.mean((act_dist - pred_dist) ** 2)))
        mean_err = float(row["MEAN_RATING_PRED"] - row["MEAN_RATING_ACTUAL"])
        poor_err = float(row["POOR_SHARE_PRED"] - row["POOR_SHARE_ACTUAL"])
        yearly_rows.append(
            {
                "MODEL": model_name,
                "YEAR": int(row["YEAR"]),
                "MEAN_RATING_ACTUAL": round(float(row["MEAN_RATING_ACTUAL"]), 4),
                "MEAN_RATING_PRED": round(float(row["MEAN_RATING_PRED"]), 4),
                "MEAN_RATING_ABS_ERR": round(abs(mean_err), 4),
                "POOR_PCT_ACTUAL": round(float(row["POOR_SHARE_ACTUAL"]) * 100, 2),
                "POOR_PCT_PRED": round(float(row["POOR_SHARE_PRED"]) * 100, 2),
                "POOR_PCT_ABS_ERR": round(abs(poor_err) * 100, 2),
                "DIST_TVD_PCT": round(tvd * 100, 3),
                "DIST_RMSE_PCT": round(dist_rmse * 100, 3),
            }
        )
    yr_df = pd.DataFrame(yearly_rows)
    summary = {
        "model": model_name,
        "mean_rating_mae": round(float(yr_df["MEAN_RATING_ABS_ERR"].mean()), 4),
        "mean_rating_rmse": round(float(np.sqrt(np.mean((merged["MEAN_RATING_PRED"] - merged["MEAN_RATING_ACTUAL"]) ** 2))), 4),
        "poor_share_mae_pct_pts": round(float(yr_df["POOR_PCT_ABS_ERR"].mean()), 3),
        "avg_distribution_tvd_pct": round(float(yr_df["DIST_TVD_PCT"].mean()), 3),
        "final_2022_tvd_pct": round(float(yr_df.loc[yr_df["YEAR"] == yr_df["YEAR"].max(), "DIST_TVD_PCT"].iloc[0]), 3),
        "avg_distribution_rmse_pct": round(float(yr_df["DIST_RMSE_PCT"].mean()), 3),
    }
    return yr_df, summary


def evaluate_individual_transitions_2013_2022(
    test_pairs: pd.DataFrame,
    cov_model: CovariateDeteriorationModel,
    P1_mle: np.ndarray,
) -> Dict:
    """Evaluate out-of-sample bridge-level pair prediction accuracy on 2013-2022 inspections."""
    if len(test_pairs) == 0:
        return {"n_test_pairs": 0}

    cov_pred_expected = []
    mle_pred_expected = []
    cov_top1 = []
    cov_within1 = []
    mle_top1 = []
    mle_within1 = []
    actual_next = test_pairs["NEXT_RATING_MONOTONE"].to_numpy(dtype=int)

    # Precompute matrix powers for each delta_t
    p_powers = {dt: np.linalg.matrix_power(P1_mle, int(dt)) for dt in test_pairs["DELTA_T"].unique()}
    state_vals = np.array(STATES, dtype=float)

    for idx_row, (_, row) in enumerate(test_pairs.iterrows()):
        r = int(row["CURR_RATING"])
        dt = int(row["DELTA_T"])
        age = float(row["AGE_FOR_MODEL"]) if pd.notna(row["AGE_FOR_MODEL"]) else cov_model.age_median
        adt = float(row["ADT_FOR_MODEL"]) if pd.notna(row["ADT_FOR_MODEL"]) else cov_model.adt_median

        # Homogeneous MLE over dt
        p_mle = p_powers[dt][STATE_TO_IDX[r], :]
        mle_exp = float(np.dot(p_mle, state_vals))
        mle_mode = STATES[int(np.argmax(p_mle))]
        mle_pred_expected.append(mle_exp)
        mle_top1.append(int(mle_mode == actual_next[idx_row]))
        mle_within1.append(int(abs(mle_mode - actual_next[idx_row]) <= 1))

        # Covariate model propagated dt steps
        dist = np.zeros(len(STATES), dtype=float)
        dist[STATE_TO_IDX[r]] = 1.0
        for step in range(dt):
            next_d = np.zeros_like(dist)
            next_d[STATE_TO_IDX[0]] += dist[STATE_TO_IDX[0]]
            for sr in range(9, 0, -1):
                s_idx = STATE_TO_IDX[sr]
                if dist[s_idx] == 0:
                    continue
                h = float(cov_model.predict_annual_hazard(sr, np.array([age + step]), np.array([adt]))[0])
                d1, d2 = cov_model.drop_probs.get(sr, (1.0, 0.0))
                next_d[s_idx] += dist[s_idx] * (1.0 - h)
                if sr >= 2:
                    next_d[s_idx + 1] += dist[s_idx] * h * d1
                    next_d[s_idx + 2] += dist[s_idx] * h * d2
                else:
                    next_d[s_idx + 1] += dist[s_idx] * h
            dist = next_d
        cov_exp = float(np.dot(dist, state_vals))
        cov_mode = STATES[int(np.argmax(dist))]
        cov_pred_expected.append(cov_exp)
        cov_top1.append(int(cov_mode == actual_next[idx_row]))
        cov_within1.append(int(abs(cov_mode - actual_next[idx_row]) <= 1))

    cov_pred_expected = np.array(cov_pred_expected)
    mle_pred_expected = np.array(mle_pred_expected)
    return {
        "n_test_pairs": int(len(test_pairs)),
        "covariate_pair_mae": round(float(np.mean(np.abs(cov_pred_expected - actual_next))), 4),
        "covariate_pair_rmse": round(float(np.sqrt(np.mean((cov_pred_expected - actual_next) ** 2))), 4),
        "covariate_top1_accuracy_pct": round(float(np.mean(cov_top1) * 100), 2),
        "covariate_within1_accuracy_pct": round(float(np.mean(cov_within1) * 100), 2),
        "mle_markov_pair_mae": round(float(np.mean(np.abs(mle_pred_expected - actual_next))), 4),
        "mle_markov_pair_rmse": round(float(np.sqrt(np.mean((mle_pred_expected - actual_next) ** 2))), 4),
        "mle_top1_accuracy_pct": round(float(np.mean(mle_top1) * 100), 2),
        "mle_within1_accuracy_pct": round(float(np.mean(mle_within1) * 100), 2),
    }


def run_validation_and_generate_charts() -> Dict:
    """Run chronological train (<=2012) / test (2013-2022) validation and save outputs."""
    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    train_end = cfg["modeling"]["train_end_year"]
    test_start = cfg["modeling"]["test_start_year"]
    test_end = cfg["modeling"]["test_end_year"]

    df = pd.read_csv(PROCESSED_DATA_DIR / "filtered_bridge_data.csv", low_memory=False)

    # 1. Build chronological transition pairs STRICTLY <= 2012 for training
    train_pairs = build_transition_pairs(df, max_year=train_end, exclude_repairs_and_recon=True)
    test_pairs = build_transition_pairs(df, min_year=test_start, max_year=test_end, exclude_repairs_and_recon=True)

    # 2. Fit models on <= 2012 training data ONLY
    P2_emp, counts_2yr = compute_empirical_2yr_matrix(train_pairs, monotone=True)
    P1_root = convert_2yr_to_1yr_matrix(P2_emp)
    P1_mle = fit_mle_annual_markov(train_pairs)
    cov_model = CovariateDeteriorationModel().fit(train_pairs)

    # Rating 8 -> 7 specific calculation
    r8_to_7 = compute_rating_8_to_7_case_study(train_pairs, P1_root, P1_mle)

    # Save transition matrices
    pd.DataFrame(P2_emp, index=STATES, columns=STATES).round(5).to_csv(
        EVAL_OUTPUT_DIR / "transition_matrix_2yr_empirical.csv"
    )
    pd.DataFrame(P1_root, index=STATES, columns=STATES).round(5).to_csv(
        EVAL_OUTPUT_DIR / "transition_matrix_1yr_matrix_root.csv"
    )
    pd.DataFrame(P1_mle, index=STATES, columns=STATES).round(5).to_csv(
        EVAL_OUTPUT_DIR / "transition_matrix_1yr_mle.csv"
    )

    # 3. Baseline 2012 cohort (latest inspection <= 2012 among bridges active in 2010-2012)
    pre_2013 = df[(df["INSPECT_YEAR"] <= train_end) & (df["LOWEST_RATING"].notna())].sort_values(
        ["STRUCTURE_ID", "INSPECT_YEAR"]
    )
    cohort_2012 = pre_2013.groupby("STRUCTURE_ID", as_index=False).tail(1)
    cohort_2012 = cohort_2012[cohort_2012["INSPECT_YEAR"] >= train_end - 3].copy()
    cohort_ids = cohort_2012["STRUCTURE_ID"].to_numpy()

    actual_2013_2022 = build_cohort_actuals_2013_2022(df, cohort_ids, test_start, test_end)
    pred_root = simulate_homogeneous_markov(
        cohort_2012["LOWEST_RATING"].astype(int).to_numpy(), P1_root, test_end - train_end, train_end
    )
    pred_mle = simulate_homogeneous_markov(
        cohort_2012["LOWEST_RATING"].astype(int).to_numpy(), P1_mle, test_end - train_end, train_end
    )
    pred_cov = cov_model.simulate_cohort_distributions(cohort_2012, test_end - train_end, train_end)

    yr_root, sum_root = compute_distribution_metrics(actual_2013_2022, pred_root, "Markov_MatrixRoot_1yr")
    yr_mle, sum_mle = compute_distribution_metrics(actual_2013_2022, pred_mle, "Markov_MLE_1yr")
    yr_cov, sum_cov = compute_distribution_metrics(actual_2013_2022, pred_cov, "Age_Traffic_Covariate_Markov")

    all_yr_metrics = pd.concat([yr_cov, yr_mle, yr_root], ignore_index=True)
    all_yr_metrics.to_csv(EVAL_OUTPUT_DIR / "yearly_forecast_metrics_2013_2022.csv", index=False)
    actual_2013_2022.to_csv(EVAL_OUTPUT_DIR / "actual_distributions_2013_2022.csv", index=False)
    pred_cov.to_csv(EVAL_OUTPUT_DIR / "predicted_distributions_covariate_2013_2022.csv", index=False)
    pred_mle.to_csv(EVAL_OUTPUT_DIR / "predicted_distributions_mle_2013_2022.csv", index=False)

    pair_eval = evaluate_individual_transitions_2013_2022(test_pairs, cov_model, P1_mle)

    # ---------------- EVALUATION & MODEL VISUALIZATIONS ----------------
    # 0a. Annual Transition Matrix Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(
        pd.DataFrame(P2_emp, index=STATES, columns=STATES),
        annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[0],
    )
    axes[0].set_title("Observed 2-Year Transition Matrix P^(2) (Train <= 2012)")
    axes[0].set_xlabel("Rating at t + 2")
    axes[0].set_ylabel("Rating at t")

    sns.heatmap(
        pd.DataFrame(P1_mle, index=STATES, columns=STATES),
        annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=1, ax=axes[1],
    )
    axes[1].set_title("Estimated Annual Transition Matrix P^(1) via MLE (Train <= 2012)")
    axes[1].set_xlabel("Rating at t + 1")
    axes[1].set_ylabel("Rating at t")
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "00_transition_matrix_heatmap.png", dpi=150)
    plt.close(fig)

    # 0b. Age & Traffic Deterioration Curves (Annual decay probability by Age & ADT)
    ages_grid = np.linspace(0, 80, 81)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for r in [8, 7, 6, 5]:
        h_low = cov_model.predict_annual_hazard(r, ages_grid, np.full_like(ages_grid, 500.0)) * 100
        h_high = cov_model.predict_annual_hazard(r, ages_grid, np.full_like(ages_grid, 25000.0)) * 100
        axes[0].plot(ages_grid, h_low, linestyle="--", label=f"Rating {r} (Low ADT=500)")
        axes[0].plot(ages_grid, h_high, linewidth=2, label=f"Rating {r} (High ADT=25,000)")
    axes[0].set_title("Annual Deterioration Hazard vs. Age & Traffic (ADT)")
    axes[0].set_xlabel("Bridge Effective Age (Years)")
    axes[0].set_ylabel("Annual Probability of Dropping >= 1 Rating (%)")
    axes[0].legend(fontsize=8, ncol=2)

    # Expected rating curve from Rating 8 over 30 years under low vs high traffic
    for label, adt_val, col in [("Low Traffic (ADT=500)", 500.0, "#2a9d8f"),
                                 ("Median Traffic (ADT=3,000)", 3000.0, "#e9c46a"),
                                 ("High Traffic (ADT=30,000)", 30000.0, "#e76f51")]:
        dist = np.zeros(len(STATES))
        dist[STATE_TO_IDX[8]] = 1.0
        exp_curve = [8.0]
        for age_t in range(1, 31):
            nxt = np.zeros_like(dist)
            nxt[STATE_TO_IDX[0]] += dist[STATE_TO_IDX[0]]
            for sr in range(9, 0, -1):
                s_idx = STATE_TO_IDX[sr]
                if dist[s_idx] == 0:
                    continue
                h = float(cov_model.predict_annual_hazard(sr, np.array([float(age_t)]), np.array([adt_val]))[0])
                d1, d2 = cov_model.drop_probs.get(sr, (1.0, 0.0))
                nxt[s_idx] += dist[s_idx] * (1.0 - h)
                if sr >= 2:
                    nxt[s_idx + 1] += dist[s_idx] * h * d1
                    nxt[s_idx + 2] += dist[s_idx] * h * d2
                else:
                    nxt[s_idx + 1] += dist[s_idx] * h
            dist = nxt
            exp_curve.append(float(np.dot(dist, np.array(STATES, dtype=float))))
        axes[1].plot(range(0, 31), exp_curve, label=label, linewidth=2.2, color=col)
    axes[1].axhline(4.0, color="crimson", linestyle=":", label="Poor Threshold (4)")
    axes[1].set_title("Expected Condition Curve Starting from Rating 8")
    axes[1].set_xlabel("Years Elapsed")
    axes[1].set_ylabel("Expected Lowest Rating")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "00_age_traffic_deterioration_curves.png", dpi=150)
    plt.close(fig)

    # 1. Predicted vs Actual Bridge Condition Distribution (2022 horizon)
    act_2022 = actual_2013_2022[actual_2013_2022["YEAR"] == test_end].iloc[0]
    cov_2022 = pred_cov[pred_cov["YEAR"] == test_end].iloc[0]
    mle_2022 = pred_mle[pred_mle["YEAR"] == test_end].iloc[0]
    comp_2022 = pd.DataFrame({
        "Rating": STATES[::-1],
        "Actual (2022)": [act_2022[f"SHARE_{s}"] * 100 for s in STATES[::-1]],
        "Pred: Age+Traffic Markov": [cov_2022[f"SHARE_{s}"] * 100 for s in STATES[::-1]],
        "Pred: Homogeneous MLE Markov": [mle_2022[f"SHARE_{s}"] * 100 for s in STATES[::-1]],
    }).set_index("Rating")
    fig, ax = plt.subplots(figsize=(10, 5))
    comp_2022.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(f"Predicted vs. Actual Condition Rating Distribution in {test_end} (10-Year Out-of-Time Forecast)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Condition Rating (0 = Failed, 9 = Excellent)")
    ax.set_ylabel("Share of 2012 Baseline Cohort (%)")
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "01_predicted_vs_actual_distribution_2022.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted Rating Trends (2013-2022)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(actual_2013_2022["YEAR"], actual_2013_2022["MEAN_RATING"], "ko-", linewidth=2.5, label="Actual Observed")
    axes[0].plot(pred_cov["YEAR"], pred_cov["MEAN_RATING"], "b--s", linewidth=2, label="Age+Traffic Markov")
    axes[0].plot(pred_mle["YEAR"], pred_mle["MEAN_RATING"], "g:^", linewidth=2, label="Homogeneous MLE Markov")
    axes[0].set_title("Mean Condition Rating: Actual vs. Predicted (2013-2022)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Mean Lowest Rating")
    axes[0].legend()

    axes[1].plot(actual_2013_2022["YEAR"], actual_2013_2022["POOR_SHARE"] * 100, "ko-", linewidth=2.5, label="Actual Observed")
    axes[1].plot(pred_cov["YEAR"], pred_cov["POOR_SHARE"] * 100, "b--s", linewidth=2, label="Age+Traffic Markov")
    axes[1].plot(pred_mle["YEAR"], pred_mle["POOR_SHARE"] * 100, "g:^", linewidth=2, label="Homogeneous MLE Markov")
    axes[1].set_title("Share of Poor Bridges (<=4): Actual vs. Predicted (2013-2022)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Poor Bridges (%)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "02_actual_vs_predicted_trends.png", dpi=150)
    plt.close(fig)

    # 3. Forecast Error Over Time
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for mname, grp in all_yr_metrics.groupby("MODEL"):
        axes[0].plot(grp["YEAR"], grp["MEAN_RATING_ABS_ERR"], marker="o", label=mname)
        axes[1].plot(grp["YEAR"], grp["DIST_TVD_PCT"], marker="s", label=mname)
    axes[0].set_title("Mean Rating Absolute Error Over Forecast Horizon")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("|Pred Mean - Actual Mean|")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Distribution Total Variation Distance (TVD %) Over Time")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("TVD (%)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "03_forecast_error_over_time.png", dpi=150)
    plt.close(fig)

    # 4. Condition Rating Distribution for Each Year (2013-2022)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), sharey=True)
    ratings_asc = STATES[::-1]
    x_pos = np.arange(len(ratings_asc))
    for idx_y, yr in enumerate(range(test_start, test_end + 1)):
        ax = axes[idx_y // 5, idx_y % 5]
        a_row = actual_2013_2022[actual_2013_2022["YEAR"] == yr].iloc[0]
        p_row = pred_cov[pred_cov["YEAR"] == yr].iloc[0]
        a_vals = [a_row[f"SHARE_{s}"] * 100 for s in ratings_asc]
        p_vals = [p_row[f"SHARE_{s}"] * 100 for s in ratings_asc]
        ax.bar(x_pos - 0.18, a_vals, width=0.36, color="#264653", label="Actual")
        ax.bar(x_pos + 0.18, p_vals, width=0.36, color="#e76f51", alpha=0.85, label="Pred (Cov)")
        ax.set_title(f"{yr}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(ratings_asc, fontsize=7)
        if idx_y == 0:
            ax.legend(fontsize=7)
        if idx_y % 5 == 0:
            ax.set_ylabel("Share (%)")
    fig.suptitle("Yearly Condition Rating Distributions: Actual vs. Predicted (2013-2022)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EVAL_OUTPUT_DIR / "04_yearly_condition_distributions_2013_2022.png", dpi=150)
    plt.close(fig)

    eval_report = {
        "train_period": f"<= {train_end}",
        "test_period": f"{test_start}-{test_end}",
        "train_transition_pairs": int(len(train_pairs)),
        "test_transition_pairs": int(len(test_pairs)),
        "cohort_2012_size": int(len(cohort_2012)),
        "rating_8_to_7_analysis": r8_to_7,
        "fleet_distribution_metrics": [sum_cov, sum_mle, sum_root],
        "individual_transition_metrics": pair_eval,
    }
    (EVAL_OUTPUT_DIR / "evaluation_summary.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print("Model validation complete! Summary:", flush=True)
    print(json.dumps(eval_report, indent=2), flush=True)
    return eval_report


if __name__ == "__main__":
    run_validation_and_generate_charts()
