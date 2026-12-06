"""10-Year Bridge Repair and Replacement Optimization (Step 8).

Compares:
    1. No-Maintenance Baseline (DO_NOTHING)
    2. Fix-the-Worst-First Heuristic
    3. Proposed Rolling-Horizon Integer Linear Programming (ILP via PuLP)

Evaluates Low (3%), Medium (5% - Primary), and High (10%) annual budget scenarios
based on Total Replacement Value = Sum(Deck Area m^2 * $2,500 USD).

NOTE: Cost ($500/m^2 repair, $2,500/m^2 replacement) and budget percentages are
hypothetical academic assumptions configured in config.yaml, NOT official FHWA/GDOT prices.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.config import PLAN_OUTPUT_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR, load_config
from src.deterioration_model import (
    CovariateDeteriorationModel,
    STATES,
    STATE_TO_IDX,
    N_STATES,
    build_transition_pairs,
)

STATE_VALUES = np.array(STATES, dtype=float)
POOR_MASK = np.array([1.0 if s <= 4 else 0.0 for s in STATES], dtype=float)


def _step_one_year(
    probs: np.ndarray,
    ages: np.ndarray,
    adts: np.ndarray,
    model: CovariateDeteriorationModel,
) -> np.ndarray:
    """Propagate N x 10 bridge state probability vectors forward by 1 year."""
    nxt = np.zeros_like(probs)
    nxt[:, STATE_TO_IDX[0]] += probs[:, STATE_TO_IDX[0]]
    for r in range(9, 0, -1):
        idx = STATE_TO_IDX[r]
        mass = probs[:, idx]
        if np.all(mass == 0):
            continue
        h = model.predict_annual_hazard(r, ages, adts)
        d1, d2 = model.drop_probs.get(r, (1.0, 0.0))
        nxt[:, idx] += mass * (1.0 - h)
        if r >= 2:
            nxt[:, idx + 1] += mass * h * d1
            nxt[:, idx + 2] += mass * h * d2
        else:
            nxt[:, idx + 1] += mass * h
    return nxt


def _apply_repair_matrix(probs: np.ndarray, repair_gain: int = 2, repair_max: int = 8) -> np.ndarray:
    """Shift state probability mass upward by `repair_gain`, capped at `repair_max` (states <= 2 capped at 4)."""
    repaired = np.zeros_like(probs)
    for r in STATES:
        src = STATE_TO_IDX[r]
        if r <= 2:
            target_r = min(r + repair_gain, 4)
        elif r >= repair_max:
            target_r = r
        else:
            target_r = min(r + repair_gain, repair_max)
        dst = STATE_TO_IDX[target_r]
        repaired[:, dst] += probs[:, src]
    return repaired


def _horizon_poor_risk(
    probs: np.ndarray,
    ages: np.ndarray,
    adts: np.ndarray,
    remaining_years: int,
    model: CovariateDeteriorationModel,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate `remaining_years` forward with no further action; return (P(Poor at Year 10), E[Rating at Year 10])."""
    p = probs.copy()
    for s in range(remaining_years):
        p = _step_one_year(p, ages + s, adts, model)
    p_poor = p @ POOR_MASK
    exp_rating = p @ STATE_VALUES
    return p_poor, exp_rating


def prepare_baseline_fleet(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Extract latest observed record per bridge for the 10-year planning baseline."""
    df_valid = df[df["LOWEST_RATING"].notna()].sort_values(["STRUCTURE_ID", "INSPECT_YEAR"]).copy()

    # Fill missing DECK_AREA_SQM from bridge's own historical records if available
    hist_area = (
        df_valid[df_valid["DECK_AREA_SQM"].notna() & (df_valid["DECK_AREA_SQM"] > 0)]
        .groupby("STRUCTURE_ID")["DECK_AREA_SQM"]
        .last()
    )
    latest = df_valid.groupby("STRUCTURE_ID", as_index=False).tail(1).copy()
    # Keep active recent bridges (inspected in 2018-2022 so decommissioned 1990s bridges aren't planned)
    latest_yr = int(latest["INSPECT_YEAR"].max())
    latest = latest[latest["INSPECT_YEAR"] >= latest_yr - 4].copy()

    latest["DECK_AREA_SQM"] = latest["DECK_AREA_SQM"].fillna(latest["STRUCTURE_ID"].map(hist_area))
    n_missing_area = int((latest["DECK_AREA_SQM"].isna() | (latest["DECK_AREA_SQM"] <= 0)).sum())
    median_area = float(latest.loc[latest["DECK_AREA_SQM"] > 0, "DECK_AREA_SQM"].median())
    latest.loc[latest["DECK_AREA_SQM"].isna() | (latest["DECK_AREA_SQM"] <= 0), "DECK_AREA_SQM"] = median_area

    latest["BASE_AGE"] = latest["EFFECTIVE_AGE"].fillna(latest["BRIDGE_AGE"]).fillna(25.0).clip(lower=0, upper=120)
    median_adt = float(latest["ADT"].dropna().median()) if latest["ADT"].notna().any() else 2000.0
    latest["BASE_ADT"] = latest["ADT"].fillna(median_adt).clip(lower=0)
    latest = latest.reset_index(drop=True)

    meta = {
        "baseline_latest_year": latest_yr,
        "fleet_size": int(len(latest)),
        "median_deck_area_sqm": round(median_area, 2),
        "bridges_imputed_median_area": n_missing_area,
        "total_deck_area_sqm": round(float(latest["DECK_AREA_SQM"].sum()), 2),
        "initial_poor_bridges": int((latest["LOWEST_RATING"] <= 4).sum()),
        "initial_mean_rating": round(float(latest["LOWEST_RATING"].mean()), 4),
    }
    return latest, meta


def simulate_strategy(
    fleet: pd.DataFrame,
    model: CovariateDeteriorationModel,
    strategy: str,
    annual_budget: float,
    repair_cost_sqm: float,
    replace_cost_sqm: float,
    horizon_years: int = 10,
    repair_gain: int = 2,
    repair_max: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate 10-year deterioration and annual maintenance decisions (`no_maintenance`, `worst_first`, `ilp_optimal`)."""
    n = len(fleet)
    areas = fleet["DECK_AREA_SQM"].to_numpy(dtype=float, copy=True)
    repair_costs = areas * repair_cost_sqm
    replace_costs = areas * replace_cost_sqm
    adts = fleet["BASE_ADT"].to_numpy(dtype=float, copy=True)
    ages = fleet["BASE_AGE"].to_numpy(dtype=float, copy=True)
    bridge_ids = fleet["STRUCTURE_ID"].to_numpy(copy=True)
    base_year = int(fleet["INSPECT_YEAR"].max())

    probs = np.zeros((n, N_STATES), dtype=float)
    for i, r in enumerate(fleet["LOWEST_RATING"].astype(int).to_numpy()):
        probs[i, STATE_TO_IDX[r]] = 1.0

    annual_rows: List[Dict] = []
    schedule_rows: List[Dict] = []

    for yr_idx in range(1, horizon_years + 1):
        sim_year = base_year + yr_idx
        exp_ratings_start = probs @ STATE_VALUES
        poor_prob_start = probs @ POOR_MASK
        actions = np.array(["DO_NOTHING"] * n, dtype=object)
        yr_cost = 0.0

        if strategy == "no_maintenance" or annual_budget <= 0:
            pass

        elif strategy == "worst_first":
            # Eligible bridges: expected rating <= 6.5 (Fair/Poor/Serious/Critical)
            # Sort worst condition first (lowest expected rating, tie-break highest ADT)
            candidates = np.where(exp_ratings_start <= 6.5)[0]
            order = sorted(candidates, key=lambda i: (round(exp_ratings_start[i], 3), -adts[i]))
            rem_budget = annual_budget
            for i in order:
                if exp_ratings_start[i] <= 2.5:
                    # Critical: needs replacement if affordable
                    if replace_costs[i] <= rem_budget:
                        actions[i] = "REPLACE"
                        rem_budget -= replace_costs[i]
                        yr_cost += replace_costs[i]
                else:
                    # Repair if affordable, else if poor and replacement affordable
                    if repair_costs[i] <= rem_budget:
                        actions[i] = "REPAIR"
                        rem_budget -= repair_costs[i]
                        yr_cost += repair_costs[i]
                    elif exp_ratings_start[i] <= 4.5 and replace_costs[i] <= rem_budget:
                        actions[i] = "REPLACE"
                        rem_budget -= replace_costs[i]
                        yr_cost += replace_costs[i]

        elif strategy == "ilp_optimal":
            rem_years = horizon_years - yr_idx + 1
            # Compute Year-10 expected Poor probability under all 3 actions
            p_poor_none, er_none = _horizon_poor_risk(probs, ages, adts, rem_years, model)

            probs_rep = _apply_repair_matrix(probs, repair_gain, repair_max)
            p_poor_rep, er_rep = _horizon_poor_risk(probs_rep, ages, adts, rem_years, model)

            probs_repl = np.zeros_like(probs)
            probs_repl[:, STATE_TO_IDX[9]] = 1.0
            p_poor_repl, er_repl = _horizon_poor_risk(probs_repl, np.zeros(n), adts, rem_years, model)

            # Objective reduction per bridge: minimize expected Poor probability in Year 10
            # Small tie-breakers: preserve rating (+0.0001 * er) and prefer cost-effective repairs (-1e-9 * cost)
            score_none = p_poor_none - 0.0001 * er_none
            score_rep = p_poor_rep - 0.0001 * er_rep
            score_repl = p_poor_repl - 0.0001 * er_repl

            gain_rep = score_none - score_rep - 1e-9 * repair_costs
            gain_repl = score_none - score_repl - 1e-9 * replace_costs

            # Engineering constraint: never intervene on bridges already in Good/Very Good/Excellent condition (> 6.5)
            cand_idx = np.where(
                (exp_ratings_start <= 6.5) & ((gain_rep > 1e-4) | (gain_repl > 1e-4))
            )[0]

            if len(cand_idx) > 0:
                # Build Binary ILP via SciPy HiGHS (scipy.optimize.milp)
                # Decision variables: for each candidate bridge k, x_rep (if eligible) and x_repl (if eligible)
                var_entries: List[Tuple[int, str, float, float]] = []  # (bridge_idx, action_name, gain, cost)
                bridge_var_indices: Dict[int, List[int]] = {}
                for i in cand_idx:
                    ii = int(i)
                    if gain_rep[ii] > 1e-4 and repair_costs[ii] <= annual_budget and exp_ratings_start[ii] > 2.0:
                        v_idx = len(var_entries)
                        var_entries.append((ii, "REPAIR", float(gain_rep[ii]), float(repair_costs[ii])))
                        bridge_var_indices.setdefault(ii, []).append(v_idx)
                    if gain_repl[ii] > 1e-4 and replace_costs[ii] <= annual_budget:
                        v_idx = len(var_entries)
                        var_entries.append((ii, "REPLACE", float(gain_repl[ii]), float(replace_costs[ii])))
                        bridge_var_indices.setdefault(ii, []).append(v_idx)

                n_vars = len(var_entries)
                if n_vars > 0:
                    # Maximize sum(gain * x) == Minimize sum(-gain * x)
                    c_obj = np.array([-entry[2] for entry in var_entries], dtype=float)
                    rows_A, cols_A, vals_A = [], [], []
                    ub_list = []

                    # Row 0: Annual budget constraint sum(cost * x) <= annual_budget
                    for v_idx, entry in enumerate(var_entries):
                        rows_A.append(0)
                        cols_A.append(v_idx)
                        vals_A.append(entry[3])
                    ub_list.append(float(annual_budget))

                    # Rows 1..M: At most 1 action per bridge (x_rep + x_repl <= 1)
                    row_idx = 1
                    for ii, v_list in bridge_var_indices.items():
                        if len(v_list) > 1:
                            for v_idx in v_list:
                                rows_A.append(row_idx)
                                cols_A.append(v_idx)
                                vals_A.append(1.0)
                            ub_list.append(1.0)
                            row_idx += 1

                    A_mat = csc_matrix((vals_A, (rows_A, cols_A)), shape=(row_idx, n_vars))
                    cons = LinearConstraint(A_mat, lb=np.full(row_idx, -np.inf), ub=np.array(ub_list, dtype=float))
                    res = milp(
                        c=c_obj,
                        integrality=np.ones(n_vars, dtype=int),
                        bounds=Bounds(0, 1),
                        constraints=cons,
                        options={"time_limit": 20.0},
                    )
                    if res.x is not None:
                        for v_idx, val in enumerate(res.x):
                            if val > 0.5:
                                b_idx, act_name, _, act_cost = var_entries[v_idx]
                                actions[b_idx] = act_name
                                yr_cost += act_cost
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Verify strict budget adherence
        assert yr_cost <= annual_budget + 1e-3, f"Budget exceeded in year {yr_idx}: {yr_cost} > {annual_budget}"

        # Apply chosen actions before annual natural deterioration
        rep_mask = actions == "REPAIR"
        repl_mask = actions == "REPLACE"

        if np.any(rep_mask):
            probs[rep_mask] = _apply_repair_matrix(probs[rep_mask], repair_gain, repair_max)
        if np.any(repl_mask):
            probs[repl_mask] = 0.0
            probs[repl_mask, STATE_TO_IDX[9]] = 1.0
            ages[repl_mask] = 0.0

        # Propagate 1 year of natural deterioration (including repaired and replaced bridges)
        probs = _step_one_year(probs, ages, adts, model)
        ages = ages + 1.0

        exp_ratings_end = probs @ STATE_VALUES
        poor_prob_end = probs @ POOR_MASK
        expected_poor_count = float(poor_prob_end.sum())
        likely_poor_count = int((exp_ratings_end <= 4.5).sum())

        annual_rows.append(
            {
                "STRATEGY": strategy,
                "YEAR_INDEX": yr_idx,
                "SIM_YEAR": sim_year,
                "ANNUAL_BUDGET_USD": round(annual_budget, 2),
                "ANNUAL_COST_USD": round(yr_cost, 2),
                "REMAINING_BUDGET_USD": round(annual_budget - yr_cost, 2),
                "BUDGET_UTILIZATION_PCT": round((yr_cost / annual_budget * 100.0) if annual_budget > 0 else 0.0, 2),
                "NUM_REPAIRED": int(rep_mask.sum()),
                "NUM_REPLACED": int(repl_mask.sum()),
                "NUM_DO_NOTHING": int((actions == "DO_NOTHING").sum()),
                "EXPECTED_POOR_BRIDGES": round(expected_poor_count, 2),
                "POOR_BRIDGES_PCT": round(expected_poor_count / n * 100.0, 2),
                "LIKELY_POOR_COUNT_ROUNDED": likely_poor_count,
                "MEAN_EXPECTED_RATING": round(float(exp_ratings_end.mean()), 4),
            }
        )

        # Record bridge-level schedule rows (for all repaired/replaced bridges + summary tracking)
        for i in range(n):
            if actions[i] != "DO_NOTHING" or yr_idx in (1, horizon_years):
                act_cost = repair_costs[i] if actions[i] == "REPAIR" else (replace_costs[i] if actions[i] == "REPLACE" else 0.0)
                schedule_rows.append(
                    {
                        "YEAR_INDEX": yr_idx,
                        "SIM_YEAR": sim_year,
                        "STRUCTURE_ID": bridge_ids[i],
                        "DECK_AREA_SQM": round(areas[i], 2),
                        "ADT": int(round(adts[i])),
                        "EXPECTED_RATING_START": round(float(exp_ratings_start[i]), 3),
                        "POOR_PROB_START": round(float(poor_prob_start[i]), 4),
                        "ACTION": actions[i],
                        "ACTION_COST_USD": round(float(act_cost), 2),
                        "EXPECTED_RATING_END": round(float(exp_ratings_end[i]), 3),
                        "POOR_PROB_END": round(float(poor_prob_end[i]), 4),
                    }
                )

    return pd.DataFrame(annual_rows), pd.DataFrame(schedule_rows)


def run_maintenance_optimization() -> Dict:
    """Fit full historical deterioration model (1992-2022) and run 10-year maintenance optimization."""
    PLAN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    repair_cost_sqm = float(cfg["maintenance_costs"]["repair_cost_per_sqm"])
    replace_cost_sqm = float(cfg["maintenance_costs"]["replacement_cost_per_sqm"])
    horizon_years = int(cfg["planning"]["horizon_years"])
    repair_gain = int(cfg["planning"]["repair_rating_gain"])
    repair_max = int(cfg["planning"]["repair_max_rating"])

    df = pd.read_csv(PROCESSED_DATA_DIR / "filtered_bridge_data.csv", low_memory=False)
    full_pairs = build_transition_pairs(df, exclude_repairs_and_recon=True)
    full_model = CovariateDeteriorationModel().fit(full_pairs)

    fleet, fleet_meta = prepare_baseline_fleet(df)
    total_replacement_value = float((fleet["DECK_AREA_SQM"] * replace_cost_sqm).sum())

    budgets = {
        "low": total_replacement_value * float(cfg["budget_scenarios"]["low"]),
        "medium": total_replacement_value * float(cfg["budget_scenarios"]["medium"]),
        "high": total_replacement_value * float(cfg["budget_scenarios"]["high"]),
    }

    # 1. No-Maintenance baseline
    ann_none, sched_none = simulate_strategy(
        fleet, full_model, "no_maintenance", 0.0, repair_cost_sqm, replace_cost_sqm,
        horizon_years, repair_gain, repair_max,
    )

    all_annual_frames = [ann_none.assign(BUDGET_SCENARIO="none")]
    scenario_summary_rows = [
        {
            "BUDGET_SCENARIO": "none (0%)",
            "STRATEGY": "No Maintenance",
            "ANNUAL_BUDGET_USD": 0.0,
            "TOTAL_10YR_SPEND_USD": 0.0,
            "TOTAL_REPAIRS": 0,
            "TOTAL_REPLACEMENTS": 0,
            "YEAR10_EXPECTED_POOR_BRIDGES": float(ann_none.iloc[-1]["EXPECTED_POOR_BRIDGES"]),
            "YEAR10_POOR_PCT": float(ann_none.iloc[-1]["POOR_BRIDGES_PCT"]),
            "YEAR10_MEAN_RATING": float(ann_none.iloc[-1]["MEAN_EXPECTED_RATING"]),
        }
    ]

    primary_schedule = None
    primary_annual_ilp = None
    primary_annual_wf = None

    for scen_name in ["low", "medium", "high"]:
        b_amt = budgets[scen_name]
        b_pct = int(round(float(cfg["budget_scenarios"][scen_name]) * 100))

        ann_wf, _ = simulate_strategy(
            fleet, full_model, "worst_first", b_amt, repair_cost_sqm, replace_cost_sqm,
            horizon_years, repair_gain, repair_max,
        )
        ann_ilp, sched_ilp = simulate_strategy(
            fleet, full_model, "ilp_optimal", b_amt, repair_cost_sqm, replace_cost_sqm,
            horizon_years, repair_gain, repair_max,
        )

        all_annual_frames.append(ann_wf.assign(BUDGET_SCENARIO=scen_name))
        all_annual_frames.append(ann_ilp.assign(BUDGET_SCENARIO=scen_name))

        for label, frame in [("Worst-First", ann_wf), ("Proposed ILP Optimal", ann_ilp)]:
            scenario_summary_rows.append(
                {
                    "BUDGET_SCENARIO": f"{scen_name} ({b_pct}%)",
                    "STRATEGY": label,
                    "ANNUAL_BUDGET_USD": round(b_amt, 2),
                    "TOTAL_10YR_SPEND_USD": round(float(frame["ANNUAL_COST_USD"].sum()), 2),
                    "TOTAL_REPAIRS": int(frame["NUM_REPAIRED"].sum()),
                    "TOTAL_REPLACEMENTS": int(frame["NUM_REPLACED"].sum()),
                    "YEAR10_EXPECTED_POOR_BRIDGES": float(frame.iloc[-1]["EXPECTED_POOR_BRIDGES"]),
                    "YEAR10_POOR_PCT": float(frame.iloc[-1]["POOR_BRIDGES_PCT"]),
                    "YEAR10_MEAN_RATING": float(frame.iloc[-1]["MEAN_EXPECTED_RATING"]),
                }
            )

        if scen_name == cfg["budget_scenarios"]["primary_scenario"]:
            primary_schedule = sched_ilp
            primary_annual_ilp = ann_ilp
            primary_annual_wf = ann_wf

    # Save exact primary deliverable: outputs/10_year_repair_plan.csv
    primary_schedule.to_csv(OUTPUTS_DIR / "10_year_repair_plan.csv", index=False)

    # Save detailed annual & cross-scenario tables
    all_annual_df = pd.concat(all_annual_frames, ignore_index=True)
    all_annual_df.to_csv(PLAN_OUTPUT_DIR / "all_scenarios_annual_summary.csv", index=False)

    med_comp = pd.concat([ann_none, primary_annual_wf, primary_annual_ilp], ignore_index=True)
    med_comp.to_csv(PLAN_OUTPUT_DIR / "annual_summary_medium.csv", index=False)

    summary_df = pd.DataFrame(scenario_summary_rows)
    summary_df.to_csv(PLAN_OUTPUT_DIR / "strategy_and_budget_comparison.csv", index=False)

    # Save no-action Year-1..10 trajectory + fleet baseline for Streamlit
    fleet.to_csv(PROCESSED_DATA_DIR / "baseline_fleet_2022.csv", index=False)

    opt_summary = {
        "fleet_metadata": fleet_meta,
        "cost_assumptions_hypothetical_usd": {
            "repair_cost_per_sqm": repair_cost_sqm,
            "replacement_cost_per_sqm": replace_cost_sqm,
            "total_replacement_value_usd": round(total_replacement_value, 2),
            "low_annual_budget_3pct_usd": round(budgets["low"], 2),
            "medium_annual_budget_5pct_usd": round(budgets["medium"], 2),
            "high_annual_budget_10pct_usd": round(budgets["high"], 2),
        },
        "scenario_comparison": scenario_summary_rows,
    }
    (PLAN_OUTPUT_DIR / "optimization_summary.json").write_text(json.dumps(opt_summary, indent=2), encoding="utf-8")
    print("10-year maintenance optimization complete!", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    return opt_summary


if __name__ == "__main__":
    run_maintenance_optimization()
