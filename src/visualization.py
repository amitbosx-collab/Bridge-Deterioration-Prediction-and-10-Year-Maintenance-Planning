"""Visualization generator for 10-year maintenance optimization outputs."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

from src.config import PLAN_OUTPUT_DIR

sns.set_theme(style="whitegrid", context="notebook")


def generate_maintenance_charts() -> None:
    """Create all required maintenance planning & strategy comparison charts."""
    PLAN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    med_df = pd.read_csv(PLAN_OUTPUT_DIR / "annual_summary_medium.csv")
    all_df = pd.read_csv(PLAN_OUTPUT_DIR / "all_scenarios_annual_summary.csv")
    comp_df = pd.read_csv(PLAN_OUTPUT_DIR / "strategy_and_budget_comparison.csv")

    none_df = med_df[med_df["STRATEGY"] == "no_maintenance"]
    wf_df = med_df[med_df["STRATEGY"] == "worst_first"]
    ilp_df = med_df[med_df["STRATEGY"] == "ilp_optimal"]

    # 1. Poor Bridges Comparison (No Maintenance vs Worst-First vs Proposed ILP - Medium 5% Budget)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(none_df["SIM_YEAR"], none_df["EXPECTED_POOR_BRIDGES"], "r--o", linewidth=2.3, label="No Maintenance")
    ax.plot(wf_df["SIM_YEAR"], wf_df["EXPECTED_POOR_BRIDGES"], "b-^", linewidth=2.2, label="Worst-First (Medium 5% Budget)")
    ax.plot(ilp_df["SIM_YEAR"], ilp_df["EXPECTED_POOR_BRIDGES"], "g-s", linewidth=2.5, label="Proposed ILP Optimal (Medium 5% Budget)")
    ax.set_title("Expected Number of Poor Bridges Over 10 Years (Medium 5% Budget)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Expected Number of Poor Bridges (Rating <= 4)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLAN_OUTPUT_DIR / "01_poor_bridges_strategy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Separate individual strategy panels (No Maintenance, Proposed ILP, Worst-First)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, sub, title, color in [
        (axes[0], none_df, "No-Maintenance Scenario", "#d62828"),
        (axes[1], ilp_df, "Proposed ILP Strategy (5%)", "#2a9d8f"),
        (axes[2], wf_df, "Worst-First Strategy (5%)", "#1d3557"),
    ]:
        ax.bar(sub["SIM_YEAR"], sub["EXPECTED_POOR_BRIDGES"], color=color, alpha=0.88)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Year")
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("Expected Poor Bridges")
    fig.suptitle("Poor Bridges Under Each Strategy (10-Year Horizon)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLAN_OUTPUT_DIR / "02_poor_bridges_panels.png", dpi=150)
    plt.close(fig)

    # 3. Annual Maintenance Expenditure vs Budget (Medium Budget)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = ilp_df["SIM_YEAR"]
    w = 0.36
    ax.bar(x - w / 2, ilp_df["ANNUAL_COST_USD"] / 1e6, width=w, color="#2a9d8f", label="Proposed ILP Spend")
    ax.bar(x + w / 2, wf_df["ANNUAL_COST_USD"] / 1e6, width=w, color="#457b9d", label="Worst-First Spend")
    budget_m = float(ilp_df["ANNUAL_BUDGET_USD"].iloc[0]) / 1e6
    ax.axhline(budget_m, color="crimson", linestyle="--", linewidth=2, label=f"Annual Budget Cap (${budget_m:.1f}M)")
    ax.set_title("Annual Maintenance Expenditure vs. Budget Ceiling (Hypothetical USD)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Expenditure ($ Millions USD)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLAN_OUTPUT_DIR / "03_annual_expenditure.png", dpi=150)
    plt.close(fig)

    # 4. Number of Repairs & Replacements per Year (Proposed ILP vs Worst-First)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    axes[0].bar(ilp_df["SIM_YEAR"], ilp_df["NUM_REPAIRED"], color="#52b788", label="Repaired")
    axes[0].bar(ilp_df["SIM_YEAR"], ilp_df["NUM_REPLACED"], bottom=ilp_df["NUM_REPAIRED"], color="#e76f51", label="Replaced")
    axes[0].set_title("Proposed ILP: Actions per Year")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Number of Bridges")
    axes[0].legend()

    axes[1].bar(wf_df["SIM_YEAR"], wf_df["NUM_REPAIRED"], color="#52b788", label="Repaired")
    axes[1].bar(wf_df["SIM_YEAR"], wf_df["NUM_REPLACED"], bottom=wf_df["NUM_REPAIRED"], color="#e76f51", label="Replaced")
    axes[1].set_title("Worst-First: Actions per Year")
    axes[1].set_xlabel("Year")
    axes[1].legend()
    fig.suptitle("Annual Repairs vs. Replacements (Medium 5% Budget)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLAN_OUTPUT_DIR / "04_repairs_and_replacements_per_year.png", dpi=150)
    plt.close(fig)

    # 5. Budget Sensitivity Analysis (Low 3%, Medium 5%, High 10%)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ilp_all = all_df[all_df["STRATEGY"].isin(["no_maintenance", "ilp_optimal"])].copy()
    for scen, grp in ilp_all.groupby("BUDGET_SCENARIO"):
        lbl = {"none": "No Maintenance (0%)", "low": "Low Budget (3%)", "medium": "Medium Budget (5%)", "high": "High Budget (10%)"}.get(scen, scen)
        axes[0].plot(grp["SIM_YEAR"], grp["EXPECTED_POOR_BRIDGES"], marker="o", linewidth=2, label=lbl)
    axes[0].set_title("ILP Poor Bridges Across Budget Scenarios")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Expected Poor Bridges in Fleet")
    axes[0].legend()

    comp_plot = comp_df[comp_df["BUDGET_SCENARIO"] != "none (0%)"].copy()
    sns.barplot(
        data=comp_plot,
        x="BUDGET_SCENARIO",
        y="YEAR10_EXPECTED_POOR_BRIDGES",
        hue="STRATEGY",
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Year-10 Poor Bridges: Budget Sensitivity & Strategy Comparison")
    axes[1].set_xlabel("Annual Budget Scenario")
    axes[1].set_ylabel("Year-10 Expected Poor Bridges")
    plt.tight_layout()
    fig.savefig(PLAN_OUTPUT_DIR / "05_budget_sensitivity_analysis.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    generate_maintenance_charts()
    print("Maintenance visualization charts saved to outputs/maintenance/", flush=True)
