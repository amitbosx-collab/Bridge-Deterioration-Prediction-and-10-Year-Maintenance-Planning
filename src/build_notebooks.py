"""Generate the 4 academic case-study Jupyter notebooks in notebooks/."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

from src.config import PROJECT_ROOT

NB_DIR = PROJECT_ROOT / "notebooks"


def _make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def build_all_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 01_data_exploration.ipynb
    nb1 = _make_nb([
        nbf.v4.new_markdown_cell(
            "# Notebook 01: Exploratory Data Analysis (Georgia NBI 1992–2022)\n\n"
            "This notebook inspects the raw historical Georgia National Bridge Inventory (NBI) "
            "files downloaded from the official FHWA archive (`https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm`) "
            "and generates all exploratory visualizations in `outputs/eda/`."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
            "from src.config import EDA_OUTPUT_DIR, RAW_DATA_DIR\n"
            "from src.eda import run_eda"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Raw File Inventory\nLet's inspect the annual Georgia NBI files stored unmodified in `data/raw/fhwa_ga/`."
        ),
        nbf.v4.new_code_cell(
            "inv_df = pd.read_csv(RAW_DATA_DIR / 'dataset_inventory.csv')\n"
            "print(f'Total annual files: {len(inv_df)} | Total raw rows: {inv_df[\"num_records\"].sum():,}')\n"
            "inv_df[['year', 'filename', 'size_mb', 'num_records', 'num_columns']].head(10)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Run Exploratory Data Analysis & Inspect Statistical Summaries\n"
            "We examine condition rating distributions, missingness, duplicate snapshots, age, traffic (ADT), and material types."
        ),
        nbf.v4.new_code_cell(
            "eda_summary = run_eda()\n"
            "print(json.dumps(eda_summary, indent=2))"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv(EDA_OUTPUT_DIR / 'numeric_summary_statistics.csv', index_col=0)"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv(EDA_OUTPUT_DIR / 'missing_values_summary.csv').head(15)"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Key EDA Visualizations\n"
            "Below are the generated charts saved under `outputs/eda/`."
        ),
        nbf.v4.new_code_cell(
            "for img_path in sorted(EDA_OUTPUT_DIR.glob('*.png')):\n"
            "    print(img_path.name)\n"
            "    display(Image(filename=str(img_path), width=800))"
        ),
    ])
    nbf.write(nb1, NB_DIR / "01_data_exploration.ipynb")

    # 2. 02_data_cleaning.ipynb
    nb2 = _make_nb([
        nbf.v4.new_markdown_cell(
            "# Notebook 02: Data Cleaning, FHWA Decoding & Bridge Type Selection\n\n"
            "This notebook:\n"
            "1. Cleans raw Georgia NBI data without altering original files.\n"
            "2. Decodes FHWA categorical fields using `mtguide.pdf`.\n"
            "3. Deduplicates repeated annual snapshots by `(STRUCTURE_ID, INSPECT_YEAR)`.\n"
            "4. Investigates upward rating jumps (distinguishing reconstruction/repair from inspector disagreement).\n"
            "5. Evaluates Prestressed Concrete vs. Steel vs. Reinforced Concrete and filters to the selected bridge type."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import json\nimport pandas as pd\n"
            "from src.config import PROCESSED_DATA_DIR\n"
            "from src.data_cleaning import clean_georgia_nbi\n"
            "from src.preprocessing import run_bridge_type_selection_and_filter"
        ),
        nbf.v4.new_code_cell(
            "cleaned_df, clean_report = clean_georgia_nbi()\n"
            "print(json.dumps(clean_report, indent=2))"
        ),
        nbf.v4.new_markdown_cell(
            "## Transition Classification & Upward Rating Jumps\n"
            "Let's inspect how consecutive inspection transitions break down across natural decay, no-change, probable repairs, reconstruction, and minor `+1` inspector disagreement."
        ),
        nbf.v4.new_code_cell(
            "cleaned_df['TRANSITION_TYPE'].value_counts().to_frame('count')"
        ),
        nbf.v4.new_markdown_cell(
            "## Autonomous Bridge Type Evaluation & Selection\n"
            "We compare Prestressed Concrete, Steel, and Reinforced Concrete on quantity, 3+ inspection histories, component rating completeness, age/ADT availability, and transitions."
        ),
        nbf.v4.new_code_cell(
            "comp_df, filtered_df, selected_type = run_bridge_type_selection_and_filter()\n"
            "print(f'Selected Bridge Type: {selected_type}')\n"
            "comp_df"
        ),
    ])
    nbf.write(nb2, NB_DIR / "02_data_cleaning.ipynb")

    # 3. 03_deterioration_model.ipynb
    nb3 = _make_nb([
        nbf.v4.new_markdown_cell(
            "# Notebook 03: Bridge Deterioration Modeling & 2013–2022 Validation\n\n"
            "We fit deterioration models **strictly on historical inspections ≤ 2012** (no future data leakage):\n"
            "- Homogeneous 2-year Markov Matrix converted to 1-year via Matrix Logarithm/Root ($P_1 = P_2^{1/2}$)\n"
            "- Homogeneous Variable-Interval MLE Annual Markov Matrix across all $\\Delta t$\n"
            "- Age & Traffic Covariate-Dependent Annual Markov Hazard Model: $P(\\text{stay after } \\Delta t) = (1 - h_r(\\text{Age}, \\text{ADT}))^{\\Delta t}$\n\n"
            "Then we forecast 2013–2022 and compare against observed conditions."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
            "from src.config import EVAL_OUTPUT_DIR\n"
            "from src.model_evaluation import run_validation_and_generate_charts"
        ),
        nbf.v4.new_code_cell(
            "eval_report = run_validation_and_generate_charts()\n"
            "print('=== Rating 8 -> 7 Case Study ===')\n"
            "print(json.dumps(eval_report['rating_8_to_7_analysis'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "pd.DataFrame(eval_report['fleet_distribution_metrics'])"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv(EVAL_OUTPUT_DIR / 'transition_matrix_1yr_mle.csv', index_col=0)"
        ),
        nbf.v4.new_code_cell(
            "for img_path in sorted(EVAL_OUTPUT_DIR.glob('*.png')):\n"
            "    print(img_path.name)\n"
            "    display(Image(filename=str(img_path), width=800))"
        ),
    ])
    nbf.write(nb3, NB_DIR / "03_deterioration_model.ipynb")

    # 4. 04_maintenance_optimization.ipynb
    nb4 = _make_nb([
        nbf.v4.new_markdown_cell(
            "# Notebook 04: 10-Year Repair & Replacement Optimization\n\n"
            "Uses the fitted Age + Traffic deterioration model (1992–2022) and Rolling-Horizon Integer Linear Programming (`scipy.optimize.milp` HiGHS) "
            "to minimize Year-10 Poor bridges under hypothetical academic USD assumptions:\n"
            "- Repair: `$500/m²` (20% of replacement)\n"
            "- Replacement: `$2,500/m²`\n"
            "- Annual Budgets: Low (3%), Medium (5% primary), High (10%) of Total Replacement Value."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\n"
            "import json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
            "from src.config import OUTPUTS_DIR, PLAN_OUTPUT_DIR\n"
            "from src.maintenance_optimization import run_maintenance_optimization\n"
            "from src.visualization import generate_maintenance_charts"
        ),
        nbf.v4.new_code_cell(
            "opt_summary = run_maintenance_optimization()\n"
            "generate_maintenance_charts()\n"
            "print(json.dumps(opt_summary['cost_assumptions_hypothetical_usd'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv(PLAN_OUTPUT_DIR / 'strategy_and_budget_comparison.csv')"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv(PLAN_OUTPUT_DIR / 'annual_summary_medium.csv')"
        ),
        nbf.v4.new_code_cell(
            "for img_path in sorted(PLAN_OUTPUT_DIR.glob('*.png')):\n"
            "    print(img_path.name)\n"
            "    display(Image(filename=str(img_path), width=800))"
        ),
    ])
    nbf.write(nb4, NB_DIR / "04_maintenance_optimization.ipynb")
    print(f"Generated 4 notebooks in {NB_DIR}", flush=True)


if __name__ == "__main__":
    build_all_notebooks()
