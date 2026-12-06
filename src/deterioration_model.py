"""Bridge Deterioration Prediction Models (Step 6).

Implements:
    1. Homogeneous Discrete-Time Markov Chain (DTMC):
       - Empirical 2-year transition matrix P^(2) from delta_t == 2 observations
       - Exact single-step annual conversion for Rating 8 -> Rating 7:
         q_8 = 1 - sqrt(1 - p_{8-> <=7}^{(2)})
       - Full annual transition matrix P^(1) via generator / matrix-root and
         variable-interval Maximum Likelihood Estimation (MLE) across all delta_t.
    2. Covariate-Dependent (Age + Traffic) Annual Markov Deterioration Model:
       - Annual hazard h_r(x) = sigmoid(b0 + b1 * age_scaled + b2 * log_adt_scaled)
       - Exact multi-year likelihood: P(stay at r after dt years) = (1 - h_r(x))^dt
       - Also compares against a scikit-learn LogisticRegression baseline on dt==2
         converted to annual rates via 1 - sqrt(1 - p_2yr).

Strictly avoids future data leakage: all fitting functions accept only training rows
(e.g., INSPECT_YEAR <= 2012 when validating on 2013-2022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power, logm, expm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

STATES = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
STATE_TO_IDX = {s: i for i, s in enumerate(STATES)}
N_STATES = len(STATES)


def build_transition_pairs(
    df: pd.DataFrame,
    max_year: Optional[int] = None,
    min_year: Optional[int] = None,
    exclude_repairs_and_recon: bool = True,
) -> pd.DataFrame:
    """Build chronological consecutive inspection pairs (state_t -> state_{t+dt}) without leakage."""
    work = df.copy()
    if max_year is not None:
        work = work[work["INSPECT_YEAR"] <= max_year]
    if min_year is not None:
        work = work[work["INSPECT_YEAR"] >= min_year]

    work = work[work["LOWEST_RATING"].notna()].sort_values(["STRUCTURE_ID", "INSPECT_YEAR"]).copy()

    work["NEXT_INSPECT_YEAR"] = work.groupby("STRUCTURE_ID")["INSPECT_YEAR"].shift(-1)
    work["NEXT_RATING"] = work.groupby("STRUCTURE_ID")["LOWEST_RATING"].shift(-1)
    work["NEXT_TRANSITION_TYPE"] = work.groupby("STRUCTURE_ID")["TRANSITION_TYPE"].shift(-1)

    pairs = work.dropna(subset=["NEXT_INSPECT_YEAR", "NEXT_RATING"]).copy()
    pairs["DELTA_T"] = (pairs["NEXT_INSPECT_YEAR"] - pairs["INSPECT_YEAR"]).astype(int)
    pairs = pairs[(pairs["DELTA_T"] >= 1) & (pairs["DELTA_T"] <= 10)].copy()

    pairs["CURR_RATING"] = pairs["LOWEST_RATING"].astype(int)
    pairs["NEXT_RATING"] = pairs["NEXT_RATING"].astype(int)
    pairs["RATING_DIFF"] = pairs["NEXT_RATING"] - pairs["CURR_RATING"]

    if exclude_repairs_and_recon:
        # Exclude probable physical repairs and reconstructions from natural decay estimation
        # Small +1 non-poor inspector disagreement is capped as stationary (no decay) for natural decay modeling
        pairs = pairs[
            ~pairs["NEXT_TRANSITION_TYPE"].isin(
                ["UPWARD_RECONSTRUCTION_OR_REPLACEMENT", "UPWARD_PROBABLE_REPAIR"]
            )
        ].copy()

    # For natural deterioration modeling, treat minor +1 inspector disagreement as stationary (stay in curr state)
    pairs["NEXT_RATING_MONOTONE"] = np.minimum(pairs["NEXT_RATING"], pairs["CURR_RATING"])
    pairs["DETERIORATED"] = (pairs["NEXT_RATING_MONOTONE"] < pairs["CURR_RATING"]).astype(int)
    pairs["DROP_MAGNITUDE"] = (pairs["CURR_RATING"] - pairs["NEXT_RATING_MONOTONE"]).astype(int)

    # Clean predictors (impute missing age/ADT ONLY with training-set median later inside fit)
    pairs["AGE_FOR_MODEL"] = pairs["EFFECTIVE_AGE"].fillna(pairs["BRIDGE_AGE"])
    pairs["ADT_FOR_MODEL"] = pairs["ADT"]
    return pairs


def compute_empirical_2yr_matrix(pairs_df: pd.DataFrame, monotone: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute empirical 2-year transition matrix P^(2) from exact 2-year intervals."""
    p2_df = pairs_df[pairs_df["DELTA_T"] == 2].copy()
    target_col = "NEXT_RATING_MONOTONE" if monotone else "NEXT_RATING"

    counts = np.zeros((N_STATES, N_STATES), dtype=float)
    for _, row in p2_df.iterrows():
        i = STATE_TO_IDX[int(row["CURR_RATING"])]
        j = STATE_TO_IDX[int(row[target_col])]
        counts[i, j] += 1.0

    row_sums = counts.sum(axis=1, keepdims=True)
    # Laplace fallback for unobserved extreme low states (e.g., 0, 1)
    probs = np.zeros_like(counts)
    for i in range(N_STATES):
        if row_sums[i, 0] > 0:
            probs[i, :] = counts[i, :] / row_sums[i, 0]
        else:
            probs[i, i] = 1.0

    counts_df = pd.DataFrame(counts, index=STATES, columns=STATES)
    return probs, counts_df


def convert_2yr_to_1yr_matrix(p2: np.ndarray) -> np.ndarray:
    """Convert 2-year Markov transition matrix P^(2) to annual matrix P^(1) via matrix root / generator.

    Avoids naive division by 2; computes P^(1) = exp(0.5 * logm(P^(2))) (or fractional power)
    and projects rows onto the valid probability simplex (and monotone upper-triangular structure).
    """
    p2_reg = p2.copy()
    # Ensure strict upper-triangular positivity on main diagonal for stable matrix logarithm
    for i in range(N_STATES):
        if p2_reg[i, i] < 1e-6:
            p2_reg[i, i] = 1e-6
        p2_reg[i, :] /= p2_reg[i, :].sum()

    try:
        gen_2 = logm(p2_reg)
        p1_raw = np.real(expm(0.5 * gen_2))
    except Exception:
        p1_raw = np.real(fractional_matrix_power(p2_reg, 0.5))

    # Enforce valid stochastic matrix: non-negative and row sums == 1 (upper triangular for monotone decay)
    p1 = np.clip(p1_raw, 0.0, 1.0)
    for i in range(N_STATES):
        p1[i, :i] = 0.0  # No spontaneous upward improvement in natural decay matrix
        s = p1[i, :].sum()
        if s > 0:
            p1[i, :] /= s
        else:
            p1[i, i] = 1.0
    return p1


def fit_mle_annual_markov(pairs_df: pd.DataFrame) -> np.ndarray:
    """Estimate annual Markov matrix P^(1) via Maximum Likelihood across all inspection intervals delta_t.

    For each state r in {9,...,1}, parameterize annual retention p_{r,r} and drops r->r-1, r->r-2.
    For an observed transition (r -> s) over delta_t years, likelihood entry is [P_1^dt]_{r, s}.
    """
    # Group observed transitions by (curr, next, delta_t) for fast likelihood evaluation
    grouped = (
        pairs_df.groupby(["CURR_RATING", "NEXT_RATING_MONOTONE", "DELTA_T"])
        .size()
        .reset_index(name="n")
    )
    obs_by_dt: Dict[int, List[Tuple[int, int, int]]] = {}
    for _, r in grouped.iterrows():
        dt = int(r["DELTA_T"])
        obs_by_dt.setdefault(dt, []).append(
            (STATE_TO_IDX[int(r["CURR_RATING"])], STATE_TO_IDX[int(r["NEXT_RATING_MONOTONE"])], int(r["n"]))
        )

    # Start from 2-year matrix root as initial guess
    p2, _ = compute_empirical_2yr_matrix(pairs_df, monotone=True)
    p1_init = convert_2yr_to_1yr_matrix(p2)

    # Parameterize rows 0..8 (states 9..1): logits for [stay, drop1, drop2]; state 0 is absorbing
    # Map 2 params per state i in 0..8: logits for drop1 and drop2 (stay = 0 reference logit)
    init_theta = []
    for i in range(N_STATES - 1):
        stay = max(p1_init[i, i], 1e-4)
        d1 = max(p1_init[i, i + 1] if i + 1 < N_STATES else 1e-4, 1e-4)
        d2 = max(p1_init[i, i + 2] if i + 2 < N_STATES else 1e-5, 1e-5)
        init_theta.extend([np.log(d1 / stay), np.log(d2 / stay)])
    init_theta = np.array(init_theta, dtype=float)

    def unpack_matrix(theta: np.ndarray) -> np.ndarray:
        P = np.zeros((N_STATES, N_STATES), dtype=float)
        for i in range(N_STATES - 1):
            l1, l2 = theta[2 * i], theta[2 * i + 1]
            # Restrict large logits for numerical stability
            l1 = np.clip(l1, -12.0, 4.0)
            l2 = np.clip(l2, -14.0, 2.0)
            if i == N_STATES - 2:
                # State 1 can only stay at 1 or drop to 0
                denom = 1.0 + np.exp(l1)
                P[i, i] = 1.0 / denom
                P[i, i + 1] = np.exp(l1) / denom
            else:
                denom = 1.0 + np.exp(l1) + np.exp(l2)
                P[i, i] = 1.0 / denom
                P[i, i + 1] = np.exp(l1) / denom
                P[i, i + 2] = np.exp(l2) / denom
        P[N_STATES - 1, N_STATES - 1] = 1.0
        return P

    def neg_log_lik(theta: np.ndarray) -> float:
        P1 = unpack_matrix(theta)
        nll = 0.0
        for dt, entries in obs_by_dt.items():
            P_dt = np.linalg.matrix_power(P1, dt)
            for i, j, count in entries:
                prob = max(P_dt[i, j], 1e-12)
                nll -= count * np.log(prob)
        # Weak L2 regularization on logits to stabilize rare low-rating states (1, 2, 3)
        nll += 0.05 * float(np.sum(theta ** 2))
        return nll

    res = minimize(neg_log_lik, init_theta, method="BFGS", options={"maxiter": 200})
    return unpack_matrix(res.x)


@dataclass
class CovariateDeteriorationModel:
    """Age- and traffic-dependent annual Markov deterioration model.

    For each condition rating r in {9, 8, ..., 1}:
        Annual deterioration hazard:
            h_r(age, adt) = sigmoid(w0 + w1 * z_age + w2 * z_log_adt)
        Multi-year survival probability over delta_t years:
            P(stay at r after dt years) = (1 - h_r(x)) ** dt
        Conditional drop distribution (drop 1 vs drop 2) learned empirically per rating.
    """

    age_median: float = 0.0
    adt_median: float = 0.0
    scaler: StandardScaler = field(default_factory=StandardScaler)
    state_params: Dict[int, np.ndarray] = field(default_factory=dict)
    drop_probs: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    fallback_annual_hazard: Dict[int, float] = field(default_factory=dict)
    sklearn_2yr_models: Dict[int, LogisticRegression] = field(default_factory=dict)

    def _prepare_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> np.ndarray:
        age = df["AGE_FOR_MODEL"] if "AGE_FOR_MODEL" in df else df["EFFECTIVE_AGE"].fillna(df["BRIDGE_AGE"])
        age = age.fillna(self.age_median).clip(lower=0, upper=150).to_numpy(dtype=float)
        adt = df["ADT_FOR_MODEL"] if "ADT_FOR_MODEL" in df else df["ADT"]
        adt = adt.fillna(self.adt_median).clip(lower=0).to_numpy(dtype=float)
        log_adt = np.log10(adt + 1.0)
        X = np.column_stack([age, log_adt])
        if fit_scaler:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def fit(self, pairs_df: pd.DataFrame) -> "CovariateDeteriorationModel":
        """Fit per-state annual hazard models using MLE across multi-year inspection gaps."""
        age_series = pairs_df["AGE_FOR_MODEL"].dropna()
        adt_series = pairs_df["ADT_FOR_MODEL"].dropna()
        self.age_median = float(age_series.median()) if len(age_series) else 25.0
        self.adt_median = float(adt_series.median()) if len(adt_series) else 2000.0

        X_scaled = self._prepare_features(pairs_df, fit_scaler=True)
        work = pairs_df.copy()
        work["_z_age"] = X_scaled[:, 0]
        work["_z_adt"] = X_scaled[:, 1]

        for r in range(9, 0, -1):
            sub = work[work["CURR_RATING"] == r]
            if len(sub) < 30 or sub["DETERIORATED"].sum() < 5:
                # Sparse low rating: fallback to empirical pooled rate
                emp_rate = float(sub["DETERIORATED"].mean()) if len(sub) > 0 else 0.10
                mean_dt = float(sub["DELTA_T"].mean()) if len(sub) > 0 else 2.0
                ann_h = float(np.clip(1.0 - (1.0 - min(emp_rate, 0.95)) ** (1.0 / max(mean_dt, 1.0)), 0.01, 0.60))
                self.fallback_annual_hazard[r] = ann_h
                self.state_params[r] = np.array([np.log(ann_h / (1.0 - ann_h)), 0.0, 0.0])
                self.drop_probs[r] = (0.85, 0.15) if r >= 2 else (1.0, 0.0)
                continue

            X_r = np.column_stack([np.ones(len(sub)), sub["_z_age"].to_numpy(), sub["_z_adt"].to_numpy()])
            y_drop = sub["DETERIORATED"].to_numpy(dtype=float)
            dt_r = sub["DELTA_T"].to_numpy(dtype=float)

            # Fit exact multi-year hazard model: P(stay over dt) = (1 - sigmoid(X @ w))^dt
            def nll(w: np.ndarray) -> float:
                z = np.clip(X_r @ w, -15.0, 15.0)
                h = 1.0 / (1.0 + np.exp(-z))
                h = np.clip(h, 1e-7, 1.0 - 1e-7)
                surv_dt = np.power(1.0 - h, dt_r)
                p_drop_dt = np.clip(1.0 - surv_dt, 1e-9, 1.0 - 1e-9)
                surv_dt = np.clip(surv_dt, 1e-9, 1.0 - 1e-9)
                loss = -np.sum(y_drop * np.log(p_drop_dt) + (1.0 - y_drop) * np.log(surv_dt))
                # Light L2 regularization for generalization
                loss += 1.0 * float(np.sum(w[1:] ** 2)) + 0.01 * float(w[0] ** 2)
                return float(loss)

            emp_2yr = float(sub.loc[sub["DELTA_T"] == 2, "DETERIORATED"].mean()) if (sub["DELTA_T"] == 2).any() else float(sub["DETERIORATED"].mean())
            init_h = float(np.clip(1.0 - np.sqrt(max(1.0 - emp_2yr, 0.05)), 0.005, 0.5))
            w0 = np.array([np.log(init_h / (1.0 - init_h)), 0.0, 0.0])
            res = minimize(nll, w0, method="BFGS", options={"maxiter": 150})
            self.state_params[r] = res.x
            self.fallback_annual_hazard[r] = init_h

            # Conditional drop severity (drop 1 vs drop >=2) when deterioration happens
            drops = sub.loc[sub["DETERIORATED"] == 1, "DROP_MAGNITUDE"]
            if len(drops) > 0 and r >= 2:
                p_d1 = float((drops == 1).mean())
                p_d2 = 1.0 - p_d1
                self.drop_probs[r] = (p_d1, p_d2)
            else:
                self.drop_probs[r] = (1.0, 0.0)

            # Also fit a scikit-learn LogisticRegression baseline on dt==2 rows for comparison
            sub2 = sub[sub["DELTA_T"] == 2]
            if len(sub2) >= 30 and sub2["DETERIORATED"].nunique() == 2:
                lr = LogisticRegression(C=1.0, max_iter=500)
                lr.fit(sub2[["_z_age", "_z_adt"]].to_numpy(), sub2["DETERIORATED"].to_numpy())
                self.sklearn_2yr_models[r] = lr

        return self

    def predict_annual_hazard(self, rating: int, age: np.ndarray, adt: np.ndarray) -> np.ndarray:
        """Predict 1-year deterioration probability h_r(age, adt) for a vector of bridges at `rating`."""
        if rating <= 0:
            return np.zeros(len(age), dtype=float)
        age_clean = np.where(np.isnan(age), self.age_median, np.clip(age, 0.0, 150.0))
        adt_clean = np.where(np.isnan(adt), self.adt_median, np.clip(adt, 0.0, None))
        X = np.column_stack([age_clean, np.log10(adt_clean + 1.0)])
        X_s = self.scaler.transform(X)
        w = self.state_params[rating]
        z = np.clip(w[0] + w[1] * X_s[:, 0] + w[2] * X_s[:, 1], -15.0, 15.0)
        return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-5, 0.95)

    def predict_annual_transition_probs(self, rating: int, age: float, adt: float) -> np.ndarray:
        """Return valid 10-element annual transition vector over STATES [9..0] for a single bridge."""
        vec = np.zeros(N_STATES, dtype=float)
        if rating <= 0:
            vec[STATE_TO_IDX[0]] = 1.0
            return vec
        h = float(self.predict_annual_hazard(rating, np.array([age]), np.array([adt]))[0])
        p_d1, p_d2 = self.drop_probs.get(rating, (1.0, 0.0))
        idx = STATE_TO_IDX[rating]
        vec[idx] = 1.0 - h
        if rating >= 2:
            vec[idx + 1] = h * p_d1
            vec[idx + 2] = h * p_d2
        else:
            vec[idx + 1] = h
        vec /= vec.sum()
        return vec

    def simulate_cohort_distributions(
        self,
        initial_df: pd.DataFrame,
        horizon_years: int,
        start_year: int,
    ) -> pd.DataFrame:
        """Simulate annual condition state distribution forward by propagating each bridge's
        10-state probability vector year by year with updated bridge age.
        """
        n_bridges = len(initial_df)
        state_probs = np.zeros((n_bridges, N_STATES), dtype=float)
        init_ratings = initial_df["LOWEST_RATING"].astype(int).to_numpy()
        for b_i, r in enumerate(init_ratings):
            state_probs[b_i, STATE_TO_IDX[r]] = 1.0

        base_ages = initial_df["EFFECTIVE_AGE"].fillna(initial_df["BRIDGE_AGE"]).fillna(self.age_median).to_numpy(dtype=float)
        adts = initial_df["ADT"].fillna(self.adt_median).to_numpy(dtype=float)

        rows = []
        for step in range(1, horizon_years + 1):
            yr = start_year + step
            ages_t = base_ages + step
            next_probs = np.zeros_like(state_probs)
            # Absorbing state 0
            next_probs[:, STATE_TO_IDX[0]] += state_probs[:, STATE_TO_IDX[0]]
            for r in range(9, 0, -1):
                idx = STATE_TO_IDX[r]
                mass = state_probs[:, idx]
                if np.all(mass == 0):
                    continue
                h = self.predict_annual_hazard(r, ages_t, adts)
                p_d1, p_d2 = self.drop_probs.get(r, (1.0, 0.0))
                next_probs[:, idx] += mass * (1.0 - h)
                if r >= 2:
                    next_probs[:, idx + 1] += mass * h * p_d1
                    next_probs[:, idx + 2] += mass * h * p_d2
                else:
                    next_probs[:, idx + 1] += mass * h
            state_probs = next_probs
            shares = state_probs.mean(axis=0)
            mean_rating = float(np.sum(state_probs @ np.array(STATES, dtype=float)) / n_bridges)
            poor_share = float(state_probs[:, STATE_TO_IDX[4]:].sum(axis=1).mean())
            row = {"YEAR": yr, "MEAN_RATING": mean_rating, "POOR_SHARE": poor_share}
            for s in STATES:
                row[f"SHARE_{s}"] = float(shares[STATE_TO_IDX[s]])
            rows.append(row)
        return pd.DataFrame(rows)


def simulate_homogeneous_markov(
    initial_ratings: np.ndarray,
    P1: np.ndarray,
    horizon_years: int,
    start_year: int,
) -> pd.DataFrame:
    """Propagate initial rating distribution using homogeneous annual Markov matrix P1."""
    init_dist = np.zeros(N_STATES, dtype=float)
    for r in initial_ratings:
        init_dist[STATE_TO_IDX[int(r)]] += 1.0
    init_dist /= len(initial_ratings)

    rows = []
    dist = init_dist.copy()
    for step in range(1, horizon_years + 1):
        dist = dist @ P1
        dist = dist / dist.sum()
        mean_rating = float(np.dot(dist, np.array(STATES, dtype=float)))
        poor_share = float(dist[STATE_TO_IDX[4]:].sum())
        row = {"YEAR": start_year + step, "MEAN_RATING": mean_rating, "POOR_SHARE": poor_share}
        for s in STATES:
            row[f"SHARE_{s}"] = float(dist[STATE_TO_IDX[s]])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_rating_8_to_7_case_study(pairs_df: pd.DataFrame, P1_root: np.ndarray, P1_mle: np.ndarray) -> Dict:
    """Explicitly compute and explain the Rating 8 -> Rating 7 2-year vs annual transition probability."""
    sub2 = pairs_df[(pairs_df["CURR_RATING"] == 8) & (pairs_df["DELTA_T"] == 2)]
    n_obs = int(len(sub2))
    p_8_to_7_2yr = float((sub2["NEXT_RATING_MONOTONE"] == 7).mean()) if n_obs > 0 else 0.0
    p_8_to_any_lower_2yr = float((sub2["NEXT_RATING_MONOTONE"] < 8).mean()) if n_obs > 0 else 0.0
    p_8_stay_2yr = float((sub2["NEXT_RATING_MONOTONE"] == 8).mean()) if n_obs > 0 else 1.0

    # Method 1: Exact survival root conversion (non-naive)
    # P(stay at 8 for 2 years) = (1 - q_8)^2 => q_8 = 1 - sqrt(p_8_stay_2yr)
    annual_decay_root = 1.0 - float(np.sqrt(max(p_8_stay_2yr, 0.0)))
    naive_half = p_8_to_any_lower_2yr / 2.0

    return {
        "n_2yr_observations_from_8": n_obs,
        "observed_2yr_8_to_7_prob": round(p_8_to_7_2yr, 6),
        "observed_2yr_8_to_le7_prob": round(p_8_to_any_lower_2yr, 6),
        "observed_2yr_stay_8_prob": round(p_8_stay_2yr, 6),
        "annual_8_to_le7_survival_root": round(annual_decay_root, 6),
        "annual_8_to_7_matrix_root": round(float(P1_root[STATE_TO_IDX[8], STATE_TO_IDX[7]]), 6),
        "annual_8_to_7_mle_all_dt": round(float(P1_mle[STATE_TO_IDX[8], STATE_TO_IDX[7]]), 6),
        "naive_divide_by_2_comparison": round(naive_half, 6),
        "explanation": (
            "Over a 2-year interval, staying in Rating 8 requires surviving Year 1 AND Year 2: "
            "P(stay 2 yrs) = (1 - q_8)^2. Thus q_8 = 1 - sqrt(P(stay 2 yrs)), rather than p_2yr / 2 "
            "which ignores the second-order compounding term q_8^2 and multi-step drops (8->7->6)."
        ),
    }
