"""Discrete time surrender hazard on the derived policy quarter panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, HORIZON_QUARTERS, RANDOM_SEED

DISCRETE_NUMERIC = ["annual.premium", "issue_year", "policy_quarter"]
DISCRETE_CATEGORICAL = CATEGORICAL_FEATURES + ["quarter_bin"]
DISCRETE_FEATURES = DISCRETE_NUMERIC + DISCRETE_CATEGORICAL


def _make_model() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), DISCRETE_NUMERIC),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                DISCRETE_CATEGORICAL,
            ),
        ]
    )
    clf = LogisticRegression(
        max_iter=400,
        solver="lbfgs",
        random_state=RANDOM_SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_discrete_hazard(panel: pd.DataFrame) -> dict:
    train = panel[panel["cohort_split"] == "train"].copy()
    holdout = panel[panel["cohort_split"] == "holdout"].copy()
    model = _make_model()
    model.fit(train[DISCRETE_FEATURES], train["surrender_event"])

    def _eval(frame: pd.DataFrame, split_name: str) -> dict:
        proba = model.predict_proba(frame[DISCRETE_FEATURES])[:, 1]
        y = frame["surrender_event"].to_numpy()
        return {
            "split": split_name,
            "n_rows": int(len(frame)),
            "n_events": int(y.sum()),
            "auc": float(roc_auc_score(y, proba)),
            "brier": float(brier_score_loss(y, proba)),
            "mean_predicted": float(proba.mean()),
            "mean_observed": float(y.mean()),
            "proba": proba,
        }

    train_eval = _eval(train, "train")
    holdout_eval = _eval(holdout, "holdout")
    holdout = holdout.copy()
    holdout["predicted_hazard"] = holdout_eval["proba"]
    train = train.copy()
    train["predicted_hazard"] = train_eval["proba"]
    return {
        "model": model,
        "train_eval": {k: v for k, v in train_eval.items() if k != "proba"},
        "holdout_eval": {k: v for k, v in holdout_eval.items() if k != "proba"},
        "train_scored": train,
        "holdout_scored": holdout,
        "features": DISCRETE_FEATURES,
    }


def _policy_horizon_risk(
    policies: pd.DataFrame, model: Pipeline, horizon: int = HORIZON_QUARTERS
) -> pd.DataFrame:
    rows = []
    base = policies.copy()
    for q in range(1, horizon + 1):
        tmp = base.copy()
        tmp["policy_quarter"] = q
        tmp["quarter_bin"] = pd.cut(
            tmp["policy_quarter"],
            bins=[0, 4, 8, 12, 20, 40, 80],
            labels=["q1_4", "q5_8", "q9_12", "q13_20", "q21_40", "q41_plus"],
        ).astype(str)
        tmp["hazard"] = model.predict_proba(tmp[DISCRETE_FEATURES])[:, 1]
        rows.append(tmp[["policy_id", "hazard"]].rename(columns={"hazard": f"h{q}"}))
    hazards = rows[0]
    for extra in rows[1:]:
        hazards = hazards.merge(extra, on="policy_id")
    hcols = [f"h{q}" for q in range(1, horizon + 1)]
    surv = np.ones(len(hazards))
    for col in hcols:
        surv *= 1.0 - hazards[col].to_numpy()
    hazards["pred_surrender_horizon"] = 1.0 - surv
    out = policies.merge(hazards[["policy_id", "pred_surrender_horizon"]], on="policy_id")
    # Observed horizon outcome with a clear censoring rule:
    # surrender within horizon = 1
    # observed through horizon without surrender = 0
    # exit by death or other before horizon, or in force with duration < horizon = excluded
    surrendered_early = (out["surrender"] == 1) & (out["duration"] <= horizon)
    observed_through = out["duration"] >= horizon
    competing_before = (
        ((out["death"] == 1) | (out["other"] == 1)) & (out["duration"] < horizon)
    )
    censored_before = (out["right_censored"] == 1) & (out["duration"] < horizon)
    out["horizon_eligible"] = (
        surrendered_early | (observed_through & ~competing_before)
    ) & ~censored_before
    out["horizon_surrender"] = surrendered_early.astype(int)
    return out


def ranking_and_calibration(
    policies: pd.DataFrame, model: Pipeline, horizon: int = HORIZON_QUARTERS
) -> dict:
    scored = _policy_horizon_risk(policies, model, horizon=horizon)
    holdout = scored[scored["cohort_split"] == "holdout"].copy()
    eligible = holdout[holdout["horizon_eligible"]].copy()
    auc = float(
        roc_auc_score(eligible["horizon_surrender"], eligible["pred_surrender_horizon"])
    )
    brier = float(
        brier_score_loss(
            eligible["horizon_surrender"], eligible["pred_surrender_horizon"]
        )
    )
    eligible["risk_decile"] = pd.qcut(
        eligible["pred_surrender_horizon"],
        10,
        labels=False,
        duplicates="drop",
    )
    calib = (
        eligible.groupby("risk_decile", as_index=False)
        .agg(
            n=("policy_id", "size"),
            mean_predicted=("pred_surrender_horizon", "mean"),
            observed_rate=("horizon_surrender", "mean"),
            observed_surrenders=("horizon_surrender", "sum"),
        )
        .sort_values("risk_decile")
    )
    top = eligible[eligible["risk_decile"] == eligible["risk_decile"].max()]
    bottom = eligible[eligible["risk_decile"] == eligible["risk_decile"].min()]
    return {
        "scored_policies": scored,
        "holdout_eligible": eligible,
        "n_holdout_policies": int(len(holdout)),
        "n_eligible": int(len(eligible)),
        "n_eligible_surrenders": int(eligible["horizon_surrender"].sum()),
        "horizon_auc": auc,
        "horizon_brier": brier,
        "calibration_table": calib,
        "top_decile_observed_rate": float(top["horizon_surrender"].mean()),
        "bottom_decile_observed_rate": float(bottom["horizon_surrender"].mean()),
        "mean_predicted_eligible": float(eligible["pred_surrender_horizon"].mean()),
        "mean_observed_eligible": float(eligible["horizon_surrender"].mean()),
    }


def djia_sensitivity(policies: pd.DataFrame) -> dict:
    """Flag DJIA leakage with simple ranking diagnostics. Not used in primary models."""
    inforce = policies["termination.cause"] == "in-force"
    rule_pred_terminated = ~np.isclose(policies["DJIA"], -0.38)
    accuracy_terminated = float((rule_pred_terminated == (policies["allcause"] == 1)).mean())
    # Cause specific: can DJIA rank surrender? Use absolute deviation from inforce sentinel.
    score = np.abs(policies["DJIA"] + 0.38)
    from sklearn.metrics import roc_auc_score

    auc_any = float(roc_auc_score(policies["allcause"], score))
    auc_surrender = float(roc_auc_score(policies["surrender"], score))
    return {
        "inforce_djia_constant": bool(policies.loc[inforce, "DJIA"].nunique() == 1),
        "inforce_djia_value": float(policies.loc[inforce, "DJIA"].iloc[0]),
        "terminated_share_with_inforce_djia": float(
            np.isclose(policies.loc[~inforce, "DJIA"], -0.38).mean()
        ),
        "rule_djia_not_equal_sentinel_accuracy_for_termination": accuracy_terminated,
        "auc_abs_djia_gap_for_any_termination": auc_any,
        "auc_abs_djia_gap_for_surrender": auc_surrender,
        "note": (
            "DJIA is excluded from primary models because the in force sentinel "
            "value identifies administrative censoring and therefore leaks "
            "termination timing."
        ),
    }
