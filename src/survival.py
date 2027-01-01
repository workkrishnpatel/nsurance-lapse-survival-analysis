"""Kaplan Meier, Nelson Aalen, competing risks, and Cox models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import (
    AalenJohansenFitter,
    CoxPHFitter,
    KaplanMeierFitter,
    NelsonAalenFitter,
)
from lifelines.statistics import proportional_hazard_test

from src.config import CATEGORICAL_FEATURES, PRIMARY_FEATURES


def fit_km_na_surrender(policies: pd.DataFrame) -> dict:
    km = KaplanMeierFitter(alpha=0.05)
    na = NelsonAalenFitter(alpha=0.05)
    t = policies["duration"]
    e = policies["surrender_event"]
    km.fit(t, event_observed=e, label="surrender")
    na.fit(t, event_observed=e, label="surrender")

    km_table = pd.DataFrame(
        {
            "time": km.survival_function_.index.to_numpy(),
            "survival": km.survival_function_["surrender"].to_numpy(),
            "survival_lower": km.confidence_interval_survival_function_[
                "surrender_lower_0.95"
            ].to_numpy(),
            "survival_upper": km.confidence_interval_survival_function_[
                "surrender_upper_0.95"
            ].to_numpy(),
        }
    )
    na_table = pd.DataFrame(
        {
            "time": na.cumulative_hazard_.index.to_numpy(),
            "cumulative_hazard": na.cumulative_hazard_["surrender"].to_numpy(),
            "cumulative_hazard_lower": na.confidence_interval_cumulative_hazard_[
                "surrender_lower_0.95"
            ].to_numpy(),
            "cumulative_hazard_upper": na.confidence_interval_cumulative_hazard_[
                "surrender_upper_0.95"
            ].to_numpy(),
        }
    )
    horizons = [4, 8, 12, 20, 40, 60]
    km_at = {}
    for h in horizons:
        surv = float(km.predict(h))
        km_at[str(h)] = {
            "survival": surv,
            "surrender_probability": 1.0 - surv,
        }
    median = km.median_survival_time_
    return {
        "km": km,
        "na": na,
        "km_table": km_table,
        "na_table": na_table,
        "km_at_horizons": km_at,
        "median_time_to_surrender_or_censor": None
        if not np.isfinite(median)
        else float(median),
        "n_events": int(e.sum()),
        "n_censored_cause_specific": int((e == 0).sum()),
    }


def fit_competing_risks(policies: pd.DataFrame) -> dict:
    results = {}
    tables = []
    horizons = [4, 8, 12, 20, 40, 60]
    cif_at = {}
    # Duration is stored to two decimals, so event times are heavily tied.
    # A deterministic jitter smaller than 0.0001 quarter breaks ties without
    # changing the reported time scale in any material way.
    jittered = policies["duration"].to_numpy() + policies["policy_id"].to_numpy() * 1e-8
    for cause, code in [("surrender", 1), ("death", 2), ("other", 3)]:
        aj = AalenJohansenFitter(calculate_variance=True, alpha=0.05, seed=2026)
        aj.fit(
            jittered,
            policies["event_code"],
            event_of_interest=code,
            label=cause,
        )
        cif = aj.cumulative_density_
        ci = aj.confidence_interval_
        cif_col = cif.columns[0]
        lower_col = [c for c in ci.columns if "lower" in c][0]
        upper_col = [c for c in ci.columns if "upper" in c][0]
        table = pd.DataFrame(
            {
                "time": cif.index.to_numpy(),
                "cause": cause,
                "cif": cif[cif_col].to_numpy(),
                "cif_lower": ci[lower_col].to_numpy(),
                "cif_upper": ci[upper_col].to_numpy(),
            }
        )
        tables.append(table)
        cif_at[cause] = {}
        for h in horizons:
            # last CIF at or before horizon
            sub = table[table["time"] <= h]
            value = float(sub["cif"].iloc[-1]) if len(sub) else 0.0
            cif_at[cause][str(h)] = value
        results[cause] = aj
    cif_table = pd.concat(tables, ignore_index=True)
    cif_at_quarter_60 = {
        cause: cif_at[cause]["60"] for cause in ["surrender", "death", "other"]
    }
    return {
        "fitters": results,
        "cif_table": cif_table,
        "cif_at_horizons": cif_at,
        "cif_at_quarter_60": cif_at_quarter_60,
        "tail_note": (
            "CIF after quarter 60 is unstable because few policies remain and "
            "one late surrender can move the estimate sharply. Reported curves "
            "and headline CIF values stop at quarter 60."
        ),
    }


def _cox_design(policies: pd.DataFrame, include_djia: bool = False) -> pd.DataFrame:
    cols = PRIMARY_FEATURES.copy()
    if include_djia:
        cols = cols + ["DJIA"]
    design = policies[cols + ["duration", "surrender_event"]].copy()
    design = pd.get_dummies(
        design,
        columns=[c for c in CATEGORICAL_FEATURES if c in design.columns],
        drop_first=True,
        dtype=float,
    )
    return design


def fit_cox_surrender(policies: pd.DataFrame, include_djia: bool = False) -> dict:
    design = _cox_design(policies, include_djia=include_djia)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(
        design,
        duration_col="duration",
        event_col="surrender_event",
        show_progress=False,
    )
    summary = cph.summary.reset_index().rename(columns={"covariate": "feature"})
    if "feature" not in summary.columns:
        summary = summary.rename(columns={summary.columns[0]: "feature"})
    ph = proportional_hazard_test(cph, design, time_transform="rank")
    ph_table = ph.summary.reset_index().rename(columns={"index": "feature"})
    if "feature" not in ph_table.columns:
        ph_table = ph_table.rename(columns={ph_table.columns[0]: "feature"})
    violated = ph_table.loc[ph_table["p"] < 0.05, "feature"].astype(str).tolist()
    hr = summary[
        ["feature", "coef", "exp(coef)", "se(coef)", "p", "exp(coef) lower 95%", "exp(coef) upper 95%"]
    ].copy()
    hr = hr.rename(
        columns={
            "exp(coef)": "hazard_ratio",
            "exp(coef) lower 95%": "hr_lower_95",
            "exp(coef) upper 95%": "hr_upper_95",
        }
    )
    return {
        "model": cph,
        "design": design,
        "concordance": float(cph.concordance_index_),
        "partial_aic": float(cph.AIC_partial_),
        "log_likelihood": float(cph.log_likelihood_),
        "n": int(len(design)),
        "n_events": int(design["surrender_event"].sum()),
        "hazard_ratios": hr,
        "ph_table": ph_table,
        "ph_violations_p_lt_0_05": violated,
        "include_djia": include_djia,
        "censoring_definition": (
            "Event is surrender. In force policies are right censored at the "
            "recorded duration. Death and other terminations are treated as "
            "censored at their exit time for this cause specific Cox model."
        ),
    }


def cox_holdout_concordance(train: pd.DataFrame, holdout: pd.DataFrame) -> float:
    fitted = fit_cox_surrender(train, include_djia=False)
    design = _cox_design(holdout, include_djia=False)
    # Align dummy columns with training design
    for col in fitted["design"].columns:
        if col not in design.columns:
            design[col] = 0.0
    design = design[fitted["design"].columns]
    return float(
        fitted["model"].score(design, scoring_method="concordance_index")
    )
