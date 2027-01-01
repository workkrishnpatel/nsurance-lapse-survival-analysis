"""End to end analysis on the real uslapseagent policies."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FIGURE_DIR,
    HORIZON_QUARTERS,
    METRICS_PATH,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RESUME_PATH,
    TRAIN_ISSUE_YEAR_MAX,
)
from src.data import (
    build_panel,
    confirm_censoring,
    leakage_audit,
    load_raw,
    prepare_policies,
)
from src.discrete import (
    DISCRETE_FEATURES,
    djia_sensitivity,
    fit_discrete_hazard,
    ranking_and_calibration,
)
from src.figures import (
    plot_calibration,
    plot_cif,
    plot_discrete_hazard,
    plot_djia_leakage,
    plot_duration_by_cause,
    plot_hazard_ratios,
    plot_issue_volume,
    plot_km,
    plot_na,
    plot_ph_check,
    plot_ranking,
    plot_retention,
)
from src.io_utils import ensure_dirs, write_json
from src.retention import build_retention_rule
from src.survival import (
    cox_holdout_concordance,
    fit_competing_risks,
    fit_cox_surrender,
    fit_km_na_surrender,
)


def _round_records(df: pd.DataFrame, digits: int = 6) -> list[dict]:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype(float).round(digits)
    return out.to_dict(orient="records")


def _resume_pointers(metrics: dict) -> dict:
    n = metrics["n_policies"]
    n_surr = metrics["event_counts"]["surrender"]
    n_panel = metrics["n_panel_rows"]
    c_index = metrics["cox"]["concordance_full"]
    cif8 = metrics["competing_risks"]["cif_at_horizons"]["surrender"]["8"]
    auc = metrics["discrete_time"]["holdout_horizon_auc"]
    review_n = metrics["retention"]["holdout_review_n_policies"]
    review_obs = metrics["retention"]["holdout_review_observed_surrenders_within_horizon"]
    review_exp = metrics["retention"]["holdout_review_expected_surrenders"]
    bullets = [
        (
            f"Analyzed {n:,} real US whole life policies and {n_panel:,} derived "
            f"policy quarter rows, with {n_surr:,} observed surrenders."
        ),
        (
            f"Cause specific Cox concordance for surrender was {c_index:.3f} after "
            f"censoring death, other exits, and in force policies."
        ),
        (
            f"Competing risk cumulative incidence of surrender reached {cif8:.3f} "
            f"by quarter 8, above death and other exits in this book."
        ),
        (
            f"Holdout eight quarter ranking AUC was {auc:.3f} on later issue "
            f"cohorts using features known without termination fields."
        ),
        (
            f"Holdout review list of {review_n:,} infra annual high risk policies "
            f"had {review_obs:,} observed and {review_exp:.1f} expected eight "
            f"quarter surrenders."
        ),
    ]
    counts = [len(t) for t in bullets]
    for t, nchar in zip(bullets, counts):
        if not (105 <= nchar <= 120):
            raise ValueError(f"Resume bullet length {nchar} outside 105 to 120: {t}")
        if "-" in t:
            raise ValueError(f"Resume bullet contains a hyphen: {t}")
    return {"bullets": bullets, "char_counts": counts}


def run() -> dict:
    ensure_dirs(PROCESSED_DIR, OUTPUT_DIR, FIGURE_DIR)

    raw = load_raw()
    policies = prepare_policies(raw)
    censoring = confirm_censoring(policies)
    panel = build_panel(policies)
    leak = leakage_audit(panel, DISCRETE_FEATURES)

    policies.to_parquet(PROCESSED_DIR / "policies.parquet", index=False)
    panel.to_parquet(PROCESSED_DIR / "policy_quarter_panel.parquet", index=False)

    km_na = fit_km_na_surrender(policies)
    km_na["km_table"].to_csv(PROCESSED_DIR / "kaplan_meier_surrender.csv", index=False)
    km_na["na_table"].to_csv(PROCESSED_DIR / "nelson_aalen_surrender.csv", index=False)

    cr = fit_competing_risks(policies)
    cr["cif_table"].to_csv(PROCESSED_DIR / "cumulative_incidence.csv", index=False)

    cox = fit_cox_surrender(policies, include_djia=False)
    cox["hazard_ratios"].to_csv(PROCESSED_DIR / "cox_hazard_ratios.csv", index=False)
    cox["ph_table"].to_csv(PROCESSED_DIR / "cox_ph_test.csv", index=False)

    train_pol = policies[policies["cohort_split"] == "train"]
    hold_pol = policies[policies["cohort_split"] == "holdout"]
    cox_hold_c = cox_holdout_concordance(train_pol, hold_pol)

    cox_djia = fit_cox_surrender(policies, include_djia=True)

    discrete = fit_discrete_hazard(panel)
    ranking = ranking_and_calibration(policies, discrete["model"], horizon=HORIZON_QUARTERS)
    ranking["calibration_table"].to_csv(
        PROCESSED_DIR / "holdout_calibration.csv", index=False
    )
    ranking["scored_policies"].to_parquet(
        PROCESSED_DIR / "policy_horizon_scores.parquet", index=False
    )
    discrete["holdout_scored"][
        ["policy_id", "policy_quarter", "surrender_event", "predicted_hazard"]
    ].to_parquet(PROCESSED_DIR / "holdout_panel_scores.parquet", index=False)

    retention = build_retention_rule(ranking["scored_policies"])
    retention["holdout_segments"].to_csv(
        PROCESSED_DIR / "retention_holdout_segments.csv", index=False
    )
    retention["full_segments"].to_csv(
        PROCESSED_DIR / "retention_full_segments.csv", index=False
    )

    djia = djia_sensitivity(policies)

    figures = {
        "kaplan_meier": plot_km(km_na["km_table"]),
        "nelson_aalen": plot_na(km_na["na_table"]),
        "competing_risks": plot_cif(cr["cif_table"]),
        "cox_hazard_ratios": plot_hazard_ratios(cox["hazard_ratios"]),
        "ph_check": plot_ph_check(cox["ph_table"]),
        "duration_by_cause": plot_duration_by_cause(policies),
        "discrete_hazard": plot_discrete_hazard(discrete["holdout_scored"]),
        "calibration": plot_calibration(ranking["calibration_table"]),
        "ranking": plot_ranking(ranking["holdout_eligible"]),
        "retention": plot_retention(retention["holdout_segments"]),
        "djia_leakage": plot_djia_leakage(policies),
        "issue_volume": plot_issue_volume(policies),
    }

    km8 = km_na["km_at_horizons"]["8"]
    metrics = {
        "n_policies": int(len(policies)),
        "n_panel_rows": int(len(panel)),
        "n_panel_surrender_events": int(panel["surrender_event"].sum()),
        "event_counts": {
            "in_force": int((policies["termination.cause"] == "in-force").sum()),
            "surrender": int(policies["surrender"].sum()),
            "death": int(policies["death"].sum()),
            "other": int(policies["other"].sum()),
            "terminated": int(policies["allcause"].sum()),
        },
        "censoring": censoring,
        "cohort_split": {
            "train_issue_year_max": TRAIN_ISSUE_YEAR_MAX,
            "n_train_policies": int((policies["cohort_split"] == "train").sum()),
            "n_holdout_policies": int((policies["cohort_split"] == "holdout").sum()),
            "n_train_panel_rows": int((panel["cohort_split"] == "train").sum()),
            "n_holdout_panel_rows": int((panel["cohort_split"] == "holdout").sum()),
        },
        "kaplan_meier_surrender": {
            "n_events": km_na["n_events"],
            "n_cause_specific_censored": km_na["n_censored_cause_specific"],
            "survival_at_quarter_8": km8["survival"],
            "surrender_km_probability_quarter_8": km8["surrender_probability"],
            "horizons": km_na["km_at_horizons"],
            "censoring_definition": (
                "Surrender is the event. In force, death, and other exits are "
                "treated as censored for the cause specific Kaplan Meier curve."
            ),
        },
        "nelson_aalen_surrender": {
            "cumulative_hazard_quarter_8": float(
                km_na["na"].cumulative_hazard_at_times(8).iloc[0]
            ),
            "cumulative_hazard_quarter_20": float(
                km_na["na"].cumulative_hazard_at_times(20).iloc[0]
            ),
        },
        "competing_risks": {
            "cif_at_horizons": cr["cif_at_horizons"],
            "cif_at_quarter_60": cr["cif_at_quarter_60"],
            "tail_note": cr["tail_note"],
        },
        "cox": {
            "concordance_full": cox["concordance"],
            "concordance_holdout": cox_hold_c,
            "partial_aic": cox["partial_aic"],
            "n_events": cox["n_events"],
            "censoring_definition": cox["censoring_definition"],
            "ph_violations_p_lt_0_05": cox["ph_violations_p_lt_0_05"],
            "hazard_ratios": _round_records(cox["hazard_ratios"]),
            "features_exclude_djia": True,
        },
        "djia_sensitivity": {
            **djia,
            "cox_concordance_with_djia": cox_djia["concordance"],
            "cox_concordance_without_djia": cox["concordance"],
        },
        "discrete_time": {
            "features": discrete["features"],
            "leakage_audit": leak,
            "train": discrete["train_eval"],
            "holdout_panel": discrete["holdout_eval"],
            "holdout_horizon_auc": ranking["horizon_auc"],
            "holdout_horizon_brier": ranking["horizon_brier"],
            "holdout_eligible_n": ranking["n_eligible"],
            "holdout_eligible_surrenders": ranking["n_eligible_surrenders"],
            "top_decile_observed_rate": ranking["top_decile_observed_rate"],
            "bottom_decile_observed_rate": ranking["bottom_decile_observed_rate"],
            "mean_predicted_eligible": ranking["mean_predicted_eligible"],
            "mean_observed_eligible": ranking["mean_observed_eligible"],
            "horizon_quarters": HORIZON_QUARTERS,
        },
        "retention": retention["recommendation"],
        "retention_holdout_segments": _round_records(retention["holdout_segments"]),
        "figures": {k: Path(v).name for k, v in figures.items()},
        "primary_models_exclude_djia": True,
        "synthetic_rows_generated": False,
    }

    write_json(METRICS_PATH, metrics)
    pointers = _resume_pointers(metrics)
    write_json(RESUME_PATH, pointers)
    write_json(PROCESSED_DIR / "censoring_confirmation.json", censoring)

    print(json.dumps(
        {
            "n_policies": metrics["n_policies"],
            "n_panel_rows": metrics["n_panel_rows"],
            "cox_concordance_full": metrics["cox"]["concordance_full"],
            "holdout_horizon_auc": metrics["discrete_time"]["holdout_horizon_auc"],
            "resume_char_counts": pointers["char_counts"],
        },
        indent=2,
    ))
    return metrics


def main() -> None:
    run()


if __name__ == "__main__":
    main()
