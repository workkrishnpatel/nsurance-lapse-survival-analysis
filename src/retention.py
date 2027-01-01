"""Retention review rule based on predicted risk. No causal save rate is claimed."""

from __future__ import annotations

import pandas as pd

from src.config import HORIZON_QUARTERS


def build_retention_rule(scored_policies: pd.DataFrame) -> dict:
    """
    Review rule for historical book analysis:
    prioritize policies with infra annual premium frequency and predicted
    eight quarter surrender probability in the top quartile of the holdout
    issue cohort. Counts are expected surrenders under the fitted model and
    observed historical surrenders. This is a review list, not a causal save estimate.
    """
    holdout = scored_policies[scored_policies["cohort_split"] == "holdout"].copy()
    threshold = float(holdout["pred_surrender_horizon"].quantile(0.75))
    holdout["high_risk"] = holdout["pred_surrender_horizon"] >= threshold
    holdout["review_flag"] = holdout["high_risk"] & (
        holdout["premium.frequency"] == "InfraAnnual"
    )

    def _segment_table(frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        specs = [
            ("all_holdout", frame),
            ("high_risk_top_quartile", frame[frame["high_risk"]]),
            ("infra_annual", frame[frame["premium.frequency"] == "InfraAnnual"]),
            ("review_list", frame[frame["review_flag"]]),
            (
                "infra_annual_and_first_horizon_surrender",
                frame[
                    (frame["premium.frequency"] == "InfraAnnual")
                    & (frame["surrender"] == 1)
                    & (frame["duration"] <= HORIZON_QUARTERS)
                ],
            ),
        ]
        for name, sub in specs:
            within = (
                (sub["surrender"] == 1) & (sub["duration"] <= HORIZON_QUARTERS)
            )
            rows.append(
                {
                    "segment": name,
                    "n_policies": int(len(sub)),
                    "observed_surrenders_within_horizon": int(within.sum()),
                    "observed_horizon_surrender_rate": float(within.mean())
                    if len(sub)
                    else 0.0,
                    "observed_surrenders_any_time": int(sub["surrender"].sum()),
                    "expected_surrenders_model": float(
                        sub["pred_surrender_horizon"].sum()
                    )
                    if len(sub)
                    else 0.0,
                    "mean_predicted_horizon_risk": float(
                        sub["pred_surrender_horizon"].mean()
                    )
                    if len(sub)
                    else 0.0,
                }
            )
        return pd.DataFrame(rows)

    holdout_table = _segment_table(holdout)

    # Full book descriptive segments using observed outcomes, plus model scores.
    full = scored_policies.copy()
    full_threshold = float(full["pred_surrender_horizon"].quantile(0.75))
    full["high_risk"] = full["pred_surrender_horizon"] >= full_threshold
    full["review_flag"] = full["high_risk"] & (
        full["premium.frequency"] == "InfraAnnual"
    )
    full_table = _segment_table(full)

    review = holdout_table[holdout_table["segment"] == "review_list"].iloc[0]
    recommendation = {
        "rule": (
            "On the holdout issue cohort, review policies with infra annual "
            "premium frequency whose predicted eight quarter surrender "
            "probability is in the top quartile of that cohort."
        ),
        "holdout_risk_threshold": threshold,
        "holdout_review_n_policies": int(review["n_policies"]),
        "holdout_review_observed_surrenders_within_horizon": int(
            review["observed_surrenders_within_horizon"]
        ),
        "holdout_review_expected_surrenders": float(
            review["expected_surrenders_model"]
        ),
        "holdout_review_observed_horizon_surrender_rate": float(
            review["observed_horizon_surrender_rate"]
        ),
        "holdout_review_observed_surrenders_any_time": int(
            review["observed_surrenders_any_time"]
        ),
        "causal_save_rate_claimed": False,
        "note": (
            "Expected counts are sums of predicted horizon probabilities. "
            "They are not estimates of surrenders prevented by outreach."
        ),
    }
    return {
        "holdout_segments": holdout_table,
        "full_segments": full_table,
        "recommendation": recommendation,
        "scored_full": full,
        "scored_holdout": holdout,
    }
