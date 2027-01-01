"""Load the real policy file, confirm censoring, and build a derived panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CAUSE_CODE,
    HOLDOUT_ISSUE_YEAR_MIN,
    QUARTER_DAYS,
    RAW_PATH,
    TRAIN_ISSUE_YEAR_MAX,
)


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = [
        "issue.date",
        "duration",
        "acc.death.rider",
        "gender",
        "premium.frequency",
        "risk.state",
        "underwriting.age",
        "living.place",
        "annual.premium",
        "DJIA",
        "termination.cause",
        "surrender",
        "death",
        "other",
        "allcause",
    ]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if df.isna().any().any():
        raise ValueError("Raw file contains missing values.")
    return df


def prepare_policies(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["policy_id"] = np.arange(1, len(out) + 1)
    out["issue_date"] = pd.to_datetime(out["issue.date"])
    out["issue_year"] = out["issue_date"].dt.year.astype(int)
    out["surrender"] = out["surrender"].astype(int)
    out["death"] = out["death"].astype(int)
    out["other"] = out["other"].astype(int)
    out["allcause"] = out["allcause"].astype(int)
    out["event_code"] = out["termination.cause"].map(CAUSE_CODE)
    if out["event_code"].isna().any():
        unknown = sorted(out.loc[out["event_code"].isna(), "termination.cause"].unique())
        raise ValueError(f"Unknown termination.cause values: {unknown}")
    out["event_code"] = out["event_code"].astype(int)
    out["right_censored"] = (out["termination.cause"] == "in-force").astype(int)
    out["surrender_event"] = out["surrender"]
    out["cause_specific_censor"] = (out["surrender"] == 0).astype(int)
    out["n_panel_quarters"] = np.maximum(
        np.ceil(out["duration"].to_numpy() - 1e-12).astype(int), 1
    )
    out["obs_end_est"] = out["issue_date"] + pd.to_timedelta(
        out["duration"] * QUARTER_DAYS, unit="D"
    )
    out["cohort_split"] = np.where(
        out["issue_year"] <= TRAIN_ISSUE_YEAR_MAX, "train", "holdout"
    )
    if (out["issue_year"] >= HOLDOUT_ISSUE_YEAR_MIN).sum() == 0:
        raise ValueError("Holdout cohort is empty.")
    return out


def confirm_censoring(policies: pd.DataFrame) -> dict:
    inforce = policies[policies["termination.cause"] == "in-force"]
    ended = policies[policies["termination.cause"] != "in-force"]
    inforce_end_min = inforce["obs_end_est"].min()
    inforce_end_max = inforce["obs_end_est"].max()
    all_inforce_may_2010 = bool(
        (inforce["obs_end_est"] >= "2010-05-01").all()
        and (inforce["obs_end_est"] < "2010-06-01").all()
    )
    djia_inforce_unique = sorted(inforce["DJIA"].unique().tolist())
    djia_terminated_has_inforce_value = bool(
        np.isclose(ended["DJIA"], -0.38).any()
    )
    facts = {
        "n_policies": int(len(policies)),
        "n_inforce": int(len(inforce)),
        "n_surrender": int(policies["surrender"].sum()),
        "n_death": int(policies["death"].sum()),
        "n_other": int(policies["other"].sum()),
        "n_terminated": int(policies["allcause"].sum()),
        "censoring_rule": (
            "Policies with termination.cause equal to in-force are treated as "
            "right censored at the recorded duration. Death and other exits "
            "are competing events and are censored only in the cause specific "
            "surrender models."
        ),
        "inforce_duration_min": float(inforce["duration"].min()),
        "inforce_duration_max": float(inforce["duration"].max()),
        "inforce_obs_end_min": str(inforce_end_min.date()),
        "inforce_obs_end_max": str(inforce_end_max.date()),
        "all_inforce_obs_end_in_may_2010": all_inforce_may_2010,
        "ended_obs_end_max": str(ended["obs_end_est"].max().date()),
        "n_ended_obs_end_after_2010_05_31": int(
            (ended["obs_end_est"] > "2010-05-31").sum()
        ),
        "issue_date_min": str(policies["issue_date"].min().date()),
        "issue_date_max": str(policies["issue_date"].max().date()),
        "n_issue_year_2009": int((policies["issue_year"] == 2009).sum()),
        "djia_inforce_unique_values": djia_inforce_unique,
        "djia_equals_neg_0_38_iff_inforce": bool(
            np.isclose(inforce["DJIA"], -0.38).all()
            and (not djia_terminated_has_inforce_value)
        ),
        "flags_match_cause": bool(
            (
                (policies["surrender"] == 1)
                == (policies["termination.cause"] == "surrender")
            ).all()
            and (
                (policies["death"] == 1) == (policies["termination.cause"] == "death")
            ).all()
            and (
                (policies["other"] == 1) == (policies["termination.cause"] == "other")
            ).all()
            and (
                (policies["allcause"] == 0)
                == (policies["termination.cause"] == "in-force")
            ).all()
        ),
    }
    return facts


def build_panel(policies: pd.DataFrame) -> pd.DataFrame:
    counts = policies["n_panel_quarters"].to_numpy()
    policy_id = np.repeat(policies["policy_id"].to_numpy(), counts)
    quarter = np.concatenate([np.arange(1, k + 1) for k in counts])
    last = quarter == np.repeat(counts, counts)
    panel = pd.DataFrame(
        {
            "policy_id": policy_id,
            "policy_quarter": quarter,
            "is_last_quarter": last.astype(int),
        }
    )
    keep = [
        "policy_id",
        "issue_year",
        "cohort_split",
        "acc.death.rider",
        "gender",
        "premium.frequency",
        "risk.state",
        "underwriting.age",
        "living.place",
        "annual.premium",
        "duration",
        "surrender",
        "death",
        "other",
        "termination.cause",
        "right_censored",
    ]
    panel = panel.merge(policies[keep], on="policy_id", how="left", validate="many_to_one")
    panel["surrender_event"] = (
        (panel["is_last_quarter"] == 1) & (panel["surrender"] == 1)
    ).astype(int)
    panel["any_exit_event"] = (
        (panel["is_last_quarter"] == 1) & (panel["termination.cause"] != "in-force")
    ).astype(int)
    panel["early_duration"] = (panel["policy_quarter"] <= 8).astype(int)
    panel["quarter_bin"] = pd.cut(
        panel["policy_quarter"],
        bins=[0, 4, 8, 12, 20, 40, 80],
        labels=["q1_4", "q5_8", "q9_12", "q13_20", "q21_40", "q41_plus"],
    ).astype(str)
    return panel


def leakage_audit(panel: pd.DataFrame, feature_columns: list[str]) -> dict:
    forbidden = {
        "DJIA",
        "termination.cause",
        "surrender",
        "death",
        "other",
        "allcause",
        "duration",
        "surrender_event",
        "any_exit_event",
        "right_censored",
        "is_last_quarter",
    }
    overlap = sorted(set(feature_columns) & forbidden)
    return {
        "feature_columns": feature_columns,
        "forbidden_overlap": overlap,
        "leakage_free": len(overlap) == 0,
        "n_panel_rows": int(len(panel)),
        "n_panel_surrender_events": int(panel["surrender_event"].sum()),
    }
