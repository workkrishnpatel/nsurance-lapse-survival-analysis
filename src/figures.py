"""Publication quality figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURE_DIR

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 180,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)

PALETTE = {
    "surrender": "#1f4e79",
    "death": "#b85c38",
    "other": "#4f7d4a",
    "band": "#9bb7d4",
}


def _save(fig: plt.Figure, name: str) -> str:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_km(km_table: pd.DataFrame) -> str:
    km_table = km_table[km_table["time"] <= 60]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.step(
        km_table["time"],
        km_table["survival"],
        where="post",
        color=PALETTE["surrender"],
        lw=2,
        label="Kaplan Meier survival",
    )
    ax.fill_between(
        km_table["time"],
        km_table["survival_lower"],
        km_table["survival_upper"],
        step="post",
        color=PALETTE["band"],
        alpha=0.45,
        label="95 percent confidence band",
    )
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Duration in quarters")
    ax.set_ylabel("Probability of remaining unsurrendered")
    ax.set_title("Kaplan Meier curve for surrender")
    ax.legend(loc="lower left")
    return _save(fig, "fig01_kaplan_meier_surrender.png")


def plot_na(na_table: pd.DataFrame) -> str:
    na_table = na_table[na_table["time"] <= 60]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.step(
        na_table["time"],
        na_table["cumulative_hazard"],
        where="post",
        color=PALETTE["surrender"],
        lw=2,
        label="Nelson Aalen cumulative hazard",
    )
    ax.fill_between(
        na_table["time"],
        na_table["cumulative_hazard_lower"],
        na_table["cumulative_hazard_upper"],
        step="post",
        color=PALETTE["band"],
        alpha=0.45,
        label="95 percent confidence band",
    )
    ax.set_xlim(0, 60)
    ax.set_xlabel("Duration in quarters")
    ax.set_ylabel("Cumulative hazard of surrender")
    ax.set_title("Nelson Aalen cumulative hazard for surrender")
    ax.legend(loc="upper left")
    return _save(fig, "fig02_nelson_aalen_surrender.png")


def plot_cif(cif_table: pd.DataFrame) -> str:
    cif_table = cif_table[cif_table["time"] <= 60]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for cause in ["surrender", "death", "other"]:
        sub = cif_table[cif_table["cause"] == cause]
        ax.step(
            sub["time"],
            sub["cif"],
            where="post",
            color=PALETTE[cause],
            lw=2,
            label=cause.capitalize(),
        )
        ax.fill_between(
            sub["time"],
            sub["cif_lower"],
            sub["cif_upper"],
            step="post",
            color=PALETTE[cause],
            alpha=0.18,
        )
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("Duration in quarters")
    ax.set_ylabel("Cumulative incidence")
    ax.set_title("Competing risk cumulative incidence")
    ax.legend(loc="upper left")
    return _save(fig, "fig03_competing_risk_cif.png")


def plot_hazard_ratios(hr: pd.DataFrame) -> str:
    plot_df = hr.sort_values("hazard_ratio")
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    y = np.arange(len(plot_df))
    ax.errorbar(
        plot_df["hazard_ratio"],
        y,
        xerr=[
            plot_df["hazard_ratio"] - plot_df["hr_lower_95"],
            plot_df["hr_upper_95"] - plot_df["hazard_ratio"],
        ],
        fmt="o",
        color=PALETTE["surrender"],
        ecolor="#6b7c8a",
        capsize=3,
    )
    ax.axvline(1.0, color="#444444", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature"])
    ax.set_xlabel("Hazard ratio")
    ax.set_title("Cox hazard ratios for surrender")
    return _save(fig, "fig04_cox_hazard_ratios.png")


def plot_ph_check(ph_table: pd.DataFrame) -> str:
    plot_df = ph_table.copy()
    plot_df["feature"] = plot_df["feature"].astype(str)
    plot_df = plot_df.sort_values("p")
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    colors = ["#b85c38" if p < 0.05 else PALETTE["surrender"] for p in plot_df["p"]]
    ax.barh(
        plot_df["feature"],
        np.minimum(-np.log10(plot_df["p"].clip(lower=1e-12)), 12),
        color=colors,
    )
    ax.axvline(-np.log10(0.05), color="#444444", lw=1, ls="--", label="p = 0.05")
    ax.set_xlabel("Negative log10 p value from Schoenfeld rank test")
    ax.set_title("Proportional hazards check")
    ax.legend(loc="lower right")
    return _save(fig, "fig05_proportional_hazards_check.png")


def plot_duration_by_cause(policies: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    order = ["in-force", "surrender", "death", "other"]
    sns.boxplot(
        data=policies,
        x="termination.cause",
        y="duration",
        order=order,
        ax=ax,
        color="#d9e3ee",
        fliersize=1.5,
    )
    ax.set_xlabel("Termination cause")
    ax.set_ylabel("Duration in quarters")
    ax.set_title("Observed duration by termination cause")
    return _save(fig, "fig06_duration_by_cause.png")


def plot_discrete_hazard(panel_scored: pd.DataFrame) -> str:
    obs = (
        panel_scored.groupby("policy_quarter", as_index=False)
        .agg(
            observed=("surrender_event", "mean"),
            predicted=("predicted_hazard", "mean"),
            n=("surrender_event", "size"),
        )
    )
    obs = obs[(obs["policy_quarter"] <= 24) & (obs["n"] >= 200)]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(obs["policy_quarter"], obs["observed"], color=PALETTE["surrender"], lw=2, label="Observed")
    ax.plot(
        obs["policy_quarter"],
        obs["predicted"],
        color=PALETTE["death"],
        lw=2,
        label="Mean predicted hazard",
    )
    ax.set_xlabel("Policy quarter")
    ax.set_ylabel("Surrender hazard")
    ax.set_title("Holdout discrete time surrender hazard")
    ax.legend()
    return _save(fig, "fig07_discrete_hazard_holdout.png")


def plot_calibration(calib: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1, label="Perfect calibration")
    ax.plot(
        calib["mean_predicted"],
        calib["observed_rate"],
        marker="o",
        color=PALETTE["surrender"],
        lw=2,
        label="Holdout deciles",
    )
    ax.set_xlabel("Mean predicted eight quarter surrender probability")
    ax.set_ylabel("Observed surrender rate")
    ax.set_title("Holdout calibration by risk decile")
    ax.set_xlim(0, max(0.05, float(calib["mean_predicted"].max()) * 1.15))
    ax.set_ylim(0, max(0.05, float(calib["observed_rate"].max()) * 1.15))
    ax.legend(loc="upper left")
    return _save(fig, "fig08_holdout_calibration.png")


def plot_ranking(eligible: pd.DataFrame) -> str:
    tmp = eligible.copy()
    tmp["risk_decile"] = pd.qcut(
        tmp["pred_surrender_horizon"], 10, labels=False, duplicates="drop"
    )
    rates = tmp.groupby("risk_decile")["horizon_surrender"].mean()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.bar(rates.index.astype(int) + 1, rates.values, color=PALETTE["surrender"])
    ax.set_xlabel("Predicted risk decile, low to high")
    ax.set_ylabel("Observed eight quarter surrender rate")
    ax.set_title("Holdout risk ranking")
    ax.set_xticks(range(1, 11))
    return _save(fig, "fig09_holdout_risk_ranking.png")


def plot_retention(segments: pd.DataFrame) -> str:
    plot_df = segments[segments["segment"] != "infra_annual_and_first_horizon_surrender"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    x = np.arange(len(plot_df))
    width = 0.38
    ax.bar(
        x - width / 2,
        plot_df["observed_surrenders_within_horizon"],
        width=width,
        color=PALETTE["surrender"],
        label="Observed surrenders",
    )
    ax.bar(
        x + width / 2,
        plot_df["expected_surrenders_model"],
        width=width,
        color=PALETTE["death"],
        label="Expected surrenders from model",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["segment"], rotation=15, ha="right")
    ax.set_ylabel("Surrender count")
    ax.set_title("Holdout retention review segments")
    ax.legend()
    return _save(fig, "fig10_retention_segments.png")


def plot_djia_leakage(policies: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    sns.boxplot(
        data=policies,
        x="termination.cause",
        y="DJIA",
        order=["in-force", "surrender", "death", "other"],
        ax=ax,
        color="#f0d9c8",
        fliersize=1.5,
    )
    ax.set_xlabel("Termination cause")
    ax.set_ylabel("DJIA, standardized last observed variation")
    ax.set_title("DJIA leakage check by termination cause")
    return _save(fig, "fig11_djia_leakage.png")


def plot_issue_volume(policies: pd.DataFrame) -> str:
    yearly = (
        policies.groupby("issue_year", as_index=False)
        .agg(n=("policy_id", "size"), surrender_rate=("surrender", "mean"))
    )
    fig, ax1 = plt.subplots(figsize=(8.2, 5.2))
    ax1.bar(yearly["issue_year"], yearly["n"], color="#9bb7d4", label="Policies issued")
    ax2 = ax1.twinx()
    ax2.plot(
        yearly["issue_year"],
        yearly["surrender_rate"],
        color=PALETTE["surrender"],
        marker="o",
        label="Surrender share",
    )
    ax1.set_xlabel("Issue year")
    ax1.set_ylabel("Policy count")
    ax2.set_ylabel("Observed surrender share")
    ax1.set_title("Issue volume and observed surrender share")
    ax2.set_ylim(0, 0.7)
    return _save(fig, "fig12_issue_volume_surrender.png")
