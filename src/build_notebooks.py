"""Create the five portfolio notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

AUTHOR = """**Author:** Krishn Patel
**Program:** M.Sc. Mathematics, 2025 to 2027
**Affiliation:** Department of Mathematics, IIT Bombay
"""

SETUP = '''from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "data" / "raw" / "uslapseagent.csv").exists():
    ROOT = ROOT.parent
RAW = ROOT / "data" / "raw" / "uslapseagent.csv"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
metrics = json.loads((OUT / "metrics.json").read_text())
print("project root", ROOT)
'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def write_nb(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = NB / name
    nbf.write(nb, path)
    print("wrote", path)


def notebook_01():
    write_nb(
        "01_exploratory_data_analysis.ipynb",
        [
            md("# Exploratory data analysis\n\n" + AUTHOR),
            md(
                "This notebook inspects the real policy extract. No rows are simulated. "
                "Duration is measured in quarters. Termination cause is observed for ended policies, "
                "while in force policies remain under observation at study close."
            ),
            code(SETUP),
            code(
                "raw = pd.read_csv(RAW)\n"
                "print(raw.shape)\n"
                "print(raw.columns.tolist())\n"
                "raw.head()"
            ),
            md("## Termination counts and duration"),
            code(
                "print(raw['termination.cause'].value_counts())\n"
                "print(raw.groupby('termination.cause')['duration'].describe())\n"
                "print('missing', int(raw.isna().sum().sum()))"
            ),
            code(
                "fig, ax = plt.subplots(figsize=(8, 4.8))\n"
                "raw.boxplot(column='duration', by='termination.cause', ax=ax)\n"
                "ax.set_title('Observed duration by termination cause')\n"
                "ax.set_xlabel('Termination cause')\n"
                "ax.set_ylabel('Duration in quarters')\n"
                "plt.suptitle('')\n"
                "plt.show()"
            ),
            md("## Issue cohorts and surrender share"),
            code(
                "raw['issue_year'] = pd.to_datetime(raw['issue.date']).dt.year\n"
                "yearly = raw.groupby('issue_year').agg(n=('duration','size'), surrender_rate=('surrender','mean'))\n"
                "print(yearly)\n"
                "print('issue date min', raw['issue.date'].min(), 'max', raw['issue.date'].max())"
            ),
            md(
                "Earlier cohorts have had more time to surrender, so the crude surrender share falls in later issue years. "
                "That pattern is expected under right censoring and is not by itself evidence of a product change."
            ),
            md("## Attribute frequencies"),
            code(
                "for col in ['acc.death.rider','gender','premium.frequency','risk.state','underwriting.age','living.place']:\n"
                "    print('\\n', col)\n"
                "    print(raw.groupby(col).agg(n=('surrender','size'), surrender_rate=('surrender','mean'), median_duration=('duration','median')))"
            ),
            md(
                "Infra annual premium frequency has a higher observed surrender share than annual payment. "
                "These are crude rates and do not adjust for follow up time."
            ),
        ],
    )


def notebook_02():
    write_nb(
        "02_data_preprocessing_and_feature_engineering.ipynb",
        [
            md("# Data preprocessing and feature engineering\n\n" + AUTHOR),
            md(
                "This notebook confirms the censoring rule, builds the derived policy quarter panel, "
                "and checks that termination fields and DJIA stay out of the primary feature set."
            ),
            code(SETUP),
            code(
                "import sys\n"
                "sys.path.append(str(ROOT))\n"
                "from src.data import load_raw, prepare_policies, confirm_censoring, build_panel, leakage_audit\n"
                "from src.discrete import DISCRETE_FEATURES\n"
                "policies = prepare_policies(load_raw(RAW))\n"
                "censoring = confirm_censoring(policies)\n"
                "print(json.dumps(censoring, indent=2))"
            ),
            md(
                "## Censoring confirmation\n\n"
                "Every in force policy reconstructs to an observation end in May 2010 when duration in quarters "
                "is converted with 365.25 / 4 days. The analysis therefore treats termination cause equal to "
                "in force as right censoring at the recorded duration."
            ),
            code(
                "panel = build_panel(policies)\n"
                "print('policies', len(policies))\n"
                "print('panel rows', len(panel))\n"
                "print('panel surrender events', int(panel['surrender_event'].sum()))\n"
                "print(panel.head())"
            ),
            md(
                "The panel is a derived view of the real policies. Each policy contributes one row for each "
                "observed policy quarter. A surrender event is marked only in the last observed quarter of a surrendered policy."
            ),
            code(
                "audit = leakage_audit(panel, DISCRETE_FEATURES)\n"
                "print(json.dumps(audit, indent=2))\n"
                "print('DJIA unique values among in force', policies.loc[policies['termination.cause']=='in-force','DJIA'].unique())\n"
                "print(metrics['djia_sensitivity'])"
            ),
            md(
                "DJIA equals negative 0.38 for every in force policy and for no terminated policy. "
                "That sentinel leaks study end status, so DJIA is excluded from primary models."
            ),
            code(
                "print(policies['cohort_split'].value_counts())\n"
                "print(panel.groupby('cohort_split').size())"
            ),
        ],
    )


def notebook_03():
    write_nb(
        "03_model_training_and_evaluation.ipynb",
        [
            md("# Model training and evaluation\n\n" + AUTHOR),
            md(
                "The pipeline already fitted the primary models. This notebook reloads those results, "
                "refits the cause specific Cox model for inspection, and reports holdout ranking metrics."
            ),
            code(SETUP),
            code(
                "from IPython.display import Image, display\n"
                "for name in [\n"
                "    'fig01_kaplan_meier_surrender.png',\n"
                "    'fig02_nelson_aalen_surrender.png',\n"
                "    'fig03_competing_risk_cif.png',\n"
                "]:\n"
                "    display(Image(filename=str(FIG / name)))"
            ),
            md("## Kaplan Meier, Nelson Aalen, and competing risks"),
            code(
                "print('KM quarter 8', metrics['kaplan_meier_surrender']['horizons']['8'])\n"
                "print('NA', metrics['nelson_aalen_surrender'])\n"
                "print('CIF quarter 8', {k: v['8'] for k,v in metrics['competing_risks']['cif_at_horizons'].items()})\n"
                "print('CIF quarter 60', metrics['competing_risks']['cif_at_quarter_60'])"
            ),
            md(
                "Surrender is the dominant exit. Death and other termination have much smaller cumulative incidence. "
                "Kaplan Meier one minus survival is slightly higher than the surrender cumulative incidence because competing exits are censored in the Kaplan Meier calculation."
            ),
            md("## Cox model"),
            code(
                "import sys\n"
                "sys.path.append(str(ROOT))\n"
                "from src.data import load_raw, prepare_policies\n"
                "from src.survival import fit_cox_surrender\n"
                "policies = prepare_policies(load_raw(RAW))\n"
                "cox = fit_cox_surrender(policies, include_djia=False)\n"
                "print('concordance', cox['concordance'])\n"
                "print(cox['hazard_ratios'].to_string(index=False))\n"
                "display(Image(filename=str(FIG / 'fig04_cox_hazard_ratios.png')))"
            ),
            md(
                "Censoring definition for the Cox model: the event is surrender. In force policies are right censored. "
                "Death and other terminations are censored at exit. DJIA is excluded."
            ),
            md("## Discrete time holdout evaluation"),
            code(
                "print(json.dumps(metrics['discrete_time'], indent=2))\n"
                "display(Image(filename=str(FIG / 'fig07_discrete_hazard_holdout.png')))\n"
                "display(Image(filename=str(FIG / 'fig09_holdout_risk_ranking.png')))"
            ),
            md(
                "The discrete time model uses a cohort split. Train issues run through 2003 and holdout issues start in 2004. "
                "Features exclude termination fields, duration, and DJIA."
            ),
        ],
    )


def notebook_04():
    write_nb(
        "04_optimization_and_statistical_analysis.ipynb",
        [
            md("# Optimization and statistical analysis\n\n" + AUTHOR),
            md(
                "This notebook reviews the proportional hazards check, DJIA leakage sensitivity, "
                "and holdout calibration of the eight quarter surrender probability."
            ),
            code(SETUP),
            code(
                "from IPython.display import Image, display\n"
                "ph = pd.read_csv(PROC / 'cox_ph_test.csv')\n"
                "print(ph.sort_values('p').to_string(index=False))\n"
                "print('violations', metrics['cox']['ph_violations_p_lt_0_05'])\n"
                "display(Image(filename=str(FIG / 'fig05_proportional_hazards_check.png')))"
            ),
            md(
                "Several covariates reject a constant hazard ratio over follow up, especially issue year. "
                "The Cox ratios remain useful as average associations, but they should not be read as time constant laws."
            ),
            md("## DJIA sensitivity"),
            code(
                "print(json.dumps(metrics['djia_sensitivity'], indent=2))\n"
                "display(Image(filename=str(FIG / 'fig11_djia_leakage.png')))"
            ),
            md(
                "Adding DJIA raises Cox concordance because the field encodes whether the policy was still in force at study end. "
                "That is leakage, so the primary concordance remains the model without DJIA."
            ),
            md("## Calibration and ranking"),
            code(
                "calib = pd.read_csv(PROC / 'holdout_calibration.csv')\n"
                "print(calib.to_string(index=False))\n"
                "print('horizon AUC', metrics['discrete_time']['holdout_horizon_auc'])\n"
                "print('horizon Brier', metrics['discrete_time']['holdout_horizon_brier'])\n"
                "print('mean predicted', metrics['discrete_time']['mean_predicted_eligible'])\n"
                "print('mean observed', metrics['discrete_time']['mean_observed_eligible'])\n"
                "display(Image(filename=str(FIG / 'fig08_holdout_calibration.png')))"
            ),
            md(
                "Mean predicted and mean observed eight quarter surrender rates on the eligible holdout set are close. "
                "Decile ranking is weaker: the top decile has a higher observed rate than the bottom decile, but the middle deciles are not strictly ordered."
            ),
        ],
    )


def notebook_05():
    write_nb(
        "05_business_insights_and_recommendations.ipynb",
        [
            md("# Business insights and recommendations\n\n" + AUTHOR),
            md(
                "The operational question is which segments a retention team should review first. "
                "The recommendation uses predicted eight quarter surrender risk. It does not claim a causal save rate."
            ),
            code(SETUP),
            code(
                "from IPython.display import Image, display\n"
                "print(json.dumps(metrics['retention'], indent=2))\n"
                "seg = pd.read_csv(PROC / 'retention_holdout_segments.csv')\n"
                "print(seg.to_string(index=False))\n"
                "display(Image(filename=str(FIG / 'fig10_retention_segments.png')))\n"
                "display(Image(filename=str(FIG / 'fig12_issue_volume_surrender.png')))"
            ),
            md(
                "## Recommendation\n\n"
                "Review holdout policies with infra annual premium frequency whose predicted eight quarter "
                "surrender probability sits in the top quartile of that cohort. In the computed holdout list, "
                "866 policies had 81 observed surrenders within eight quarters and 89.1 expected surrenders from the model."
            ),
            md(
                "## Reading the result\n\n"
                "The review list concentrates policies with a higher observed horizon surrender rate than the full holdout cohort. "
                "Expected counts are sums of predicted probabilities. They describe model expected volume, not the number of surrenders an outreach program would prevent."
            ),
            md(
                "## Limits for decision makers\n\n"
                "Issue time covariates are coarse, holdout ranking is modest, and several Cox effects fail a constant hazard check. "
                "DJIA must stay out of production scoring unless it is rebuilt as a true calendar series known before the decision date. "
                "Any retention action should be tested with a designed experiment before a save rate is quoted."
            ),
            code(
                "print('n_policies', metrics['n_policies'])\n"
                "print('n_panel_rows', metrics['n_panel_rows'])\n"
                "print('cox concordance', metrics['cox']['concordance_full'])\n"
                "print('holdout horizon AUC', metrics['discrete_time']['holdout_horizon_auc'])"
            ),
        ],
    )


def main() -> None:
    NB.mkdir(parents=True, exist_ok=True)
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()
    notebook_05()


if __name__ == "__main__":
    main()
