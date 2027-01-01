# Insurance lapse survival analysis

**Author:** Krishn Patel
**Program:** M.Sc. Mathematics, 2025 to 2027
**Affiliation:** Department of Mathematics, IIT Bombay

## Overview

This project studies surrender risk on a real United States whole life portfolio. The analysis treats lapse as a time to event problem with competing exits. Kaplan Meier and Nelson Aalen curves describe surrender timing. Cumulative incidence separates surrender, death, and other termination. A cause specific Cox model estimates hazard ratios. A discrete time hazard model on a derived policy quarter panel ranks later issue cohorts. A retention review rule then flags segments for closer operational attention. No causal save rate is claimed.

## Business questions

1. How quickly do policies surrender, and how does that compare with death and other exits?
2. Which issue time attributes are associated with a higher surrender hazard?
3. Can a discrete time model rank later cohorts without using termination fields?
4. Which segments should a retention team review first, and how many surrenders are observed or expected in those segments?

## Data

The source file is `data/raw/uslapseagent.csv` from CASdatasets `uslapseagent`, used by Milhaud and Dutang (2018). It contains 29,317 real whole life policies issued through a tied agent channel. The published note describes issues from January 1995 through December 2008. This extract also contains one in force policy issued on 22 February 2009.

Columns are `issue.date`, `duration` in quarters, `acc.death.rider`, `gender`, `premium.frequency`, `risk.state`, `underwriting.age`, `living.place`, `annual.premium` on a standardized scale, `DJIA`, `termination.cause`, `surrender`, `death`, `other`, and `allcause`.

Observed termination counts in this extract: in force 14453, surrender 11098, death 1284, other 2482.

Censoring rule used here: a policy with `termination.cause` equal to the raw value in force is right censored at the recorded duration. Death and other exits are competing events. In cause specific surrender models they are treated as censored at the exit time.

This rule was confirmed from the data. Reconstructing observation end as issue date plus duration times 365.25 / 4 days places every in force policy in May 2010, from 13 May 2010 to 31 May 2010. In force durations range from 4.88 to 61.64 quarters. The published help page says policies not terminated in December 2008 are fixed right censored, but the durations in this file are consistent with follow up into May 2010. Analysis uses the recorded durations and the in force flag rather than imposing a December 2008 cutoff.

`DJIA` is described as the last observed quarterly variation. In this file every in force policy has `DJIA` equal to negative 0.38, and no terminated policy has that value. The field therefore identifies administrative censoring and can leak termination timing. Primary models exclude `DJIA`. A sensitivity check is reported below.

A policy quarter panel is built from the observed durations. It is a derived view of the real policies, not a set of new outcomes. The panel has 901,821 rows.

## Repository layout

```
data/raw/uslapseagent.csv
data/processed/
notebooks/
outputs/figures/
outputs/metrics.json
outputs/resume_pointers.json
src/
requirements.txt
LICENSE
README.md
```

Processed files include the cleaned policy table, the policy quarter panel, Kaplan Meier and Nelson Aalen tables, cumulative incidence, Cox summaries, holdout scores, calibration, and retention segment counts.

## Notebooks

1. `notebooks/01_exploratory_data_analysis.ipynb` reviews counts, durations, and issue cohorts.
2. `notebooks/02_data_preprocessing_and_feature_engineering.ipynb` documents censoring, the panel, and leakage checks.
3. `notebooks/03_model_training_and_evaluation.ipynb` fits survival curves, competing risks, Cox, and the discrete time model.
4. `notebooks/04_optimization_and_statistical_analysis.ipynb` covers the proportional hazards check, calibration, and ranking.
5. `notebooks/05_business_insights_and_recommendations.ipynb` states the retention review rule and the business reading of the results.

## Setup

```
python3 -m pip install -r requirements.txt
```

## Reproduce results

```
python3 -m src.run_pipeline
```

The pipeline writes processed tables, figures, `outputs/metrics.json`, and `outputs/resume_pointers.json`. Notebook execution is optional after the pipeline:

```
python3 -m nbconvert --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
python3 -m nbconvert --execute --inplace notebooks/02_data_preprocessing_and_feature_engineering.ipynb
python3 -m nbconvert --execute --inplace notebooks/03_model_training_and_evaluation.ipynb
python3 -m nbconvert --execute --inplace notebooks/04_optimization_and_statistical_analysis.ipynb
python3 -m nbconvert --execute --inplace notebooks/05_business_insights_and_recommendations.ipynb
```

## Method summary

Cause specific surrender analyses treat death, other termination, and in force status as censoring. Competing risk curves use the Aalen Johansen estimator for surrender, death, and other exits. Duration is stored to two decimal places, so event times are tied. The competing risk fit adds a deterministic jitter smaller than 0.0001 quarter.

The Cox model uses issue time covariates and issue year. It excludes `DJIA` and all termination fields. The reported concordance is Harrell's C. The proportional hazards check is a Schoenfeld rank test.

The discrete time model is a logistic hazard on the policy quarter panel. Features are `annual.premium`, `issue_year`, `policy_quarter`, `quarter_bin`, and the categorical policy attributes. Termination fields, duration, and `DJIA` are excluded. The split is by issue cohort: train years through 2003, holdout years from 2004 onward. Holdout ranking uses the predicted probability of surrender within eight quarters, computed from issue time features only.

The retention rule reviews holdout policies with infra annual premium frequency whose predicted eight quarter surrender probability is in the top quartile of that cohort. Expected counts are sums of predicted horizon probabilities. They are not estimates of surrenders prevented by outreach.

Curves and headline cumulative incidence values are reported through quarter 60. After that point the risk set is thin and one late surrender can move the estimate sharply.

## Key results

All figures below are taken from `outputs/metrics.json`.

* Policy count: 29317
* Panel rows: 901821
* Panel surrender events: 11098
* Event counts: in force 14453, surrender 11098, death 1284, other 2482, terminated 14864
* Kaplan Meier surrender probability by quarter 8: 0.13403300703815335
* Kaplan Meier survival at quarter 8: 0.8659669929618466
* Nelson Aalen cumulative hazard at quarter 8: 0.14390580537715358
* Nelson Aalen cumulative hazard at quarter 20: 0.279825831807349
* Competing risk cumulative incidence at quarter 8: surrender 0.13214326852800268, death 0.010445607641065434, other 0.01979799159912007
* Competing risk cumulative incidence at quarter 60: surrender 0.4593368490380504, death 0.05458126294410739, other 0.10722028057391794
* Cox concordance on the full book: 0.6180121950067751
* Cox concordance on the holdout cohort: 0.6043399579479101
* Cox partial AIC: 216303.29275781644
* Proportional hazards violations at p below 0.05: acc.death.rider_Rider, annual.premium, issue_year, premium.frequency_InfraAnnual, underwriting.age_Old
* Selected Cox hazard ratios: premium.frequency_InfraAnnual 1.3456367872387296, annual.premium 1.1757229892990895, acc.death.rider_Rider 0.7559249416269694, underwriting.age_Old 0.7050520461698824
* DJIA sensitivity: Cox concordance with DJIA 0.7333730145715606, without DJIA 0.6180121950067751. A rule that `DJIA` differs from negative 0.38 identifies termination with accuracy 1.0
* Discrete time holdout panel AUC: 0.5715019136832823
* Discrete time holdout panel Brier score: 0.009519822387896028
* Holdout eight quarter ranking AUC: 0.5703967206935545
* Holdout eight quarter Brier score: 0.068953933018511
* Holdout eligible policies for horizon ranking: 3277, with 245 surrenders inside eight quarters
* Top decile observed eight quarter surrender rate: 0.12195121951219512
* Bottom decile observed eight quarter surrender rate: 0.06402439024390244
* Retention rule: On the holdout issue cohort, review policies with infra annual premium frequency whose predicted eight quarter surrender probability is in the top quartile of that cohort.
* Holdout review list: 866 policies, 81 observed surrenders within eight quarters, 89.09217016990902 expected surrenders, observed horizon surrender rate 0.09353348729792148
* Causal save rate claimed: false

Figures are in `outputs/figures/`.

## Data realism and interview talking points

The file is a real insurer extract, not a simulated book. Several fields are intentionally coarse. Age is banded, living place is coarse, and premium is already standardized. The original documentation notes that some variables are rather uninformative. That limitation shows up in modest concordance and a holdout ranking AUC near 0.57.

`DJIA` is the clearest leakage example. Because every in force policy shares one sentinel value, a model that sees `DJIA` can infer that the policy survived to study end. The jump in Cox concordance from 0.618 to 0.733 is a warning, not a modeling gain.

Kaplan Meier treats competing exits as censored, so one minus the Kaplan Meier survival is not the same as the surrender cumulative incidence. By quarter 8 the Kaplan Meier surrender probability is 0.134, while the competing risk incidence is 0.132.

The proportional hazards assumption is not clean for issue year, premium, rider, infra annual frequency, and older age. The discrete time model is the more flexible timing tool, but later cohorts still have a lower surrender rate than the training cohorts, so holdout calibration is imperfect.

The retention list is a review queue. Higher observed surrender counts in that queue do not prove that a call or offer would save the policy.

## Resume Pointers

* Analyzed 29,317 real US whole life policies and 901,821 derived policy quarter rows, with 11,098 observed surrenders.
* Cause specific Cox concordance for surrender was 0.618 after censoring death, other exits, and in force policies.
* Competing risk cumulative incidence of surrender reached 0.132 by quarter 8, above death and other exits in this book.
* Holdout eight quarter ranking AUC was 0.570 on later issue cohorts using features known without termination fields.
* Holdout review list of 866 infra annual high risk policies had 81 observed and 89.1 expected eight quarter surrenders.

## License

MIT License. Copyright (c) 2026 Krishn Patel. See `LICENSE`.
