
## Conclusions

### week 14: Explanations (permutation importance, SHAP and LIME)

Model: XGBoost with default hyperparameters (`tuning.enabled: false`), feature selection off, ROC-AUC 0.695 ± 0.018. `python main.py` saves all the plots in `results/explain_<run>/`.

#### The 3 most important features

| Rank | Permutation importance (drop in ROC-AUC) | SHAP (average change in the probability) |
|---|---|---|
| 1 | `priors_per_adult_year` (0.087) | `priors_per_adult_year` (0.117) |
| 2 | `age` (0.027) | `age_cat` (0.053) |
| 3 | `priors_count` (0.025) | `priors_count` (0.050) |

![Both rankings](images/week14/rankings.png)

**Same order? Almost.** Both put `priors_per_adult_year` (prior offences per year of adult life) clearly first. After that the order changes, for two reasons:

- **They measure different things.** Permutation importance asks "how much worse does the model get if I shuffle this column's values between people?". SHAP asks "how much does this column move the predictions?".

- **The columns repeat each other.** `age` and `age_cat` both say how old the person is, so they share the importance. The values in 2nd to 4th place are also very close, so their exact order is noise.

In short: the model mostly looks at **prior offences and age**.

#### Two people in plain words

SHAP starts from the average person (probability 0.51) and shows what moves this person up or down.

**Person 9783: high probability (0.96).** 23 years old, with 6 prior offences.
- **SHAP:** many priors in a short adult life raise the probability the most (+0.27), followed by being under 25 (+0.10).
- **LIME:** the same reasons: many priors per year (+0.34), more than 4 priors (+0.16) and being under 25 (+0.12).

![Person 9783](images/week14/person_9783.png)

**Person 2656: low probability (0.14).** 58 years old, with 1 prior offence.
- **SHAP:** very few priors for such a long adult life lower the probability the most (−0.24), followed by being over 45 (−0.07).
- **LIME:** the same reasons: few priors per year (−0.14) and being over 45 (−0.10).

![Person 2656](images/week14/person_2656.png)

**Do SHAP and LIME agree?** Yes on the main reasons and their direction, for both people. The numbers differ because SHAP compares with the average person, while LIME compares with made-up people who don't follow the rule.

**Can we trust LIME?** Its fidelity (R²) says how well its simple model copies the real one, where 1 is perfect:

| Person | Fidelity R² | Trust it? |
|---|---|---|
| 9783 | 0.48 | Partly: good for the main reasons, not for exact numbers |
| 2656 | 0.15 | No: too low, so I use SHAP |

I also ran LIME with 3 other seeds. The top reason stayed the same for person 9783, but changed for person 2656, which is another reason not to trust LIME there.

These explanations describe what **the model** does. They don't prove that age or priors *cause* someone to reoffend.

### week 12: Outliers (anomaly score as a feature)

**Guess:** no gain. The model already sees `priors_count` and the juvenile counts, which are the columns that make someone "unusual".

**Who are the outliers?** Top 5% by score vs everyone else (development set, base rate 0.45):

| Detector | Top 5% reoffend | Rest |
|---|---|---|
| Isolation Forest | 0.73 | 0.44 |
| LOF (k = 20) | 0.54 | 0.45 |

**Results** (XGBoost, the same 5 folds, ROC-AUC; corrected paired t-test against `none`):

| Anomaly | Default params | Tuned (nested CV) | Tuned vs none: diff · wins · p |
|---|---|---|---|
| none | 0.695 | 0.726 ± 0.014 | — |
| isolation_forest | 0.689 | 0.726 ± 0.015 | +0.000 · 2/5 · p = 0.80 |
| lof | 0.689 | 0.725 ± 0.014 | −0.001 · 0/5 · p = 0.12 |

**Was the guess right?** Yes. Neither score helps. Isolation Forest flags people who reoffend a lot, but only because it isolates extreme `priors_count` and juvenile counts, which XGBoost already splits on. LOF hardly separates the classes. Without tuning, the extra column even costs 0.006, because it is one more column to overfit. I keep `method: "none"`.

### week 9: Beyond COMPAS (option A: Adult income)

The same pipeline, now on a second dataset: **does a person earn more than 50,000 USD a year?** (UCI Adult, 1994 US Census, `data/adult_train.csv`, 6,000 people, 24% earn > 50K).

#### How to run it

```bash
python main.py                      # COMPAS
python main.py config_adult.yaml    # Adult income
```

Each problem has its own config file and its own output folder (`results/` for COMPAS, `results_adult/` for Adult), so their scoreboards never mix. The Adult run ends by predicting the 2,000 new people in `data/adult_new.csv` and saving them to **`predictions/adult_new_predictions.csv`** (`id`, `probability`, `prediction`; 2,000 rows in, 2,000 rows out).

#### My choices for Adult

**Sensitive attribute: `sex`.** It is never a feature, and the fairness report audits it. `race` stays in as a feature. In the end, feature selection didn't keep it anyway.


#### What broke, why, and how I fixed it

| What broke | Why | Fix |
|---|---|---|
| `main.py` could only run COMPAS | it always opened `config.yaml` | `python main.py <config>`, with `config.yaml` as the default |
| `KeyError: 'canonical_categories'` in cleaning | the cleaning code expected every COMPAS section to exist (Adult has no spelling variants) | the optional sections (`canonical_categories`, `numeric_text_columns`, ...) default to empty |
| `add_engineered_features()` crashed | it used COMPAS columns by name (`juv_fel_count`, `priors_count`, ...) | features are grouped into named sets, and each config lists the sets it wants (`engineered_features: ["compas"]`, Adult: `[]`) |
| The fairness report crashed | it always compared with COMPAS's own score (`score_text`), and the word "reoffend" was written in it | the comparison only runs if the config names a reference score (`fairness.reference`). The text now just says "true label 0, predicted 1" |
| `score_text` was kept "for fairness" by name | hardcoded in `split_features_target()` | the config lists these columns (`data.extras_columns`) |
| `?` cleaning only worked by luck | it picked text columns with `select_dtypes("object")`. pandas 3 reads text as `str` and only includes it through an old compatibility rule (with a warning) | it now asks for `["object", "str"]` explicitly |
| No way to predict new people | the pipeline only evaluated, it never predicted | `predict_new()` in `main.py`: same cleaning, no duplicate dropping, and it checks rows out = rows in |
| Settings that only fit COMPAS | `age >= 18`, `kbest` up to 13 features, a shared `results/` folder | written again in `config_adult.yaml` (age ≥ 17, `k` up to 38, `results_adult/`) |



#### Results

XGBoost, target encoding, robust scaling, the same 5 folds. Tuned runs use nested CV with 15 Optuna trials. Targets: ROC-AUC ≥ 0.90, accuracy ≥ 0.855, F1 ≥ 0.66.

| Run | ROC-AUC | Accuracy | F1 | Features kept | Time |
|---|---|---|---|---|---|
| No model (always "≤ 50K") | 0.500 | 0.76 | 0.00 | — | — |
| Default hyperparameters, `vote` selection | 0.901 ± 0.012 | 0.848 ❌ | 0.669 | 8 of 38 | 13 s |
| Tuned, no selection | 0.906 ± 0.014 | 0.856 | 0.652 ❌ | 38 of 38 | 47 s |
| **Tuned, `vote` selection** (final) | **0.908 ± 0.015** | **0.858** | **0.669** | **8 of 38** | 90 s |

The final run reaches **all three targets**. Compared with no selection (corrected paired t-test, ROC-AUC): +0.003, better in 5 of 5 folds, p = 0.09. That's a consistent gain, but too small to be sure it isn't noise.

**Features kept (8):** `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation`, `relationship`. **None of the `v01`–`v25` columns were kept**, and neither was `race`, `workclass` or `native_country`. Tuning chose `min_votes = 1` (a feature needs only one vote), and only these 8 got one.

**Fairness (sex, out-of-fold, threshold 0.5):** false positive rate 0.02 for women vs 0.09 for men. Men are wrongly predicted to earn > 50K more often, partly because far more men than women earn > 50K in this 1994 data.


### week 8: Feature selection (+ XGBoost)

**Results** (XGBoost, tuned, nested CV with 15 trials, the same 5 folds, ROC-AUC; corrected paired t-test against *no selection*):

| Feature selection | Nested ROC-AUC mean ± std | Features kept (final model) | vs no selection: diff · wins · p | Run time |
|---|---|---|---|---|
| off | 0.726 ± 0.014 | 13 of 13 | — | 27 s |
| **vote** (combined) | **0.727 ± 0.011** | **3**: `age`, `priors_count`, `priors_per_adult_year` | +0.001 · 3/5 · p = 0.78 | 47 s |
| kbest (filter) | 0.725 ± 0.012 | 12 (tuned `k` = 12) | −0.001 · 1/5 · p = 0.52 | 30 s |
| from_model (embedded) | 0.724 ± 0.012 | 7 (threshold `0.5*mean`) | −0.002 · 2/5 · p = 0.57 | 60 s |

**Is the smaller model as good?** Yes. With the vote selector, XGBoost uses only **3 of the 13 columns** and scores the same as with all 13 (0.727 vs 0.726). The difference is far smaller than the noise (p = 0.78, better in only 3 of 5 folds), so selection neither helps nor hurts the score. On COMPAS almost all of the signal comes from age and the number of prior offences. The other columns add very little, and the tuned XGBoost brakes already keep it from overfitting on them. None of the three selectors is significantly different from no selection.

**Would I keep it on?** Yes, the `vote` version. It gives the same score with a model that only looks at 3 columns, which is much easier to explain (important for a risk score used in court) and slightly more stable across folds (std 0.011 vs 0.014). The cost is run time (47 s vs 27 s), which is acceptable. A small model can still be unfair: `age` and `priors_count` can carry racial bias.



### week 7: Boosting and metrics

**Selection metric: ROC-AUC.** COMPAS is a risk score used to *rank* people, and choosing the cut-off for "high risk" is a separate decision. ROC-AUC scores the ranking at every threshold at once, so it doesn't depend on the 0.5 cut-off, and it is less noisy than accuracy for comparing models. The other 7 metrics are still reported in every run.

**Scoreboard** (`results/runs.csv`, ROC-AUC, nested CV with 15 trials, the same 5 folds, new features included, floor = dummy = 0.500):

| Model | Tuned: nested ROC-AUC mean ± std | Untuned | Chosen hyperparameters |
|---|---|---|---|
| Oblique random forest | **0.726 ± 0.012** | 0.680 | tree max_depth 8, min_samples_leaf 170, n_components 10 |
| Random forest | 0.725 ± 0.011 | 0.683 | max_depth 8, min_samples_leaf 20, max_features sqrt |
| Gradient boosting | 0.725 ± 0.013 | 0.726 | n_estimators 172, learning_rate 0.083, max_depth 1, min_samples_leaf 10, subsample 0.59 |
| AdaBoost | 0.725 ± 0.012 | 0.722 | max_depth 4, n_estimators 220, learning_rate 0.025 |
| HistGradientBoosting | 0.725 ± 0.014 | 0.713 | max_iter 120, learning_rate 0.047, max_leaf_nodes 6, min_samples_leaf 123, l2 0.55 |
| Logistic regression | 0.723 ± 0.012 | 0.723 | C 0.00086 |
| Naive Bayes | 0.720 ± 0.011 | 0.696 | var_smoothing 0.77 |
| Decision tree | 0.717 ± 0.010 | 0.592 | max_depth 8, min_samples_leaf 149, gini |
| AdaBoost (logistic) | 0.715 ± 0.009 | 0.705 | C 0.018, n_estimators 173, learning_rate 0.29 |
| Dummy (floor) | 0.500 ± 0.000 | 0.500 | — |

The five ensembles are tied at 0.725–0.726. With the corrected paired t-test, the best (oblique RF) is **not** significantly better than the random forest, the boosters or logistic regression (p from 0.14 to 0.82). It is only significantly better than Naive Bayes, the single tree and AdaBoost-logistic (p ≈ 0.02–0.04, all 5 folds). Tuning matters most for the models that overfit by default (tree 0.592 → 0.717, forests 0.68 → 0.725). Gradient boosting and logistic regression were already good with their defaults.

### week 6: Ensembles

Best Model for now: AdaBoost

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression |0.672 ± 0.013(+0.003)| — | — | — |
| Decision tree | 0.610 ± 0.018(+0.085) | 0.671 ± 0.015 (+0.013) | 0.671 | max_depth': 8, 'min_samples_leaf': 149, 'criterion': 'gini' |
| Random forest |0.647 ± 0.016(+0.085) | 0.679 ± 0.013(+0.009) | 0.682 | n_estimators': 133, 'max_depth': 8, 'min_samples_leaf': 24, 'max_features': 'log2' |
| Oblique random forest | 0.647 ± 0.011(+0.114) | 0.682 ± 0.015(+0.010) |  0.683 | 'estimator__tree__max_depth': 6, 'estimator__tree__min_samples_leaf': 3, 'model__estimator__project__n_components': 5 |
| AdaBoost | 0.676± 0.012(+0.006) |0.684± 0.014(+0.004) | 0.684 | estimator__max_depth': 4, 'n_estimators': 220, 'learning_rate': 0.025081156860452335 |


I would choose AdaBoost, because it has the highest mean score on the outer folds of nested CV among the ensembles. However, this alone is not a decisive criterion: its standard deviation across folds (0.014) is almost the same as the Oblique RF's (0.015). Since its lead (0.002) is smaller than its standard deviation, the difference is probably just noise. AdaBoost only scored higher than the Oblique RF on some folds and lower on others. Still, I would choose **AdaBoost** as the final model, because it is at least as stable as the Oblique RF (std 0.014 vs 0.015) and overfits less (train–validation gap of +0.004 vs +0.010).


Challenge 1

New features: `priors_per_adult_year` = priors / years since 18, `juv_total` = sum of the three juvenile counts, `juv_per_year_since_14` = juv_total / years since 14.

-----After new features------

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.675 ± 0.011 (+0.001) | 0.676 ± 0.012 (+0.001) | 0.675 | 'C': 0.0219 |
| Random forest | 0.642 ± 0.016 (+0.105) | 0.672 ± 0.009 (+0.019) | 0.678 | 'max_depth': 5, 'min_samples_leaf': 1, 'max_features': 'log2' |
| AdaBoost | 0.674 ± 0.009 (+0.007) | 0.674 ± 0.012 (+0.011) | 0.678 | 'estimator__max_depth': 4, 'n_estimators': 220, 'learning_rate': 0.0251 |

*Nested CV, accuracy, 15 Optuna trials, the same 5 outer folds. The "before" numbers were re-run with exactly the same settings: logistic regression 0.673 ± 0.016, random forest 0.679 ± 0.015, AdaBoost 0.684 ± 0.014.*

| Model | Nested before | Nested after | Difference | Folds that improved |
|---|---|---|---|---|
| Logistic regression | 0.673 | 0.676 | **+0.003** | 4 of 5 |
| Random forest | 0.679 | 0.672 | **−0.008** | 1 of 5 |
| AdaBoost | 0.684 | 0.674 | **−0.010** | 0 of 5 |

**Comparison.** Only **logistic regression** gains from the new features (+0.003, in 4 of 5 folds), but the gain is smaller than the fold std (0.012), so it could be noise. A linear model can't divide priors by age on its own, so a ready-made rate can only help it. The **tree models get worse**: the random forest loses 0.008 and AdaBoost loses 0.010 (in all 5 folds, about the size of the std). Trees can already approximate these rates by splitting on `age` and `priors_count`, so the new columns add no information. They mostly add correlated, noisy columns for the trees to overfit on (the train–validation gap grows: forest +0.009 → +0.019, AdaBoost +0.004 → +0.011). Conclusion: these features are only worth keeping for logistic regression, and even there the gain is not clearly bigger than the noise.

Challenge 2 (b) – AdaBoost with a logistic regression as the base model (`model.type: adaboost_logistic`)

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| AdaBoost (estimator = LogisticRegression) | 0.675 ± 0.010 (+0.000) | 0.677 ± 0.012 (+0.001) | 0.677 | 'estimator__C': 5.10, 'n_estimators': 49, 'learning_rate': 0.0573 |

Boosting barely helps the linear model: 0.677 vs 0.676 for plain logistic regression on the same folds (+0.001, much smaller than the std). That is expected. AdaBoost's final model is a **weighted sum of linear models**, and a sum of linear functions is **still linear**, so the decision boundary is still a straight line (hyperplane). Boosting can only move or tilt it a little, never bend it the way it does with trees. Boosting needs weak learners that are *different* from each other, and logistic regressions trained on re-weighted rows all end up very similar.



### week 5
Best Model for now: RandomForest (tuned) -- but only by a small margin

#### Hyperparameter tuning
How it works: for each model, **Optuna** (TPE sampler, seed 42) tries different hyperparameter values and keeps the ones with the best mean accuracy over **5 inner folds** (30 trials for the tree and logistic regression, 15 for the slower random forest). The search spaces live in `config.yaml` (`tuning.search_spaces`): `max_depth`, `min_samples_leaf` and `criterion` for the tree, `C` (log scale) for logistic regression, and `n_estimators`, `max_depth`, `min_samples_leaf` and `max_features` for the forest.

Why it doesn't leak: tuning only uses the development set (the test set stays locked), every candidate is the **whole pipeline** (imputer, encoder, scaler and model are re-fit inside every fold), and all candidates are scored on the same folds. The best trial's score is a bit optimistic (it is the maximum of many noisy scores), so the number we report comes from **nested CV**: the inner folds choose the hyperparameters, the outer folds score them on rows that took no part in that choice.

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Decision tree | 0.610 ± 0.018 | 0.672 ± 0.017 | 0.679 | +0.002 | `max_depth=6`, `min_samples_leaf=101`, `criterion=gini` |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | `C=0.072` |
| Random forest | 0.647 ± 0.016 | 0.679 ± 0.013 | 0.682 | +0.001 | `n_estimators=133`, `max_depth=8`, `min_samples_leaf=24`, `max_features=log2` |

*Optimism = mean tuning score inside the outer folds − mean honest score on the outer folds.*

The **decision tree** gained the most from tuning: from 0.610 to 0.672 (+0.062, more than 3× the fold-to-fold std). This happened because tuning forced the tree to be smaller (depth 6, at least 101 people per leaf), so it stopped memorising: the train–validation gap dropped from 0.085 to 0.013. The **random forest** also improved clearly (+0.032, about 2× the std) for the same reason. **Logistic regression** barely changed (+0.001, much smaller than the std): it is a simple linear model that was already not overfitting (gap ≈ 0), so there was little left to fix, and stronger regularisation (`C=0.072`) only made a tiny difference. After tuning, the three models are very close (0.672 – 0.679), and these differences are **smaller than the std**, so the random forest is not clearly better. Logistic regression is still a strong choice because it is simpler and had the lowest false positive rates in the fairness check (0.25 African-American vs 0.12 Caucasian; the tuned forest is 0.30 vs 0.16). For our best model, we report the **nested CV score (0.679 ± 0.013)**, not the best trial score (0.682), because that one was used to choose the model and is therefore a bit optimistic.



### week 4
Best Model for now:  LogisticRegression

With imputation, encoding and scaling in place, no rows are lost to missing values anymore: the test set went from 1188 to 1443 people. All models clearly beat the Dummy baseline (0.550). Logistic Regression is still the best model (0.658 test accuracy, slightly up from 0.655) and barely overfits (gap of 0.018). The Decision Tree's gap was cut by more than half (0.194 → 0.088), but its test accuracy stayed the same (0.606). The improvement comes from the model memorising less of the training data, not from better predictions. Random Forest lands in between (0.642), also with some overfitting. On fairness, the gap remains: for Logistic Regression, the FPR is 0.28 for African-American defendants vs 0.14 for Caucasian defendants (previously 0.30 vs 0.16). Random Forest reaches 0.44 for African-American defendants, the same as COMPAS's own score.



### week 3
Best Model for now:  LogisticRegression

After the cleaning step, the Decision Tree still overfits. The gap between train and test went down a little (0.202 → 0.194), but mostly because train accuracy dropped, and test accuracy dropped too (0.627 → 0.605), so cleaning alone isn't enough to fix it. The Logistic Regression changed a bit more than expected: test accuracy went from 0.679 to 0.655. This is probably because more rows now get dropped as missing values (invalid values and placeholders became NaN), so the model has less data to work with. The biggest improvement is in the false positive rate report. Before, the same race showed up under several spellings (e.g. "African-American", "AFRICAN-AMERICAN", "african-american") and placeholders like "-" and "?" were counted as separate groups. Now each group appears only once.

### week 2
Best Model for now: LogisticRegression

Although it shows low performance (accuracy) on the test data. The decision tree model has an overfitting problem, performing better on the training data than on the test data.



# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here (COMPAS)
├── config_adult.yaml       # week 9: the same settings for the Adult income data
├── requirements.txt
├── predictions/            # week 9: predictions for data/adult_new.csv
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   ├── explain.py          # week 14: permutation importance, SHAP, LIME
│   ├── tuning.py           # hyperparameter tuning (Optuna) + nested CV
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 5 | Hyperparameter tuning | `src/tuning.py` (new): Optuna tuning of the whole pipeline (`tune_pipeline()`), an honest score with nested cross-validation (`nested_cross_validate()`) and a tuning report with the optimism check (`tuning_report()`); `build_pipeline()` in `src/model.py`; a `tuning` section in `config.yaml` (on/off, number of trials, folds, one search space per model); `optuna` added to `requirements.txt` |
| 6 | Ensembles | `oblique_random_forest()` and `adaboost()` in `src/model.py` (+ `adaboost_logistic()`, Challenge 2); their search spaces in `config.yaml`; `add_engineered_features()` in `src/preprocessing.py` (Challenge 1: `priors_per_adult_year`, `juv_total`, `juv_per_year_since_14`) |
| 7 | Boosting and metrics | `gradient_boosting`, `hist_gradient_boosting` and `naive_bayes` in `_MODELS` with search spaces; several metrics from out-of-fold **probabilities** (`build_scorers()`, `cv.metrics`), one `cv.selection_metric` (ROC-AUC) for tuning and ranking; confusion matrix in the report; `corrected_paired_test()`; the scoreboard `results/runs.csv` (`save_scores()`). Plain-language explanation: `EXPLICACAO_SEMANAS_6_7.md` |
| 8 | Feature selection (+ XGBoost) | `xgboost` in `_MODELS` with a search space (incl. `gamma`, `reg_alpha`); `VoteSelector` and `build_selector()` in `src/model.py` (Challenge B1: `feature_selection.method` = `vote`, `kbest` or `from_model`); `build_pipeline()` adds a `"select"` step between `"prep"` and `"model"` and takes a cache folder (`memory`); a `feature_selection` section in `config.yaml`, whose search space is tuned with the model; `main.py` prints the features kept; `feature_selection` and `seconds` columns on the scoreboard; the selection setting in the report header; `xgboost` added to `requirements.txt` |
| 9 | Beyond COMPAS (option A: Adult income) | `main.py` takes the config file as an argument (`python main.py config_adult.yaml`) and predicts new, unlabelled rows (`predict_new()`, config `predict`); `config_adult.yaml` with its own cleaning rules, features and output folder; no COMPAS column names left in `src/`: engineered features are named sets chosen in the config (`engineered_features`), the fairness report's comparison score is optional (`fairness.reference`), the columns kept for it are listed in the config (`data.extras_columns`), and missing cleaning sections are allowed; `predictions/adult_new_predictions.csv` |
| 12 | Outliers | `AnomalyScore` in `src/preprocessing.py` (Isolation Forest or LOF, fitted per fold, appends `anomaly_score`); `build_pipeline(..., anomaly_config)` adds an `"anomaly"` step after `"prep"`; `anomaly` section in `config.yaml`; anomaly method in the runs table, scoreboard and report header; `predict.py` builds the engineered features and the cleaning skips absent columns (`score_text`) |
| 14 | Explanations | `src/explain.py` (new): permutation importance, SHAP and LIME for the final model; `explain` section in `config.yaml`; `main.py` calls it after the scoreboard and saves the plots in `results/explain_<run>/`; `shap`, `lime` and `matplotlib` added to `requirements.txt` |

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py                      # COMPAS (config.yaml)
python main.py config_adult.yaml    # week 9: Adult income, or any other config file
```

This loads the config file (`config.yaml` if none is given), loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.

