"""Evaluation -- stratified k-fold cross-validation on the development set, scored on several metrics
(week 7: out-of-fold probabilities, one selection metric, the corrected paired t-test)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from  .tuning  import nested_cross_validate

def build_cv(cv_config: dict) -> StratifiedKFold:
    """The splitter, built from config.yaml's `cv` section. Same random_state = same folds
    on every run, for every model, so comparisons are like-for-like."""
    shuffle = cv_config.get("shuffle", True)
    return StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=shuffle,
        random_state=cv_config.get("random_state") if shuffle else None,
    )


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers

def compare_pipelines(pipe_a,pipe_b, X, y, cv, scorers, selection_metric,
                     search_space =None, inner_cv  = None, n_trials = 0, seed = 0, n_jobs = 1)-> dict:

    """
    Scores both pipelines on the same outer folds (nested CV if search_scape  is given) 
    and runs the cross_validate_pipeline for the 2 model's validations scores.  
    """

    def score (p):
        if search_space:
            s, _ = nested_cross_validate(p, X,y, cv, inner_cv, scorers, selection_metric, search_space, n_trials, seed, n_jobs)
        else:
            s, _ = cross_validate_pipeline(p, X, y, cv, scorers, selection_metric= selection_metric, n_jobs=n_jobs)

        return s['validation']

    a, b = score(pipe_a), score(pipe_b)
    k = cv.get_n_splits()
    return {'mean_a': a.mean(), 'mean_b':b.mean(), **corrected_paired_test(a,b,test_train_ratio=1/(k - 1))}


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`. Because `pipeline`
    contains the preprocessing too, the validation fold never influences its own preprocessing.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold probability of the positive class for every row, from the
        fold model that did not train on it. `cv` must be a partition (each row validated
        exactly once).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_proba = np.empty(len(X))
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_proba[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return fold_scores, oof_proba


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text (for the results file)."""
    lines = [
        f"{title} ({len(fold_scores)} stratified folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    y_pred = (oof_proba >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions, development set (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")

def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def evaluate(y_train, y_train_pred, y_test, y_pred) -> str:
    """
    Prints -- and returns as text, so it can also be saved to disk -- train accuracy and test accuracy side by side, plus the usual classification report on the test set.
    """
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_pred)
    gap = train_accuracy - test_accuracy

    lines = [
        f"Train accuracy: {train_accuracy:.3f}",
        f"Test accuracy:  {test_accuracy:.3f}",
        f"Gap (train - test): {gap:+.3f}",
    ]
    lines.append("")
    lines.append("Classification report (test set):")
    lines.append(classification_report(y_test, y_pred))

    text = "\n".join(lines)
    print(text)
    return text


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    threshold: float = 0.5, reference: dict = None) -> str:
    """
    False positive rate (share of people whose true label is 0 but were predicted 1) per
    group of `sensitive_attr`, for the model's out-of-fold predictions. Rows with an unknown
    group are reported as "unknown". A simple check, not a full audit.

    Week 9: `reference` (optional, from the config's `fairness.reference`) adds an existing score
    to compare with, on the same rows: {column, negative_value, label}. Every value of `column`
    other than `negative_value` counts as predicted 1 (COMPAS: score_text other than "Low").
    """
    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred_model"] = (oof_proba >= threshold).astype(int)
    predictions = [("Our model", "y_pred_model")]
    if reference:
        df["y_pred_reference"] = (df[reference["column"]] != reference["negative_value"]).astype(int)
        predictions.append((reference.get("label", reference["column"]), "y_pred_reference"))

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold, threshold {threshold})",
        "(share of people whose true label is 0, but were predicted 1)",
        "",
    ]
    for label, col in predictions:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] == 0]
            if len(negatives) == 0:
                continue
            fpr = (negatives[col] == 1).mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)
