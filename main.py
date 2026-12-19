"""
Entry point for the baseline predictive pipeline.

Run with:
    python main.py                      # COMPAS (config.yaml)
    python main.py config_adult.yaml    # week 9: any other config file

This orchestrates the full pipeline:
    load config -> load data -> clean -> engineered features -> split (development / locked test)
    -> [feature selection inside the pipeline] -> no-model floor + cross-validate on development (every metric) -> [tune: nested CV + Optuna study]
    -> reports -> refit final model -> save results + scoreboard row -> [predict new rows]

"""
import copy
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
import joblib
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (
    data_cleaning, preprocess, drop_duplicate_rows, add_engineered_features, split_features_target,
)
from src.model import build_pipeline, describe_selection
from src.evaluate import (
    build_cv, build_scorers, cross_validate_pipeline, cv_report, oof_classification_report, fairness_report, compare_pipelines
)
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_run, save_scores

from src.explain import explain_global, explain_rows

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def predict_new(pipeline, config: dict) -> str:
    """
    Week 9: predicts the rows of `predict.path` (data with no target) with the refit pipeline.
    Same cleaning and features as the training data, but NO drop_duplicate_rows: every row
    needs a prediction. Saves id, probability and 0/1 prediction; rows out = rows in.
    """
    predict_config = config["predict"]
    new = load_data(predict_config["path"])
    df = data_cleaning(new, config["diagnostics"])
    df = add_engineered_features(df, config.get("engineered_features"))
    X_new, _, _ = split_features_target(df, config["data"], config["preprocessing"]["mnar_indicator_sources"])
    threshold = predict_config.get("threshold", 0.5)
    proba = pipeline.predict_proba(X_new)[:, 1]
    id_column = config["diagnostics"]["id_column"]
    out = pd.DataFrame({id_column: df[id_column].values, "probability": proba,
                        "prediction": (proba >= threshold).astype(int)})
    if len(out) != len(new):
        raise RuntimeError(f"{len(new)} rows in, {len(out)} predictions out: every row needs a prediction")
    os.makedirs(os.path.dirname(predict_config["output"]) or ".", exist_ok=True)
    out.to_csv(predict_config["output"], index=False)
    return (f"Predictions for {predict_config['path']}: {len(out)} rows in, {len(out)} out "
            f"(threshold {threshold}, {out['prediction'].mean():.1%} predicted 1) -> {predict_config['output']}")


def pipeline_with_imputer(config, strategy, cache_dir):
    """
    Change the numeric imputer strategy for the pipeline
    """
    prep = copy.deepcopy(config['preprocessing'])
    prep['imputation']['numeric_strategy'] = strategy
    return build_pipeline(prep, config['model'], config.get("feature_selection"), memory=cache_dir,
                          anomaly_config=config.get("anomaly"))  



def build_search_space(config:dict) ->dict:
    """
    Build the search space of hyperparameters for the choosed model type    
    """
    model_type = config['model']['type']
    spaces = config['tuning'].get('search_spaces') or {}
    if model_type not in spaces:
        raise ValueError(f"No search space for '{model_type}' under tuning.search_spaces.")
    space = dict(spaces['model_type'])
    sel = config.get('feature_selection') or {}
    if sel.get('enabled',False):
        space.update((sel['search_spaces'][sel['method']]))
    
    return space



def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"   # week 9: one config per problem
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    start = time.time()
    model_type = config["model"]["type"]
    corrected_test = config['corrected_test']['enabled']

    df = load_data(config["data"]["path"])
    df = data_cleaning(df, config['diagnostics'])

    df = drop_duplicate_rows(df, config['diagnostics']['id_column'])
    df = add_engineered_features(df, config.get("engineered_features"))   # week 9: named in the config

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = preprocess(
        df,
        config['data'],
        config['split'],
        config['preprocessing']
    )

    # week 7: several metrics are reported, one (the selection metric) is optimised and ranks the runs
    cv_config = config["cv"]
    cv = build_cv(cv_config)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    
    # week 8: feature selection is a step of the pipeline (re-fit in every fold, never on all rows)
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    selection = describe_selection(selection_config)
    anomaly_config = config.get("anomaly") or {}          # week 12: anomaly score as a feature
    anomaly = anomaly_config.get("method", "none")
    print(f"Config: {config_path}   |   data: {config['data']['path']}")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   feature selection: {selection}   |   anomaly: {anomaly}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    # a new, empty cache folder per run: fitted prep + select steps are reused across trials, never across runs
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    pipeline = build_pipeline(config['preprocessing'], config["model"], selection_config, memory=cache_dir,
                              anomaly_config=anomaly_config)
    
    # the no-model floor: a dummy on the same folds -- every real model must beat it
    floor_pipeline = build_pipeline(config['preprocessing'], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"\nDefault hyperparameters ({config_path})")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from {config_path}:{config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    #week 10:Corrected Test
    if corrected_test:
        imp_a,  imp_b = 'mean', 'knn'
        t_cfg = config['tuning']
        inner_cv =  StratifiedKFold(n_splits=t_cfg["n_splits"], shuffle=True, random_state=t_cfg["random_state"])
        result = compare_pipelines(
            pipeline_with_imputer(config, imp_a, cache_dir),
            pipeline_with_imputer(config, imp_b, cache_dir),
            X_dev, y_dev, cv, scorers, selection_metric, search_space = None, inner_cv = inner_cv, n_trials = t_cfg['n_trials'], seed = t_cfg['random_state'],
            n_jobs = n_jobs 
        )

        print(f'\nCorrected_paired t-test({imp_a} vs {imp_b}): {result}')
        save_scores('results/corrected_runs.csv',
                    {'run': run, 'data': config['data']['path'], 'model': model_type, 'metric': selection_metric, 'a':imp_a, 'b':imp_b})
    
    

    # week 5: hyperparameter tuning -- on the development set only, every candidate scored by
    # CV of the whole pipeline (see src/tuning.py)
    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning.enabled is true, but {config_path} has no search space for "
                             f"'{model_type}'. Add one under tuning.search_spaces, or set enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_enabled:   # week 8: how much to select is tuned with the model (nested CV keeps it honest)
            method = selection_config.get("method", "vote")
            search_space.update((selection_config.get("search_spaces") or {}).get(method) or {})
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        # inner folds: score each candidate (the outer folds are the usual `cv` above)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # 1. the honest estimate (its out-of-fold probabilities replace the untuned ones in the reports)
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # 2. the hyperparameters we keep: the same procedure, once, on the whole development set
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)


    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    
    # week 9: the comparison with an existing score (COMPAS's own) only runs if the config names one
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"],
                                     reference=(config.get("fairness") or {}).get("reference"))

    # CV only estimates how good the recipe is; the model you'd actually use is refit on all development rows
    # (with tuning on, `pipeline` already carries the tuned hyperparameters)
    pipeline.fit(X_dev, y_dev)
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    #week 10: The final fited pipeline
    model_path = config.get('output',{}).get('model_path', 'model/models.joblib')
    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    pipeline.set_params(memory=None) #The cach folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    
    if selection_enabled:
        kept = list(pipeline[:-1].get_feature_names_out())
        n_features = len(pipeline[:-2].get_feature_names_out())   # everything before "select" (anomaly score included)
        kept_line = f"Features kept: {len(kept)} of {n_features}: {', '.join(kept)}"
        print(f"\n{kept_line}")
        report += kept_line + "\n"


    # week 9: the refit model predicts the new, unlabelled rows
    if config.get("predict"): 
        predictions = predict_new(pipeline, config)
        print(f"\n{predictions}")
        report += predictions + "\n"

    

    # week 7: one row per run on the scoreboard -- only runs on the same data and metric are compared
    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "feature_selection": selection, "anomaly": anomaly, "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           "seconds": round(time.time() - start),
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}

    
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    #same = same.fillna({"feature_selection": "off"})   # runs from before week 8 had no selection step
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "feature_selection", "anomaly", "encoder", "scaler", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    #week 14: final model explanations 
    explanation_config = config.get('explain', {})
    if explanation_config.get('enabled', False):
        results_dir = config.get("output", {}).get("results_dir", "results") 
        explain_dir = os.path.join(results_dir, f"explain_{run}")
        ids = df[config['diagnostics']['id_column']].loc[X_dev.index]
        rows = X_dev[ids.isin(explanation_config["ids"]).to_numpy()]
        rows.index = ids[rows.index]
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)
        
        explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir)
        print(explanations)
        report+= explanations

    shutil.rmtree(cache_dir, ignore_errors=True)   # delete the cache folder and the fits stored in it

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")


if __name__ == "__main__":
    main()
