"""
Preprocessing -- deliberately minimal for week 2.

This is intentionally the weakest part of the pipeline:
    - missing values are simply dropped (no imputation strategy)
    - categorical columns are one-hot encoded with no thought given to unseen categories or cardinality
    - a single train/test split is used (no cross-validation)

You will replace this with something better in the coming weeks.

One thing that is NOT naive, on purpose: `sensitive_attr` (race) is kept out of the model's input features entirely. It's split alongside the data so it's still available afterwards -- not to train on, but to check whether the model treats different groups differently. See src/evaluate.py:fairness_report.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer as II
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder,  TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from sklearn.model_selection import StratifiedKFold
from category_encoders import CountEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Week 12: appends one column, `anomaly_score`, to the preprocessed features (higher = more
    unusual than the training rows). `method`: "isolation_forest" (s(x), ~0.5 ordinary, ~1 anomaly)
    or "lof" (~1 ordinary; `n_neighbors` must exceed the largest group of identical rows).
    Fitted on the training rows only, so it runs unchanged in CV and on new data.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def preprocess(
    df: pd.DataFrame,
    data_config:dict,
    test_set:dict,
    pprocessing_config:dict
):
   
    col_trans = build_preprocessor(pprocessing_config)

    X, y, extras = split_features_target(df, data_config,  pprocessing_config['mnar_indicator_sources'])

    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
            X, y, extras, test_size=test_set['test_size'], random_state=test_set['random_state'])



    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test



def data_cleaning(df: pd.DataFrame, clean_rules: dict) -> pd.DataFrame:
    """Fix structural data problems found in the EDA. No imputation here -- that has to be
    fitted on the training split only, so it belongs after the train/test split."""
    out = df.copy()

    # placeholder tokens are missing values in disguise
    for col in df.select_dtypes(include=["object", "str"]).columns:   # pandas 3 reads text as "str"
        out.loc[out[col].astype(str).str.strip().isin(clean_rules['placeholder_tokens']), col] = np.nan

    # one spelling per category (week 9: optional -- a dataset without spelling variants has none)
    for col, mapping in (clean_rules.get('canonical_categories') or {}).items():
        if col not in out.columns:   # e.g. new people to predict have no score_text
            continue
        cleaned = out[col].str.strip()#clean spaces in the begining and in the ending of the gategory
        out[col] = cleaned.str.lower().map(mapping).fillna(cleaned)

    # columns that should be numeric but loaded as text because of the placeholders
    for col in clean_rules.get('numeric_text_columns') or []:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(clean_rules['placeholder_tokens']), np.nan), errors="coerce")

    # domain rules: impossible values become NaN ("impossible but not missing" is still missing)
    flag_invalid_values(out, clean_rules.get('validity_rules') or {})

    return out.drop(columns=[c for c in clean_rules.get('redundant_columns') or [] if c in out.columns])

#CLEANING DATA AUX METHODS----------------------------------------------------------------

def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies a dict of {column: {"min": ..., "max": ...}} domain rules (either bound is
    optional) and converts violations to NaN **in place** on `df`. An "impossible but
    not missing" value (an age of -3, a COMPAS decile score of 15) counts as missing
    once this runs -- `.isna()` alone would never have caught it.

    Returns a small report: how many violations were found per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)



def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY (week 4). Drops exact duplicate rows and repeated ids (keeping
    the first), so the same person can't be counted twice -- or land in both the
    development and the locked test set. Must run *before* `split_dev_test()`.

    Never call this on data you're predicting for: every row there needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out

#------------------------------------------------------
#Preprocessing methods  -----------------------------------
def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each MNAR-diagnosed column, before that
    column gets imputed -- so a model can still see the pattern even though the fill
    value itself (median/mode) can't carry it. Target-agnostic."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Returns (X, y, extras). `y` is `None` and `extras` has no target column when called
    on label-free inference data -- nothing downstream requires the target to be present.
    """
    target = data_config["target"]
    sensitive_attr = data_config["sensitive_attr"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    y = df[target] if target in df.columns else None

    # week 9: kept for the fairness report -- the sensitive attribute, plus `extras_columns` from the
    # config (COMPAS: its own score_text, to compare with). No dataset's column names are written here.
    extras_cols = [c for c in [sensitive_attr, *data_config.get("extras_columns", [])] if c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target, sensitive_attr}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y, extras


def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """
    Sets the final test set aside (week 4 -- replaces week 2/3's `split_train_test`).

    Stratified split of X, y and the extras frame (race/score_text, kept for the fairness
    report) together, so all three stay row-aligned. Returns a *development* set and a
    *locked test set*:
      - development set: everything we're allowed to learn from and compare models on.
        Cross-validation (src/evaluate.py) splits it again into train/validation folds.
      - locked test set: never used to fit, tune, compare or choose anything. Its size and seed live in config.yaml's `test_set` section and are never changed after today.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
}

# week 10: Numeric imputers. "iterative" is MICE with one completed dataset; "random_forest" is the
# missForest idea (each column predicted from the others by a random forest). Both learn only
# from the feature columns, never from the target, so they also run on data to predict. 

_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: II(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: II(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}

def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Builds the unfitted ColumnTransformer described by `preprocessing_config`: scaling and
    imputation for numeric columns (scaled first, so distance-based imputers compare columns
    on one scale; scalers ignore NaN when fitting), imputation and encoding for categorical
    ones, and the missingness flags passed through. Every encoder tolerates unseen categories.
    """
    imputation = preprocessing_config.get("imputation", {})
    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[preprocessing_config["encoder"]](preprocessing_config.get("random_state"))
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](imputation, preprocessing_config.get("random_state"))),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])
    indicator_cols = [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
        ("indicators", "passthrough", indicator_cols),
    ])

#------------------------------------------------------


def _compas_features(out: pd.DataFrame) -> pd.DataFrame:
    """Week 6, Challenge 1 (COMPAS only)."""
    juv = ["juv_fel_count", "juv_misd_count", "juv_other_count"]
    out["juv_total"] = out[juv].sum(axis=1)

    out['total_priors'] = out[["juv_total", 'priors_count']].sum(axis=1)
    out["juv_per_year_since_14"] = out["juv_total"] / (out["age"] - 13).clip(lower=1)
    out["priors_per_adult_year"] = out["priors_count"] / (out["age"] - 17).clip(lower=1)   # NaN stays NaN -> imputed later
    return out


def _capital_features(out: pd.DataFrame) -> pd.DataFrame:
    """Week 9 (Adult): net capital result, and a flag for having any capital gain (92% have none)."""
    out["capital_net"] = out["capital_gain"] - out["capital_loss"]
    out["has_capital_gain"] = (out["capital_gain"] > 0).astype(int)
    return out


# week 9: each dataset names the feature sets it wants in its config (`engineered_features`)
_FEATURE_SETS = {"compas": _compas_features, "capital": _capital_features}


def add_engineered_features(df: pd.DataFrame, feature_sets: list = None) -> pd.DataFrame:
    """
    Adds the feature sets named in `feature_sets` (config `engineered_features`). Fixed formulas
    only -- nothing is learned, so this is safe before the split, and on new data too. A new
    column only reaches the model if it is also listed in `numeric_features`.
    """
    out = df.copy()
    for name in feature_sets or []:
        if name not in _FEATURE_SETS:
            raise ValueError(f"Unknown engineered_features entry: {name}. Options: {list(_FEATURE_SETS)}")
        out = _FEATURE_SETS[name](out)
    return out