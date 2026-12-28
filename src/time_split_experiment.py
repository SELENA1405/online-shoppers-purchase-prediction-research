"""Research experiment: does a purchase model trained on earlier months work on later months?

Time split:    train on February-October, test on November-December.
Random splits: same data and same train/test sizes, but sessions are assigned at random.

Both are run with the same seeds, models and tuning, and without PageValues (target leakage).
Hyperparameters and probability cut-offs are chosen with cross-validation on the training data only.

Run from the repo root; the Streamlit "Research" page only reads the saved files:

    python -m src.time_split_experiment           # full run, about 10 minutes, saves the results
    python -m src.time_split_experiment --check   # about 1 minute: reruns one seed, compares with the saved file
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.shoppers import CATEGORICAL_COLS, DATA_PATH, NUMERIC_COLS, TARGET, load_data

RESULTS_DIR = DATA_PATH.parents[2] / "reports" / "results"
RUNS_PATH = RESULTS_DIR / "time_split_runs.csv"
META_PATH = RESULTS_DIR / "time_split_meta.json"

LATE_MONTHS = ["Nov", "Dec"]
SEEDS = list(range(10))
N_BOOTSTRAP = 1000
NUMERIC = [c for c in NUMERIC_COLS if c != "PageValues"]
GRIDS = {
    "Majority baseline": {},
    "Logistic regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Random forest": {"model__min_samples_leaf": [3, 10, 30], "model__max_features": ["sqrt", 0.3]},
}


def build_model(name, categorical, seed):
    # Months never seen in training (Nov, Dec in the time split) become all-zero columns.
    onehot = OneHotEncoder(handle_unknown="ignore")
    if name == "Logistic regression":
        numeric = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
        model = LogisticRegression(max_iter=5000, class_weight="balanced")
    else:
        numeric = "passthrough"
        model = (DummyClassifier(strategy="most_frequent") if name == "Majority baseline" else
                 RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed))
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", onehot, categorical)])
    return Pipeline([("prep", prep), ("model", model)])


def best_f1_cutoff(y, prob):
    precision, recall, cutoffs = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[np.argmax(f1[:-1])])


def fit_on_training_data(name, X, y, categorical, seed):
    """Tune by ROC-AUC, then pick the cut-off with the best F1 on out-of-fold training predictions."""
    model = build_model(name, categorical, seed)
    if not GRIDS[name]:
        return model.fit(X, y), 0.5, {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(model, GRIDS[name], scoring="roc_auc", cv=folds, n_jobs=-1).fit(X, y)
    oof = cross_val_predict(search.best_estimator_, X, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
    return search.best_estimator_, best_f1_cutoff(y, oof), search.best_params_


def evaluate(y, prob, cutoff):
    pred = (prob >= cutoff).astype(int)
    return {
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "flagged_rate": pred.mean(),
        "purchase_rate": y.mean(),
        "n_test": len(y),
    }


def bootstrap_auc(y, prob, seed=0):
    """95% interval for the ROC-AUC from resampling the test sessions."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    draws = (rng.integers(0, len(y), len(y)) for _ in range(N_BOOTSTRAP))
    return np.percentile([roc_auc_score(y[i], prob[i]) for i in draws], [2.5, 97.5]).tolist()


def run_experiment(seeds):
    start = time.time()
    df = load_data()
    y, late = df[TARGET], df["Month"].isin(LATE_MONTHS)
    early_idx, late_idx = df.index[~late], df.index[late]
    rows, intervals = [], {}

    for with_month in (True, False):  # without Month = check on how much the unseen months matter
        categorical = [c for c in CATEGORICAL_COLS if with_month or c != "Month"]
        X = df[NUMERIC + categorical]
        for seed in seeds:
            random_train, random_test = train_test_split(
                df.index, train_size=len(early_idx), stratify=y, random_state=seed)
            for split, train, test in [("Time", early_idx, late_idx), ("Random", random_train, random_test)]:
                assert not set(train) & set(test) and len(train) + len(test) == len(df)
                for name in GRIDS:
                    model, cutoff, params = fit_on_training_data(name, X.loc[train], y[train], categorical, seed)
                    prob = pd.Series(model.predict_proba(X.loc[test])[:, 1], index=test)
                    info = {"split": split, "model": name, "with_month": with_month, "seed": seed,
                            "cutoff": cutoff, "params": json.dumps(params)}
                    rows.append({**info, "tested_on": "All test sessions", **evaluate(y[test], prob, cutoff)})
                    if split == "Random":  # same kind of sessions as the time split's test set
                        nov_dec = test[late[test]]
                        rows.append({**info, "tested_on": "Nov-Dec test sessions",
                                     **evaluate(y[nov_dec], prob[nov_dec], cutoff)})
                    elif with_month and seed == seeds[0]:
                        intervals[name] = bootstrap_auc(y[test], prob.to_numpy())
            print(f"with_month={with_month} seed={seed} done ({time.time() - start:.0f}s)", flush=True)

    meta = {
        "seeds": seeds, "n_train": len(early_idx), "n_test": len(late_idx),
        "train_purchase_rate": y[early_idx].mean(), "test_purchase_rate": y[late_idx].mean(),
        "overall_purchase_rate": y.mean(), "time_split_auc_95ci": intervals,
        "scikit_learn": sklearn.__version__,
    }
    return pd.DataFrame(rows), meta


def check():
    """Rerun the first seed and compare it with the saved results."""
    saved = pd.read_csv(RUNS_PATH)
    saved = saved[saved.seed == SEEDS[0]].reset_index(drop=True)
    new, _ = run_experiment(SEEDS[:1])
    keys, numbers = ["split", "model", "with_month", "tested_on"], ["cutoff", "roc_auc", "f1", "precision", "recall"]
    pd.testing.assert_frame_equal(new[keys + numbers], saved[keys + numbers], check_exact=False, atol=1e-4, rtol=0)
    print("Seed", SEEDS[0], "matches the saved results.")


def main():
    runs, meta = run_experiment(SEEDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RUNS_PATH, index=False, float_format="%.5f")
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")

    metrics = ["roc_auc", "pr_auc", "precision", "recall", "f1", "flagged_rate", "purchase_rate", "cutoff"]
    pd.set_option("display.width", 200)
    print(runs.groupby(["with_month", "model", "split", "tested_on"])[metrics].agg("mean").round(3).to_string())
    print(runs.groupby(["with_month", "model", "split", "tested_on"])[["roc_auc", "f1"]].agg(["std", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time split vs random splits")
    parser.add_argument("--check", action="store_true", help="rerun one seed and compare with the saved results")
    check() if parser.parse_args().check else main()
