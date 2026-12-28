"""Follow-up: why does logistic regression beat the random forest on later months? Is it overfitting?

1. Complexity: training vs validation ROC-AUC inside February-October, for forests from flexible to very
   simple and for logistic regression, plus their scores on random splits and on November-December.
   Settings are chosen with February-October only, in two ways: ordinary cross-validation, and
   "forward" validation (train on earlier months, validate on the next month: Aug, Sep, Oct).
2. Other periods: train on all months before a month, test on that month, for June to December.

All without PageValues. Part 1 is also run without the Month feature. Only 2 processes are used by default,
so the computer stays usable. Run from the repo root:

    python -m src.overfitting_check                  # both parts
    python -m src.overfitting_check --part periods   # one part: complexity or periods
    python -m src.overfitting_check --workers 4      # faster, uses more CPU
"""

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.shoppers import CATEGORICAL_COLS, TARGET, load_data
from src.time_split_experiment import LATE_MONTHS, NUMERIC, RESULTS_DIR, build_model

COMPLEXITY_PATH = RESULTS_DIR / "overfitting_complexity.csv"
PERIODS_PATH = RESULTS_DIR / "overfitting_periods.csv"
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FORWARD_MONTHS = ["Aug", "Sep", "Oct"]
TEST_MONTHS = MONTHS[3:]
SEEDS = list(range(5))
N_BOOTSTRAP = 1000

LR, RF = "Logistic regression", "Random forest"
CONFIGS = {f"Logistic, C={c}": (LR, {"C": c}) for c in (0.001, 0.01, 0.1, 1, 10)}
CONFIGS |= {
    "Forest, leaf 3, 30% features": (RF, {"min_samples_leaf": 3, "max_features": 0.3}),
    "Forest, leaf 10, 30% features": (RF, {"min_samples_leaf": 10, "max_features": 0.3}),
    "Forest, leaf 3": (RF, {"min_samples_leaf": 3}),
    "Forest, leaf 10": (RF, {"min_samples_leaf": 10}),
    "Forest, leaf 30": (RF, {"min_samples_leaf": 30}),
    "Forest, leaf 100": (RF, {"min_samples_leaf": 100}),
    "Forest, depth 5": (RF, {"max_depth": 5, "min_samples_leaf": 3}),
    "Forest, depth 3": (RF, {"max_depth": 3, "min_samples_leaf": 3}),
}

df = load_data()
y = df[TARGET]
order = df["Month"].map(MONTHS.index)
early, late = df.index[~df.Month.isin(LATE_MONTHS)], df.index[df.Month.isin(LATE_MONTHS)]


def fit_predict(config, with_month, train, test, seed):
    """Return (training probabilities, test probabilities)."""
    name, params = CONFIGS[config]
    cat = [c for c in CATEGORICAL_COLS if with_month or c != "Month"]
    model = build_model(name, cat, seed).set_params(**{f"model__{k}": v for k, v in params.items()})
    X = df[NUMERIC + cat]
    model.fit(X.loc[train], y[train])
    return model.predict_proba(X.loc[train])[:, 1], model.predict_proba(X.loc[test])[:, 1]


def fit_score(part, config, with_month, train, test, seed):
    p_train, p_test = fit_predict(config, with_month, train, test, seed)
    return {"part": part, "config": config, "with_month": with_month, "seed": seed,
            "train_auc": roc_auc_score(y[train], p_train), "auc": roc_auc_score(y[test], p_test)}


def folds(index, seed=0):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(index, y[index]):
        yield index[a], index[b]


def before_and_in(month):
    k = MONTHS.index(month)
    return df.index[order < k], df.index[order == k]


def complexity(parallel):
    parts = [("cv", tr, te, 0) for tr, te in folds(early)]
    parts += [("forward", *before_and_in(m), 0) for m in FORWARD_MONTHS]
    parts += [("later", early, late, s) for s in SEEDS]
    parts += [("random", *train_test_split(df.index, train_size=len(early), stratify=y, random_state=s), s)
              for s in SEEDS]
    raw = pd.DataFrame(parallel(delayed(fit_score)(part, c, m, tr, te, s)
                                for m in (True, False) for c in CONFIGS for part, tr, te, s in parts))
    mean = raw.groupby(["with_month", "config", "part"])[["train_auc", "auc"]].mean().unstack()
    out = pd.DataFrame({
        "train_auc": mean["train_auc", "cv"], "cv_auc": mean["auc", "cv"], "forward_auc": mean["auc", "forward"],
        "random_split_auc": mean["auc", "random"], "later_months_auc": mean["auc", "later"],
    }).reset_index()
    out.insert(2, "model", out.config.map(lambda c: CONFIGS[c][0]))
    out["gap"] = out.train_auc - out.cv_auc
    out["drop"] = out.random_split_auc - out.later_months_auc
    for rule in ("cv", "forward"):
        best = out.groupby(["with_month", "model"])[f"{rule}_auc"].transform("max")
        out[f"chosen_by_{rule}"] = out[f"{rule}_auc"] == best
    return out


def compare_period(month, with_month, chosen):
    """Paired bootstrap of the ROC-AUC difference on one test month (forest averaged over seeds)."""
    train, test = before_and_in(month) if month != "Nov+Dec" else (early, late)
    prob = {m: np.mean([fit_predict(c, with_month, train, test, s)[1] for s in (SEEDS if m != LR else [0])], axis=0)
            for m, c in chosen.items()}
    truth, rng = y[test].to_numpy(), np.random.default_rng(0)
    auc = {m: roc_auc_score(truth, p) for m, p in prob.items()}
    boot = []
    for _ in range(N_BOOTSTRAP):
        i = rng.integers(0, len(truth), len(truth))
        if 0 < truth[i].sum() < len(i):
            boot.append({m: roc_auc_score(truth[i], p[i]) for m, p in prob.items()})
    boot = pd.DataFrame(boot)
    rows = []
    for m in (RF, "Simple forest"):
        low, high = np.percentile(boot[LR] - boot[m], [2.5, 97.5])
        rows.append({"test_month": month, "with_month": with_month, "n_train": len(train), "n_test": len(test),
                     "buyers": int(truth.sum()), "forest": m, "forest_config": chosen[m], "lr_config": chosen[LR],
                     "lr_auc": auc[LR], "forest_auc": auc[m], "lr_minus_forest": auc[LR] - auc[m],
                     "low": low, "high": high})
    return rows


def choose_for_period(parallel, month, with_month):
    """Tune with cross-validation on the months before the test month only."""
    train = before_and_in(month)[0] if month != "Nov+Dec" else early
    raw = pd.DataFrame(parallel(delayed(fit_score)("cv", c, with_month, tr, te, 0)
                                for c in CONFIGS for tr, te in folds(train)))
    best = raw.groupby("config").auc.mean()
    pick = lambda name: max((c for c in CONFIGS if CONFIGS[c][0] == name), key=best.get)
    return {LR: pick(LR), RF: pick(RF), "Simple forest": "Forest, depth 5"}  # fixed in advance, not tuned


def main(part, workers):
    start = time.time()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=workers) as parallel:
        if part in ("all", "complexity"):
            table = complexity(parallel)
            table.to_csv(COMPLEXITY_PATH, index=False, float_format="%.5f")
            print(table.round(3).to_string(), f"\n{time.time() - start:.0f}s", flush=True)
        if part in ("all", "periods"):
            jobs = [(t, True, choose_for_period(parallel, t, True)) for t in TEST_MONTHS + ["Nov+Dec"]]
            rows = parallel(delayed(compare_period)(*job) for job in jobs)
            periods = pd.DataFrame([r for group in rows for r in group])
            periods.to_csv(PERIODS_PATH, index=False, float_format="%.5f")
            print(periods.round(3).to_string(), f"\n{time.time() - start:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Is the random forest overfitting the earlier months?")
    parser.add_argument("--part", choices=["all", "complexity", "periods"], default="all")
    parser.add_argument("--workers", type=int, default=2, help="parallel processes (default 2)")
    args = parser.parse_args()
    main(args.part, args.workers)
