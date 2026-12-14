"""A small, LLM-free stand-in for the search of a data-science agent.

The agent explores a tree of scikit-learn pipelines the way AIDE-style agents
explore a tree of programs: it drafts a few solutions, then repeatedly takes
the node with the best *validation* score and edits it a little. Every node
is scored on a small validation set (noisy, what the agent sees) and on a
large held-out test set (close to the true performance, what we care about).

Public search traces of real LLM agents with per-node test scores are not
released, so this module produces traces with the same structure:
node id, parent, operator, program, validation score, test score.
"""
from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer, StandardScaler

# ----------------------------------------------------------------------------
# Search space: a "program" is a pipeline configuration
# ----------------------------------------------------------------------------
SPACE = {
    "logreg": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    "knn": {"n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61], "weights": ["uniform", "distance"]},
    "rf": {
        "n_estimators": [50, 100, 200],
        "max_depth": [2, 4, 8, 16, None],
        "max_features": ["sqrt", 0.5, 1.0],
        "min_samples_leaf": [1, 2, 5, 10, 20],
    },
    "hgb": {
        "learning_rate": [0.01, 0.03, 0.1, 0.3],
        "max_leaf_nodes": [3, 7, 15, 31, 63],
        "l2_regularization": [0.0, 1.0, 10.0],
        "min_samples_leaf": [5, 10, 20, 40, 80],
    },
    "mlp": {
        "hidden_layer_sizes": [(16,), (64,), (64, 64)],
        "alpha": [1e-4, 1e-2, 1.0],
        "learning_rate_init": [1e-3, 1e-2],
        "batch_size": [32, 64, 128, 256],
    },
}
SCALERS = ["none", "standard", "quantile"]


def config_key(cfg: dict) -> str:
    return json.dumps({k: str(v) for k, v in sorted(cfg.items())})


def draft(rng: np.random.Generator) -> dict:
    """Write a new solution from scratch."""
    model = rng.choice(list(SPACE))
    cfg = {"model": str(model), "scaler": str(rng.choice(SCALERS))}
    for name, values in SPACE[model].items():
        cfg[name] = values[rng.integers(len(values))]
    return cfg


def improve(cfg: dict, rng: np.random.Generator) -> dict:
    """Small local edit of a solution: change the scaler, or move one
    hyperparameter to a neighbouring value."""
    new = dict(cfg)
    if rng.random() < 0.15:
        new["scaler"] = str(rng.choice([s for s in SCALERS if s != cfg["scaler"]]))
        return new
    name = rng.choice(list(SPACE[cfg["model"]]))
    values = SPACE[cfg["model"]][name]
    i = next(k for k, v in enumerate(values) if v == cfg[name])
    moves = [j for j in (i - 1, i + 1) if 0 <= j < len(values)]
    new[name] = values[rng.choice(moves)]
    return new


def build_pipeline(cfg: dict, seed: int):
    scaler = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "quantile": QuantileTransformer(n_quantiles=200),
    }[cfg["scaler"]]
    pre = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), scaler),
         make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         make_column_selector(dtype_exclude="number")),
    )
    p = {k: v for k, v in cfg.items() if k not in ("model", "scaler")}
    est = {
        "logreg": lambda: LogisticRegression(max_iter=2000, **p),
        "knn": lambda: KNeighborsClassifier(**p),
        "rf": lambda: RandomForestClassifier(random_state=seed, n_jobs=1, **p),
        "hgb": lambda: HistGradientBoostingClassifier(random_state=seed, **p),
        "mlp": lambda: MLPClassifier(max_iter=300, random_state=seed, **p),
    }[cfg["model"]]()
    return make_pipeline(pre, est)


def program_text(pipe) -> str:
    """Code-like text of a pipeline, without memory addresses
    (repr shows e.g. "object at 0x7f..." for column selectors)."""
    return re.sub(r" object at 0x[0-9A-Fa-f]+", " object", repr(pipe))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_openml(data_id: int):
    X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=True)
    y = LabelEncoder().fit_transform(y.astype(str))
    return X.reset_index(drop=True), y


# ----------------------------------------------------------------------------
# One search run
# ----------------------------------------------------------------------------
def run_search(X, y, seed, n_train=1000, n_val=300, n_test=20000, budget=120,
               n_init=5, p_draft=0.1, cv_top=5, cv_splits=5):
    """Greedy tree search (AIDE-like) on a noisy validation score.

    Returns
    -------
    nodes : DataFrame, one row per node (id, parent, op, program, val, test, ...)
    val_pred : array (budget, n_val) of hard predictions on the validation inputs
    """
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, va = idx[:n_train], idx[n_train:n_train + n_val]
    te = idx[n_train + n_val:n_train + n_val + n_test]
    Xtr, ytr, Xva, yva, Xte, yte = X.iloc[tr], y[tr], X.iloc[va], y[va], X.iloc[te], y[te]

    rows, preds, cfgs, seen = [], [], [], set()
    for step in range(budget):
        cfg = None
        if step >= n_init and rng.random() >= p_draft:
            # Greedy on what the agent sees: edit the best node by validation
            # score (ties broken at random). If all its small edits were already
            # tried, fall back to the next best node.
            vals = np.array([r["val"] for r in rows])
            order = np.lexsort((rng.random(len(vals)), -vals))
            for parent in order:
                for _ in range(20):
                    cand = improve(cfgs[parent], rng)
                    if config_key(cand) not in seen:
                        cfg, op, parent = cand, "improve", int(parent)
                        break
                if cfg is not None:
                    break
        if cfg is None:
            op, parent = "draft", -1
            for _ in range(50):  # avoid re-evaluating an identical program
                cfg = draft(rng)
                if config_key(cfg) not in seen:
                    break
        seen.add(config_key(cfg))

        pipe = build_pipeline(cfg, seed).fit(Xtr, ytr)
        pv = pipe.predict(Xva)
        rows.append({
            "run": seed, "id": step, "parent": parent, "op": op,
            "model": cfg["model"], "config": config_key(cfg),
            "program": program_text(pipe),  # code-like text of the solution
            "val": float(np.mean(pv == yva)),
            "test": float(np.mean(pipe.predict(Xte) == yte)),
        })
        preds.append(pv)
        cfgs.append(cfg)

    nodes = pd.DataFrame(rows)
    # Variance-reduction baseline: re-score the top nodes with K-fold CV
    # on train+val (costs cv_top * cv_splits extra fits).
    nodes["cv"] = np.nan
    Xtv, ytv = X.iloc[np.r_[tr, va]], y[np.r_[tr, va]]
    folds = StratifiedKFold(cv_splits, shuffle=True, random_state=seed)
    for i in nodes.nlargest(cv_top, "val").index:
        nodes.loc[i, "cv"] = cross_val_score(build_pipeline(cfgs[i], seed), Xtv, ytv, cv=folds).mean()
    return nodes, np.array(preds), yva


def save_traces(runs, prefix):
    """Write traces in plain formats: one CSV with all nodes, one .npz with
    the validation predictions (P_<run>) and labels (y_<run>)."""
    import os
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    pd.concat([r[0] for r in runs]).to_csv(prefix + "_nodes.csv.gz", index=False)
    arrays = {}
    for k, (_, P, yva) in enumerate(runs):
        arrays[f"P_{k}"], arrays[f"y_{k}"] = P, yva
    np.savez_compressed(prefix + "_preds.npz", **arrays)


def load_traces(prefix):
    nodes = pd.read_csv(prefix + "_nodes.csv.gz")
    with np.load(prefix + "_preds.npz", allow_pickle=False) as z:
        return [(g.reset_index(drop=True), z[f"P_{k}"], z[f"y_{k}"])
                for k, (_, g) in enumerate(nodes.groupby("run", sort=True))]


def run_many(data_id, n_runs=20, cache=None, n_jobs=-1, **kw):
    """Run independent searches (one per data split) in parallel.

    `cache` is a path prefix, e.g. "results/electricity": if its files exist
    the traces are loaded from them instead of being recomputed.
    """
    import os

    from joblib import Parallel, delayed

    if cache and os.path.exists(cache + "_nodes.csv.gz"):
        return load_traces(cache)
    X, y = load_openml(data_id)
    runs = Parallel(n_jobs=n_jobs)(
        delayed(run_search)(X, y, seed=s, **kw) for s in range(n_runs))
    if cache:
        save_traces(runs, cache)
    return runs
