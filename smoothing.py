"""Distances between explored solutions, smoothed scores and selection rules."""
from __future__ import annotations

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

from agent_search import SPACE


# ----------------------------------------------------------------------------
# Four ways to say that two solutions are "close"
# ----------------------------------------------------------------------------
def d_tree(nodes):
    """Number of edges between two nodes in the search tree.
    Nodes of different draft subtrees are infinitely far."""
    n = len(nodes)
    rows = [i for i, p in enumerate(nodes["parent"]) if p >= 0]
    cols = [p for p in nodes["parent"] if p >= 0]
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return shortest_path(A, directed=False, unweighted=True)


def d_config(nodes):
    """Structured distance: 1 between two model families, otherwise the
    fraction of settings (scaler + hyperparameters) that differ."""
    cfgs = [json.loads(c) for c in nodes["config"]]
    n = len(cfgs)
    D = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if cfgs[i]["model"] == cfgs[j]["model"]:
                keys = ["scaler"] + list(SPACE[cfgs[i]["model"]])
                D[i, j] = np.mean([cfgs[i][k] != cfgs[j][k] for k in keys])
    return D


def d_code(nodes):
    """Surface similarity of the program text (character n-gram TF-IDF of the
    pipeline's code representation): a cheap proxy for code embeddings."""
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(nodes["program"])
    return cosine_distances(tfidf)


def d_pred(val_pred):
    """Prediction disagreement: fraction of validation inputs on which two
    solutions predict differently. Uses inputs only, never the labels."""
    P = np.asarray(val_pred)
    return (P[:, None, :] != P[None, :, :]).mean(axis=2)


DISTANCES = {"tree": d_tree, "config": d_config, "code": d_code, "pred": d_pred}


def all_distances(nodes, val_pred):
    out = {}
    for name, f in DISTANCES.items():
        D = f(val_pred) if name == "pred" else f(nodes)
        # Put every distance on the same scale: unit = median distance
        # between two distinct, connected nodes.
        off = D[~np.eye(len(D), dtype=bool) & np.isfinite(D) & (D > 0)]
        out[name] = D / np.median(off) if off.size else D
    return out


# ----------------------------------------------------------------------------
# Smoothing and selection
# ----------------------------------------------------------------------------
def kernel(D, h):
    with np.errstate(over="ignore", invalid="ignore"):
        W = np.exp(-(D / h) ** 2)
    return np.nan_to_num(W)  # infinite distance -> weight 0


def smooth(val, D, h, include_self=True):
    """Nadaraya-Watson average of validation scores over neighbouring nodes."""
    W = kernel(D, h)
    if not include_self:
        np.fill_diagonal(W, 0.0)
    den = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, W @ val / den, np.nan)


def select(nodes, rule, D=None, h=None, t=None):
    """Index of the final solution chosen among the first t nodes."""
    t = len(nodes) if t is None else t
    val = nodes["val"].to_numpy()[:t]
    if rule == "argmax":
        return int(np.argmax(val))
    if rule == "smooth":
        return int(np.nanargmax(smooth(val, D[:t, :t], h)))
    if rule == "cv_top":
        return int(nodes["cv"].idxmax())
    raise ValueError(rule)
