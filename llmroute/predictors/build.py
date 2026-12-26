"""Build the kNN predictor and write predictions into the outcome table (experiment E1).

Predictions for every row are made without that row's own fold (5-fold cross-fitting), so
train-split predictions used for RL training are not optimistic. Run on the remote machine:

    python -m llmroute.predictors.build --outcomes artifacts/outcomes.csv.gz \
        --embedder sentence-transformers/all-MiniLM-L6-v2 --index artifacts/knn_index.npz

Use --embedder hashing for a quick run with no model download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from llmroute.data import outcomes
from llmroute.predictors.embed import make_embedder
from llmroute.predictors.knn import KNNPredictor


def auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC via the rank-sum statistic (ties get average ranks)."""
    y = np.asarray(y_true) > 0.5
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def evaluate(df, models, q_prefix="pred_q::", len_prefix="pred_len::", split="test") -> dict:
    d = df[df["split"] == split]
    rep = {}
    for m in models:
        q, pq = d[f"q::{m}"].to_numpy(), d[q_prefix + m].to_numpy()
        ln, pl = d[f"len::{m}"].to_numpy(), d[len_prefix + m].to_numpy()
        rep[m] = {
            "quality_auc": auc(q, pq),
            "quality_mae": float(np.abs(q - pq).mean()),
            "mean_true_quality": float(q.mean()),
            "len_mae_tokens": float(np.abs(ln - pl).mean()),
            "len_mape": float((np.abs(ln - pl) / np.maximum(ln, 1)).mean()),
        }
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--index", default="artifacts/knn_index.npz", help="index over the train split, for the live gateway")
    ap.add_argument("--report", default="artifacts/e1_knn_report.json")
    a = ap.parse_args(argv)

    df = outcomes.load(a.outcomes)
    models = outcomes.model_names(df)
    emb = make_embedder(a.embedder)
    X = emb.encode(df["prompt"].tolist())
    Q = df[[f"q::{m}" for m in models]].to_numpy(np.float32)
    L = df[[f"len::{m}" for m in models]].to_numpy(np.float32)
    is_train = (df["split"] == "train").to_numpy()
    fold = np.array([int(hashlib.md5(i.encode()).hexdigest()[:6], 16) % a.folds for i in df["id"]])

    pq = np.zeros_like(Q)
    pl = np.zeros_like(L)
    for f in range(a.folds):
        ref = is_train & (fold != f)
        tgt = fold == f
        knn = KNNPredictor(X[ref], Q[ref], L[ref], models, emb, a.k)
        for i in np.where(tgt)[0]:
            idx, w = knn._weights(X[i])
            pq[i], pl[i] = w @ knn.quality[idx], w @ knn.lengths[idx]
    for j, m in enumerate(models):
        df[f"pred_q::{m}"] = pq[:, j]
        df[f"pred_len::{m}"] = pl[:, j]
    outcomes.save(df, a.outcomes)

    KNNPredictor(X[is_train], Q[is_train], L[is_train], models, emb, a.k).save(a.index)
    rep = {"embedder": emb.name, "k": a.k, "models": evaluate(df, models)}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
