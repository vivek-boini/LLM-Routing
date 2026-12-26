"""DistilBERT quality + length predictor (as in the base paper [8] and Hybrid LLM [2]).

One encoder, two heads: per-model quality (sigmoid, BCE) and per-model log output length (MSE).
Trains on the train split, early-stops on val, writes bert_q::<m> and bert_len::<m> columns.
GPU required in practice; run on Kaggle/Colab/DGX:

    python -m llmroute.predictors.train_bert --outcomes artifacts/outcomes.csv.gz --epochs 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--base", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--save", default="artifacts/bert_predictor.pt")
    ap.add_argument("--report", default="artifacts/e1_bert_report.json")
    a = ap.parse_args(argv)

    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    from llmroute.data import outcomes
    from llmroute.predictors.build import evaluate

    df = outcomes.load(a.outcomes)
    models = outcomes.model_names(df)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(a.base)
            h = self.enc.config.hidden_size
            self.q = nn.Linear(h, len(models))
            self.l = nn.Linear(h, len(models))

        def forward(self, ids, mask):
            x = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            return self.q(x), self.l(x)

    net = Net().to(dev)
    Q = torch.tensor(df[[f"q::{m}" for m in models]].to_numpy(np.float32))
    L = torch.tensor(np.log1p(df[[f"len::{m}" for m in models]].to_numpy(np.float32)))
    prompts = df["prompt"].astype(str).tolist()

    def batches(idx, shuffle):
        idx = np.random.permutation(idx) if shuffle else idx
        for s in range(0, len(idx), a.batch):
            b = idx[s : s + a.batch]
            enc = tok([prompts[i] for i in b], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            yield b, enc["input_ids"].to(dev), enc["attention_mask"].to(dev)

    tr = np.where(df["split"] == "train")[0]
    va = np.where(df["split"] == "val")[0]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()

    def run_eval(idx):
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b, ids, mask in batches(idx, False):
                ql, ll = net(ids, mask)
                tot += (bce(ql, Q[b].to(dev)) + mse(ll, L[b].to(dev))).item() * len(b)
                n += len(b)
        return tot / max(1, n)

    best = float("inf")
    for ep in range(a.epochs):
        net.train()
        for b, ids, mask in batches(tr, True):
            ql, ll = net(ids, mask)
            loss = bce(ql, Q[b].to(dev)) + mse(ll, L[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = run_eval(va)
        print(f"epoch {ep}: val loss {v:.4f}")
        if v < best:
            best = v
            Path(a.save).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "models": models, "base": a.base}, a.save)

    net.load_state_dict(torch.load(a.save, map_location=dev)["state"])
    net.eval()
    pq = np.zeros((len(df), len(models)), np.float32)
    pl = np.zeros_like(pq)
    with torch.no_grad():
        for b, ids, mask in batches(np.arange(len(df)), False):
            ql, ll = net(ids, mask)
            pq[b] = torch.sigmoid(ql).cpu().numpy()
            pl[b] = np.expm1(ll.cpu().numpy())
    for j, m in enumerate(models):
        df[f"bert_q::{m}"] = pq[:, j]
        df[f"bert_len::{m}"] = pl[:, j]
    outcomes.save(df, a.outcomes)
    rep = {"base": a.base, "best_val_loss": best, "models": evaluate(df, models, "bert_q::", "bert_len::")}
    Path(a.report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
