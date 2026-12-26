"""RouterBench [4] -> canonical outcome table.

RouterBench is published on Hugging Face (withmartian/routerbench) as pickled DataFrames:
routerbench_0shot.pkl (~100 MB), routerbench_5shot.pkl (~171 MB), routerbench_raw.pkl (~1.2 GB).
The dataset card does not document the column names, so this module detects them:
per-model columns are found through the "<model>|total_cost" suffix, and the score column is
the bare "<model>" column. Run --inspect first on the remote machine to confirm.

Run this on Kaggle/Colab/DGX, NOT on the laptop:
    python -m llmroute.data.routerbench --inspect
    python -m llmroute.data.routerbench --profile kaggle --out artifacts/outcomes.csv.gz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from llmroute.config import load_profile
from llmroute.data.outcomes import assign_split, save
from llmroute.data.pii import inject_table
from llmroute.types import estimate_tokens

REPO_ID = "withmartian/routerbench"
COST_SUFFIX = "|total_cost"
RESPONSE_SUFFIX = "|model_response"


def download(shot: str = "0shot", cache_dir: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download  # installed with the 'data' extra

    return Path(hf_hub_download(repo_id=REPO_ID, filename=f"routerbench_{shot}.pkl", repo_type="dataset", cache_dir=cache_dir))


def read(path: str | Path) -> pd.DataFrame:
    return pd.read_pickle(path)


def detect_models(df: pd.DataFrame) -> list[str]:
    models = [c[: -len(COST_SUFFIX)] for c in df.columns if isinstance(c, str) and c.endswith(COST_SUFFIX)]
    return [m for m in models if m in df.columns]


def _first_present(df: pd.DataFrame, names: list[str]) -> str | None:
    return next((n for n in names if n in df.columns), None)


def describe(df: pd.DataFrame) -> str:
    lines = [f"rows: {len(df)}", f"columns ({len(df.columns)}):"]
    lines += [f"  {c!r}: {df[c].dtype}" for c in df.columns]
    lines.append(f"detected models: {detect_models(df)}")
    return "\n".join(lines)


def build_outcomes(df: pd.DataFrame, mapping: dict[str, str], pii_frac: float = 0.3, seed: int = 0, max_rows: int | None = None) -> pd.DataFrame:
    """mapping: our model name -> RouterBench model name (the profile's quality_source)."""
    available = detect_models(df)
    missing = {ours: rb for ours, rb in mapping.items() if rb not in available}
    if missing:
        raise KeyError(f"RouterBench has no model(s) {missing}. Available: {available}. Fix quality_source in the profile.")

    prompt_col = _first_present(df, ["prompt", "input", "question"])
    if prompt_col is None:
        raise KeyError(f"no prompt column found; columns: {list(df.columns)[:20]}")
    eval_col = _first_present(df, ["eval_name", "dataset", "task"])
    id_col = _first_present(df, ["sample_id", "id"])

    src = df if max_rows is None else df.sample(n=min(max_rows, len(df)), random_state=seed)
    out = pd.DataFrame()
    out["id"] = (src[id_col].astype(str) if id_col else src.index.astype(str)).values
    out["prompt"] = src[prompt_col].map(lambda p: p if isinstance(p, str) else str(p)).values
    out["eval_name"] = src[eval_col].astype(str).values if eval_col else "unknown"
    out["in_tokens"] = out["prompt"].map(estimate_tokens)
    for ours, rb in mapping.items():
        out[f"q::{ours}"] = pd.to_numeric(src[rb], errors="coerce").clip(0, 1).fillna(0).values
        resp = rb + RESPONSE_SUFFIX
        if resp in src.columns:
            out[f"len::{ours}"] = src[resp].map(lambda r: estimate_tokens(r if isinstance(r, str) else str(r))).values
        else:
            out[f"len::{ours}"] = 200
        out[f"rb_cost::{ours}"] = pd.to_numeric(src[rb + COST_SUFFIX], errors="coerce").values
    out = out.drop_duplicates("id").reset_index(drop=True)
    out["split"] = assign_split(out["id"])
    if pii_frac > 0:
        out = inject_table(out, frac=pii_frac, seed=seed)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", help="path to an already-downloaded routerbench_*.pkl")
    ap.add_argument("--shot", default="0shot", choices=["0shot", "5shot"])
    ap.add_argument("--inspect", action="store_true", help="print columns and detected models, then exit")
    ap.add_argument("--profile", default="kaggle")
    ap.add_argument("--out", default="artifacts/outcomes.csv.gz")
    ap.add_argument("--pii-frac", type=float, default=0.3)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    df = read(a.pkl or download(a.shot))
    if a.inspect:
        print(describe(df))
        return 0
    cfg = load_profile(a.profile)
    mapping = {m.name: m.quality_source for m in cfg.models if m.quality_source}
    out = build_outcomes(df, mapping, a.pii_frac, a.seed, a.max_rows)
    path = save(out, a.out)
    print(f"wrote {len(out)} rows to {path}")
    print(out["split"].value_counts().to_string())
    print(out[[f"q::{m}" for m in mapping]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
