"""kNN quality/length predictor over prompt embeddings (the "simple kNN beats learned routers"
baseline [33]); also the default predictor used by greedy and RL policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llmroute.predictors.embed import make_embedder


class KNNPredictor:
    def __init__(self, embeddings: np.ndarray, quality: np.ndarray, lengths: np.ndarray, models: list[str], embedder, k: int = 10):
        if quality.shape != (len(embeddings), len(models)) or lengths.shape != quality.shape:
            raise ValueError("quality/lengths must be (n_examples, n_models)")
        self.name = f"knn{k}"
        self.emb = embeddings.astype(np.float32)
        self.quality = quality.astype(np.float32)
        self.lengths = lengths.astype(np.float32)
        self.models = list(models)
        self.embedder = embedder
        self.k = k

    def _weights(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sims = self.emb @ q  # rows are L2-normalised
        k = min(self.k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        w = np.maximum(sims[idx], 0.0) + 1e-6
        return idx, w / w.sum()

    def predict_batch(self, prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        Q = self.embedder.encode(prompts)
        qs = np.zeros((len(prompts), len(self.models)), np.float32)
        ls = np.zeros_like(qs)
        for i, q in enumerate(Q):
            idx, w = self._weights(q)
            qs[i] = w @ self.quality[idx]
            ls[i] = w @ self.lengths[idx]
        return qs, ls

    def predict(self, prompt, request_id=None):
        qs, ls = self.predict_batch([prompt])
        return dict(zip(self.models, map(float, qs[0]))), dict(zip(self.models, map(float, ls[0])))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            emb=self.emb,
            quality=self.quality,
            lengths=self.lengths,
            models=np.array(self.models),
            embedder=np.array(self.embedder.name),
            k=np.array(self.k),
        )

    @classmethod
    def load(cls, path: str | Path, embedder=None) -> "KNNPredictor":
        d = np.load(path, allow_pickle=False)
        emb_name = str(d["embedder"])
        return cls(d["emb"], d["quality"], d["lengths"], [str(m) for m in d["models"]], embedder or make_embedder(emb_name), int(d["k"]))
