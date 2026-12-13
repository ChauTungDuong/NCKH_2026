"""Cosine search against all templates or one normalized centroid per user."""

from pathlib import Path

import numpy as np

from faceguard.core.interfaces import EMBED_DIM, Match


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1, EMBED_DIM)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not len(x) or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Expected finite nonzero embeddings")
    return x / norms


class InMemoryGallery:
    def __init__(self, agg: str = "max") -> None:
        if agg not in ("max", "mean"):
            raise ValueError("agg must be max or mean")
        self.agg = agg
        self.templates: dict[str, np.ndarray] = {}  # user_id -> (k, 512)
        self._dirty = True
        self._user_ids: list[str] = []
        self._matrix = np.empty((0, EMBED_DIM), dtype=np.float32)
        self._owner_idx = np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.templates)

    def add(self, user_id: str, embeddings: np.ndarray) -> None:
        emb = _normalise(embeddings)
        old = self.templates.get(user_id)
        self.templates[user_id] = emb if old is None else np.vstack([old, emb])
        self._dirty = True

    def _rebuild(self) -> None:
        self._user_ids = list(self.templates)
        rows = list(self.templates.values())
        owners = np.arange(len(rows), dtype=np.int64)
        if self.agg == "mean":
            matrix = _normalise(np.stack([x.mean(axis=0) for x in rows]))
            self._owner_idx = owners
        else:
            matrix = np.vstack(rows)
            self._owner_idx = np.repeat(owners, [len(x) for x in rows])
        self._matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self._dirty = False

    def search(self, embedding: np.ndarray, top_k: int = 5) -> Match:
        if not self.templates:
            return Match(user_id=None, score=0.0, top_k=[])
        if self._dirty:
            self._rebuild()
        sims = self._matrix @ _normalise(embedding)[0]
        if self.agg == "max":
            scores = np.full(len(self._user_ids), -np.inf, dtype=np.float32)
            np.maximum.at(scores, self._owner_idx, sims)
        else:
            scores = sims
        order = np.argsort(-scores, kind="stable")
        ranked = [(self._user_ids[i], float(scores[i])) for i in order[: max(top_k, 0)]]
        best = order[0]
        return Match(user_id=self._user_ids[best], score=float(scores[best]), top_k=ranked)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = [uid for uid, t in self.templates.items() for _ in range(len(t))]
        vectors = (
            np.vstack(list(self.templates.values()))
            if self.templates
            else np.zeros((0, EMBED_DIM), dtype=np.float32)
        )
        np.savez(path, ids=np.array(ids, dtype=str), vectors=vectors)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            ids, vectors = data["ids"].tolist(), data["vectors"]
        groups: dict[str, list[int]] = {}
        for i, uid in enumerate(ids):
            groups.setdefault(uid, []).append(i)
        self.templates = {}
        self._dirty = True
        for uid, indices in groups.items():
            self.add(uid, vectors[indices])
