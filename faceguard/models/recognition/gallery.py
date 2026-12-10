"""In-memory gallery: cosine similarity, several templates per person, best score wins."""

from pathlib import Path

import numpy as np

from faceguard.core.interfaces import EMBED_DIM, Match


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1, EMBED_DIM)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class InMemoryGallery:
    def __init__(self) -> None:
        self.templates: dict[str, np.ndarray] = {}  # user_id -> (k, 512)

    def __len__(self) -> int:
        return len(self.templates)

    def add(self, user_id: str, embeddings: np.ndarray) -> None:
        emb = _normalise(embeddings)
        old = self.templates.get(user_id)
        self.templates[user_id] = emb if old is None else np.vstack([old, emb])

    def search(self, embedding: np.ndarray, top_k: int = 5) -> Match:
        if not self.templates:
            return Match(user_id=None, score=0.0, top_k=[])
        query = _normalise(embedding)[0]
        scores = {uid: float((t @ query).max()) for uid, t in self.templates.items()}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return Match(user_id=ranked[0][0], score=ranked[0][1], top_k=ranked)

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
        data = np.load(path, allow_pickle=False)
        self.templates = {}
        for uid in dict.fromkeys(data["ids"].tolist()):  # keep order, unique
            self.add(uid, data["vectors"][data["ids"] == uid])
