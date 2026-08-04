"""Retriever: embed a question, find the nearest real legal passages in the FAISS index."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_INDEX_DIR = Path("artifacts/rag_index")


@dataclass
class Passage:
    source: str
    text: str
    score: float


class Retriever:
    def __init__(self, index_dir: str | Path = DEFAULT_INDEX_DIR):
        index_dir = Path(index_dir)
        meta_path = index_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.embed_model = meta.get("embed_model", "BAAI/bge-small-en-v1.5")
        self.embedder = SentenceTransformer(self.embed_model)
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        with open(index_dir / "records.pkl", "rb") as f:
            self.records = pickle.load(f)

    def search(self, question: str, k: int = 4) -> list[Passage]:
        qv = self.embedder.encode([question], normalize_embeddings=True).astype(np.float32)
        scores, ids = self.index.search(qv, k)
        out = []
        for i, s in zip(ids[0], scores[0]):
            if i < 0:
                continue
            r = self.records[i]
            out.append(Passage(source=r["source"], text=r["text"], score=float(s)))
        return out
