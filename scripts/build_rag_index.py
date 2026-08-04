"""Build the RAG search index from the legal corpus.

Chunks the corpus, embeds each chunk with a sentence-embedding model, and writes
a FAISS index to artifacts/rag_index/. Run once (re-run when data changes).

Usage:
    python scripts/build_rag_index.py
    python scripts/build_rag_index.py --max-docs 5000
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OUT_DIR = Path("artifacts/rag_index")
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


def load_legal_texts(max_docs: int):
    """Pull real Indian legal text from the permissive sources."""
    from datasets import load_dataset

    passages = []

    print("loading income tax act...")
    try:
        ds = load_dataset("varshith7/income-tax-act-india", split="train")
        for row in ds:
            title = row.get("section_title", "")
            body = ((row.get("content") or "") + " " + (row.get("summary") or "")).strip()
            if len(body) > 40:
                sec = row.get("section_id", "?")
                passages.append((f"Income-tax Act, Section {sec} - {title}", body))
    except Exception as e:
        print("  (skipped:", e, ")")

    print("loading legal documents...")
    try:
        ds = load_dataset("KanoonGPT/indian-legal-documents", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i >= max_docs:
                break
            text = row.get("text") or ""
            if len(text) > 200:
                passages.append((row.get("document_title", f"Legal document {i}")[:120], text))
    except Exception as e:
        print("  (skipped:", e, ")")

    print(f"loaded {len(passages)} raw passages")
    return passages


def chunk(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    if len(text) <= size:
        return [text]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=3000)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    passages = load_legal_texts(args.max_docs)

    records = []
    for source, text in passages:
        for c in chunk(text):
            if len(c.strip()) > 40:
                records.append({"source": source, "text": c.strip()})
    print(f"{len(records)} chunks after splitting")

    print(f"loading embedder {EMBED_MODEL}...")
    embedder = SentenceTransformer(EMBED_MODEL)
    print("embedding (slow part, a few minutes)...")
    vecs = embedder.encode([r["text"] for r in records], normalize_embeddings=True,
                           show_progress_bar=True, batch_size=64).astype(np.float32)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(OUT_DIR / "index.faiss"))
    with open(OUT_DIR / "records.pkl", "wb") as f:
        pickle.dump(records, f)
    (OUT_DIR / "meta.json").write_text(json.dumps(
        {"embed_model": EMBED_MODEL, "chunks": len(records), "dim": int(vecs.shape[1])}, indent=2))

    print(f"\nindex built: {len(records)} chunks -> {OUT_DIR}/")
    print("next: python scripts/rag_app.py")


if __name__ == "__main__":
    main()
