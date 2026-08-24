from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

XKIRO_BASE_URL = "https://api.xkiro.com/v1"
XKIRO_MODEL = "qwen/qwen3.8-max"
EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
STORE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "pdf_store.json"


def _get_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    key = api_key or os.getenv("XKIRO_API_KEY") or os.getenv("NVIDIA_API_KEY")
    url = base_url or XKIRO_BASE_URL
    return OpenAI(api_key=key, base_url=url)


def _get_embeddings(client: OpenAI, texts: list[str]) -> list[list[float]]:
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    if nvidia_key:
        emb_client = OpenAI(api_key=nvidia_key, base_url="https://integrate.api.nvidia.com/v1")
        response = emb_client.embeddings.create(
            model=EMBEDDING_MODEL, input=texts, extra_body={"input_type": "passage"}
        )
    else:
        response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in response.data]


def _get_query_embedding(client: OpenAI, text: str) -> list[float]:
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    if nvidia_key:
        emb_client = OpenAI(api_key=nvidia_key, base_url="https://integrate.api.nvidia.com/v1")
        response = emb_client.embeddings.create(
            model=EMBEDDING_MODEL, input=[text], extra_body={"input_type": "query"}
        )
    else:
        response = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return response.data[0].embedding


class PDFStore:
    def __init__(self, persist_path: str | Path | None = None):
        self.persist_path = Path(persist_path) if persist_path else None
        self.chunks: list[str] = []
        self.metadatas: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

    def add_pdf(self, pdf_path: str | Path) -> int:
        from pdf_store import load_pdf_text

        data = load_pdf_text(pdf_path)
        source = data["source_file"]

        client = _get_client()
        all_texts = data["chunks"]
        all_meta = [{"source_file": source, "chunk_index": i} for i in range(len(all_texts))]

        if not all_texts:
            return 0

        embs = _get_embeddings(client, all_texts)

        self.chunks.extend(all_texts)
        self.metadatas.extend(all_meta)

        new_emb = np.array(embs, dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = new_emb
        else:
            self.embeddings = np.vstack([self.embeddings, new_emb])

        if self.persist_path:
            self.save()

        return len(all_texts)

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        client = _get_client()
        query_emb = np.array(_get_query_embedding(client, query), dtype=np.float32)

        sims = np.dot(self.embeddings, query_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-10
        )
        top_k = np.argsort(sims)[::-1][:k]

        results = []
        for idx in top_k:
            results.append({
                "chunk": self.chunks[idx],
                "metadata": self.metadatas[idx],
                "score": float(sims[idx]),
            })
        return results

    def save(self) -> None:
        if self.persist_path is None:
            return
        data = {
            "chunks": self.chunks,
            "metadatas": self.metadatas,
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else None,
        }
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self.persist_path.write_text(json.dumps(data), encoding="utf-8")

    def load(self) -> bool:
        if self.persist_path is None or not self.persist_path.exists():
            return False
        data = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self.chunks = data["chunks"]
        self.metadatas = data["metadatas"]
        self.embeddings = np.array(data["embeddings"], dtype=np.float32) if data["embeddings"] else None
        return True

    def count(self) -> int:
        return len(self.chunks)
