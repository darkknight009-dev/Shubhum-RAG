from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
STORE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "vector_store.json"


def _get_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    import os
    key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("NVIDIA_API_KEY")
    url = base_url or os.getenv("OPENAI_BASE_URL", NVIDIA_BASE_URL)
    return OpenAI(api_key=key, base_url=url)


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks if chunks else [text]


def _get_embeddings(
    client: OpenAI, texts: list[str], model: str = EMBEDDING_MODEL,
    input_type: str = "passage",
) -> list[list[float]]:
    response = client.embeddings.create(
        model=model, input=texts, extra_body={"input_type": input_type}
    )
    return [item.embedding for item in response.data]


def _record_to_text(record: dict[str, Any]) -> str:
    data = record.get("data", {})
    parts = [
        f"Source: {record.get('source_file', 'unknown')}",
        f"Valve S/N: {data.get('valve_serial_no', 'N/A')}",
        f"Model: {data.get('model_type', 'N/A')}",
        f"Size: {data.get('size_mm', 'N/A')}mm",
        f"Protocol: {data.get('protocol_no', 'N/A')} Rev {data.get('protocol_revision', 'N/A')}",
        f"Test Type: {data.get('test_type', 'N/A')}",
        f"Cycles: {data.get('cycles_completed_in_millions', 'N/A')}M",
    ]
    defects = data.get("defects", [])
    if defects:
        defect_strs = []
        for d in defects:
            defect_strs.append(
                f"{d.get('type', '?')} on leaflet {d.get('leaflet', '?')} {d.get('side', '?')}"
            )
        parts.append(f"Defects: {'; '.join(defect_strs)}")
    if data.get("additional_observations_tissue"):
        parts.append(f"Tissue observations: {data['additional_observations_tissue']}")
    if data.get("additional_observations_frame_suture_cloth"):
        parts.append(f"Frame observations: {data['additional_observations_frame_suture_cloth']}")
    return "\n".join(parts)


class VectorStore:
    def __init__(self, persist_path: str | Path | None = None):
        self.persist_path = Path(persist_path) if persist_path else None
        self.chunks: list[str] = []
        self.metadatas: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

    def add_records(self, records: list[dict[str, Any]], client: OpenAI | None = None) -> int:
        if client is None:
            client = _get_client()

        all_texts: list[str] = []
        all_meta: list[dict[str, Any]] = []

        for record in records:
            text = _record_to_text(record)
            source = record.get("source_file", "unknown")
            chunks = _chunk_text(text)
            for i, chunk in enumerate(chunks):
                all_texts.append(chunk)
                all_meta.append({"source_file": source, "chunk_index": i})

        if not all_texts:
            return 0

        batch_size = 64
        all_embeddings: list[list[float]] = []
        for i in range(0, len(all_texts), batch_size):
            batch = all_texts[i : i + batch_size]
            embs = _get_embeddings(client, batch)
            all_embeddings.extend(embs)

        self.chunks.extend(all_texts)
        self.metadatas.extend(all_meta)

        new_emb = np.array(all_embeddings, dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = new_emb
        else:
            self.embeddings = np.vstack([self.embeddings, new_emb])

        if self.persist_path:
            self.save()

        return len(all_texts)

    def search(
        self, query: str, k: int = 5, client: OpenAI | None = None
    ) -> list[dict[str, Any]]:
        if client is None:
            client = _get_client()
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_emb = np.array(_get_embeddings(client, [query], input_type="query")[0], dtype=np.float32)
        sims = np.dot(self.embeddings, query_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-10
        )
        top_k = np.argsort(sims)[::-1][:k]

        results = []
        for idx in top_k:
            results.append(
                {
                    "chunk": self.chunks[idx],
                    "metadata": self.metadatas[idx],
                    "score": float(sims[idx]),
                }
            )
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
