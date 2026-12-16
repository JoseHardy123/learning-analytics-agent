"""Semantic memory: ChromaDB index over event/report summaries.

SQLite stays the source of truth for metrics; Chroma only answers
"have I seen something like this before".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..logging import get_logger
from ..schemas import StateEvent
from .embedding import HashEmbedding, build_embedder

log = get_logger("memory.vector")


class SemanticMemory:
    def __init__(
        self,
        path: str | Path,
        collection: str = "state_memory",
        embedder=None,
        device: str = "cpu",
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
    ):
        import chromadb

        self.path = Path(path).expanduser()
        self.path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or build_embedder(embedding_model, device)
        if isinstance(self.embedder, HashEmbedding):
            collection += "_hash"
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            name=collection,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ write
    def add(
        self,
        doc_id: str,
        document: str,
        metadata: dict[str, Any],
    ) -> None:
        if not document.strip():
            return
        clean_meta: dict[str, Any] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                clean_meta[key] = value
            else:
                clean_meta[key] = json.dumps(value, ensure_ascii=False, default=str)
        vector = self.embedder.encode_one(document)
        self.collection.upsert(
            ids=[doc_id],
            documents=[document],
            metadatas=[clean_meta],
            embeddings=[np.asarray(vector, dtype=np.float32).tolist()],
        )
        log.debug("indexed %s (%s)", doc_id, metadata.get("source_type"))

    def add_event(self, event: StateEvent) -> None:
        self.add(
            doc_id=event.event_id,
            document=event.summary,
            metadata={
                "student_id": event.student_id,
                "event_type": event.event_type.value,
                "source_type": "state_event",
                "end_ts": event.end_time.timestamp(),
                "source_id": event.event_id,
                "date": event.start_time.date().isoformat(),
                "start_time": event.start_time.strftime("%H:%M"),
                "end_time": event.end_time.strftime("%H:%M"),
            },
        )

    def add_report(self, student_id: str, report_date: str, text: str) -> None:
        self.add(
            doc_id=f"REPORT_{student_id}_{report_date}",
            document=text,
            metadata={
                "student_id": student_id,
                "event_type": "daily_report",
                "source_type": "daily_summary",
                "source_id": f"REPORT_{student_id}_{report_date}",
                "date": report_date,
            },
        )

    # ------------------------------------------------------------------ query
    def query(
        self,
        text: str,
        student_id: str,
        top_k: int = 3,
        threshold: float = 0.35,
        before: float | None = None,
    ) -> list[dict[str, Any]]:
        if self.collection.count() == 0:
            return []
        vector = self.embedder.encode_one(text)
        result = self.collection.query(
            query_embeddings=[np.asarray(vector, dtype=np.float32).tolist()],
            n_results=max(1, top_k),
            where={"student_id": student_id} if before is None else {
                "$and": [{"student_id": student_id}, {"source_type": "state_event"},
                         {"end_ts": {"$lte": before}}]
            },
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            similarity = 1.0 - float(dist)  # cosine space
            if similarity < threshold:
                continue
            hits.append(
                {
                    "id": doc_id,
                    "document": doc,
                    "metadata": meta or {},
                    "similarity": round(similarity, 4),
                }
            )
        return hits

    def count(self) -> int:
        return int(self.collection.count())


def build_semantic_memory(cfg, embedder=None) -> SemanticMemory:
    path = cfg.resolve_path(cfg.memory.chroma_path)
    return SemanticMemory(
        path=path,
        collection=cfg.memory.collection,
        embedder=embedder,
        embedding_model=cfg.llm.embedding_model,
        device=cfg.llm.embedding_device,
    )
