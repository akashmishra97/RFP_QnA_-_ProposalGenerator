from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import chromadb
from llama_index.core import Document as LlamaDocument
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core import Settings
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.gemini import Gemini
from llama_index.vector_stores.chroma import ChromaVectorStore

from ..database.models import Document as DbDocument


class RAGService:
    def __init__(self, persist_path: Optional[str] = None):
        self.persist_path = persist_path or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        os.makedirs(self.persist_path, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_path)
        self._collection = self._client.get_or_create_collection(name="rfp_documents")
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)
        self._storage_context = StorageContext.from_defaults(vector_store=self._vector_store)
        self._embedding = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")
        gemini_model = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        self._llm = Gemini(model=gemini_model)
        Settings.llm = self._llm
        Settings.embed_model = self._embedding
        self._index: Optional[VectorStoreIndex] = None

    def initialize_vector_store(self) -> None:
        if self._index is None:
            self._index = VectorStoreIndex([], storage_context=self._storage_context, embed_model=self._embedding)

    def _ensure_index(self) -> VectorStoreIndex:
        if self._index is None:
            self.initialize_vector_store()
        assert self._index is not None
        return self._index

    def index_documents(self, documents: List[DbDocument]) -> None:
        index = self._ensure_index()
        node_parser = SimpleNodeParser()
        nodes = []
        for d in documents:
            # Read actual file content for indexing
            meta = {
                "id": d.id,
                "name": d.name,
                "type": d.document_type,
                **(d.metadata_json or {}),
            }

            chunks = meta.get("section_chunks") or []
            chunk_list = chunks if isinstance(chunks, list) else []

            if not chunk_list:
                try:
                    from ..services.document_processor import extract_text

                    text, _ = extract_text(d.file_path)
                    chunk_list = [text] if text else []
                except Exception:
                    chunk_list = []

            if not chunk_list:
                chunk_list = [f"Document:{d.name} Path:{d.file_path}"]

            for chunk in chunk_list:
                doc = LlamaDocument(text=chunk, metadata=meta)
                nodes.extend(node_parser.get_nodes_from_documents([doc]))
        index.insert_nodes(nodes)

    def add_document_to_index(self, document: DbDocument) -> None:
        self.index_documents([document])

    def delete_document_from_index(self, doc_id: int) -> None:
        # Chroma API can delete by metadata filter; here we clear and rebuild is a simple approach
        self._collection.delete(where={"id": doc_id})

    def query_documents(
        self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        index = self._ensure_index()
        retriever = index.as_retriever(similarity_top_k=top_k)
        if filters and hasattr(retriever, "filters"):
            retriever.filters = filters  # type: ignore[attr-defined]
        synthesizer = get_response_synthesizer(llm=self._llm)
        query_engine = index.as_query_engine(response_synthesizer=synthesizer)
        response = query_engine.query(query)
        sources = [
            {
                "score": float(node.score) if hasattr(node, "score") and node.score is not None else None,
                "metadata": node.metadata,
            }
            for node in response.source_nodes
        ]
        return {"response": str(response), "sources": sources}

    def get_retrieval_context(self, query: str, include_metadata: bool = True) -> Dict[str, Any]:
        result = self.query_documents(query, top_k=5)
        if not include_metadata:
            for s in result.get("sources", []):
                s.pop("metadata", None)
        return result
