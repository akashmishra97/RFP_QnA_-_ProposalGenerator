from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from llama_cloud_services import LlamaParse
from llama_cloud_services.parse.types import JobResult, PageItem

from ..database import operations as db_ops
from ..database.database import transactional_session


SUPPORTED_TYPES = {
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
}


logger = logging.getLogger(__name__)


@dataclass
class ProcessedDocument:
    name: str
    file_path: str
    document_type: str
    file_size: int
    metadata: dict
    text: str
    chunks: List[str]


def _detect_mime(file_path: str) -> str:
    guessed, _ = mimetypes.guess_type(file_path)
    return guessed or "application/octet-stream"


def validate_file(file_path: str, max_size_mb: int = 50) -> Tuple[bool, str]:
    if not os.path.exists(file_path):
        return False, "File does not exist."
    size = os.path.getsize(file_path)
    if size > max_size_mb * 1024 * 1024:
        return False, "File exceeds maximum size."
    mime = _detect_mime(file_path)
    if mime not in SUPPORTED_TYPES:
        return False, f"Unsupported file type: {mime}"
    return True, "OK"


def extract_text(file_path: str) -> Tuple[str, dict]:
    mime = _detect_mime(file_path)
    metadata: dict = {"mime": mime}
    text = ""

    if mime == "application/pdf":
        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages)
        metadata["num_pages"] = len(reader.pages)
    elif mime == "text/plain":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = DocxDocument(file_path)
        paras = [p.text for p in doc.paragraphs]
        text = "\n".join(paras)
        metadata["num_paragraphs"] = len(paras)
    else:
        raise ValueError(f"Unsupported MIME type: {mime}")

    return text, metadata


def chunk_document(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    chunks: List[str] = []
    if not text:
        return chunks
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks


def _is_heading(item: PageItem) -> bool:
    if not item.type:
        return False
    item_type = item.type.lower()
    return "heading" in item_type or item_type in {"title", "section"}


def _clean_heading(value: str) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"^#+\s*", "", value).strip()
    return cleaned or value.strip()


def _item_to_text(item: PageItem) -> Optional[str]:
    if item.md and item.md.strip():
        return item.md.strip()
    if item.value and item.value.strip():
        return item.value.strip()
    if item.rows:
        rows = [" | ".join(str(cell) for cell in row if cell is not None) for row in item.rows]
        rows = [row for row in rows if row.strip()]
        if rows:
            return "\n".join(rows)
    return None


def _sections_from_job(job: JobResult) -> Tuple[str, dict, List[str]]:
    sections: List[Tuple[str, List[str]]] = []
    current_title: Optional[str] = None
    current_content: List[str] = []

    for page in job.pages or []:
        for item in page.items or []:
            if _is_heading(item):
                heading_source = item.value or item.md or ""
                heading = _clean_heading(heading_source)
                if current_content:
                    sections.append((current_title or "Document", current_content))
                    current_content = []
                current_title = heading or current_title or "Section"
            else:
                block = _item_to_text(item)
                if block:
                    current_content.append(block)

    if current_content:
        sections.append((current_title or "Document", current_content))

    if not sections:
        # Fallback: gather all text into a single section
        all_blocks = []
        for page in job.pages or []:
            for item in page.items or []:
                block = _item_to_text(item)
                if block:
                    all_blocks.append(block)
        if all_blocks:
            sections = [("Document", all_blocks)]

    section_texts: List[str] = []
    section_titles: List[str] = []
    for title, blocks in sections:
        title = title or "Document"
        content = "\n\n".join(blocks).strip()
        combined = f"{title}\n\n{content}".strip() if content else title
        section_titles.append(title)
        section_texts.append(combined)

    combined_text = "\n\n".join(section_texts).strip()

    metadata: dict = {
        "parser": "llama_parse",
        "section_titles": section_titles,
        "llama_parse_job_id": job.job_id,
    }
    if job.job_metadata:
        metadata.update(
            {
                "llama_parse_pages": job.job_metadata.job_pages,
                "llama_parse_auto_mode_pages": job.job_metadata.job_auto_mode_triggered_pages,
                "llama_parse_cache_hit": job.job_metadata.job_is_cache_hit,
            }
        )
    return combined_text, metadata, section_texts


async def _parse_with_llamaparse(file_path: str) -> Tuple[str, dict, List[str]]:
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError("LLAMA_CLOUD_API_KEY is not set")

    parse_mode = os.getenv("LLAMAPARSE_MODE", "parse_page_with_agent")
    model = os.getenv("LLAMAPARSE_MODEL", "gemini-2.5-flash")
    high_res_ocr = os.getenv("LLAMAPARSE_HIGH_RES_OCR", "true").lower() in {
        "true",
        "1",
        "yes",
        "y",
    }
    outlined_table_extraction = (
        os.getenv("LLAMAPARSE_OUTLINED_TABLES", "true").lower()
        in {"true", "1", "yes", "y"}
    )
    output_tables_as_html = (
        os.getenv("LLAMAPARSE_TABLES_AS_HTML", "true").lower()
        in {"true", "1", "yes", "y"}
    )

    parser = LlamaParse(
        api_key=api_key,
        parse_mode=parse_mode,
        model=model,
        high_res_ocr=high_res_ocr,
        outlined_table_extraction=outlined_table_extraction,
        output_tables_as_HTML=output_tables_as_html,
    )

    job_result = await parser.aparse(file_path)
    job: JobResult
    if isinstance(job_result, list):
        if not job_result:
            raise ValueError("LlamaParse returned no results")
        job = job_result[0]
    else:
        job = job_result

    return _sections_from_job(job)


async def _parse_document_contents(file_path: str) -> Tuple[str, dict, List[str]]:
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if api_key:
        try:
            text, metadata, sections = await _parse_with_llamaparse(file_path)
            if sections:
                return text, metadata, sections
            return text, metadata, chunk_document(text)
        except Exception as err:  # noqa: BLE001
            logger.warning(
                "LlamaParse failed for %s (%s). Falling back to local parser.",
                file_path,
                err,
                exc_info=True,
            )

    text, metadata = extract_text(file_path)
    chunks = chunk_document(text)
    metadata.setdefault("parser", "builtin")
    metadata.setdefault("section_titles", [])
    return text, metadata, chunks


async def upsert_document(document_data: ProcessedDocument, *, session=None) -> int:
    using_external_session = session is not None
    if session is None:
        manager = transactional_session()
        session_context = manager.__aenter__()
        session = await session_context

    existing = await db_ops.get_document_by_file_path(
        document_data.file_path, session=session
    )

    metadata_blob = {
        **document_data.metadata,
        "chunks_count": len(document_data.chunks),
        "section_chunks": document_data.chunks,
    }

    if existing:
        doc = await db_ops.update_document(
            existing.id,
            name=document_data.name,
            document_type=document_data.document_type,
            file_size=document_data.file_size,
            metadata=metadata_blob,
            embedding_status="pending",
            session=session,
        )
    else:
        doc = await db_ops.create_document(
            name=document_data.name,
            file_path=document_data.file_path,
            document_type=document_data.document_type,
            file_size=document_data.file_size,
            metadata=metadata_blob,
            embedding_status="pending",
            session=session,
        )

    if not using_external_session:
        await manager.__aexit__(None, None, None)

    return doc.id


async def process_document(file_path: str, document_type: str) -> ProcessedDocument:
    ok, msg = validate_file(file_path)
    if not ok:
        raise ValueError(msg)

    name = os.path.basename(file_path)
    size = os.path.getsize(file_path)

    text, meta, chunks = await _parse_document_contents(file_path)
    if not chunks and text:
        chunks = chunk_document(text)

    processed = ProcessedDocument(
        name=name,
        file_path=file_path,
        document_type=document_type,
        file_size=size,
        metadata=meta,
        text=text,
        chunks=chunks,
    )

    if document_type == "RFP":
        existing = await db_ops.get_rfp_by_file_path(file_path)
        if not existing:
            await db_ops.create_rfp(title=name, file_path=file_path)

    doc_id = await upsert_document(processed)

    # Auto-index the document for RAG
    try:
        from .rag_service import RAGService
        from ..database.operations import get_document

        rag = RAGService()
        rag.initialize_vector_store()
        doc = await get_document(doc_id)
        if doc:
            rag.add_document_to_index(doc)
            await db_ops.update_document_embedding_status(doc_id, "indexed")
    except Exception:
        # If indexing fails, document is still saved but not indexed
        pass

    return processed
