from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from llama_index.llms.gemini import Gemini

from ..database import operations as db_ops
from .rag_service import RAGService


class ChatService:
    def __init__(self, rag_service: Optional[RAGService] = None):
        self._rag = rag_service or RAGService()
        self._rag.initialize_vector_store()
        gemini_model = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        self._llm = Gemini(model=gemini_model)

    def initialize_chat_engine(self, rfp_id: int) -> None:
        # For future: scope retriever to RFP-related docs
        _ = rfp_id

    async def get_chat_history(self, rfp_id: int, limit: int = 50) -> List[dict]:
        entries = await db_ops.get_chat_history_by_rfp(rfp_id, limit=limit)
        return [
            {
                "id": e.id,
                "user": e.user_message,
                "assistant": e.assistant_response,
                "timestamp": e.timestamp,
                "citations": e.citations,
            }
            for e in entries
        ]

    async def clear_chat_history(self, rfp_id: int) -> int:
        return await db_ops.clear_chat_history(rfp_id)

    def generate_response_with_citations(self, query: str, context: Optional[dict] = None) -> Dict:
        # Enhanced query with system prompt for better responses
        enhanced_query = f"""
You are an expert RFP analyst providing detailed, professional responses. 

Requirements:
- Use proper markdown formatting with **bold**, bullet points, and numbered lists
- Be specific and actionable in your recommendations
- Include relevant technical details and specifications
- Cite sources when referencing specific information
- Structure your response with clear headings and sections
- Use tables when presenting comparative data

Question: {query}

Provide a comprehensive, well-formatted response:
"""
        
        # Use RAG with enhanced context
        index = self._rag._ensure_index()
        query_engine = index.as_query_engine(
            similarity_top_k=8,  # Increased for better context
        )
        
        response = query_engine.query(enhanced_query)
        
        # Extract formatted citations with actual content and tables
        sources = []
        source_nodes = getattr(response, "source_nodes", []) or []
        for idx, node in enumerate(source_nodes, 1):
            node_text = node.get_content("none") if hasattr(node, "get_content") else str(node)
            content_preview = (node_text or "")[:400].replace("\n", " ")
            meta = getattr(node, "metadata", {}) or {}
            
            page_label = self._resolve_page_label(meta)
            source_title = meta.get("name", "Document")
            
            # Extract HTML tables if present
            table_html = self._extract_first_html_table(node_text or "")
            
            sources.append({
                "index": idx,
                "page": page_label,
                "title": source_title,
                "content_preview": content_preview,
                "full_content": node_text,
                "table_html": table_html,
                "metadata": meta
            })
        
        # Format response with enhanced markdown structure
        formatted_response = self._format_response_markdown(str(response))
        
        result = {
            "response": formatted_response,
            "sources": sources
        }
        
        if context:
            result["context"] = context
        return result

    def _resolve_page_label(self, meta: Dict[str, Any], default: str = "?") -> str:
        """Resolve a human-friendly page label from node metadata."""
        try:
            if not isinstance(meta, dict):
                return default
            candidates = [
                meta.get("page_label"),
                meta.get("page"),
                meta.get("page_number"),
                meta.get("page_num"),
                meta.get("source_page"),
            ]
            for val in candidates:
                if val is None:
                    continue
                if isinstance(val, (int, float)):
                    n = int(val)
                    return str(n + 1) if n == 0 else str(n)
                sval = str(val).strip()
                if sval:
                    return sval
            return default
        except Exception:
            return default

    def _format_response_markdown(self, response: str) -> str:
        """Format response with proper markdown structure."""
        if not response:
            return response
            
        # Add proper line breaks and formatting
        formatted = response.strip()
        
        # Ensure bullet points are properly formatted
        formatted = re.sub(r'(?<!\n)\n-\s', '\n\n- ', formatted)
        formatted = re.sub(r'(?<!\n)\n\*\s', '\n\n* ', formatted)
        formatted = re.sub(r'(?<!\n)\n\d+\.\s', '\n\n1. ', formatted)
        
        # Ensure paragraphs have proper spacing
        formatted = re.sub(r'\.(?!\s*\n)\s*([A-Z])', r'.\n\n\1', formatted)
        
        # Clean up multiple newlines
        formatted = re.sub(r'\n{3,}', '\n\n', formatted)
        
        return formatted.strip()

    def _extract_first_html_table(self, text: str) -> Optional[str]:
        """Extract first HTML table from text for rendering."""
        if not isinstance(text, str):
            return None
        try:
            import re
            m = re.search(r"<table[\s\S]*?</table>", text, re.IGNORECASE)
            return m.group(0) if m else None
        except Exception:
            return None

    async def save_chat_interaction(
        self, rfp_id: int, user_msg: str, assistant_response: str, citations: Optional[dict]
    ) -> None:
        await db_ops.add_chat_entry(
            rfp_id=rfp_id,
            user_message=user_msg,
            assistant_response=assistant_response,
            citations=citations or {},
        )

    async def process_chat_message(
        self, message: str, rfp_id: int, chat_history: Optional[List[dict]] = None
    ) -> Dict:
        _ = chat_history  # placeholder for future context windowing
        rag_result = self.generate_response_with_citations(message)
        response_text: str = rag_result.get("response", "")
        citations = {"sources": rag_result.get("sources", [])}
        await self.save_chat_interaction(rfp_id, message, response_text, citations)
        return {"text": response_text, "citations": citations}
