"""Section Specialist Agent - Generates high-quality content for specific proposal sections."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .base import BaseAgent, AgentResult, SectionContent
from .prompts import SECTION_SPECIALIST_PROMPT
from ..services.rag_service import RAGService


class SectionSpecialist(BaseAgent):
    """Agent specialized in generating content for specific proposal sections."""
    
    def __init__(self, rag_service: Optional[RAGService] = None, **kwargs):
        super().__init__(**kwargs)
        self.rag_service = rag_service or RAGService()
        self.rag_service.initialize_vector_store()
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Generate section content using RAG and specialized prompting.
        
        Args:
            input_data: {
                "section_name": str,
                "question": str,
                "sub_questions": list,
                "context_sources": list (optional),
                "section_requirements": dict (optional)
            }
            
        Returns:
            AgentResult with generated section content
        """
        try:
            section_name = input_data.get("section_name", "")
            question = input_data.get("question", "")
            sub_questions = input_data.get("sub_questions", [])
            
            if not section_name or not question:
                return AgentResult(
                    success=False,
                    data={},
                    error="Section name and question are required"
                )
            
            # Retrieve relevant context using RAG
            self.logger.info(f"Retrieving context for section: {section_name}")
            context = await self._retrieve_relevant_context(question, sub_questions)
            
            # Generate section content
            self.logger.info(f"Generating content for section: {section_name}")
            content = await self._generate_section_content(
                section_name, question, sub_questions, context
            )
            
            # Extract sources used
            sources_used = [source.get("title", "Unknown") for source in context.get("sources", [])]
            
            # Calculate confidence based on context quality
            confidence = self._calculate_confidence(context, content)
            
            section_content = SectionContent(
                section_name=section_name,
                content=content,
                sources_used=sources_used,
                confidence=confidence
            )
            
            return AgentResult(
                success=True,
                data=section_content.model_dump(),
                metadata={
                    "sources_count": len(sources_used),
                    "content_length": len(content),
                    "confidence": confidence
                }
            )
            
        except Exception as e:
            self.logger.error(f"Section generation failed for {section_name}: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
    
    async def _retrieve_relevant_context(
        self, question: str, sub_questions: List[str]
    ) -> Dict[str, Any]:
        """Retrieve relevant context using RAG for the question."""
        # Combine main question with sub-questions for better retrieval
        combined_query = question
        if sub_questions:
            combined_query += " " + " ".join(sub_questions)
        
        # Use the enhanced RAG service
        context = self.rag_service.query_documents(combined_query, top_k=6)
        return context
    
    async def _generate_section_content(
        self, section_name: str, question: str, sub_questions: List[str], context: Dict[str, Any]
    ) -> str:
        """Generate section content using specialized prompting."""
        # Format context for prompt
        context_text = self._format_context_for_prompt(context)
        
        prompt = SECTION_SPECIALIST_PROMPT.format(
            section_name=section_name,
            question=question,
            sub_questions=json.dumps(sub_questions) if sub_questions else "None",
            context=context_text
        )
        
        response = await self.llm.acomplete(prompt)
        content = str(response).strip()
        
        # Post-process content for better formatting
        content = self._post_process_content(content)
        
        return content
    
    def _format_context_for_prompt(self, context: Dict[str, Any]) -> str:
        """Format retrieved context for the generation prompt."""
        if not context or not context.get("sources"):
            return "No relevant context found in knowledge base."
        
        context_parts = []
        for idx, source in enumerate(context.get("sources", []), 1):
            title = source.get("title", "Document")
            page = source.get("page", "?")
            content = source.get("full_content", source.get("content_preview", ""))
            
            context_parts.append(f"Source {idx} - {title} (Page {page}):\n{content}\n")
        
        return "\n---\n".join(context_parts)
    
    def _post_process_content(self, content: str) -> str:
        """Post-process generated content for better formatting."""
        if not content:
            return content
        
        # Ensure proper heading format
        lines = content.split('\n')
        processed_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                processed_lines.append('')
                continue
            
            # Convert section headings to proper markdown
            if line.endswith(':') and not line.startswith('#'):
                processed_lines.append(f"## {line[:-1]}")
            else:
                processed_lines.append(line)
        
        return '\n'.join(processed_lines)
    
    def _calculate_confidence(self, context: Dict[str, Any], content: str) -> float:
        """Calculate confidence score for the generated content."""
        # Base confidence
        confidence = 0.7
        
        # Boost for having sources
        sources_count = len(context.get("sources", []))
        if sources_count > 0:
            confidence += min(0.2, sources_count * 0.05)
        
        # Boost for content length (indicates detail)
        content_length = len(content)
        if content_length > 500:
            confidence += 0.1
        
        # Boost for structured content (headings, bullets)
        if any(marker in content for marker in ['##', '###', '- ', '* ', '1. ']):
            confidence += 0.1
        
        return min(1.0, confidence)
