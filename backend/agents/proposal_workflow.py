"""Multi-agent proposal generation workflow using LlamaIndex Workflows."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

from .assembly_coordinator import AssemblyCoordinator
from .question_extractor import QuestionExtractor
from .section_specialist import SectionSpecialist
from .template_extractor import TemplateExtractor
from ..database import operations as db_ops
from ..services.rag_service import RAGService

logger = logging.getLogger(__name__)

# Workflow Events
class TemplateExtractedEvent(Event):
    template_data: Dict[str, Any]

class QuestionsGeneratedEvent(Event):
    questions_data: Dict[str, Any]
    template_data: Dict[str, Any]

class SectionGeneratedEvent(Event):
    section_content: Dict[str, Any]
    section_index: int
    total_sections: int

class AllSectionsCompleteEvent(Event):
    all_sections: List[Dict[str, Any]]
    template_data: Dict[str, Any]

class ProposalCompleteEvent(Event):
    proposal_data: Dict[str, Any]


ProgressCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]


class ProposalWorkflow(Workflow):
    """Multi-agent workflow for generating high-quality proposals."""
    
    def __init__(self, 
                 progress_callback: Optional[ProgressCallback] = None,
                 rag_service: Optional[RAGService] = None):
        super().__init__()
        self.progress_callback = progress_callback
        self.rag_service = rag_service or RAGService()
        
        # Initialize agents
        self.template_extractor = TemplateExtractor()
        self.question_extractor = QuestionExtractor()
        self.section_specialist = SectionSpecialist(rag_service=self.rag_service)
        self.assembly_coordinator = AssemblyCoordinator()
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    async def _emit_progress(self, stage: str, data: Dict[str, Any]) -> None:
        """Emit progress update if callback is provided."""
        if self.progress_callback:
            await self.progress_callback(stage, data)
    
    @step
    async def extract_template(self, ctx: Context, ev: StartEvent) -> TemplateExtractedEvent:
        """Step 1: Extract RFP template structure and requirements."""
        await self._emit_progress("template_extraction_start", {"rfp_id": ev.rfp_id})
        
        # Get RFP content
        rfp = await db_ops.get_rfp(ev.rfp_id)
        if not rfp:
            raise ValueError(f"RFP {ev.rfp_id} not found")
        
        # Extract text from RFP file
        from ..services.document_processor import extract_text
        rfp_content, rfp_metadata = extract_text(rfp.file_path)
        
        # Run template extraction
        result = await self.template_extractor.execute({
            "rfp_content": rfp_content,
            "rfp_metadata": rfp_metadata
        })
        
        if not result.success:
            raise ValueError(f"Template extraction failed: {result.error}")
        
        await self._emit_progress("template_extraction_complete", {
            "sections_found": result.metadata.get("sections_count", 0)
        })
        
        return TemplateExtractedEvent(template_data=result.data)
    
    @step
    async def generate_questions(
        self, ctx: Context, ev: TemplateExtractedEvent
    ) -> QuestionsGeneratedEvent:
        """Step 2: Generate strategic questions based on template and knowledge base."""
        await self._emit_progress("question_generation_start", {})
        
        # Get knowledge base metadata
        kb_metadata = await self._get_knowledge_base_metadata()
        
        # Extract evaluation priorities
        evaluation_priorities = self.template_extractor.get_evaluation_priorities(ev.template_data)
        
        # Run question generation
        result = await self.question_extractor.execute({
            "template_structure": ev.template_data,
            "knowledge_base_metadata": kb_metadata,
            "evaluation_priorities": evaluation_priorities
        })
        
        if not result.success:
            raise ValueError(f"Question generation failed: {result.error}")
        
        await self._emit_progress("question_generation_complete", {
            "total_questions": result.metadata.get("total_questions", 0),
            "critical_questions": result.metadata.get("high_priority_questions", 0)
        })
        
        return QuestionsGeneratedEvent(
            questions_data=result.data,
            template_data=ev.template_data
        )
    
    @step
    async def generate_sections(
        self, ctx: Context, ev: QuestionsGeneratedEvent
    ) -> AllSectionsCompleteEvent:
        """Step 3: Generate all sections in parallel using specialist agents."""
        questions = self.question_extractor.get_prioritized_questions(ev.questions_data)
        
        await self._emit_progress("section_generation_start", {
            "total_sections": len(questions)
        })
        
        # Generate sections in parallel (with rate limiting)
        section_tasks = []
        for idx, question_data in enumerate(questions):
            task = self._generate_single_section(question_data, idx, len(questions))
            section_tasks.append(task)
        
        # Execute with concurrency control
        section_results = await self._execute_with_rate_limit(section_tasks, max_concurrent=3)
        
        # Filter successful results
        successful_sections = [
            result for result in section_results 
            if result and result.get("success", False)
        ]
        
        await self._emit_progress("section_generation_complete", {
            "successful_sections": len(successful_sections),
            "total_sections": len(questions)
        })
        
        return AllSectionsCompleteEvent(
            all_sections=successful_sections,
            template_data=ev.template_data
        )
    
    @step
    async def assemble_proposal(
        self, ctx: Context, ev: AllSectionsCompleteEvent
    ) -> StopEvent:
        """Step 4: Assemble final proposal from all sections."""
        await self._emit_progress("assembly_start", {})
        
        # Extract section contents for assembly
        section_contents = [section.get("data", {}) for section in ev.all_sections]
        
        # Get RFP title from context
        rfp_id = getattr(ctx, 'rfp_id', None)
        rfp_title = "Proposal"
        if rfp_id:
            rfp = await db_ops.get_rfp(rfp_id)
            if rfp:
                rfp_title = f"Proposal for {rfp.title}"
        
        # Run assembly
        result = await self.assembly_coordinator.execute({
            "template_requirements": ev.template_data,
            "section_contents": section_contents,
            "rfp_title": rfp_title,
            "timestamp": datetime.now().isoformat()
        })
        
        if not result.success:
            raise ValueError(f"Proposal assembly failed: {result.error}")
        
        await self._emit_progress("assembly_complete", {
            "word_count": result.metadata.get("word_count", 0)
        })
        
        return StopEvent(result=result.data)
    
    async def _generate_single_section(
        self, question_data: Dict[str, Any], index: int, total: int
    ) -> Dict[str, Any]:
        """Generate a single section using the specialist agent."""
        try:
            await self._emit_progress("section_progress", {
                "current": index + 1,
                "total": total,
                "section": question_data.get("section", "")
            })
            
            result = await self.section_specialist.execute({
                "section_name": question_data.get("section", ""),
                "question": question_data.get("question", ""),
                "sub_questions": question_data.get("sub_questions", [])
            })
            
            return {
                "success": result.success,
                "data": result.data,
                "error": result.error,
                "index": index
            }
            
        except Exception as e:
            self.logger.error(f"Section generation failed for {question_data.get('section', '')}: {e}")
            return {
                "success": False,
                "data": {},
                "error": str(e),
                "index": index
            }
    
    async def _execute_with_rate_limit(
        self, tasks: List[Awaitable], max_concurrent: int = 3
    ) -> List[Any]:
        """Execute tasks with concurrency control to avoid rate limits."""
        results = []
        
        for i in range(0, len(tasks), max_concurrent):
            batch = tasks[i:i + max_concurrent]
            batch_results = await asyncio.gather(*batch, return_exceptions=True)
            
            for result in batch_results:
                if isinstance(result, Exception):
                    self.logger.error(f"Task failed: {result}")
                    results.append({"success": False, "error": str(result)})
                else:
                    results.append(result)
            
            # Rate limiting delay between batches
            if i + max_concurrent < len(tasks):
                await asyncio.sleep(2)
        
        return results
    
    async def _get_knowledge_base_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata about available knowledge base documents."""
        docs = await db_ops.list_documents(document_type="Context", limit=100)
        
        metadata = []
        for doc in docs:
            doc_metadata = doc.metadata_json or {}
            metadata.append({
                "name": doc.name,
                "type": doc.document_type,
                "file_path": doc.file_path,
                "section_titles": doc_metadata.get("section_titles", []),
                "parser": doc_metadata.get("parser", "builtin"),
                "chunks_count": doc_metadata.get("chunks_count", 0)
            })
        
        return metadata


async def run_proposal_workflow(
    rfp_id: int, 
    progress_callback: Optional[ProgressCallback] = None
) -> Dict[str, Any]:
    """
    Run the complete multi-agent proposal generation workflow.
    
    Args:
        rfp_id: The RFP to generate a proposal for
        progress_callback: Optional callback for progress updates
        
    Returns:
        Dict containing the final proposal data
    """
    workflow = ProposalWorkflow(progress_callback=progress_callback)
    
    # Create start event with RFP ID
    start_event = StartEvent()
    start_event.rfp_id = rfp_id
    
    # Run workflow
    result = await workflow.run(start_event=start_event)
    
    return result
