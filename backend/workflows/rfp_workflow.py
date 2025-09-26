from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..database import operations as db_ops
from ..services.document_processor import extract_text
from ..services.proposal_generator import ProposalGenerator
from ..services.rag_service import RAGService

ProgressCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]


class RFPWorkflow:
    def __init__(self, progress_cb: Optional[ProgressCallback] = None) -> None:
        self.progress_cb = progress_cb
        self.rag = RAGService()
        self.generator = ProposalGenerator()

    async def _emit(self, stage: str, data: Dict[str, Any]) -> None:
        if self.progress_cb:
            await self.progress_cb(stage, data)

    async def run(self, rfp_id: int) -> int:
        rfp = await db_ops.get_rfp(rfp_id)
        if not rfp:
            raise ValueError("RFP not found")

        await self._emit("analyze_rfp", {"rfp_id": rfp_id})
        content = self.generator.analyze_rfp(rfp.file_path)

        await self._emit("extract_questions", {"rfp_id": rfp_id})
        questions = self.generator.extract_rfp_questions(content)
        await db_ops.update_rfp(rfp_id, extracted_questions={"questions": questions})

        await self._emit("generate_sections", {"count": len(questions)})
        sections = self.generator.generate_proposal_sections(questions)

        await self._emit("assemble_proposal", {})
        final_content = self.generator.assemble_final_proposal(sections)

        await self._emit("save_proposal", {})
        proposal_id = await self.generator.save_proposal(rfp_id, final_content)

        await self._emit("complete", {"proposal_id": proposal_id})
        return proposal_id
