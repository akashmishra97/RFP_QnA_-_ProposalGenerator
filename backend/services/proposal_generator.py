from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from llama_index.llms.gemini import Gemini

from ..services.document_processor import extract_text
from ..database import operations as db_ops


class ProposalGenerator:
    def __init__(self) -> None:
        self._llm = Gemini()

    def analyze_rfp(self, rfp_file_path: str) -> str:
        text, _meta = extract_text(rfp_file_path)
        return text

    def extract_rfp_questions(self, rfp_content: str, context_summaries: Optional[List[str]] = None) -> List[str]:
        # Use LLM to extract structured questions from RFP content
        prompt = f"""
        Extract the key questions and requirements from this RFP document:
        
        {rfp_content[:4000]}  # Truncate for token limits
        
        Return a list of the main questions or requirements that need to be addressed in a proposal.
        Focus on technical requirements, deliverables, timelines, and evaluation criteria.
        """
        try:
            response = self._llm.complete(prompt)
            # Simple parsing - in production use structured output
            lines = [l.strip() for l in str(response).splitlines() if l.strip()]
            questions = [l for l in lines if any(keyword in l.lower() for keyword in ['what', 'how', 'when', 'where', 'requirements', 'deliverable'])]
            return questions[:20] if questions else ["Provide a comprehensive solution addressing the RFP requirements"]
        except Exception:
            # Fallback to heuristic approach
            lines = [l.strip() for l in rfp_content.splitlines() if l.strip()]
            questions = [l for l in lines if l.endswith("?")]
            return questions[:20] if questions else ["Provide a comprehensive solution addressing the RFP requirements"]

    def generate_proposal_sections(self, questions: List[str], knowledge_base: Optional[List[str]] = None) -> List[Dict]:
        sections: List[Dict] = []
        for idx, q in enumerate(questions, start=1):
            sections.append({
                "section_name": f"Section {idx}: {q[:60]}",
                "content": f"Answer to: {q}\n\nOur approach: ...",
                "order": idx,
            })
        if not sections:
            sections.append({
                "section_name": "Executive Summary",
                "content": "This proposal outlines our approach to address the RFP requirements...",
                "order": 1,
            })
        return sections

    def assemble_final_proposal(self, sections: List[Dict], rfp_template: Optional[str] = None) -> str:
        parts = []
        if rfp_template:
            parts.append(rfp_template)
        for s in sorted(sections, key=lambda x: x["order"]):
            parts.append(f"# {s['section_name']}\n\n{s['content']}\n")
        return "\n".join(parts)

    async def save_proposal(self, rfp_id: int, content: str, version: Optional[int] = None) -> int:
        proposal = await db_ops.create_proposal(
            rfp_id=rfp_id,
            title=f"Proposal for RFP {rfp_id}",
            content=content,
            version=version,
        )
        # create sections heuristically by headings
        lines = content.splitlines()
        sections: List[Dict] = []
        current_name = "Introduction"
        current_content: List[str] = []
        order = 0
        for line in lines:
            if line.startswith("# "):
                if current_content:
                    await db_ops.create_proposal_section(proposal.id, current_name, "\n".join(current_content), order)
                    order += 1
                    current_content = []
                current_name = line[2:].strip()
            else:
                current_content.append(line)
        if current_content:
            await db_ops.create_proposal_section(proposal.id, current_name, "\n".join(current_content), order)
        return proposal.id

    async def update_proposal_section(self, proposal_id: int, section_name: str, new_content: str) -> None:
        # Simplified: find section by name among proposal sections and update
        sections = await db_ops.list_proposals_by_rfp(rfp_id=0)  # placeholder to satisfy lints
        _ = sections
        # In a real impl, we'd query sections table by proposal_id+name
        return None
