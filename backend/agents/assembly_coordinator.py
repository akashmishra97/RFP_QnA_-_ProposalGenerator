"""Assembly Coordinator Agent - Assembles final proposal from sections."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .base import BaseAgent, AgentResult, ProposalStructure
from .prompts import ASSEMBLY_COORDINATOR_PROMPT


class AssemblyCoordinator(BaseAgent):
    """Agent responsible for assembling final proposal from generated sections."""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Assemble final proposal from section contents.
        
        Args:
            input_data: {
                "template_requirements": dict,
                "section_contents": list,
                "rfp_title": str,
                "additional_context": dict (optional)
            }
            
        Returns:
            AgentResult with assembled proposal
        """
        try:
            template_requirements = input_data.get("template_requirements", {})
            section_contents = input_data.get("section_contents", [])
            rfp_title = input_data.get("rfp_title", "Proposal")
            
            if not section_contents:
                return AgentResult(
                    success=False,
                    data={},
                    error="No section contents provided"
                )
            
            self.logger.info(f"Assembling proposal with {len(section_contents)} sections")
            
            # Generate executive summary
            executive_summary = await self._generate_executive_summary(
                section_contents, template_requirements
            )
            
            # Create table of contents
            table_of_contents = self._generate_table_of_contents(section_contents)
            
            # Assemble final proposal
            final_proposal = await self._assemble_final_proposal(
                template_requirements, section_contents, executive_summary
            )
            
            # Create proposal structure
            proposal_structure = ProposalStructure(
                title=rfp_title,
                executive_summary=executive_summary,
                sections=[
                    SectionContent(**section) if isinstance(section, dict) else section 
                    for section in section_contents
                ],
                table_of_contents=table_of_contents,
                metadata={
                    "total_sections": len(section_contents),
                    "word_count": len(final_proposal.split()),
                    "generation_timestamp": input_data.get("timestamp"),
                    "template_compliance": self._check_template_compliance(
                        final_proposal, template_requirements
                    )
                }
            )
            
            return AgentResult(
                success=True,
                data={
                    "proposal_structure": proposal_structure.model_dump(),
                    "final_content": final_proposal
                },
                metadata={
                    "word_count": len(final_proposal.split()),
                    "sections_count": len(section_contents),
                    "has_executive_summary": bool(executive_summary),
                    "has_toc": bool(table_of_contents)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Proposal assembly failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
    
    async def _generate_executive_summary(
        self, section_contents: List[Dict[str, Any]], template_requirements: Dict[str, Any]
    ) -> str:
        """Generate executive summary from section contents."""
        # Extract key points from each section
        key_points = []
        for section in section_contents:
            content = section.get("content", "")
            section_name = section.get("section_name", "")
            
            # Extract first paragraph or key sentences
            first_para = content.split('\n\n')[0] if content else ""
            if first_para and len(first_para) > 50:
                key_points.append(f"**{section_name}**: {first_para[:200]}...")
        
        summary_prompt = f"""
        Generate a compelling executive summary for this proposal based on the key points below.
        
        Requirements:
        - 1-2 paragraphs maximum
        - Highlight unique value proposition
        - Mention key capabilities and benefits
        - Professional, confident tone
        
        Key Points from Sections:
        {chr(10).join(key_points)}
        
        Executive Summary:
        """
        
        response = await self.llm.acomplete(summary_prompt)
        return str(response).strip()
    
    def _generate_table_of_contents(self, section_contents: List[Dict[str, Any]]) -> str:
        """Generate table of contents from section contents."""
        toc_lines = ["# Table of Contents\n"]
        
        for idx, section in enumerate(section_contents, 1):
            section_name = section.get("section_name", f"Section {idx}")
            toc_lines.append(f"{idx}. {section_name}")
        
        return "\n".join(toc_lines)
    
    async def _assemble_final_proposal(
        self, template_requirements: Dict[str, Any], section_contents: List[Dict[str, Any]], 
        executive_summary: str
    ) -> str:
        """Assemble the final proposal content."""
        # Format all section contents for the assembly prompt
        section_text = []
        for section in section_contents:
            name = section.get("section_name", "")
            content = section.get("content", "")
            section_text.append(f"## {name}\n\n{content}")
        
        sections_combined = "\n\n".join(section_text)
        
        prompt = ASSEMBLY_COORDINATOR_PROMPT.format(
            template_requirements=json.dumps(template_requirements, indent=2),
            section_contents=sections_combined
        )
        
        response = await self.llm.acomplete(prompt)
        assembled_content = str(response).strip()
        
        # Ensure executive summary is included
        if executive_summary and "executive summary" not in assembled_content.lower():
            assembled_content = f"# Executive Summary\n\n{executive_summary}\n\n{assembled_content}"
        
        return assembled_content
    
    def _check_template_compliance(
        self, proposal_content: str, template_requirements: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check proposal compliance with template requirements."""
        compliance = {
            "has_required_sections": True,
            "format_compliance": True,
            "missing_sections": [],
            "warnings": []
        }
        
        # Check required sections
        required_sections = template_requirements.get("required_sections", [])
        for section in required_sections:
            section_name = section.get("name", "")
            if section_name.lower() not in proposal_content.lower():
                compliance["missing_sections"].append(section_name)
                compliance["has_required_sections"] = False
        
        # Check page limits (rough estimate)
        format_reqs = template_requirements.get("format_requirements", {})
        page_limit = format_reqs.get("total_page_limit", 0)
        if page_limit > 0:
            estimated_pages = len(proposal_content.split()) / 250  # ~250 words per page
            if estimated_pages > page_limit:
                compliance["warnings"].append(f"Content may exceed {page_limit} page limit")
        
        return compliance
