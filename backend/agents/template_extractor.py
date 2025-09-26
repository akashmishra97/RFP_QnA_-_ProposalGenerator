"""Template Extractor Agent - Analyzes RFP structure and requirements."""

from __future__ import annotations

import json
from typing import Any, Dict

from .base import BaseAgent, AgentResult, TemplateStructure
from .prompts import TEMPLATE_EXTRACTOR_PROMPT


class TemplateExtractor(BaseAgent):
    """Agent responsible for extracting RFP template requirements and structure."""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Extract template requirements from RFP document.
        
        Args:
            input_data: {"rfp_content": str, "rfp_metadata": dict}
            
        Returns:
            AgentResult with extracted template structure
        """
        try:
            rfp_content = input_data.get("rfp_content", "")
            if not rfp_content:
                return AgentResult(
                    success=False,
                    data={},
                    error="No RFP content provided"
                )
            
            # Truncate content if too long for token limits
            max_content_length = 20000
            if len(rfp_content) > max_content_length:
                rfp_content = rfp_content[:max_content_length] + "\n\n[Content truncated...]"
            
            prompt = TEMPLATE_EXTRACTOR_PROMPT.format(rfp_content=rfp_content)
            
            self.logger.info("Extracting RFP template structure...")
            response = await self.llm.acomplete(prompt)
            response_text = str(response)
            
            # Parse the structured response
            template_data = self._parse_json_response(response_text)
            
            if "error" in template_data:
                # Try a simpler fallback prompt
                fallback_prompt = f"""
                Extract key information from this RFP in simple JSON format:
                
                {rfp_content[:5000]}
                
                Return only this JSON structure:
                {{
                    "required_sections": [
                        {{"name": "Executive Summary", "description": "Overview section"}},
                        {{"name": "Technical Approach", "description": "Technical solution"}}
                    ],
                    "format_requirements": {{"total_page_limit": 50}},
                    "evaluation_criteria": [{{"criterion": "Technical Merit", "weight": 40}}]
                }}
                """
                
                fallback_response = await self.llm.acomplete(fallback_prompt)
                template_data = self._parse_json_response(str(fallback_response))
                
                if "error" in template_data:
                    # Ultimate fallback with hardcoded structure
                    template_data = {
                        "required_sections": [
                            {"name": "Executive Summary", "description": "Brief overview of the proposal", "page_limit": 2},
                            {"name": "Technical Approach", "description": "Detailed technical solution", "page_limit": 10},
                            {"name": "Management Approach", "description": "Project management methodology", "page_limit": 5},
                            {"name": "Past Performance", "description": "Relevant experience and case studies", "page_limit": 8}
                        ],
                        "format_requirements": {"total_page_limit": 50, "font_size": "12pt"},
                        "evaluation_criteria": [
                            {"criterion": "Technical Merit", "weight": 40},
                            {"criterion": "Management Approach", "weight": 30},
                            {"criterion": "Past Performance", "weight": 30}
                        ]
                    }
                    self.logger.warning("Using fallback template structure due to parsing failure")
            
            # Validate required fields
            required_fields = ["required_sections", "format_requirements", "evaluation_criteria"]
            if not self._validate_required_fields(template_data, required_fields):
                return AgentResult(
                    success=False,
                    data=template_data,
                    error="Missing required template fields"
                )
            
            # Enhance with defaults if missing
            template_data.setdefault("submission_requirements", {})
            template_data.setdefault("key_deliverables", [])
            
            # Validate structure
            try:
                template_structure = TemplateStructure(**template_data)
                validated_data = template_structure.model_dump()
            except Exception as e:
                self.logger.warning(f"Template validation failed: {e}")
                validated_data = template_data
            
            self.logger.info(f"Extracted {len(validated_data.get('required_sections', []))} required sections")
            
            return AgentResult(
                success=True,
                data=validated_data,
                metadata={
                    "sections_count": len(validated_data.get("required_sections", [])),
                    "evaluation_criteria_count": len(validated_data.get("evaluation_criteria", [])),
                    "has_format_requirements": bool(validated_data.get("format_requirements"))
                }
            )
            
        except Exception as e:
            self.logger.error(f"Template extraction failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
    
    def extract_section_requirements(self, template_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract just the section requirements for downstream agents."""
        return template_data.get("required_sections", [])
    
    def get_evaluation_priorities(self, template_data: Dict[str, Any]) -> Dict[str, float]:
        """Get evaluation criteria weights for question prioritization."""
        criteria = template_data.get("evaluation_criteria", [])
        return {
            criterion.get("criterion", ""): criterion.get("weight", 0) 
            for criterion in criteria
        }
