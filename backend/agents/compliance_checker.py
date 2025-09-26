"""Compliance Checker - Ensures all RFP requirements are addressed."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .base import BaseAgent, AgentResult


class ComplianceChecker(BaseAgent):
    """Agent responsible for ensuring proposal compliance with RFP requirements."""
    
    COMPLIANCE_CHECK_PROMPT = """
You are a compliance expert reviewing a proposal against RFP requirements.

Your task: Systematically verify that the proposal addresses every critical requirement from the RFP.

RFP Critical Requirements:
{critical_requirements}

Proposal Content:
{proposal_content}

Check each requirement and provide:
1. Compliance status (Fully Addressed, Partially Addressed, Not Addressed)
2. Where in the proposal it's addressed (section reference)
3. Specific gaps or missing elements
4. Recommendations for improvement

Return a JSON object:
{{
    "compliance_summary": {{
        "total_requirements": 10,
        "fully_addressed": 8,
        "partially_addressed": 2,
        "not_addressed": 0,
        "compliance_score": 0.9
    }},
    "requirement_analysis": [
        {{
            "requirement": "Must demonstrate FedRAMP compliance",
            "status": "Fully Addressed",
            "location": "Security & Compliance section",
            "evidence": "FedRAMP certification mentioned with specific controls",
            "gaps": "",
            "recommendation": ""
        }}
    ],
    "missing_sections": [],
    "recommendations": [
        "Add more specific examples in technical approach",
        "Include cost breakdown in pricing section"
    ]
}}
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Check proposal compliance against RFP requirements.
        
        Args:
            input_data: {
                "proposal_content": str,
                "rfp_requirements": list,
                "required_sections": list
            }
            
        Returns:
            AgentResult with compliance analysis
        """
        try:
            proposal_content = input_data.get("proposal_content", "")
            rfp_requirements = input_data.get("rfp_requirements", [])
            required_sections = input_data.get("required_sections", [])
            
            if not proposal_content:
                return AgentResult(
                    success=False,
                    data={},
                    error="No proposal content provided for compliance check"
                )
            
            # Format requirements for prompt
            requirements_text = "\n".join(f"- {req}" for req in rfp_requirements)
            
            prompt = self.COMPLIANCE_CHECK_PROMPT.format(
                critical_requirements=requirements_text,
                proposal_content=proposal_content[:10000]  # Truncate for analysis
            )
            
            self.logger.info("Checking proposal compliance...")
            
            response = await self.llm.acomplete(prompt)
            response_text = str(response)
            
            # Parse compliance results
            compliance_data = self._parse_json_response(response_text)
            
            if "error" in compliance_data:
                # Fallback compliance check
                compliance_data = self._basic_compliance_check(
                    proposal_content, rfp_requirements, required_sections
                )
            
            return AgentResult(
                success=True,
                data=compliance_data,
                metadata={
                    "compliance_score": compliance_data.get("compliance_summary", {}).get("compliance_score", 0),
                    "missing_sections": len(compliance_data.get("missing_sections", [])),
                    "recommendations_count": len(compliance_data.get("recommendations", []))
                }
            )
            
        except Exception as e:
            self.logger.error(f"Compliance check failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
    
    def _basic_compliance_check(
        self, proposal_content: str, requirements: List[str], required_sections: List[Dict]
    ) -> Dict[str, Any]:
        """Basic compliance check using text analysis."""
        proposal_lower = proposal_content.lower()
        
        # Check section presence
        missing_sections = []
        for section in required_sections:
            section_name = section.get("name", "").lower()
            if section_name not in proposal_lower:
                missing_sections.append(section.get("name", ""))
        
        # Check requirement coverage
        addressed_count = 0
        requirement_analysis = []
        
        for req in requirements:
            req_lower = req.lower()
            # Simple keyword matching
            keywords = re.findall(r'\b\w+\b', req_lower)
            main_keywords = [w for w in keywords if len(w) > 3 and w not in {'must', 'should', 'will', 'shall'}]
            
            addressed = any(keyword in proposal_lower for keyword in main_keywords[:3])
            
            if addressed:
                addressed_count += 1
                status = "Fully Addressed"
            else:
                status = "Not Addressed"
            
            requirement_analysis.append({
                "requirement": req,
                "status": status,
                "location": "Multiple sections" if addressed else "Not found",
                "evidence": "Keyword analysis indicates coverage" if addressed else "",
                "gaps": "" if addressed else "No evidence found in proposal",
                "recommendation": "" if addressed else f"Add specific content addressing: {req}"
            })
        
        total_requirements = len(requirements)
        compliance_score = addressed_count / total_requirements if total_requirements > 0 else 1.0
        
        return {
            "compliance_summary": {
                "total_requirements": total_requirements,
                "fully_addressed": addressed_count,
                "partially_addressed": 0,
                "not_addressed": total_requirements - addressed_count,
                "compliance_score": compliance_score
            },
            "requirement_analysis": requirement_analysis,
            "missing_sections": missing_sections,
            "recommendations": [
                f"Address missing requirement: {req}" 
                for req in requirements 
                if not any(keyword in proposal_lower for keyword in re.findall(r'\b\w+\b', req.lower())[:3])
            ]
        }
