"""RFP Structure Analyzer - Extracts proposal requirements and structure from RFP."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .base import BaseAgent, AgentResult


class ProposalSection(BaseModel):
    """Required proposal section extracted from RFP."""
    name: str = Field(description="Section name")
    description: str = Field(description="What this section should contain")
    page_limit: Optional[int] = Field(default=None, description="Page limit if specified")
    priority: str = Field(default="medium", description="Priority based on evaluation criteria")
    requirements: List[str] = Field(default_factory=list, description="Specific requirements for this section")


class EvaluationCriterion(BaseModel):
    """Evaluation criteria from RFP."""
    name: str = Field(description="Criterion name")
    weight: float = Field(description="Weight percentage")
    description: str = Field(description="What will be evaluated")


class RFPStructure(BaseModel):
    """Complete RFP structure analysis."""
    proposal_sections: List[ProposalSection] = Field(description="Required proposal sections")
    evaluation_criteria: List[EvaluationCriterion] = Field(description="How proposals will be evaluated")
    submission_requirements: Dict[str, Any] = Field(description="Submission format and process")
    key_requirements: List[str] = Field(description="Critical requirements that must be addressed")
    scope_of_work: Dict[str, Any] = Field(description="Detailed SOW breakdown")


class RFPAnalyzer(BaseAgent):
    """Agent responsible for analyzing RFP structure and extracting proposal requirements."""
    
    RFP_ANALYSIS_PROMPT = """
You are an expert RFP analyst. Your task is to systematically analyze this RFP document and extract the exact structure and requirements for the proposal response.

Focus on identifying:

1. REQUIRED PROPOSAL SECTIONS: What sections must the proposal contain? Look for:
   - Table of contents requirements
   - Specific section headings mentioned
   - Evaluation section breakdowns
   - Response format instructions

2. EVALUATION CRITERIA: How will proposals be scored? Look for:
   - Scoring criteria and weights (e.g., "Technical Merit: 40%")
   - Evaluation factors
   - What evaluators will assess in each section

3. SUBMISSION REQUIREMENTS: Format and process requirements:
   - Page limits (total and per section)
   - Font size, margins, format requirements
   - Submission deadline and method
   - Required attachments or forms

4. SCOPE OF WORK: What exactly is being requested:
   - Deliverables and services required
   - Technical specifications
   - Performance requirements
   - Timeline expectations

5. CRITICAL REQUIREMENTS: Must-have requirements that proposals must address:
   - Mandatory qualifications
   - Compliance requirements
   - Technical minimums
   - Security/regulatory requirements

RFP Document:
{rfp_content}

Return a JSON object with this exact structure:
{{
    "proposal_sections": [
        {{
            "name": "Executive Summary",
            "description": "Overview of solution and value proposition",
            "page_limit": 2,
            "priority": "high",
            "requirements": ["Summarize key benefits", "Address evaluation criteria"]
        }}
    ],
    "evaluation_criteria": [
        {{
            "name": "Technical Merit",
            "weight": 40.0,
            "description": "Technical approach and solution quality"
        }}
    ],
    "submission_requirements": {{
        "page_limit": 50,
        "format": "PDF",
        "deadline": "2024-XX-XX",
        "submission_method": "Electronic"
    }},
    "key_requirements": [
        "Must demonstrate FedRAMP compliance",
        "Minimum 99.9% uptime SLA required"
    ],
    "scope_of_work": {{
        "deliverables": ["Cloud platform", "Support services"],
        "timeline": "12 months",
        "technical_specs": ["IaaS", "PaaS", "Security"]
    }}
}}
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Analyze RFP structure and extract proposal requirements.
        
        Args:
            input_data: {"rfp_content": str, "rfp_metadata": dict}
            
        Returns:
            AgentResult with complete RFP structure analysis
        """
        try:
            rfp_content = input_data.get("rfp_content", "")
            if not rfp_content:
                return AgentResult(
                    success=False,
                    data={},
                    error="No RFP content provided"
                )
            
            # Truncate content for token limits
            max_content_length = 25000
            if len(rfp_content) > max_content_length:
                rfp_content = rfp_content[:max_content_length] + "\n\n[Content truncated for analysis...]"
            
            self.logger.info("Analyzing RFP structure and requirements...")
            
            try:
                response = await asyncio.wait_for(
                    self.llm.acomplete(
                        self.RFP_ANALYSIS_PROMPT.format(rfp_content=rfp_content)
                    ),
                    timeout=30.0  # Shorter timeout for first step
                )
                response_text = str(response)
            except asyncio.TimeoutError:
                self.logger.warning("RFP analysis timed out, using intelligent fallback")
                # Create intelligent fallback based on content analysis
                rfp_data = self._create_intelligent_fallback(rfp_content)
                
                return AgentResult(
                    success=True,
                    data=rfp_data,
                    metadata={
                        "sections_count": len(rfp_data.get("proposal_sections", [])),
                        "evaluation_criteria_count": len(rfp_data.get("evaluation_criteria", [])),
                        "critical_requirements": len(rfp_data.get("key_requirements", [])),
                        "fallback_used": True
                    }
                )
            
            # Parse the structured response
            rfp_data = self._parse_json_response(response_text)
            
            if "error" in rfp_data:
                # Use fallback structure analysis
                rfp_data = self._create_fallback_structure(rfp_content)
            
            # Validate and enhance structure
            try:
                rfp_structure = RFPStructure(**rfp_data)
                validated_data = rfp_structure.model_dump()
            except Exception as e:
                self.logger.warning(f"RFP structure validation failed: {e}")
                validated_data = self._create_fallback_structure(rfp_content)
            
            # Calculate priorities based on evaluation criteria
            validated_data = self._calculate_section_priorities(validated_data)
            
            self.logger.info(f"Analyzed RFP with {len(validated_data.get('proposal_sections', []))} required sections")
            
            return AgentResult(
                success=True,
                data=validated_data,
                metadata={
                    "sections_count": len(validated_data.get("proposal_sections", [])),
                    "evaluation_criteria_count": len(validated_data.get("evaluation_criteria", [])),
                    "critical_requirements": len(validated_data.get("key_requirements", []))
                }
            )
            
        except Exception as e:
            self.logger.error(f"RFP analysis failed: {e}")
            return AgentResult(
                success=False,
                data=self._create_fallback_structure(""),
                error=str(e)
            )
    
    def _create_intelligent_fallback(self, rfp_content: str) -> Dict[str, Any]:
        """Create intelligent fallback structure based on content analysis."""
        # Analyze content to extract sections and requirements
        content_lower = rfp_content.lower()
        
        # Detect proposal sections from RFP content
        sections = []
        
        # Common section patterns with intelligence
        section_detection = [
            # Pattern, Name, Description, Priority
            (["executive summary", "exec summary"], "Executive Summary", "Strategic overview and value proposition", "critical"),
            (["technical approach", "technical solution", "technical requirements", "technical specs"], "Technical Approach", "Detailed technical solution and implementation", "critical"),
            (["management approach", "project management", "management plan"], "Management Approach", "Project management methodology and delivery approach", "high"),
            (["past performance", "experience", "relevant experience", "qualifications"], "Past Performance", "Relevant experience and case studies", "high"),
            (["cost proposal", "pricing", "budget", "financial"], "Cost Proposal", "Pricing structure and cost analysis", "medium"),
            (["security", "cybersecurity", "compliance", "security plan"], "Security & Compliance", "Security measures and regulatory compliance", "high"),
            (["implementation plan", "timeline", "schedule", "milestones"], "Implementation Timeline", "Project schedule and delivery milestones", "medium"),
            (["quality assurance", "quality control", "qa"], "Quality Assurance", "Quality management and control processes", "medium")
        ]
        
        for patterns, name, description, priority in section_detection:
            if any(pattern in content_lower for pattern in patterns):
                # Extract specific requirements for this section
                requirements = self._extract_section_requirements(rfp_content, patterns)
                
                sections.append({
                    "name": name,
                    "description": description,
                    "page_limit": None,
                    "priority": priority,
                    "requirements": requirements
                })
        
        # Ensure minimum essential sections
        essential_sections = ["Executive Summary", "Technical Approach", "Past Performance"]
        existing_names = [s["name"] for s in sections]
        
        for essential in essential_sections:
            if essential not in existing_names:
                sections.append({
                    "name": essential,
                    "description": f"Comprehensive {essential.lower()} addressing RFP requirements",
                    "priority": "critical" if essential == "Executive Summary" else "high",
                    "requirements": [f"Address all {essential.lower()} requirements specified in RFP"]
                })
        
        # Extract evaluation criteria from content
        evaluation_criteria = self._extract_evaluation_criteria(rfp_content)
        
        # Extract key requirements
        key_requirements = self._extract_key_requirements(rfp_content)
        
        return {
            "proposal_sections": sections,
            "evaluation_criteria": evaluation_criteria,
            "submission_requirements": {
                "page_limit": self._extract_page_limit(rfp_content),
                "format": "PDF",
                "submission_method": "Electronic"
            },
            "key_requirements": key_requirements,
            "scope_of_work": {
                "deliverables": self._extract_deliverables(rfp_content),
                "timeline": "As specified in RFP"
            }
        }
    
    def _extract_section_requirements(self, content: str, patterns: List[str]) -> List[str]:
        """Extract specific requirements for a section based on patterns."""
        requirements = []
        lines = content.split('\n')
        
        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(pattern in line_lower for pattern in patterns):
                # Look at surrounding lines for requirements
                context_start = max(0, i - 2)
                context_end = min(len(lines), i + 3)
                context_lines = lines[context_start:context_end]
                
                for context_line in context_lines:
                    if any(req_word in context_line.lower() for req_word in ['must', 'shall', 'required', 'should']):
                        clean_req = context_line.strip()
                        if len(clean_req) > 10 and len(clean_req) < 200:
                            requirements.append(clean_req)
        
        return requirements[:5]  # Limit to most relevant
    
    def _extract_evaluation_criteria(self, content: str) -> List[Dict[str, Any]]:
        """Extract evaluation criteria from RFP content."""
        criteria = []
        
        # Look for percentage patterns
        import re
        percentage_patterns = re.findall(r'(\w+[^:\n]*?)[\s:]+(\d+)%', content, re.IGNORECASE)
        
        for criterion_text, weight_str in percentage_patterns:
            try:
                weight = float(weight_str)
                if weight > 0 and weight <= 100:
                    criteria.append({
                        "name": criterion_text.strip()[:50],
                        "weight": weight,
                        "description": f"Evaluation factor worth {weight}%"
                    })
            except ValueError:
                continue
        
        # Default criteria if none found
        if not criteria:
            criteria = [
                {"name": "Technical Merit", "weight": 40.0, "description": "Technical approach and solution quality"},
                {"name": "Past Performance", "weight": 30.0, "description": "Relevant experience and track record"},
                {"name": "Cost", "weight": 30.0, "description": "Cost effectiveness and value proposition"}
            ]
        
        return criteria[:6]  # Limit to reasonable number
    
    def _extract_key_requirements(self, content: str) -> List[str]:
        """Extract critical requirements from RFP content."""
        requirements = []
        lines = content.split('\n')
        
        requirement_keywords = ['must', 'shall', 'required', 'mandatory', 'minimum']
        
        for line in lines:
            line_stripped = line.strip()
            if (any(keyword in line.lower() for keyword in requirement_keywords) and 
                len(line_stripped) > 20 and len(line_stripped) < 300):
                requirements.append(line_stripped)
        
        return requirements[:10]  # Top 10 most critical
    
    def _extract_page_limit(self, content: str) -> int:
        """Extract page limit from RFP content."""
        import re
        page_patterns = re.findall(r'(\d+)\s*page[s]?\s*(?:limit|maximum|max)', content, re.IGNORECASE)
        
        if page_patterns:
            try:
                return int(page_patterns[0])
            except ValueError:
                pass
        
        return 50  # Default reasonable limit
    
    def _extract_deliverables(self, content: str) -> List[str]:
        """Extract key deliverables from RFP content."""
        deliverables = []
        
        # Look for deliverable patterns
        lines = content.split('\n')
        for line in lines:
            if any(word in line.lower() for word in ['deliverable', 'provide', 'deliver', 'implement']):
                if len(line.strip()) > 10 and len(line.strip()) < 200:
                    deliverables.append(line.strip())
        
        return deliverables[:8]  # Reasonable number
    
    def _create_fallback_structure(self, rfp_content: str) -> Dict[str, Any]:
        """Create reasonable fallback structure when analysis fails."""
        # Try to detect sections from content
        sections = []
        
        # Look for common proposal sections mentioned in RFP
        section_patterns = [
            (r"executive summary", "Executive Summary", "Strategic overview and value proposition"),
            (r"technical (approach|solution|requirements)", "Technical Approach", "Detailed technical solution and methodology"),
            (r"management (approach|plan)", "Management Approach", "Project management and delivery methodology"),
            (r"past performance|experience|references", "Past Performance", "Relevant experience and case studies"),
            (r"cost|pricing|budget", "Cost Proposal", "Pricing structure and value justification"),
            (r"security|compliance", "Security & Compliance", "Security measures and regulatory compliance"),
            (r"timeline|schedule", "Project Timeline", "Delivery schedule and milestones")
        ]
        
        for pattern, name, description in section_patterns:
            if re.search(pattern, rfp_content, re.IGNORECASE):
                sections.append({
                    "name": name,
                    "description": description,
                    "page_limit": None,
                    "priority": "high" if "technical" in name.lower() or "executive" in name.lower() else "medium",
                    "requirements": [f"Address {name.lower()} requirements as specified in RFP"]
                })
        
        # Ensure minimum sections
        if not sections:
            sections = [
                {
                    "name": "Executive Summary",
                    "description": "Strategic overview and value proposition",
                    "priority": "critical",
                    "requirements": ["Summarize solution benefits", "Address key evaluation criteria"]
                },
                {
                    "name": "Technical Approach", 
                    "description": "Detailed technical solution",
                    "priority": "critical",
                    "requirements": ["Address technical requirements", "Demonstrate capabilities"]
                },
                {
                    "name": "Experience & Qualifications",
                    "description": "Past performance and relevant experience", 
                    "priority": "high",
                    "requirements": ["Provide relevant case studies", "Demonstrate track record"]
                }
            ]
        
        return {
            "proposal_sections": sections,
            "evaluation_criteria": [
                {"name": "Technical Merit", "weight": 40.0, "description": "Technical approach quality"},
                {"name": "Experience", "weight": 30.0, "description": "Past performance and qualifications"},
                {"name": "Cost", "weight": 30.0, "description": "Cost effectiveness and value"}
            ],
            "submission_requirements": {
                "page_limit": 50,
                "format": "PDF",
                "submission_method": "Electronic"
            },
            "key_requirements": ["Meet all technical specifications", "Demonstrate relevant experience"],
            "scope_of_work": {
                "deliverables": ["Solution implementation", "Support services"],
                "timeline": "As specified in RFP"
            }
        }
    
    def _calculate_section_priorities(self, rfp_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate section priorities based on evaluation criteria weights."""
        evaluation_criteria = rfp_data.get("evaluation_criteria", [])
        proposal_sections = rfp_data.get("proposal_sections", [])
        
        # Create priority mapping from evaluation criteria
        priority_map = {}
        for criterion in evaluation_criteria:
            weight = criterion.get("weight", 0)
            name = criterion.get("name", "").lower()
            
            if weight >= 35:
                priority = "critical"
            elif weight >= 25:
                priority = "high"
            elif weight >= 15:
                priority = "medium"
            else:
                priority = "low"
            
            priority_map[name] = priority
        
        # Update section priorities based on evaluation criteria
        for section in proposal_sections:
            section_name = section.get("name", "").lower()
            
            # Map section names to evaluation criteria
            if any(keyword in section_name for keyword in ["executive", "summary"]):
                section["priority"] = "critical"  # Always critical
            elif any(keyword in section_name for keyword in ["technical", "solution", "approach"]):
                section["priority"] = priority_map.get("technical merit", "high")
            elif any(keyword in section_name for keyword in ["experience", "performance", "past"]):
                section["priority"] = priority_map.get("experience", "medium")
            elif any(keyword in section_name for keyword in ["cost", "pricing", "budget"]):
                section["priority"] = priority_map.get("cost", "medium")
            elif any(keyword in section_name for keyword in ["management", "project"]):
                section["priority"] = priority_map.get("management", "medium")
        
        rfp_data["proposal_sections"] = proposal_sections
        return rfp_data
