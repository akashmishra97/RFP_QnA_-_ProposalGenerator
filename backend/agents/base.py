"""Base classes for the multi-agent proposal generation system."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from llama_index.llms.gemini import Gemini
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AgentResult(BaseModel):
    """Base result class for all agents."""
    success: bool = Field(description="Whether the agent execution was successful")
    data: Dict[str, Any] = Field(description="The agent's output data")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class BaseAgent(ABC):
    """Base class for all proposal generation agents."""
    
    def __init__(self, llm: Optional[Gemini] = None):
        self.llm = llm or Gemini(
            model="models/gemini-2.5-flash",
            timeout=60,  # 60 second timeout
            max_tokens=4096
        )
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """Execute the agent's primary function."""
        pass
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response from LLM with error handling."""
        try:
            # Clean up common JSON formatting issues
            cleaned = response.strip()
            
            # Remove markdown code blocks
            if "```json" in cleaned:
                start = cleaned.find("```json") + 7
                end = cleaned.rfind("```")
                if end > start:
                    cleaned = cleaned[start:end]
            elif "```" in cleaned:
                start = cleaned.find("```") + 3
                end = cleaned.rfind("```")
                if end > start:
                    cleaned = cleaned[start:end]
            
            # Remove any leading/trailing text that's not JSON
            lines = cleaned.split('\n')
            start_idx = 0
            end_idx = len(lines)
            
            for i, line in enumerate(lines):
                if line.strip().startswith('{'):
                    start_idx = i
                    break
            
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].strip().endswith('}'):
                    end_idx = i + 1
                    break
            
            cleaned = '\n'.join(lines[start_idx:end_idx]).strip()
            
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            self.logger.warning(f"Failed to parse JSON response: {e}")
            self.logger.debug(f"Raw response: {response[:500]}...")
            
            # Try to extract JSON using regex as fallback
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            # Return a safe fallback
            return {"error": f"JSON parsing failed: {e}", "raw_response": response[:1000]}
    
    def _validate_required_fields(self, data: Dict[str, Any], required_fields: List[str]) -> bool:
        """Validate that required fields are present in the data."""
        missing = [field for field in required_fields if field not in data]
        if missing:
            self.logger.error(f"Missing required fields: {missing}")
            return False
        return True


class TemplateStructure(BaseModel):
    """Structure for RFP template requirements."""
    required_sections: List[Dict[str, Any]] = Field(description="Required proposal sections")
    format_requirements: Dict[str, Any] = Field(description="Formatting requirements")
    evaluation_criteria: List[Dict[str, Any]] = Field(description="Evaluation criteria and weights")
    submission_requirements: Dict[str, Any] = Field(description="Submission requirements")
    key_deliverables: List[str] = Field(description="Key deliverables mentioned in RFP")


class QuestionStructure(BaseModel):
    """Structure for extracted questions."""
    section_questions: List[Dict[str, Any]] = Field(description="Questions organized by section")


class SectionContent(BaseModel):
    """Structure for generated section content."""
    section_name: str = Field(description="Name of the section")
    content: str = Field(description="Generated content in markdown")
    sources_used: List[str] = Field(description="Sources referenced in generation")
    confidence: float = Field(description="Confidence score for the content quality")


class ProposalStructure(BaseModel):
    """Structure for the final assembled proposal."""
    title: str = Field(description="Proposal title")
    executive_summary: str = Field(description="Executive summary")
    sections: List[SectionContent] = Field(description="All proposal sections")
    table_of_contents: str = Field(description="Generated table of contents")
    metadata: Dict[str, Any] = Field(description="Proposal metadata")
