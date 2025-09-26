"""Question Extractor Agent - Generates strategic questions from RFP template."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from .base import BaseAgent, AgentResult, QuestionStructure
from .prompts import QUESTION_EXTRACTOR_PROMPT


class QuestionExtractor(BaseAgent):
    """Agent responsible for generating strategic questions from RFP template."""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Generate strategic questions based on RFP template and knowledge base.
        
        Args:
            input_data: {
                "template_structure": dict,
                "knowledge_base_metadata": list,
                "evaluation_priorities": dict (optional)
            }
            
        Returns:
            AgentResult with structured questions
        """
        try:
            template_structure = input_data.get("template_structure", {})
            knowledge_base_metadata = input_data.get("knowledge_base_metadata", [])
            
            if not template_structure:
                return AgentResult(
                    success=False,
                    data={},
                    error="No template structure provided"
                )
            
            # Format knowledge base metadata for prompt
            kb_summary = self._format_knowledge_base_summary(knowledge_base_metadata)
            
            # Truncate template structure if too long
            template_str = json.dumps(template_structure, indent=2)
            if len(template_str) > 5000:
                # Simplify template for prompt
                simplified_template = {
                    "required_sections": template_structure.get("required_sections", [])[:10],
                    "evaluation_criteria": template_structure.get("evaluation_criteria", [])[:5]
                }
                template_str = json.dumps(simplified_template, indent=2)
            
            prompt = QUESTION_EXTRACTOR_PROMPT.format(
                template_structure=template_str,
                knowledge_base_metadata=kb_summary[:2000]  # Limit KB summary length
            )
            
            self.logger.info("Generating strategic questions...")
            try:
                response = await asyncio.wait_for(
                    self.llm.acomplete(prompt), 
                    timeout=45.0
                )
                response_text = str(response)
            except asyncio.TimeoutError:
                self.logger.warning("Question generation timed out, using fallback")
                # Simple fallback questions
                response_text = json.dumps({
                    "section_questions": [
                        {
                            "section": section.get("name", ""),
                            "priority": "high",
                            "questions": [
                                {
                                    "question": f"How do you address the {section.get('name', '')} requirements?",
                                    "sub_questions": ["What is your approach?", "What are the deliverables?"]
                                }
                            ]
                        }
                        for section in template_structure.get("required_sections", [])[:8]
                    ]
                })
            
            # Parse the structured response
            questions_data = self._parse_json_response(response_text)
            
            if "error" in questions_data:
                return AgentResult(
                    success=False,
                    data=questions_data,
                    error="Failed to parse questions structure"
                )
            
            # Validate required fields
            if not self._validate_required_fields(questions_data, ["section_questions"]):
                return AgentResult(
                    success=False,
                    data=questions_data,
                    error="Missing required question fields"
                )
            
            # Enhance questions with priorities based on evaluation criteria
            evaluation_priorities = input_data.get("evaluation_priorities", {})
            enhanced_questions = self._enhance_with_priorities(
                questions_data, evaluation_priorities
            )
            
            # Validate structure
            try:
                question_structure = QuestionStructure(**enhanced_questions)
                validated_data = question_structure.model_dump()
            except Exception as e:
                self.logger.warning(f"Question validation failed: {e}")
                validated_data = enhanced_questions
            
            total_questions = sum(
                len(section.get("questions", [])) 
                for section in validated_data.get("section_questions", [])
            )
            
            self.logger.info(f"Generated {total_questions} questions across sections")
            
            return AgentResult(
                success=True,
                data=validated_data,
                metadata={
                    "total_questions": total_questions,
                    "sections_count": len(validated_data.get("section_questions", [])),
                    "high_priority_questions": self._count_priority_questions(validated_data, "critical")
                }
            )
            
        except Exception as e:
            self.logger.error(f"Question extraction failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
    
    def _format_knowledge_base_summary(self, metadata_list: List[Dict[str, Any]]) -> str:
        """Format knowledge base metadata for the prompt."""
        if not metadata_list:
            return "No knowledge base files available."
        
        summary_lines = []
        for idx, meta in enumerate(metadata_list, 1):
            name = meta.get("name", f"Document {idx}")
            doc_type = meta.get("type", "Unknown")
            sections = meta.get("section_titles", [])
            
            summary_lines.append(f"{idx}. {name} ({doc_type})")
            if sections:
                summary_lines.append(f"   Sections: {', '.join(sections[:5])}")
                if len(sections) > 5:
                    summary_lines.append(f"   ... and {len(sections) - 5} more sections")
        
        return "\n".join(summary_lines)
    
    def _enhance_with_priorities(
        self, questions_data: Dict[str, Any], evaluation_priorities: Dict[str, float]
    ) -> Dict[str, Any]:
        """Enhance questions with priorities based on evaluation criteria."""
        section_questions = questions_data.get("section_questions", [])
        
        for section in section_questions:
            section_name = section.get("section", "")
            
            # Determine priority based on evaluation criteria
            priority = "medium"  # default
            for criterion, weight in evaluation_priorities.items():
                if criterion.lower() in section_name.lower():
                    if weight >= 40:
                        priority = "critical"
                    elif weight >= 25:
                        priority = "high"
                    elif weight >= 15:
                        priority = "medium"
                    else:
                        priority = "low"
                    break
            
            section["priority"] = priority
        
        return questions_data
    
    def _count_priority_questions(self, data: Dict[str, Any], priority: str) -> int:
        """Count questions with specific priority level."""
        count = 0
        for section in data.get("section_questions", []):
            if section.get("priority") == priority:
                count += len(section.get("questions", []))
        return count
    
    def get_prioritized_questions(self, questions_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get all questions sorted by priority for processing."""
        all_questions = []
        
        for section in questions_data.get("section_questions", []):
            section_name = section.get("section", "")
            priority = section.get("priority", "medium")
            
            for q_data in section.get("questions", []):
                all_questions.append({
                    "section": section_name,
                    "priority": priority,
                    "question": q_data.get("question", ""),
                    "sub_questions": q_data.get("sub_questions", []),
                    "full_data": q_data
                })
        
        # Sort by priority: critical > high > medium > low
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        all_questions.sort(key=lambda x: priority_order.get(x["priority"], 4))
        
        return all_questions
