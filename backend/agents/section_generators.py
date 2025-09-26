"""Specialized section generator agents for different proposal sections."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from llama_index.core.agent import FunctionAgent
from llama_index.core.tools import FunctionTool

from .base import BaseAgent, AgentResult


class ExecutiveSummaryAgent(BaseAgent):
    """Specialized agent for generating executive summaries."""
    
    EXECUTIVE_SUMMARY_PROMPT = """
You are an executive proposal writer creating a compelling executive summary.

Your task: Create a powerful 1-2 page executive summary that positions our organization as the ideal choice for this RFP.

Requirements for this section:
{section_requirements}

Use the retrieval tools to gather information about:
- Our organization's key differentiators and competitive advantages
- Relevant past performance and success stories
- Specific capabilities that align with this RFP
- Our unique value proposition

Structure your executive summary as:
1. **Understanding of Requirements** - Demonstrate deep comprehension of client needs
2. **Our Solution Overview** - High-level approach and key benefits
3. **Why Choose Us** - Competitive differentiators and unique value
4. **Expected Outcomes** - Clear value and ROI for the client

Make it compelling, confident, and evidence-based using specific examples from the knowledge base.
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        try:
            section_requirements = input_data.get("requirements", [])
            tools = input_data.get("tools", [])
            
            agent = FunctionAgent(
                tools=tools,
                llm=self.llm,
                system_prompt=self.EXECUTIVE_SUMMARY_PROMPT.format(
                    section_requirements="\n".join(f"- {req}" for req in section_requirements)
                ),
                verbose=True
            )
            
            await asyncio.sleep(2)  # Rate limiting
            
            response = await asyncio.wait_for(
                agent.run("Create an executive summary that positions our organization as the ideal choice for this RFP"),
                timeout=120.0
            )
            
            content = str(response)
            
            return AgentResult(
                success=True,
                data={"content": content, "section_name": "Executive Summary"},
                metadata={"content_length": len(content)}
            )
            
        except Exception as e:
            self.logger.error(f"Executive summary generation failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )


class TechnicalApproachAgent(BaseAgent):
    """Specialized agent for technical approach sections."""
    
    TECHNICAL_APPROACH_PROMPT = """
You are a technical proposal writer specializing in solution architecture and implementation.

Your task: Create a detailed technical approach section that demonstrates our technical capabilities and methodology.

Requirements for this section:
{section_requirements}

Specific question to address:
{question}

Use the retrieval tools to gather information about:
- Our technical platforms, tools, and technologies
- Architecture and implementation methodologies
- Technical certifications and compliance capabilities
- Specific technical solutions and case studies

Structure your technical approach as:
1. **Solution Architecture** - High-level technical design
2. **Implementation Methodology** - Step-by-step approach
3. **Technologies and Platforms** - Specific tools and platforms we'll use
4. **Technical Differentiators** - What makes our approach superior
5. **Risk Mitigation** - How we address technical risks
6. **Compliance and Standards** - How we meet technical requirements

Be specific, use technical details, and reference actual capabilities from the knowledge base.
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        try:
            question = input_data.get("question", "")
            section_requirements = input_data.get("requirements", [])
            tools = input_data.get("tools", [])
            
            agent = FunctionAgent(
                tools=tools,
                llm=self.llm,
                system_prompt=self.TECHNICAL_APPROACH_PROMPT.format(
                    section_requirements="\n".join(f"- {req}" for req in section_requirements),
                    question=question
                ),
                verbose=True
            )
            
            await asyncio.sleep(3)  # Rate limiting
            
            response = await asyncio.wait_for(
                agent.run(question),
                timeout=150.0
            )
            
            content = str(response)
            
            return AgentResult(
                success=True,
                data={"content": content, "section_name": "Technical Approach"},
                metadata={"content_length": len(content)}
            )
            
        except Exception as e:
            self.logger.error(f"Technical approach generation failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )


class ExperienceAgent(BaseAgent):
    """Specialized agent for past performance and experience sections."""
    
    EXPERIENCE_PROMPT = """
You are an experience and qualifications proposal writer.

Your task: Create a compelling past performance section that demonstrates our track record and qualifications.

Requirements for this section:
{section_requirements}

Specific question to address:
{question}

Use the retrieval tools to gather information about:
- Relevant project experience and case studies
- Client references and testimonials
- Certifications and qualifications
- Awards and recognition
- Team expertise and credentials

Structure your experience section as:
1. **Relevant Experience Overview** - Summary of applicable experience
2. **Key Project Case Studies** - 2-3 detailed examples with results
3. **Certifications and Qualifications** - Relevant credentials
4. **Team Expertise** - Key personnel qualifications
5. **Client References** - Satisfied clients and outcomes
6. **Differentiating Experience** - Unique experience that sets us apart

Focus on quantifiable results, specific outcomes, and direct relevance to this RFP.
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        try:
            question = input_data.get("question", "")
            section_requirements = input_data.get("requirements", [])
            tools = input_data.get("tools", [])
            
            agent = FunctionAgent(
                tools=tools,
                llm=self.llm,
                system_prompt=self.EXPERIENCE_PROMPT.format(
                    section_requirements="\n".join(f"- {req}" for req in section_requirements),
                    question=question
                ),
                verbose=True
            )
            
            await asyncio.sleep(3)  # Rate limiting
            
            response = await asyncio.wait_for(
                agent.run(question),
                timeout=150.0
            )
            
            content = str(response)
            
            return AgentResult(
                success=True,
                data={"content": content, "section_name": "Past Performance"},
                metadata={"content_length": len(content)}
            )
            
        except Exception as e:
            self.logger.error(f"Experience section generation failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )


class ManagementApproachAgent(BaseAgent):
    """Specialized agent for management approach sections."""
    
    MANAGEMENT_PROMPT = """
You are a project management proposal writer.

Your task: Create a comprehensive management approach section that demonstrates our project delivery capabilities.

Requirements for this section:
{section_requirements}

Specific question to address:
{question}

Use the retrieval tools to gather information about:
- Project management methodologies we use
- Quality assurance processes
- Communication and reporting approaches
- Risk management strategies
- Resource management and team structure

Structure your management approach as:
1. **Project Management Methodology** - Our proven approach
2. **Quality Assurance** - How we ensure quality delivery
3. **Communication Plan** - Stakeholder engagement and reporting
4. **Risk Management** - Identification and mitigation strategies
5. **Resource Management** - Team structure and resource allocation
6. **Success Metrics** - How we measure and ensure success

Be specific about methodologies, tools, and processes we actually use.
"""
    
    async def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        try:
            question = input_data.get("question", "")
            section_requirements = input_data.get("requirements", [])
            tools = input_data.get("tools", [])
            
            agent = FunctionAgent(
                tools=tools,
                llm=self.llm,
                system_prompt=self.MANAGEMENT_PROMPT.format(
                    section_requirements="\n".join(f"- {req}" for req in section_requirements),
                    question=question
                ),
                verbose=True
            )
            
            await asyncio.sleep(3)  # Rate limiting
            
            response = await asyncio.wait_for(
                agent.run(question),
                timeout=150.0
            )
            
            content = str(response)
            
            return AgentResult(
                success=True,
                data={"content": content, "section_name": "Management Approach"},
                metadata={"content_length": len(content)}
            )
            
        except Exception as e:
            self.logger.error(f"Management approach generation failed: {e}")
            return AgentResult(
                success=False,
                data={},
                error=str(e)
            )
