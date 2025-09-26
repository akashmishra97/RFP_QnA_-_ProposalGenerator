import asyncio
import sys
import streamlit as st
from pathlib import Path

# Add project root to Python path for deployment
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.database import operations as db_ops
from backend.agents.professional_workflow import run_professional_proposal_workflow

st.set_page_config(page_title="Proposal Generator", page_icon="🧩")

st.title("Proposal Generator")

rfps = asyncio.run(db_ops.list_rfps())
rfp_options = {f"{r.title} (#{r.id})": r.id for r in rfps}
selected = st.selectbox("Select RFP", list(rfp_options.keys())) if rfp_options else None

progress_area = st.empty()
status_area = st.empty()
progress_bar = st.progress(0)

async def progress_cb(stage: str, data):
    """Enhanced progress callback with detailed status updates."""
    stage_info = {
        "template_extraction_start": {"msg": "🔍 Analyzing RFP structure...", "progress": 0.1},
        "template_extraction_complete": {"msg": f"✅ Found {data.get('sections_found', 0)} required sections", "progress": 0.2},
        "question_generation_start": {"msg": "💭 Generating strategic questions...", "progress": 0.3},
        "question_generation_complete": {"msg": f"✅ Generated {data.get('total_questions', 0)} questions ({data.get('critical_questions', 0)} critical)", "progress": 0.4},
        "section_generation_start": {"msg": f"⚡ Generating {data.get('total_sections', 0)} sections in parallel...", "progress": 0.5},
        "section_progress": {"msg": f"📝 Section {data.get('current', 0)}/{data.get('total', 0)}: {data.get('section', '')}", "progress": 0.5 + (data.get('current', 0) / data.get('total', 1)) * 0.3},
        "section_generation_complete": {"msg": f"✅ Generated {data.get('successful_sections', 0)}/{data.get('total_sections', 0)} sections", "progress": 0.8},
        "assembly_start": {"msg": "🔧 Assembling final proposal...", "progress": 0.9},
        "assembly_complete": {"msg": f"🎉 Proposal complete ({data.get('word_count', 0)} words)", "progress": 1.0}
    }
    
    info = stage_info.get(stage, {"msg": f"{stage}: {data}", "progress": 0.5})
    progress_area.info(info["msg"])
    progress_bar.progress(info["progress"])

if selected:
    rfp_id = rfp_options[selected]
    if st.button("Generate Proposal", type="primary"):
        async def generate_proposal_async():
            try:
                progress_area.info("🚀 Starting multi-agent proposal generation...")
                progress_bar.progress(0.05)
                
                proposal_data = await run_professional_proposal_workflow(rfp_id, progress_cb)
                
                # Save proposal to database
                final_content = proposal_data.get("final_content", "")
                if final_content:
                    async def save_proposal():
                        proposal_id = await db_ops.create_proposal(
                            rfp_id=rfp_id,
                            title=f"Multi-Agent Proposal for RFP {rfp_id}",
                            content=final_content,
                            status="Draft"
                        )
                        
                        # Create sections from proposal structure
                        proposal_structure = proposal_data.get("proposal_structure", {})
                        sections = proposal_structure.get("sections", [])
                        for idx, section in enumerate(sections):
                            await db_ops.create_proposal_section(
                                proposal_id=proposal_id,
                                section_name=section.get("section_name", f"Section {idx + 1}"),
                                content=section.get("content", ""),
                                order=idx
                            )
                        return proposal_id
                    
                    proposal_id = await save_proposal()
                    
                    status_area.success(f"✅ Multi-agent proposal generated! ID: {proposal_id}")
                    progress_area.success("🎯 View your proposal in the Proposal Manager")
                else:
                    status_area.error("❌ Proposal generation failed - no content generated")
                    
            except Exception as e:
                status_area.error(f"❌ Proposal generation failed: {e}")
                progress_bar.progress(0)
        
        asyncio.run(generate_proposal_async())

    st.divider()
    st.subheader("Existing Proposals")
    proposals = asyncio.run(db_ops.list_proposals_by_rfp(rfp_id))
    for p in proposals:
        st.markdown(f"- v{p.version}: {p.title} — {p.status}")
else:
    st.info("No RFPs available. Upload an RFP first.")
