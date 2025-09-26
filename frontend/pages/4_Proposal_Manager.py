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

st.set_page_config(page_title="Proposal Manager", page_icon="🗂️")

st.title("Proposal Manager")

rfps = asyncio.run(db_ops.list_rfps())
rfp_options = {f"{r.title} (#{r.id})": r.id for r in rfps}
selected = st.selectbox("Filter by RFP", ["All"] + list(rfp_options.keys()))

rfp_id = rfp_options[selected] if selected != "All" else None

if rfp_id:
    proposals = asyncio.run(db_ops.list_proposals_by_rfp(rfp_id))
else:
    # simple fallback: list last 100 proposals across all RFPs
    proposals = []
    for r in rfps:
        proposals.extend(asyncio.run(db_ops.list_proposals_by_rfp(r.id)))

if proposals:
    for p in proposals:
        st.subheader(f"Proposal v{p.version} — {p.title}")
        st.caption(f"Status: {p.status}")

        sections = asyncio.run(db_ops.list_proposal_sections_by_proposal(p.id))
        with st.expander("View Proposal"):
            if not sections:
                # Try to show content from main proposal if no sections
                if p.content and p.content.strip():
                    st.markdown("### Full Proposal Content")
                    st.markdown(p.content)
                else:
                    st.warning("No content available for this proposal")
            else:
                st.markdown("---")
                for section in sections:
                    st.markdown(f"### {section.section_name}")
                    if section.content and section.content.strip():
                        st.markdown(section.content)
                    else:
                        st.warning(f"No content for section: {section.section_name}")
                    st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            if st.button(f"Mark v{p.version} as Review", key=f"review-{p.id}"):
                asyncio.run(db_ops.update_proposal_status(p.id, "Review"))
                st.rerun()
        with col2:
            if st.button(f"Mark v{p.version} as Final", key=f"final-{p.id}"):
                asyncio.run(db_ops.update_proposal_status(p.id, "Final"))
                st.rerun()
else:
    st.info("No proposals found.")
