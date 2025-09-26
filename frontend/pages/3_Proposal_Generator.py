import asyncio
import streamlit as st

from backend.database import operations as db_ops
from backend.workflows.rfp_workflow import RFPWorkflow

st.set_page_config(page_title="Proposal Generator", page_icon="🧩")

st.title("Proposal Generator")

rfps = asyncio.run(db_ops.list_rfps())
rfp_options = {f"{r.title} (#{r.id})": r.id for r in rfps}
selected = st.selectbox("Select RFP", list(rfp_options.keys())) if rfp_options else None

progress_area = st.empty()

async def progress_cb(stage: str, data):
    progress_area.info(f"{stage}: {data}")

if selected:
    rfp_id = rfp_options[selected]
    if st.button("Generate Proposal"):
        wf = RFPWorkflow(progress_cb=progress_cb)
        with st.spinner("Generating proposal..."):
            proposal_id = asyncio.run(wf.run(rfp_id))
        st.success(f"Proposal saved with ID {proposal_id}")

    st.subheader("Existing Proposals")
    proposals = asyncio.run(db_ops.list_proposals_by_rfp(rfp_id))
    for p in proposals:
        st.markdown(f"- v{p.version}: {p.title} — {p.status}")
else:
    st.info("No RFPs available. Upload an RFP first.")
