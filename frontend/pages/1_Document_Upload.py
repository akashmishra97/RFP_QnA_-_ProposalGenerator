import os
import sys
import asyncio
import streamlit as st
from typing import List
from pathlib import Path

# Add project root to Python path for deployment
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.services.document_processor import process_document
from backend.services.rag_service import RAGService
from backend.database import operations as db_ops

st.set_page_config(page_title="Document Upload", page_icon="📤")

st.title("Document Upload & Management")

with st.sidebar:
    st.header("Upload")
    doc_type = st.selectbox("Document Type", ["Context", "RFP"], index=0)
    max_size_mb = st.slider("Max File Size (MB)", 1, 200, 50)

uploaded = st.file_uploader("Upload files", type=["pdf", "txt", "docx"], accept_multiple_files=True)

if uploaded:
    total = len(uploaded)
    progress = st.progress(0, text="Waiting to start…")
    status_box = st.empty()
    log_container = st.container()

    for idx, uf in enumerate(uploaded, start=1):
        status_box.info(f"Processing **{uf.name}** ({idx}/{total})")
        progress.progress((idx - 1) / total, text=f"{idx - 1}/{total} complete")

        save_path = os.path.join("data", "documents" if doc_type == "Context" else "rfps", uf.name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(uf.getbuffer())
        try:
            asyncio.run(process_document(save_path, doc_type))
            log_container.success(f"✅ Processed: {uf.name}")
        except Exception as e:
            log_container.error(f"❌ Failed: {uf.name} — {e}")

        progress.progress(idx / total, text=f"{idx}/{total} complete")

    status_box.success("All uploads finished")

st.subheader("Documents")
q = st.text_input("Search documents", "")

if q:
    docs = asyncio.run(db_ops.search_documents(q))
else:
    docs = asyncio.run(db_ops.list_documents())

if docs:
    rag_service = None
    for d in docs:
        col_doc, col_actions = st.columns([4, 1])
        with col_doc:
            # Show status icon instead of text
            status_icon = "✅" if d.embedding_status == "indexed" else "🔄"
            st.markdown(f"{status_icon} **{d.name}** ({d.document_type})")
        with col_actions:
            if st.button("Delete", key=f"delete-{d.id}"):
                try:
                    if os.path.exists(d.file_path):
                        os.remove(d.file_path)
                except Exception as file_err:
                    st.warning(f"Could not remove file: {file_err}")

                if rag_service is None:
                    rag_service = RAGService()
                    rag_service.initialize_vector_store()
                try:
                    rag_service.delete_document_from_index(d.id)
                except Exception:
                    pass

                async def _delete_document():
                    await db_ops.delete_document(d.id)
                    if d.document_type == "RFP":
                        existing_rfp = await db_ops.get_rfp_by_file_path(d.file_path)
                        if existing_rfp:
                            await db_ops.delete_rfp(existing_rfp.id)

                try:
                    asyncio.run(_delete_document())
                except RuntimeError:
                    # Fallback if event loop already running
                    import nest_asyncio

                    nest_asyncio.apply()
                    asyncio.get_event_loop().run_until_complete(_delete_document())

                st.success(f"Deleted {d.name}")
                st.rerun()
else:
    st.info("No documents found.")
