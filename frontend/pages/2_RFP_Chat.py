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
from backend.services.chat_service import ChatService

st.set_page_config(page_title="RFP Chat", page_icon="💬")

st.title("Chat with RFP")

rfps = asyncio.run(db_ops.list_rfps())
rfp_options = {f"{r.title} (#{r.id})": r.id for r in rfps}
selected = st.selectbox("Select RFP", list(rfp_options.keys())) if rfp_options else None

chat = ChatService()

if selected:
    rfp_id = rfp_options[selected]
    history = asyncio.run(chat.get_chat_history(rfp_id))

    # Chat controls
    chat_col1, chat_col2 = st.columns([3, 1])
    with chat_col1:
        st.subheader("Conversation")
    with chat_col2:
        if st.button("Clear Chat", type="secondary"):
            cleared_count = asyncio.run(chat.clear_chat_history(rfp_id))
            st.success(f"Cleared {cleared_count} messages")
            st.rerun()
    for entry in reversed(history):
        with st.chat_message("user"):
            st.write(entry["user"])
        with st.chat_message("assistant"):
            st.markdown(entry["assistant"])
            
            citations = entry.get("citations", {})
            sources = citations.get("sources", [])
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for idx, source in enumerate(sources, 1):
                        # Handle both old and new citation formats
                        source_idx = source.get('index', idx)
                        source_title = source.get('title', source.get('name', 'Document'))
                        source_page = source.get('page', source.get('page_label', '?'))
                        content_preview = source.get('content_preview', str(source)[:300])
                        full_content = source.get('full_content', str(source))
                        
                        st.markdown(f"**{source_idx}. {source_title} (Page {source_page})**")
                        st.markdown(f"*Preview:* {content_preview}...")
                        
                        # Show table if available for historical entries
                        table_html = source.get('table_html')
                        if table_html:
                            with st.expander(f"View table from source {source_idx}"):
                                st.markdown(table_html, unsafe_allow_html=True)
                        
                        if st.button(f"View full content", key=f"hist-view-{entry['id']}-{source_idx}"):
                            st.text_area(
                                f"Full content from {source_title}",
                                value=full_content,
                                height=200,
                                key=f"hist-content-{entry['id']}-{source_idx}"
                            )
                        st.divider()

    prompt = st.chat_input("Ask a question about the RFP")
    if prompt:
        with st.spinner("Thinking..."):
            result = asyncio.run(chat.process_chat_message(prompt, rfp_id, history))
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            st.markdown(result["text"]) 
            
            citations = result.get("citations", {})
            sources = citations.get("sources", [])
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for idx, source in enumerate(sources, 1):
                        # Handle both old and new citation formats
                        source_idx = source.get('index', idx)
                        source_title = source.get('title', source.get('name', 'Document'))
                        source_page = source.get('page', source.get('page_label', '?'))
                        content_preview = source.get('content_preview', str(source)[:300])
                        full_content = source.get('full_content', str(source))
                        
                        st.markdown(f"**{source_idx}. {source_title} (Page {source_page})**")
                        st.markdown(f"*Preview:* {content_preview}...")
                        
                        # Show table if available
                        table_html = source.get('table_html')
                        if table_html:
                            with st.expander(f"View table from source {source_idx}"):
                                st.markdown(table_html, unsafe_allow_html=True)
                        
                        if st.button(f"View full content", key=f"view-{source_idx}-{rfp_id}-{idx}"):
                            st.text_area(
                                f"Full content from {source_title}",
                                value=full_content,
                                height=200,
                                key=f"content-{source_idx}-{rfp_id}-{idx}"
                            )
                        st.divider()

        st.rerun()
else:
    st.info("No RFPs available. Upload an RFP in the Document Upload page.")
