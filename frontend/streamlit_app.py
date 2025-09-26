import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

# Load env
load_dotenv()

st.set_page_config(page_title=os.getenv("APP_NAME", "RFP Management System"), page_icon="📄", layout="wide")

# Session state init
if "auth" not in st.session_state:
    st.session_state.auth = {"user": "demo", "authenticated": True}
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

# Styles
st.markdown(
    """
    <style>
    .status-ok {color: #1aa251; font-weight: 600;}
    .status-bad {color: #d9534f; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)

from backend.database.database import init_database, health_check  # noqa: E402


async def ensure_db():
    if not st.session_state.db_ready:
        await init_database()
        st.session_state.db_ready = await health_check()


with st.sidebar:
    st.title("RFP Manager")
    st.caption("Navigation")
    st.page_link("pages/1_Document_Upload.py", label="Document Upload", icon="📤")
    st.page_link("pages/2_RFP_Chat.py", label="RFP Chat", icon="💬")
    st.page_link("pages/3_Proposal_Generator.py", label="Proposal Generator", icon="🧩")
    st.page_link("pages/4_Proposal_Manager.py", label="Proposal Manager", icon="🗂️")

    st.divider()
    st.caption("Database")
    # Kickoff db init
    if st.button("Initialize Database"):
        asyncio.run(ensure_db())
    ok = st.session_state.db_ready
    st.markdown(
        f"Status: <span class='{'status-ok' if ok else 'status-bad'}'>{'Healthy' if ok else 'Not Ready'}</span>",
        unsafe_allow_html=True,
    )

st.title("Welcome to the RFP Management System")

st.write("Use the sidebar to navigate between features. Initialize the database before first use.")
