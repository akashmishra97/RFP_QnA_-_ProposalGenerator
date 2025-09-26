import os
import sys
import asyncio
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

# Add project root to Python path for deployment
current_dir = Path(__file__).parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Load env
load_dotenv()

st.set_page_config(page_title=os.getenv("APP_NAME", "RFP Management and Proposal Generation System"), page_icon="📄", layout="wide")

# Session state init
if "auth" not in st.session_state:
    st.session_state.auth = {"user": "demo", "authenticated": True}
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

# Clean styles
st.markdown(
    """
    <style>
    .status-ok {color: #1aa251; font-weight: 600;}
    .status-bad {color: #d9534f; font-weight: 600;}
    
    /* Optional: Subtle dark mode that maintains readability */
    .stApp {
        background-color: #1E1E1E;
    }
    
    .main .block-container {
        background-color: #1E1E1E;
    }
    
    /* Keep default Streamlit text colors for readability */
    </style>
    """,
    unsafe_allow_html=True,
)

from backend.database.database import init_database, health_check  # noqa: E402


async def ensure_db():
    if not st.session_state.db_ready:
        try:
            await init_database()
            st.session_state.db_ready = await health_check()
            if st.session_state.db_ready:
                st.success("Database initialized successfully")
        except Exception as e:
            st.error(f"Database initialization failed: {e}")
            st.session_state.db_ready = False

# Auto-initialize database on startup
if not st.session_state.db_ready:
    with st.spinner("Initializing database..."):
        asyncio.run(ensure_db())

# Immediately redirect to System Overview - no content on main page
st.switch_page("pages/5_System_Overview.py")
