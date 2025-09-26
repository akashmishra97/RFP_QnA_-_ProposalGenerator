"""System Overview Dashboard for C-Suite Presentation."""

import os
import sys
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import asyncio
from pathlib import Path

# Add project root to Python path for deployment
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.database import operations as db_ops

st.set_page_config(page_title="RFP Management System", page_icon="📊", layout="wide")

# Clean professional styling
st.markdown("""
<style>
/* Professional card styling */
.info-card {
    background-color: #f8f9fa;
    padding: 20px;
    border-radius: 10px;
    border: 1px solid #e9ecef;
    margin: 10px 0;
}

/* Step cards */
.step-card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    margin: 10px 0;
    border: 1px solid #e9ecef;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# Auto-initialize database
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

if not st.session_state.db_ready:
    try:
        from backend.database.database import init_database, health_check
        with st.spinner("Initializing system..."):
            asyncio.run(init_database())
            st.session_state.db_ready = asyncio.run(health_check())
    except Exception as e:
        st.error(f"System initialization failed: {e}")
        st.session_state.db_ready = False

# Add navigation to this page since it's the landing page
with st.sidebar:
    st.title("RFP Manager")
    st.caption("Navigation")
    st.page_link("pages/5_System_Overview.py", label="System Overview", icon="📊")
    st.page_link("pages/1_Document_Upload.py", label="Document Upload", icon="📤")
    st.page_link("pages/2_RFP_Chat.py", label="RFP Chat", icon="💬")
    st.page_link("pages/3_Proposal_Generator.py", label="Proposal Generator", icon="🧩")
    st.page_link("pages/4_Proposal_Manager.py", label="Proposal Manager", icon="🗂️")

    st.divider()
    
    # Show database status (read-only)
    ok = st.session_state.db_ready
    st.caption("System Status")
    st.markdown(
        f"Database: <span class='{'status-ok' if ok else 'status-bad'}'>{'Ready' if ok else 'Error'}</span>",
        unsafe_allow_html=True,
    )

st.title("RFP Management System")
st.markdown("*AI-Powered RFP Response Generation Platform*")

st.divider()

# System Architecture Overview
st.header("System Architecture")

tab1, tab2 = st.tabs(["Data Processing Pipeline", "Multi-Agent System"])

with tab1:
    st.subheader("Data Ingestion & Processing Pipeline")
    
    st.subheader("Data Processing Pipeline")
    
    # Create professional step-by-step flow
    flow_cols = st.columns(5)
    
    steps = [
        {"title": "Document\nIngestion", "desc": "PDF, DOCX, TXT\nUpload & Validation", "color": "#E74C3C"},
        {"title": "AI Parsing", "desc": "LlamaParse\nTable & Image OCR", "color": "#3498DB"},
        {"title": "Smart\nChunking", "desc": "Section-Based\nStructure Preservation", "color": "#2ECC71"},
        {"title": "Vector\nStorage", "desc": "ChromaDB\nSemantic Indexing", "color": "#F39C12"},
        {"title": "AI\nProcessing", "desc": "Gemini 2.5\nRAG System", "color": "#9B59B6"}
    ]
    
    for i, (col, step) in enumerate(zip(flow_cols, steps)):
        with col:
            st.markdown(f"""
            <div class="step-card" style="border-left: 4px solid {step['color']};">
                <h4 style="color: {step['color']}; margin: 0;">{step['title']}</h4>
                <p style="color: #495057; margin: 10px 0 0 0; font-size: 13px;">{step['desc']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if i < len(steps) - 1:
                st.markdown("""
                <div style="text-align: center; margin: 10px 0;">
                    <span style="font-size: 24px; color: #667eea;">→</span>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("### Core Technologies")
    
    tech_col1, tech_col2 = st.columns(2)
    
    with tech_col1:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #E74C3C;">Document Processing</h4>
            <ul>
                <li>LlamaParse for advanced document parsing</li>
                <li>Table and image extraction capabilities</li>
                <li>Section-based intelligent chunking</li>
                <li>Multi-format support (PDF, DOCX, TXT)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with tech_col2:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #3498DB;">AI & Search</h4>
            <ul>
                <li>FastEmbed for high-performance embeddings</li>
                <li>ChromaDB for persistent vector storage</li>
                <li>Gemini 2.5 Flash for language processing</li>
                <li>RAG system for contextual retrieval</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.subheader("Multi-Agent Proposal Generation")
    
    st.markdown("### Agent Workflow")
    
    # Simple, clean agent flow
    agent_steps = [
        {"name": "RFP Analyzer", "desc": "Extracts proposal structure and requirements"},
        {"name": "Section Specialists", "desc": "Generate Executive Summary, Technical Approach, Experience, Management sections"},
        {"name": "Assembly Coordinator", "desc": "Combines sections and ensures compliance"}
    ]
    
    for i, agent in enumerate(agent_steps, 1):
        st.markdown(f"""
        **{i}. {agent['name']}**
        {agent['desc']}
        """)
        if i < len(agent_steps):
            st.markdown("↓")
    
    st.markdown("### Agent Responsibilities")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #E74C3C;">Analysis & Planning</h4>
            <p><strong>RFP Analyzer Agent:</strong></p>
            <ul>
                <li>Extracts proposal structure requirements</li>
                <li>Identifies evaluation criteria and weights</li>
                <li>Maps compliance requirements</li>
            </ul>
            <p><strong>Executive Summary Agent:</strong></p>
            <ul>
                <li>Strategic positioning and value proposition</li>
                <li>Competitive differentiation</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #2ECC71;">Content Generation</h4>
            <p><strong>Technical Approach Agent:</strong></p>
            <ul>
                <li>Solution architecture design</li>
                <li>Implementation methodology</li>
            </ul>
            <p><strong>Experience Agent:</strong></p>
            <ul>
                <li>Past performance analysis</li>
                <li>Team qualifications</li>
            </ul>
            <p><strong>Assembly Coordinator:</strong></p>
            <ul>
                <li>Section integration and compliance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


st.divider()

st.header("Technical Stack")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    **Core Infrastructure:**
    - Python 3.11+ runtime environment
    - Streamlit web interface
    - SQLAlchemy with async support
    - SQLite/PostgreSQL storage
    
    **AI/ML Components:**
    - LlamaIndex 0.13 RAG framework
    - ChromaDB vector database
    - FastEmbed embedding generation
    - Google Gemini 2.5 language model
    """)

with col2:
    st.markdown("""
    **Document Processing:**
    - LlamaParse advanced document parsing
    - Multi-format support (PDF, DOCX, TXT)
    - Table and image extraction
    - Section-based chunking
    
    **System Features:**
    - Real-time chat with citations
    - Multi-agent proposal generation
    - Version control and management
    - Compliance verification
    """)
