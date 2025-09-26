# RFP Management App

An end-to-end system for RFP management: document upload, RAG-based Q&A, chat with citations, and proposal generation with section editing and versioning.

## Quickstart

1. Create and activate a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill values

4. Initialize the database:

```bash
python -c "from backend.database.database import init_database; import asyncio; asyncio.run(init_database())"
```

5. Run the app:

```bash
streamlit run frontend/streamlit_app.py
```

## Notes
- Ensure `GOOGLE_API_KEY` is set for Gemini
- First run will create `rfp_app.db` in project root
- ChromaDB files will be stored under `CHROMA_DB_PATH`
