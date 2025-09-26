import base64
import io
import streamlit as st
from typing import Any, Dict, List, Optional


def status_badge(status: str, color_scheme: Optional[str] = None) -> None:
    color = color_scheme or ("#1aa251" if status.lower() in {"ok", "final", "indexed"} else "#d9534f")
    st.markdown(f"<span style='background:{color};color:white;padding:4px 8px;border-radius:6px'>{status}</span>", unsafe_allow_html=True)


def citation_card(citation_data: Dict[str, Any]) -> None:
    st.json(citation_data)


def progress_tracker(steps: List[str], current_step: int) -> None:
    for i, s in enumerate(steps):
        st.write(f"{'✅' if i < current_step else '⏳'} {s}")


def error_handler(error_type: str, message: str) -> None:
    st.error(f"{error_type}: {message}")


def export_button(data: str, filename: str, fmt: str = "txt") -> None:
    mime = "text/plain"
    if fmt == "md":
        mime = "text/markdown"
    elif fmt == "pdf":
        mime = "application/pdf"
    b = data.encode("utf-8")
    st.download_button("Download", data=b, file_name=f"{filename}.{fmt}", mime=mime)


def confirmation_dialog(message: str, action_label: str) -> bool:
    return st.button(action_label, help=message)


def custom_file_uploader(accepted_types: List[str], help_text: str = ""):
    return st.file_uploader("Upload", type=accepted_types, help=help_text, accept_multiple_files=True)
