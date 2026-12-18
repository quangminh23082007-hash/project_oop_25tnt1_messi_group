import streamlit as st


def select_id(label: str, options: list[str], *, key: str) -> str:
    return st.selectbox(
        label, options, index=0 if options else None, key=key, accept_new_options=True,
        placeholder="Chọn hoặc nhập ID", help="Chọn trong danh sách hoặc gõ ID rồi nhấn Enter.",
    ) or ""

