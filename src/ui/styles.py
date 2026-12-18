import streamlit as st


def load_clean_css() -> None:
    st.markdown("""
    <style>
        .stApp {
            background-color: #0f1318;
            color: #e6edf3;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }

        [data-testid="stHeader"] {
            background-color: #0f1318;
        }

        [data-testid="stSidebar"] {
            background-color: #181e26;
            border-right: 1px solid #2c3542;
        }

        .block-container {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .game-title {
            font-size: 18px;
            line-height: 22px;
            font-weight: 600;
            color: #e6edf3;
            overflow-wrap: anywhere;
        }

        .game-price {
            font-size: 14px;
            font-weight: 600;
            line-height: 20px;
            color: #e6edf3;
        }

        .game-meta, [data-testid="stCaptionContainer"] p {
            color: #a5b2c0;
            font-size: 13px;
            line-height: 18px;
        }

        .compare-card {
            display: grid;
            grid-template-columns: 92px minmax(0, 1fr);
            align-items: start;
            gap: 10px;
            padding: 10px;
            border: 1px solid #2c3542;
            border-radius: 8px;
            background: #181e26;
        }

        .compare-art img {
            width: 92px;
            height: 43px;
            display: block;
            border-radius: 4px;
        }

        .compare-art .badge-rank { margin-top: 6px; }

        .compare-card .game-title {
            font-size: 17px;
            height: 44px;
            overflow: hidden;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
        }

        .compare-card .game-meta {
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        [data-baseweb="tab"][aria-selected="true"] { color: #63a4ff; }
        [data-baseweb="tab-highlight"] { background-color: #1f6feb; }

        .fallback-box {
            background-color: #231c0e;
            border: 1px solid #d29922;
            border-radius: 4px;
            padding: 10px 14px;
            color: #d29922;
            font-size: 0.9rem;
            margin-bottom: 14px;
        }

        .badge-rank {
            background-color: #1f6feb;
            color: #ffffff;
            font-weight: bold;
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 0.85rem;
            display: inline-block;
        }

        .section-label {
            color: #a5b2c0;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        div.stButton > button[kind="primary"] {
            background-color: #1f6feb;
            border: 1px solid #1f6feb;
            color: #ffffff;
            border-radius: 4px;
        }

        div.stButton > button[kind="primary"]:hover {
            background-color: #1f6feb;
            border-color: #e6edf3;
        }
    </style>
    """, unsafe_allow_html=True)
