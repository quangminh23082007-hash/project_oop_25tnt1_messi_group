import streamlit as st

from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_game_card
from src.ui.service_protocol import UIRecommendationService


@handle_ui_error
def render_game_catalog_view(service: UIRecommendationService) -> None:
    st.subheader("Tra cứu game")

    col_input, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    with col_input:
        catalog = service.get_catalog_options()
        raw_game_id = st.selectbox(
            "Tên game hoặc Steam App ID", list(catalog), key="catalog_game_select",
            format_func=lambda gid: catalog.get(gid, gid), accept_new_options=True,
            placeholder="Gõ một phần tên game hoặc App ID",
        ) or ""
    with col_btn:
        submit = st.button("Xem chi tiết", use_container_width=True, type="primary")

    if submit:
        game = service.get_game_details(raw_game_id)
        st.markdown("**Thông tin game**")
        render_game_card(game, price_currency=getattr(service, "price_currency", "USD"))
