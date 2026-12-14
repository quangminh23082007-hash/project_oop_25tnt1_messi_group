import pandas as pd
import streamlit as st

from src.ui.components.id_selector import select_id
from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import format_price
from src.ui.data import user_id_options
from src.ui.service_protocol import UIRecommendationService


@handle_ui_error
def render_user_profile_view(service: UIRecommendationService) -> None:
    st.caption("Lịch sử gốc được nạp từ dữ liệu. Tương tác mới mặc định chỉ tồn tại trong phiên hiện tại.")
    st.subheader("Hồ sơ người chơi")

    col_input, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    with col_input:
        raw_user_id = select_id(
            "Người chơi", user_id_options(service), key="profile_user_select",
        )
    with col_btn:
        submit = st.button("Kiểm tra lịch sử", use_container_width=True, type="primary")

    if submit:
        games = service.get_user_played_games(raw_user_id)
        if not games:
            st.info(f"Người dùng '{raw_user_id}' chưa có lịch sử tương tác nào trong hệ thống.")
            return

        st.markdown(f"**Tổng số game đã tương tác:** `{len(games)} game`")
        price_currency = getattr(service, "price_currency", "USD")
        provider = getattr(service, "get_user_feedback", None)
        feedback = provider(raw_user_id) if callable(provider) else {}
        labels = {True: "Tích cực", False: "Tiêu cực"}
        if any(game.item_id not in feedback for game in games):
            st.caption("Chưa có nhãn cho các tương tác chưa đối chiếu được với dữ liệu train.")
        history = pd.DataFrame(
            [
                {
                    "Mã game": g.item_id,
                    "Tên game": g.title,
                    "Đánh giá": labels.get(feedback.get(g.item_id), "Chưa có nhãn"),
                    "Thể loại": ", ".join(g.genres) or "N/A",
                    "Giá": format_price(g.price, price_currency),
                }
                for g in games
            ]
        )
        feedback_styles = {
            "Tích cực": "color: #7ee2a8; background-color: #153b29; font-weight: 600",
            "Tiêu cực": "color: #ff9b9b; background-color: #48242b; font-weight: 600",
        }
        styled_history = history.style.map(
            lambda label: feedback_styles.get(label, ""), subset=["Đánh giá"],
        )
        st.dataframe(
            styled_history,
            use_container_width=True,
            hide_index=True,
        )
