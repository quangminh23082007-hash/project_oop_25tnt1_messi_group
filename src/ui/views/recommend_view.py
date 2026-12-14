import streamlit as st

from src.ui.components.id_selector import select_id
from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_recommendation_card
from src.ui.data import genre_options, user_id_options
from src.ui.service_protocol import UIRecommendationService


@handle_ui_error
def render_recommend_view(service: UIRecommendationService) -> None:
    st.subheader("Đề xuất game")
    price_currency = getattr(service, "price_currency", "USD")
    currency_suffix = f" ({price_currency})" if price_currency else ""

    col_ctrl, col_results = st.columns([1, 2], gap="large")

    with col_ctrl:
        st.markdown('<div class="section-label">Bộ điều khiển</div>', unsafe_allow_html=True)
        raw_user_id = select_id("Người chơi", user_id_options(service), key="rec_user_select")
        top_k = st.slider("Top K", min_value=1, max_value=20, value=5)
        exclude_played = st.checkbox("Loại bỏ game đã chơi", value=True)
        fallback_enabled = st.checkbox(
            "Dùng Popularity khi thiếu hồ sơ cá nhân hóa",
            value=service.allow_cold_start_fallback,
            disabled=not service.is_ready,
            key="rec_allow_fallback",
            help="Hồ sơ yêu thích tường minh của Hybrid vẫn có thể dùng nguồn Content.",
        )
        if service.is_ready:
            service.allow_cold_start_fallback = fallback_enabled

        catalog_filters = service.supports_catalog_filters
        price_filter = getattr(service, "supports_price_filter", catalog_filters)
        available_genres = genre_options(service) if catalog_filters else []
        genre_filter = st.multiselect(
            "Thể loại", available_genres, disabled=not available_genres, key="rec_genres",
            placeholder="Tất cả thể loại", help="Game chỉ cần thuộc một trong các thể loại đã chọn.",
        ) or None

        enable_price_filter = st.checkbox(
            f"Giới hạn giá{currency_suffix}", key="rec_limit_price", disabled=not price_filter,
        )
        max_price_input = st.number_input(
            f"Giá tối đa{currency_suffix}",
            min_value=0.0,
            value=0.0,
            step=5.0,
            disabled=not price_filter,
        )
        max_price = max_price_input if price_filter and enable_price_filter else None
        if not price_filter:
            st.caption("Bộ lọc giá tắt vì checkpoint chưa có bảng giá và đơn vị tiền tệ đã xác minh.")
        if not available_genres:
            st.caption("Bộ lọc thể loại tắt vì checkpoint chưa có dữ liệu thể loại dùng được.")

        submit = st.button("Lấy đề xuất", use_container_width=True, type="primary")

    with col_results:
        if submit:
            results = service.recommend_games(
                raw_user_id=raw_user_id,
                top_k=top_k,
                exclude_played=exclude_played,
                genre_filter=genre_filter,
                max_price=max_price,
            )

            if not results:
                st.info("Không tìm thấy game nào phù hợp với tiêu chí lọc.")
                return

            if results[0].is_fallback:
                st.info(
                    "Người dùng chưa có hồ sơ cá nhân hóa đã train dùng được. "
                    f"Nguồn đề xuất thay thế: {results[0].model_name}."
                )

            st.markdown(f"**{len(results)} đề xuất phù hợp**")
            for r in results:
                st.caption(f"Nguồn điểm: {r.model_name} · is_fallback={r.is_fallback}")
                render_recommendation_card(r, price_currency=price_currency)
        else:
            st.info("Nhập User ID và bấm 'Lấy đề xuất' để nhận danh sách game phù hợp.")
