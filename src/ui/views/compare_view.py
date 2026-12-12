import streamlit as st

from src.contracts.exceptions import ColdStartError, UnknownUserError
from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_recommendation_card
from src.ui.data import genre_options, user_id_options
from src.ui.service_protocol import UIComparisonService, UIRecommendationService


@handle_ui_error
def render_compare_view(service: UIRecommendationService) -> None:
    st.subheader("So sánh đề xuất giữa các model")
    if not isinstance(service, UIComparisonService) or not service.supports_model_comparison:
        st.info("Chế độ hiện tại chưa hỗ trợ so sánh nhiều model. Chọn Demo để thử chức năng này.")
        return

    if service.supports_catalog_filters:
        st.caption("Cùng user, số lượng đề xuất và bộ lọc cho mỗi model. "
                   "Điểm chỉ dùng để xếp hạng bên trong từng model, không dùng để chọn model tốt hơn.")
    else:
        st.caption(
            "Các bundle chỉ được so sánh sau khi Service xác minh cùng dữ liệu, mapping và lịch sử tương tác. "
            "Điểm của các model có thể khác thang đo."
        )
    st.caption("Loại game đã tương tác dùng lịch sử train và cùng một snapshot tương tác mới cho mọi model.")
    names = service.available_models
    selected_models = st.multiselect(
        "Model cần so sánh", names, default=list(names[:2]), key="compare_models"
    )
    users = user_id_options(service)
    use_custom_user = st.checkbox("Nhập User ID khác", value=not bool(users), key="compare_custom")
    if use_custom_user or not users:
        user_id = st.text_input("User ID", key="compare_user_input")
    else:
        user_id = st.selectbox("User ID", users, key="compare_user_select")

    top_k = st.slider("Top K", min_value=1, max_value=20, value=5, key="compare_top_k")
    exclude_played = st.checkbox("Loại game đã tương tác", value=True, key="compare_exclude")
    genre_filter = None
    max_price = None
    price_currency = getattr(service, "price_currency", "USD")
    if service.supports_catalog_filters:
        selected_genres = st.multiselect("Thể loại", genre_options(service), key="compare_genres")
        genre_filter = selected_genres or None
    if getattr(service, "supports_price_filter", service.supports_catalog_filters):
        currency_suffix = f" ({price_currency})" if price_currency else ""
        if st.checkbox(f"Giới hạn giá{currency_suffix}", key="compare_limit_price"):
            max_price = st.number_input("Giá tối đa", min_value=0.0, value=50.0, key="compare_max_price")

    snapshot_provider = getattr(service, "get_interaction_snapshot", None)
    snapshot = tuple(snapshot_provider(user_id)) if user_id.strip() and callable(snapshot_provider) else ()
    request_key = (
        getattr(service, "mode", ""), tuple(names), user_id, tuple(selected_models),
        top_k, exclude_played, tuple(genre_filter or ()), max_price, snapshot,
    )
    saved = st.session_state.get("compare_saved_result")
    if saved is not None and saved[0] != request_key:
        st.session_state.pop("compare_saved_result", None)
        saved = None
        st.info("Đầu vào hoặc lịch sử đã thay đổi. Bấm So sánh để cập nhật kết quả.")
    submitted = st.button("So sánh", key="compare_submit", type="primary", disabled=not selected_models)
    if submitted:
        st.session_state.pop("compare_saved_result", None)
        try:
            with st.spinner("Đang lấy đề xuất..."):
                comparison = service.compare_recommendations(
                    raw_user_id=user_id,
                    model_names=selected_models,
                    top_k=top_k,
                    exclude_played=exclude_played,
                    genre_filter=genre_filter,
                    max_price=max_price,
                    extra_seen=snapshot,
                )
        except (ColdStartError, UnknownUserError):
            st.warning("User này chưa có hồ sơ tương tác tích cực trong dữ liệu train. "
                       "Hãy chọn user khác để so sánh các model.")
            return

        st.session_state["compare_saved_result"] = (request_key, comparison)
    elif saved is not None:
        comparison = saved[1]
    else:
        return

    entries = list(comparison.results.values())
    for start in range(0, len(entries), 3):
        group = entries[start:start + 3]
        for column, entry in zip(st.columns(len(group)), group):
            with column:
                st.subheader(entry.model_name)
                if entry.status == "error":
                    st.error(f"{entry.error_code}: {entry.error_message}")
                    continue
                st.caption(f"{len(entry.recommendations)} đề xuất")
                if not entry.recommendations:
                    st.info("Không còn game phù hợp với điều kiện đã chọn.")
                for recommendation in entry.recommendations:
                    render_recommendation_card(recommendation, price_currency=price_currency)
