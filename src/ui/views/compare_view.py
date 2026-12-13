import streamlit as st

from src.contracts.extensions import canonical_sha256
from src.ui.components.id_selector import select_id
from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_comparison_card
from src.ui.data import genre_options, user_id_options
from src.ui.service_protocol import UIComparisonService, UIRecommendationService


@handle_ui_error
def render_compare_view(service: UIRecommendationService) -> None:
    st.subheader("So sánh đề xuất giữa các model")
    if not isinstance(service, UIComparisonService) or not service.supports_model_comparison:
        st.info("Chế độ hiện tại chưa hỗ trợ so sánh nhiều model. Chọn Demo để thử chức năng này.")
        return

    st.caption("Cùng người chơi và bộ lọc. Điểm chỉ dùng để xếp hạng trong từng model.")
    # Streamlit renders all tabs on startup, including tabs the user has not opened.
    preview = getattr(service, "comparison_preview", ())
    models = () if preview else service.list_models()
    if not (preview or models):
        st.info("Chưa đăng ký model để so sánh.")
        return
    names = preview or tuple(m.key for m in models)
    labels = {name: name for name in preview} or {m.key: m.display_name for m in models}
    for model in models:
        if model.error:
            st.caption(f"{model.display_name} · Không nạp được ({model.error.code})")
    users = user_id_options(service)
    model_col, user_col, count_col = st.columns([3, 2, 1])
    with model_col:
        selected_models = st.multiselect(
            "Model", names, default=list(names[:3]), format_func=labels.get, key="compare_models"
        )
    with user_col:
        user_id = select_id("Người chơi", users, key="compare_user_select")
    with count_col:
        top_k = st.slider("Số lượng game", min_value=1, max_value=20, value=5, key="compare_top_k")

    genre_filter = None
    max_price = None
    price_currency = getattr(service, "price_currency", "USD")
    supports_price = getattr(service, "supports_price_filter", service.supports_catalog_filters)
    widths = ([2] if service.supports_catalog_filters else []) + ([1, 1.4] if supports_price else []) + [2, 1]
    filters = iter(st.columns(widths, vertical_alignment="bottom"))
    if service.supports_catalog_filters:
        genre_filter = next(filters).multiselect("Thể loại", genre_options(service), key="compare_genres") or None
    if supports_price:
        limit_price = next(filters).checkbox("Giới hạn giá", key="compare_limit_price")
        currency_suffix = f" ({price_currency})" if price_currency else ""
        price_value = next(filters).number_input(
            f"Giá tối đa{currency_suffix}", min_value=0.0, value=50.0,
            disabled=not limit_price, key="compare_max_price",
        )
        max_price = price_value if limit_price else None
    exclude_played = next(filters).checkbox(
        "Loại game đã tương tác", value=True, key="compare_exclude",
        help="Mỗi model loại các game trong lịch sử train của mình và lịch sử chung của phiên.",
    )
    submit_col = next(filters)

    snapshot_provider = getattr(service, "get_interaction_snapshot", None)
    snapshot = tuple(snapshot_provider(user_id)) if user_id.strip() and callable(snapshot_provider) else ()
    submitted = submit_col.button("So sánh", key="compare_submit", type="primary", disabled=not selected_models)
    saved = st.session_state.get("compare_saved_result")
    if preview:
        if not submitted and saved is None:
            return
        with st.spinner("Đang nạp các model so sánh..."):
            models = service.list_models()
    request_key = (
        getattr(service, "mode", ""), tuple(names), user_id, tuple(selected_models),
        tuple((m.key, m.model_id, m.display_name, m.status, canonical_sha256(m.provenance)) for m in models),
        top_k, exclude_played, tuple(genre_filter or ()), max_price, snapshot,
    )
    if saved is not None and saved[0] != request_key:
        st.session_state.pop("compare_saved_result", None)
        saved = None
        st.info("Đầu vào hoặc lịch sử đã thay đổi. Bấm So sánh để cập nhật kết quả.")
    if submitted:
        st.session_state.pop("compare_saved_result", None)
        with st.spinner("Đang lấy đề xuất..."):
            comparison = service.recommend_models(
                user_id, model_keys=selected_models, top_k=top_k, exclude_played=exclude_played,
                genre_filter=genre_filter, max_price=max_price, extra_seen=snapshot,
            )
        st.session_state["compare_saved_result"] = (request_key, comparison)
    elif saved is not None:
        comparison = saved[1]
    else:
        return

    entries = comparison.outcomes
    scope = {"matched": "Cùng ngữ cảnh", "independent": "Độc lập", "unknown": "Chưa xác minh"}
    st.caption(f"{scope[comparison.comparison_scope]} · {comparison.comparison_note}")
    st.caption(f"{comparison.execution_mode} · {comparison.total_elapsed_seconds:.3f} giây")

    for start in range(0, len(entries), 3):
        group = entries[start:start + 3]
        for column, entry in zip(st.columns(len(group)), group):
            with column:
                st.subheader(entry.model.display_name)
                if entry.status == "error":
                    st.error(f"{entry.error.phase} · {entry.error.code} · {entry.error.message}")
                    continue
                if entry.fallback_used and entry.recommendations:
                    st.info(f"Dùng gợi ý dự phòng từ {entry.recommendations[0].model_name}.")
                st.caption(f"{len(entry.recommendations)} đề xuất")
                st.caption(f"Thời gian đề xuất {entry.elapsed_seconds:.3f} giây")
                if not entry.recommendations:
                    st.info("Không còn game phù hợp với điều kiện đã chọn.")
                for recommendation in entry.recommendations:
                    render_comparison_card(recommendation, price_currency=price_currency)
