import streamlit as st

from src.contracts.exceptions import RecSysError
from src.pretrained_catalog import PRETRAINED_MODELS
from src.ui.bootstrap import SERVICE_MODES, default_service_mode, get_service
from src.ui.styles import load_clean_css
from src.ui.views.benchmark_view import render_benchmark_view
from src.ui.views.compare_view import render_compare_view
from src.ui.views.game_catalog_view import render_game_catalog_view
from src.ui.views.recommend_view import render_recommend_view
from src.ui.views.user_profile_view import render_user_profile_view


def main() -> None:
    st.set_page_config(
        page_title="Steam Game Recommender System",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_clean_css()

    st.title("Hệ thống đề xuất game")
    st.caption("Lớp 25TNT1 - Nhóm Messi")

    mode_labels = {"demo": "Demo", **{
        kind: f"Benchmark Kaggle · {spec.display_name}"
        for kind, spec in PRETRAINED_MODELS.items()
    }, "hybrid": "Hybrid BPR", "best": "Best theo validation"}
    try:
        default_mode = default_service_mode()
    except RecSysError as exc:
        st.error(str(exc))
        st.stop()
    with st.sidebar:
        st.markdown("### Nguồn dữ liệu")
        service_mode = st.selectbox(
            "Chế độ vận hành",
            options=SERVICE_MODES,
            index=SERVICE_MODES.index(default_mode),
            format_func=mode_labels.__getitem__,
            key="service_mode",
        )
        if service_mode == "demo":
            st.info("Đang dùng dữ liệu minh họa tích hợp sẵn.")

    previous_mode = st.session_state.get("_active_service_mode")
    if previous_mode is not None and previous_mode != service_mode:
        for key in tuple(st.session_state):
            if key.startswith(("rec_", "profile_", "catalog_", "benchmark_", "compare_")):
                del st.session_state[key]
    st.session_state["_active_service_mode"] = service_mode

    try:
        service = get_service(service_mode)
    except (RecSysError, OSError, ValueError) as exc:
        st.error(f"Không thể khởi tạo chế độ {mode_labels[service_mode]}: {exc}")
        artifact_root = (
            "artifacts/full_retrain_v1/models"
            if service_mode in ("hybrid", "best") else "artifacts/models"
        )
        st.caption(f"Hãy kiểm tra bundle và manifest trong {artifact_root}.")
        st.stop()

    if service_mode != "demo":
        with st.sidebar:
            if service_mode in ("hybrid", "best") and service.is_ready:
                selected_name = getattr(service, "selected_model_name", service.model_name)
                source = getattr(service, "checkpoint_source", "full_retrain_v1")
                message = f"{mode_labels[service_mode]} · {selected_name} · {source}."
            else:
                message = f"Checkpoint {mode_labels[service_mode]} trên benchmark Kaggle."
            message += " ID nguồn chưa được xác minh là tài khoản Steam."
            if service.is_ready:
                st.success(message)
            else:
                st.warning(f"{message} Bundle đã chọn chưa tải được.")

    if service_mode in ("hybrid", "best") and service.is_ready:
        st.caption(
            f"{mode_labels[service_mode]} · "
            f"{getattr(service, 'selected_model_name', service.model_name)} · "
            f"{getattr(service, 'checkpoint_source', 'full_retrain_v1')}"
        )
    else:
        st.caption(f"Demo · {service.model_name}" if service_mode == "demo" else mode_labels[service_mode])

    if not service.is_ready:
        st.warning(
            "Model của chế độ này chưa khả dụng. Các tab cần model sẽ báo lỗi riêng; "
            "tab So sánh model vẫn có thể dùng những bundle đã nạp được."
        )

    tab_rec, tab_prof, tab_cat, tab_bench, tab_compare = st.tabs([
        "Đề xuất",
        "Hồ sơ",
        "Danh mục",
        "Đối chuẩn",
        "So sánh model",
    ])

    with tab_rec:
        render_recommend_view(service)

    with tab_prof:
        render_user_profile_view(service)

    with tab_cat:
        render_game_catalog_view(service)

    with tab_bench:
        render_benchmark_view(service)

    with tab_compare:
        render_compare_view(service)


if __name__ == "__main__":
    main()
