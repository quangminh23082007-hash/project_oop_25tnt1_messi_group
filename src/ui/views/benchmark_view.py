from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.contracts.exceptions import DataValidationError
from src.service.benchmark_audit import audit_report, audit_view
from src.service.benchmark_reader import BenchmarkReportReader, SCHEMA
from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_recommendation_card
from src.ui.components.metric_table import render_metric_table
from src.ui.data import user_id_options
from src.ui.service_protocol import UIRecommendationService


def _report_reader():
    configured = os.getenv("RECSYS_BENCHMARK_SUMMARY", "").strip()
    if configured:
        path = Path(configured)
        if path.name != "summary.csv" or not path.is_file():
            raise DataValidationError("RECSYS_BENCHMARK_SUMMARY phải trỏ tới tệp summary.csv.")
        return BenchmarkReportReader(path.parent)
    root = Path(__file__).resolve().parents[3] / "results"
    return BenchmarkReportReader(root, include_benchmark_directories=True)


def _metric(view):
    cutoffs = {}
    for definition in view.metric_definitions:
        if definition.family == "ranking":
            metric, _, suffix = definition.name.rpartition("@")
            label = metric if suffix == str(definition.k) else definition.name
            cutoffs.setdefault(label, {})[definition.k] = definition.name
    if not cutoffs:
        for name in view.ranking_rows[0]:
            metric, _, k = name.rpartition("@")
            if k.isdigit():
                cutoffs.setdefault(metric, {})[int(k)] = name
    scores = list(dict.fromkeys(r["metric_name"] for r in view.score_rows))
    options = sorted(cutoffs, key=lambda name: (name != "NDCG", name)) + scores
    if not options:
        return None
    left, right = st.columns([3, 1])
    metric = left.selectbox("Chỉ số", options, key="benchmark_metric")
    if metric in scores:
        return metric
    ks = sorted(cutoffs[metric])
    k = right.selectbox("K", ks, index=ks.index(5) if 5 in ks else 0, key="benchmark_k")
    return cutoffs[metric][k]


def _score_cells(row):
    # Mixed defined/undefined cohorts must share one Arrow column type.
    # Charts still receive the original numeric value.
    return {
        "Giá trị": str(row["value"]) if row["value"] is not None else "Không xác định",
        "Tính được": row["num_defined_users"], "Không tính được": row["num_undefined_users"],
        "Lý do": ", ".join(f"{r} ({n})" for r, n in row["undefined_reasons"].items()),
    }


def _report_panel(service):
    reader = _report_reader()
    runs = reader.list_runs()
    for run_id, error in reader.errors.items():
        st.warning(f"Bỏ qua báo cáo {run_id} · {error}")
    if not runs:
        st.info("Chưa có báo cáo hợp lệ. Hãy chạy benchmark offline để nạp dữ liệu.")
        return
    run_id = st.selectbox("Lần chạy", [r.run_id for r in runs], key="benchmark_run")
    view = reader.load_run(run_id)
    info = view.info
    identities = getattr(service, "get_benchmark_identities", lambda: {})()
    if info.schema_version == SCHEMA:
        audit = audit_view(view, identities)
        st.caption(f"{info.schema_version} · {info.split_name} · {view.run_config.get('source_kind')} · "
                   f"{view.run_config.get('protocol_profile')} · recomputed={info.recomputed}")
        st.caption(f"Khóa so sánh · {info.comparison_key}")
        if not audit["common_context"]:
            st.warning("Chưa xác minh đủ điều kiện so sánh của lần chạy này.")
    else:
        audit = audit_report(reader.summary_path(run_id), view.ranking_rows, identities)
        st.caption(f"Legacy · {info.split_name} · Độ phủ AUC chưa xác định.")
        if not audit["comparable"]:
            st.warning("Báo cáo lịch sử chưa xác minh đầy đủ. Không dùng để kết luận về model đang cài.")

    statuses = {entry["model"]: entry["status"] for entry in audit["models"]}
    labels = {"matched": "Khớp checkpoint", "mismatch": "Khác checkpoint", "unknown": "Chưa xác minh"}
    metric = _metric(view)
    if metric is None:
        render_metric_table(view.ranking_rows)
        return
    scores = {r["model_name"]: r for r in view.score_rows if r["metric_name"] == metric}
    summary, chart = [], []
    for row in view.ranking_rows:
        name = row["model_name"]
        is_score = name in scores
        value = scores[name]["value"] if is_score else row.get(metric)
        cells = _score_cells(scores[name]) if is_score else {metric: value, "Số người chơi": row.get("num_evaluated_users")}
        status = statuses.get(name, "unknown")
        summary.append({"Model": name, **cells, "Đối chiếu": labels[status]})
        if value is not None and (audit.get("common_context") or (audit["comparable"] and status == "matched")):
            chart.append({"Model": name, metric: value})
    if chart:
        st.caption("Kết quả của lần chạy được chọn. Cột đối chiếu cho biết checkpoint nào đang được cài.")
        st.bar_chart(chart, x="Model", y=metric, height=210, color="#1f6feb")
    render_metric_table(summary)
    groups = [{"Model": r["model_name"], "Nhóm": r["cohort_id"], **_score_cells(r)}
              for r in view.cohort_rows if r["metric_name"] == metric]
    if groups:
        with st.expander("Theo nhóm người chơi"):
            render_metric_table(groups)
    with st.expander("Chi tiết lần chạy"):
        render_metric_table(view.ranking_rows)
        st.json(audit)


@handle_ui_error
def render_benchmark_view(service: UIRecommendationService) -> None:
    st.subheader("Kết quả đối chuẩn")
    try:
        _report_panel(service)
    except (DataValidationError, OSError) as exc:
        st.warning(f"Không thể xác minh báo cáo · {exc}")

    st.divider()
    st.markdown('<div class="section-label">Thao tác nhanh trên Service</div>', unsafe_allow_html=True)
    col_info, col_toggle = st.columns([2, 1])
    with col_info:
        st.markdown(f"**Mô hình hiện tại:** `{service.model_name}`")
        st.markdown(f"**Trạng thái:** `{'SẴN SÀNG' if service.is_ready else 'CHƯA SẴN SÀNG'}`")
    with col_toggle:
        current = service.allow_cold_start_fallback
        enabled = st.toggle("Bật fallback cold-start", value=current, key="benchmark_fallback")
        if enabled != current:
            service.allow_cold_start_fallback = enabled
            st.rerun()

    st.divider()
    st.markdown('<div class="section-label">So sánh định tính trên một user</div>', unsafe_allow_html=True)
    available_users = user_id_options(service)
    if available_users:
        options = [*available_users, "Nhập User ID khác..."]
        selected_user = st.selectbox("User ID gốc", options=options, key="benchmark_user_select")
        if selected_user == "Nhập User ID khác...":
            raw_user_id = st.text_input("User ID tùy chỉnh", key="benchmark_user_custom", placeholder="Nhập raw_user_id")
        else:
            raw_user_id = selected_user
    else:
        raw_user_id = st.text_input("User ID gốc", key="benchmark_user_input", placeholder="Nhập raw_user_id")
    compare = st.button("So sánh đề xuất", type="primary")
    if not compare:
        return

    left, right = st.columns(2, gap="large")
    price_currency = getattr(service, "price_currency", "USD")
    with left:
        st.markdown("**Đề xuất cá nhân hóa**")
        personalized = service.recommend_games(raw_user_id=raw_user_id, top_k=5)
        if not personalized:
            st.info("Không có đề xuất cá nhân hóa.")
        for result in personalized:
            render_recommendation_card(result, price_currency=price_currency)

    with right:
        st.markdown("**Đề xuất phổ biến (MostPop baseline)**")
        baseline_provider = getattr(service, "recommend_baseline", None)
        if not callable(baseline_provider):
            st.info(
                "Baseline phổ biến chưa được cung cấp bởi Service contract. "
                "UI không tự tạo user giả hoặc truy cập ID nội bộ."
            )
            return
        baseline = baseline_provider(raw_user_id=raw_user_id, top_k=5)
        if not baseline:
            st.info("Không có đề xuất phổ biến.")
        for result in baseline:
            render_recommendation_card(result, price_currency=price_currency)
