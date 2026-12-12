from __future__ import annotations

import csv
import os
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.ui.components.error_handler import handle_ui_error
from src.ui.components.game_card import render_recommendation_card
from src.ui.components.metric_table import render_metric_table
from src.ui.data import user_id_options
from src.ui.service_protocol import UIRecommendationService
from src.service.benchmark_audit import audit_report


def _summary_path() -> Path:
    configured = os.getenv("RECSYS_BENCHMARK_SUMMARY", "").strip()
    if configured:
        return Path(configured)
    project_root = Path(__file__).resolve().parents[3]
    benchmark_summary = project_root / "results" / "benchmark" / "summary.csv"
    if benchmark_summary.is_file():
        return benchmark_summary
    candidates = sorted(
        (
            path
            for path in (project_root / "results" / "benchmark").glob("*/summary.csv")
            if path.is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return project_root / "results" / "summary.csv"


def _load_summary(path: Path | None = None) -> list[dict[str, Any]]:
    path = _summary_path() if path is None else path
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows: list[dict[str, Any]] = []
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                clean_key = key.strip()
                try:
                    row[clean_key] = float(value) if value not in (None, "") else value
                except (TypeError, ValueError):
                    row[clean_key] = value
            rows.append(row)
        return rows


def _metric_key(rows: list[dict[str, Any]], target: str) -> str | None:
    if not rows:
        return None
    normalized = target.casefold().replace(" ", "").replace("_", "")
    return next(
        (
            key for key in rows[0]
            if key.casefold().replace(" ", "").replace("_", "") == normalized
        ),
        None,
    )


@handle_ui_error
def render_benchmark_view(service: UIRecommendationService) -> None:
    st.subheader("Kết quả đối chuẩn")

    summary_path = _summary_path()
    rows = _load_summary(summary_path)
    if not rows:
        st.info("Chưa tìm thấy results/summary.csv. Hãy chạy benchmark offline để nạp dữ liệu.")
    else:
        identity_provider = getattr(service, "get_benchmark_identities", None)
        identities = identity_provider() if callable(identity_provider) else {}
        audit = audit_report(summary_path, rows, identities)
        if audit["comparable"]:
            st.caption(f"Tập {audit['split']} · {audit['evaluated_users']} người chơi · "
                       "Biểu đồ hiển thị các model đã đối chiếu.")
        else:
            st.warning("Báo cáo lịch sử/chưa xác minh đầy đủ. Không dùng số liệu này để kết luận chất lượng model đang chạy.")
        verified_names = {entry["model"] for entry in audit["models"] if entry["status"] == "matched"}
        model_key = next(
            (key for key in rows[0] if key.casefold() in {"model", "model_name", "name"}),
            None,
        )
        ndcg_key = _metric_key(rows, "NDCG@5")
        if audit["comparable"] and model_key and ndcg_key:
            chart_rows = [
                {"Mô hình": str(row[model_key]), "NDCG@5": row[ndcg_key]}
                for row in rows
                if str(row[model_key]) in verified_names and isinstance(row.get(ndcg_key), (int, float)) and math.isfinite(row[ndcg_key])
            ]
            if chart_rows:
                st.markdown("**So sánh NDCG@5**")
                st.bar_chart(chart_rows, x="Mô hình", y="NDCG@5", height=210, color="#1f6feb")

        metrics = {name: _metric_key(rows, name) for name in ("NDCG@5", "NDCG@10", "Recall@5", "Recall@10")}
        labels = {"matched": "Khớp checkpoint", "mismatch": "Khác checkpoint", "unknown": "Chưa xác minh"}
        statuses = {entry["model"]: labels[entry["status"]] for entry in audit["models"]}
        summary = []
        for row in rows:
            model = str(row.get(model_key, "—"))
            scores = {label: row.get(key) if key else None for label, key in metrics.items()}
            summary.append({"Model": model, **scores, "Đối chiếu": statuses.get(model, "Chưa xác minh")})
        render_metric_table(summary)

        with st.expander("Chi tiết lần chạy"):
            st.text(f"Run ID: {audit['run_id']}\nCSV: {audit['source']}")
            st.caption(f"Thời điểm UTC: {audit.get('created_at_utc') or 'không rõ'}")
            render_metric_table(rows)
            st.json(audit)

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
