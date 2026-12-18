from collections.abc import Callable

import streamlit as st

from src.ui.service_protocol import UIRecommendationService


def render_fallback_control(
    widget: Callable[..., bool],
    label: str,
    *,
    service: UIRecommendationService,
    key: str,
    help: str | None = None,
) -> None:
    def update_policy() -> None:
        if service.is_ready:
            service.allow_cold_start_fallback = st.session_state[key]

    # Widget callbacks run before either tab renders. Each tab reads the policy
    # from its session's Service before Streamlit creates its widget.
    st.session_state[key] = service.allow_cold_start_fallback
    widget(label, key=key, on_change=update_policy, disabled=not service.is_ready, help=help)
