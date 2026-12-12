import streamlit as st

from src.contracts.dto import GameItem, RecommendationResult
from src.ui.components.poster_art import create_game_poster


def _render_poster(game_id: str, title: str, genres: tuple[str, ...]) -> None:
    poster = create_game_poster(game_id, title, genres)
    st.image(poster, use_container_width=True)


def format_price(price: float | None, currency: str | None = "USD") -> str:
    if price is None:
        return "N/A"
    if currency == "USD":
        return f"${price:.2f}"
    return f"{price:.2f} {currency}" if currency else f"{price:.2f}"


def render_recommendation_card(result: RecommendationResult, *, price_currency: str | None = "USD") -> None:
    genres_str = ", ".join(result.genres) if result.genres else "N/A"
    price_str = f"Giá: {format_price(result.price, price_currency)}"

    col_img, col_info = st.columns([1, 2.5])
    with col_img:
        _render_poster(result.game_id, result.title, result.genres)

    with col_info:
        st.markdown(
            f'<span class="badge-rank">#{result.rank}</span> '
            f'<strong style="font-size: 1.15rem; color: #e6edf3; margin-left: 6px;">{result.title}</strong>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="meta-text">'
            f'ID: <code>{result.game_id}</code> | Studio: {result.developer}<br>'
            f'The loai: {genres_str}<br>'
            f'<strong>{price_str}</strong> | Diem phu hop: <code>{result.predicted_score:.4f}</code>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('<hr style="border-color: #2c3542; margin: 8px 0 16px 0;">', unsafe_allow_html=True)


def render_game_card(game: GameItem, *, price_currency: str | None = "USD") -> None:
    genres_str = ", ".join(game.genres) if game.genres else "N/A"
    price_str = f"Giá: {format_price(game.price, price_currency)}"

    col_img, col_info = st.columns([1, 2.5])
    with col_img:
        _render_poster(game.item_id, game.title, game.genres)

    with col_info:
        st.markdown(
            f'<strong style="font-size: 1.15rem; color: #e6edf3;">{game.title}</strong>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="meta-text">'
            f'ID: <code>{game.item_id}</code> | Studio: {game.developer}<br>'
            f'The loai: {genres_str}<br>'
            f'<strong>{price_str}</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('<hr style="border-color: #2c3542; margin: 8px 0 16px 0;">', unsafe_allow_html=True)
