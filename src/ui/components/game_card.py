from base64 import b64encode
from html import escape
from io import BytesIO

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


def _game_info(game_id: str, title: str, genres: tuple[str, ...], price: str,
               score: float | None = None) -> str:
    genre_text = escape(", ".join(genres) or "N/A")
    details = f"ID: {escape(game_id)}"
    if score is not None:
        details += f" · Điểm phù hợp: {score:.4f}"
    return (
        f'<div class="game-info"><div class="game-title" title="{escape(title)}">{escape(title)}</div>'
        f'<div class="game-price">Giá: {escape(price)}</div>'
        f'<div class="game-meta" title="{genre_text}">Thể loại: {genre_text}</div>'
        f'<div class="game-meta" title="{details}">{details}</div></div>'
    )


def _recommendation_info(result: RecommendationResult, currency: str | None) -> str:
    return _game_info(result.game_id, result.title, result.genres,
                      format_price(result.price, currency), result.predicted_score)


def render_comparison_card(result: RecommendationResult, *, price_currency: str | None = "USD") -> None:
    poster = create_game_poster(result.game_id, result.title, result.genres)
    poster.thumbnail((240, 112))
    buffer = BytesIO()
    poster.save(buffer, format="PNG")
    source = b64encode(buffer.getvalue()).decode("ascii")
    st.html(
        f'<article class="compare-card"><div class="compare-art">'
        f'<img src="data:image/png;base64,{source}" alt="">'
        f'<span class="badge-rank">#{result.rank}</span></div>'
        f'{_recommendation_info(result, price_currency)}</article>'
    )


def render_recommendation_card(result: RecommendationResult, *, price_currency: str | None = "USD") -> None:
    col_img, col_info = st.columns([1, 2.5])
    with col_img:
        _render_poster(result.game_id, result.title, result.genres)
    with col_info:
        st.html(f'<span class="badge-rank">#{result.rank}</span>'
                + _recommendation_info(result, price_currency))
    st.divider()


def render_game_card(game: GameItem, *, price_currency: str | None = "USD") -> None:
    col_img, col_info = st.columns([1, 2.5])
    with col_img:
        _render_poster(game.item_id, game.title, game.genres)
    with col_info:
        st.html(_game_info(game.item_id, game.title, game.genres, format_price(game.price, price_currency)))
    st.divider()
