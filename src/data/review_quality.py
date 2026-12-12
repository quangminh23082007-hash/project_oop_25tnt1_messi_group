"""Bộ lọc và đánh giá chất lượng review text (opt-in, tương thích Contracts v1)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict, Optional, Union

from src.contracts.exceptions import InvalidParameterError
from src.data.parsing import is_missing

_BBCODE_RE = re.compile(r"\[/?[a-zA-Z0-9*]+(?:=[^\]]*)?\]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

REJECTION_REASONS = (
    "blank",
    "low_playtime",
    "low_helpfulness",
    "too_short",
    "too_few_words",
    "low_alpha_ratio",
    "repeated_chars",
)


def _check_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise InvalidParameterError(f"{name} phải là số nguyên >= 0, nhận {value!r}.")
    return int(value)


def _check_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise InvalidParameterError(f"{name} phải là số thực hữu hạn >= 0, nhận {value!r}.")
    return float(value)


@dataclass(frozen=True)
class ReviewQualityConfig:
    """Cấu hình lọc nhiễu và làm sạch review text (mặc định giữ nguyên dữ liệu gốc)."""

    min_chars: int = 1
    min_words: int = 1
    min_alpha_ratio: float = 0.0
    max_repeated_char_run: int = 0
    min_playtime: float = 0.0
    min_helpfulness: float = 0.0
    strip_urls_and_bbcode: bool = False
    normalize_whitespace: bool = False
    max_chars: Optional[int] = None

    def __post_init__(self) -> None:
        _check_nonneg_int(self.min_chars, "min_chars")
        _check_nonneg_int(self.min_words, "min_words")
        alpha = _check_nonneg_float(self.min_alpha_ratio, "min_alpha_ratio")
        if alpha > 1.0:
            raise InvalidParameterError(f"min_alpha_ratio phải nằm trong [0.0, 1.0], nhận {self.min_alpha_ratio!r}.")
        _check_nonneg_int(self.max_repeated_char_run, "max_repeated_char_run")
        _check_nonneg_float(self.min_playtime, "min_playtime")
        _check_nonneg_float(self.min_helpfulness, "min_helpfulness")
        for flag in ("strip_urls_and_bbcode", "normalize_whitespace"):
            if not isinstance(getattr(self, flag), bool):
                raise InvalidParameterError(f"{flag} phải là bool.")
        if self.max_chars is not None:
            limit = _check_nonneg_int(self.max_chars, "max_chars")
            if limit == 0:
                raise InvalidParameterError("max_chars phải > 0 hoặc None.")

    @classmethod
    def standard(cls) -> "ReviewQualityConfig":
        """Preset cân bằng: bỏ spam/emoji/quá ngắn nhưng giữ độ phủ game cho TextBPR."""
        return cls(
            min_chars=15,
            min_words=3,
            min_alpha_ratio=0.45,
            max_repeated_char_run=8,
            min_playtime=0.5,
            strip_urls_and_bbcode=True,
            normalize_whitespace=True,
        )

    @classmethod
    def strict(cls) -> "ReviewQualityConfig":
        """Preset chặt: ưu tiên review chi tiết, người chơi nhiều giờ."""
        return cls(
            min_chars=30,
            min_words=6,
            min_alpha_ratio=0.55,
            max_repeated_char_run=6,
            min_playtime=1.0,
            strip_urls_and_bbcode=True,
            normalize_whitespace=True,
        )


@dataclass(frozen=True)
class ReviewDecision:
    """Kết quả đánh giá một dòng review."""

    text: Optional[str]
    reason: Optional[str]
    quality_score: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.text is not None and self.reason is None


class ReviewQualityStats:
    """Bộ đếm thống kê số review giữ lại và lý do bị loại."""

    def __init__(self) -> None:
        self.evaluated = 0
        self.accepted = 0
        self.rejected: Counter[str] = Counter()

    def record(self, decision: ReviewDecision) -> None:
        self.evaluated += 1
        if decision.accepted:
            self.accepted += 1
        elif decision.reason:
            self.rejected[decision.reason] += 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "evaluated": self.evaluated,
            "accepted": self.accepted,
            "rejected_total": sum(self.rejected.values()),
            "rejected_by_reason": {reason: int(self.rejected[reason]) for reason in REJECTION_REASONS if self.rejected[reason]},
        }


def _has_repeated_run(text: str, threshold: int) -> bool:
    if threshold <= 1:
        return False
    prev = ""
    run = 0
    for ch in text:
        if ch.isspace():
            prev = ""
            run = 0
            continue
        if ch == prev:
            run += 1
            if run >= threshold:
                return True
        else:
            prev = ch
            run = 1
    return False


def _quality_score(text: str, alpha_ratio: float, playtime: float, helpfulness: float) -> float:
    """Điểm xếp hạng tương đối để chọn review tốt nhất khi dedup."""
    word_count = len(text.split())
    length_term = math.log1p(min(word_count, 200))
    playtime_term = 0.5 * math.log1p(max(0.0, playtime))
    helpful_term = 0.5 * math.log1p(max(0.0, helpfulness))
    return round(length_term + alpha_ratio + playtime_term + helpful_term, 6)


class ReviewQualityFilter:
    """Đánh giá và làm sạch nội dung review theo ReviewQualityConfig."""

    def __init__(self, config: Optional[ReviewQualityConfig] = None) -> None:
        if config is not None and not isinstance(config, ReviewQualityConfig):
            raise InvalidParameterError("config phải là ReviewQualityConfig.")
        self._config = config if config is not None else ReviewQualityConfig()

    @property
    def config(self) -> ReviewQualityConfig:
        return self._config

    def clean(self, value: object) -> Optional[str]:
        """Làm sạch text theo cấu hình; trả về None nếu thiếu hoặc rỗng."""
        if is_missing(value) or not isinstance(value, str):
            return None
        text = value
        if self._config.strip_urls_and_bbcode:
            text = _BBCODE_RE.sub(" ", text)
            text = _URL_RE.sub(" ", text)
        if self._config.normalize_whitespace:
            text = _WHITESPACE_RE.sub(" ", text).strip()
        if not text.strip():
            return None
        if self._config.max_chars is not None and len(text) > self._config.max_chars:
            text = text[: self._config.max_chars].rstrip()
            if not text.strip():
                return None
        return text

    def evaluate(
        self,
        value: object,
        *,
        playtime: Optional[float] = None,
        helpfulness: Optional[float] = None,
    ) -> ReviewDecision:
        """Kiểm tra chất lượng một review và trả về ReviewDecision."""
        text = self.clean(value)
        if text is None:
            return ReviewDecision(text=None, reason="blank")

        if playtime is not None and playtime < self._config.min_playtime:
            return ReviewDecision(text=None, reason="low_playtime")
        if helpfulness is not None and helpfulness < self._config.min_helpfulness:
            return ReviewDecision(text=None, reason="low_helpfulness")

        non_ws = [ch for ch in text if not ch.isspace()]
        if len(non_ws) < self._config.min_chars:
            return ReviewDecision(text=None, reason="too_short")

        words = text.split()
        if len(words) < self._config.min_words:
            return ReviewDecision(text=None, reason="too_few_words")

        alpha_ratio = sum(1 for ch in non_ws if ch.isalpha()) / len(non_ws)
        if alpha_ratio < self._config.min_alpha_ratio:
            return ReviewDecision(text=None, reason="low_alpha_ratio")

        if self._config.max_repeated_char_run > 0 and _has_repeated_run(text, self._config.max_repeated_char_run):
            return ReviewDecision(text=None, reason="repeated_chars")

        return ReviewDecision(
            text=text,
            reason=None,
            quality_score=_quality_score(
                text,
                alpha_ratio,
                0.0 if playtime is None else playtime,
                0.0 if helpfulness is None else helpfulness,
            ),
        )


def resolve_review_filter(
    review_filter: Optional[Union["ReviewQualityFilter", ReviewQualityConfig]],
) -> Optional["ReviewQualityFilter"]:
    """Chuẩn hóa ReviewQualityConfig hoặc ReviewQualityFilter về ReviewQualityFilter (hoặc None)."""
    if review_filter is None:
        return None
    if isinstance(review_filter, ReviewQualityFilter):
        return review_filter
    if isinstance(review_filter, ReviewQualityConfig):
        return ReviewQualityFilter(review_filter)
    raise InvalidParameterError(
        f"review_filter phải là ReviewQualityFilter, ReviewQualityConfig hoặc None, nhận {type(review_filter).__name__}."
    )


__all__ = [
    "REJECTION_REASONS",
    "ReviewDecision",
    "ReviewQualityConfig",
    "ReviewQualityFilter",
    "ReviewQualityStats",
    "resolve_review_filter",
]
