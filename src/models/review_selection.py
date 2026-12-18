"""Deterministic, disk-backed selection of TRAIN review documents.

Deduplication uses normalized text within each game. SQLite bounds Python memory
while inspecting every source row; only selected documents are returned to the
encoder. Language is supplied by source metadata, never guessed from the text.
"""
from dataclasses import dataclass
import hashlib
from numbers import Integral
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata


@dataclass(frozen=True)
class ReviewCandidate:
    item: int
    text: str
    label: int | None = None
    language: str = "unknown"


def clean_review(text):
    """Normalize spacing; discard empty, URL-only and explicitly known boilerplate."""
    if not isinstance(text, str):
        raise ValueError("Review text must be a string")
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    if not text or not re.search(r"[^\W_]", text, re.UNICODE):
        return ""
    if re.fullmatch(r"(?:https?://\S+\s*)+", text, flags=re.IGNORECASE):
        return ""
    if text.casefold() in {"no review", "no review text", "review unavailable", "[deleted]", "[removed]"}:
        return ""
    return text


def select_reviews(records, *, max_reviews_per_item=4, selection="balanced",
                   selection_seed=42, clean_reviews=True):
    """Return selected candidates and an auditable count report.

    balanced round-robins source-language/explicit-label buckets, selecting the
    lowest seeded text hashes in each bucket. With the same rows it is invariant
    to input order. first preserves source order after optional cleaning/dedup.
    cap=None retains every eligible document. Balanced selection deduplicates;
    first deduplicates only when cleaning is enabled. first with cleaning disabled
    preserves legacy document selection.
    All rows are consumed (and the caller's TRAIN checks run) before encoding.
    """
    if selection not in ("first", "balanced"):
        raise ValueError("selection must be first or balanced")
    if max_reviews_per_item is not None and (isinstance(max_reviews_per_item, bool)
            or not isinstance(max_reviews_per_item, Integral) or max_reviews_per_item <= 0):
        raise ValueError("max_reviews_per_item must be a positive integer or None")
    if isinstance(selection_seed, bool) or not isinstance(selection_seed, Integral):
        raise ValueError("selection_seed must be an integer")
    if not isinstance(clean_reviews, bool):
        raise ValueError("clean_reviews must be boolean")
    stats = dict(reviews_available=0, reviews_filtered=0, duplicate_reviews_removed=0,
                 reviews_selected=0, reviews_skipped_by_cap=0, selection=selection,
                 selection_seed=int(selection_seed), selection_policy_version=1,
                 clean_reviews=clean_reviews, language_source="explicit metadata; missing=unknown")
    selected = []
    if selection == "first" and not clean_reviews:
        counts = {}
        languages, labels = {}, {}
        for row in records:
            if not isinstance(row, ReviewCandidate) or isinstance(row.item, bool) or not isinstance(row.item, Integral) or row.item < 0:
                raise ValueError("Selection expects ReviewCandidate records with nonnegative item indices")
            if not isinstance(row.text, str) or not row.text.strip():
                raise ValueError("Review text must be a nonblank string")
            if row.label is not None and (isinstance(row.label, bool) or row.label not in (0, 1)):
                raise ValueError("Review label must be explicit numeric 0/1 or None")
            if not isinstance(row.language, str) or len(row.language) > 64:
                raise ValueError("Review language must be a source language string of at most 64 characters")
            stats["reviews_available"] += 1
            if max_reviews_per_item is not None and counts.get(row.item, 0) >= max_reviews_per_item:
                stats["reviews_skipped_by_cap"] += 1
                continue
            language = row.language.strip().casefold() or "unknown"
            label = "unknown" if row.label is None else str(int(row.label))
            counts[row.item] = counts.get(row.item, 0) + 1
            languages[language] = languages.get(language, 0) + 1
            labels[label] = labels.get(label, 0) + 1
            selected.append(ReviewCandidate(int(row.item), row.text, row.label, language))
        stats.update(reviews_selected=len(selected), selected_languages=languages, selected_labels=labels)
        return selected, stats
    language_counts = {}
    label_counts = {}
    with tempfile.TemporaryDirectory(prefix="review_selection_") as tmp:
        db = sqlite3.connect(str(Path(tmp) / "reviews.sqlite"))
        open_cursors = []
        try:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("CREATE TABLE reviews (item INTEGER, digest TEXT, text TEXT, label TEXT, language TEXT, priority TEXT, canonical TEXT, position INTEGER, PRIMARY KEY(item,digest)) WITHOUT ROWID")
            for row in records:
                if not isinstance(row, ReviewCandidate):
                    raise ValueError("Selection expects ReviewCandidate records")
                if isinstance(row.item, bool) or not isinstance(row.item, Integral) or row.item < 0:
                    raise ValueError("Review item must be a nonnegative integer")
                if row.label is not None and (isinstance(row.label, bool) or row.label not in (0, 1)):
                    raise ValueError("Review label must be explicit numeric 0/1 or None")
                if not isinstance(row.language, str) or len(row.language) > 64:
                    raise ValueError("Review language must be a source language string of at most 64 characters")
                position = stats["reviews_available"]
                stats["reviews_available"] += 1
                text = clean_review(row.text) if clean_reviews else row.text
                if not isinstance(text, str):
                    raise ValueError("Review text must be a string")
                if not text.strip():
                    stats["reviews_filtered"] += 1
                    continue
                language = row.language.strip().casefold() or "unknown"
                label = "unknown" if row.label is None else str(int(row.label))
                digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                if not clean_reviews and selection == "first":
                    # Legacy mode intentionally keeps repeated documents.
                    digest += f":{position:020d}"
                priority = hashlib.sha256(f"{selection_seed}|{row.item}|{digest}".encode("utf-8")).hexdigest()
                canonical = language + "|" + label + "|" + hashlib.sha256(text.encode("utf-8")).hexdigest()
                sql = "INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(item,digest) DO UPDATE SET text=excluded.text,label=excluded.label,language=excluded.language,canonical=excluded.canonical WHERE excluded.canonical<reviews.canonical"
                if selection == "first":
                    sql = "INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,?,?,?)"
                db.execute(sql, (int(row.item), digest, text, label, language, priority, canonical, position))
                if stats["reviews_available"] % 10000 == 0:
                    db.commit()
            db.commit()
            unique = db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            stats["duplicate_reviews_removed"] = stats["reviews_available"] - stats["reviews_filtered"] - unique
            db.execute("CREATE INDEX review_sampling ON reviews(item,language,label,priority,digest)")
            items = db.execute("SELECT DISTINCT item FROM reviews ORDER BY item").fetchall()
            for (item,) in items:
                limit = max_reviews_per_item
                rows = []
                if selection == "first":
                    query = "SELECT text,label,language FROM reviews WHERE item=? ORDER BY position"
                    if limit is not None:
                        query += " LIMIT ?"
                        rows = list(db.execute(query, (item, int(limit))))
                    else:
                        rows = list(db.execute(query, (item,)))
                else:
                    buckets = db.execute("SELECT DISTINCT language,label FROM reviews WHERE item=? ORDER BY language,label", (item,)).fetchall()
                    buckets.sort(key=lambda bucket: hashlib.sha256(f"{selection_seed}|{item}|{bucket}".encode("utf-8")).hexdigest())
                    cursors = [iter(db.execute("SELECT text,label,language FROM reviews WHERE item=? AND language=? AND label=? ORDER BY priority,digest", (item, language, label))) for language, label in buckets]
                    open_cursors.extend(cursors)
                    while cursors and (limit is None or len(rows) < limit):
                        live = []
                        for cursor in cursors:
                            row = next(cursor, None)
                            if row is None:
                                continue
                            rows.append(row)
                            live.append(cursor)
                            if limit is not None and len(rows) >= limit:
                                break
                        cursors = live
                    for cursor in open_cursors:
                        cursor.close()
                    open_cursors.clear()
                for text, label, language in rows:
                    selected.append(ReviewCandidate(item, text, None if label == "unknown" else int(label), language))
                    language_counts[language] = language_counts.get(language, 0) + 1
                    label_counts[label] = label_counts.get(label, 0) + 1
            stats["reviews_selected"] = len(selected)
            stats["reviews_skipped_by_cap"] = unique - len(selected)
            stats["selected_languages"] = language_counts
            stats["selected_labels"] = label_counts
            return selected, stats
        finally:
            for cursor in open_cursors:
                cursor.close()
            db.close()
