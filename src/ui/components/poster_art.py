"""Create small, self-contained illustrated posters for game cards."""

from __future__ import annotations

from colorsys import hsv_to_rgb
from hashlib import sha256
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont


_SIZE = (460, 215)
_GENRE_HUES = {
    "action": (0.00, 0.16),
    "rpg": (0.70, 0.94),
    "adventure": (0.38, 0.57),
    "strategy": (0.54, 0.72),
    "simulation": (0.20, 0.42),
    "default": (0.00, 1.00),
}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    pil_fonts = Path(__import__("PIL").__file__).parent / "fonts"
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(pil_fonts / filename), size)
    except OSError:
        return ImageFont.load_default()


def _rgb(hue: float, saturation: float, value: float) -> tuple[int, int, int]:
    return tuple(round(channel * 255) for channel in hsv_to_rgb(hue % 1.0, saturation, value))


def _palette(genres: tuple[str, ...], seed: int) -> tuple[tuple[int, int, int], ...]:
    labels = " ".join(genres).casefold()
    band = _GENRE_HUES["default"]
    for key in ("action", "rpg", "adventure", "strategy", "simulation"):
        if key in labels:
            band = _GENRE_HUES[key]
            break

    # Keep a loose genre mood, but give every title its own hue within it.
    fraction = ((seed >> 11) % 10000) / 9999
    hue = (band[0] + (band[1] - band[0]) * fraction) % 1.0
    variation = ((seed >> 27) % 13) / 100
    start = _rgb(hue, 0.78, 0.20 + variation)
    end = _rgb(hue + 0.055, 0.82, 0.48 + variation)
    accent = _rgb(hue + 0.43 + variation, 0.58, 1.0)
    return start, end, accent


def _wrap_title(title: str, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> list[str]:
    words = title.split() or ["Untitled game"]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= 420:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > 2:
        lines = lines[:2]
        while draw.textbbox((0, 0), lines[-1] + "…", font=font)[2] > 420 and lines[-1]:
            lines[-1] = lines[-1][:-1]
        lines[-1] = lines[-1].rstrip() + "…"
    return lines


def create_game_poster(item_id: str, title: str, genres: tuple[str, ...] = ()) -> Image.Image:
    """Return a deterministic, genre-colored poster without remote assets."""
    seed = int.from_bytes(sha256(f"{item_id}:{title}".encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    start, end, accent = _palette(genres, seed)
    width, height = _SIZE

    poster = Image.new("RGB", _SIZE)
    pixels = poster.load()
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(round(start[i] * (1 - t) + end[i] * t) for i in range(3))
        for x in range(width):
            pixels[x, y] = color

    # Layered abstract landscape and a luminous focal point.
    art = Image.new("RGBA", _SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(art, "RGBA")
    focal_x = 320 + rng.randint(-28, 28)
    focal_y = 94 + rng.randint(-15, 15)
    draw.ellipse((focal_x - 68, focal_y - 68, focal_x + 68, focal_y + 68), fill=(*accent, 45))
    draw.ellipse((focal_x - 42, focal_y - 42, focal_x + 42, focal_y + 42), outline=(*accent, 145), width=2)
    draw.ellipse((focal_x - 28, focal_y - 28, focal_x + 28, focal_y + 28), outline=(255, 255, 255, 70), width=1)

    variant = seed % 4
    if variant == 0:
        for offset in range(0, 260, 28):
            draw.arc((focal_x - offset, focal_y - offset, focal_x + offset, focal_y + offset), 190, 345, fill=(*accent, 65), width=2)
    elif variant == 1:
        for x in range(110, width, 38):
            draw.line((x, 8, x + rng.randint(-40, 40), 170), fill=(*accent, 48), width=rng.choice((1, 2, 3)))
    elif variant == 2:
        for offset in range(-120, width, 46):
            draw.polygon([(offset, 0), (offset + 12, 0), (offset + 190, height), (offset + 172, height)], fill=(*accent, 25))
    else:
        for _ in range(9):
            x, y = rng.randrange(120, width), rng.randrange(20, 165)
            radius = rng.randint(10, 36)
            draw.polygon([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)], outline=(*accent, 95), width=2)

    for layer in range(4):
        base_y = 135 + layer * 22
        points = [(0, height), (0, base_y)]
        x = 0
        while x < width:
            x += rng.randint(28, 62)
            points.append((min(width, x), base_y - rng.randint(8, 42)))
        points.extend([(width, height)])
        shade = max(0, 38 - layer * 5)
        draw.polygon(points, fill=(4 + shade, 10 + shade, 25 + shade, 115 + layer * 24))

    for _ in range(48):
        x, y = rng.randrange(width), rng.randrange(16, 170)
        radius = rng.choice((1, 1, 2))
        draw.ellipse((x, y, x + radius, y + radius), fill=(255, 255, 255, rng.randint(65, 170)))

    # A slanted accent stroke makes the cover read like a designed game key art.
    draw.polygon([(0, 0), (145, 0), (55, height), (0, height)], fill=(*accent, 22))
    poster = Image.alpha_composite(poster.convert("RGBA"), art)
    draw = ImageDraw.Draw(poster)

    small_font = _font(12, bold=True)
    title_font = _font(38, bold=True)
    detail_font = _font(10)
    genre_label = "  /  ".join(genres[:2]).upper() or "DISCOVER"
    draw.rounded_rectangle((20, 16, 245, 43), radius=9, fill=(*accent, 235))
    draw.text((30, 22), genre_label[:22], font=small_font, fill=(12, 17, 30, 255))

    lines = _wrap_title(title, draw, title_font)
    draw.rounded_rectangle((12, 69, 448, 180), radius=10, fill=(4, 8, 20, 145))
    title_y = 115 if len(lines) == 1 else 79
    for line in lines:
        draw.text((20, title_y + 3), line, font=title_font, fill=(0, 0, 0, 190))
        draw.text((18, title_y), line, font=title_font, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(8, 12, 25, 230))
        title_y += 43

    draw.rectangle((20, 183, 440, 184), fill=(*accent, 210))
    draw.text((21, 191), f"STEAM APP  {item_id}", font=detail_font, fill=(230, 237, 243, 230))
    draw.text((350, 191), "GAME PICK", font=detail_font, fill=(*accent, 255))
    return poster.convert("RGB")
