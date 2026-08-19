"""Safe, non-blocking subtitle font previews and recommendation catalog."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.utils import utils


# Font previews are rendered synchronously inside a Streamlit rerun.  Keep the
# input, number of wrapped lines, output dimensions, and retained pixel cache
# bounded so an API-sized script cannot turn a harmless preview into a large
# CPU/memory allocation.
MAX_PREVIEW_TEXT_LENGTH = 240
MAX_PREVIEW_LINES = 6
MAX_PREVIEW_HEIGHT = 480
MAX_PREVIEW_CACHE_SIZE = 128
MAX_PREVIEW_FONT_SIZE = 96
MAX_PREVIEW_STROKE_WIDTH = 20


def resolve_font_path(font_name: str) -> Path:
    """Resolve a bundled font while refusing traversal and outside paths."""
    requested = str(font_name or "").strip()
    if not requested or Path(requested).name != requested:
        raise ValueError("font must be a bundled font filename")
    if Path(requested).suffix.lower() not in {".ttf", ".ttc"}:
        raise ValueError("unsupported bundled font format")
    root = Path(utils.font_dir()).resolve()
    candidate = (root / requested).resolve()
    if root not in candidate.parents or not candidate.is_file():
        raise ValueError("font is not available in the bundled font directory")
    return candidate


def _text_lines(font: ImageFont.FreeTypeFont, text: str, max_width: int) -> list[str]:
    bounded_text = str(text or "")[:MAX_PREVIEW_TEXT_LENGTH]
    lines: list[str] = []
    for paragraph in bounded_text.splitlines()[:MAX_PREVIEW_LINES] or [""]:
        current = ""
        for char in paragraph or " ":
            candidate = current + char
            if current and font.getlength(candidate) > max_width:
                lines.append(current)
                if len(lines) >= MAX_PREVIEW_LINES:
                    return lines
                current = char
            else:
                current = candidate
        lines.append(current or " ")
        if len(lines) >= MAX_PREVIEW_LINES:
            return lines[:MAX_PREVIEW_LINES]
    return lines or [" "]


@lru_cache(maxsize=MAX_PREVIEW_CACHE_SIZE)
def _render_cached(
    font_path: str,
    mtime_ns: int,
    text: str,
    font_size: int,
    text_color: str,
    stroke_color: str,
    stroke_width: float,
    background_color: str,
    rounded: bool,
) -> bytes:
    # mtime_ns is intentionally part of the key so replacing a bundled font
    # invalidates old pixels without requiring a process restart.
    del mtime_ns
    font = ImageFont.truetype(
        font_path,
        min(MAX_PREVIEW_FONT_SIZE, max(8, int(font_size))),
    )
    canvas_width = 1100
    bounded_font_size = min(MAX_PREVIEW_FONT_SIZE, max(8, int(font_size)))
    bounded_stroke_width = min(
        MAX_PREVIEW_STROKE_WIDTH,
        max(0, int(stroke_width)),
    )
    padding_x = max(28, int(bounded_font_size * 0.75))
    padding_y = max(24, int(bounded_font_size * 0.55))
    lines = _text_lines(font, str(text or "")[:MAX_PREVIEW_TEXT_LENGTH], canvas_width - padding_x * 2)
    line_boxes = [font.getbbox(line, stroke_width=bounded_stroke_width) for line in lines]
    line_height = max(1, int(bounded_font_size * 1.3))
    max_renderable_lines = max(
        1,
        (MAX_PREVIEW_HEIGHT - padding_y * 2) // line_height,
    )
    if len(lines) > max_renderable_lines:
        lines = lines[:max_renderable_lines]
        last_line = lines[-1].rstrip()
        lines[-1] = (last_line[:-1] if len(last_line) > 1 else "") + "…"
        line_boxes = [
            font.getbbox(line, stroke_width=bounded_stroke_width) for line in lines
        ]
    content_height = line_height * len(lines)
    canvas_height = min(MAX_PREVIEW_HEIGHT, content_height + padding_y * 2)
    image = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if background_color:
        try:
            bg = background_color
            radius = max(10, int(bounded_font_size * 0.45)) if rounded else 0
            if radius:
                draw.rounded_rectangle(
                    (0, 0, canvas_width - 1, canvas_height - 1),
                    radius=radius,
                    fill=bg,
                )
            else:
                draw.rectangle(
                    (0, 0, canvas_width - 1, canvas_height - 1), fill=bg
                )
        except (TypeError, ValueError):
            # A malformed optional color must not take down the preview panel.
            pass
    y = padding_y
    for line, box in zip(lines, line_boxes):
        width = box[2] - box[0]
        x = max(0, (canvas_width - width) // 2 - box[0])
        draw.text(
            (x, y),
            line,
            font=font,
            fill=text_color,
            stroke_width=bounded_stroke_width,
            stroke_fill=stroke_color,
        )
        y += line_height
        if y >= canvas_height - padding_y:
            break

    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def render_preview(
    font_name: str,
    text: str,
    *,
    font_size: int = 60,
    text_color: str = "#FFFFFF",
    stroke_color: str = "#000000",
    stroke_width: float = 1.5,
    background_color: str = "",
    rounded: bool = False,
) -> bytes:
    """Render a preview; callers may catch errors to keep this UI enhancement optional."""
    font_path = resolve_font_path(font_name)
    stat = font_path.stat()
    raw_text = text if isinstance(text, str) else str(text or "")
    bounded_text = raw_text[:MAX_PREVIEW_TEXT_LENGTH].strip() or "Subtitle preview"
    return _render_cached(
        str(font_path),
        int(stat.st_mtime_ns),
        bounded_text,
        min(MAX_PREVIEW_FONT_SIZE, max(8, int(font_size))),
        str(text_color or "#FFFFFF"),
        str(stroke_color or "#000000"),
        float(stroke_width),
        str(background_color or ""),
        bool(rounded),
    )


def clear_preview_cache() -> None:
    _render_cached.cache_clear()


_FONT_METADATA = {
    "BeVietnamPro-Bold.ttf": {
        "family": "Be Vietnam Pro",
        "category": "sans-serif",
        "languages": ("Latin",),
        "notes": "Bold geometric lettering for short, high-contrast captions.",
    },
    "BeVietnamPro-Medium.ttf": {
        "family": "Be Vietnam Pro",
        "category": "sans-serif",
        "languages": ("Latin",),
        "notes": "Readable medium-weight captions with a modern neutral tone.",
    },
    "Charm-Bold.ttf": {
        "family": "Charm",
        "category": "script",
        "languages": ("Latin",),
        "notes": "Decorative handwritten style for playful or celebratory topics.",
    },
    "Charm-Regular.ttf": {
        "family": "Charm",
        "category": "script",
        "languages": ("Latin",),
        "notes": "Light handwritten style when the video needs a personal feel.",
    },
    "MicrosoftYaHeiBold.ttc": {
        "family": "Microsoft YaHei",
        "category": "sans-serif",
        "languages": ("Chinese", "Latin"),
        "notes": "Strong Chinese coverage and clear strokes for educational captions.",
    },
    "MicrosoftYaHeiNormal.ttc": {
        "family": "Microsoft YaHei",
        "category": "sans-serif",
        "languages": ("Chinese", "Latin"),
        "notes": "Balanced Chinese and Latin caption weight for general subjects.",
    },
    "STHeitiLight.ttc": {
        "family": "ST Heiti",
        "category": "sans-serif",
        "languages": ("Chinese", "Latin"),
        "notes": "Light Chinese system style for a refined, airy caption treatment.",
    },
    "STHeitiMedium.ttc": {
        "family": "ST Heiti",
        "category": "sans-serif",
        "languages": ("Chinese", "Latin"),
        "notes": "Medium Chinese system style with dependable subtitle legibility.",
    },
    "UTM Kabel KT.ttf": {
        "family": "UTM Kabel",
        "category": "display",
        "languages": ("Latin",),
        "notes": "Display lettering suited to energetic title-like captions.",
    },
}


def font_catalog(font_names: list[str] | tuple[str, ...] | None = None) -> list[dict]:
    """Return deterministic, non-secret metadata for currently installed fonts."""
    names = sorted(font_names or [p.name for p in Path(utils.font_dir()).iterdir() if p.suffix.lower() in {".ttf", ".ttc"}])
    catalog = []
    for name in names:
        metadata = _FONT_METADATA.get(
            name,
            {
                "family": Path(name).stem,
                "category": "unknown",
                "languages": ("unknown",),
                "notes": "Bundled font; inspect the preview before use.",
            },
        )
        catalog.append({"font_name": name, **metadata})
    return catalog
