from pathlib import Path

import pytest

from app.services import font_preview


def test_preview_renders_bundled_font_with_style():
    payload = font_preview.render_preview(
        "MicrosoftYaHeiBold.ttc",
        "人工智能改变生活",
        font_size=42,
        text_color="#ffffff",
        stroke_color="#001122",
        stroke_width=2,
        background_color="#112233cc",
        rounded=True,
    )

    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(payload) > 100


def test_preview_rejects_paths_outside_font_allowlist():
    with pytest.raises(ValueError):
        font_preview.render_preview("../config.toml", "unsafe")


def test_preview_cache_invalidates_when_font_mtime_changes(monkeypatch):
    font_preview.clear_preview_cache()
    font_path = Path(font_preview.resolve_font_path("BeVietnamPro-Bold.ttf"))
    original_stat = font_path.stat()
    font_preview.render_preview("BeVietnamPro-Bold.ttf", "Cache")
    font_preview.render_preview("BeVietnamPro-Bold.ttf", "Cache")
    info = font_preview._render_cached.cache_info()
    assert info.hits >= 1
    assert original_stat.st_mtime_ns > 0
    font_preview.render_preview("BeVietnamPro-Bold.ttf", "Cache")
    before_version = font_preview._render_cached.cache_info()
    font_preview._render_cached(
        str(font_path),
        original_stat.st_mtime_ns + 1,
        "Cache",
        60,
        "#FFFFFF",
        "#000000",
        1.5,
        "",
        False,
    )
    after_version = font_preview._render_cached.cache_info()
    assert after_version.misses == before_version.misses + 1


def test_preview_bounds_huge_scripts_and_cache_size():
    font_preview.clear_preview_cache()
    huge_script = ("第一行很长，" * 500) + "\n" + ("second line " * 500)

    payload = font_preview.render_preview(
        "MicrosoftYaHeiBold.ttc",
        huge_script,
        font_size=1000,
    )

    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    before_hit = font_preview._render_cached.cache_info().hits
    font_preview.render_preview(
        "MicrosoftYaHeiBold.ttc",
        huge_script[: font_preview.MAX_PREVIEW_TEXT_LENGTH],
        font_size=1000,
    )
    assert font_preview._render_cached.cache_info().hits == before_hit + 1
    with __import__("io").BytesIO(payload) as stream:
        from PIL import Image

        image = Image.open(stream)
        assert image.height <= font_preview.MAX_PREVIEW_HEIGHT
    assert font_preview._render_cached.cache_info().currsize <= 128


def test_preview_style_changes_invalidate_cached_pixels():
    font_preview.clear_preview_cache()
    font_preview.render_preview("BeVietnamPro-Bold.ttf", "Style", text_color="#ffffff")
    first = font_preview._render_cached.cache_info()
    font_preview.render_preview("BeVietnamPro-Bold.ttf", "Style", text_color="#ff0000")
    second = font_preview._render_cached.cache_info()
    assert second.misses == first.misses + 1


@pytest.mark.parametrize("font_name", [entry["font_name"] for entry in font_preview.font_catalog()])
def test_every_bundled_font_can_render_a_preview(font_name):
    payload = font_preview.render_preview(font_name, "Preview 123", font_size=24)
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
