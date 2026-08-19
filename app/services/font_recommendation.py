"""Explicit, validated LLM font suggestions."""

from __future__ import annotations

import json
import hashlib
import threading
from collections.abc import Mapping
from typing import Any

from app.services import llm, video
from app.services.font_preview import font_catalog, resolve_font_path
from app.services.model_provenance import (
    public_config_fingerprint,
    resolve_effective_model,
)

_CACHE: dict[tuple[str, ...], dict[str, str]] = {}
_CACHE_LOCK = threading.RLock()
_CACHE_MAX_SIZE = 128


class FontRecommendationError(ValueError):
    pass


def _normalize(value: str | None, limit: int) -> str:
    return " ".join(str(value or "").split()).strip()[:limit]


def _catalog_key(catalog: list[dict]) -> str:
    return json.dumps(catalog, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _catalog_version_key(catalog: list[dict]) -> str:
    """Include bundled font versions so replacing a file invalidates results."""
    versions = []
    for item in catalog:
        name = str(item.get("font_name") or "")
        try:
            stat = resolve_font_path(name).stat()
            versions.append((name, int(stat.st_mtime_ns), int(stat.st_size)))
        except Exception:
            # Keep an unreadable name in the key; validation will fail closed if
            # a model selects it rather than reusing a prior successful result.
            versions.append((name, "unreadable"))
    return json.dumps(versions, ensure_ascii=False, separators=(",", ":"))


def _parse_response(response: str) -> dict[str, str]:
    text = str(response or "").strip()
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise FontRecommendationError("model did not return valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"font_name", "reason"}:
        raise FontRecommendationError("model response must be {font_name,reason}")
    font_name = _normalize(payload.get("font_name"), 255)
    reason = _normalize(payload.get("reason"), 500)
    if not font_name or not reason:
        raise FontRecommendationError("model response must include a font and reason")
    return {"font_name": font_name, "reason": reason}


def _validate(payload: dict[str, str], catalog: list[dict], sample_text: str) -> dict[str, str]:
    names = {str(item.get("font_name")) for item in catalog}
    if payload["font_name"] not in names:
        raise FontRecommendationError("model selected an unavailable bundled font")
    try:
        path = resolve_font_path(payload["font_name"])
    except Exception as exc:
        raise FontRecommendationError("selected font is unreadable") from exc
    if sample_text and not video.subtitle_font_supports_text(
        str(path),
        sample_text,
        include_punctuation=True,
        fail_closed=True,
    ):
        raise FontRecommendationError("selected font does not support all script glyphs")
    return payload


def recommend_font(
    *,
    subject: str,
    script: str,
    language: str,
    app_config: Mapping[str, Any] | None = None,
    usage: list[dict] | None = None,
    catalog: list[dict] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Ask the active model for a suggestion and return only validated data."""
    catalog = catalog or font_catalog()
    identity = resolve_effective_model(app_config)
    if provenance is not None:
        provenance.update(
            {
                "provider": identity["provider"],
                "model": identity["model"],
            }
        )
    subject_key = _normalize(subject, 500)
    script_key = _normalize(script, 2000)
    language_key = _normalize(language, 64) or "auto"
    # Keep the prompt/cache bounded, but validate the complete relevant text.
    # Truncating here would let a recommendation pass when an omitted character
    # later appears in the actual subtitle script.
    validation_text = str(script or "").strip() or str(subject or "").strip()
    catalog_key = _catalog_key(catalog)
    catalog_version_key = _catalog_version_key(catalog)
    validation_hash = hashlib.sha256(validation_text.encode("utf-8")).hexdigest()
    cache_key = (
        subject_key,
        script_key,
        language_key,
        catalog_key,
        catalog_version_key,
        validation_hash,
        identity["provider"],
        identity["model"],
        public_config_fingerprint(app_config),
    )
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
    if cached is not None:
        if provenance is not None:
            provenance["used"] = False
        return dict(cached)

    prompt = (
        "Choose the best subtitle font from the catalog for the supplied video. "
        "Return ONLY strict JSON with exactly these keys: "
        '{"font_name":"exact catalog filename","reason":"brief explanation"}.\n\n'
        f"Subject: {subject_key}\nLanguage: {language_key}\nScript: {script_key}\n"
        f"Catalog: {catalog_key}"
    )
    if usage is None:
        response = llm._generate_response(prompt, app_config=app_config)
    else:
        response = llm._generate_response(
            prompt,
            app_config=app_config,
            usage=usage,
            usage_stage="font_recommendation",
        )
    if str(response).startswith("Error:"):
        raise FontRecommendationError(str(response).removeprefix("Error:").strip())
    result = _validate(_parse_response(response), catalog, validation_text)
    if provenance is not None:
        provenance["used"] = True
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX_SIZE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[cache_key] = dict(result)
    return result


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
