"""Secret-free model identity and task usage helpers."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from typing import Any

from app.config import config
from app.models.llm_provider import DEFAULT_LLM_PROVIDER_ID, get_llm_provider


def normalize_model_identity(value: Any) -> dict[str, str] | None:
    """Normalize the tiny provider/model payload allowed across task queues."""
    if not isinstance(value, Mapping):
        return None
    provider = str(value.get("provider") or "").strip().lower()
    model = str(value.get("model") or "").strip()
    if not provider or not model or len(provider) > 128 or len(model) > 256:
        return None
    return {"provider": provider, "model": model}


def normalize_font_recommendation_metadata(value: Any) -> dict[str, Any] | None:
    """Normalize trusted, ephemeral WebUI recommendation provenance.

    This is deliberately separate from ``VideoParams``.  API/Redis payloads
    can carry only normal task parameters and the frozen LLM identity; the
    WebUI worker may pass this small in-memory proof of a recommendation call.
    The reason is UI-only and is intentionally not propagated to task state or
    artifacts.
    """
    if not isinstance(value, Mapping):
        return None
    font_name = str(value.get("font_name") or "").strip()
    provider = str(value.get("provider") or "").strip().lower()
    model = str(value.get("model") or "").strip()
    if (
        not font_name
        or not provider
        or not model
        or len(font_name) > 255
        or len(provider) > 128
        or len(model) > 256
    ):
        return None
    return {
        "font_name": font_name,
        "provider": provider,
        "model": model,
        "used": bool(value.get("used", True)),
    }


def resolve_effective_model(app_config: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Return the provider and exact model selected by runtime configuration.

    This deliberately reads only public registry/configuration fields. API keys,
    base URLs and provider-specific secrets are never returned.
    """
    runtime_config = app_config if app_config is not None else config.app
    provider_id = str(
        runtime_config.get("llm_provider", DEFAULT_LLM_PROVIDER_ID)
        or DEFAULT_LLM_PROVIDER_ID
    ).strip().lower()
    provider = get_llm_provider(provider_id)
    if provider is None:
        return {
            "provider": provider_id or DEFAULT_LLM_PROVIDER_ID,
            "model": str(runtime_config.get(f"{provider_id}_model_name", "") or "").strip(),
        }
    configured_model = runtime_config.get(provider.config_key("model_name"), "")
    return {
        "provider": provider.provider_id,
        "model": provider.resolve_model_name(configured_model),
    }


def runtime_config_for_model_identity(
    app_config: Mapping[str, Any] | None = None,
    frozen_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Use current credentials/endpoints while pinning only provider and model."""
    runtime_config = dict(app_config if app_config is not None else config.app)
    identity = normalize_model_identity(frozen_identity)
    if identity is None:
        return runtime_config
    runtime_config["llm_provider"] = identity["provider"]
    runtime_config[f"{identity['provider']}_model_name"] = identity["model"]
    return runtime_config


def resolve_tts_identity(voice_name: str | None) -> dict[str, str]:
    """Resolve the actual TTS provider/model ID without reading credentials."""
    # Import lazily to avoid making the provenance helper part of voice's import
    # cycle while still sharing the canonical voice parsing rules.
    from app.services import voice

    raw_voice = str(voice_name or "").strip()
    if voice.is_no_voice(raw_voice):
        return {"provider": "no-voice", "model": "silent-audio"}
    if voice.is_azure_v2_voice(raw_voice):
        return {"provider": "azure-tts-v2", "model": "azure-speech"}
    if voice.is_siliconflow_voice(raw_voice):
        parts = raw_voice.split(":")
        return {"provider": "siliconflow", "model": parts[1].strip() if len(parts) > 1 else ""}
    if voice.is_gemini_voice(raw_voice):
        return {"provider": "gemini-tts", "model": "gemini-2.5-flash-preview-tts"}
    if voice.is_mimo_voice(raw_voice):
        return {
            "provider": "mimo-tts",
            "model": str(config.app.get("mimo_tts_model_name", "") or "mimo-v2.5-tts"),
        }
    if voice.is_minimax_voice(raw_voice):
        return {
            "provider": "minimax-tts",
            "model": str(config.minimax_tts.get("model_id", "") or "speech-2.8-hd"),
        }
    if voice.is_elevenlabs_voice(raw_voice):
        return {
            "provider": "elevenlabs-tts",
            "model": str(config.elevenlabs.get("model_id", "") or "eleven_multilingual_v2"),
        }
    if voice.is_chatterbox_voice(raw_voice):
        return {
            "provider": "chatterbox-tts",
            "model": str(config.chatterbox.get("model_id", "") or "chatterbox"),
        }
    return {"provider": "azure-tts-v1", "model": "edge-tts"}


def normalize_tts_settings(value: Any) -> dict[str, Any] | None:
    """Normalize the small, secret-free TTS settings carried by a task.

    This is intentionally a whitelist rather than a config snapshot.  A queued
    task may retain synthesis choices, but never credentials, endpoints, or
    arbitrary provider configuration.
    """
    if not isinstance(value, Mapping):
        return None
    allowed = {
        "voice_name",
        "model",
        "voice_rate",
        "style_prompt",
        "pitch",
        "sample_rate",
        "bitrate",
        "channel",
        "audio_format",
    }
    result: dict[str, Any] = {}
    for key in allowed:
        if key not in value:
            continue
        item = value[key]
        if key in {"voice_name", "model", "style_prompt", "audio_format"}:
            item = str(item or "")
            if len(item) > (8000 if key == "style_prompt" else 256):
                continue
        elif key == "voice_rate":
            try:
                item = float(item)
            except (TypeError, ValueError):
                continue
        else:
            try:
                item = int(item)
            except (TypeError, ValueError):
                continue
        result[key] = item
    return result or None


def resolve_effective_tts(
    voice_name: str | None,
    *,
    voice_rate: Any = 1.0,
    voice_volume: Any = 1.0,
    app_config: Mapping[str, Any] | None = None,
    provider_configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve TTS identity and synthesis settings without retaining secrets."""
    # Loudness is applied during final mixing and remains on the immutable task
    # params. It is intentionally excluded from the narration synthesis cache.
    del voice_volume
    app_values = app_config if app_config is not None else config.app
    sections = provider_configs or {
        "app": app_values,
        "minimax_tts": config.minimax_tts,
        "elevenlabs": config.elevenlabs,
        "chatterbox": config.chatterbox,
    }
    identity = resolve_tts_identity_from_config(voice_name, app_values, sections)
    settings: dict[str, Any] = {
        "voice_name": str(voice_name or ""),
        "model": identity["model"],
        "voice_rate": float(voice_rate or 1.0),
    }
    provider = identity["provider"]
    if provider == "mimo-tts":
        settings["style_prompt"] = str(
            app_values.get("mimo_tts_style_prompt", "")
            or "请用自然、清晰、适合短视频旁白的语气朗读。"
        )
    elif provider == "minimax-tts":
        source = sections.get("minimax_tts", {})
        for key, default in (
            ("pitch", 0),
            ("sample_rate", 32000),
            ("bitrate", 128000),
            ("channel", 1),
        ):
            try:
                settings[key] = int(source.get(key, default) or default)
            except (TypeError, ValueError):
                settings[key] = default
        settings["audio_format"] = str(source.get("audio_format", "mp3") or "mp3")
    return identity, normalize_tts_settings(settings) or settings


def resolve_tts_identity_from_config(
    voice_name: str | None,
    app_values: Mapping[str, Any],
    sections: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """Resolve provider/model using submission-time config, not worker config."""
    from app.services import voice

    raw_voice = str(voice_name or "").strip()
    if voice.is_no_voice(raw_voice):
        return {"provider": "no-voice", "model": "silent-audio"}
    if voice.is_mimo_voice(raw_voice):
        return {"provider": "mimo-tts", "model": str(app_values.get("mimo_tts_model_name", "") or "mimo-v2.5-tts")}
    if voice.is_minimax_voice(raw_voice):
        return {"provider": "minimax-tts", "model": str(sections.get("minimax_tts", {}).get("model_id", "") or "speech-2.8-hd")}
    if voice.is_elevenlabs_voice(raw_voice):
        return {"provider": "elevenlabs-tts", "model": str(sections.get("elevenlabs", {}).get("model_id", "") or "eleven_multilingual_v2")}
    if voice.is_chatterbox_voice(raw_voice):
        return {"provider": "chatterbox-tts", "model": str(sections.get("chatterbox", {}).get("model_id", "") or "chatterbox")}
    return resolve_tts_identity(raw_voice)


def add_model_usage(
    collector: list[dict[str, Any]] | None,
    *,
    stage: str,
    provider: str,
    model: str,
    used: bool = True,
) -> None:
    """Append a normalized, non-secret usage record to a task-local collector."""
    if collector is None:
        return
    record = {
        "stage": str(stage),
        "provider": str(provider),
        "model": str(model),
        "used": bool(used),
    }
    if record not in collector:
        collector.append(record)


def sanitize_model_usage(value: Any) -> list[dict[str, Any]]:
    """Keep only the stable public usage schema for state/artifact persistence."""
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        stage = str(item.get("stage") or "").strip()
        provider = str(item.get("provider") or "").strip()
        model = str(item.get("model") or "").strip()
        if not stage or not provider or not model:
            continue
        result.append(
            {
                "stage": stage[:64],
                "provider": provider[:128],
                "model": model[:256],
                "used": bool(item.get("used", True)),
            }
        )
    return result


def public_config_fingerprint(app_config: Mapping[str, Any] | None = None) -> str:
    """Hash non-secret runtime settings for ephemeral cache invalidation only."""
    runtime_config = app_config if app_config is not None else config.app
    public_values = {
        str(key): value
        for key, value in runtime_config.items()
        if not any(token in str(key).lower() for token in ("key", "token", "secret", "password"))
    }
    encoded = json.dumps(public_values, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
