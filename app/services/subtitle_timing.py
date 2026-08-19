"""Portable narration timing sidecars for subtitle regeneration and animation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import timedelta
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from app.services import task_artifacts


TIMING_FORMAT_VERSION = 1


@dataclass(frozen=True)
class TimedToken:
    start: float
    end: float
    text: str


@dataclass
class PortableSubMaker:
    """Small SubMaker-compatible object reconstructed from a persisted timeline."""

    cues: list[Any] = field(default_factory=list)
    subs: list[str] = field(default_factory=list)
    offset: list[tuple[int, int]] = field(default_factory=list)


def _seconds(value: Any) -> float:
    if hasattr(value, "total_seconds"):
        value = value.total_seconds()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("subtitle timing must be finite")
    return result


def normalize_tokens(tokens: Iterable[TimedToken | dict[str, Any]]) -> list[TimedToken]:
    normalized: list[TimedToken] = []
    previous_start = 0.0
    for item in tokens:
        if isinstance(item, TimedToken):
            start, end, text = item.start, item.end, item.text
        else:
            start, end, text = item.get("start"), item.get("end"), item.get("text")
        start = max(0.0, _seconds(start))
        end = max(start, _seconds(end))
        text = str(text or "")
        if not text or end <= start:
            continue
        # Overlapping speech cues are legal, but start times must never move backwards
        # because downstream SRT and animation renderers assume monotonic ordering.
        start = max(start, previous_start)
        end = max(end, start + 0.001)
        normalized.append(TimedToken(start=start, end=end, text=text))
        previous_start = start
    return normalized


def tokens_from_sub_maker(sub_maker: Any) -> list[TimedToken]:
    if sub_maker is None:
        return []
    cues = getattr(sub_maker, "cues", None) or []
    if cues:
        return normalize_tokens(
            TimedToken(
                start=_seconds(cue.start),
                end=_seconds(cue.end),
                text=unescape(str(cue.content or "")),
            )
            for cue in cues
        )

    tokens = []
    for offsets, text in zip(
        getattr(sub_maker, "offset", None) or [],
        getattr(sub_maker, "subs", None) or [],
    ):
        start, end = offsets
        tokens.append(
            TimedToken(
                start=float(start) / 10_000_000,
                end=float(end) / 10_000_000,
                text=unescape(str(text or "")),
            )
        )
    return normalize_tokens(tokens)


def write_timing_file(file_path: str | Path, tokens: Iterable[TimedToken]) -> str:
    normalized = normalize_tokens(tokens)
    if not normalized:
        return ""
    target = Path(file_path)
    task_artifacts.write_json_atomic(
        target,
        {
            "version": TIMING_FORMAT_VERSION,
            "tokens": [
                {"start": token.start, "end": token.end, "text": token.text}
                for token in normalized
            ],
        },
    )
    return str(target)


def load_timing_file(file_path: str | Path) -> list[TimedToken]:
    try:
        with Path(file_path).open("r", encoding="utf-8") as timing_file:
            payload = json.load(timing_file)
        if not isinstance(payload, dict) or payload.get("version") != TIMING_FORMAT_VERSION:
            return []
        return normalize_tokens(payload.get("tokens") or [])
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return []


def sub_maker_from_tokens(tokens: Iterable[TimedToken]) -> PortableSubMaker | None:
    normalized = normalize_tokens(tokens)
    if not normalized:
        return None
    result = PortableSubMaker()
    for token in normalized:
        result.cues.append(
            SimpleNamespace(
                start=timedelta(seconds=token.start),
                end=timedelta(seconds=token.end),
                content=token.text,
            )
        )
        result.subs.append(token.text)
        result.offset.append(
            (int(token.start * 10_000_000), int(token.end * 10_000_000))
        )
    return result
