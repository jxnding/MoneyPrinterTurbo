import json
import os.path
import re
import unicodedata
from timeit import default_timer as timer

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None
from loguru import logger

from app.config import config
from app.utils import utils

model_size = config.whisper.get("model_size", "large-v3")
device = config.whisper.get("device", "cpu")
compute_type = config.whisper.get("compute_type", "int8")
initial_prompt = config.whisper.get("initial_prompt", "") or None
model = None


_SEGMENT_MODES = {"sentence", "auto", "words", "characters"}


def _parse_srt_timestamp(value: str) -> float:
    """Parse an SRT timestamp, accepting the tuple shape used by MoviePy."""
    match = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)", str(value or ""))
    if not match:
        return 0.0
    hours, minutes, seconds, milliseconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(
        milliseconds.ljust(3, "0")[:3]
    ) / 1000


def _format_srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def _srt_item_times(item) -> tuple[float, float]:
    if len(item) >= 2 and isinstance(item[1], str):
        parts = item[1].split(" --> ", 1)
        if len(parts) == 2:
            return _parse_srt_timestamp(parts[0]), _parse_srt_timestamp(parts[1])
    if len(item) >= 1 and isinstance(item[0], (tuple, list)):
        start, end = item[0][:2]
        return float(start), float(end)
    return 0.0, 0.0


def _srt_item_text(item) -> str:
    if len(item) >= 3 and isinstance(item[2], str):
        return item[2].rstrip("\r\n")
    if len(item) >= 2 and isinstance(item[1], str) and " --> " not in item[1]:
        return item[1].rstrip("\r\n")
    return ""


def _is_punctuation_unit(value: str) -> bool:
    """Return whether a grapheme/token contains punctuation and no visible glyph."""
    categories = [
        unicodedata.category(char)
        for char in value
        if not unicodedata.category(char).startswith(("M", "C"))
    ]
    return bool(categories) and all(category.startswith("P") for category in categories)


def _is_opening_punctuation(value: str, text: str, start: int) -> bool:
    visible = [
        char
        for char in value
        if not unicodedata.category(char).startswith(("M", "C"))
    ]
    if visible and all(
        unicodedata.category(char) in {"Ps", "Pi"} for char in visible
    ):
        return True
    # Straight quotes are context-sensitive in Unicode. Treat one after
    # whitespace (or at the beginning) as an opener; otherwise it closes the
    # preceding unit.
    if visible and all(char in {'"', "'"} for char in visible):
        return start == 0 or text[start - 1].isspace()
    return False


def _attach_punctuation_spans(
    text: str, spans: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """Attach punctuation to a neighboring visible unit without reordering text."""
    grouped: list[tuple[int, int, str]] = []
    pending_start: int | None = None
    pending_end: int | None = None
    for start, end, value in spans:
        if _is_punctuation_unit(value):
            if pending_start is not None:
                pending_end = end
                continue
            if _is_opening_punctuation(value, text, start):
                pending_start = start if pending_start is None else pending_start
                pending_end = end
            elif grouped:
                previous_start, _, _ = grouped[-1]
                grouped[-1] = (
                    previous_start,
                    end,
                    text[previous_start:end],
                )
            else:
                pending_start = start if pending_start is None else pending_start
                pending_end = end
            continue

        group_start = pending_start if pending_start is not None else start
        grouped.append((group_start, end, text[group_start:end]))
        pending_start = None
        pending_end = None

    if pending_start is not None:
        if grouped:
            previous_start, _, _ = grouped[-1]
            grouped[-1] = (
                previous_start,
                pending_end or len(text),
                text[previous_start : pending_end or len(text)],
            )
        else:
            grouped.append(
                (pending_start, pending_end or len(text), text[pending_start : pending_end])
            )
    return grouped


def _raw_visible_unit_spans(text: str, mode: str) -> list[tuple[int, int, str]]:
    if mode == "words":
        return [
            (match.start(), match.end(), match.group(0))
            for match in re.finditer(r"\S+", text, flags=re.UNICODE)
        ]
    return _visible_character_spans(text)


def _visible_word_tokens(text: str) -> list[str]:
    """Return visible words without changing their source order or punctuation."""
    return [span[2] for span in _visible_unit_spans(text, "words")]


def _is_grapheme_extend(char: str) -> bool:
    """Treat combining marks and variation selectors as part of their base unit."""
    return bool(
        unicodedata.combining(char)
        or "︀" <= char <= "️"
        or "\U000e0100" <= char <= "\U000e01ef"
    )


def _visible_character_spans(text: str) -> list[tuple[int, int, str]]:
    """Return grapheme-ish spans while leaving whitespace in the source string.

    The spans exclude whitespace for counting but retain source offsets. Slicing
    the original text between the first and last span therefore keeps internal
    spaces, RTL ordering, punctuation, and the original Unicode presentation.
    """
    spans: list[tuple[int, int, str]] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and _is_grapheme_extend(text[index]):
            index += 1
        # Keep a ZWJ emoji sequence together rather than timing its components
        # as separate visible characters.
        while index + 1 < len(text) and text[index] == "\u200d":
            index += 2
            while index < len(text) and _is_grapheme_extend(text[index]):
                index += 1
        spans.append((start, index, text[start:index]))
    return spans


def _visible_unit_spans(text: str, mode: str) -> list[tuple[int, int, str]]:
    return _attach_punctuation_spans(text, _raw_visible_unit_spans(text, mode))


def _visible_character_tokens(text: str) -> list[str]:
    return [span[2] for span in _visible_character_spans(text)]


def _segment_text(text: str, mode: str, size: int) -> list[str]:
    if mode == "sentence":
        return [text.strip()] if text.strip() else []
    spans = _visible_unit_spans(text, mode)
    if mode == "words":
        return [
            text[spans[index][0] : spans[min(index + size, len(spans)) - 1][1]].strip()
            for index in range(0, len(spans), size)
        ]
    chunks = []
    for index in range(0, len(spans), size):
        last_index = min(index + size, len(spans)) - 1
        # Partition the original source by visible-unit boundaries. Spaces,
        # punctuation, and RTL code points stay in their original order while
        # only visible units contribute to the size bound.
        chunk_start = 0 if index == 0 else spans[index - 1][1]
        chunk_end = len(text) if last_index == len(spans) - 1 else spans[last_index][1]
        chunks.append(text[chunk_start:chunk_end])
    return chunks


def _split_with_timing(
    text: str,
    start: float,
    end: float,
    mode: str,
    size: int,
    word_timings=None,
) -> list[tuple[float, float, str]]:
    """Split one cue using word timings when available, otherwise proportional timing."""
    chunks = _segment_text(text, mode, size)
    if not chunks:
        return []
    if mode == "sentence":
        return [(start, max(start, end), chunks[0])]

    # Optional timing input is intentionally permissive: callers can provide
    # (start, end, word) tuples or mappings from Whisper-like objects.
    timings = []
    for timing in word_timings or ():
        if isinstance(timing, dict):
            word = timing.get("word", timing.get("text", ""))
            timing_start = timing.get("start")
            timing_end = timing.get("end")
        else:
            try:
                timing_start, timing_end, word = timing[:3]
            except (TypeError, ValueError):
                continue
        if timing_start is None or timing_end is None:
            continue
        timings.append((float(timing_start), float(timing_end), str(word)))

    raw_unit_spans = _raw_visible_unit_spans(text, mode)
    unit_spans = _visible_unit_spans(text, mode)

    # Provider timings are word/token timings. For word mode they map directly;
    # for character mode each token's interval is subdivided across its grapheme
    # units. If the provider payload is incomplete, proportional timing below is
    # safer than mixing partial exact timing with guessed boundaries.
    timed_units: list[tuple[float, float]] | None = None
    if timings:
        if len(timings) >= len(raw_unit_spans):
            timed_units = []
            for unit_start, unit_end, _ in unit_spans:
                member_indexes = [
                    index
                    for index, raw_span in enumerate(raw_unit_spans)
                    if unit_start <= raw_span[0] and raw_span[1] <= unit_end
                ]
                if not member_indexes:
                    timed_units = None
                    break
                timed_units.append(
                    (
                        timings[member_indexes[0]][0],
                        timings[member_indexes[-1]][1],
                    )
                )
        elif mode == "characters":
            word_spans = _visible_unit_spans(text, "words")
            if len(timings) >= len(word_spans):
                timed_units = []
                for char_span in unit_spans:
                    word_index = next(
                        (
                            index
                            for index, word_span in enumerate(word_spans)
                            if word_span[0] <= char_span[0] < word_span[1]
                        ),
                        None,
                    )
                    if word_index is None:
                        timed_units.append((start, end))
                        continue
                    matching_chars = [
                        span
                        for span in unit_spans
                        if word_spans[word_index][0] <= span[0] < word_spans[word_index][1]
                    ]
                    char_index = matching_chars.index(char_span)
                    word_start, word_end = timings[word_index][:2]
                    word_duration = max(0.0, word_end - word_start)
                    timed_units.append(
                        (
                            word_start + word_duration * char_index / len(matching_chars),
                            word_start
                            + word_duration * (char_index + 1) / len(matching_chars),
                        )
                    )

    if timed_units is not None and len(timed_units) == len(unit_spans):
        result = []
        for index in range(0, len(unit_spans), size):
            chunk_start = max(start, timed_units[index][0])
            chunk_end = min(end, timed_units[min(index + size, len(unit_spans)) - 1][1])
            if result:
                chunk_start = max(chunk_start, result[-1][1])
            if chunk_end > chunk_start:
                result.append((chunk_start, chunk_end, chunks[len(result)]))
        if len(result) == len(chunks):
            return result

    duration = max(0.0, end - start)
    unit_count = len(unit_spans)
    if not duration or not unit_count:
        return [(start, max(start, end), chunk) for chunk in chunks]
    # SRT has millisecond precision. Extremely short cues cannot represent a
    # positive interval for every requested unit; retain one valid cue instead
    # of writing zero-duration timestamps that players reject.
    if duration < 0.001 * len(chunks):
        return [(start, end, text)]
    result = []
    for index in range(0, unit_count, size):
        chunk_start = start + duration * index / unit_count
        chunk_end = start + duration * min(index + size, unit_count) / unit_count
        if result:
            chunk_start = max(chunk_start, result[-1][1])
        chunk_end = max(chunk_start + 0.001, chunk_end)
        chunk_end = min(end, chunk_end)
        if chunk_end <= chunk_start:
            return [(start, end, text)]
        result.append((chunk_start, chunk_end, chunks[len(result)]))
    return result


def segment_subtitle_items(items, mode="sentence", size=4, word_timings=None):
    """Return SRT/MoviePy subtitle items split into bounded visible units.

    ``sentence`` is deliberately a no-op for compatibility. For segmented modes,
    punctuation is retained in the displayed text and each generated cue remains
    within its source interval with non-decreasing timestamps.
    """
    mode = str(mode or "sentence").strip().lower()
    if mode not in _SEGMENT_MODES:
        mode = "sentence"
    try:
        size = min(12, max(1, int(size)))
    except (TypeError, ValueError):
        size = 4
    result = []
    index = 1
    for item_index, item in enumerate(items):
        start, end = _srt_item_times(item)
        text = _srt_item_text(item)
        item_mode = mode
        if item_mode == "auto":
            # Resolve auto independently for every cue, so a mixed English/CJK
            # script does not force all captions into the first cue's mode.
            item_mode = "words" if any(char.isspace() for char in text) else "characters"
        timings = word_timings[item_index] if word_timings and item_index < len(word_timings) else None
        pieces = _split_with_timing(text, start, end, item_mode, size, timings)
        for piece_start, piece_end, piece_text in pieces:
            result.append((index, f"{_format_srt_timestamp(piece_start)} --> {_format_srt_timestamp(piece_end)}", piece_text))
            index += 1
    return result


def segment_subtitle_file(subtitle_file: str, mode="sentence", size=4, word_timings=None) -> bool:
    """Apply subtitle density to an existing SRT file in place."""
    if mode in (None, "sentence"):
        return bool(file_to_subtitles(subtitle_file))
    items = file_to_subtitles(subtitle_file)
    if not items:
        return False
    segmented = segment_subtitle_items(items, mode=mode, size=size, word_timings=word_timings)
    if not segmented:
        return False
    with open(subtitle_file, "w", encoding="utf-8") as file:
        for index, timing, text in segmented:
            file.write(f"{index}\n{timing}\n{text}\n\n")
    return True


def create(audio_file, subtitle_file: str = ""):
    global model
    if WhisperModel is None:
        logger.warning("faster_whisper not available, skipping whisper subtitle generation")
        return ""
    if not model:
        model_path = f"{utils.root_dir()}/models/whisper-{model_size}"
        model_bin_file = f"{model_path}/model.bin"
        if not os.path.isdir(model_path) or not os.path.isfile(model_bin_file):
            model_path = model_size

        logger.info(
            f"loading model: {model_path}, device: {device}, compute_type: {compute_type}"
        )
        try:
            model = WhisperModel(
                model_size_or_path=model_path, device=device, compute_type=compute_type
            )
        except Exception as e:
            logger.error(
                f"failed to load model: {e} \n\n"
                f"********************************************\n"
                f"this may be caused by network issue. \n"
                f"please download the model manually and put it in the 'models' folder. \n"
                f"see [README.md FAQ](https://github.com/harry0703/MoneyPrinterTurbo) for more details.\n"
                f"********************************************\n\n"
            )
            return None

    logger.info(f"start, output file: {subtitle_file}")
    if not subtitle_file:
        subtitle_file = f"{audio_file}.srt"

    segments, info = model.transcribe(
        audio_file,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        **({"initial_prompt": initial_prompt} if initial_prompt else {}),
    )

    logger.info(
        f"detected language: '{info.language}', probability: {info.language_probability:.2f}"
    )

    start = timer()
    subtitles = []

    def recognized(seg_text, seg_start, seg_end, seg_word_timings=None):
        seg_text = seg_text.strip()
        if not seg_text:
            return

        msg = "[%.2fs -> %.2fs] %s" % (seg_start, seg_end, seg_text)
        logger.debug(msg)

        subtitles.append(
            {
                "msg": seg_text,
                "start_time": seg_start,
                "end_time": seg_end,
                "word_timings": list(seg_word_timings or []),
            }
        )

    for segment in segments:
        words_idx = 0
        words_len = len(segment.words)

        seg_start = 0
        seg_end = 0
        seg_text = ""
        seg_word_timings = []

        if segment.words:
            is_segmented = False
            for word in segment.words:
                if not is_segmented:
                    seg_start = word.start
                    is_segmented = True

                seg_end = word.end
                # If it contains punctuation, then break the sentence.
                seg_text += word.word
                seg_word_timings.append(
                    {"start": word.start, "end": word.end, "word": word.word}
                )

                if utils.str_contains_punctuation(word.word):
                    # remove last char
                    seg_text = seg_text[:-1]
                    if not seg_text:
                        seg_word_timings = []
                        continue

                    recognized(seg_text, seg_start, seg_end, seg_word_timings)

                    is_segmented = False
                    seg_text = ""
                    seg_word_timings = []

                if words_idx == 0 and segment.start < word.start:
                    seg_start = word.start
                if words_idx == (words_len - 1) and segment.end > word.end:
                    seg_end = word.end
                words_idx += 1

        if not seg_text:
            continue

        recognized(seg_text, seg_start, seg_end, seg_word_timings)

    end = timer()

    diff = end - start
    logger.info(f"complete, elapsed: {diff:.2f} s")

    idx = 1
    lines = []
    for subtitle in subtitles:
        text = subtitle.get("msg")
        if text:
            lines.append(
                utils.text_to_srt(
                    idx, text, subtitle.get("start_time"), subtitle.get("end_time")
                )
            )
            idx += 1

    sub = "\n".join(lines) + "\n"
    with open(subtitle_file, "w", encoding="utf-8") as f:
        f.write(sub)
    logger.info(f"subtitle file created: {subtitle_file}")
    return [subtitle.get("word_timings", []) for subtitle in subtitles]


def file_to_subtitles(filename):
    if not filename or not os.path.isfile(filename):
        return []

    times_texts = []
    current_times = None
    current_text = ""
    index = 0
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            times = re.findall("([0-9]*:[0-9]*:[0-9]*,[0-9]*)", line)
            if times:
                current_times = line
            elif line.strip() == "" and current_times:
                index += 1
                times_texts.append((index, current_times.strip(), current_text.rstrip("\r\n")))
                current_times, current_text = None, ""
            elif current_times:
                current_text += line

    # Flush the final block. SRT files whose last subtitle is not followed by a
    # trailing blank line never hit the blank-line branch above, so without this
    # the last subtitle would be silently dropped.
    if current_times:
        index += 1
        times_texts.append((index, current_times.strip(), current_text.rstrip("\r\n")))
    return times_texts


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def similarity(a, b):
    distance = levenshtein_distance(a.lower(), b.lower())
    max_length = max(len(a), len(b))
    return 1 - (distance / max_length)


def correct(subtitle_file, video_script):
    subtitle_items = file_to_subtitles(subtitle_file)
    normalized_script = utils.normalize_script_for_subtitle_matching(video_script)
    script_lines = utils.split_string_by_punctuations(normalized_script)

    corrected = False
    new_subtitle_items = []
    script_index = 0
    subtitle_index = 0

    while script_index < len(script_lines) and subtitle_index < len(subtitle_items):
        script_line = script_lines[script_index].strip()
        subtitle_line = subtitle_items[subtitle_index][2].strip()

        if script_line == subtitle_line:
            new_subtitle_items.append(subtitle_items[subtitle_index])
            script_index += 1
            subtitle_index += 1
        else:
            combined_subtitle = subtitle_line
            start_time = subtitle_items[subtitle_index][1].split(" --> ")[0]
            end_time = subtitle_items[subtitle_index][1].split(" --> ")[1]
            next_subtitle_index = subtitle_index + 1

            while next_subtitle_index < len(subtitle_items):
                next_subtitle = subtitle_items[next_subtitle_index][2].strip()
                if similarity(
                    script_line, combined_subtitle + " " + next_subtitle
                ) > similarity(script_line, combined_subtitle):
                    combined_subtitle += " " + next_subtitle
                    end_time = subtitle_items[next_subtitle_index][1].split(" --> ")[1]
                    next_subtitle_index += 1
                else:
                    break

            if similarity(script_line, combined_subtitle) > 0.8:
                logger.warning(
                    f"Merged/Corrected - Script: {script_line}, Subtitle: {combined_subtitle}"
                )
                new_subtitle_items.append(
                    (
                        len(new_subtitle_items) + 1,
                        f"{start_time} --> {end_time}",
                        script_line,
                    )
                )
                corrected = True
            else:
                logger.warning(
                    f"Mismatch - Script: {script_line}, Subtitle: {combined_subtitle}"
                )
                new_subtitle_items.append(
                    (
                        len(new_subtitle_items) + 1,
                        f"{start_time} --> {end_time}",
                        script_line,
                    )
                )
                corrected = True

            script_index += 1
            subtitle_index = next_subtitle_index

    # Process the remaining lines of the script.
    while script_index < len(script_lines):
        logger.warning(f"Extra script line: {script_lines[script_index]}")
        if subtitle_index < len(subtitle_items):
            new_subtitle_items.append(
                (
                    len(new_subtitle_items) + 1,
                    subtitle_items[subtitle_index][1],
                    script_lines[script_index],
                )
            )
            subtitle_index += 1
        else:
            new_subtitle_items.append(
                (
                    len(new_subtitle_items) + 1,
                    "00:00:00,000 --> 00:00:00,000",
                    script_lines[script_index],
                )
            )
        script_index += 1
        corrected = True

    if corrected:
        with open(subtitle_file, "w", encoding="utf-8") as fd:
            for i, item in enumerate(new_subtitle_items):
                fd.write(f"{i + 1}\n{item[1]}\n{item[2]}\n\n")
        logger.info("Subtitle corrected")
    else:
        logger.success("Subtitle is correct")


if __name__ == "__main__":
    task_id = "c12fd1e6-4b0a-4d65-a075-c87abe35a072"
    task_dir = utils.task_dir(task_id)
    subtitle_file = f"{task_dir}/subtitle.srt"
    audio_file = f"{task_dir}/audio.mp3"

    subtitles = file_to_subtitles(subtitle_file)
    print(subtitles)

    script_file = f"{task_dir}/script.json"
    with open(script_file, "r") as f:
        script_content = f.read()
    s = json.loads(script_content)
    script = s.get("script")

    correct(subtitle_file, script)

    subtitle_file = f"{task_dir}/subtitle-test.srt"
    create(audio_file, subtitle_file)
