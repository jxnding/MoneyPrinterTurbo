import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from app.services import subtitle_timing


class TestSubtitleTiming(unittest.TestCase):
    def test_edge_cues_round_trip_as_portable_timed_tokens(self):
        sub_maker = SimpleNamespace(
            cues=[
                SimpleNamespace(
                    start=timedelta(seconds=0.1),
                    end=timedelta(seconds=0.7),
                    content="Hello &amp;",
                ),
                SimpleNamespace(
                    start=timedelta(seconds=0.7),
                    end=timedelta(seconds=1.2),
                    content=" world!",
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "narration-cues.json"
            tokens = subtitle_timing.tokens_from_sub_maker(sub_maker)
            subtitle_timing.write_timing_file(target, tokens)
            restored = subtitle_timing.load_timing_file(target)
            rebuilt = subtitle_timing.sub_maker_from_tokens(restored)

        self.assertEqual([token.text for token in restored], ["Hello &", " world!"])
        self.assertEqual(rebuilt.subs, ["Hello &", " world!"])
        self.assertEqual(rebuilt.offset[0], (1_000_000, 7_000_000))

    def test_legacy_offsets_are_supported_and_timing_is_monotonic(self):
        sub_maker = SimpleNamespace(
            cues=[],
            subs=["first", "second"],
            offset=[(5_000_000, 8_000_000), (2_000_000, 4_000_000)],
        )

        tokens = subtitle_timing.tokens_from_sub_maker(sub_maker)

        self.assertEqual(tokens[0].start, 0.5)
        self.assertGreaterEqual(tokens[1].start, tokens[0].start)
        self.assertGreater(tokens[1].end, tokens[1].start)

    def test_invalid_or_partial_timing_file_is_a_cache_miss(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "timing.json"
            target.write_text('{"version": 1, "tokens": [', encoding="utf-8")
            self.assertEqual(subtitle_timing.load_timing_file(target), [])

            target.write_text(
                json.dumps({"version": 999, "tokens": []}), encoding="utf-8"
            )
            self.assertEqual(subtitle_timing.load_timing_file(target), [])


if __name__ == "__main__":
    unittest.main()
