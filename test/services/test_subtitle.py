import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# 测试文件直接运行时，也能从仓库根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services import subtitle


class TestSubtitleService(unittest.TestCase):
    def test_segment_subtitle_items_supports_words_characters_auto_and_bounds(self):
        items = [
            (1, "00:00:00,000 --> 00:00:04,000", "One two, three four!"),
            (2, "00:00:04,000 --> 00:00:06,000", "春天来了。"),
        ]

        words = subtitle.segment_subtitle_items(items, mode="words", size=2)
        self.assertEqual([item[2] for item in words[:2]], ["One two,", "three four!"])
        self.assertEqual(words[0][1], "00:00:00,000 --> 00:00:02,000")
        self.assertLessEqual(words[0][1].split(" --> ")[1], words[1][1].split(" --> ")[0])

        chars = subtitle.segment_subtitle_items(items[1:2], mode="characters", size=2)
        self.assertEqual([item[2] for item in chars], ["春天", "来了。"])
        self.assertEqual(
            [item[2] for item in subtitle.segment_subtitle_items(items[1:2], mode="auto", size=4)],
            ["春天来了。"],
        )
        bounded = subtitle.segment_subtitle_items(items[:1], mode="words", size=999)
        self.assertEqual(len(bounded), 1)

    def test_auto_resolves_mode_per_cue_for_mixed_scripts(self):
        items = [
            (1, "00:00:00,000 --> 00:00:02,000", "One two three"),
            (2, "00:00:02,000 --> 00:00:04,000", "春天来了"),
        ]
        result = subtitle.segment_subtitle_items(items, mode="auto", size=2)
        self.assertEqual([item[2] for item in result], ["One two", "three", "春天", "来了"])

    def test_character_mode_preserves_whitespace_rtl_punctuation_and_combining_marks(self):
        text = "سَلَام  بالعالم!"
        result = subtitle.segment_subtitle_items(
            [(1, "00:00:01,000 --> 00:00:05,000", text)],
            mode="characters",
            size=3,
        )
        displayed = [item[2] for item in result]
        self.assertEqual("".join(displayed).replace(" ", ""), text.replace(" ", ""))
        self.assertIn("  ", "".join(displayed))
        self.assertTrue(displayed[-1].endswith("!"))
        self.assertEqual(displayed[0], "سَلَا")
        previous_end = None
        for _, timing, _ in result:
            start, end = timing.split(" --> ")
            self.assertLess(start, end)
            if previous_end is not None:
                self.assertGreaterEqual(start, previous_end)
            previous_end = end

    def test_character_mode_partitions_source_whitespace_between_small_chunks(self):
        text = "A  B,C!"
        result = subtitle.segment_subtitle_items(
            [(1, "00:00:01,000 --> 00:00:05,000", text)],
            mode="characters",
            size=1,
        )
        self.assertEqual("".join(item[2] for item in result), text)
        self.assertEqual([item[2] for item in result], ["A", "  B,", "C!"])

    def test_character_density_attaches_punctuation_without_counting_emoji_as_punctuation(self):
        items = [
            (1, "00:00:00,000 --> 00:00:04,000", "你好，世界！"),
            (2, "00:00:04,000 --> 00:00:06,000", "“好耶”🙂"),
        ]

        result = subtitle.segment_subtitle_items(items, mode="characters", size=2)

        self.assertEqual(
            [item[2] for item in result],
            ["你好，", "世界！", "“好耶”", "🙂"],
        )
        self.assertTrue(all(not subtitle._is_punctuation_unit(item[2]) for item in result))

    def test_segment_subtitle_items_preserves_rtl_and_prefers_word_timings(self):
        items = [(1, "00:00:00,000 --> 00:00:04,000", "مرحبا بالعالم اليوم")]
        timings = [[(0.0, 0.8, "مرحبا"), (0.8, 2.0, "بالعالم"), (2.0, 3.5, "اليوم")]]
        result = subtitle.segment_subtitle_items(items, mode="words", size=2, word_timings=timings)
        self.assertEqual([item[2] for item in result], ["مرحبا بالعالم", "اليوم"])
        self.assertEqual(result[0][1], "00:00:00,000 --> 00:00:02,000")
        self.assertEqual(result[1][1], "00:00:02,000 --> 00:00:03,500")

    def test_provider_token_timing_maps_to_character_groups_when_available(self):
        items = [(1, "00:00:00,000 --> 00:00:02,200", "春天来了。")]
        timings = [[
            (0.0, 0.5, "春"),
            (0.5, 1.0, "天"),
            (1.0, 1.5, "来"),
            (1.5, 2.0, "了"),
            (2.0, 2.2, "。"),
        ]]
        result = subtitle.segment_subtitle_items(
            items, mode="characters", size=2, word_timings=timings
        )
        self.assertEqual(
            [(item[1], item[2]) for item in result],
            [
                ("00:00:00,000 --> 00:00:01,000", "春天"),
                ("00:00:01,000 --> 00:00:02,200", "来了。"),
            ],
        )

    def test_segment_subtitle_file_round_trips_punctuation_and_long_script(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "subtitle.srt"
            path.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\n" + "word " * 50 + "done!\n\n",
                encoding="utf-8",
            )
            self.assertTrue(subtitle.segment_subtitle_file(str(path), mode="words", size=4))
            items = subtitle.file_to_subtitles(str(path))
            self.assertTrue(items[-1][2].endswith("done!"))
            self.assertTrue(all(" --> " in item[1] for item in items))

    def test_file_to_subtitles_returns_empty_for_missing_input(self):
        """空路径和不存在的文件都应安全返回空列表。"""
        self.assertEqual(subtitle.file_to_subtitles(""), [])
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_file = Path(tmp_dir) / "missing.srt"
            self.assertEqual(subtitle.file_to_subtitles(str(missing_file)), [])

    def test_levenshtein_distance_and_similarity_cover_common_boundaries(self):
        """
        字幕校正依赖编辑距离选择是否继续合并相邻字幕，因此覆盖空字符串、
        参数交换、大小写忽略和明显不相似四种边界，防止算法调整后误合并。
        """
        self.assertEqual(subtitle.levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(subtitle.levenshtein_distance("a", "longer"), 6)
        self.assertEqual(subtitle.levenshtein_distance("hello", ""), 5)
        self.assertEqual(subtitle.similarity("Hello", "hello"), 1.0)
        self.assertLess(subtitle.similarity("hello", "world"), 0.5)

    def test_create_returns_empty_when_whisper_is_unavailable(self):
        """可选 Whisper 依赖未安装时应跳过，而不是在任务线程中抛异常。"""
        with patch.object(subtitle, "WhisperModel", None):
            self.assertEqual(subtitle.create("audio.mp3"), "")

    def test_create_returns_none_when_whisper_model_cannot_load(self):
        """模型下载或初始化失败时必须返回失败结果，并允许任务层更新状态。"""
        with patch.object(subtitle, "model", None), patch.object(
            subtitle,
            "WhisperModel",
            side_effect=RuntimeError("model unavailable"),
        ):
            self.assertIsNone(subtitle.create("audio.mp3"))

    def test_create_writes_punctuated_and_trailing_segments(self):
        """
        使用假的 Whisper 模型覆盖逐词时间戳处理，不访问网络也不加载真实模型。
        一个 segment 同时包含标点断句和末尾无标点文本，可验证两条关键写入路径。
        """

        class _FakeWhisperModel:
            def __init__(self, **kwargs):
                self.init_kwargs = kwargs

            def transcribe(self, audio_file, **kwargs):
                words = [
                    SimpleNamespace(start=0.0, end=0.4, word="Hello"),
                    SimpleNamespace(start=0.4, end=0.9, word=" world."),
                    SimpleNamespace(start=1.0, end=1.5, word="Again"),
                ]
                segment = SimpleNamespace(
                    start=0.0,
                    end=1.8,
                    words=words,
                )
                info = SimpleNamespace(language="en", language_probability=0.99)
                return [segment], info

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "generated.srt"
            with patch.object(subtitle, "model", None), patch.object(
                subtitle,
                "WhisperModel",
                _FakeWhisperModel,
            ):
                timings = subtitle.create("audio.mp3", str(subtitle_file))

            items = subtitle.file_to_subtitles(str(subtitle_file))

        self.assertEqual([item[2] for item in items], ["Hello world", "Again"])
        self.assertEqual(timings[0][0]["start"], 0.0)
        self.assertEqual(timings[0][1]["end"], 0.9)

    def test_correct_ignores_markdown_separator_lines(self):
        """
        Whisper fallback 校正阶段也必须忽略 `---` 这类不可发声脚本行。

        如果这里继续保留 Markdown 分隔符，`correct()` 会认为脚本行数多于
        字幕行数，并补出 `00:00:00,000 --> 00:00:00,000`，剪辑软件会把
        生成的 SRT 判定为不可导入。
        """
        original_srt = (
            "1\n"
            "00:00:00,100 --> 00:00:01,000\n"
            "第一段\n\n"
            "2\n"
            "00:00:01,100 --> 00:00:02,000\n"
            "第二段\n\n"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "subtitle.srt"
            subtitle_file.write_text(original_srt, encoding="utf-8")

            subtitle.correct(
                subtitle_file=str(subtitle_file),
                video_script="第一段\n---\n第二段",
            )

            corrected_srt = subtitle_file.read_text(encoding="utf-8")

        self.assertIn("第一段", corrected_srt)
        self.assertIn("第二段", corrected_srt)
        self.assertNotIn("---", corrected_srt)
        self.assertNotIn("00:00:00,000 --> 00:00:00,000", corrected_srt)

    def test_correct_merges_adjacent_subtitles_for_one_script_sentence(self):
        """
        Whisper 可能把一句文案拆成多个时间块。校正逻辑应合并时间范围并恢复
        原始脚本文本，避免最终字幕出现不必要的碎片。
        """
        original_srt = (
            "1\n00:00:00,100 --> 00:00:01,000\nHello\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nworld\n\n"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "subtitle.srt"
            subtitle_file.write_text(original_srt, encoding="utf-8")

            subtitle.correct(str(subtitle_file), "Hello world")
            items = subtitle.file_to_subtitles(str(subtitle_file))

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][1], "00:00:00,100 --> 00:00:02,000")
        self.assertEqual(items[0][2], "Hello world")

    def test_correct_replaces_mismatch_and_appends_missing_script_line(self):
        """
        转写结果与脚本完全不一致时仍应以脚本为准；脚本多出的句子没有可复用
        时间轴时使用明确的零时间占位，避免丢失文本且保持现有兼容行为。
        """
        original_srt = "1\n00:00:00,100 --> 00:00:01,000\nWrong text\n\n"

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "subtitle.srt"
            subtitle_file.write_text(original_srt, encoding="utf-8")

            subtitle.correct(str(subtitle_file), "Expected sentence. Extra sentence.")
            items = subtitle.file_to_subtitles(str(subtitle_file))

        self.assertEqual(
            [item[2] for item in items],
            ["Expected sentence", "Extra sentence"],
        )
        self.assertEqual(items[1][1], "00:00:00,000 --> 00:00:00,000")

    def test_file_to_subtitles_keeps_last_block_without_trailing_newline(self):
        """
        The final subtitle must be parsed even when the SRT file does not end
        with a trailing blank line. Many tools omit it, and previously the last
        block was silently dropped because only a blank line flushed a block.
        """
        srt_without_trailing_blank = (
            "1\n"
            "00:00:00,000 --> 00:00:01,000\n"
            "Hello\n\n"
            "2\n"
            "00:00:01,000 --> 00:00:02,000\n"
            "World"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "subtitle.srt"
            subtitle_file.write_text(srt_without_trailing_blank, encoding="utf-8")

            items = subtitle.file_to_subtitles(str(subtitle_file))

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0][2], "Hello")
        self.assertEqual(items[1][2], "World")

    def test_file_to_subtitles_parses_blocks_with_trailing_newline(self):
        """A normal SRT ending in a blank line still parses all blocks."""
        srt_with_trailing_blank = (
            "1\n"
            "00:00:00,000 --> 00:00:01,000\n"
            "Hello\n\n"
            "2\n"
            "00:00:01,000 --> 00:00:02,000\n"
            "World\n\n"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            subtitle_file = Path(tmp_dir) / "subtitle.srt"
            subtitle_file.write_text(srt_with_trailing_blank, encoding="utf-8")

            items = subtitle.file_to_subtitles(str(subtitle_file))

        self.assertEqual([item[2] for item in items], ["Hello", "World"])


if __name__ == "__main__":
    unittest.main()
