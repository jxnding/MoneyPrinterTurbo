import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.models.schema import AudioRequest, MaterialInfo, VideoParams
from app.services import task as task_service
from app.services import task_artifacts
from app.services.state import MemoryState


class TestTaskStageReuse(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temp_dir.name)
        self.tasks_root = self.project_root / "storage" / "tasks"

        def fake_task_dir(task_id=""):
            target = self.tasks_root / str(task_id) if task_id else self.tasks_root
            target.mkdir(parents=True, exist_ok=True)
            return str(target)

        self.task_dir_patch = patch.object(
            task_service.utils, "task_dir", side_effect=fake_task_dir
        )
        self.root_dir_patch = patch.object(
            task_service.utils, "root_dir", return_value=str(self.project_root)
        )
        self.state_patch = patch.object(task_service.sm, "state", MemoryState())
        self.task_dir_patch.start()
        self.root_dir_patch.start()
        self.state_patch.start()

    def tearDown(self):
        self.state_patch.stop()
        self.root_dir_patch.stop()
        self.task_dir_patch.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _sub_maker():
        return SimpleNamespace(
            cues=[
                SimpleNamespace(
                    start=timedelta(seconds=0),
                    end=timedelta(seconds=1),
                    content="hello ",
                ),
                SimpleNamespace(
                    start=timedelta(seconds=1),
                    end=timedelta(seconds=2),
                    content="world",
                ),
            ]
        )

    def _fake_tts(self, **kwargs):
        Path(kwargs["voice_file"]).write_bytes(b"synthesized narration")
        return self._sub_maker()

    def test_keyword_only_child_reuses_audio_and_timing_without_tts(self):
        parent = VideoParams(
            video_subject="parent",
            voice_name="en-US-JennyNeural-Female",
            subtitle_enabled=True,
        )
        child = parent.model_copy(
            update={"video_terms": ["new keyword"], "reuse_from_task_id": "parent"}
        )

        with (
            patch.object(task_service.voice, "tts", side_effect=self._fake_tts) as tts,
            patch.object(task_service.voice, "get_audio_duration", return_value=2),
        ):
            parent_result = task_service.generate_audio("parent", parent, "hello world")
            child_result = task_service.generate_audio("child", child, "hello world")

        self.assertEqual(tts.call_count, 1)
        self.assertNotEqual(parent_result[0], child_result[0])
        self.assertEqual(Path(child_result[0]).read_bytes(), b"synthesized narration")
        self.assertIsNotNone(child_result[2])
        self.assertEqual(task_artifacts.reused_stages("child"), ["narration"])

    def test_density_change_resegments_saved_cues_without_tts(self):
        parent = VideoParams(
            video_subject="parent",
            voice_name="en-US-JennyNeural-Female",
            subtitle_enabled=True,
            subtitle_segment_mode="words",
            subtitle_segment_size=2,
        )
        child = parent.model_copy(
            update={"reuse_from_task_id": "parent", "subtitle_segment_size": 1}
        )

        with (
            patch.object(task_service.voice, "tts", side_effect=self._fake_tts) as tts,
            patch.object(task_service.voice, "get_audio_duration", return_value=2),
            patch.object(task_service.config, "app", {"subtitle_provider": "edge"}),
        ):
            parent_audio, _, parent_cues = task_service.generate_audio(
                "parent", parent, "hello world"
            )
            parent_subtitle = task_service.generate_subtitle(
                "parent", parent, "hello world", parent_cues, parent_audio
            )
            child_audio, _, child_cues = task_service.generate_audio(
                "child", child, "hello world"
            )
            child_subtitle = task_service.generate_subtitle(
                "child", child, "hello world", child_cues, child_audio
            )

        self.assertEqual(tts.call_count, 1)
        self.assertEqual(len(task_service.subtitle.file_to_subtitles(parent_subtitle)), 1)
        self.assertEqual(len(task_service.subtitle.file_to_subtitles(child_subtitle)), 2)
        self.assertEqual(task_artifacts.reused_stages("child"), ["narration"])

    def test_audio_only_request_remains_compatible_without_subtitle_field(self):
        params = AudioRequest(
            video_script="hello world",
            voice_name="en-US-JennyNeural-Female",
        )

        with (
            patch.object(task_service.voice, "tts", side_effect=self._fake_tts) as tts,
            patch.object(task_service.voice, "get_audio_duration", return_value=2),
        ):
            result = task_service.generate_audio("audio-only", params, "hello world")

        self.assertEqual(tts.call_count, 1)
        self.assertTrue(result[0].endswith("audio.mp3"))

    def test_same_parent_and_child_id_is_rejected_without_mutation(self):
        existing = self.tasks_root / "parent" / "audio.mp3"
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_bytes(b"parent must stay immutable")
        params = VideoParams(
            video_subject="invalid child",
            reuse_from_task_id="parent",
        )

        with patch.object(task_service, "generate_script") as generate_script:
            result = task_service.start("parent", params)

        self.assertEqual(result["state"], task_service.const.TASK_STATE_FAILED)
        self.assertEqual(existing.read_bytes(), b"parent must stay immutable")
        generate_script.assert_not_called()

    def test_synthesis_changes_invalidate_but_voice_volume_does_not(self):
        parent = VideoParams(
            video_subject="parent",
            voice_name="en-US-JennyNeural-Female",
            voice_rate=1.0,
            voice_volume=1.0,
            subtitle_enabled=True,
        )

        with (
            patch.object(task_service.voice, "tts", side_effect=self._fake_tts) as tts,
            patch.object(task_service.voice, "get_audio_duration", return_value=2),
        ):
            task_service.generate_audio("parent", parent, "same script")
            volume_child = parent.model_copy(
                update={"reuse_from_task_id": "parent", "voice_volume": 0.4}
            )
            task_service.generate_audio("volume-child", volume_child, "same script")
            rate_child = parent.model_copy(
                update={"reuse_from_task_id": "parent", "voice_rate": 1.2}
            )
            task_service.generate_audio("rate-child", rate_child, "same script")
            script_child = parent.model_copy(update={"reuse_from_task_id": "parent"})
            task_service.generate_audio("script-child", script_child, "changed script")

        self.assertEqual(tts.call_count, 3)
        self.assertEqual(task_artifacts.reused_stages("volume-child"), ["narration"])
        self.assertEqual(task_artifacts.reused_stages("rate-child"), [])
        self.assertEqual(task_artifacts.reused_stages("script-child"), [])

    def test_corrupt_narration_artifact_is_rebuilt(self):
        parent = VideoParams(
            video_subject="parent",
            voice_name="en-US-JennyNeural-Female",
            subtitle_enabled=True,
        )
        child = parent.model_copy(update={"reuse_from_task_id": "parent"})

        with (
            patch.object(task_service.voice, "tts", side_effect=self._fake_tts) as tts,
            patch.object(task_service.voice, "get_audio_duration", return_value=2),
        ):
            audio_file, _, _ = task_service.generate_audio(
                "parent", parent, "hello world"
            )
            Path(audio_file).write_bytes(b"tampered")
            task_service.generate_audio("child", child, "hello world")

        self.assertEqual(tts.call_count, 2)
        self.assertEqual(task_artifacts.reused_stages("child"), [])

    def test_minimax_waveform_settings_invalidate_narration(self):
        params = VideoParams(
            video_subject="minimax",
            voice_name="minimax:English_Grace-Female",
        )
        base_settings = dict(task_service.config.minimax_tts)
        with patch.object(
            task_service.config,
            "minimax_tts",
            dict(base_settings, pitch=0, sample_rate=32000, bitrate=128000),
        ):
            first, _ = task_service._narration_fingerprint(params, "same script")
        with patch.object(
            task_service.config,
            "minimax_tts",
            dict(base_settings, pitch=2, sample_rate=44100, bitrate=192000),
        ):
            changed, _ = task_service._narration_fingerprint(params, "same script")

        self.assertNotEqual(first, changed)

    def test_keyword_change_reuses_narration_but_refreshes_materials(self):
        source = self.project_root / "download.mp4"
        source.write_bytes(b"stock footage")
        parent = VideoParams(video_subject="parent", video_source="pexels")
        child = parent.model_copy(update={"reuse_from_task_id": "parent"})

        with patch.object(
            task_service, "get_video_materials", return_value=[str(source)]
        ) as download:
            parent_materials = task_service.prepare_video_materials(
                "parent", parent, ["old keyword"], 5
            )
            same_materials = task_service.prepare_video_materials(
                "same-child", child, ["old keyword"], 5
            )
            changed_materials = task_service.prepare_video_materials(
                "changed-child", child, ["new keyword"], 5
            )

        self.assertEqual(download.call_count, 2)
        self.assertNotEqual(parent_materials, same_materials)
        self.assertTrue(changed_materials)
        self.assertEqual(task_artifacts.reused_stages("same-child"), ["materials"])
        self.assertEqual(task_artifacts.reused_stages("changed-child"), [])

    def test_subtitle_style_change_reuses_materials_and_base_video(self):
        material = self.project_root / "material.mp4"
        material.write_bytes(b"video material")
        audio = self.project_root / "audio.mp3"
        audio.write_bytes(b"audio")
        parent = VideoParams(video_subject="parent", bgm_type="none")
        child = parent.model_copy(
            update={"reuse_from_task_id": "parent", "font_name": "Another.ttf"}
        )

        def fake_combine(**kwargs):
            Path(kwargs["combined_video_path"]).write_bytes(b"combined base video")

        with (
            patch.object(task_service.video, "combine_videos", side_effect=fake_combine) as combine,
            patch.object(task_service.video, "generate_video", return_value=True) as render,
            patch.object(task_service.sm.state, "update_task"),
        ):
            task_service.generate_final_videos(
                "parent", parent, [str(material)], str(audio), "", 5
            )
            task_service.generate_final_videos(
                "child", child, [str(material)], str(audio), "", 5
            )

        self.assertEqual(combine.call_count, 1)
        self.assertEqual(render.call_count, 2)
        self.assertEqual(task_artifacts.reused_stages("child"), ["combined_video_1"])

    def test_style_change_reuses_the_same_random_bgm_selection(self):
        material = self.project_root / "material.mp4"
        material.write_bytes(b"video material")
        audio = self.project_root / "audio.mp3"
        audio.write_bytes(b"audio")
        bgm = self.project_root / "music.mp3"
        bgm.write_bytes(b"selected random music")
        parent = VideoParams(
            video_subject="parent", bgm_type="random", bgm_volume=0.2
        )
        child = parent.model_copy(
            update={"reuse_from_task_id": "parent", "font_name": "Another.ttf"}
        )

        def fake_combine(**kwargs):
            Path(kwargs["combined_video_path"]).write_bytes(b"combined base video")

        with (
            patch.object(task_service.video, "combine_videos", side_effect=fake_combine),
            patch.object(task_service.video, "get_bgm_file", return_value=str(bgm)) as select_bgm,
            patch.object(task_service.video, "generate_video", return_value=True) as render,
            patch.object(task_service.sm.state, "update_task"),
        ):
            task_service.generate_final_videos(
                "parent", parent, [str(material)], str(audio), "", 5
            )
            task_service.generate_final_videos(
                "child", child, [str(material)], str(audio), "", 5
            )

        # The custom-file fingerprint probe is skipped for random BGM, so only
        # the parent performs a random selection.
        self.assertEqual(select_bgm.call_count, 1)
        self.assertEqual(render.call_count, 2)
        child_override = render.call_args_list[1].kwargs["bgm_file_override"]
        self.assertEqual(Path(child_override).read_bytes(), b"selected random music")
        self.assertTrue(
            render.call_args_list[1].kwargs["bgm_file_override_should_loop"]
        )
        self.assertEqual(
            task_artifacts.reused_stages("child"),
            ["combined_video_1", "selected_bgm_1"],
        )

    def test_local_material_replacement_invalidates_material_stage(self):
        first = self.project_root / "first.mp4"
        second = self.project_root / "second.mp4"
        first.write_bytes(b"first material")
        second.write_bytes(b"second material")
        first_params = VideoParams(
            video_subject="local",
            video_source="local",
            video_materials=[MaterialInfo(provider="local", url=str(first))],
        )
        second_params = first_params.model_copy(
            update={
                "video_materials": [
                    MaterialInfo(provider="local", url=str(second))
                ]
            }
        )

        self.assertNotEqual(
            task_service._materials_fingerprint(first_params, [], 5),
            task_service._materials_fingerprint(second_params, [], 5),
        )

    def test_loomloom_fingerprint_uses_public_batch_not_request_id_or_keys(self):
        params = VideoParams(video_subject="paid", video_source="loomloom")

        def request(scene_prompt, request_id):
            return SimpleNamespace(
                settings=SimpleNamespace(
                    market_listing_id="video-listing",
                    api_token="must-never-be-fingerprinted",
                    base_url="https://credentials.invalid",
                ),
                batch=SimpleNamespace(
                    input_rows=(
                        {"scenePrompt": scene_prompt, "aspectRatio": "9:16"},
                    )
                ),
                listing_version_id="version-1",
                client_request_id=request_id,
            )

        first = task_service._materials_fingerprint(
            params, ["term"], 5, request("same scene", "request-one")
        )
        equivalent = task_service._materials_fingerprint(
            params, ["term"], 5, request("same scene", "request-two")
        )
        changed = task_service._materials_fingerprint(
            params, ["term"], 5, request("changed scene", "request-three")
        )

        self.assertEqual(first, equivalent)
        self.assertNotEqual(first, changed)


if __name__ == "__main__":
    unittest.main()
