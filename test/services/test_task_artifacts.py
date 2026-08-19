import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app.models.schema import VideoParams
from app.services import task_artifacts


class TestTaskArtifacts(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.task_dir = Path(self.temp_dir.name)
        self.task_dir_patch = patch(
            "app.services.task_artifacts.utils.task_dir",
            return_value=str(self.task_dir),
        )
        self.task_dir_patch.start()

    def tearDown(self):
        self.task_dir_patch.stop()
        self.temp_dir.cleanup()

    def test_patch_preserves_existing_script_fields(self):
        """补充素材来源时不能覆盖历史任务恢复依赖的文案、关键词和参数。"""
        original = {
            "script": "existing script",
            "search_terms": ["nature"],
            "params": {"video_source": "pixabay"},
        }
        task_artifacts.write_script_data("task-1", original)

        updated = task_artifacts.patch_script_data(
            "task-1",
            material_sources=[
                {
                    "provider": "pixabay",
                    "asset_id": "123",
                    "local_file": "vid-123.mp4",
                }
            ],
        )
        payload = json.loads((self.task_dir / "script.json").read_text())

        self.assertTrue(updated)
        self.assertEqual(payload["script"], original["script"])
        self.assertEqual(payload["search_terms"], original["search_terms"])
        self.assertEqual(payload["params"], original["params"])
        self.assertEqual(payload["material_sources"][0]["asset_id"], "123")
        self.assertEqual(list(self.task_dir.glob(".script.json.*.tmp")), [])

    def test_write_script_data_serializes_video_params(self):
        """原子写入替换旧实现后，仍需完整兼容任务主流程传入的 Pydantic 参数。"""
        params = VideoParams(
            video_subject="test subject",
            video_terms=["city", "night"],
        )

        task_artifacts.write_script_data(
            "task-params",
            {
                "script": "test script",
                "search_terms": ["city"],
                "params": params,
            },
        )
        payload = json.loads((self.task_dir / "script.json").read_text())

        self.assertEqual(payload["params"]["video_subject"], "test subject")
        self.assertEqual(payload["params"]["video_terms"], ["city", "night"])
        self.assertEqual(payload["params"]["video_source"], "pexels")

    def test_patch_missing_script_is_non_blocking(self):
        """独立调用素材下载时没有任务清单，应静默跳过而不是创建残缺 JSON。"""
        updated = task_artifacts.patch_script_data(
            "standalone",
            material_sources=[],
        )

        self.assertFalse(updated)
        self.assertFalse((self.task_dir / "script.json").exists())

    def test_patch_invalid_script_returns_false_without_overwrite(self):
        """历史 JSON 损坏时必须保留原文件、记录错误，并允许视频主流程继续。"""
        target = self.task_dir / "script.json"
        target.write_text("{invalid-json", encoding="utf-8")

        with patch.object(task_artifacts.logger, "warning") as warning:
            updated = task_artifacts.patch_script_data(
                "task-1",
                material_sources=[],
            )

        self.assertFalse(updated)
        self.assertEqual(target.read_text(encoding="utf-8"), "{invalid-json")
        self.assertTrue(warning.called)


class TestArtifactManifest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tasks_root = Path(self.temp_dir.name) / "tasks"

        def fake_task_dir(task_id=""):
            target = self.tasks_root / str(task_id) if task_id else self.tasks_root
            target.mkdir(parents=True, exist_ok=True)
            return str(target)

        self.task_dir_patch = patch(
            "app.services.task_artifacts.utils.task_dir",
            side_effect=fake_task_dir,
        )
        self.task_dir_patch.start()

    def tearDown(self):
        self.task_dir_patch.stop()
        self.temp_dir.cleanup()

    def _artifact(self, task_id, name="audio.mp3", content=b"audio"):
        target = self.tasks_root / task_id / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def test_manifest_records_relative_checksum_validated_artifacts(self):
        artifact = self._artifact("parent")
        fingerprint = task_artifacts.stage_fingerprint(
            "narration", {"script": "hello", "model": "tts-v1"}
        )

        task_artifacts.record_stage(
            "parent",
            "narration",
            fingerprint,
            [artifact],
            metadata={"provider": "test", "model": "tts-v1"},
        )
        manifest = task_artifacts.load_artifact_manifest("parent")
        record = manifest["stages"]["narration"]

        self.assertEqual(manifest["version"], task_artifacts.ARTIFACT_MANIFEST_VERSION)
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["files"][0]["path"], "audio.mp3")
        self.assertEqual(record["files"][0]["sha256"], task_artifacts.file_sha256(artifact))
        self.assertNotIn(str(self.tasks_root), json.dumps(manifest))

    def test_reuse_copies_only_matching_checksum_valid_stage(self):
        artifact = self._artifact("parent", content=b"stable narration")
        fingerprint = task_artifacts.stage_fingerprint("narration", {"voice": "A"})
        task_artifacts.record_stage(
            "parent",
            "narration",
            fingerprint,
            [artifact],
            metadata={"duration": 4.5, "model": "tts-v1"},
        )

        reused = task_artifacts.reuse_stage(
            "parent", "child", "narration", fingerprint
        )

        self.assertIsNotNone(reused)
        self.assertEqual(Path(reused["files"][0]).read_bytes(), b"stable narration")
        self.assertEqual(task_artifacts.reused_stages("child"), ["narration"])
        child_manifest = task_artifacts.load_artifact_manifest("child")
        self.assertEqual(child_manifest["parent_task_id"], "parent")

        artifact.write_bytes(b"corrupt")
        self.assertIsNone(
            task_artifacts.reuse_stage("parent", "other-child", "narration", fingerprint)
        )

    def test_completed_artifact_files_returns_only_checksum_valid_stages(self):
        complete = self._artifact("task", "combined-1.mp4", b"complete")
        corrupt = self._artifact("task", "generated-bgm-1.mp3", b"before")
        task_artifacts.record_stage(
            "task",
            "combined_video_1",
            "combined-fingerprint",
            [complete],
        )
        task_artifacts.record_stage(
            "task",
            "generated_bgm_1",
            "bgm-fingerprint",
            [corrupt],
        )
        corrupt.write_bytes(b"after")

        self.assertEqual(
            task_artifacts.completed_artifact_files("task"),
            [str(complete.resolve())],
        )

    def test_missing_or_incompatible_manifest_is_a_safe_cache_miss(self):
        self.assertIsNone(task_artifacts.load_artifact_manifest("legacy-task"))
        target = self.tasks_root / "future-task" / "artifacts.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"version": 999, "stages": {}}', encoding="utf-8")

        self.assertIsNone(task_artifacts.load_artifact_manifest("future-task"))

    def test_malformed_stage_shape_is_a_safe_cache_miss(self):
        artifact = self._artifact("malformed")
        target = self.tasks_root / "malformed" / "artifacts.json"
        target.write_text(
            json.dumps(
                {
                    "version": task_artifacts.ARTIFACT_MANIFEST_VERSION,
                    "task_id": "malformed",
                    "parent_task_id": None,
                    "stages": {
                        "narration": {
                            "status": "complete",
                            "fingerprint": "matching",
                            "files": [
                                {
                                    "path": artifact.name,
                                    "size": "not-an-integer",
                                    "sha256": "also-invalid",
                                }
                            ],
                            "metadata": [],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        self.assertIsNone(
            task_artifacts.reuse_stage(
                "malformed", "child", "narration", "matching"
            )
        )

    def test_manifest_rejects_secrets_absolute_paths_and_traversal(self):
        artifact = self._artifact("safe")
        fingerprint = task_artifacts.stage_fingerprint("stage", {"input": "safe"})
        for metadata in (
            {"api_key": "top-secret"},
            {"nested": {"authorization": "Bearer secret"}},
            {"config": {"base_url": "https://example.invalid"}},
            {"source": "/private/tmp/file"},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(ValueError):
                    task_artifacts.record_stage(
                        "safe", "stage", fingerprint, [artifact], metadata=metadata
                    )

        with self.assertRaises(ValueError):
            task_artifacts.initialize_artifact_manifest("../../escape")
        self.assertFalse((Path(self.temp_dir.name) / "escape" / "artifacts.json").exists())

    def test_concurrent_stage_updates_leave_valid_atomic_json(self):
        task_artifacts.initialize_artifact_manifest("parallel")

        def publish(index):
            artifact = self._artifact(
                "parallel", f"stage-{index}.bin", f"value-{index}".encode()
            )
            task_artifacts.record_stage(
                "parallel",
                f"stage-{index}",
                task_artifacts.stage_fingerprint(f"stage-{index}", {"index": index}),
                [artifact],
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(publish, range(24)))

        manifest = task_artifacts.load_artifact_manifest("parallel")
        self.assertEqual(len(manifest["stages"]), 24)
        self.assertEqual(
            list((self.tasks_root / "parallel").glob(".artifacts.json.*.tmp")), []
        )


if __name__ == "__main__":
    unittest.main()
