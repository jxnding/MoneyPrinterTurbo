import unittest
from unittest.mock import patch

from app.config import config
from app.models.schema import TaskStatusData
from app.services.model_provenance import (
    add_model_usage,
    resolve_effective_model,
    resolve_effective_tts,
    normalize_tts_settings,
    resolve_tts_identity,
    runtime_config_for_model_identity,
    sanitize_model_usage,
)


class TestModelProvenance(unittest.TestCase):
    def test_effective_model_resolves_defaults_deprecated_aliases_and_custom_ids(self):
        self.assertEqual(
            resolve_effective_model({"llm_provider": "gemini", "gemini_model_name": ""}),
            {"provider": "gemini", "model": "gemini-3.1-pro-preview"},
        )
        self.assertEqual(
            resolve_effective_model(
                {"llm_provider": "gemini", "gemini_model_name": "gemini-pro"}
            ),
            {"provider": "gemini", "model": "gemini-3.1-pro-preview"},
        )
        self.assertEqual(
            resolve_effective_model(
                {"llm_provider": "openai", "openai_model_name": "gpt-custom"}
            ),
            {"provider": "openai", "model": "gpt-custom"},
        )

    def test_runtime_override_keeps_current_credentials_and_endpoints_outside_identity(self):
        current = {
            "llm_provider": "openai",
            "openai_model_name": "new-model",
            "openai_api_key": "current-secret",
            "openai_base_url": "https://current.example/v1",
        }
        runtime = runtime_config_for_model_identity(
            current,
            {"provider": "gemini", "model": "frozen-model"},
        )

        self.assertEqual(runtime["llm_provider"], "gemini")
        self.assertEqual(runtime["gemini_model_name"], "frozen-model")
        self.assertEqual(runtime["openai_api_key"], "current-secret")
        self.assertEqual(runtime["openai_base_url"], "https://current.example/v1")
        self.assertNotIn("current-secret", str({"provider": "gemini", "model": "frozen-model"}))

    def test_tts_identity_uses_engine_or_configured_model_not_voice_name(self):
        cases = {
            "no-voice": {"provider": "no-voice", "model": "silent-audio"},
            "zh-CN-XiaoxiaoMultilingualNeural-V2-Female": {
                "provider": "azure-tts-v2",
                "model": "azure-speech",
            },
            "zh-CN-XiaoxiaoNeural-Female": {
                "provider": "azure-tts-v1",
                "model": "edge-tts",
            },
            "siliconflow:FunAudioLLM/CosyVoice2-0.5B:alex-Male": {
                "provider": "siliconflow",
                "model": "FunAudioLLM/CosyVoice2-0.5B",
            },
            "gemini:Kore-Firm": {
                "provider": "gemini-tts",
                "model": "gemini-2.5-flash-preview-tts",
            },
        }
        for voice_name, expected in cases.items():
            with self.subTest(voice_name=voice_name):
                self.assertEqual(resolve_tts_identity(voice_name), expected)

        with (
            patch.dict(config.app, {"mimo_tts_model_name": "mimo-custom"}),
            patch.dict(config.minimax_tts, {"model_id": "minimax-custom"}),
            patch.dict(config.elevenlabs, {"model_id": "eleven-custom"}),
            patch.dict(config.chatterbox, {"model_id": "chatterbox-custom"}),
        ):
            self.assertEqual(resolve_tts_identity("mimo:Mia-Female")["model"], "mimo-custom")
            self.assertEqual(resolve_tts_identity("minimax:voice")["model"], "minimax-custom")
            self.assertEqual(resolve_tts_identity("elevenlabs:voice:Name")["model"], "eleven-custom")
            self.assertEqual(resolve_tts_identity("chatterbox:voice-Female")["model"], "chatterbox-custom")

    def test_usage_records_are_secret_free_and_preserve_unused_stages(self):
        usage = []
        add_model_usage(
            usage,
            stage="script",
            provider="openai",
            model="gpt-custom",
            used=False,
        )
        add_model_usage(
            usage,
            stage="tts",
            provider="custom-audio",
            model="uploaded",
            used=False,
        )
        sanitized = sanitize_model_usage(usage)
        self.assertEqual(sanitized, usage)
        self.assertNotIn("api_key", str(sanitized))
        self.assertNotIn("base_url", str(sanitized))

    def test_effective_tts_freezes_public_settings_without_credentials(self):
        with (
            patch.dict(config.app, {"mimo_tts_model_name": "mimo-before", "mimo_tts_style_prompt": "calm"}),
            patch.dict(config.minimax_tts, {"api_key": "secret", "model_id": "mini-before", "pitch": 2}),
        ):
            identity, settings = resolve_effective_tts(
                "mimo:Mia-Female", voice_rate=1.25, voice_volume=0.8
            )

        self.assertEqual(identity, {"provider": "mimo-tts", "model": "mimo-before"})
        self.assertEqual(settings["model"], "mimo-before")
        self.assertEqual(settings["style_prompt"], "calm")
        self.assertEqual(settings["voice_rate"], 1.25)
        self.assertNotIn("voice_volume", settings)
        self.assertNotIn("secret", str(settings))
        self.assertEqual(
            normalize_tts_settings({"api_key": "secret", "model": "frozen"}),
            {"model": "frozen"},
        )

    def test_task_status_schema_exposes_stable_provenance_fields(self):
        status = TaskStatusData(
            task_id="task-1",
            state=2,
            model_identity={"provider": "openai", "model": "gpt-custom"},
            model_usage=[
                {"stage": "script", "provider": "openai", "model": "gpt-custom", "used": True}
            ],
        )
        self.assertEqual(status.model_identity["model"], "gpt-custom")
        self.assertTrue(status.model_usage[0]["used"])


if __name__ == "__main__":
    unittest.main()
