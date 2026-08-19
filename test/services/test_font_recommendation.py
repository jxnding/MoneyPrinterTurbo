from unittest.mock import patch

import pytest

from app.services import font_recommendation
from app.services.font_preview import font_catalog
from app.models.schema import VideoParams


@pytest.fixture(autouse=True)
def clear_font_recommendation_cache():
    font_recommendation.clear_cache()
    yield
    font_recommendation.clear_cache()


def test_recommendation_requires_exact_json_and_validates_glyphs():
    catalog = font_catalog(["MicrosoftYaHeiBold.ttc"])
    with patch.object(
        font_recommendation.llm,
        "_generate_response",
        return_value='{"font_name":"MicrosoftYaHeiBold.ttc","reason":"clear Chinese strokes"}',
    ):
        result = font_recommendation.recommend_font(
            subject="数学课",
            script="人工智能改变生活",
            language="zh-CN",
            app_config={"llm_provider": "openai", "openai_model_name": "custom-model"},
            catalog=catalog,
        )
    assert result["font_name"] == "MicrosoftYaHeiBold.ttc"


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        '{"font_name":"missing.ttf","reason":"unknown"}',
        '{"font_name":"MicrosoftYaHeiBold.ttc","reason":"ok","extra":1}',
    ],
)
def test_malformed_or_unknown_result_never_changes_selection(response):
    with patch.object(
        font_recommendation.llm, "_generate_response", return_value=response
    ):
        with pytest.raises(font_recommendation.FontRecommendationError):
            font_recommendation.recommend_font(
                subject="test",
                script="test",
                language="en-US",
                app_config={"llm_provider": "openai"},
                catalog=font_catalog(["BeVietnamPro-Bold.ttf"]),
            )


def test_cache_key_includes_effective_model():
    catalog = font_catalog(["BeVietnamPro-Bold.ttf"])
    response = '{"font_name":"BeVietnamPro-Bold.ttf","reason":"bold"}'
    with patch.object(
        font_recommendation.llm, "_generate_response", return_value=response
    ) as request:
        for model in ("one", "two"):
            font_recommendation.recommend_font(
                subject="test",
                script="test",
                language="en-US",
                app_config={
                    "llm_provider": "openai",
                    "openai_model_name": model,
                },
                catalog=catalog,
            )
    assert request.call_count == 2


def test_cache_hit_reports_llm_not_used_and_real_call_reports_used():
    catalog = font_catalog(["BeVietnamPro-Bold.ttf"])
    response = '{"font_name":"BeVietnamPro-Bold.ttf","reason":"bold"}'
    first_provenance = {}
    second_provenance = {}
    with patch.object(
        font_recommendation.llm, "_generate_response", return_value=response
    ) as request:
        first = font_recommendation.recommend_font(
            subject="test",
            script="test",
            language="en-US",
            app_config={"llm_provider": "openai", "openai_model_name": "one"},
            catalog=catalog,
            provenance=first_provenance,
        )
        second = font_recommendation.recommend_font(
            subject="test",
            script="test",
            language="en-US",
            app_config={"llm_provider": "openai", "openai_model_name": "one"},
            catalog=catalog,
            provenance=second_provenance,
        )

    assert first == second
    assert first_provenance == {"provider": "openai", "model": "one", "used": True}
    assert second_provenance == {"provider": "openai", "model": "one", "used": False}
    assert request.call_count == 1


def test_full_script_glyphs_are_checked_beyond_prompt_cache_limit():
    catalog = font_catalog(["BeVietnamPro-Bold.ttf"])
    response = '{"font_name":"BeVietnamPro-Bold.ttf","reason":"latin"}'
    long_script = "a" * 2000
    with patch.object(
        font_recommendation.llm, "_generate_response", return_value=response
    ):
        font_recommendation.recommend_font(
            subject="test",
            script=long_script,
            language="en-US",
            app_config={"llm_provider": "openai", "openai_model_name": "one"},
            catalog=catalog,
        )
        with pytest.raises(font_recommendation.FontRecommendationError):
            font_recommendation.recommend_font(
                subject="test",
                script=long_script + "汉",
                language="en-US",
                app_config={"llm_provider": "openai", "openai_model_name": "one"},
                catalog=catalog,
            )


def test_font_version_changes_invalidate_recommendation_cache():
    catalog = [{"font_name": "fake.ttf", "family": "Fake"}]
    response = '{"font_name":"fake.ttf","reason":"stable"}'
    version = {"st_mtime_ns": 1, "st_size": 100}

    class FakePath:
        def stat(self):
            return type("FakeStat", (), version)()

        def __str__(self):
            return "/bundled/fake.ttf"

    with (
        patch.object(font_recommendation, "resolve_font_path", return_value=FakePath()),
        patch.object(
            font_recommendation.video,
            "subtitle_font_supports_text",
            return_value=True,
        ),
        patch.object(
            font_recommendation.llm,
            "_generate_response",
            return_value=response,
        ) as request,
    ):
        for mtime_ns, size in ((1, 100), (2, 101)):
            version.update(st_mtime_ns=mtime_ns, st_size=size)
            font_recommendation.recommend_font(
                subject="test",
                script="all glyphs",
                language="en-US",
                app_config={"llm_provider": "openai", "openai_model_name": "one"},
                catalog=catalog,
            )

    assert request.call_count == 2


def test_unreadable_font_fails_closed():
    catalog = font_catalog(["BeVietnamPro-Bold.ttf"])
    with (
        patch.object(
            font_recommendation.llm,
            "_generate_response",
            return_value='{"font_name":"BeVietnamPro-Bold.ttf","reason":"bold"}',
        ),
        patch.object(
            font_recommendation.video,
            "subtitle_font_supports_text",
            return_value=False,
        ),
    ):
        with pytest.raises(font_recommendation.FontRecommendationError):
            font_recommendation.recommend_font(
                subject="test",
                script="Latin, 中文 ✓",
                language="auto",
                app_config={"llm_provider": "openai"},
                catalog=catalog,
            )


def test_public_video_params_cannot_claim_recommendation_provenance():
    params = VideoParams(
        video_subject="test",
        font_recommendation_reason="forged",
        font_recommendation_provider="openai",
        font_recommendation_model="gpt-custom",
    )
    assert not hasattr(params, "font_recommendation_reason")
    assert not hasattr(params, "font_recommendation_provider")
    assert not hasattr(params, "font_recommendation_model")
