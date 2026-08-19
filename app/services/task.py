import math
import os
import re
import shutil
import socket
import threading
import time
import inspect
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from functools import partial
from os import path
from uuid import uuid4

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import VideoConcatMode, VideoParams
from app.services import bgm as bgm_service
from app.services import (
    elevenlabs_music,
    llm,
    loomloom,
    material,
    sonilo,
    subtitle,
    subtitle_timing,
    task_artifacts,
    twelvelabs,
    video,
    voice,
)
from app.services import upload_post
from app.services import state as sm
from app.services import cancellation
from app.services.model_provenance import (
    add_model_usage,
    normalize_font_recommendation_metadata,
    normalize_model_identity,
    normalize_tts_settings,
    resolve_effective_model,
    resolve_effective_tts,
    resolve_tts_identity,
    runtime_config_for_model_identity,
    sanitize_model_usage,
)
from app.utils import file_security, utils


# 发布请求最长可等待数分钟，不能继续占用视频生成任务的并发名额。
# 固定大小的线程池将发布吞吐限制在可控范围内，同时让视频产物生成后
# 立即进入完成状态。
_cross_post_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="mpt-cross-post",
)
_cross_post_max_pending_tasks = max(
    1,
    int(config.app.get("upload_post_max_pending_tasks", 10)),
)
_cross_post_slots = threading.BoundedSemaphore(_cross_post_max_pending_tasks)
_cross_post_registry_lock = threading.RLock()
_cross_post_futures: dict[str, Future] = {}
_cross_post_process_owner = f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex}"
_ACTIVE_CROSS_POST_STATES = {
    const.CROSS_POST_STATE_PENDING,
    const.CROSS_POST_STATE_PROCESSING,
}
_CROSS_POST_STATE_WRITE_ATTEMPTS = 3
_CROSS_POST_STATE_RETRY_DELAY_SECONDS = 0.1
_LOOMLOOM_STATE_WRITE_ATTEMPTS = 3
_LOOMLOOM_STATE_RETRY_DELAY_SECONDS = 0.1
_INTERRUPTED_CROSS_POST_ERROR = (
    "cross-posting was interrupted before the process completed"
)
# 视频配乐服务只需实现 ``is_enabled`` 和 ``generate_bgm``。供应商差异集中在
# 文件扩展名、领域异常和 WebUI 警告代码；任务编排、0 音量短路及失败降级
# 全部复用同一路径，避免后续新增供应商时维护多份相似流程。
_VIDEO_MUSIC_PROVIDERS = {
    "sonilo": {
        "service": sonilo,
        "error_type": sonilo.SoniloError,
        "suffix": ".m4a",
        "warning_code": "sonilo_bgm_failed",
        "display_name": "Sonilo",
    },
    "elevenlabs": {
        "service": elevenlabs_music,
        "error_type": elevenlabs_music.ElevenLabsMusicError,
        "suffix": ".mp3",
        "warning_code": "elevenlabs_bgm_failed",
        "display_name": "ElevenLabs",
    },
}


def _persist_model_usage(task_id: str, usage: list[dict] | None) -> None:
    """Publish usage immediately after an attempted model stage."""
    if usage is None:
        return
    sm.state.patch_task(task_id, model_usage=sanitize_model_usage(usage))


def _checkpoint(task_id: str, stage: str) -> None:
    cancellation.checkpoint(task_id, stage)


def _cleanup_cancelled_artifacts(task_id: str, task: dict | None) -> None:
    """Remove only partial render files; keep completed artifacts and run IDs."""
    task_dir = utils.task_dir(task_id)
    preserved = set()
    for field in ("videos", "combined_videos", "bgm_files", "completed_artifacts", "artifacts"):
        for item in (task or {}).get(field) or []:
            if isinstance(item, str):
                preserved.add(os.path.realpath(item))
    for item in task_artifacts.completed_artifact_files(task_id):
        preserved.add(os.path.realpath(item))
    for root, _dirs, files in os.walk(task_dir):
        for name in files:
            if not (
                name.startswith(("temp-", "final-", "combined-"))
                or name.startswith(("sonilo-bgm-", "elevenlabs-bgm-"))
                or name == "ffmpeg-concat-list.txt"
            ):
                continue
            candidate = os.path.realpath(os.path.join(root, name))
            if candidate in preserved:
                continue
            try:
                os.remove(candidate)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning(f"failed to remove canceled artifact: path={candidate}, error={exc}")


def _mark_task_cancelled(task_id: str, stage: str = "", reason: str = "") -> dict | None:
    task = cancellation.finalize(task_id, stage=stage, reason=reason)
    if not task or task.get("state") != const.TASK_STATE_CANCELLED:
        return task
    if task.get("loomloom_run_id"):
        sm.state.patch_task(
            task_id,
            cancel_warning=(
                "LoomLoom accepted this paid run; local cancellation does not reverse "
                "the charge or stop the remote run."
            ),
        )
        task = sm.state.get_task(task_id)
    _cleanup_cancelled_artifacts(task_id, task)
    return task


def _effective_tts_context(
    params: VideoParams,
) -> tuple[dict[str, str], dict[str, object]]:
    """Return the public synthesis identity/settings actually used by TTS.

    Queue-time values are authoritative when present. Older direct callers and
    historical tasks fall back to a fresh public runtime snapshot so their
    fingerprint still describes the synthesis call they are about to make.
    """
    voice_name = str(getattr(params, "voice_name", "") or "")
    voice_rate = float(getattr(params, "voice_rate", 1.0) or 1.0)
    frozen_identity = normalize_model_identity(
        getattr(params, "frozen_tts_identity", None)
    )
    frozen_settings = normalize_tts_settings(
        getattr(params, "frozen_tts_settings", None)
    )

    if frozen_identity is None and frozen_settings is None:
        identity, settings = resolve_effective_tts(
            voice_name,
            voice_rate=voice_rate,
            voice_volume=getattr(params, "voice_volume", 1.0),
        )
        return identity, dict(settings)

    settings: dict[str, object] = dict(frozen_settings or {})
    effective_voice_name = str(settings.get("voice_name") or voice_name)
    identity = frozen_identity or resolve_tts_identity(effective_voice_name)
    if frozen_identity is None and settings.get("model"):
        identity = {**identity, "model": str(settings["model"])}

    # Keep the identity, fingerprint, and actual provider call on one canonical
    # queue-time model even if a malformed internal payload disagrees.
    settings["voice_name"] = effective_voice_name
    settings["voice_rate"] = float(settings.get("voice_rate", voice_rate) or 1.0)
    settings["model"] = identity["model"]
    return identity, settings


def _narration_fingerprint(
    params: VideoParams, video_script: str
) -> tuple[str, dict[str, str]]:
    identity, effective_settings = _effective_tts_context(params)
    synthesis_settings = {
        key: value
        for key, value in effective_settings.items()
        if key not in {"voice_name", "voice_rate", "model"}
    }
    signature = task_artifacts.stage_fingerprint(
        "narration",
        {
            "script": str(video_script or "").strip(),
            "voice_name": str(effective_settings.get("voice_name") or ""),
            "voice_rate": float(effective_settings.get("voice_rate", 1.0) or 1.0),
            "tts_provider": identity["provider"],
            "tts_model": identity["model"],
            "synthesis_settings": synthesis_settings,
        },
        version=1,
    )
    return signature, identity


def _subtitle_fingerprint(
    params: VideoParams,
    video_script: str,
    narration_fingerprint: str,
) -> str:
    return task_artifacts.stage_fingerprint(
        "subtitles",
        {
            "script": str(video_script or "").strip(),
            "narration": narration_fingerprint,
            "provider": str(config.app.get("subtitle_provider", "edge") or "").lower(),
            "segment_mode": str(
                getattr(params, "subtitle_segment_mode", "sentence") or "sentence"
            ),
            "segment_size": int(
                getattr(params, "subtitle_segment_size", 4) or 4
            ),
        },
        version=3,
    )


def _materials_fingerprint(
    params: VideoParams,
    video_terms,
    audio_duration: float,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
) -> str:
    concat_mode = getattr(params.video_concat_mode, "value", params.video_concat_mode)
    aspect = getattr(params.video_aspect, "value", params.video_aspect)
    source = str(params.video_source or "")
    source_identity: dict[str, object] = {}
    if source == "local":
        local_files = []
        for item in params.video_materials or []:
            candidate = path.realpath(str(getattr(item, "url", "") or ""))
            if path.isfile(candidate):
                local_files.append(
                    {
                        "sha256": task_artifacts.file_sha256(candidate),
                        "size": os.path.getsize(candidate),
                    }
                )
            else:
                local_files.append({"missing": True, "name": path.basename(candidate)})
        source_identity["local_files"] = local_files
    elif source == "loomloom":
        if loomloom_video_request is None:
            source_identity["confirmed_request"] = False
        else:
            source_identity.update(
                {
                    "confirmed_request": True,
                    "market_listing_id": str(
                        loomloom_video_request.settings.market_listing_id or ""
                    ),
                    "listing_version_id": str(
                        loomloom_video_request.listing_version_id or ""
                    ),
                    # The request UUID and credentials are intentionally omitted.
                    # Equivalent newly confirmed batches may safely reuse output.
                    "input_rows": [
                        dict(sorted(row.items()))
                        for row in loomloom_video_request.batch.input_rows
                    ],
                }
            )
    return task_artifacts.stage_fingerprint(
        "materials",
        {
            "terms": list(video_terms or []),
            "video_source": source,
            "source_identity": source_identity,
            "material_provider_mode": str(
                getattr(params, "material_provider_mode", "locked") or "locked"
            ),
            "material_providers": list(
                getattr(params, "material_providers", None) or []
            ),
            "aspect": str(aspect or ""),
            "concat_mode": str(concat_mode or ""),
            "clip_duration": int(params.video_clip_duration),
            "match_script_order": bool(params.match_materials_to_script),
            "required_duration": round(float(audio_duration) * int(params.video_count), 3),
        },
        version=1,
    )


def _record_reuse_observability(task_id: str, parent_task_id: str | None) -> list[str]:
    reused = task_artifacts.reused_stages(task_id)
    fields = {
        "parent_task_id": str(parent_task_id or "") or None,
        "reused_stages": reused,
    }
    try:
        sm.state.patch_task(task_id, **fields)
    except Exception as exc:
        logger.warning(f"failed to update reuse task state: task_id={task_id}, error={exc}")
    task_artifacts.patch_script_data(task_id, **fields)
    return reused


def _localize_material_artifacts(task_id: str, video_paths: list[str]) -> list[str]:
    """Place immutable material files under the task so lineage survives cache cleanup."""
    task_root = path.realpath(utils.task_dir(task_id))
    materials_root = path.join(task_root, "materials")
    os.makedirs(materials_root, exist_ok=True)
    localized: list[str] = []
    for index, source_path in enumerate(video_paths, start=1):
        source = path.realpath(str(source_path))
        if not path.isfile(source) or os.path.getsize(source) <= 0:
            continue
        try:
            if path.commonpath([task_root, source]) == task_root:
                localized.append(source)
                continue
        except ValueError:
            pass
        extension = path.splitext(source)[1].lower() or ".mp4"
        target = path.join(materials_root, f"material-{index}{extension}")
        if not path.exists(target):
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        localized.append(target)
    return localized


def _get_video_music_prompt(params: VideoParams) -> str:
    """
    读取当前视频配乐供应商实际使用的提示词。

    新任务统一使用供应商无关字段；旧 Sonilo CLI 参数和历史任务仍可能只有
    ``sonilo_bgm_prompt``，因此仅在 Sonilo 通用字段为空时读取旧字段。
    """
    prompt = str(params.video_music_prompt or "").strip()
    if params.bgm_type == "sonilo" and not prompt:
        prompt = str(params.sonilo_bgm_prompt or "").strip()
    return prompt


def is_task_busy(task: dict | None) -> bool:
    """判断任务是否仍在生成或发布，供所有删除入口复用。"""
    if not task:
        return False

    state = task.get("state")
    try:
        state = int(state)
    except (TypeError, ValueError):
        pass

    # 视频生成和跨平台发布都可能继续读取任务目录。统一视为忙碌状态，
    # 可以避免 API 与 WebUI 分别维护规则后出现一个允许删除、另一个禁止
    # 删除的不一致行为。
    return (
        state == const.TASK_STATE_PROCESSING
        or task.get("cross_post_state") in _ACTIVE_CROSS_POST_STATES
    )


def _register_cross_post_future(task_id: str, future: Future) -> None:
    """登记当前进程持有的发布 Future，供启动恢复和测试判断真实运行状态。"""
    with _cross_post_registry_lock:
        _cross_post_futures[task_id] = future


def _unregister_cross_post_future(task_id: str, future: Future | None = None) -> None:
    """仅移除匹配的 Future，避免旧回调误删同任务后续注册的新工作。"""
    with _cross_post_registry_lock:
        current = _cross_post_futures.get(task_id)
        if current is None or (future is not None and current is not future):
            return
        _cross_post_futures.pop(task_id, None)


def _is_cross_post_active_in_process(task_id: str) -> bool:
    """判断当前进程是否仍持有未结束的发布任务。"""
    with _cross_post_registry_lock:
        future = _cross_post_futures.get(task_id)
        return future is not None and not future.done()


def _is_windows_process_alive(process_id: int) -> bool:
    """通过只读 Win32 API 判断进程状态，避免用 os.kill 误终止进程。"""
    import ctypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    error_invalid_parameter = 87
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # ctypes 默认把未声明的返回值当作 32 位 int。Windows 64 位进程句柄可能
    # 因此被截断，必须显式声明 Win32 函数签名后再调用。
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id,
    )
    if not handle:
        error_code = ctypes.get_last_error()
        if error_code == error_invalid_parameter:
            return False
        if error_code == error_access_denied:
            # 进程存在但当前用户无查询权限时，必须保守地视为存活，避免错误
            # 回收其它账户正在执行的发布任务。
            return True
        logger.warning(
            "failed to open cross-post owner process on Windows, "
            f"process_id: {process_id}, error_code: {error_code}"
        )
        return True

    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            error_code = ctypes.get_last_error()
            logger.warning(
                "failed to read cross-post owner process state on Windows, "
                f"process_id: {process_id}, error_code: {error_code}"
            )
            return True
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _is_cross_post_owner_alive(owner: str | None) -> bool:
    """判断持久化发布任务的本机进程是否仍存在。"""
    if not owner:
        return False

    try:
        hostname, process_id_text, _ = owner.split(":", 2)
        process_id = int(process_id_text)
    except (TypeError, ValueError):
        logger.warning(f"invalid cross-post owner metadata: {owner}")
        return False

    # 无法可靠探测其它主机上的进程。共享 Redis 的多主机部署中必须保守地
    # 视为仍在运行，避免当前节点误删另一节点正在读取的视频文件。
    if hostname != socket.gethostname():
        return True

    # 当前进程内是否仍有真实发布工作，已经由 Future 注册表准确判断。运行到
    # 这里说明注册表中没有对应 Future，即使 owner 与当前进程完全一致，也应
    # 视为已中断；这可以覆盖终态写入持续失败、Future 已结束的场景。
    if process_id == os.getpid():
        return False

    # Windows 的 os.kill(pid, 0) 与 POSIX 语义不同，可能直接终止目标进程。
    # 使用只申请查询权限的 Win32 API，不向目标进程发送任何信号。
    if os.name == "nt":
        return _is_windows_process_alive(process_id)

    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        logger.warning(
            f"failed to inspect cross-post owner process, owner: {owner}, error: {exc}"
        )
        return True
    return True


def _mark_task_failed(
    task_id: str,
    stage: str,
    error: str,
    details: dict | None = None,
) -> dict:
    """记录结构化失败信息，并保留任务失败前已经到达的进度。"""
    existing_task = None
    try:
        existing_task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.warning(f"failed to read task state before failure update: {exc}")

    # 具体服务函数通常比编排层拥有更准确的错误原因。后续的空结果检查
    # 不能再用通用文案覆盖它，否则 API 调用方仍然只能看到模糊信息。
    if (
        existing_task
        and existing_task.get("state") == const.TASK_STATE_FAILED
        and existing_task.get("error")
    ):
        return existing_task

    message = str(error or "unknown task error").strip()
    progress = int((existing_task or {}).get("progress", 0) or 0)
    logger.error(f"task failed, task_id: {task_id}, stage: {stage}, error: {message}")
    failure = {
        "task_id": task_id,
        "state": const.TASK_STATE_FAILED,
        "progress": progress,
        "failed_stage": stage,
        "error": message,
    }
    # 某些外部任务已经创建了可用于恢复或排障的远端 ID。失败状态需要保留
    # 这些非敏感字段，但不能允许调用方覆盖统一的状态、进度和错误结构。
    failure_details = {
        key: value for key, value in dict(details or {}).items() if key not in failure
    }
    for key in ("model_identity", "model_usage"):
        if existing_task and key in existing_task and key not in failure_details:
            failure_details[key] = existing_task[key]
    artifact_manifest = task_artifacts.load_artifact_manifest(task_id) or {}
    failure_details.setdefault(
        "parent_task_id", artifact_manifest.get("parent_task_id")
    )
    failure_details.setdefault(
        "reused_stages", task_artifacts.reused_stages(task_id)
    )
    failure.update(failure_details)
    sm.state.update_task(
        task_id,
        state=failure["state"],
        progress=failure["progress"],
        failed_stage=failure["failed_stage"],
        error=failure["error"],
        **failure_details,
    )
    current = sm.state.get_task(task_id)
    if current and current.get("state") == const.TASK_STATE_CANCELLED:
        _cleanup_cancelled_artifacts(task_id, current)
        return current
    return failure


def generate_script(task_id, params, app_config=None, usage=None):
    logger.info("\n\n## generating video script")
    video_script = params.video_script.strip()
    if not video_script:
        llm_kwargs = {
            "video_subject": params.video_subject,
            "language": params.video_language,
            "paragraph_number": params.paragraph_number,
            "video_script_prompt": params.video_script_prompt,
            "custom_system_prompt": params.custom_system_prompt,
        }
        if app_config is not None:
            llm_kwargs["app_config"] = app_config
        if usage is not None:
            llm_kwargs["usage"] = usage
        try:
            video_script = llm.generate_script(**llm_kwargs)
        finally:
            _persist_model_usage(task_id, usage)
    else:
        logger.debug(f"video script: \n{video_script}")
        identity = resolve_effective_model(app_config)
        add_model_usage(
            usage,
            stage="script",
            provider=identity["provider"],
            model=identity["model"],
            used=False,
        )
        _persist_model_usage(task_id, usage)

    if not video_script:
        _mark_task_failed(task_id, "script", "failed to generate video script")
        return None

    return video_script


def generate_terms(task_id, params, video_script, app_config=None, usage=None):
    logger.info("\n\n## generating video terms")
    video_terms = params.video_terms
    if not video_terms:
        # 开启素材按文案顺序匹配后，关键词本身也必须按脚本叙事顺序生成；
        # 否则后续即使顺序下载和顺序拼接，也只能复用一组全局主题词，
        # 无法改善“后面内容的画面提前出现”的问题。
        terms_kwargs = {
            "video_subject": params.video_subject,
            "video_script": video_script,
            "amount": 8 if params.match_materials_to_script else 5,
            "match_script_order": params.match_materials_to_script,
        }
        if app_config is not None:
            terms_kwargs["app_config"] = app_config
        if usage is not None:
            terms_kwargs["usage"] = usage
        try:
            video_terms = llm.generate_terms(**terms_kwargs)
        finally:
            _persist_model_usage(task_id, usage)
    else:
        if isinstance(video_terms, str):
            video_terms = [term.strip() for term in re.split(r"[,，]", video_terms)]
        elif isinstance(video_terms, list):
            video_terms = [term.strip() for term in video_terms]
        else:
            raise ValueError("video_terms must be a string or a list of strings.")

        logger.debug(f"video terms: {utils.to_json(video_terms)}")
        identity = resolve_effective_model(app_config)
        add_model_usage(
            usage,
            stage="keywords",
            provider=identity["provider"],
            model=identity["model"],
            used=False,
        )
        _persist_model_usage(task_id, usage)

    if not video_terms:
        _mark_task_failed(
            task_id,
            "terms",
            "failed to generate video search terms",
        )
        return None

    # 可选的 TwelveLabs Marengo 语义重排：未启用时返回原顺序，无任何副作用。
    # 顺序匹配模式下关键词顺序本身就是脚本叙事顺序，必须保持原样，故跳过。
    if not params.match_materials_to_script:
        video_terms = twelvelabs.rerank_terms_by_subject(
            video_subject=params.video_subject,
            search_terms=video_terms,
        )

    return video_terms


def save_script_data(
    task_id,
    video_script,
    video_terms,
    params,
    model_usage=None,
    model_identity=None,
):
    script_data = {
        "script": video_script,
        "search_terms": video_terms,
        "params": params,
        "model_usage": sanitize_model_usage(model_usage),
        "model_identity": normalize_model_identity(model_identity),
        "parent_task_id": getattr(params, "reuse_from_task_id", None),
        "reused_stages": task_artifacts.reused_stages(task_id),
    }
    task_artifacts.write_script_data(task_id, script_data)


def resolve_custom_audio_file(task_id: str, custom_audio_file: str | None) -> str:
    requested_file = (custom_audio_file or "").strip()
    if not requested_file:
        return ""

    task_dir = utils.task_dir(task_id)
    try:
        return file_security.resolve_path_within_directory(
            task_dir,
            requested_file,
        )
    except ValueError as exc:
        task_dir_error = exc

    server_audio_file = path.realpath(
        requested_file
        if path.isabs(requested_file)
        else path.join(utils.root_dir(), requested_file)
    )
    if not path.isabs(requested_file):
        project_root = path.realpath(utils.root_dir())
        try:
            if path.commonpath([project_root, server_audio_file]) != project_root:
                raise ValueError(
                    "relative custom audio paths must stay within the project directory"
                )
        except ValueError as exc:
            raise ValueError(
                "custom audio file must be task-local or an existing server-side file"
            ) from exc

    if not path.isfile(server_audio_file):
        raise ValueError(
            "custom audio file does not exist or is not a file"
        ) from task_dir_error

    return server_audio_file


def _resolve_reusable_voice_preview(
    task_id: str,
    params,
    video_script: str,
    voice_preview: dict | None,
) -> tuple[str, float, object] | None:
    """
    校验并解析 WebUI 提交的完整试听缓存。

    该载荷不是公开 API 参数，只能来自当前进程的 WebUI。即便如此，后台任务
    仍重新核对文案和全部配音参数，并限制音频位于当前任务目录；任何不一致都
    回退普通 TTS，不让过期试听污染正式成片。
    """
    if not voice_preview:
        return None

    expected_values = {
        "script": str(video_script or "").strip(),
        "voice_name": params.voice_name,
        "voice_rate": float(params.voice_rate),
        "voice_volume": float(params.voice_volume),
    }
    if not math.isclose(float(params.voice_volume), 1.0) or any(
        voice_preview.get(key) != value for key, value in expected_values.items()
    ):
        logger.info(
            f"skip stale voice preview cache, task_id: {task_id}, "
            "reason: voice parameters changed"
        )
        return None

    preview_file = path.realpath(str(voice_preview.get("audio_file") or ""))
    task_root = path.realpath(utils.task_dir(task_id))
    try:
        preview_is_task_local = path.commonpath([task_root, preview_file]) == task_root
    except ValueError:
        preview_is_task_local = False

    duration = voice_preview.get("duration")
    sub_maker = voice_preview.get("sub_maker")
    if (
        not preview_is_task_local
        or not path.isfile(preview_file)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration <= 0
        or sub_maker is None
    ):
        logger.warning(
            f"skip invalid voice preview cache, task_id: {task_id}, "
            f"audio_file: {preview_file or '<empty>'}"
        )
        return None

    logger.info(
        f"using full voice preview audio, task_id: {task_id}, duration: {duration:.2f}s"
    )
    return preview_file, math.ceil(duration), sub_maker


def _publish_narration_stage(
    task_id: str,
    params: VideoParams,
    video_script: str,
    audio_file: str,
    audio_duration: float,
    sub_maker,
) -> None:
    """Persist audio plus a portable timing sidecar after successful synthesis."""
    fingerprint, identity = _narration_fingerprint(params, video_script)
    timing_file = path.join(utils.task_dir(task_id), "narration-cues.json")
    tokens = subtitle_timing.tokens_from_sub_maker(sub_maker)
    files = [audio_file]
    if tokens and subtitle_timing.write_timing_file(timing_file, tokens):
        files.append(timing_file)
    try:
        task_artifacts.record_stage(
            task_id,
            "narration",
            fingerprint,
            files,
            metadata={
                "duration": float(audio_duration),
                "provider": identity["provider"],
                "model": identity["model"],
                "has_timing": bool(tokens),
            },
            parent_task_id=getattr(params, "reuse_from_task_id", None),
        )
    except ValueError as exc:
        # Artifact reuse is an optimization; a server-side custom path or a disk
        # issue must not turn an otherwise valid narration into a failed task.
        logger.warning(
            f"narration artifact was not cached: task_id={task_id}, error={exc}"
        )


def generate_audio(task_id, params, video_script, voice_preview=None, usage=None):
    """
    Generate audio for the video script.
    If a custom audio file is provided, it will be used directly.
    There will be no subtitle maker object returned in this case.
    Otherwise, TTS will be used to generate the audio.
    Returns:
        - audio_file: path to the generated or provided audio file
        - audio_duration: duration of the audio in seconds
        - sub_maker: subtitle maker object if TTS is used, None otherwise
    """
    logger.info("\n\n## generating audio")
    # /audio 和 /subtitle 请求模型不包含 custom_audio_file，
    # 这里统一做兼容读取，避免直调接口时抛属性错误。
    requested_custom_audio_file = getattr(params, "custom_audio_file", None)
    try:
        custom_audio_file = resolve_custom_audio_file(
            task_id, requested_custom_audio_file
        )
    except ValueError as exc:
        _mark_task_failed(
            task_id,
            "audio",
            f"invalid custom audio file: {exc}",
        )
        return None, None, None

    if not custom_audio_file:
        identity, effective_tts_settings = _effective_tts_context(params)
        narration_fingerprint, _ = _narration_fingerprint(params, video_script)
        parent_task_id = getattr(params, "reuse_from_task_id", None)
        parent_manifest = (
            task_artifacts.load_artifact_manifest(parent_task_id)
            if parent_task_id
            else None
        )
        parent_narration = ((parent_manifest or {}).get("stages") or {}).get(
            "narration", {}
        )
        subtitle_enabled = bool(getattr(params, "subtitle_enabled", False))
        has_required_timing = bool(
            (parent_narration.get("metadata") or {}).get("has_timing")
        )
        reused = None
        if not subtitle_enabled or has_required_timing:
            reused = task_artifacts.reuse_stage(
                parent_task_id=parent_task_id or "",
                task_id=task_id,
                stage="narration",
                fingerprint=narration_fingerprint,
            )
        if reused:
            files_by_name = {
                path.basename(file_path): file_path for file_path in reused["files"]
            }
            audio_file = files_by_name.get("audio.mp3")
            timing_file = files_by_name.get("narration-cues.json")
            duration = reused["metadata"].get("duration")
            tokens = (
                subtitle_timing.load_timing_file(timing_file) if timing_file else []
            )
            sub_maker = subtitle_timing.sub_maker_from_tokens(tokens)
            if (
                audio_file
                and path.isfile(audio_file)
                and isinstance(duration, (int, float))
                and math.isfinite(float(duration))
                and float(duration) > 0
                and (sub_maker is not None or not subtitle_enabled)
            ):
                logger.info(
                    f"reusing narration artifacts: task_id={task_id}, "
                    f"parent_task_id={parent_task_id}"
                )
                reuse_identity = reused.get("metadata") or identity
                add_model_usage(
                    usage,
                    stage="tts",
                    provider=str(reuse_identity.get("provider") or identity["provider"]),
                    model=str(reuse_identity.get("model") or identity["model"]),
                    used=False,
                )
                _record_reuse_observability(task_id, parent_task_id)
                return audio_file, math.ceil(float(duration)), sub_maker
            task_artifacts.discard_stage(task_id, "narration", delete_files=True)

        reusable_preview = _resolve_reusable_voice_preview(
            task_id,
            params,
            video_script,
            voice_preview,
        )
        if reusable_preview:
            add_model_usage(
                usage,
                stage="tts",
                provider=identity["provider"],
                model=identity["model"],
                used=False,
            )
            _publish_narration_stage(
                task_id,
                params,
                video_script,
                reusable_preview[0],
                reusable_preview[1],
                reusable_preview[2],
            )
            return reusable_preview

        add_model_usage(
            usage,
            stage="tts",
            provider=identity["provider"],
            model=identity["model"],
            used=not voice.is_no_voice(params.voice_name),
        )
        logger.info("no custom audio file provided, using TTS to generate audio.")
        audio_file = path.join(utils.task_dir(task_id), "audio.mp3")
        sub_maker = voice.tts(
            text=video_script,
            voice_name=voice.parse_voice_name(params.voice_name),
            voice_rate=params.voice_rate,
            voice_file=audio_file,
            tts_settings=effective_tts_settings,
        )
        if sub_maker is None:
            _mark_task_failed(
                task_id,
                "audio",
                "failed to synthesize audio; verify the selected voice and TTS connectivity",
            )
            return None, None, None
        audio_duration = math.ceil(voice.get_audio_duration(sub_maker))
        if audio_duration == 0:
            _mark_task_failed(task_id, "audio", "generated audio duration is zero")
            return None, None, None
        _publish_narration_stage(
            task_id,
            params,
            video_script,
            audio_file,
            audio_duration,
            sub_maker,
        )
        return audio_file, audio_duration, sub_maker
    else:
        add_model_usage(
            usage,
            stage="tts",
            provider="custom-audio",
            model="uploaded",
            used=False,
        )
        logger.info(f"using custom audio file: {custom_audio_file}")
        audio_duration = voice.get_audio_duration(custom_audio_file)
        if audio_duration == 0:
            _mark_task_failed(
                task_id,
                "audio",
                "custom audio duration is zero",
            )
            return None, None, None
        return custom_audio_file, audio_duration, None


def generate_subtitle(task_id, params, video_script, sub_maker, audio_file):
    """
    Generate subtitle for the video script.
    If subtitle generation is disabled or no subtitle maker is provided, it will return an empty string.
    Otherwise, it will generate the subtitle using the specified provider.
    Returns:
        - subtitle_path: path to the generated subtitle file
    """
    logger.info("\n\n## generating subtitle")
    if not params.subtitle_enabled:
        return ""

    subtitle_path = path.join(utils.task_dir(task_id), "subtitle.srt")
    subtitle_provider = config.app.get("subtitle_provider", "edge").strip().lower()
    word_timings = None
    logger.info(f"\n\n## generating subtitle, provider: {subtitle_provider}")

    narration_fingerprint, _ = _narration_fingerprint(params, video_script)
    subtitle_fingerprint = _subtitle_fingerprint(
        params, video_script, narration_fingerprint
    )
    parent_task_id = getattr(params, "reuse_from_task_id", None)
    reused = task_artifacts.reuse_stage(
        parent_task_id=parent_task_id or "",
        task_id=task_id,
        stage="subtitles",
        fingerprint=subtitle_fingerprint,
    )
    if reused:
        cached_subtitle = next(
            (
                file_path
                for file_path in reused["files"]
                if path.basename(file_path) == "subtitle.srt"
            ),
            "",
        )
        if cached_subtitle and subtitle.file_to_subtitles(cached_subtitle):
            logger.info(
                f"reusing subtitle artifact: task_id={task_id}, "
                f"parent_task_id={parent_task_id}"
            )
            _record_reuse_observability(task_id, parent_task_id)
            return cached_subtitle
        task_artifacts.discard_stage(task_id, "subtitles", delete_files=True)

    if not subtitle_provider:
        logger.info("subtitle provider is empty, skip subtitle generation")
        return ""

    if sub_maker is None and subtitle_provider != "whisper":
        # 自定义音频不会经过 TTS，因此没有 Edge/Azure 等 TTS 返回的
        # sub_maker 时间轴。只有 Whisper 可以直接从音频文件转写字幕；
        # 其他字幕提供方继续保持原有行为，避免生成错误的空时间轴。
        logger.warning(
            "subtitle maker is missing, skip subtitle generation for provider: "
            f"{subtitle_provider}"
        )
        return ""

    if subtitle_provider == "edge":
        word_timings = voice.create_subtitle(
            text=video_script, sub_maker=sub_maker, subtitle_file=subtitle_path
        )
        if not os.path.exists(subtitle_path):
            # Edge 字幕偶尔会因为时间轴与文案无法匹配而没有产出文件。这里不能
            # 自动切换到 Whisper，否则首次失败会在用户不知情的情况下下载数 GB
            # 的模型。只有显式配置 Whisper 时才允许加载模型，Edge 失败则保留
            # 无字幕视频并记录原因，避免意外的网络和磁盘开销。
            logger.warning(
                "edge subtitle generation did not produce a subtitle file; "
                "skip subtitles without falling back to whisper"
            )
            return ""

    if subtitle_provider == "whisper":
        word_timings = subtitle.create(audio_file=audio_file, subtitle_file=subtitle_path)
        logger.info("\n\n## correcting subtitle")
        subtitle.correct(subtitle_file=subtitle_path, video_script=video_script)

    subtitle_lines = subtitle.file_to_subtitles(subtitle_path)
    if not subtitle_lines:
        logger.warning(f"subtitle file is invalid: {subtitle_path}")
        return ""

    if not subtitle.segment_subtitle_file(
        subtitle_path,
        mode=getattr(params, "subtitle_segment_mode", "sentence"),
        size=getattr(params, "subtitle_segment_size", 4),
        word_timings=word_timings,
    ):
        logger.warning("subtitle density processing failed; keeping generated subtitles")

    try:
        task_artifacts.record_stage(
            task_id,
            "subtitles",
            subtitle_fingerprint,
            [subtitle_path],
            metadata={
                "provider": subtitle_provider,
                "segment_mode": str(
                    getattr(params, "subtitle_segment_mode", "sentence")
                ),
                "segment_size": int(getattr(params, "subtitle_segment_size", 4)),
            },
            parent_task_id=parent_task_id,
        )
    except ValueError as exc:
        logger.warning(f"subtitle artifact was not cached: task_id={task_id}, error={exc}")

    return subtitle_path


def get_video_materials(
    task_id,
    params,
    video_terms,
    audio_duration,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
):
    _checkpoint(task_id, "materials")
    if params.video_source == "local":
        logger.info("\n\n## preprocess local materials")
        materials = video.preprocess_video(
            materials=params.video_materials,
            clip_duration=params.video_clip_duration,
            task_id=task_id,
        )
        if not materials:
            _mark_task_failed(
                task_id,
                "materials",
                "no valid local video materials were found",
            )
            return None
        _checkpoint(task_id, "materials")
        return [material_info.url for material_info in materials]
    elif params.video_source == "loomloom":
        if not isinstance(
            loomloom_video_request, loomloom.LoomLoomConfirmedVideoRequest
        ):
            _mark_task_failed(
                task_id,
                "materials",
                "LoomLoom video generation requires a confirmed quote",
            )
            return None

        request = loomloom_video_request
        logger.info(
            "\n\n## generating "
            f"{len(request.batch.input_rows)} video materials with LoomLoom"
        )
        run_id = ""
        try:
            request.validate()
            backend = loomloom.LoomLoomVideoBackend(request.settings)
            execution = backend.execute(
                request.batch,
                client_request_id=request.client_request_id,
                listing_version_id=request.listing_version_id,
                confirm=True,
            )
            run_id = execution.run_id
            # execute 返回即表示付费任务已经由远端接受。必须先把 run ID 写入
            # 进程日志，即使 Redis 等状态后端随后不可用，运维人员仍能凭日志
            # 在胜算云侧定位任务，不能让唯一标识只存在于局部变量中。
            logger.info(
                "LoomLoom paid video run created: "
                f"task_id={task_id}, run_id={run_id}, "
                f"listing_version_id={request.listing_version_id}"
            )
            # 付费任务一旦创建就立即记录远端 ID。即使后续轮询超时，日志和任务
            # 状态仍能帮助用户或平台支持人员定位并找回已经生成的产物。状态后端
            # 故障只能降低可观测性，不能中断已经开始计费的远端任务和产物下载。
            _record_loomloom_run_reference(
                task_id=task_id,
                run_id=run_id,
                listing_version_id=request.listing_version_id,
            )
            wait_for_run = backend.wait_for_run
            if "task_id" in inspect.signature(wait_for_run).parameters:
                wait_for_run(run_id, task_id=task_id)
            else:
                # Compatibility with existing backend test doubles/extensions
                # that still expose the pre-cancellation one-argument method.
                wait_for_run(run_id)
            _checkpoint(task_id, "materials")
            return list(
                backend.download_video_results(
                    run_id,
                    utils.task_dir(task_id),
                    task_id=task_id,
                )
            )
        except (loomloom.LoomLoomError, ValueError) as exc:
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details={
                    "loomloom_run_id": run_id,
                    "loomloom_listing_version_id": request.listing_version_id,
                },
            )
            return None
    else:
        logger.info(f"\n\n## downloading videos from {params.video_source}")
        # 顺序匹配模式只在用户显式开启时生效。这里强制素材下载按关键词顺序
        # 轮询，避免某个早期关键词下载太多素材，把后续脚本主题挤出最终时间线。
        downloaded_videos = material.download_videos(
            task_id=task_id,
            search_terms=video_terms,
            source=params.video_source,
            video_aspect=params.video_aspect,
            video_concat_mode=(
                VideoConcatMode.sequential
                if params.match_materials_to_script
                else params.video_concat_mode
            ),
            audio_duration=audio_duration * params.video_count,
            max_clip_duration=params.video_clip_duration,
            match_script_order=params.match_materials_to_script,
            material_provider_mode=params.material_provider_mode,
            material_providers=params.material_providers,
        )
        _checkpoint(task_id, "materials")
        if not downloaded_videos:
            _mark_task_failed(
                task_id,
                "materials",
                f"failed to download video materials from {params.video_source}",
            )
            return None
        return downloaded_videos


def prepare_video_materials(
    task_id: str,
    params: VideoParams,
    video_terms,
    audio_duration: float,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
) -> list[str] | None:
    """Reuse or produce the immutable material set for this child task."""
    fingerprint = _materials_fingerprint(
        params,
        video_terms,
        audio_duration,
        loomloom_video_request=loomloom_video_request,
    )
    parent_task_id = getattr(params, "reuse_from_task_id", None)
    reused = task_artifacts.reuse_stage(
        parent_task_id=parent_task_id or "",
        task_id=task_id,
        stage="materials",
        fingerprint=fingerprint,
    )
    if reused and reused["files"]:
        logger.info(
            f"reusing material artifacts: task_id={task_id}, "
            f"parent_task_id={parent_task_id}, count={len(reused['files'])}"
        )
        _record_reuse_observability(task_id, parent_task_id)
        return list(reused["files"])

    downloaded = get_video_materials(
        task_id,
        params,
        video_terms,
        audio_duration,
        loomloom_video_request=loomloom_video_request,
    )
    if not downloaded:
        return None
    localized = _localize_material_artifacts(task_id, list(downloaded))
    result = localized if len(localized) == len(downloaded) else list(downloaded)
    if len(localized) == len(downloaded):
        try:
            task_artifacts.record_stage(
                task_id,
                "materials",
                fingerprint,
                localized,
                metadata={
                    "count": len(localized),
                    "source": str(params.video_source or ""),
                },
                parent_task_id=parent_task_id,
            )
        except ValueError as exc:
            logger.warning(
                f"material artifacts were not cached: task_id={task_id}, error={exc}"
            )
    return result


def _record_loomloom_run_reference(
    *, task_id: str, run_id: str, listing_version_id: str
) -> bool | None:
    """
    尽最大努力保存已创建的付费 LoomLoom Run，不让状态故障中断远端任务。

    返回 True 表示保存成功，False 表示任务记录已经不存在，None 表示状态后端
    在有限重试后仍不可用。调用方无论得到哪种结果都应继续轮询和下载，因为
    execute 已经产生外部付费副作用，停止本地流程只会让产物更难找回。
    """
    fields = {
        "loomloom_run_id": run_id,
        "loomloom_listing_version_id": listing_version_id,
    }
    for attempt in range(1, _LOOMLOOM_STATE_WRITE_ATTEMPTS + 1):
        try:
            updated = sm.state.patch_task(task_id, **fields)
        except Exception as exc:
            if attempt >= _LOOMLOOM_STATE_WRITE_ATTEMPTS:
                logger.exception(
                    "failed to persist LoomLoom paid run after retries: "
                    f"task_id={task_id}, run_id={run_id}, attempts={attempt}, "
                    f"error={exc}"
                )
                return None
            logger.warning(
                "retry LoomLoom paid run state update: "
                f"task_id={task_id}, run_id={run_id}, attempt={attempt}, "
                f"error={exc}"
            )
            time.sleep(_LOOMLOOM_STATE_RETRY_DELAY_SECONDS)
            continue

        if updated is False:
            logger.warning(
                "could not persist LoomLoom paid run because task is missing: "
                f"task_id={task_id}, run_id={run_id}"
            )
        return updated

    return None


def _combined_video_fingerprint(
    params: VideoParams,
    downloaded_videos: list[str],
    audio_duration: float,
    index: int,
) -> str:
    if params.match_materials_to_script:
        effective_concat_mode = VideoConcatMode.sequential.value
    elif int(params.video_count) == 1:
        effective_concat_mode = str(
            getattr(params.video_concat_mode, "value", params.video_concat_mode)
        )
    else:
        effective_concat_mode = VideoConcatMode.random.value
    material_digests = [
        task_artifacts.file_sha256(video_path)
        for video_path in downloaded_videos
        if path.isfile(video_path)
    ]
    return task_artifacts.stage_fingerprint(
        f"combined_video_{index}",
        {
            "materials": material_digests,
            "audio_duration": round(float(audio_duration), 3),
            "aspect": str(getattr(params.video_aspect, "value", params.video_aspect)),
            "concat_mode": effective_concat_mode,
            "transition": str(
                getattr(params.video_transition_mode, "value", params.video_transition_mode)
            ),
            "clip_duration": int(params.video_clip_duration),
            "clip_speed": float(params.video_clip_speed or 1.0),
            "match_script_order": bool(params.match_materials_to_script),
            "output_index": int(index),
            "video_count": int(params.video_count),
        },
        version=1,
    )


def _generated_bgm_fingerprint(
    params: VideoParams,
    combined_video_path: str,
    audio_duration: float,
    index: int,
) -> str | None:
    # A mocked or failed combine may not leave an artifact. BGM generation must
    # retain its historical behavior in that case; it simply cannot be reused.
    if not path.isfile(combined_video_path) or os.path.getsize(combined_video_path) <= 0:
        return None
    return task_artifacts.stage_fingerprint(
        f"generated_bgm_{index}",
        {
            "combined_video": task_artifacts.file_sha256(combined_video_path),
            "provider": str(params.bgm_type or ""),
            "prompt": _get_video_music_prompt(params),
            "duration": round(float(audio_duration), 3),
            "output_index": int(index),
        },
        version=1,
    )


def _selected_bgm_fingerprint(params: VideoParams, index: int) -> str:
    requested_file = str(params.bgm_file or "")
    requested_digest = ""
    if requested_file:
        resolved = video.get_bgm_file(
            bgm_type=str(params.bgm_type or ""), bgm_file=requested_file
        )
        if resolved and path.isfile(resolved):
            requested_digest = task_artifacts.file_sha256(resolved)
    return task_artifacts.stage_fingerprint(
        f"selected_bgm_{index}",
        {
            "bgm_type": str(params.bgm_type or ""),
            "requested_file": requested_file,
            "requested_digest": requested_digest,
            "output_index": int(index),
        },
        version=1,
    )


def _prepare_selected_bgm(
    task_id: str,
    params: VideoParams,
    index: int,
    parent_task_id: str | None,
) -> str:
    """Freeze random/custom BGM selection so style-only children reuse it."""
    fingerprint = _selected_bgm_fingerprint(params, index)
    reused = task_artifacts.reuse_stage(
        parent_task_id=parent_task_id or "",
        task_id=task_id,
        stage=f"selected_bgm_{index}",
        fingerprint=fingerprint,
    )
    if reused:
        _record_reuse_observability(task_id, parent_task_id)
        return reused["files"][0]

    selected = video.get_bgm_file(
        bgm_type=str(params.bgm_type or ""),
        bgm_file=str(params.bgm_file or ""),
    )
    if not selected or not path.isfile(selected) or os.path.getsize(selected) <= 0:
        return ""
    extension = path.splitext(selected)[1].lower() or ".mp3"
    target = path.join(utils.task_dir(task_id), f"selected-bgm-{index}{extension}")
    if not path.exists(target):
        try:
            os.link(selected, target)
        except OSError:
            shutil.copy2(selected, target)
    try:
        task_artifacts.record_stage(
            task_id,
            f"selected_bgm_{index}",
            fingerprint,
            [target],
            metadata={
                "source_type": str(params.bgm_type or ""),
                "output_index": index,
            },
            parent_task_id=parent_task_id,
        )
    except ValueError as exc:
        logger.warning(
            f"selected BGM artifact was not cached: task_id={task_id}, "
            f"index={index}, error={exc}"
        )
    return target


def generate_final_videos(
    task_id, params, downloaded_videos, audio_file, subtitle_path, audio_duration
):
    final_video_paths = []
    combined_video_paths = []
    warnings = []
    completed_bgm_paths = []
    video_music_provider = _VIDEO_MUSIC_PROVIDERS.get(params.bgm_type)
    video_music_requested = (
        video_music_provider is not None
        and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
    )
    # 多视频生成默认会打散素材以增加差异；但“按文案顺序匹配素材”追求的是
    # 时间线稳定性和可解释性，所以开启后所有输出都使用顺序拼接。
    if params.match_materials_to_script:
        video_concat_mode = VideoConcatMode.sequential
    elif params.video_count == 1:
        video_concat_mode = params.video_concat_mode
    else:
        video_concat_mode = VideoConcatMode.random
    video_transition_mode = params.video_transition_mode
    parent_task_id = getattr(params, "reuse_from_task_id", None)

    _progress = 50
    for i in range(params.video_count):
        index = i + 1
        _checkpoint(task_id, f"combine:{index}:before")
        combined_video_path = path.join(
            utils.task_dir(task_id), f"combined-{index}.mp4"
        )
        combined_fingerprint = _combined_video_fingerprint(
            params, downloaded_videos, audio_duration, index
        )
        reused_combined = task_artifacts.reuse_stage(
            parent_task_id=parent_task_id or "",
            task_id=task_id,
            stage=f"combined_video_{index}",
            fingerprint=combined_fingerprint,
        )
        if reused_combined:
            combined_video_path = reused_combined["files"][0]
            logger.info(
                f"reusing combined video: task_id={task_id}, index={index}, "
                f"parent_task_id={parent_task_id}"
            )
            _record_reuse_observability(task_id, parent_task_id)
        else:
            logger.info(f"\n\n## combining video: {index} => {combined_video_path}")
            video.combine_videos(
                combined_video_path=combined_video_path,
                video_paths=downloaded_videos,
                audio_file=audio_file,
                video_aspect=params.video_aspect,
                video_concat_mode=video_concat_mode,
                video_transition_mode=video_transition_mode,
                max_clip_duration=params.video_clip_duration,
                threads=params.n_threads,
                clip_speed=params.video_clip_speed,
                task_id=task_id,
            )
            if path.isfile(combined_video_path) and os.path.getsize(combined_video_path) > 0:
                try:
                    task_artifacts.record_stage(
                        task_id,
                        f"combined_video_{index}",
                        combined_fingerprint,
                        [combined_video_path],
                        metadata={"output_index": index},
                        parent_task_id=parent_task_id,
                    )
                except ValueError as exc:
                    logger.warning(
                        f"combined video artifact was not cached: "
                        f"task_id={task_id}, index={index}, error={exc}"
                    )
        combined_video_paths.append(combined_video_path)
        sm.state.patch_task(
            task_id,
            combined_videos=list(combined_video_paths),
            completed_artifacts=list(combined_video_paths),
        )
        _checkpoint(task_id, f"combine:{index}:after")

        _progress += 50 / params.video_count / 2
        sm.state.update_task(task_id, progress=_progress)

        final_video_path = path.join(utils.task_dir(task_id), f"final-{index}.mp4")

        # 视频配乐模式先明确禁用默认 BGM 解析，避免旧任务残留的 bgm_file 被
        # 误用。只有音量大于 0 才生成代理并调用付费 API；0 音量统一跳过。
        bgm_file_override = "" if video_music_provider else None
        bgm_file_override_should_loop = False
        if video_music_requested:
            _checkpoint(task_id, f"bgm:{index}:before")
            service = video_music_provider["service"]
            display_name = video_music_provider["display_name"]
            warning_code = video_music_provider["warning_code"]
            generated_bgm_path = path.join(
                utils.task_dir(task_id),
                (f"{params.bgm_type}-bgm-{index}{video_music_provider['suffix']}"),
            )
            bgm_fingerprint = _generated_bgm_fingerprint(
                params, combined_video_path, audio_duration, index
            )
            reused_bgm = (
                task_artifacts.reuse_stage(
                    parent_task_id=parent_task_id or "",
                    task_id=task_id,
                    stage=f"generated_bgm_{index}",
                    fingerprint=bgm_fingerprint,
                )
                if bgm_fingerprint
                else None
            )
            if reused_bgm:
                bgm_file_override = reused_bgm["files"][0]
                logger.info(
                    f"reusing generated BGM: task_id={task_id}, index={index}, "
                    f"parent_task_id={parent_task_id}"
                )
                _record_reuse_observability(task_id, parent_task_id)
            else:
                try:
                    service.generate_bgm(
                        video_path=combined_video_path,
                        output_path=generated_bgm_path,
                        video_duration=audio_duration,
                        prompt=_get_video_music_prompt(params),
                    )
                    bgm_file_override = generated_bgm_path
                    try:
                        if not bgm_fingerprint:
                            raise ValueError("combined video is unavailable for fingerprinting")
                        task_artifacts.record_stage(
                            task_id,
                            f"generated_bgm_{index}",
                            bgm_fingerprint,
                            [generated_bgm_path],
                            metadata={
                                "provider": str(params.bgm_type or ""),
                                "output_index": index,
                            },
                            parent_task_id=parent_task_id,
                        )
                    except ValueError as artifact_error:
                        logger.warning(
                            f"generated BGM artifact was not cached: "
                            f"task_id={task_id}, index={index}, error={artifact_error}"
                        )
                except video_music_provider["error_type"] as exc:
                    # 视频、旁白和字幕都已生成时，第三方配乐临时失败不应浪费整条
                    # 任务。当前视频明确禁用 BGM，并把降级结果返回 WebUI 提醒用户。
                    logger.warning(
                        f"{display_name} BGM generation failed: task_id={task_id}, "
                        f"video_index={index}, error={exc}"
                    )
                    bgm_file_override = ""
                    warnings.append({"code": warning_code, "video_index": index})
            if bgm_file_override:
                completed_bgm_paths.append(bgm_file_override)
                sm.state.patch_task(
                    task_id,
                    bgm_files=list(completed_bgm_paths),
                    completed_artifacts=list(
                        combined_video_paths + completed_bgm_paths
                    ),
                )
            _checkpoint(task_id, f"bgm:{index}:after")
        elif bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume):
            # Resolve the random/custom choice once and make it an immutable
            # task artifact. It still loops like the legacy in-render path.
            bgm_file_override = _prepare_selected_bgm(
                task_id, params, index, parent_task_id
            )
            bgm_file_override_should_loop = True

        logger.info(f"\n\n## generating video: {index} => {final_video_path}")
        _checkpoint(task_id, f"output:{index}:before")
        bgm_mix_succeeded = video.generate_video(
            video_path=combined_video_path,
            audio_path=audio_file,
            subtitle_path=subtitle_path,
            output_file=final_video_path,
            params=params,
            bgm_file_override=bgm_file_override,
            task_id=task_id,
            bgm_file_override_should_loop=bgm_file_override_should_loop,
        )
        final_video_paths.append(final_video_path)
        sm.state.patch_task(
            task_id,
            videos=list(final_video_paths),
            combined_videos=list(combined_video_paths),
            bgm_files=list(completed_bgm_paths),
            completed_artifacts=list(
                combined_video_paths + completed_bgm_paths + final_video_paths
            ),
        )
        _checkpoint(task_id, f"output:{index}:after")
        if (
            video_music_provider is not None
            and bgm_file_override
            and not bgm_mix_succeeded
        ):
            # 第三方已成功返回并通过 FFmpeg 校验，但 MoviePy 最终混音仍可能
            # 因运行环境失败。视频服务会保留无 BGM 成片；API 生成失败时
            # override 为空，因此不会重复追加警告。
            warnings.append(
                {
                    "code": video_music_provider["warning_code"],
                    "video_index": index,
                }
            )

        _progress += 50 / params.video_count / 2
        sm.state.update_task(task_id, progress=_progress)


    return final_video_paths, combined_video_paths, warnings


def _patch_cross_post_state(task_id: str, **kwargs) -> bool | None:
    """安全更新发布字段；短暂状态后端故障时有限重试。"""
    for attempt in range(1, _CROSS_POST_STATE_WRITE_ATTEMPTS + 1):
        try:
            return sm.state.patch_task(task_id, **kwargs)
        except Exception as exc:
            # Redis 短暂断连不应让任务永久停留在 pending/processing。发布状态
            # 写入频率很低，这里使用固定次数和短等待即可覆盖瞬时故障，同时
            # 避免后台线程无限阻塞。最后一次失败保留完整堆栈便于定位。
            if attempt >= _CROSS_POST_STATE_WRITE_ATTEMPTS:
                logger.exception(
                    f"failed to update cross-post state after retries, "
                    f"task_id: {task_id}, fields: {', '.join(kwargs)}, "
                    f"attempts: {attempt}, error: {exc}"
                )
                return None

            logger.warning(
                f"retry cross-post state update, task_id: {task_id}, "
                f"fields: {', '.join(kwargs)}, attempt: {attempt}, error: {exc}"
            )
            time.sleep(_CROSS_POST_STATE_RETRY_DELAY_SECONDS)

    return None


def _record_cross_post_failure(
    task_id: str,
    error: Exception,
    results: list[dict] | None = None,
) -> None:
    """尽最大努力保存发布失败；状态后端不可用时由日志保留诊断信息。"""
    updated = _patch_cross_post_state(
        task_id,
        cross_post_state=const.CROSS_POST_STATE_FAILED,
        cross_post_results=results or None,
        cross_post_error=str(error),
        cross_post_owner=None,
    )
    if updated is False:
        logger.warning(f"discard cross-post failure for missing task: {task_id}")


def _ensure_cross_post_terminal_state(task_id: str) -> None:
    """Future 结束后把仍处于活动态的任务收敛为失败。"""
    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        # 此处已经是 Future 的最终回调，没有后续同步调用方可以处理异常。
        # 状态后端恢复后，下一次进程启动仍会通过恢复逻辑处理遗留状态。
        logger.exception(
            f"failed to verify final cross-post state, task_id: {task_id}, error: {exc}"
        )
        return

    if not task or task.get("cross_post_state") not in _ACTIVE_CROSS_POST_STATES:
        return

    logger.warning(
        f"cross-post worker ended without terminal state, task_id: {task_id}, "
        f"state: {task.get('cross_post_state')}"
    )
    _record_cross_post_failure(
        task_id,
        RuntimeError("cross-post worker ended without persisting a terminal state"),
        task.get("cross_post_results"),
    )


def recover_interrupted_cross_posts(page_size: int = 100) -> int | None:
    """
    将进程重启后无法恢复的发布任务标记为失败。

    跨平台发布使用当前进程内的线程池，不是持久化任务队列。进程启动时，
    Redis 中残留的 pending/processing 不会自动继续执行；如果继续把它们视为
    运行中，用户将永久无法删除任务。这里分页扫描状态，只处理当前进程没有
    对应 Future 的活动记录，并保留已经生成的视频结果。
    """
    recovered = 0
    page = 1

    while True:
        try:
            tasks, total = sm.state.get_all_tasks(page, page_size)
        except Exception as exc:
            logger.exception(f"failed to recover interrupted cross-post tasks: {exc}")
            return None

        for task in tasks:
            task_id = str(task.get("task_id") or "")
            if (
                not task_id
                or task.get("cross_post_state") not in _ACTIVE_CROSS_POST_STATES
                or _is_cross_post_active_in_process(task_id)
                or _is_cross_post_owner_alive(task.get("cross_post_owner"))
            ):
                continue

            updated = _patch_cross_post_state(
                task_id,
                cross_post_state=const.CROSS_POST_STATE_FAILED,
                cross_post_error=_INTERRUPTED_CROSS_POST_ERROR,
                cross_post_owner=None,
            )
            if updated is True:
                recovered += 1

        if page * page_size >= total or not tasks:
            break
        page += 1

    if recovered:
        logger.warning(f"recovered interrupted cross-post tasks: {recovered}")
    return recovered


def _run_cross_post(
    task_id: str,
    video_paths: tuple[str, ...],
    video_subject: str,
    video_script: str,
    video_language: str,
    platforms: tuple[str, ...],
    youtube_privacy_status: str,
) -> None:
    """后台执行跨平台发布，并只补充发布相关的任务字段。"""
    results = []
    try:
        state_updated = _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_PROCESSING,
            cross_post_error=None,
            cross_post_owner=_cross_post_process_owner,
        )
        if state_updated is not True:
            # False 表示任务已删除，None 表示状态后端暂时不可用。两种情况都
            # 不应继续调用第三方接口，否则用户无法查询或控制这次发布。
            if state_updated is False:
                logger.warning(f"skip cross-post for missing task: {task_id}")
            else:
                _record_cross_post_failure(
                    task_id,
                    RuntimeError("failed to persist cross-post processing state"),
                )
            return

        logger.info(
            f"cross-post started, task_id: {task_id}, platforms: {', '.join(platforms)}"
        )
        youtube_extra = None
        if any(platform.startswith("youtube") for platform in platforms):
            metadata = llm.generate_social_metadata(
                video_subject=video_subject,
                video_script=video_script,
                language=video_language or "",
                platform="youtube_shorts",
            )
            youtube_extra = {
                "youtube_title": metadata.get("title", video_subject),
                "youtube_description": metadata.get("caption", ""),
                "tags": metadata.get("hashtags", []),
                "privacyStatus": youtube_privacy_status,
                "containsSyntheticMedia": True,
            }

        for video_path in video_paths:
            result = upload_post.cross_post_video(
                video_path=video_path,
                title=video_subject or "Check out this video! #shorts #viral",
                platforms=list(platforms),
                youtube_extra=youtube_extra,
            )
            if not isinstance(result, dict):
                result = {
                    "success": False,
                    "error": "Upload-Post returned an invalid response",
                }
            results.append(result)

        failures = [result for result in results if not result.get("success")]
        if failures:
            error_messages = [
                str(
                    result.get("error")
                    or result.get("message")
                    or "unknown upload error"
                )
                for result in failures
            ]
            cross_post_state = const.CROSS_POST_STATE_FAILED
            cross_post_error = "; ".join(error_messages)
            logger.warning(
                f"cross-post completed with failures, task_id: {task_id}, "
                f"failed: {len(failures)}, total: {len(results)}"
            )
        else:
            cross_post_state = const.CROSS_POST_STATE_COMPLETE
            cross_post_error = None
            logger.success(
                f"cross-post completed, task_id: {task_id}, videos: {len(results)}"
            )

        state_updated = _patch_cross_post_state(
            task_id,
            cross_post_state=cross_post_state,
            cross_post_results=results,
            cross_post_error=cross_post_error,
            cross_post_owner=None,
        )
        if state_updated is False:
            logger.warning(f"discard cross-post result for missing task: {task_id}")
        elif state_updated is None:
            # 上传已经结束但结果没有持久化时，不能继续保留 processing。
            # 失败状态写入会再次经过有限重试，至少让调用方得到明确终态。
            _record_cross_post_failure(
                task_id,
                RuntimeError("failed to persist final cross-post result"),
                results,
            )
    except Exception as exc:
        # 发布失败只影响发布状态，不能反向覆盖已经完成的视频任务。
        # 异常原文写入任务状态，API 调用方无需访问服务端日志也能定位问题。
        logger.exception(f"cross-post failed, task_id: {task_id}, error: {exc}")
        _record_cross_post_failure(task_id, exc, results)


def _run_cross_post_with_slot(*args) -> None:
    """执行发布任务，并确保成功、失败或异常时都会归还队列容量。"""
    try:
        _run_cross_post(*args)
    except Exception as exc:
        # _run_cross_post 已处理预期异常；这里是最后一道保护，避免未来新增
        # 逻辑抛出的异常只保存在无人读取的 Future 中。
        task_id = str(args[0]) if args else "unknown"
        logger.exception(f"cross-post worker crashed, task_id: {task_id}, error: {exc}")
        if args:
            _record_cross_post_failure(task_id, exc)
    finally:
        _cross_post_slots.release()


def _finalize_cross_post_future(task_id: str, future: Future) -> None:
    """清理 Future 注册，并确保取消、异常和状态写入失败都能收敛。"""
    _unregister_cross_post_future(task_id, future)

    try:
        error = future.exception()
    except CancelledError:
        logger.warning(f"cross-post future was cancelled, task_id: {task_id}")
        # Future 在开始执行前被取消时，worker 的 finally 不会运行，因此需要
        # 在回调中归还队列容量，并把持久化状态改为失败。
        _cross_post_slots.release()
        _record_cross_post_failure(
            task_id,
            RuntimeError("cross-post job was cancelled before execution"),
        )
        return
    except Exception as exc:
        logger.exception(
            f"failed to inspect cross-post future, task_id: {task_id}, error: {exc}"
        )
        _ensure_cross_post_terminal_state(task_id)
        return

    if error is not None:
        logger.error(
            f"cross-post future failed, task_id: {task_id}, "
            f"error: {type(error).__name__}: {error}"
        )

    _ensure_cross_post_terminal_state(task_id)


def _schedule_cross_post(
    task_id: str,
    video_paths: list[str],
    params: VideoParams,
    video_script: str,
    platforms: list[str],
    youtube_privacy_status: str,
) -> str | None:
    """提交后台发布任务；成功返回 None，调度失败返回可查询的错误原因。"""
    if not _cross_post_slots.acquire(blocking=False):
        error = "cross-post queue is full; publishing was skipped"
        logger.warning(
            f"skip cross-post because queue is full, task_id: {task_id}, "
            f"capacity: {_cross_post_max_pending_tasks}"
        )
        _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_FAILED,
            cross_post_error=error,
            cross_post_owner=None,
        )
        return error

    try:
        future = _cross_post_executor.submit(
            _run_cross_post_with_slot,
            task_id,
            tuple(video_paths),
            params.video_subject or "",
            video_script,
            params.video_language or "",
            tuple(platforms),
            youtube_privacy_status,
        )
        _register_cross_post_future(task_id, future)
        future.add_done_callback(partial(_finalize_cross_post_future, task_id))
    except RuntimeError as exc:
        _unregister_cross_post_future(task_id)
        _cross_post_slots.release()
        logger.exception(
            f"failed to schedule cross-post, task_id: {task_id}, error: {exc}"
        )
        _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_FAILED,
            cross_post_error=f"failed to schedule cross-post: {exc}",
            cross_post_owner=None,
        )
        return f"failed to schedule cross-post: {exc}"

    return None


def _run_pipeline(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
    app_config=None,
    frozen_model_identity=None,
    frozen_tts_identity=None,
    frozen_tts_settings=None,
    trusted_font_recommendation=None,
):
    logger.info(f"start task: {task_id}, stop_at: {stop_at}")
    _checkpoint(task_id, "pipeline:before")
    parent_task_id = getattr(params, "reuse_from_task_id", None)
    task_artifacts.initialize_artifact_manifest(task_id, parent_task_id)
    usage = []
    if app_config is None:
        app_config = config.snapshot_config_with_pending(config.app)
    app_config = runtime_config_for_model_identity(
        app_config,
        frozen_model_identity,
    )
    # Redis/API workers may carry the frozen values in explicit kwargs while
    # older in-process callers carry them only in VideoParams.
    if frozen_tts_identity is not None or frozen_tts_settings is not None:
        params = params.model_copy(
            update={
                "frozen_tts_identity": frozen_tts_identity
                or getattr(params, "frozen_tts_identity", None),
                "frozen_tts_settings": frozen_tts_settings
                or getattr(params, "frozen_tts_settings", None),
            },
            deep=True,
        )
    effective_model = resolve_effective_model(app_config)
    trusted_recommendation = normalize_font_recommendation_metadata(
        trusted_font_recommendation
    )
    if (
        trusted_recommendation
        and trusted_recommendation["font_name"] == str(params.font_name or "")
        and trusted_recommendation["provider"] == effective_model["provider"]
        and trusted_recommendation["model"] == effective_model["model"]
    ):
        add_model_usage(
            usage,
            stage="font_recommendation",
            provider=trusted_recommendation["provider"],
            model=trusted_recommendation["model"],
            used=trusted_recommendation.get("used", True),
        )
    # Capture provenance before any preflight can fail.  This also makes direct
    # task-manager calls behave like API/WebUI submissions, whose initial state
    # already contains the frozen identity.
    sm.state.update_task(
        task_id,
        state=const.TASK_STATE_PROCESSING,
        progress=5,
        model_identity=effective_model,
        model_usage=sanitize_model_usage(usage),
        parent_task_id=parent_task_id,
        reused_stages=[],
    )

    # A stock-backed task that reaches the materials stage must validate every
    # selected key before script generation, audio, or subtitles.  Script/terms/
    # audio/subtitle-only calls intentionally remain exempt for API compatibility
    # because they never contact a stock provider.
    if (
        params.video_source not in {"local", "loomloom"}
        and stop_at in {"materials", "video"}
    ):
        try:
            material.validate_material_provider_keys(params.material_providers or [])
        except ValueError as exc:
            return _mark_task_failed(task_id, "preflight", str(exc))

    # 只有完整成片流程需要视频配乐供应商。尽早阻止缺少 Key 的完整任务，避免
    # 先消耗 LLM、TTS 和素材服务额度；中间产物接口仍可独立使用。
    video_music_provider = _VIDEO_MUSIC_PROVIDERS.get(params.bgm_type)
    video_music_enabled = (
        stop_at == "video"
        and video_music_provider is not None
        and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
    )
    if video_music_enabled:
        service = video_music_provider["service"]
        display_name = video_music_provider["display_name"]
        if not service.is_enabled():
            return _mark_task_failed(
                task_id,
                "preflight",
                f"{display_name} background music requires an API key",
            )

        # WebUI 会限制输入长度，但 API、CLI 和历史任务可以绕过前端控件。
        # 在生成脚本、配音和素材之前按供应商上限再次校验，避免完整视频合成后
        # 才由第三方请求拒绝。服务层仍保留同一校验，作为直接调用时的最后防线。
        music_prompt = _get_video_music_prompt(params)
        max_prompt_length = int(getattr(service, "MAX_PROMPT_LENGTH", 0) or 0)
        if max_prompt_length and len(music_prompt) > max_prompt_length:
            return _mark_task_failed(
                task_id,
                "preflight",
                (f"{display_name} music prompt exceeds {max_prompt_length} characters"),
            )

        # 供应商可以选择提供不计费的账号前置检查。检查函数只应抛出确定性
        # 错误；网络波动或权限范围无法确认时由服务层记录警告并继续实际生成。
        validate_access = getattr(service, "validate_generation_access", None)
        if callable(validate_access):
            try:
                validate_access()
            except video_music_provider["error_type"] as exc:
                return _mark_task_failed(task_id, "preflight", str(exc))

    # 1. Generate script
    _checkpoint(task_id, "script:before")
    script_kwargs = {}
    if getattr(generate_script, "__module__", None) == __name__:
        script_kwargs = {"app_config": app_config, "usage": usage}
    video_script = generate_script(task_id, params, **script_kwargs)
    _checkpoint(task_id, "script:after")
    if not video_script or "Error: " in video_script:
        error = (
            video_script.removeprefix("Error: ").strip()
            if isinstance(video_script, str) and "Error: " in video_script
            else "failed to generate video script"
        )
        return _mark_task_failed(task_id, "script", error)

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=10)

    if stop_at == "script":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            script=video_script,
            model_identity=effective_model,
            model_usage=sanitize_model_usage(usage),
            parent_task_id=parent_task_id,
            reused_stages=task_artifacts.reused_stages(task_id),
        )
        _checkpoint(task_id, "script:terminal")
        return {"script": video_script}

    # 2. Generate terms
    video_terms = ""
    _checkpoint(task_id, "terms:before")
    if params.video_source != "local":
        terms_kwargs = {}
        if getattr(generate_terms, "__module__", None) == __name__:
            terms_kwargs = {"app_config": app_config, "usage": usage}
        video_terms = generate_terms(task_id, params, video_script, **terms_kwargs)
        if not video_terms:
            return _mark_task_failed(
                task_id,
                "terms",
                "failed to generate video search terms",
            )
    _checkpoint(task_id, "terms:after")

    save_script_data(
        task_id,
        video_script,
        video_terms,
        params,
        usage,
        effective_model,
    )
    sm.state.patch_task(task_id, model_usage=sanitize_model_usage(usage))

    if stop_at == "terms":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            terms=video_terms,
            model_identity=effective_model,
            model_usage=sanitize_model_usage(usage),
            parent_task_id=parent_task_id,
            reused_stages=task_artifacts.reused_stages(task_id),
        )
        _checkpoint(task_id, "terms:terminal")
        return {"script": video_script, "terms": video_terms}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=20)

    # 3. Generate audio
    _checkpoint(task_id, "audio:before")
    audio_file, audio_duration, sub_maker = generate_audio(
        task_id,
        params,
        video_script,
        voice_preview=voice_preview,
        usage=usage,
    )
    sm.state.patch_task(
        task_id,
        model_identity=effective_model,
        model_usage=sanitize_model_usage(usage),
    )
    task_artifacts.patch_script_data(
        task_id,
        model_identity=effective_model,
        model_usage=sanitize_model_usage(usage),
    )
    _checkpoint(task_id, "audio:after")
    if not audio_file:
        return _mark_task_failed(
            task_id,
            "audio",
            "failed to prepare narration audio",
        )

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=30)

    if stop_at == "audio":
        lineage = {
            "parent_task_id": parent_task_id,
            "reused_stages": task_artifacts.reused_stages(task_id),
        }
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            audio_file=audio_file,
            model_identity=effective_model,
            model_usage=sanitize_model_usage(usage),
            **lineage,
        )
        _checkpoint(task_id, "audio:terminal")
        return {"audio_file": audio_file, "audio_duration": audio_duration}

    # 4. Generate subtitle
    _checkpoint(task_id, "subtitle:before")
    subtitle_path = generate_subtitle(
        task_id, params, video_script, sub_maker, audio_file
    )
    _checkpoint(task_id, "subtitle:after")

    if stop_at == "subtitle":
        lineage = {
            "parent_task_id": parent_task_id,
            "reused_stages": task_artifacts.reused_stages(task_id),
        }
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            subtitle_path=subtitle_path,
            model_identity=effective_model,
            model_usage=sanitize_model_usage(usage),
            **lineage,
        )
        _checkpoint(task_id, "subtitle:terminal")
        return {"subtitle_path": subtitle_path}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=40)

    # 5. Get video materials
    _checkpoint(task_id, "materials:before")
    downloaded_videos = prepare_video_materials(
        task_id,
        params,
        video_terms,
        audio_duration,
        loomloom_video_request=loomloom_video_request,
    )
    _checkpoint(task_id, "materials:after")
    if not downloaded_videos:
        return _mark_task_failed(
            task_id,
            "materials",
            "failed to prepare video materials",
        )

    if stop_at == "materials":
        lineage = {
            "parent_task_id": parent_task_id,
            "reused_stages": task_artifacts.reused_stages(task_id),
        }
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            materials=downloaded_videos,
            model_identity=effective_model,
            model_usage=sanitize_model_usage(usage),
            **lineage,
        )
        _checkpoint(task_id, "materials:terminal")
        return {"materials": downloaded_videos}

    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=50)

    # 仅完整视频生成流程才需要处理视频拼接模式；
    # 这样可以避免 /subtitle 和 /audio 这类请求访问不存在的字段。
    if type(params.video_concat_mode) is str:
        params.video_concat_mode = VideoConcatMode(params.video_concat_mode)

    # 6. Generate final videos
    final_video_paths, combined_video_paths, generation_warnings = (
        generate_final_videos(
            task_id,
            params,
            downloaded_videos,
            audio_file,
            subtitle_path,
            audio_duration,
        )
    )
    _checkpoint(task_id, "video:after")

    if not final_video_paths:
        return _mark_task_failed(
            task_id,
            "video",
            "failed to generate final video",
        )

    logger.success(
        f"task {task_id} finished, generated {len(final_video_paths)} videos."
    )

    # 7. 先完成视频生成任务，再按需提交跨平台发布。第三方上传可能耗时
    # 数分钟，不应阻塞视频结果返回，也不能反向影响已经生成的成片。
    cross_post_enabled = (
        upload_post.upload_post_service.is_configured()
        and upload_post.upload_post_service.auto_upload
    )
    platforms = (
        list(upload_post.upload_post_service.platforms) if cross_post_enabled else []
    )
    should_cross_post = cross_post_enabled and bool(platforms)
    if cross_post_enabled and not platforms:
        logger.warning(
            f"skip cross-post because no platforms are configured, task_id: {task_id}"
        )
    cross_post_state = const.CROSS_POST_STATE_PENDING if should_cross_post else None
    persisted_render_state = sm.state.get_task(task_id) or {}
    completed_bgm_paths = (
        list(persisted_render_state.get("bgm_files") or [])
        if isinstance(persisted_render_state, dict)
        else []
    )

    kwargs = {
        "videos": final_video_paths,
        "combined_videos": combined_video_paths,
        "script": video_script,
        "terms": video_terms,
        "audio_file": audio_file,
        "audio_duration": audio_duration,
        "subtitle_path": subtitle_path,
        "materials": downloaded_videos,
        "bgm_files": completed_bgm_paths,
        "completed_artifacts": list(
            combined_video_paths + completed_bgm_paths + final_video_paths
        ),
        "cross_post_state": cross_post_state,
        "cross_post_results": None,
        "cross_post_error": None,
        "cross_post_owner": _cross_post_process_owner if should_cross_post else None,
        "warnings": generation_warnings or None,
        "model_identity": effective_model,
        "model_usage": sanitize_model_usage(usage),
        "parent_task_id": parent_task_id,
        "reused_stages": task_artifacts.reused_stages(task_id),
    }
    sm.state.update_task(
        task_id, state=const.TASK_STATE_COMPLETE, progress=100, **kwargs
    )
    _checkpoint(task_id, "pipeline:terminal")

    if should_cross_post:
        scheduling_error = _schedule_cross_post(
            task_id=task_id,
            video_paths=final_video_paths,
            params=params,
            video_script=video_script,
            platforms=platforms,
            youtube_privacy_status=(
                upload_post.upload_post_service.youtube_privacy_status
            ),
        )
        # 队列满或线程池关闭属于同步可知的调度失败。任务状态已经由调度函数
        # 更新，这里同步修正返回快照，避免调用方收到与后续查询不一致的 pending。
        if scheduling_error:
            kwargs["cross_post_state"] = const.CROSS_POST_STATE_FAILED
            kwargs["cross_post_error"] = scheduling_error
            kwargs["cross_post_owner"] = None

    return kwargs


def start(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
    app_config=None,
    frozen_model_identity=None,
    frozen_tts_identity=None,
    frozen_tts_settings=None,
    trusted_font_recommendation=None,
):
    """执行任务流水线，并确保未预期异常也会转换成可查询的失败状态。"""
    parent_task_id = getattr(params, "reuse_from_task_id", None)
    if parent_task_id and str(parent_task_id) == str(task_id):
        # Never write failure state or output files into the parent task. Normal
        # API/WebUI submissions always allocate a fresh child UUID; this protects
        # direct/legacy callers and custom CLI task IDs.
        message = "task_id must differ from reuse_from_task_id"
        logger.error(f"reject mutable parent regeneration: task_id={task_id}")
        return {
            "task_id": str(task_id),
            "state": const.TASK_STATE_FAILED,
            "failed_stage": "preflight",
            "error": message,
            "parent_task_id": str(parent_task_id),
            "reused_stages": [],
        }
    try:
        return _run_pipeline(
            task_id,
            params,
            stop_at=stop_at,
            voice_preview=voice_preview,
            loomloom_video_request=loomloom_video_request,
            app_config=app_config,
            frozen_model_identity=frozen_model_identity,
            frozen_tts_identity=frozen_tts_identity,
            frozen_tts_settings=frozen_tts_settings,
            trusted_font_recommendation=trusted_font_recommendation,
        )
    except cancellation.TaskCancelled as exc:
        logger.info(f"task canceled cooperatively: task_id={task_id}, stage={exc.stage}")
        return _mark_task_cancelled(task_id, stage=exc.stage)
    except Exception as exc:
        logger.exception(
            f"unexpected task pipeline failure, task_id: {task_id}, error: {exc}"
        )
        return _mark_task_failed(
            task_id,
            "pipeline",
            f"{type(exc).__name__}: {exc}",
        )
    finally:
        try:
            if cancellation.is_terminal(sm.state.get_task(task_id)):
                cancellation.clear(task_id)
        except Exception:
            logger.debug(f"failed to clear terminal cancellation event: task_id={task_id}")


if __name__ == "__main__":
    task_id = "task_id"
    params = VideoParams(
        video_subject="金钱的作用",
        voice_name="zh-CN-XiaoyiNeural-Female",
        voice_rate=1.0,
    )
    start(task_id, params, stop_at="video")
