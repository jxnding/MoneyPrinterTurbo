"""任务目录中持久化文件的安全读写。"""

from __future__ import annotations

import json
import os
import hashlib
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from loguru import logger

from app.utils import utils


ARTIFACT_MANIFEST_VERSION = 1
_MANIFEST_NAME = "artifacts.json"
_MANIFEST_LOCKS: dict[str, threading.RLock] = {}
_MANIFEST_LOCKS_GUARD = threading.Lock()
_SENSITIVE_METADATA_KEY = re.compile(
    r"(?:api[_-]?key|token|secret|password|authorization|base[_-]?url|signed[_-]?url)",
    re.IGNORECASE,
)


def _script_file(task_id: str) -> Path:
    """返回任务脚本清单路径，并复用统一的任务目录创建逻辑。"""
    return Path(utils.task_dir(task_id)) / "script.json"


def _task_root(task_id: str, *, create: bool = True) -> Path:
    """Resolve one task directory without allowing path traversal."""
    tasks_root = Path(utils.task_dir()).resolve()
    task_root = (tasks_root / str(task_id)).resolve()
    try:
        task_root.relative_to(tasks_root)
    except ValueError as exc:
        raise ValueError("task id resolves outside the task directory") from exc
    if create:
        task_root.mkdir(parents=True, exist_ok=True)
    return task_root


def _manifest_file(task_id: str, *, create: bool = True) -> Path:
    return _task_root(task_id, create=create) / _MANIFEST_NAME


def _manifest_lock(target: Path) -> threading.RLock:
    key = str(target)
    with _MANIFEST_LOCKS_GUARD:
        return _MANIFEST_LOCKS.setdefault(key, threading.RLock())


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda item: item.value if hasattr(item, "value") else str(item),
    )


def stage_fingerprint(stage: str, inputs: Mapping[str, Any], *, version: int = 1) -> str:
    """Return a stable signature for one pipeline stage's effective inputs."""
    payload = {
        "manifest_version": ARTIFACT_MANIFEST_VERSION,
        "stage": str(stage),
        "stage_version": int(version),
        "inputs": dict(inputs),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(file_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_metadata(value: Any, *, key_path: tuple[str, ...] = ()) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _SENSITIVE_METADATA_KEY.search(key_text):
                raise ValueError(f"sensitive artifact metadata field: {'.'.join((*key_path, key_text))}")
            _validate_metadata(child, key_path=(*key_path, key_text))
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_metadata(child, key_path=(*key_path, str(index)))
        return
    if isinstance(value, str):
        candidate = value.strip()
        if candidate.startswith(("/", "\\\\")) or re.match(r"^[A-Za-z]:[\\/]", candidate):
            raise ValueError(f"absolute path is not allowed in artifact metadata: {'.'.join(key_path)}")


def _empty_manifest(task_id: str, parent_task_id: str | None = None) -> dict[str, Any]:
    return {
        "version": ARTIFACT_MANIFEST_VERSION,
        "task_id": str(task_id),
        "parent_task_id": str(parent_task_id or "") or None,
        "stages": {},
    }


def load_artifact_manifest(task_id: str) -> dict[str, Any] | None:
    target = _manifest_file(task_id, create=False)
    try:
        with target.open("r", encoding="utf-8") as manifest_file:
            payload = json.load(manifest_file)
        if not isinstance(payload, dict):
            raise ValueError("artifact manifest must be an object")
        if payload.get("version") != ARTIFACT_MANIFEST_VERSION:
            logger.info(
                f"ignore incompatible artifact manifest: task_id={task_id}, "
                f"version={payload.get('version')}"
            )
            return None
        if not isinstance(payload.get("stages"), dict):
            raise ValueError("artifact manifest stages must be an object")
        return payload
    except FileNotFoundError:
        return None
    except Exception as exc:
        logger.warning(
            f"ignore invalid artifact manifest: task_id={task_id}, "
            f"error={type(exc).__name__}, detail={exc}"
        )
        return None


def initialize_artifact_manifest(task_id: str, parent_task_id: str | None = None) -> None:
    target = _manifest_file(task_id)
    with _manifest_lock(target):
        existing = load_artifact_manifest(task_id)
        if existing is not None:
            if parent_task_id and not existing.get("parent_task_id"):
                existing["parent_task_id"] = str(parent_task_id)
                _write_json_atomic(target, existing)
            return
        _write_json_atomic(target, _empty_manifest(task_id, parent_task_id))


def _relative_artifact(task_id: str, file_path: str | Path) -> tuple[Path, str]:
    task_root = _task_root(task_id)
    resolved = Path(file_path).resolve()
    try:
        relative = resolved.relative_to(task_root)
    except ValueError as exc:
        raise ValueError("artifact must be stored inside its task directory") from exc
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise ValueError("artifact file is missing or empty")
    return resolved, relative.as_posix()


def record_stage(
    task_id: str,
    stage: str,
    fingerprint: str,
    files: Iterable[str | Path],
    *,
    metadata: Mapping[str, Any] | None = None,
    parent_task_id: str | None = None,
) -> dict[str, Any]:
    """Atomically publish a complete stage after every file has been validated."""
    safe_metadata = dict(metadata or {})
    _validate_metadata(safe_metadata)
    file_records = []
    for file_path in files:
        resolved, relative = _relative_artifact(task_id, file_path)
        file_records.append(
            {
                "path": relative,
                "size": resolved.stat().st_size,
                "sha256": file_sha256(resolved),
            }
        )
    if not file_records:
        raise ValueError("a complete artifact stage must contain at least one file")

    stage_record = {
        "status": "complete",
        "fingerprint": str(fingerprint),
        "files": file_records,
        "metadata": safe_metadata,
    }
    target = _manifest_file(task_id)
    with _manifest_lock(target):
        manifest = load_artifact_manifest(task_id) or _empty_manifest(
            task_id, parent_task_id
        )
        if parent_task_id and not manifest.get("parent_task_id"):
            manifest["parent_task_id"] = str(parent_task_id)
        manifest["stages"][str(stage)] = stage_record
        _write_json_atomic(target, manifest)
    return stage_record


def _validated_stage_files(
    task_id: str, stage_record: Mapping[str, Any]
) -> list[tuple[Path, str]]:
    if stage_record.get("status") != "complete":
        return []
    task_root = _task_root(task_id, create=False)
    result: list[tuple[Path, str]] = []
    for record in stage_record.get("files") or []:
        if not isinstance(record, Mapping):
            return []
        try:
            relative = str(record.get("path") or "")
            expected_size = int(record.get("size"))
            expected_sha256 = str(record.get("sha256") or "")
            if expected_size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
                return []
            candidate = (task_root / relative).resolve()
            candidate.relative_to(task_root)
        except (TypeError, ValueError, OSError):
            return []
        if not candidate.is_file() or candidate.stat().st_size != expected_size:
            return []
        if file_sha256(candidate) != expected_sha256:
            return []
        result.append((candidate, relative))
    return result


def reuse_stage(
    parent_task_id: str,
    task_id: str,
    stage: str,
    fingerprint: str,
) -> dict[str, Any] | None:
    """Copy or hardlink one checksum-valid stage into a child task."""
    if not parent_task_id or str(parent_task_id) == str(task_id):
        return None
    parent_manifest = load_artifact_manifest(parent_task_id)
    if not parent_manifest:
        return None
    stage_record = (parent_manifest.get("stages") or {}).get(str(stage))
    if not isinstance(stage_record, Mapping) or stage_record.get("fingerprint") != fingerprint:
        return None
    source_files = _validated_stage_files(parent_task_id, stage_record)
    if not source_files:
        return None

    child_root = _task_root(task_id)
    copied_paths: list[str] = []
    created_paths: list[Path] = []
    try:
        for source, relative in source_files:
            target = (child_root / relative).resolve()
            target.relative_to(child_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.is_file() and file_sha256(target) == file_sha256(source):
                    copied_paths.append(str(target))
                    continue
                raise ValueError(f"refuse to overwrite existing child artifact: {relative}")
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
            created_paths.append(target)
            copied_paths.append(str(target))

        metadata = dict(stage_record.get("metadata") or {})
        metadata["reused_from_task_id"] = str(parent_task_id)
        record_stage(
            task_id,
            stage,
            fingerprint,
            copied_paths,
            metadata=metadata,
            parent_task_id=parent_task_id,
        )
        return {"files": copied_paths, "metadata": metadata}
    except Exception as exc:
        for created in created_paths:
            created.unlink(missing_ok=True)
        logger.warning(
            f"artifact reuse failed, regenerate stage: task_id={task_id}, "
            f"parent_task_id={parent_task_id}, stage={stage}, "
            f"error={type(exc).__name__}, detail={exc}"
        )
        return None


def reused_stages(task_id: str) -> list[str]:
    manifest = load_artifact_manifest(task_id) or {}
    return sorted(
        stage
        for stage, record in (manifest.get("stages") or {}).items()
        if isinstance(record, Mapping)
        and isinstance(record.get("metadata"), Mapping)
        and record["metadata"].get("reused_from_task_id")
    )


def completed_artifact_files(task_id: str) -> list[str]:
    """Return checksum-valid files from stages atomically marked complete."""
    manifest = load_artifact_manifest(task_id) or {}
    completed: list[str] = []
    seen: set[str] = set()
    for stage_record in (manifest.get("stages") or {}).values():
        if not isinstance(stage_record, Mapping):
            continue
        for candidate, _relative in _validated_stage_files(task_id, stage_record):
            resolved = str(candidate.resolve())
            if resolved not in seen:
                seen.add(resolved)
                completed.append(resolved)
    return completed


def discard_stage(task_id: str, stage: str, *, delete_files: bool = False) -> None:
    """Remove one child manifest entry and optionally unlink its task-local files."""
    target = _manifest_file(task_id, create=False)
    with _manifest_lock(target):
        manifest = load_artifact_manifest(task_id)
        if not manifest:
            return
        record = (manifest.get("stages") or {}).pop(str(stage), None)
        if record is None:
            return
        if delete_files and isinstance(record, Mapping):
            task_root = _task_root(task_id, create=False)
            for file_record in record.get("files") or []:
                relative = str((file_record or {}).get("path") or "")
                candidate = (task_root / relative).resolve()
                try:
                    candidate.relative_to(task_root)
                except ValueError:
                    continue
                candidate.unlink(missing_ok=True)
        _write_json_atomic(target, manifest)


def _write_json_atomic(target: Path, payload: Mapping[str, Any]) -> None:
    """
    在目标目录内原子写入 JSON，避免进程中断留下半个文件。

    临时文件和目标文件必须位于同一目录，才能保证 ``os.replace`` 在常见
    本地文件系统和 Docker 挂载目录中保持原子替换语义。写入成功前不会修改
    现有文件；异常时只清理本次创建的临时文件，并把错误交给调用方决定是否
    影响主流程。
    """
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(
                payload,
                temp_file,
                ensure_ascii=False,
                indent=4,
                default=lambda value: value.__dict__,
            )
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def write_json_atomic(target: str | Path, payload: Mapping[str, Any]) -> None:
    """Public atomic JSON writer used by task-local sidecar artifacts."""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(target_path, payload)


def write_script_data(task_id: str, payload: Mapping[str, Any]) -> None:
    """创建或完整替换任务的 ``script.json`` 清单。"""
    _write_json_atomic(_script_file(task_id), payload)


def patch_script_data(task_id: str, **updates: Any) -> bool:
    """
    在保留原有字段的前提下补充任务清单，失败时返回 ``False``。

    素材来源属于辅助诊断信息，不能因为文件权限、磁盘瞬时异常或历史文件损坏
    阻断视频生成。因此该入口会记录完整异常并降级；首次创建任务清单仍使用
    ``write_script_data``，由主流程决定基础任务数据写入失败时如何处理。
    """
    try:
        target = _script_file(task_id)
        with target.open("r", encoding="utf-8") as script_file:
            payload = json.load(script_file)
        if not isinstance(payload, dict):
            raise ValueError("task script data must be a JSON object")

        payload.update(updates)
        _write_json_atomic(target, payload)
        return True
    except FileNotFoundError:
        # ``download_videos`` 也可能被测试、脚本或第三方代码独立调用，此时没有
        # 任务清单属于正常场景，不应制造警告或为了辅助记录创建残缺文件。
        logger.debug(
            f"skip task script update because script.json does not exist: "
            f"task_id={task_id}"
        )
        return False
    except Exception as exc:
        logger.warning(
            "failed to update task script data: "
            f"task_id={task_id}, fields={sorted(updates)}, "
            f"error={type(exc).__name__}, detail={exc}"
        )
        return False
