import ast
import copy
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from app.config import config
from app.models import const


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _late_worker_fields(fields: dict) -> dict:
    """Keep useful artifacts/diagnostics without reopening cancellation state."""
    return {
        key: value
        for key, value in fields.items()
        if key not in {"state", "progress", "canceled_at"}
        and not key.startswith("cancel_")
    }


_PATCH_EXISTING_TASK_SCRIPT = """
if redis.call("EXISTS", KEYS[1]) == 0 then
    return 0
end

for index = 1, #ARGV, 2 do
    if ARGV[index] == "state" then
        local requested_state = ARGV[index + 1]
        local current = redis.call("HGET", KEYS[1], "state")
        local cancel_requested = redis.call("HGET", KEYS[1], "cancel_requested")
        if current == "-2" and requested_state ~= "-2" then
            for inner = 1, #ARGV, 2 do
                local field = ARGV[inner]
                if field ~= "state" and field ~= "progress" and string.sub(field, 1, 7) ~= "cancel_" and field ~= "canceled_at" then
                    redis.call("HSET", KEYS[1], field, ARGV[inner + 1])
                end
            end
            return 0
        end
        if cancel_requested == "True" and (requested_state == "1" or requested_state == "-1") then
            for inner = 1, #ARGV, 2 do
                if ARGV[inner] ~= "state" and ARGV[inner] ~= "progress" and string.sub(ARGV[inner], 1, 7) ~= "cancel_" and ARGV[inner] ~= "canceled_at" then
                    redis.call("HSET", KEYS[1], ARGV[inner], ARGV[inner + 1])
                end
            end
            local canceled_at = redis.call("HGET", KEYS[1], "cancel_requested_at") or ""
            redis.call("HSET", KEYS[1], "state", "-2", "cancel_stage", "terminal", "canceled_at", canceled_at)
            return 2
        end
    end
end

for index = 1, #ARGV, 2 do
    redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
end

return 1
"""

_CAS_TASK_STATE_SCRIPT = """
if redis.call("EXISTS", KEYS[1]) == 0 then
    return 0
end
local current = redis.call("HGET", KEYS[1], "state")
if current ~= ARGV[1] then
    return 0
end
if redis.call("HGET", KEYS[1], "cancel_requested") == "True" and (ARGV[2] == "1" or ARGV[2] == "-1") then
    local index = 3
    while index <= #ARGV do
        if ARGV[index] ~= "progress" and string.sub(ARGV[index], 1, 7) ~= "cancel_" and ARGV[index] ~= "canceled_at" then
            redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
        end
        index = index + 2
    end
    local canceled_at = redis.call("HGET", KEYS[1], "cancel_requested_at") or ""
    redis.call("HSET", KEYS[1], "state", "-2", "cancel_stage", "terminal", "canceled_at", canceled_at)
    return 2
end
redis.call("HSET", KEYS[1], "state", ARGV[2])
local index = 3
while index <= #ARGV do
    redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
    index = index + 2
end
return 1
"""

_REQUEST_CANCEL_SCRIPT = """
if redis.call("EXISTS", KEYS[1]) == 0 then
    return 0
end
local current = redis.call("HGET", KEYS[1], "state")
if current == ARGV[1] or current == ARGV[2] or current == ARGV[3] then
    return 2
end
if redis.call("HGET", KEYS[1], "cancel_requested") == "True" then
    return 1
end
redis.call("HSET", KEYS[1],
    "cancel_requested", "True",
    "cancel_requested_at", ARGV[4],
    "cancel_reason", ARGV[5])
return 1
"""

_CANCEL_TASK_SCRIPT = """
if redis.call("EXISTS", KEYS[1]) == 0 then
    return 0
end
local current = redis.call("HGET", KEYS[1], "state")
if current == ARGV[1] then
    return 2
end
if current == ARGV[2] or current == ARGV[3] then
    return 0
end
redis.call("HSET", KEYS[1],
    "state", ARGV[4],
    "cancel_requested", "True",
    "cancel_requested_at", ARGV[5],
    "cancel_reason", ARGV[6],
    "cancel_stage", ARGV[7],
    "canceled_at", ARGV[5])
return 1
"""


# Base class for state management
class BaseState(ABC):
    @abstractmethod
    def update_task(self, task_id: str, state: int, progress: int = 0, **kwargs):
        pass

    @abstractmethod
    def get_task(self, task_id: str):
        pass

    @abstractmethod
    def get_all_tasks(self, page: int, page_size: int):
        pass

    @abstractmethod
    def patch_task(self, task_id: str, **kwargs) -> bool:
        """只更新已有任务的指定字段；任务不存在时返回 False。"""
        pass

    def compare_and_set_task(
        self, task_id: str, expected_state: int, state: int, **kwargs
    ) -> bool:
        """Atomically transition a task when it still has ``expected_state``."""
        raise NotImplementedError()

    def request_cancel(self, task_id: str, requested_at: str, reason: str = "") -> int:
        """Return 0 missing, 1 active request recorded, 2 already terminal."""
        raise NotImplementedError()

    def cancel_task(
        self,
        task_id: str,
        canceled_at: str,
        reason: str = "",
        stage: str = "",
    ) -> int:
        """Return 0 missing/raced, 1 transitioned, 2 already terminal."""
        raise NotImplementedError()


# Memory state management
class MemoryState(BaseState):
    def __init__(self):
        self._tasks = {}
        self._lock = threading.RLock()

    def get_all_tasks(self, page: int, page_size: int):
        start = (page - 1) * page_size
        end = start + page_size
        with self._lock:
            tasks = [copy.deepcopy(task) for task in self._tasks.values()]
            total = len(tasks)
        return tasks[start:end], total

    def update_task(
        self,
        task_id: str,
        state: int = const.TASK_STATE_PROCESSING,
        progress: int = 0,
        **kwargs,
    ):
        progress = int(progress)
        if progress > 100:
            progress = 100

        with self._lock:
            existing = self._tasks.get(task_id)
            if (
                existing is not None
                and existing.get("cancel_requested")
                and state in {const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED}
            ):
                existing.update(copy.deepcopy(_late_worker_fields(kwargs)))
                existing.update(
                    state=const.TASK_STATE_CANCELLED,
                    cancel_stage=existing.get("cancel_stage") or "terminal",
                    canceled_at=existing.get("canceled_at") or _utc_now(),
                )
                return False
            if (
                existing is not None
                and existing.get("state") == const.TASK_STATE_CANCELLED
                and state != const.TASK_STATE_CANCELLED
            ):
                # A late worker must never turn a canceled task into complete or
                # failed. It may still patch diagnostic/artifact fields explicitly.
                existing.update(copy.deepcopy(_late_worker_fields(kwargs)))
                return
            preserved = {
                key: existing[key]
                for key in (
                    "model_identity",
                    "model_usage",
                    "parent_task_id",
                    "reused_stages",
                    "material_provider_results",
                    "loomloom_run_id",
                    "loomloom_listing_version_id",
                    "cancel_warning",
                )
                if existing is not None and key in existing and key not in kwargs
            }
            replacement = {
                "task_id": task_id,
                "state": state,
                "progress": progress,
                **preserved,
                **kwargs,
            }
            # A cancellation request may race the next progress update. Keep its
            # persisted observation fields when replacing a legacy task snapshot.
            if existing is not None:
                for field in (
                    "cancel_requested",
                    "cancel_requested_at",
                    "cancel_reason",
                    "cancel_stage",
                    "canceled_at",
                ):
                    if field in existing and field not in replacement:
                        replacement[field] = copy.deepcopy(existing[field])
            self._tasks[task_id] = replacement

    def get_task(self, task_id: str):
        with self._lock:
            task = self._tasks.get(task_id, None)
            return copy.deepcopy(task) if task is not None else None

    def patch_task(self, task_id: str, **kwargs) -> bool:
        # 异步发布只应补充发布状态，不能覆盖已经保存的视频、字幕等结果。
        # 在同一把锁内完成存在性判断和字段合并，也可避免任务删除后
        # 被后台线程重建。
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if (
                task.get("cancel_requested")
                and kwargs.get("state") in {
                    const.TASK_STATE_COMPLETE,
                    const.TASK_STATE_FAILED,
                }
            ):
                task.update(copy.deepcopy(_late_worker_fields(kwargs)))
                task.update(
                    state=const.TASK_STATE_CANCELLED,
                    cancel_stage=task.get("cancel_stage") or "terminal",
                    canceled_at=task.get("canceled_at") or _utc_now(),
                )
                return False
            if (
                task.get("state") == const.TASK_STATE_CANCELLED
                and kwargs.get("state") not in (None, const.TASK_STATE_CANCELLED)
            ):
                kwargs = _late_worker_fields(kwargs)
            task.update(copy.deepcopy(kwargs))
            return True

    def compare_and_set_task(self, task_id, expected_state, state, **kwargs):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.get("state") != expected_state:
                return False
            if (
                task.get("cancel_requested")
                and state in {const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED}
            ):
                task.update(copy.deepcopy(_late_worker_fields(kwargs)))
                task.update(
                    state=const.TASK_STATE_CANCELLED,
                    cancel_stage=task.get("cancel_stage") or "terminal",
                    canceled_at=task.get("canceled_at") or _utc_now(),
                )
                return False
            task.update(copy.deepcopy(kwargs))
            task["state"] = state
            return True

    def request_cancel(self, task_id, requested_at, reason=""):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return 0
            if task.get("state") in {
                const.TASK_STATE_COMPLETE,
                const.TASK_STATE_FAILED,
                const.TASK_STATE_CANCELLED,
            }:
                return 2
            if task.get("cancel_requested"):
                return 1
            task.update(
                cancel_requested=True,
                cancel_requested_at=requested_at,
                cancel_reason=reason,
            )
            return 1

    def cancel_task(self, task_id, canceled_at, reason="", stage=""):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return 0
            if task.get("state") == const.TASK_STATE_CANCELLED:
                return 2
            if task.get("state") in {
                const.TASK_STATE_COMPLETE,
                const.TASK_STATE_FAILED,
            }:
                return 0
            task.update(
                state=const.TASK_STATE_CANCELLED,
                cancel_requested=True,
                cancel_requested_at=task.get("cancel_requested_at") or canceled_at,
                cancel_reason=reason or task.get("cancel_reason", ""),
                cancel_stage=stage,
                canceled_at=canceled_at,
            )
            return 1

    def delete_task(self, task_id: str):
        with self._lock:
            self._tasks.pop(task_id, None)


# Redis state management
class RedisState(BaseState):
    """
    Redis-backed task state.

    Trust boundary: Redis is expected to be private to this application. Task
    values are written by MoneyPrinterTurbo and converted back from strings for
    compatibility with existing state records. Do not expose this Redis database
    to untrusted writers without replacing deserialization with a stricter
    schema-based format.
    """

    def __init__(self, host="localhost", port=6379, db=0, password=None):
        import redis

        self._redis = redis.StrictRedis(host=host, port=port, db=db, password=password)

    def get_all_tasks(self, page: int, page_size: int):
        start = (page - 1) * page_size
        end = start + page_size
        tasks = []
        cursor = 0
        total = 0
        while True:
            # Redis 数据库中除了任务 Hash，还可能存在 RedisTaskManager 使用的
            # List 队列。只扫描 Hash 可以避免对队列执行 HGETALL 时触发
            # WRONGTYPE，同时保证 total 只统计真正的任务记录。
            cursor, keys = self._redis.scan(
                cursor,
                count=page_size,
                _type="HASH",
            )
            batch_start = total
            batch_size = len(keys)
            total += batch_size

            # Redis SCAN 是分批返回 key。分页切片必须基于“当前批次起始索引”
            # 计算，而不能用累积后的 total 反推，否则第一页会切到空数组，
            # 第二页也可能只返回部分数据。
            if batch_start < end and total > start:
                slice_start = max(0, start - batch_start)
                slice_end = min(batch_size, end - batch_start)
                for key in keys[slice_start:slice_end]:
                    task_data = self._redis.hgetall(key)
                    task = {
                        k.decode("utf-8"): self._convert_to_original_type(v)
                        for k, v in task_data.items()
                    }
                    tasks.append(task)

            # 即使当前页已经取满，也要继续 SCAN 到 cursor=0，
            # 因为调用方需要准确 total 来渲染分页信息。
            if cursor == 0:
                break
        return tasks, total

    def update_task(
        self,
        task_id: str,
        state: int = const.TASK_STATE_PROCESSING,
        progress: int = 0,
        **kwargs,
    ):
        progress = int(progress)
        if progress > 100:
            progress = 100

        fields = {
            "task_id": task_id,
            "state": state,
            "progress": progress,
            **kwargs,
        }

        arguments = []
        for field, value in fields.items():
            arguments.extend((field, str(value)))
        self._redis.eval(
            """
            if redis.call("EXISTS", KEYS[1]) == 0 then
                for index = 1, #ARGV, 2 do
                    redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
                end
                return 1
            end
            local current = redis.call("HGET", KEYS[1], "state")
            local requested_state = nil
            for index = 1, #ARGV, 2 do
                if ARGV[index] == "state" then
                    requested_state = ARGV[index + 1]
                end
            end
            if current == "-2" and requested_state ~= "-2" then
                for index = 1, #ARGV, 2 do
                    local field = ARGV[index]
                    if field ~= "state" and field ~= "progress" and string.sub(field, 1, 7) ~= "cancel_" and field ~= "canceled_at" then
                        redis.call("HSET", KEYS[1], field, ARGV[index + 1])
                    end
                end
                return 0
            end
            if redis.call("HGET", KEYS[1], "cancel_requested") == "True" and (requested_state == "1" or requested_state == "-1") then
                for index = 1, #ARGV, 2 do
                    if ARGV[index] ~= "state" and ARGV[index] ~= "progress" and string.sub(ARGV[index], 1, 7) ~= "cancel_" and ARGV[index] ~= "canceled_at" then
                        redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
                    end
                end
                local canceled_at = redis.call("HGET", KEYS[1], "cancel_requested_at") or ""
                redis.call("HSET", KEYS[1], "state", "-2", "cancel_stage", "terminal", "canceled_at", canceled_at)
                return 2
            end
            for index = 1, #ARGV, 2 do
                redis.call("HSET", KEYS[1], ARGV[index], ARGV[index + 1])
            end
            return 1
            """,
            1,
            task_id,
            *arguments,
        )

    def get_task(self, task_id: str):
        task_data = self._redis.hgetall(task_id)
        if not task_data:
            return None

        task = {
            key.decode("utf-8"): self._convert_to_original_type(value)
            for key, value in task_data.items()
        }
        return task

    def patch_task(self, task_id: str, **kwargs) -> bool:
        if not kwargs:
            return False

        arguments = []
        for field, value in kwargs.items():
            arguments.extend((field, str(value)))

        # EXISTS 和 HSET 如果分成两条命令，后台发布线程与删除请求并发时，
        # HSET 可能在删除后重新创建一条残缺任务。Lua 脚本由 Redis 原子执行，
        # 可以保证任务不存在时不写入，且不会改变现有字段之外的数据。
        updated = self._redis.eval(
            _PATCH_EXISTING_TASK_SCRIPT,
            1,
            task_id,
            *arguments,
        )
        return bool(updated)

    def compare_and_set_task(self, task_id, expected_state, state, **kwargs):
        arguments = [str(expected_state), str(state)]
        for field, value in kwargs.items():
            arguments.extend((field, str(value)))
        return int(self._redis.eval(_CAS_TASK_STATE_SCRIPT, 1, task_id, *arguments)) == 1

    def request_cancel(self, task_id, requested_at, reason=""):
        return int(
            self._redis.eval(
                _REQUEST_CANCEL_SCRIPT,
                1,
                task_id,
                str(const.TASK_STATE_COMPLETE),
                str(const.TASK_STATE_FAILED),
                str(const.TASK_STATE_CANCELLED),
                requested_at,
                reason,
            )
        )

    def cancel_task(self, task_id, canceled_at, reason="", stage=""):
        return int(
            self._redis.eval(
                _CANCEL_TASK_SCRIPT,
                1,
                task_id,
                str(const.TASK_STATE_CANCELLED),
                str(const.TASK_STATE_COMPLETE),
                str(const.TASK_STATE_FAILED),
                str(const.TASK_STATE_CANCELLED),
                canceled_at,
                reason,
                stage,
            )
        )

    def delete_task(self, task_id: str):
        self._redis.delete(task_id)

    @staticmethod
    def _convert_to_original_type(value):
        """
        Convert values written by this application back to common Python types.

        This compatibility parser assumes Redis is inside the application's
        trust boundary. If Redis can be written by untrusted clients, task state
        should move to a strict JSON/schema parser instead of open-ended literal
        conversion.
        """
        value_str = value.decode("utf-8")

        try:
            # try to convert byte string array to list
            return ast.literal_eval(value_str)
        except (ValueError, SyntaxError):
            pass

        if value_str.isdigit():
            return int(value_str)
        # Add more conversions here if needed
        return value_str


# Global state
_enable_redis = config.app.get("enable_redis", False)
_redis_host = config.app.get("redis_host", "localhost")
_redis_port = config.app.get("redis_port", 6379)
_redis_db = config.app.get("redis_db", 0)
_redis_password = config.app.get("redis_password", None)

state = (
    RedisState(
        host=_redis_host, port=_redis_port, db=_redis_db, password=_redis_password
    )
    if _enable_redis
    else MemoryState()
)
