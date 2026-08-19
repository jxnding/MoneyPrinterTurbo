import json
from typing import Dict

import redis
from loguru import logger
from pydantic import ValidationError

from app.controllers.manager.base_manager import TaskManager
from app.models import const
from app.models.schema import VideoParams
from app.services import state as sm
from app.services import task as tm
from app.services import cancellation

FUNC_MAP = {
    "start": tm.start,
    # 'start_test': tm.start_test
}


class RedisTaskManager(TaskManager):
    queue_tombstones_key = "task_queue:tombstones"

    def __init__(
        self,
        max_concurrent_tasks: int,
        redis_url: str,
        max_queued_tasks: int = 100,
    ):
        self.redis_client = redis.Redis.from_url(redis_url)
        super().__init__(max_concurrent_tasks, max_queued_tasks=max_queued_tasks)

    def create_queue(self):
        return "task_queue"

    def mark_task_tombstone(self, task_id: str) -> None:
        # Unlike the in-process fallback, Redis workers may dequeue from a
        # different process.  Keep the marker in Redis, outside the task hash,
        # so DELETE cannot erase the cancellation decision before dequeue.
        self.redis_client.sadd(self.queue_tombstones_key, str(task_id))

    def is_task_tombstoned(self, task_id: str) -> bool:
        result = self.redis_client.sismember(
            self.queue_tombstones_key, str(task_id)
        )
        return result is True or result == 1 or result == b"1" or result == "1"

    def consume_task_tombstone(self, task_id: str) -> None:
        self.redis_client.srem(self.queue_tombstones_key, str(task_id))

    def enqueue(self, task: Dict):
        task_kwargs = task.get("kwargs", {})
        task_id = task_kwargs.get("task_id")
        if task_id and cancellation.is_cancel_requested(task_id):
            # Re-check under the manager lock immediately before pushing. A stop
            # accepted before enqueue therefore becomes terminal without waiting
            # for another process to pop a tombstone.
            cancellation.finalize(task_id, stage="queue")
            return
        task_with_serializable_params = task.copy()
        # task.copy() 只复制最外层字典；如果直接改写嵌套 kwargs，会把调用方
        # 持有的 VideoParams 同步替换成 dict。后续日志或重试仍可能读取原任务，
        # 因此这里单独复制 kwargs，确保序列化过程没有意外副作用。
        task_with_serializable_params["kwargs"] = task_kwargs.copy()

        if "params" in task_kwargs and hasattr(task_kwargs["params"], "model_dump"):
            task_with_serializable_params["kwargs"]["params"] = task_kwargs[
                "params"
            ].model_dump(warnings=False)

        # 将函数对象转换为其名称
        task_with_serializable_params["func"] = task["func"].__name__
        self.redis_client.rpush(self.queue, json.dumps(task_with_serializable_params))
        if task_id:
            self._queued_task_ids.add(task_id)

    def is_task_queued(self, task_id: str) -> bool:
        # Redis is authoritative here. The local set only describes entries
        # this process enqueued; another worker may have popped the item already
        # and immediately cancellation must not misclassify that running task as
        # queued. If Redis cannot be read, fail closed and leave the worker to
        # observe the persisted cancellation checkpoint.
        try:
            entries = self.redis_client.lrange(self.queue, 0, -1)
        except Exception:
            return False
        for entry in entries or ():
            if isinstance(entry, bytes):
                entry = entry.decode("utf-8")
            try:
                payload = json.loads(entry)
            except (TypeError, ValueError):
                continue
            if payload.get("kwargs", {}).get("task_id") == task_id:
                return True
        return False

    def dequeue(self):
        # 循环而非单次弹出：某个任务在入队时可能满足当时的 VideoParams 校验规则，
        # 但校验规则本身在两次部署之间收紧了（例如新增 ge=1 约束）。lpop 是破坏性
        # 操作，一旦弹出就不能放回原位；如果重建 VideoParams 时才发现校验失败，
        # 这条任务已经从队列中永久移除了，不能再假装它还在。与其让异常从这里往上
        # 抛、把这条已经丢失的任务的 lock 持有者带崩，不如原地丢弃并继续尝试队列
        # 里的下一条，把"拿到一条可用任务或者队列确实空了"这个约定维持住。
        while True:
            task_json = self.redis_client.lpop(self.queue)
            if not task_json:
                return None

            task_info = json.loads(task_json)
            task_id = task_info.get("kwargs", {}).get("task_id")
            if task_id:
                self._queued_task_ids.discard(task_id)
            tombstoned = task_id and self.is_task_tombstoned(task_id)
            if task_id and (tombstoned or cancellation.is_cancel_requested(task_id)):
                if tombstoned:
                    self.consume_task_tombstone(task_id)
                cancellation.finalize(task_id, stage="queue")
                continue
            # 将函数名称转换回函数对象
            task_info["func"] = FUNC_MAP[task_info["func"]]

            if "params" in task_info["kwargs"] and isinstance(
                task_info["kwargs"]["params"], dict
            ):
                try:
                    task_info["kwargs"]["params"] = VideoParams(
                        **task_info["kwargs"]["params"]
                    )
                except ValidationError as e:
                    logger.error(
                        "dropping queued task with params that fail current "
                        f"VideoParams validation (queued under an older, more "
                        f"permissive schema, or corrupted): {e}"
                    )
                    # 任务状态记录在入队前就已创建，且默认是 processing；如果只是
                    # 丢弃这条队列项而不动状态记录，API/WebUI 会一直显示任务在
                    # 运行，永远不会变成失败。用 patch_task 而不是 update_task，
                    # 这样如果用户已经删除了这个任务，我们不会又把它建回来。
                    task_id = task_info["kwargs"].get("task_id")
                    if task_id:
                        sm.state.patch_task(
                            task_id,
                            state=const.TASK_STATE_FAILED,
                            failed_stage="dequeue",
                            error=f"discarded stale queued task: {e}",
                        )
                    continue

            return task_info

    def is_queue_empty(self):
        return self.redis_client.llen(self.queue) == 0

    def queue_size(self):
        return self.redis_client.llen(self.queue)
