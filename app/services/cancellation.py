"""Cooperative, persisted task cancellation.

Cancellation is deliberately cooperative: provider requests that are already in
flight are allowed to return, while every pipeline boundary and long local loop
checks this service. The in-process Event makes the common case immediate; the
state-store flag is the source of truth for Redis workers and restarts.
"""

from datetime import datetime, timezone
import threading

from loguru import logger

from app.models import const
from app.services import state as sm


class TaskCancelled(Exception):
    def __init__(self, task_id: str, stage: str = ""):
        self.task_id = task_id
        self.stage = stage or "unknown"
        super().__init__(f"task {task_id} canceled at {self.stage}")


_events: dict[str, threading.Event] = {}
# A queued task can be canceled and then deleted before a worker pops its queue
# entry.  The persisted task hash is intentionally removed by deletion, so the
# queue needs a small, separate tombstone that survives that deletion.  Queue
# managers consume it when the corresponding entry is discarded; it is not
# task metadata and never contains credentials or configuration.
_queue_tombstones: set[str] = set()
_events_lock = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def event_for(task_id: str) -> threading.Event:
    with _events_lock:
        return _events.setdefault(task_id, threading.Event())


def clear(task_id: str) -> None:
    with _events_lock:
        _events.pop(task_id, None)


def mark_queue_tombstone(task_id: str) -> None:
    """Prevent a queued entry from starting after its task state is removed."""
    with _events_lock:
        _queue_tombstones.add(str(task_id))


def is_queue_tombstoned(task_id: str) -> bool:
    with _events_lock:
        return str(task_id) in _queue_tombstones


def consume_queue_tombstone(task_id: str) -> None:
    """Release a tombstone after its queue entry has been physically removed."""
    with _events_lock:
        _queue_tombstones.discard(str(task_id))


def is_cancel_requested(task_id: str) -> bool:
    with _events_lock:
        event = _events.get(task_id)
    if event is not None and event.is_set():
        return True
    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        # A state outage must not turn a cancellation check into an unrelated
        # pipeline failure. The local event remains authoritative in this process.
        logger.warning(f"failed to observe cancellation state: task_id={task_id}, error={exc}")
        return False
    requested_value = task.get("cancel_requested") if isinstance(task, dict) else False
    requested = requested_value is True or str(requested_value).lower() == "true"
    canceled = isinstance(task, dict) and task.get("state") == const.TASK_STATE_CANCELLED
    if requested or canceled:
        event_for(task_id).set()
    return requested or canceled


def checkpoint(task_id: str, stage: str) -> None:
    if not is_cancel_requested(task_id):
        return
    try:
        sm.state.patch_task(task_id, cancel_stage=stage)
    except Exception:
        logger.warning(f"failed to persist cancellation stage: task_id={task_id}, stage={stage}")
    raise TaskCancelled(task_id, stage)


def request_cancel(task_id: str, reason: str = "") -> tuple[int, dict | None]:
    """Request cancellation and return ``(status, snapshot)``.

    Status is 404 for missing tasks, 202 for active tasks, and 200 for a terminal
    task. The operation is idempotent and repeated requests retain the first
    timestamp/reason unless a caller supplies a more useful reason.
    """
    requested_at = _now()
    reason = reason.strip() or "user requested cancellation"
    try:
        result = sm.state.request_cancel(task_id, requested_at, reason.strip())
    except Exception as exc:
        logger.exception(f"failed to request cancellation: task_id={task_id}, error={exc}")
        raise
    if result == 0:
        return 404, None
    task = sm.state.get_task(task_id)
    if result == 2:
        # Do not retain an event for a terminal task. This matters for repeated
        # Stop clicks and for task IDs reused by callers in long-lived workers.
        clear(task_id)
        return 200, task
    event_for(task_id).set()
    return 202, task


def finalize(task_id: str, stage: str = "", reason: str = "") -> dict | None:
    """Atomically record canceled terminal state, preserving existing fields."""
    task = sm.state.get_task(task_id)
    if not task:
        return None
    canceled_at = _now()
    result = sm.state.cancel_task(task_id, canceled_at, reason, stage)
    if result == 1:
        task = sm.state.get_task(task_id)
        if task and task.get("state") == const.TASK_STATE_CANCELLED:
            clear(task_id)
        return task
    # A complete/failed transition won the race; never overwrite it.
    task = sm.state.get_task(task_id)
    if task and is_terminal(task):
        clear(task_id)
    return task


def is_terminal(task: dict | None) -> bool:
    return bool(task and task.get("state") in {
        const.TASK_STATE_COMPLETE,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_CANCELLED,
    })
