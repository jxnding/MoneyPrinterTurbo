from datetime import datetime
from pathlib import Path
import tempfile

import pytest

from app.controllers.manager.memory_manager import InMemoryTaskManager
from app.models import const
from app.services import cancellation
from app.services import task_artifacts
from app.services import state as sm
from app.services import task as task_service
from app.services import video


def setup_function():
    sm.state = sm.MemoryState()
    cancellation._events.clear()
    cancellation._queue_tombstones.clear()


def test_cancel_is_idempotent_and_late_completion_cannot_win():
    sm.state.update_task("task-1", state=const.TASK_STATE_PROCESSING, progress=42)
    status, first = cancellation.request_cancel("task-1", "user stopped")
    assert status == 202
    requested_at = first["cancel_requested_at"]

    status, second = cancellation.request_cancel("task-1", "duplicate")
    assert status == 202
    assert second["cancel_requested_at"] == requested_at

    canceled = cancellation.finalize("task-1", stage="materials")
    assert canceled["state"] == const.TASK_STATE_CANCELLED
    sm.state.update_task(
        "task-1", state=const.TASK_STATE_COMPLETE, progress=100, videos=["final.mp4"]
    )
    assert sm.state.get_task("task-1")["state"] == const.TASK_STATE_CANCELLED
    assert "task-1" not in cancellation._events


def test_terminal_races_preserve_artifacts_and_cancel_timestamp():
    sm.state.update_task(
        "race",
        state=const.TASK_STATE_PROCESSING,
        progress=42,
        combined_videos=["combined-1.mp4"],
    )
    status, requested = cancellation.request_cancel("race", "stop before render commits")
    assert status == 202
    requested_at = requested["cancel_requested_at"]

    # Both terminal paths are late workers. Neither may reopen the state, and
    # artifacts reported by either worker remain useful for cleanup/inspection.
    sm.state.update_task(
        "race",
        state=const.TASK_STATE_COMPLETE,
        progress=100,
        videos=["final-1.mp4"],
    )
    sm.state.patch_task(
        "race",
        state=const.TASK_STATE_FAILED,
        progress=100,
        error="late provider failure",
    )
    task = sm.state.get_task("race")
    assert task["state"] == const.TASK_STATE_CANCELLED
    assert task["progress"] == 42
    assert task["videos"] == ["final-1.mp4"]
    assert task["combined_videos"] == ["combined-1.mp4"]
    assert task["cancel_requested_at"] == requested_at
    assert datetime.fromisoformat(task["cancel_requested_at"])
    assert datetime.fromisoformat(task["canceled_at"])


def test_compare_and_set_cannot_complete_after_cancel_request():
    sm.state.update_task("cas-race", state=const.TASK_STATE_PROCESSING, progress=20)
    cancellation.request_cancel("cas-race", "stop")

    assert not sm.state.compare_and_set_task(
        "cas-race",
        const.TASK_STATE_PROCESSING,
        const.TASK_STATE_COMPLETE,
        progress=100,
        videos=["final.mp4"],
    )
    task = sm.state.get_task("cas-race")
    assert task["state"] == const.TASK_STATE_CANCELLED
    assert task["progress"] == 20
    assert task["videos"] == ["final.mp4"]


def test_checkpoint_raises_after_persisted_request():
    sm.state.update_task("task-2", state=const.TASK_STATE_PROCESSING)
    cancellation.request_cancel("task-2", "test")
    with pytest.raises(cancellation.TaskCancelled) as error:
        cancellation.checkpoint("task-2", "audio")
    assert error.value.stage == "audio"
    assert sm.state.get_task("task-2")["cancel_stage"] == "audio"


def test_moviepy_logger_accepts_proglog_old_value_and_observes_stop():
    task_id = "moviepy-progress"
    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING)
    cancellation.request_cancel(task_id, "stop during render")

    logger = video._CancellationMoviePyLogger(task_id)
    with pytest.raises(cancellation.TaskCancelled) as error:
        logger.bars_callback("frame_index", "index", 2, 1)

    assert error.value.stage == "moviepy:frame_index:index"


def test_cancel_cleanup_preserves_completed_manifest_stage():
    with tempfile.TemporaryDirectory() as temp_dir:
        tasks_root = Path(temp_dir) / "tasks"

        def task_dir(task_id=""):
            target = tasks_root / str(task_id) if task_id else tasks_root
            target.mkdir(parents=True, exist_ok=True)
            return str(target)

        with (
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            monkeypatch.setattr(task_service.utils, "task_dir", task_dir)
            monkeypatch.setattr(task_artifacts.utils, "task_dir", task_dir)
            completed = Path(task_dir("cancel")) / "combined-1.mp4"
            completed.write_bytes(b"complete")
            partial = Path(task_dir("cancel")) / "final-1.mp4"
            partial.write_bytes(b"partial")
            task_artifacts.record_stage(
                "cancel", "combined_video_1", "fingerprint", [completed]
            )

            task_service._cleanup_cancelled_artifacts("cancel", {})

        assert completed.exists()
        assert not partial.exists()


def test_progress_updates_preserve_lineage_and_provider_outcomes():
    sm.state.update_task(
        "observable",
        parent_task_id="parent",
        reused_stages=["narration"],
        material_provider_results=[{"provider": "pexels", "status": "empty"}],
    )

    sm.state.update_task("observable", progress=50)

    task = sm.state.get_task("observable")
    assert task["parent_task_id"] == "parent"
    assert task["reused_stages"] == ["narration"]
    assert task["material_provider_results"][0]["status"] == "empty"


def test_queued_cancel_is_tombstoned_without_blocking_dequeue():
    manager = InMemoryTaskManager(max_concurrent_tasks=0, max_queued_tasks=2)
    sm.state.update_task("queued", state=const.TASK_STATE_PROCESSING)
    manager.add_task(task_service.start, task_id="queued", params=None)
    status, task = manager.cancel_task("queued", "queued stop")
    assert status == 202
    assert task["state"] == const.TASK_STATE_CANCELLED
    assert sm.state.get_task("queued")["state"] == const.TASK_STATE_CANCELLED
    assert manager.dequeue() is None


def test_queued_cancel_then_delete_cannot_start_stale_entry():
    """Deleting the canceled task hash must not erase its queue tombstone."""
    manager = InMemoryTaskManager(max_concurrent_tasks=0, max_queued_tasks=2)
    sm.state.update_task("queued-delete", state=const.TASK_STATE_PROCESSING)
    manager.add_task(task_service.start, task_id="queued-delete", params=None)

    status, task = manager.cancel_task("queued-delete", "queued stop")
    assert status == 202
    assert task["state"] == const.TASK_STATE_CANCELLED

    # This is the normal delete path after Stop: the task record disappears,
    # while the queue item is still waiting for a worker slot.
    sm.state.delete_task("queued-delete")
    assert manager.dequeue() is None
    assert not cancellation.is_queue_tombstoned("queued-delete")


def test_terminal_stop_is_200_and_does_not_retain_local_event():
    sm.state.update_task("done", state=const.TASK_STATE_COMPLETE, progress=100)
    status, task = cancellation.request_cancel("done", "repeated stop")

    assert status == 200
    assert task["state"] == const.TASK_STATE_COMPLETE
    assert "done" not in cancellation._events
