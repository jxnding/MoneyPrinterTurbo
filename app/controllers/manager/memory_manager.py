from queue import Empty, Queue
from typing import Dict

from app.controllers.manager.base_manager import TaskManager


class InMemoryTaskManager(TaskManager):
    def create_queue(self):
        return Queue(maxsize=self.max_queued_tasks)

    def enqueue(self, task: Dict):
        from app.services import cancellation

        task_id = task.get("kwargs", {}).get("task_id")
        if task_id and cancellation.is_cancel_requested(task_id):
            # A request can arrive while add_task holds the manager lock but
            # before this item is inserted. Tombstone it now so it is never
            # visible to a worker, even briefly.
            cancellation.finalize(task_id, stage="queue")
            return
        self.queue.put(task)
        if task_id:
            self._queued_task_ids.add(task_id)

    def dequeue(self):
        from app.services import cancellation

        while True:
            try:
                task = self.queue.get_nowait()
            except Empty:
                return None
            task_id = task.get("kwargs", {}).get("task_id")
            if task_id:
                self._queued_task_ids.discard(task_id)
            tombstoned = task_id and self.is_task_tombstoned(task_id)
            if task_id and (tombstoned or cancellation.is_cancel_requested(task_id)):
                if tombstoned:
                    self.consume_task_tombstone(task_id)
                cancellation.finalize(task_id, stage="queue")
                continue
            return task

    def is_queue_empty(self):
        return self.queue.empty()

    def queue_size(self):
        return self.queue.qsize()
