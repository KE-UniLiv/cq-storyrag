"""Story jobs: a bounded queue, a few worker threads, and an event log per story for live streaming.

Every job keeps an ordered list of events (seq 1, 2, …). The API streams them over SSE and a
client that reconnects resumes from the last seq it saw. Finished stories are saved by StoryStore
and stay readable after the job is evicted from memory or the server restarts.
"""
from __future__ import annotations

import copy
import logging
import secrets
import threading
import time
import traceback
from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

from .engine import StoryCancelled, StoryEngine, StoryRequest
from .settings import ModelChoice, Settings
from .store import StoryStore, new_story_id

log = logging.getLogger("storyrag.jobs")

TERMINAL = {"done": "done", "error": "failed", "cancelled": "cancelled"}
KEEP_FINISHED_IN_MEMORY = 200


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class QueueFull(Exception):
    pass


class Job:
    def __init__(self, story_id: str, req: StoryRequest, choice: ModelChoice, client: str):
        self.id = story_id
        self.req = req
        self.choice = choice
        self.client = client
        self.cancel = threading.Event()
        self.token = secrets.token_urlsafe(16)  # proves who started it; never saved with the story
        self.cond = threading.Condition()
        self.events: List[Dict[str, Any]] = []
        self.story: Dict[str, Any] = {
            "id": story_id,
            "status": "queued",            # queued | running | done | failed | cancelled
            "title": f"{req.length} story for {req.persona}",
            "request": req.to_dict(),
            "model_label": choice.label,
            "created_at": now_iso(),
            "started_at": None,
            "finished_at": None,
            "queue_position": None,
            "stage": None,
            "message": None,
            "plan": None,
            "beats": [],
            "error": None,
        }

    # ------------------------------------------------------------- events
    def emit(self, event: str, data: Dict[str, Any]) -> None:
        with self.cond:
            self._apply(event, data)
            self.events.append({"seq": len(self.events) + 1, "event": event, "data": data})
            self.cond.notify_all()

    def _apply(self, event: str, data: Dict[str, Any]) -> None:
        s = self.story
        if event == "queued":
            s["queue_position"] = data["position"]
        elif event == "started":
            s.update(status="running", queue_position=None, started_at=now_iso())
        elif event == "status":
            s.update(stage=data.get("stage"), message=data.get("message"))
        elif event == "plan":
            s["plan"] = data
        elif event == "beat":
            s["beats"].append(data)
        elif event in TERMINAL:
            s.update(status=TERMINAL[event], finished_at=now_iso(), queue_position=None,
                     stage="done", message=data.get("message"))
            if event == "error":
                s["error"] = data.get("message")

    @property
    def finished(self) -> bool:
        return self.story["status"] in TERMINAL.values()

    def snapshot(self) -> Tuple[Dict[str, Any], int]:
        with self.cond:
            return copy.deepcopy(self.story), len(self.events)

    def events_since(self, after: int) -> Tuple[List[Dict[str, Any]], bool]:
        """Events with seq > after, and whether the job has finished (non-blocking; the API polls)."""
        with self.cond:
            return self.events[after:], self.finished


class JobManager:
    def __init__(self, engine: StoryEngine, store: StoryStore, settings: Settings, recover: bool = True):
        self.engine = engine
        self.store = store
        self.settings = settings
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)
        self._pending: Deque[Job] = deque()
        self._running: Dict[str, Job] = {}
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        if recover:  # only the server does this; a CLI run beside it must not touch the server's live stories
            self._mark_interrupted()
        for i in range(settings.workers):
            threading.Thread(target=self._worker, name=f"story-worker-{i}", daemon=True).start()

    # --------------------------------------------------------------- public
    def submit(self, req: StoryRequest, choice: ModelChoice, client: str) -> Job:
        with self._lock:
            if len(self._pending) >= self.settings.max_queue:
                raise QueueFull()
            job = Job(new_story_id(), req, choice, client)
            self._jobs[job.id] = job
            self._pending.append(job)
            # Sent before the lock is released, so no worker can send 'started' ahead of it.
            job.emit("queued", {"position": len(self._pending), "running": len(self._running)})
            self._work.notify()
        return job

    def get(self, story_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(story_id)

    def cancel(self, story_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(story_id)
            if not job or job.finished:
                return False
            job.cancel.set()
            was_pending = job in self._pending
            if was_pending:
                self._pending.remove(job)
        if was_pending:
            job.emit("cancelled", {"message": "Cancelled before it started."})
            self._save(job)
            self._announce_positions()
        return True

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"queued": len(self._pending), "running": len(self._running), "workers": self.settings.workers,
                    "max_queue": self.settings.max_queue}

    # -------------------------------------------------------------- workers
    def _worker(self) -> None:
        while True:
            with self._lock:
                while not self._pending:
                    self._work.wait()
                job = self._pending.popleft()
                self._running[job.id] = job
            self._announce_positions()
            try:
                self._run(job)
            finally:
                with self._lock:
                    self._running.pop(job.id, None)
                    self._evict()

    def _run(self, job: Job) -> None:
        job.emit("started", {"model": job.choice.label})
        t0 = time.time()
        try:
            result = self.engine.run(job.req, job.choice, self.store.story_dir(job.id), job.emit, job.cancel)
            with job.cond:
                job.story["pipeline_dir"] = f"{job.id}/pipeline"
                job.story["duration_s"] = round(time.time() - t0, 1)
            job.emit("done", {"message": f"Finished in {time.time() - t0:.0f} s", "beats": len(result["beats"])})
        except StoryCancelled:
            job.emit("cancelled", {"message": "Stopped. Beats written so far are kept."})
        except Exception as e:  # report every failure to the client instead of dropping the stream
            log.error("story %s failed: %s", job.id, traceback.format_exc())
            job.emit("error", {"message": friendly_error(e)})
        finally:
            self._save(job)

    # -------------------------------------------------------------- helpers
    def _announce_positions(self) -> None:
        with self._lock:
            waiting = list(self._pending)
            running = len(self._running)
        for i, j in enumerate(waiting):
            if j.story.get("queue_position") != i + 1:
                j.emit("queued", {"position": i + 1, "running": running})

    def _save(self, job: Job) -> None:
        try:
            self.store.save(job.snapshot()[0])
        except Exception:
            log.error("could not save story %s: %s", job.id, traceback.format_exc())

    def _evict(self) -> None:
        finished = [k for k, j in self._jobs.items() if j.finished]
        for k in finished[:max(0, len(finished) - KEEP_FINISHED_IN_MEMORY)]:
            self._jobs.pop(k, None)

    def _mark_interrupted(self) -> None:
        """Stories left queued/running by a previous process will never finish; mark them failed."""
        for d in self.store.root.iterdir() if self.store.root.exists() else []:
            if not d.is_dir():
                continue
            story = self.store.load(d.name)
            if story and story.get("status") in ("queued", "running"):
                story.update(status="failed", error="The server restarted before this story finished.",
                             finished_at=now_iso())
                self.store.save(story)


def friendly_error(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "google_api_key" in low:
        return "The server has no Gemini API key configured."
    if any(k in low for k in ("429", "resource_exhausted", "quota")):
        return "The language model is over its rate limit or quota. Try again in a minute."
    if any(k in low for k in ("503", "unavailable", "overloaded", "timed out", "timeout")):
        return "The language model did not respond in time. Try again shortly."
    if "connection refused" in low and "11434" in low:
        return "The local Ollama server is not running."
    return f"{type(e).__name__}: {msg[:300]}"
