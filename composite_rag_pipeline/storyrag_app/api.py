"""HTTP API (/api/v1) and the web UI. Run with `python -m storyrag_app serve` or `uvicorn storyrag_app.api:app`."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Deque, Dict, Literal, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .engine import InvalidRequest, StoryEngine, StoryRequest
from .jobs import JobManager, QueueFull, TERMINAL
from .settings import Settings
from .store import StoryStore

API_VERSION = "1.0.0"
STATIC = Path(__file__).parent / "static"
log = logging.getLogger("storyrag.api")


class StoryIn(BaseModel):
    persona: str = Field("Emma", examples=["Emma", "Luca"])
    length: str = Field("Medium", examples=["Short", "Medium", "Long"])
    variant: Literal["cq_graph", "cq_only"] = "cq_graph"
    max_hops: int = Field(2, ge=1, le=2, description="Graph hops from seed entities (cq_graph only)")
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1, description="Plan seed; omit for a random plan")
    model: Optional[str] = Field(None, description="`provider:model` from /options; omit for the server default")
    prosody: Literal["rules", "llm"] = "rules"


class ProsodyIn(BaseModel):
    text: str = Field(..., max_length=8000)


class RateLimiter:
    """Sliding-window limit on new stories per client."""

    def __init__(self, limit: int, window_s: float):
        self.limit, self.window = limit, window_s
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> Optional[int]:
        """None if allowed (and recorded); otherwise seconds until the next slot."""
        if self.limit <= 0:
            return None
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return int(self.window - (now - q[0])) + 1
            q.append(now)
            return None

    def undo(self, key: str) -> None:
        """Give back the slot just recorded (for a request that was refused after all)."""
        with self._lock:
            q = self._hits.get(key)
            if q:
                q.pop()


def sse(event: str, data: Any, seq: Optional[int] = None) -> str:
    head = f"id: {seq}\n" if seq is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def story_markdown(story: Dict[str, Any]) -> str:
    req = story.get("request") or {}
    evidence = "question answers only" if req.get("variant") == "cq_only" else \
        f"question answers plus graph facts up to {req.get('max_hops')} hops away"
    lines = [f"# {story.get('title', 'Story')}", "",
             f"_Written for {req.get('persona')} with {evidence}, plan seed {req.get('seed')}, "
             f"by {story.get('model_label', req.get('model'))}._", ""]
    for b in story.get("beats") or []:
        lines += [f"## {b['beat_title']}", "", b["text"], "", f"<sub>Questions: {'; '.join(b.get('questions') or [])}</sub>", ""]
    return "\n".join(lines)


def story_ssml(story: Dict[str, Any]) -> str:
    return "\n\n".join(f"<!-- {b['beat_title']} -->\n{b['prosody']['ssml']}" for b in story.get("beats") or [])


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = StoryEngine(settings)
    store = StoryStore(settings.stories_dir, settings.featured_path)
    jobs = JobManager(engine, store, settings)
    limiter = RateLimiter(settings.rate_limit_per_hour, 3600)
    started = time.time()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Parse the KG in the background so the first story doesn't pay for it.
        threading.Thread(target=engine.warm_up, daemon=True).start()
        yield

    app = FastAPI(title="CQ StoryRAG API", version=API_VERSION, root_path=settings.root_path, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None,
                  description="Persona-conditioned stories planned by competency questions over the Live Aid knowledge graph.")
    app.state.settings, app.state.engine, app.state.store, app.state.jobs = settings, engine, store, jobs
    api = APIRouter(prefix="/api/v1")

    def client_key(request: Request) -> str:
        # Behind the trusted proxy, the LAST X-Forwarded-For entry is the address that proxy saw.
        # Earlier entries come from the visitor's own request and can be faked, so they're never used.
        if settings.trust_proxy_headers:
            fwd = request.headers.get("x-forwarded-for")
            if fwd:
                return fwd.split(",")[-1].strip()
        return request.client.host if request.client else "unknown"

    def find_story(story_id: str) -> Dict[str, Any]:
        job = jobs.get(story_id)
        if job:
            story, _ = job.snapshot()
            return story
        story = store.load(story_id)
        if not story:
            raise HTTPException(404, "Story not found")
        return story

    # ------------------------------------------------------------------ API
    @api.get("/health", tags=["meta"])
    def health():
        m = settings.default_model
        reason = settings.llm_ready(m)
        return {"status": "ok" if reason is None else "degraded", "version": API_VERSION,
                "uptime_s": int(time.time() - started), "kg_loaded": engine._kg is not None,
                "default_model": m.id, "llm_ready": reason is None, "llm_issue": reason, "queue": jobs.stats()}

    @api.get("/options", tags=["meta"])
    def options():
        return {**engine.options(), "limits": {"rate_limit_per_hour": settings.rate_limit_per_hour,
                                               "max_queue": settings.max_queue}}

    @api.post("/stories", status_code=202, tags=["stories"])
    def create_story(body: StoryIn, request: Request, response: Response):
        try:
            req, choice = engine.resolve(StoryRequest(**body.model_dump()))
        except InvalidRequest as e:
            raise HTTPException(400, str(e))
        reason = settings.llm_ready(choice)
        if reason:
            raise HTTPException(503, f"{choice.label} is not available: {reason}")
        key = client_key(request)
        wait = limiter.check(key)
        if wait is not None:
            raise HTTPException(429, f"Story limit reached ({settings.rate_limit_per_hour} per hour). "
                                     f"Try again in {max(1, wait // 60)} min, or replay a saved story.",
                                headers={"Retry-After": str(wait)})
        try:
            job = jobs.submit(req, choice, key)
        except QueueFull:
            limiter.undo(key)  # a refused request doesn't use up the visitor's hourly allowance
            raise HTTPException(503, "Too many stories are waiting. Try again in a minute.", headers={"Retry-After": "60"})
        story, _ = job.snapshot()
        base = f"{request.scope.get('root_path', '')}/api/v1/stories/{job.id}"
        response.headers["Location"] = base
        # `token` lets the caller (and only the caller) stop the story: DELETE with header X-Story-Token.
        return {"id": job.id, "token": job.token, "status": story["status"], "queue_position": story["queue_position"],
                "request": story["request"], "links": {"self": base, "events": f"{base}/events"}}

    @api.get("/stories", tags=["stories"])
    def list_stories(featured: bool = False, limit: int = 24):
        limit = max(1, min(limit, 100))
        if not featured and not settings.list_recent:
            return []
        return store.list(featured_only=featured, limit=limit)

    @api.get("/stories/{story_id}", tags=["stories"])
    def get_story(story_id: str):
        return find_story(story_id)

    @api.delete("/stories/{story_id}", tags=["stories"])
    def cancel_story(story_id: str, request: Request):
        find_story(story_id)
        job = jobs.get(story_id)
        token = request.headers.get("x-story-token", "")
        if job and not job.finished and not secrets.compare_digest(token.encode(), job.token.encode()):
            raise HTTPException(403, "Only the browser or client that started this story can stop it.")
        if not jobs.cancel(story_id):
            raise HTTPException(409, "Story has already finished")
        return {"id": story_id, "cancelling": True}

    @api.get("/stories/{story_id}/events", tags=["stories"],
             description="Server-Sent Events: `snapshot` (full story so far) first, then queued, started, status, "
                         "plan, beat and finally one of done / error / cancelled.")
    async def story_events(story_id: str, request: Request):
        job = jobs.get(story_id)
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if job is None or job.finished:
            # Finished stories (in memory or on disk) replay as one snapshot plus their terminal event.
            story = find_story(story_id)
            terminal = {v: k for k, v in TERMINAL.items()}.get(story.get("status"), "error")

            async def replay():
                yield sse("snapshot", story, 0)
                yield sse(terminal, {"message": story.get("error") or story.get("message")})
            return StreamingResponse(replay(), media_type="text/event-stream", headers=headers)

        async def stream():
            story, after = job.snapshot()
            yield sse("snapshot", story, after)
            last_ping = time.time()
            while True:
                events, finished = job.events_since(after)
                for e in events:
                    yield sse(e["event"], e["data"], e["seq"])
                    after = e["seq"]
                if finished and not job.events_since(after)[0]:
                    return
                if await request.is_disconnected():
                    return  # the story keeps going; the client can reconnect or open the link later
                if time.time() - last_ping > 15:
                    yield ": keep-alive\n\n"
                    last_ping = time.time()
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    @api.get("/stories/{story_id}/markdown", tags=["exports"], response_class=PlainTextResponse)
    def story_md(story_id: str):
        return PlainTextResponse(story_markdown(find_story(story_id)), media_type="text/markdown; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{story_id}.md"'})

    @api.get("/stories/{story_id}/ssml", tags=["exports"], response_class=PlainTextResponse)
    def story_ssml_export(story_id: str):
        return PlainTextResponse(story_ssml(find_story(story_id)), media_type="application/ssml+xml",
                                 headers={"Content-Disposition": f'attachment; filename="{story_id}.ssml"'})

    @api.post("/prosody", tags=["narration"])
    def prosody(body: ProsodyIn):
        from generator.prosody import build_prosody
        return build_prosody(" ".join(body.text.split()))

    app.include_router(api)

    # ------------------------------------------------------------------- UI
    index_html = (STATIC / "index.html").read_text(encoding="utf-8")

    def ui(request: Request) -> HTMLResponse:
        # A <base> tag keeps every relative URL working when the app is served under a sub-path.
        base = request.scope.get("root_path", "").rstrip("/") + "/"
        return HTMLResponse(index_html.replace("<head>", f'<head>\n  <base href="{base}">', 1))

    static_root = STATIC.resolve()

    def static(path: str) -> FileResponse:
        # A plain route rather than StaticFiles: mounted apps mis-resolve paths when a proxy strips root_path.
        f = (static_root / path).resolve()
        if static_root not in f.parents or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    def favicon() -> Response:
        svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='6' fill='#d4242c'/></svg>"
        return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})

    app.add_api_route("/", ui, methods=["GET"], include_in_schema=False)
    app.add_api_route("/s/{story_id}", ui, methods=["GET"], include_in_schema=False)
    app.add_api_route("/static/{path:path}", static, methods=["GET", "HEAD"], include_in_schema=False)
    app.add_api_route("/favicon.ico", favicon, methods=["GET"], include_in_schema=False)
    return app


def __getattr__(name: str):
    # `uvicorn storyrag_app.api:app` builds the app on first access, so importing this module
    # (e.g. in tests that call create_app with their own settings) starts no worker threads.
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
