"""API tests with the dry-run provider (no LLM, no network). Run from composite_rag_pipeline/: pytest tests -q"""
from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from storyrag_app.api import create_app
from storyrag_app.settings import ModelChoice, Settings


def make_settings(tmp_path, **kw) -> Settings:
    s = Settings(stories_dir=tmp_path / "stories", default_model=ModelChoice("none", "dry-run"),
                 enable_dry_run=True, rate_limit_per_hour=0)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        yield c


def wait_done(client, sid, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        story = client.get(f"/api/v1/stories/{sid}").json()
        if story["status"] in ("done", "failed", "cancelled"):
            return story
        time.sleep(0.1)
    raise AssertionError(f"story {sid} did not finish")


def test_health_and_options(client):
    h = client.get("/api/v1/health").json()
    assert h["status"] == "ok" and h["default_model"] == "none:dry-run"
    o = client.get("/api/v1/options").json()
    assert {p["name"] for p in o["personas"]} == {"Emma", "Luca"}
    assert [x["name"] for x in o["lengths"]] == ["Short", "Medium", "Long"]
    assert o["lengths"][0]["beats_by_persona"]["Emma"] == 4
    assert [v["id"] for v in o["variants"]] == ["cq_graph", "cq_only"]


@pytest.mark.parametrize("variant", ["cq_graph", "cq_only"])
def test_story_lifecycle(client, variant):
    r = client.post("/api/v1/stories", json={"persona": "Luca", "length": "Short", "variant": variant})
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["request"]["seed"] is not None  # a random seed is chosen and reported back
    story = wait_done(client, body["id"])
    assert story["status"] == "done", story.get("error")
    assert len(story["beats"]) == len(story["plan"]["beats"]) == 4
    beat = story["beats"][0]
    assert beat["questions"] and beat["prosody"]["segments"]
    if variant == "cq_only":
        assert story["request"]["max_hops"] == 0 and story["plan"]["graph_facts"] == 0
    # exports
    assert client.get(f"/api/v1/stories/{body['id']}/markdown").text.startswith("# Short story for Luca")
    assert "<speak" in client.get(f"/api/v1/stories/{body['id']}/ssml").text
    # listed once finished
    assert any(s["id"] == body["id"] for s in client.get("/api/v1/stories").json())


def test_same_seed_same_plan(client):
    ids = [client.post("/api/v1/stories", json={"persona": "Emma", "length": "Medium", "seed": 7}).json()["id"]
           for _ in range(2)]
    plans = [wait_done(client, i)["plan"]["beats"] for i in ids]
    assert [b["cq_ids"] for b in plans[0]] == [b["cq_ids"] for b in plans[1]]


@pytest.mark.parametrize("body,fragment", [
    ({"persona": "Zed"}, "Unknown persona"),
    ({"length": "Epic"}, "Unknown length"),
    ({"model": "gemini:gemini-2.5-pro"}, "not enabled"),
])
def test_validation(client, body, fragment):
    r = client.post("/api/v1/stories", json=body)
    assert r.status_code == 400 and fragment in r.json()["detail"]


def test_bad_hops_rejected(client):
    assert client.post("/api/v1/stories", json={"max_hops": 3}).status_code == 422


def test_unknown_story_404(client):
    assert client.get("/api/v1/stories/s_doesnotexist").status_code == 404
    assert client.get("/api/v1/stories/..%2Fsecrets").status_code == 404


def test_gemini_without_key_is_503(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    s = make_settings(tmp_path, default_model=ModelChoice("gemini", "gemini-2.5-flash"))
    with TestClient(create_app(s)) as c:
        assert c.get("/api/v1/health").json()["status"] == "degraded"
        r = c.post("/api/v1/stories", json={})
        assert r.status_code == 503 and "GOOGLE_API_KEY" in r.json()["detail"]


def test_rate_limit(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_hour=2))) as c:
        codes = [c.post("/api/v1/stories", json={"length": "Short"}).status_code for _ in range(3)]
        assert codes == [202, 202, 429]


def test_sse_stream_replays_and_finishes(client):
    sid = client.post("/api/v1/stories", json={"length": "Short"}).json()["id"]
    events = []
    with client.stream("GET", f"/api/v1/stories/{sid}/events") as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                events.append(line[7:])
    assert events[0] == "snapshot" and events[-1] == "done"
    # A finished story replays as snapshot + done.
    with client.stream("GET", f"/api/v1/stories/{sid}/events") as r:
        replay = [l[7:] for l in r.iter_lines() if l.startswith("event: ")]
    assert replay == ["snapshot", "done"]


def test_queue_and_cancel(tmp_path):
    app = create_app(make_settings(tmp_path, workers=1))
    release = threading.Event()
    real_run = app.state.engine.run

    def slow_run(req, choice, run_dir, emit, cancelled=None):
        release.wait(10)
        return real_run(req, choice, run_dir, emit, cancelled)

    app.state.engine.run = slow_run
    with TestClient(app) as c:
        first = c.post("/api/v1/stories", json={"length": "Short"}).json()
        second = c.post("/api/v1/stories", json={"length": "Short"}).json()
        time.sleep(0.2)
        assert c.get(f"/api/v1/stories/{second['id']}").json()["queue_position"] == 1
        assert c.delete(f"/api/v1/stories/{second['id']}").status_code == 200
        assert c.get(f"/api/v1/stories/{second['id']}").json()["status"] == "cancelled"
        release.set()
        assert wait_done(c, first["id"])["status"] == "done"
        assert c.delete(f"/api/v1/stories/{first['id']}").status_code == 409


def test_parallel_workers(tmp_path):
    """Two workers share one KG: concurrent stories must not interfere, and seeds stay reproducible."""
    import generator.generator_dual as gd

    calls = []

    def fake_llm(provider, model, prompt, ollama_num_ctx=None):
        calls.append(model)
        time.sleep(0.05)
        return "A sentence about Live Aid. Another sentence, with a clause."

    s = make_settings(tmp_path, workers=2, default_model=ModelChoice("ollama", "fake"))
    orig = gd.llm_generate
    import generator.generator_enriched as ge
    ge_orig = ge.llm_generate
    gd.llm_generate = ge.llm_generate = fake_llm
    try:
        with TestClient(create_app(s)) as c:
            ids = [c.post("/api/v1/stories", json={"persona": p, "length": "Short", "seed": 11}).json()["id"]
                   for p in ("Emma", "Luca", "Emma", "Luca")]
            stories = [wait_done(c, i, timeout=60) for i in ids]
    finally:
        gd.llm_generate, ge.llm_generate = orig, ge_orig
    assert all(st["status"] == "done" for st in stories), [st.get("error") for st in stories]
    assert all(st["beats"][0]["text"].startswith("A sentence about Live Aid") for st in stories)
    plan = lambda st: [b["cq_ids"] for b in st["plan"]["beats"]]
    assert plan(stories[0]) == plan(stories[2]) and plan(stories[1]) == plan(stories[3])
    assert len(calls) == sum(len(st["beats"]) for st in stories)


def test_persistence_and_featured(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s)) as c:
        sid = c.post("/api/v1/stories", json={"length": "Short"}).json()["id"]
        wait_done(c, sid)
    (s.stories_dir / "featured.json").write_text(json.dumps([sid]))
    with TestClient(create_app(s)) as c:  # a fresh process reads the story from disk
        assert c.get(f"/api/v1/stories/{sid}").json()["status"] == "done"
        feat = c.get("/api/v1/stories?featured=true").json()
        assert [x["id"] for x in feat] == [sid] and feat[0]["featured"]


def test_ui_served_with_base_href(tmp_path):
    s = make_settings(tmp_path, root_path="/storyrag")
    with TestClient(create_app(s), root_path="/storyrag") as c:
        html = c.get("/").text
        assert '<base href="/storyrag/">' in html
        assert c.get("/s/s_abcdef1234").status_code == 200
        assert c.get("/static/app.js").status_code == 200
