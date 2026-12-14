#!/usr/bin/env python3
"""Demo UI server: streams CQ-planned, graph-enriched story beats with prosody plans for narration."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import queue
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # the pipeline resolves config/, data/, planner/ relative to this folder

import yaml  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from generator.generator_dual import llm_generate  # noqa: E402
from generator.generator_enriched import _tidy_punctuation  # noqa: E402
from generator.prosody import build_prosody  # noqa: E402
from pipeline_enriched import (  # noqa: E402
    DEFAULT_GENERATOR_CFG,
    DEFAULT_GENERATOR_PARAMS,
    DEFAULT_GRAPH_EXPANSION_CFG,
    DEFAULT_RETRIEVER_CFG,
    DEFAULT_RETRIEVER_PARAMS,
    load_kg,
    run_enriched,
)

STATIC = Path(__file__).parent / "static"
RUNS_DIR = ROOT / "runs" / "ui"
RDF_FILES = [ROOT / "data" / "liveaid_instances_master.ttl"]
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b-instruct"  # q4 (9 GB); the q8 build swaps on a 24 GB Mac with other apps open

app = FastAPI(title="CQ StoryRAG demo")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_kg = None
_kg_lock = threading.Lock()
_run_lock = threading.Lock()


def get_kg():
    global _kg
    with _kg_lock:
        if _kg is None:
            _kg = load_kg(RDF_FILES)
        return _kg


def ollama_models() -> List[Dict[str, Any]]:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as r:
            return [{"name": m["name"], "gb": round(m.get("size", 0) / 1e9, 1)} for m in json.load(r).get("models", [])]
    except Exception:
        return []


def personas() -> List[Dict[str, str]]:
    data = yaml.safe_load((ROOT / "config" / "personas.yaml").read_text(encoding="utf-8"))
    return [{"name": k, "description": " ".join(str(v.get("description", "")).split())}
            for k, v in (data.get("personas") or {}).items()]


def beat_payload(rec: Dict[str, Any], prosody: Dict[str, Any]) -> Dict[str, Any]:
    seed_labels = {s["uri"]: s["label"] for seeds in (rec.get("seed_entities_by_cq") or {}).values() for s in seeds}
    facts = [{"cq_id": f.get("cq_id"), "subject": f["subject"], "predicate": f["predicate"], "object": f["object"],
              "hop": f.get("hop"), "seed": seed_labels.get(f.get("seed"), f.get("seed")), "score": f.get("score")}
             for f in rec.get("supporting_facts_used") or []]
    return {
        "beat_index": rec["beat_index"],
        "beat_title": rec["beat_title"],
        "text": rec["text"],
        "cq_ids": rec.get("cq_ids") or [],
        "questions": rec.get("questions") or [],
        "direct_evidence_by_cq": rec.get("direct_evidence_by_cq") or {},
        "seeds_by_cq": {cq: [{"label": s["label"], "source": s["source"]} for s in seeds]
                        for cq, seeds in (rec.get("seed_entities_by_cq") or {}).items()},
        "supporting_facts": facts,
        "prosody": prosody,
    }


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/options")
def options():
    plans = json.loads((ROOT / "data" / "narrative_plans.json").read_text(encoding="utf-8"))
    models = [{"provider": "ollama", "model": m["name"], "gb": m["gb"]} for m in ollama_models()
              if not re.search(r"embed|minilm|bge|nomic", m["name"])]
    if os.getenv("GOOGLE_API_KEY"):
        models.append({"provider": "gemini", "model": "gemini-2.5-flash"})
    models.append({"provider": "none", "model": "dry run (no LLM)"})
    default = next((m for m in models if m["model"] == DEFAULT_OLLAMA_MODEL), models[0])
    return {
        "personas": personas(),
        "lengths": sorted({ln for p in plans.values() for ln in p}, key=["Short", "Medium", "Long"].index),
        "models": models,
        "default_model": default,
        "expansion": {"max_hops": DEFAULT_GRAPH_EXPANSION_CFG["max_hops"],
                      "max_support_facts": DEFAULT_GRAPH_EXPANSION_CFG["max_support_facts"]},
    }


@app.get("/api/generate")
async def generate(request: Request, persona: str = "Emma", length: str = "Medium", seed: int = 42,
                   variant: str = "graph", max_hops: int = 2, provider: str = "ollama",
                   model: str = DEFAULT_OLLAMA_MODEL, prosody: str = "rules"):
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "A story is already being generated.")

    q: "queue.Queue[tuple]" = queue.Queue()
    cancelled = threading.Event()
    hops = 0 if variant == "cq_only" else max(1, min(int(max_hops), 2))
    variant_name = "CQOnly" if hops == 0 else "Enriched"
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{persona}-{length}-{variant_name}".lower()
    run_root = RUNS_DIR / tag

    def on_beat(rec):
        if cancelled.is_set():
            raise RuntimeError("cancelled")
        q.put(("status", {"stage": "prosody", "message": f"Planning narration for beat {rec['beat_index'] + 1}"}))
        pros = build_prosody(rec["text"], mode=prosody, provider=provider, model=model, llm_generate=llm_generate)
        rec["prosody"] = pros
        q.put(("beat", beat_payload(rec, pros)))

    def on_evidence(plan, evidence):
        items = evidence.get("items", [])
        beats = [{"beat_index": b["index"], "beat_title": b["title"],
                  "cq_ids": [it["id"] for it in items if it["beat"]["index"] == b["index"]]}
                 for b in plan.get("beats", [])]
        q.put(("plan", {"beats": beats, "cqs": len(items),
                        "seeded": sum(1 for it in items if it.get("evidence_pack", {}).get("seed_entities")),
                        "graph_facts": sum(len(it.get("expanded_rows") or []) for it in items)}))
        q.put(("status", {"stage": "write", "message": "Writing beats"}))

    def log(msg: str):
        m = str(msg)
        if "planner" in m:
            q.put(("status", {"stage": "plan", "message": "Selecting competency questions"}))
        elif "retriever" in m:
            q.put(("status", {"stage": "retrieve", "message": "Retrieved SPARQL evidence; expanding graph"}))
        elif "Beat" in m:
            q.put(("status", {"stage": "write", "message": m.split("] ", 1)[-1]}))

    def work():
        try:
            q.put(("status", {"stage": "plan", "message": "Loading knowledge graph"}))
            kg = get_kg()
            gcfg = {**copy.deepcopy(DEFAULT_GENERATOR_CFG), "llm_provider": provider, "llm_model": model}
            xcfg = {**copy.deepcopy(DEFAULT_GRAPH_EXPANSION_CFG), "max_hops": hops,
                    "variant": "CQ-only" if hops == 0 else "CQ+graph"}
            result = run_enriched(
                kg_meta=Path("index/KG/cq_metadata.json"), hy_meta=Path("index/Hybrid/cq_metadata.json"),
                narrative_plans=Path("data/narrative_plans.json"), rdf_files=RDF_FILES,
                persona=persona, length=length, items_per_beat=2, seed=seed,
                generator_params=copy.deepcopy(DEFAULT_GENERATOR_PARAMS),
                retriever_params=copy.deepcopy(DEFAULT_RETRIEVER_PARAMS),
                out_root=Path("."), retriever_cfg=copy.deepcopy(DEFAULT_RETRIEVER_CFG), generator_cfg=gcfg,
                graph_expansion_cfg=xcfg, use_external_planner=True,
                planner_path=Path("planner/planner_dual_random.py"), planner_match_strategy="intersect",
                run_root=run_root, persist_params=True, variant_name=variant_name,
                log=log, on_beat=on_beat, on_evidence=on_evidence, kg=kg,
            )
            prosody_out = [{"beat_index": a["beat_index"], **a.get("prosody", {})} for a in result["answers"]]
            (run_root / "generator" / f"prosody_{variant_name}.json").write_text(
                json.dumps(prosody_out, indent=2, ensure_ascii=False), encoding="utf-8")
            q.put(("done", {"run_id": tag, "run_dir": str(run_root.relative_to(ROOT))}))
        except Exception as e:
            q.put(("error", {"message": "Stopped." if cancelled.is_set() else f"{type(e).__name__}: {e}"}))
        finally:
            q.put(None)
            _run_lock.release()

    threading.Thread(target=work, daemon=True).start()

    async def stream():
        while True:
            if await request.is_disconnected():
                cancelled.set()
                return
            try:
                item = await asyncio.to_thread(q.get, True, 0.5)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is None:
                return
            yield sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _find_answers(run_dir: Path) -> Optional[Path]:
    hits = sorted(run_dir.rglob("answers_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0] if hits else None


def _variant(run_dir: Path, answers: Path) -> str:
    # Older runs predate --variant_name, so prefer the saved expansion config.
    cfg = next(iter(run_dir.rglob("graph_expansion_config.json")), None)
    if cfg:
        hops = json.loads(cfg.read_text(encoding="utf-8")).get("max_hops", 1)
        return "CQOnly" if int(hops) == 0 else "Enriched"
    return answers.stem.split("_", 1)[1]


@app.get("/api/runs")
def list_runs():
    out = []
    for base in [RUNS_DIR, ROOT / "runs"]:
        if not base.exists():
            continue
        for d in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d == RUNS_DIR:
                continue
            for sub in ([d] if base == RUNS_DIR else [d / "cq_graph", d / "cq_only"]):
                ans = _find_answers(sub) if sub.exists() else None
                if not ans:
                    continue
                first = json.loads(ans.read_text(encoding="utf-8").splitlines()[0])
                if str(first.get("text", "")).startswith("[dry run"):
                    continue
                out.append({"id": str(sub.relative_to(ROOT / "runs")), "variant": _variant(sub, ans),
                            "label": sub.relative_to(ROOT / "runs").as_posix(),
                            "beats": len(ans.read_text(encoding="utf-8").splitlines())})
    return out[:30]


@app.get("/api/runs/{run_id:path}")
def load_run(run_id: str, prosody: str = "rules"):
    run_dir = (ROOT / "runs" / run_id).resolve()
    if not str(run_dir).startswith(str((ROOT / "runs").resolve())) or not run_dir.exists():
        raise HTTPException(404, "Run not found")
    ans = _find_answers(run_dir)
    if not ans:
        raise HTTPException(404, "No answers file in run")
    saved = {}
    for pf in run_dir.rglob("prosody_*.json"):
        saved = {p["beat_index"]: p for p in json.loads(pf.read_text(encoding="utf-8"))}
    beats = []
    for line in ans.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec["text"] = _tidy_punctuation(rec.get("text", ""))
        pros = saved.get(rec["beat_index"]) if prosody == "saved" else None
        beats.append(beat_payload(rec, pros or build_prosody(rec["text"])))
    return {"run_id": run_id, "variant": _variant(run_dir, ans), "beats": beats}


@app.post("/api/prosody")
async def reprosody(request: Request):
    body = await request.json()
    return build_prosody(re.sub(r"\s+", " ", body.get("text", "")).strip())
