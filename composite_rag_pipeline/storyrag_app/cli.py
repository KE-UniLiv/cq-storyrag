"""Command line: serve the app, generate featured stories, import older runs.

    python -m storyrag_app serve --port 8765
    python -m storyrag_app featured generate --personas Emma Luca --lengths Short Medium
    python -m storyrag_app featured list | add <id>… | remove <id>…
    python -m storyrag_app import-run runs/ui/20261211-042721-emma-short-enriched --featured
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from .settings import Settings


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .api import create_app

    settings = Settings.from_env()
    # Only believe X-Forwarded-* headers when a reverse proxy is known to set them (STORYRAG_TRUST_PROXY=1);
    # otherwise any client could spoof its address past the rate limit.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level=args.log_level,
                proxy_headers=settings.trust_proxy_headers,
                forwarded_allow_ips="*" if settings.trust_proxy_headers else None)


def _store(settings: Settings):
    from .store import StoryStore

    return StoryStore(settings.stories_dir, settings.featured_path)


def _featured(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    store = _store(settings)
    ids = store.featured_ids()
    if args.action == "list":
        for s in store.list(featured_only=True, limit=100):
            seed = "?" if s["seed"] is None else s["seed"]
            print(f"{s['id']}  {s['title']:<24} {s['variant']:<9} seed {seed!s:<6} {s['model']}")
        return
    if args.action == "add":
        missing = [i for i in args.ids if not store.load(i)]
        if missing:
            sys.exit(f"Not found: {', '.join(missing)}")
        store.set_featured(ids + args.ids)
    elif args.action == "remove":
        store.set_featured([i for i in ids if i not in set(args.ids)])
    elif args.action == "generate":
        _generate_featured(settings, store, args)
    print(f"Featured: {len(store.featured_ids())} stories")


def _generate_featured(settings: Settings, store, args: argparse.Namespace) -> None:
    from .engine import StoryEngine, StoryRequest
    from .jobs import JobManager

    settings.rate_limit_per_hour = 0
    settings.max_queue = 10_000
    engine = StoryEngine(settings)
    jobs = JobManager(engine, store, settings, recover=False)
    submitted = []
    for persona in args.personas:
        for length in args.lengths:
            req, choice = engine.resolve(StoryRequest(persona=persona, length=length, variant=args.variant,
                                                      seed=args.seed, model=args.model))
            if settings.llm_ready(choice):
                sys.exit(f"{choice.label}: {settings.llm_ready(choice)}")
            submitted.append(jobs.submit(req, choice, "cli"))
            print(f"queued {submitted[-1].id}  {length} story for {persona}, seed {req.seed}, {choice.label}")
    while not all(j.finished for j in submitted):
        time.sleep(1)
    ok = [j.id for j in submitted if j.story["status"] == "done"]
    for j in submitted:
        print(f"{j.id}  {j.story['status']}" + (f"  {j.story['error']}" if j.story.get("error") else ""))
    if not args.no_feature:
        store.set_featured(store.featured_ids() + ok)


def _model_label(spec: str) -> str:
    from .settings import ModelChoice

    try:
        return ModelChoice.parse(spec).label
    except ValueError:
        return spec


def _import_run(args: argparse.Namespace) -> None:
    """Turn a run folder written by the old demo or the grid runner into a story the app can show."""
    from generator.generator_enriched import _tidy_punctuation
    from generator.prosody import build_prosody

    from .engine import VARIANTS, beat_payload
    from .jobs import now_iso
    from .store import new_story_id

    settings = Settings.from_env()
    store = _store(settings)
    run_dir = Path(args.run_dir).resolve()
    answers = sorted(run_dir.rglob("answers_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not answers:
        sys.exit(f"No answers_*.jsonl under {run_dir}")
    ans = answers[0]
    variant_name = ans.stem.split("_", 1)[1]
    variant = next((k for k, v in VARIANTS.items() if v["pipeline_name"] == variant_name), None)
    if not variant:
        sys.exit(f"{ans.name}: only Enriched / CQOnly runs can be imported")
    saved = {}
    for pf in run_dir.rglob(f"prosody_{variant_name}.json"):
        saved = {p["beat_index"]: p for p in json.loads(pf.read_text(encoding="utf-8"))}
    beats = []
    for line in ans.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rec["text"] = _tidy_punctuation(rec.get("text", ""))
            if rec["text"].startswith("[dry run"):
                sys.exit("This is a dry run with no story text; nothing to import.")
            beats.append(beat_payload(rec, saved.get(rec["beat_index"]) or build_prosody(rec["text"])))

    cfg = next(iter(run_dir.rglob("graph_expansion_config.json")), None)
    hops = json.loads(cfg.read_text(encoding="utf-8")).get("max_hops", 2) if cfg else 2
    m = re.search(r"(emma|luca).*?(short|medium|long)", str(run_dir).lower())
    persona = args.persona or (m.group(1).title() if m else "Emma")
    length = args.length or (m.group(2).title() if m else "Medium")
    seed_match = re.search(r"seed(\d+)", str(run_dir))
    seed = args.seed if args.seed is not None else (int(seed_match.group(1)) if seed_match else None)
    model = args.model or "unknown"
    sid = new_story_id()
    story = {
        "id": sid, "status": "done", "title": f"{length} story for {persona}",
        "request": {"persona": persona, "length": length, "variant": variant, "max_hops": hops,
                    "seed": seed, "model": model, "prosody": "rules"},
        "model_label": _model_label(model),
        "created_at": now_iso(), "started_at": None, "finished_at": now_iso(), "queue_position": None,
        "stage": "done", "message": f"Imported from {run_dir.name}", "error": None,
        "plan": {"beats": [{"beat_index": b["beat_index"], "beat_title": b["beat_title"], "cq_ids": b["cq_ids"]} for b in beats],
                 "cqs": sum(len(b["cq_ids"]) for b in beats), "seeded": None,
                 "graph_facts": sum(len(b["supporting_facts"]) for b in beats)},
        "beats": beats, "imported_from": str(run_dir),
    }
    store.save(story)
    if args.featured:
        store.set_featured(store.featured_ids() + [sid])
    print(f"{sid}  {story['title']}  {len(beats)} beats  ({variant}){'  featured' if args.featured else ''}")


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="python -m storyrag_app", description="CQ StoryRAG app")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Run the web app and API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=_serve)

    f = sub.add_parser("featured", help="Manage the featured stories shown first in the gallery")
    fsub = f.add_subparsers(dest="action", required=True)
    fsub.add_parser("list")
    for name in ("add", "remove"):
        p = fsub.add_parser(name)
        p.add_argument("ids", nargs="+")
    g = fsub.add_parser("generate", help="Write new stories with the configured LLM and feature them")
    g.add_argument("--personas", nargs="+", default=["Emma", "Luca"])
    g.add_argument("--lengths", nargs="+", default=["Short", "Medium"])
    g.add_argument("--variant", default="cq_graph", choices=["cq_graph", "cq_only"])
    g.add_argument("--seed", type=int, default=None, help="Same seed for every story (default: random each)")
    g.add_argument("--model", default=None, help="provider:model (default: STORYRAG_LLM_PROVIDER/MODEL)")
    g.add_argument("--no-feature", action="store_true", help="Generate without adding to the featured list")
    f.set_defaults(func=_featured)

    i = sub.add_parser("import-run", help="Import a run folder (old demo or grid runner) as a story")
    i.add_argument("run_dir")
    i.add_argument("--featured", action="store_true")
    i.add_argument("--persona")
    i.add_argument("--length")
    i.add_argument("--seed", type=int, help="Plan seed, if known (older runs don't record it)")
    i.add_argument("--model", help="provider:model that wrote it, for the label (e.g. ollama:qwen2.5:14b-instruct)")
    i.set_defaults(func=_import_run)

    args = ap.parse_args(argv)
    args.func(args)
