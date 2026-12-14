"""StoryEngine: the Enriched pipeline (plan -> retrieve -> expand -> write -> narrate) behind one call.

The engine knows nothing about HTTP or queues. It loads the KG once, validates a request and runs
`pipeline_enriched.run_enriched`, reporting progress through an `emit(event, data)` callback:

    status  {"stage": plan|retrieve|write|narrate, "message": str}
    plan    {"beats": [{beat_index, beat_title, cq_ids}], "cqs", "seeded", "graph_facts"}
    beat    one beat payload (text, questions, evidence, prosody)
"""
from __future__ import annotations

import copy
import json
import os
import random
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from .settings import ModelChoice, Settings

# The pipeline modules resolve config/, data/ and planner/ relative to the working directory.
os.chdir(Path(__file__).resolve().parents[1])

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

Emit = Callable[[str, Dict[str, Any]], None]

LENGTH_ORDER = ["Short", "Medium", "Long"]
VARIANTS = {
    "cq_graph": {"label": "CQ + graph", "pipeline_name": "Enriched",
                 "description": "Answers each beat's competency questions, plus a few nearby knowledge-graph facts as context."},
    "cq_only": {"label": "CQ only", "pipeline_name": "CQOnly",
                "description": "Answers each beat's competency questions from their SPARQL results alone."},
}
# Short labels from the comments in config/personas.yaml, used when the YAML has no `title` key.
PERSONA_TITLES = {"Emma": "The Curious Novice", "Luca": "The Informed Enthusiast"}


class StoryCancelled(Exception):
    pass


class InvalidRequest(ValueError):
    pass


@dataclass
class StoryRequest:
    persona: str = "Emma"
    length: str = "Medium"
    variant: str = "cq_graph"      # cq_graph | cq_only
    max_hops: int = 2              # 1 or 2; ignored for cq_only
    seed: Optional[int] = None     # None = pick one at random (and report it back)
    model: Optional[str] = None    # "provider:model"; None = server default
    prosody: str = "rules"         # rules | llm

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class StoryEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._kg = None
        self._kg_lock = threading.Lock()
        root = settings.pipeline_root
        self.narrative_plans_path = root / "data" / "narrative_plans.json"
        self.plans = json.loads(self.narrative_plans_path.read_text(encoding="utf-8"))
        self.personas = self._load_personas(root / "config" / "personas.yaml")

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _load_personas(path: Path) -> Dict[str, Dict[str, Any]]:
        data = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("personas") or {}
        out = {}
        for name, p in data.items():
            out[name] = {
                "name": name,
                "title": p.get("title") or PERSONA_TITLES.get(name, ""),
                "description": " ".join(str(p.get("description", "")).split()),
                "tone": p.get("tone") or [],
                "reading_level": p.get("reading_level", ""),
            }
        return out

    def kg(self):
        with self._kg_lock:
            if self._kg is None:
                self._kg = load_kg(self.settings.kg_files)
            return self._kg

    def warm_up(self) -> int:
        return len(self.kg())

    # ---------------------------------------------------------------- options
    def lengths(self) -> List[str]:
        found = {ln for p in self.plans.values() for ln in p}
        return [ln for ln in LENGTH_ORDER if ln in found] + sorted(found - set(LENGTH_ORDER))

    def models(self) -> List[ModelChoice]:
        s = self.settings
        out: List[ModelChoice] = [s.default_model, *s.extra_models]
        if s.discover_ollama:
            out += [ModelChoice("ollama", m) for m in _ollama_models(s.ollama_url)]
        if s.enable_dry_run:
            out.append(ModelChoice("none", "dry-run"))
        seen, uniq = set(), []
        for m in out:
            if m.id not in seen:
                seen.add(m.id)
                uniq.append(m)
        return uniq

    def options(self) -> Dict[str, Any]:
        s = self.settings
        beats = {per: {ln: [b["beat"] for b in plan] for ln, plan in by_len.items()} for per, by_len in self.plans.items()}
        return {
            "personas": list(self.personas.values()),
            "lengths": [{"name": ln, "beats_by_persona": {per: len(beats.get(per, {}).get(ln, [])) for per in self.personas}}
                        for ln in self.lengths()],
            "beat_titles": beats,
            "variants": [{"id": k, "label": v["label"], "description": v["description"]} for k, v in VARIANTS.items()],
            "max_hops": [1, 2],
            "models": [{"id": m.id, "provider": m.provider, "model": m.model, "label": m.label,
                        "available": s.llm_ready(m) is None, "unavailable_reason": s.llm_ready(m)} for m in self.models()],
            "default_model": s.default_model.id,
            "prosody_modes": ["rules", "llm"] if s.allow_llm_prosody else ["rules"],
            "defaults": StoryRequest(model=s.default_model.id).to_dict(),
        }

    # ------------------------------------------------------------- validation
    def resolve(self, req: StoryRequest) -> tuple[StoryRequest, ModelChoice]:
        """Validate a request and fill in the defaults (random seed, default model)."""
        req = copy.copy(req)
        if req.persona not in self.personas:
            raise InvalidRequest(f"Unknown persona {req.persona!r}; choose from {sorted(self.personas)}")
        if req.length not in self.plans.get(req.persona, {}):
            raise InvalidRequest(f"Unknown length {req.length!r} for {req.persona}; choose from {self.lengths()}")
        if req.variant not in VARIANTS:
            raise InvalidRequest(f"Unknown variant {req.variant!r}; choose from {list(VARIANTS)}")
        if req.variant == "cq_graph" and req.max_hops not in (1, 2):
            raise InvalidRequest("max_hops must be 1 or 2")
        if req.variant == "cq_only":
            req.max_hops = 0
        if req.seed is None:
            req.seed = random.randint(0, 99_999)
        if not 0 <= int(req.seed) <= 2**31 - 1:
            raise InvalidRequest("seed must be between 0 and 2147483647")
        allowed = {m.id: m for m in self.models()}
        req.model = req.model or self.settings.default_model.id
        if req.model not in allowed:
            raise InvalidRequest(f"Model {req.model!r} is not enabled on this server")
        choice = allowed[req.model]
        if req.prosody not in ("rules", "llm") or (req.prosody == "llm" and not self.settings.allow_llm_prosody):
            raise InvalidRequest("prosody must be 'rules'" + (" or 'llm'" if self.settings.allow_llm_prosody else ""))
        return req, choice

    # -------------------------------------------------------------------- run
    def run(self, req: StoryRequest, choice: ModelChoice, run_dir: Path, emit: Emit,
            cancelled: Optional[threading.Event] = None) -> Dict[str, Any]:
        """Run one story synchronously. Returns {"beats", "plan", "pipeline_dir"}."""
        cancelled = cancelled or threading.Event()
        variant_name = VARIANTS[req.variant]["pipeline_name"]
        beats: List[Dict[str, Any]] = []
        plan_summary: Dict[str, Any] = {}

        def check_cancel():
            if cancelled.is_set():
                raise StoryCancelled()

        def log(msg: str):
            m = str(msg)
            if "✓ planner" in m:
                emit("status", {"stage": "retrieve", "message": "Running SPARQL queries for each question"})
            elif "✓ retriever" in m and req.max_hops > 0:
                emit("status", {"stage": "retrieve", "message": "Expanding the knowledge graph around each answer"})

        def on_evidence(plan: Dict[str, Any], evidence: Dict[str, Any]):
            check_cancel()
            items = evidence.get("items", [])
            plan_summary.update({
                "beats": [{"beat_index": b["index"], "beat_title": b["title"],
                           "cq_ids": [it["id"] for it in items if it["beat"]["index"] == b["index"]]}
                          for b in plan.get("beats", [])],
                "cqs": len(items),
                "seeded": sum(1 for it in items if it.get("evidence_pack", {}).get("seed_entities")),
                "graph_facts": sum(len(it.get("expanded_rows") or []) for it in items),
            })
            emit("plan", plan_summary)
            emit("status", {"stage": "write", "message": f"Writing beat 1 of {len(plan_summary['beats'])}"})

        def on_beat(rec: Dict[str, Any]):
            check_cancel()
            n = len(plan_summary.get("beats") or [])
            emit("status", {"stage": "narrate", "message": f"Planning narration for beat {rec['beat_index'] + 1}"})
            rec["text"] = _tidy_punctuation(rec.get("text", ""))
            pros = build_prosody(rec["text"], mode=req.prosody, provider=choice.provider, model=choice.model,
                                 llm_generate=llm_generate)
            rec["prosody"] = pros
            payload = beat_payload(rec, pros)
            beats.append(payload)
            emit("beat", payload)
            if rec["beat_index"] + 1 < n:
                emit("status", {"stage": "write", "message": f"Writing beat {rec['beat_index'] + 2} of {n}"})
            check_cancel()

        emit("status", {"stage": "plan", "message": "Choosing competency questions for each beat"})
        kg = self.kg()
        gcfg = {**copy.deepcopy(DEFAULT_GENERATOR_CFG), "llm_provider": choice.provider, "llm_model": choice.model}
        xcfg = {**copy.deepcopy(DEFAULT_GRAPH_EXPANSION_CFG), "max_hops": req.max_hops,
                "variant": "CQ-only" if req.max_hops == 0 else "CQ+graph"}
        pipeline_dir = run_dir / "pipeline"
        run_enriched(
            kg_meta=self.settings.pipeline_root / "index" / "KG" / "cq_metadata.json",
            hy_meta=self.settings.pipeline_root / "index" / "Hybrid" / "cq_metadata.json",
            narrative_plans=self.narrative_plans_path, rdf_files=self.settings.kg_files,
            persona=req.persona, length=req.length, items_per_beat=2, seed=int(req.seed),
            generator_params=copy.deepcopy(DEFAULT_GENERATOR_PARAMS),
            retriever_params=copy.deepcopy(DEFAULT_RETRIEVER_PARAMS),
            out_root=Path("."), retriever_cfg=copy.deepcopy(DEFAULT_RETRIEVER_CFG), generator_cfg=gcfg,
            graph_expansion_cfg=xcfg, use_external_planner=True,
            planner_path=self.settings.pipeline_root / "planner" / "planner_dual_random.py",
            planner_match_strategy="intersect", run_root=pipeline_dir, persist_params=True,
            variant_name=variant_name, log=log, on_beat=on_beat, on_evidence=on_evidence, kg=kg,
        )
        (pipeline_dir / "generator" / f"prosody_{variant_name}.json").write_text(
            json.dumps([{"beat_index": b["beat_index"], **b["prosody"]} for b in beats], indent=2, ensure_ascii=False),
            encoding="utf-8")
        return {"beats": beats, "plan": plan_summary, "pipeline_dir": pipeline_dir}


# ---------------------------------------------------------------------- helpers
def beat_payload(rec: Dict[str, Any], prosody: Dict[str, Any]) -> Dict[str, Any]:
    """The public shape of one beat: text, the questions it answers and where every fact came from."""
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


def _ollama_models(base_url: str) -> List[str]:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=1.5) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return []
    return [n for n in names if not any(k in n for k in ("embed", "minilm", "bge", "nomic"))]
