#!/usr/bin/env python3
"""Merge CQ direct evidence with bounded graph expansion into one inspectable pack per CQ."""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional

from rdflib import Graph

from retriever.graph_expander import ExpansionConfig, KGIndex, expand_from_seeds, extract_seeds, tokens


def clean_n3_value(v: str) -> str:
    v = v.strip()
    if v.startswith("<") and v.endswith(">"):
        return v[1:-1]
    if v.startswith('"') and "^^" in v:
        return v.split("^^")[0].strip('"')
    if len(v) >= 2 and v[0] == v[-1] == '"':
        return v[1:-1]
    return v


def row_to_line(row: Dict[str, Any]) -> Optional[str]:
    parts = [clean_n3_value(v) for k, v in row.items()
             if not (isinstance(k, str) and k.startswith("__")) and isinstance(v, str) and v.strip()]
    parts = [p for p in parts if p]
    return " — ".join(parts) if parts else None


def fact_to_line(fact: Dict[str, Any]) -> str:
    return f"{fact['subject']} {fact['predicate']} {fact['object']}"


def fill_placeholders(text: str, params: Dict[str, Any]) -> str:
    return re.sub(r"\[([A-Za-z0-9_]+)\]", lambda m: str(params.get(m.group(1), m.group(0))), text or "")


def _bound_entities(item: Dict[str, Any], bindings: Dict[str, Any]) -> List[tuple]:
    found = (item.get("binding_report") or {}).get("found") or []
    return [(var, bindings[var]) for var in found if isinstance(bindings.get(var), str)]


def build_evidence_pack(
    item: Dict[str, Any],
    index: KGIndex,
    cfg: ExpansionConfig,
    *,
    persona: str = "",
    bindings: Optional[Dict[str, Any]] = None,
    question_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cq_text = fill_placeholders(item.get("question") or "", question_params or {})
    beat = item.get("beat") or {}
    direct = [ln for ln in (row_to_line(r) for r in item.get("rows") or []) if ln]

    seeds = extract_seeds(item.get("rows") or [], index,
                          bound_entities=_bound_entities(item, bindings or {}), cfg=cfg)
    # Seed names appear in nearly every neighbouring fact, so they would make every fact look relevant.
    entity_names = [s["label"] for s in seeds]
    entity_names += [str(v) for k, v in (question_params or {}).items() if f"[{k}]" in (item.get("question") or "")]
    entity_tokens = set().union(*(tokens(n) for n in entity_names)) if entity_names else set()
    cq_terms = (tokens(cq_text) | tokens(beat.get("title", ""))) - entity_tokens
    exp = expand_from_seeds(index, seeds, cq_terms=cq_terms, direct_text=" ".join(direct), cfg=cfg)

    return {
        "cq_id": item.get("id") or "CQ-UNK",
        "cq_text": cq_text,
        "beat_index": int(beat.get("index", 0)),
        "beat_title": beat.get("title") or "",
        "persona": persona,
        "direct_evidence": direct,
        "seed_entities": seeds,
        "expanded_evidence": [fact_to_line(f) for f in exp["facts"]],
        "expansion_trace": exp["facts"],
        "cq_terms": sorted(cq_terms),
        "expansion_stats": {**exp["stats"], "seeds": len(seeds),
                            "reason": None if seeds else "no_seeds_found"},
    }


def build_evidence_packs(
    plan_with_evidence: Dict[str, Any],
    kg: Graph,
    *,
    expansion_cfg: Optional[Dict[str, Any]] = None,
    persona: str = "",
    bindings: Optional[Dict[str, Any]] = None,
    question_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a deep copy of plan_with_evidence where each item gains evidence_pack, expanded_rows, expansion_trace."""
    cfg = ExpansionConfig.from_dict(expansion_cfg)
    index = KGIndex(kg)
    result = copy.deepcopy(plan_with_evidence)

    for item in result.get("items", []):
        pack = build_evidence_pack(item, index, cfg, persona=persona,
                                   bindings=bindings, question_params=question_params)
        item["evidence_pack"] = pack
        # Row-shaped copy consumed by eval/evaluate_rag.py for support/coverage scoring.
        item["expanded_rows"] = [
            {"subject": f["subject"], "predicate": f["predicate"], "object": f["object"],
             "__source": "graph_expansion", "__seed": f["seed"], "__hop": f["hop"]}
            for f in pack["expansion_trace"]
        ]
        item["expansion_trace"] = {
            "seeds": [s["uri"] for s in pack["seed_entities"]],
            **pack["expansion_stats"],
        }
    return result
