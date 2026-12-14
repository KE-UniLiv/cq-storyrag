#!/usr/bin/env python3
"""Bounded, traceable per-CQ graph expansion: seeds -> BFS -> CQ-relevance ranking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDFS

SCHEMA_NAME = URIRef("http://schema.org/name")

# Local names of predicates that are structural or redundant for storytelling.
DEFAULT_EXCLUDE_PREDICATES: List[str] = [
    "type", "sameAs", "subClassOf", "subPropertyOf", "domain", "range",
    "label", "name", "image", "url", "identifier", "propertyID", "position",
]

_STOP = set("""
a an and are as at be by for from has have in is it its of on or that the this to was were which who
what when where why how did does do with into their they he she his her than then there these those
""".split())


@dataclass
class ExpansionConfig:
    max_hops: int = 2                  # 0 disables expansion (CQ-only ablation)
    top_k: int = 6                     # facts kept per CQ after ranking
    max_nodes: int = 50                # hard cap on nodes visited per CQ
    max_neighbors_per_node: int = 15   # fan-out cap when moving to the next hop
    max_seeds: int = 6
    include_predicates: Optional[List[str]] = None   # whitelist of predicate local names
    exclude_predicates: List[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE_PREDICATES))
    min_relevance_hop2: int = 1        # hop-2 facts must share at least this many CQ terms
    max_per_predicate: int = 2         # diversity cap so one relation can't fill the pack
    max_literal_chars: int = 240
    seed_sources: List[str] = field(default_factory=lambda: ["row_uri", "label_match", "cq_binding"])

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ExpansionConfig":
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)


def tokens(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2 and t not in _STOP}


def local_name(uri: str) -> str:
    uri = str(uri)
    tail = re.split(r"[#/]", uri.rstrip("/"))[-1] or uri
    tail = tail.replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", tail).strip()


def _pred_local(p: str) -> str:
    return re.split(r"[#/]", str(p).rstrip("/"))[-1]


class KGIndex:
    """Label lookups over a loaded graph; build once and share across beats."""

    def __init__(self, kg: Graph):
        self.kg = kg
        self._label_cache: Dict[Any, str] = {}
        self._named: Set[Any] = set()
        self.by_label: Dict[str, URIRef] = {}
        for pred in (SCHEMA_NAME, RDFS.label):
            for s, o in kg.subject_objects(pred):
                if isinstance(s, URIRef) and isinstance(o, Literal):
                    self.by_label.setdefault(str(o).strip().lower(), s)

    def label(self, node: Any, max_chars: int = 240) -> str:
        if isinstance(node, Literal):
            s = re.sub(r"\s+", " ", str(node)).strip()
            return s if len(s) <= max_chars else s[: max_chars - 1].rstrip() + "…"
        if node in self._label_cache:
            return self._label_cache[node]
        lab = None
        if isinstance(node, URIRef):
            for pred in (SCHEMA_NAME, RDFS.label):
                lab = next((str(o) for o in self.kg.objects(node, pred) if isinstance(o, Literal)), None)
                if lab:
                    self._named.add(node)
                    break
        lab = lab or (local_name(node) if isinstance(node, URIRef) else "(anonymous node)")
        self._label_cache[node] = lab
        return lab

    def is_named(self, node: Any) -> bool:
        self.label(node)
        return isinstance(node, Literal) or node in self._named

    def expand_curie(self, value: str) -> Optional[URIRef]:
        value = (value or "").strip()
        if value.startswith("<") and value.endswith(">"):
            return URIRef(value[1:-1])
        if value.startswith("http"):
            return URIRef(value)
        if ":" in value:
            prefix, rest = value.split(":", 1)
            for pfx, ns in self.kg.namespaces():
                if pfx == prefix:
                    return URIRef(str(ns) + rest)
        return None

    def exists(self, node: URIRef) -> bool:
        return (node, None, None) in self.kg or (None, None, node) in self.kg


_ANGLE_URI_RE = re.compile(r"^<(https?://[^>]+)>$")


def _row_values(row: Dict[str, Any]) -> Iterable[str]:
    for k, v in (row or {}).items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        if isinstance(v, str) and v.strip():
            yield v.strip()


def _literal_text(v: str) -> str:
    if v.startswith('"'):
        return v[1:].split('"^^')[0].split('"@')[0].rstrip('"')
    return v


def extract_seeds(
    rows: List[Dict[str, Any]],
    index: KGIndex,
    *,
    bound_entities: Optional[List[Tuple[str, str]]] = None,
    cfg: Optional[ExpansionConfig] = None,
) -> List[Dict[str, str]]:
    """Return [{uri, label, source}] seeds, de-duplicated and capped at cfg.max_seeds."""
    cfg = cfg or ExpansionConfig()
    seeds: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def add(ref: Optional[URIRef], source: str, via: str = "") -> None:
        if ref is None or str(ref) in seen or not index.exists(ref):
            return
        seen.add(str(ref))
        seeds.append({"uri": str(ref), "label": index.label(ref), "source": source, "via": via})

    for row in rows or []:
        for v in _row_values(row):
            m = _ANGLE_URI_RE.match(v)
            if m and "row_uri" in cfg.seed_sources:
                add(URIRef(m.group(1)), "row_uri")
            elif not m and "label_match" in cfg.seed_sources:
                text = _literal_text(v)
                # Short literals may be comma-separated name lists ("Queen, U2, Sting").
                parts = [text] + ([p.strip() for p in text.split(",")] if len(text) < 600 else [])
                for part in parts:
                    if len(part) < 3 or part.lower() in ("true", "false") or part.replace(".", "").isdigit():
                        continue
                    ref = index.by_label.get(part.lower())
                    if ref is not None:
                        add(ref, "label_match", via=part)

    if "cq_binding" in cfg.seed_sources:
        for var, value in bound_entities or []:
            add(index.expand_curie(value), "cq_binding", via=var)

    # Bindings are the CQ's own subject, so keep them even when the cap is hit by row seeds.
    bindings = [s for s in seeds if s["source"] == "cq_binding"]
    others = [s for s in seeds if s["source"] != "cq_binding"]
    return (bindings + others)[: max(cfg.max_seeds, len(bindings))]


def _pred_allowed(p: str, cfg: ExpansionConfig) -> bool:
    name = _pred_local(p)
    if cfg.include_predicates and name not in cfg.include_predicates:
        return False
    return name not in cfg.exclude_predicates


def expand_from_seeds(
    index: KGIndex,
    seeds: List[Dict[str, str]],
    *,
    cq_terms: Set[str],
    direct_text: str = "",
    cfg: Optional[ExpansionConfig] = None,
) -> Dict[str, Any]:
    """BFS from seeds; each returned fact records the seed and hop that reached it."""
    cfg = cfg or ExpansionConfig()
    kg = index.kg
    empty = {"facts": [], "stats": {"candidates": 0, "nodes_visited": 0, "dropped_restates_direct": 0, "kept": 0}}
    if cfg.max_hops <= 0 or not seeds:
        return empty

    direct_tokens = tokens(direct_text)
    seed_uris = {s["uri"] for s in seeds}
    visited: Set[Any] = {URIRef(s["uri"]) for s in seeds}
    frontier: List[Tuple[Any, str]] = [(URIRef(s["uri"]), s["uri"]) for s in seeds]
    candidates: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for hop in range(1, cfg.max_hops + 1):
        next_frontier: List[Tuple[Any, str]] = []
        for node, seed in frontier:
            edges = [(node, p, o, "out") for p, o in kg.predicate_objects(node)]
            edges += [(s, p, node, "in") for s, p in kg.subject_predicates(node)]
            neighbours: List[Tuple[int, Any]] = []
            for s, p, o, direction in edges:
                if not _pred_allowed(str(p), cfg):
                    continue
                key = (str(s), str(p), str(o))
                if key in candidates:
                    continue
                fact = {
                    "subject": index.label(s, cfg.max_literal_chars),
                    "predicate": local_name(str(p)).lower(),
                    "object": index.label(o, cfg.max_literal_chars),
                    "subject_uri": str(s),
                    "object_uri": str(o) if isinstance(o, URIRef) else None,
                    "seed": seed,
                    "hop": hop,
                    "direction": direction,
                    # URI-to-URI links through unnamed nodes are plumbing; literal facts about them are payload.
                    "_unnamed_end": not isinstance(o, Literal) and not (index.is_named(s) and index.is_named(o)),
                }
                ft = tokens(f"{fact['subject']} {fact['predicate']} {fact['object']}")
                fact["relevance"] = len(ft & cq_terms)
                novel = ft - direct_tokens
                fact["_restates_direct"] = bool(ft) and len(novel) <= max(1, len(ft) // 5)
                candidates[key] = fact
                other = o if direction == "out" else s
                if isinstance(other, (URIRef, BNode)) and other not in visited:
                    neighbours.append((fact["relevance"], other))
            # Move only to the most CQ-relevant neighbours to keep the walk local.
            neighbours.sort(key=lambda x: x[0], reverse=True)
            for _, nb in neighbours[: cfg.max_neighbors_per_node]:
                if len(visited) >= cfg.max_nodes:
                    break
                visited.add(nb)
                next_frontier.append((nb, seed))
        frontier = next_frontier
        if not frontier:
            break

    facts = list(candidates.values())
    dropped = sum(1 for f in facts if f["_restates_direct"])
    facts = [f for f in facts if not f["_restates_direct"]]
    facts = [f for f in facts if f["hop"] == 1 or f["relevance"] >= cfg.min_relevance_hop2]
    # CQ-term overlap dominates; nearer hops and facts about a seed itself break ties.
    for f in facts:
        f["score"] = round(2.0 * f["relevance"] + (1.0 / f["hop"])
                           + (0.25 if f["subject_uri"] in seed_uris else 0.0)
                           - (0.75 if f["_unnamed_end"] else 0.0), 3)
        f.pop("_restates_direct", None)
        f.pop("_unnamed_end", None)
    facts.sort(key=lambda f: (f["score"], -len(f["object"])), reverse=True)

    kept: List[Dict[str, Any]] = []
    per_pred: Dict[str, int] = {}
    for f in facts:
        if per_pred.get(f["predicate"], 0) >= cfg.max_per_predicate:
            continue
        per_pred[f["predicate"]] = per_pred.get(f["predicate"], 0) + 1
        kept.append(f)
        if len(kept) >= cfg.top_k:
            break
    return {
        "facts": kept,
        "stats": {
            "candidates": len(candidates),
            "nodes_visited": len(visited),
            "dropped_restates_direct": dropped,
            "kept": len(kept),
        },
    }
