#!/usr/bin/env python3
"""Render a per-beat Markdown trace for an Enriched run: CQ -> direct evidence -> seeds -> expansion -> text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _short(s: str, n: int = 160) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def render_trace(answers: List[Dict[str, Any]], plan_with_evidence: Dict[str, Any], config: Dict[str, Any]) -> str:
    packs = {it.get("id"): it.get("evidence_pack") or {} for it in plan_with_evidence.get("items", [])}
    out = [f"# {config.get('variant', 'Enriched')} run trace", "", "Expansion config: `" + json.dumps(config, sort_keys=True) + "`", ""]

    total_used = sum(len(a.get("supporting_facts_used") or []) for a in answers)
    seeded = sum(1 for p in packs.values() if p.get("seed_entities"))
    out += [f"- Beats: {len(answers)}  |  CQs: {len(packs)}  |  CQs with seeds: {seeded}  |  supporting facts used: {total_used}", ""]

    for a in answers:
        out += [f"## Beat {a['beat_index'] + 1}: {a['beat_title']}", ""]
        for cq_id in a.get("cq_ids") or []:
            p = packs.get(cq_id, {})
            stats = p.get("expansion_stats") or {}
            out += [f"### {cq_id}: {p.get('cq_text', '')}", ""]
            out += ["**Direct evidence**", ""] + [f"- {_short(x)}" for x in p.get("direct_evidence") or ["(none)"]] + [""]
            seeds = p.get("seed_entities") or []
            out += ["**Seeds**: " + (", ".join(f"{s['label']} _({s['source']})_" for s in seeds) or "none"), ""]
            out += [f"**Expansion**: {stats.get('candidates', 0)} candidates, {stats.get('nodes_visited', 0)} nodes visited, "
                    f"{stats.get('dropped_restates_direct', 0)} dropped as restating direct evidence, {stats.get('kept', 0)} kept. "
                    f"CQ terms: `{', '.join(p.get('cq_terms') or [])}`", ""]
            if p.get("expansion_trace"):
                out += ["| hop | seed | fact | score |", "|---|---|---|---|"]
                for f in p["expansion_trace"]:
                    seed_label = next((s["label"] for s in seeds if s["uri"] == f["seed"]), f["seed"])
                    fact = _short(f"{f['subject']} · {f['predicate']} · {f['object']}", 120).replace("|", "/")
                    out.append(f"| {f['hop']} | {seed_label} | {fact} | {f['score']} |")
                out.append("")
        used = a.get("supporting_facts_used") or []
        out += ["**Supporting facts sent to the LLM** (after cross-beat de-duplication)", ""]
        out += [f"- [{f['cq_id']}, hop {f['hop']}] {_short(f['subject'] + ' ' + f['predicate'] + ' ' + f['object'])}" for f in used] or ["- (none)"]
        out += ["", "**Generated text**", "", "> " + a.get("text", "").replace("\n", "\n> "), ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render trace_Enriched.md for an existing Enriched run directory")
    ap.add_argument("run_dir", type=Path, help="e.g. runs/Emma-Medium-.../Enriched/run-01 or a pipeline_enriched run folder")
    ap.add_argument("--variant", default="Enriched", help="Artifact suffix, e.g. CQOnly")
    args = ap.parse_args()
    rd, v = args.run_dir, args.variant
    answers = [json.loads(l) for l in (rd / "generator" / f"answers_{v}.jsonl").read_text().splitlines() if l.strip()]
    pwe = json.loads((rd / "retriever" / f"plan_with_evidence_{v}.json").read_text())
    cfg_path = rd / "params" / "graph_expansion_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    out = rd / "generator" / f"trace_{v}.md"
    out.write_text(render_trace(answers, pwe, cfg), encoding="utf-8")
    print(f"✓ trace → {out}")


if __name__ == "__main__":
    main()
