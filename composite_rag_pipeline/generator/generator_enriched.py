#!/usr/bin/env python3
"""Beat-level generation from CQ evidence packs: PRIMARY (CQ rows) anchors, SUPPORTING (graph) enriches."""
from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from generator.generator_dual import (
    _append_jsonl,
    _clean_story_text_remove_sections_and_citations,
    _ensure_sentence_citations_cqid,
    _score_row_for_fact_density,
    _split_sentences,
    _strip_meta_leadins,
    load_persona_pack,
    llm_generate,
    log_prompt,
    make_prompt_record,
)
from retriever.evidence_pack_builder import fact_to_line, fill_placeholders, row_to_line

try:
    from generator.generator_dual import soften_readability
except ImportError:
    def soften_readability(text: str, **kwargs) -> str:  # type: ignore[misc]
        return text


def build_enriched_prompt(
    persona_description: str,
    beat_idx: int,
    beat_title: str,
    questions: List[str],
    direct_lines: List[str],
    expanded_lines: List[str],
    previous_text: str = "",
) -> Tuple[str, List[str]]:
    instruction = [
        "You are writing a factual, engaging story section. Do NOT roleplay as the audience.",
        f"Section context — Beat {beat_idx + 1}: {beat_title}",
        "",
        "Audience (write for them; do NOT roleplay):",
        f"- Description: {persona_description}",
        "- Tone/style: clear, precise, evidence-driven",
        "- Dos: lead with outcomes; use named entities, dates, and numbers; keep sentences tight",
        "- Don'ts: no first person, no speculation, no meta lead-ins; start directly.",
        "",
        "Use ONLY the CONTEXT below. Do not add any fact not present in CONTEXT.",
        "The section must answer the QUESTIONS using PRIMARY facts; each PRIMARY item should appear as a clause.",
        "SUPPORTING facts may add contextual texture — use one only where it relates to a PRIMARY claim; skip the rest.",
        "",
        "Rules:",
        "- One paragraph; third person; no bullets or headings.",
        "- Open with this section's main subject; do not repeat the previous section's opening or facts.",
        "- Realize every PRIMARY fact as an explicit clause using exact predicate wording.",
        "- Do not invent facts not present in CONTEXT.",
        "- If a PRIMARY detail is missing, acknowledge the gap briefly rather than inventing it.",
    ]
    blocks = [
        "\n".join(instruction),
        "QUESTIONS THIS SECTION ANSWERS:\n" + ("\n".join(f"- {q}" for q in questions) or "(none)"),
        "PRIMARY CONTEXT (CQ direct evidence — answer this beat):\n" + ("\n".join(direct_lines) or "(none)"),
        "SUPPORTING CONTEXT (graph expansion — use to enrich, not replace):\n" + ("\n".join(expanded_lines) or "(none)"),
    ]
    if previous_text:
        blocks.append("PREVIOUS SECTION ENDED WITH (for continuity only, do not repeat):\n" + previous_text)
    blocks.append("Now write the story section in third person as one cohesive paragraph.")
    return "\n\n".join(textwrap.dedent(b).strip() for b in blocks), direct_lines + expanded_lines


def _pick_support_facts(packs: List[Dict[str, Any]], limit: int, used: set) -> List[Dict[str, Any]]:
    """Round-robin across the beat's CQs so one CQ can't take every slot; skip facts used in earlier beats."""
    queues = [[{**f, "cq_id": p["cq_id"]} for f in p.get("expansion_trace") or []] for p in packs]
    picked: List[Dict[str, Any]] = []
    seen_here: set = set()
    while len(picked) < limit and any(queues):
        for q in queues:
            while q:
                f = q.pop(0)
                line = fact_to_line(f)
                if line in used or line in seen_here:
                    continue
                picked.append(f)
                seen_here.add(line)
                break
            if len(picked) >= limit:
                break
    return picked


def _tidy_punctuation(text: str) -> str:
    # soften_readability can split a sentence and leave ". ," or ". ." behind.
    text = re.sub(r"\.\s*,\s*([\"”])", r",\1", text)
    text = re.sub(r"\.\s*,\s*", ", ", text)
    text = re.sub(r"\.\s*\.(?!\.)", ".", text)
    text = re.sub(r"\.\s*,?\s*([\"”])", r".\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _last_sentences(text: str, n: int = 2) -> str:
    sents = _split_sentences(text or "")
    return " ".join(sents[-n:]) if sents else ""


def generate(
    *,
    mode: str = "Enriched",
    plan: Dict[str, Any],
    plan_with_evidence: Dict[str, Any],
    params: Dict[str, Any],
    llm_provider: str,
    llm_model: str,
    ollama_num_ctx: Optional[int] = None,
    max_facts_per_beat: int = 8,
    max_expanded_facts: int = 6,
    context_budget_chars: int = 50000,
    enforce_citation_each_sentence: bool = False,
    citation_style: str = "cqid",
    claims_out: Optional[str] = None,
    story_clean_out: Optional[str] = None,
    run_id: Optional[str] = None,
    carry_previous_beat: bool = True,
    on_beat: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Returns (story_markdown, answers_stream); llm_provider='none' builds prompts without calling an LLM."""
    persona = plan.get("persona") or "Narrator"
    beats = plan.get("beats") or []
    items = plan_with_evidence.get("items") or []

    try:
        persona_desc = load_persona_pack(persona, path="config/personas.yaml")["description"]
    except Exception:
        persona_desc = "General reader; prefers clarity over flourish."

    by_beat: Dict[int, List[Dict[str, Any]]] = {}
    for it in items:
        by_beat.setdefault(int((it.get("beat") or {}).get("index", 0)), []).append(it)

    answers_stream: List[Dict[str, Any]] = []
    story_lines: List[str] = []
    claims_path = Path(claims_out) if claims_out else None
    used_support: set = set()
    previous_text = ""

    for b in beats:
        beat_idx = int(b.get("index", 0))
        beat_title = b.get("title") or "Untitled"
        beat_items = by_beat.get(beat_idx, [])
        packs = [it.get("evidence_pack") or {"cq_id": it.get("id") or "CQ-UNK"} for it in beat_items]
        questions = [p.get("cq_text") or fill_placeholders(it.get("question") or "", params)
                     for p, it in zip(packs, beat_items)]

        direct_rows: List[Dict[str, Any]] = []
        for it in beat_items:
            for r in it.get("rows") or []:
                direct_rows.append({**r, "__cq_id": it.get("id") or "CQ-UNK"})
        direct_rows.sort(key=_score_row_for_fact_density, reverse=True)
        direct_lines: List[str] = []
        for row in direct_rows[:max_facts_per_beat]:
            line = row_to_line(row)
            if line and line not in direct_lines:
                direct_lines.append(line)

        support = _pick_support_facts(packs, max_expanded_facts, used_support)
        expanded_lines = [fact_to_line(f) for f in support]
        used_support.update(expanded_lines)

        prompt, context_lines = build_enriched_prompt(
            persona_description=persona_desc,
            beat_idx=beat_idx,
            beat_title=beat_title,
            questions=questions,
            direct_lines=direct_lines,
            expanded_lines=expanded_lines,
            previous_text=_last_sentences(previous_text) if carry_previous_beat else "",
        )
        print(f"[{mode}] Beat {beat_idx + 1} ({beat_title}): {len(direct_lines)} direct, {len(expanded_lines)} supporting facts")

        log_prompt(
            make_prompt_record(
                prompt_text=prompt,
                meta={"persona": persona, "beat_index": beat_idx, "beat_title": beat_title, "citation_style": citation_style},
                model=llm_model, temperature=0.5, top_p=1.0, run_id=run_id,
            ),
            "outputs/prompts_log.jsonl",
        )

        if (llm_provider or "").lower() == "none":
            text = f"[dry run: no LLM] {len(direct_lines)} primary and {len(expanded_lines)} supporting facts prepared."
        else:
            text = llm_generate(llm_provider, llm_model, prompt, ollama_num_ctx=ollama_num_ctx)
            if enforce_citation_each_sentence and citation_style == "cqid":
                text = _ensure_sentence_citations_cqid(text, packs[0]["cq_id"] if packs else None)
            text = _tidy_punctuation(soften_readability(_strip_meta_leadins(text), target_words_per_sent=20))
        previous_text = text if (llm_provider or "").lower() != "none" else ""

        story_lines.append(f"## {beat_title}\n\n{text}\n")
        answers_stream.append({
            "mode": mode,
            "beat_index": beat_idx,
            "beat_title": beat_title,
            "cq_ids": [p["cq_id"] for p in packs],
            "questions": questions,
            "direct_evidence_by_cq": {
                it.get("id") or "CQ-UNK": [ln for ln in (row_to_line(r) for r in it.get("rows") or []) if ln]
                for it in beat_items
            },
            "expanded_evidence": expanded_lines,
            "supporting_facts_used": support,
            "seed_entities_by_cq": {p["cq_id"]: p.get("seed_entities", []) for p in packs},
            "expansion_traces": [{"cq_id": it.get("id"), **(it.get("expansion_trace") or {})} for it in beat_items],
            "context_lines": context_lines,
            "prompt": prompt,
            "text": text,
        })
        if on_beat:
            on_beat(answers_stream[-1])

        if claims_path:
            for sent in _split_sentences(text):
                _append_jsonl(claims_path, {
                    "mode": mode, "beat_index": beat_idx, "beat_title": beat_title,
                    "sentence": sent, "direct_cq_ids": [p["cq_id"] for p in packs],
                })

    story_md = "\n".join(story_lines)
    if story_clean_out:
        Path(story_clean_out).parent.mkdir(parents=True, exist_ok=True)
        Path(story_clean_out).write_text(_clean_story_text_remove_sections_and_citations(story_md), encoding="utf-8")
    return story_md, answers_stream
