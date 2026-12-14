#!/usr/bin/env python3
"""Prosody plans for narration: text -> clause segments with pitch contour, rate and pauses (+ SSML export)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Semitone offsets per contour, same scale as the SSML convention in graph_rag/generator_graph.py.
CONTOURS = {"rise": 2.0, "level": 0.0, "fall": -2.0, "question": 4.0, "final": -4.0}
PAUSES_MS = {"rise": 180, "level": 150, "fall": 380, "question": 420, "final": 750}

_ABBREV = re.compile(r"(?:\b[A-Z]|\bMr|\bMrs|\bMs|\bDr|\bSt|\bvs|\bNo|\bU\.S|\be\.g|\bi\.e)\.$")
_NUMBERY = re.compile(r"\d|\b(?:million|billion|thousand|hundred|percent)\b", re.I)


def split_sentences(text: str) -> List[str]:
    """Sentence split that keeps initials ('John F. Kennedy') and common abbreviations intact."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"”’)]?\s+(?=[A-Z\"“‘(])", text):
        chunk = text[start:m.end()].strip()
        if _ABBREV.search(text[start:m.start() + 1].strip()):
            continue
        out.append(chunk)
        start = m.end()
    if start < len(text):
        out.append(text[start:].strip())
    return [s for s in out if s]


def _clauses(sentence: str, min_words: int = 4) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[,;:—])\s+|\s+(?=—)", sentence) if p.strip()]
    merged: List[str] = []
    for p in parts:
        # Tiny fragments (list items, short asides) sound choppy as separate utterances.
        if merged and (len(merged[-1].split()) < min_words or len(p.split()) < min_words // 2):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _segment(text: str, contour: str, rate: float = 1.0) -> Dict[str, Any]:
    if _NUMBERY.search(text):
        rate = min(rate, 0.92)  # slow down slightly on figures and dates
    return {"text": text, "contour": contour, "pitch_st": CONTOURS[contour],
            "rate": round(rate, 2), "pause_ms": PAUSES_MS[contour]}


def rule_prosody(text: str) -> List[Dict[str, Any]]:
    """Continuation rise on non-final clauses, fall at sentence end, deeper fall on the paragraph's last sentence."""
    sents = split_sentences(text)
    segs: List[Dict[str, Any]] = []
    for si, sent in enumerate(sents):
        clauses = _clauses(sent)
        for ci, cl in enumerate(clauses):
            last_clause = ci == len(clauses) - 1
            if not last_clause:
                contour = "rise"
            elif sent.rstrip("\"”’)").endswith("?"):
                contour = "question"
            elif si == len(sents) - 1:
                contour = "final"
            else:
                contour = "fall"
            segs.append(_segment(cl, contour, rate=0.95 if si == 0 and ci == 0 else 1.0))
    return segs


def segments_to_ssml(segments: List[Dict[str, Any]]) -> str:
    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    body = "".join(
        f'<prosody pitch="{seg["pitch_st"]:+.0f}st" rate="{int(seg["rate"] * 100)}%">{esc(seg["text"])}</prosody>'
        f'<break time="{seg["pause_ms"]}ms"/>'
        for seg in segments
    )
    return f"<speak>{body}</speak>"


LLM_PROSODY_PROMPT = """Mark up the passage below for expressive narration.
Return SSML only inside <speak>; keep wording unchanged; mark intonation by wrapping each clause in <prosody> with pitch="+2st" (rise), "-2st" (fall), "0st" (neutral), "+4st" (question), "-4st" (final); insert pauses with <break time="200ms"/>.
Use a rise for clauses that continue a thought, a fall where a statement completes, and "-4st" only on the passage's last clause. Use longer breaks (400-700ms) before a key figure or a shift in topic.

PASSAGE:
{text}
"""

_PROSODY_RX = re.compile(r'<prosody\b([^>]*)>(.*?)</prosody>\s*(?:<break\s+time="(\d+)ms"\s*/>)?', re.S | re.I)


def _norm_words(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"<[^>]+>", " ", s or "").lower())


def parse_ssml(ssml: str) -> List[Dict[str, Any]]:
    segs = []
    for attrs, inner, brk in _PROSODY_RX.findall(ssml or ""):
        m = re.search(r'pitch="([+-]?\d+(?:\.\d+)?)st"', attrs)
        st = float(m.group(1)) if m else 0.0
        contour = min(CONTOURS, key=lambda c: abs(CONTOURS[c] - st))
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", inner)).strip()
        if text:
            seg = _segment(text, contour)
            seg["pitch_st"] = st
            if brk:
                seg["pause_ms"] = int(brk)
            segs.append(seg)
    return segs


def llm_prosody(text: str, provider: str, model: str, llm_generate) -> Tuple[List[Dict[str, Any]], str]:
    """Ask the LLM for SSML; fall back to rules if the markup drops or changes words."""
    try:
        ssml = llm_generate(provider, model, LLM_PROSODY_PROMPT.format(text=text))
        segs = parse_ssml(ssml)
        if segs and _norm_words(" ".join(s["text"] for s in segs)) == _norm_words(text):
            return segs, "llm"
    except Exception:
        pass
    return rule_prosody(text), "rules (llm fallback)"


def build_prosody(text: str, mode: str = "rules", provider: Optional[str] = None,
                  model: Optional[str] = None, llm_generate=None) -> Dict[str, Any]:
    if mode == "llm" and provider and provider != "none" and llm_generate:
        segs, source = llm_prosody(text, provider, model or "", llm_generate)
    else:
        segs, source = rule_prosody(text), "rules"
    return {"source": source, "segments": segs, "ssml": segments_to_ssml(segs)}
