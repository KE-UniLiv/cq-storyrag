# Enriched pipeline: CQ backbone + per-beat graph expansion

The CQ plan decides **what** each beat covers and in what order. Graph expansion only adds a few
nearby KG facts per CQ as supporting texture. The prompt keeps them in a separate, lower-priority block.

## Flow

```
planner (CQ plan, same as KG/Hybrid)
  └─ for each CQ item
       retriever_local_rdflib   → direct SPARQL rows            (PRIMARY evidence)
       graph_expander           → seeds → bounded BFS → ranked facts
       evidence_pack_builder    → evidence_pack {direct, seeds, expanded, trace}
generator_enriched (per beat)
       questions + PRIMARY + SUPPORTING (round-robin across the beat's CQs,
       no fact reused across beats) + last 2 sentences of the previous beat
  → story_Enriched.md + answers_Enriched.jsonl + trace_Enriched.md
```

## Key modules

| File | Role |
|---|---|
| `retriever/graph_expander.py` | `ExpansionConfig`, `KGIndex`, `extract_seeds`, `expand_from_seeds` |
| `retriever/evidence_pack_builder.py` | Builds one `evidence_pack` per CQ and keeps `expanded_rows` for `eval/evaluate_rag.py` |
| `generator/generator_enriched.py` | Beat prompt (questions / PRIMARY / SUPPORTING / previous beat); `llm_provider=none` dry run |
| `generator/trace_report.py` | Renders `trace_Enriched.md`; also runs on an existing run: `python -m generator.trace_report <run_dir>` |
| `pipeline_enriched.py` | Orchestrator + CLI; registered as pattern `Enriched` in `run_narrative_grid.py` |

## Seeds

Each seed records where it came from:

- `row_uri`: URIs returned by the CQ's SPARQL rows
- `label_match`: literal row values (including comma-separated lists) that exactly match a node's `schema:name`/`rdfs:label`
- `cq_binding`: the entity bound into the CQ template, e.g. `[MusicGroup]` → `ex:Queen`

Most CQ queries return only literals, so `row_uri` alone seeded just 1 of 12 CQs. The other two sources raise that to 12 of 12.

## Ranking

`score = 2·relevance + 1/hop + 0.25 (fact is about a seed) − 0.75 (URI→URI link through an unnamed node)`

- `relevance` counts the tokens a fact shares with the CQ text and beat title, after removing the
  seed and bound-entity names. Without that step, every fact next to "Live Aid 1985" would look relevant.
- Facts that mostly repeat the direct evidence are dropped.
- Hop-2 facts need `relevance ≥ min_relevance_hop2`.
- `max_per_predicate` stops one relation from filling the whole pack.

## Config knobs (CLI flags on `pipeline_enriched.py`)

| Flag | Default | Meaning |
|---|---|---|
| `--max_hops` | 2 | Hop depth. `0` gives the **CQ-only** ablation with the same prompt and outputs |
| `--top_k` | 6 | Facts kept per CQ |
| `--max_nodes` | 50 | Node cap per CQ expansion |
| `--max_neighbors_per_node` | 15 | Fan-out cap when stepping to the next hop (most relevant neighbours first) |
| `--max_support_facts` | 6 | Supporting facts per beat prompt |
| `--include_predicates` | none | Whitelist of predicate local names, e.g. `performer location songPerformed` |
| `--exclude_predicates` | — | Extra excludes on top of `type, sameAs, label, name, image, url, identifier, …` |
| `--seed_sources` | all three | Any of `row_uri label_match cq_binding` |
| `--llm_provider none` | — | Dry run: builds packs, prompts and the trace without calling an LLM |

`max_seeds`, `max_per_predicate`, `min_relevance_hop2` and `max_literal_chars` live in `ExpansionConfig`.

## Outputs (per run dir)

- `retriever/evidence_packs_Enriched.json`: one pack per CQ (`cq_id, cq_text, persona, direct_evidence, seed_entities, expanded_evidence, expansion_trace, expansion_stats`). Each trace fact records `seed`, `hop`, `direction`, `relevance` and `score`.
- `retriever/plan_with_evidence_Enriched.json`: retriever output plus `evidence_pack`, `expanded_rows` and `expansion_trace` per item. The evaluator reads this file.
- `generator/answers_Enriched.jsonl`: per beat: questions, direct evidence by CQ, `supporting_facts_used` (with trace), the full prompt and the text.
- `generator/trace_Enriched.md`: a readable, per-beat audit of the run.
- `params/graph_expansion_config.json`: the resolved knobs, including `variant` (`CQ+graph` or `CQ-only`).

## Demo UI (narrated)

```bash
cd composite_rag_pipeline
../.venv/bin/python -m uvicorn demo_app.server:app --port 8765
```

Open http://localhost:8765 (Chrome or Safari).

- **Compose**: pick persona, length, CQ only or CQ + graph, hops, seed and model (local Ollama models are listed automatically; Gemini appears when `GOOGLE_API_KEY` is set). Beats stream in as they're written and are saved to `runs/ui/<timestamp>-…/`.
- **Evidence** on each beat shows its questions, direct CQ rows, seed entities, and the graph facts it received (which seed and hop reached each one).
- **Saved stories** replays earlier runs instantly, which is the safe option for a live demo.
- **Narration** uses the browser's speech engine, clause by clause, following the prosody plan in `generator/prosody.py`: rise (+2 st) on continuing clauses, fall (−2 st) at statement ends, a deeper fall (−4 st) closing each beat, +4 st on questions, pauses scaled to the boundary, and 92% speed on figures. Toggle **Prosody** off for a flat A/B comparison; **Show contours** colours each clause by its contour; clicking a clause narrates from there.
- **Prosody markup = LLM SSML** asks the model to mark up each beat with the same SSML convention (one extra call per beat). It falls back to the rules if the markup changes any words.
- **Export SSML** downloads `<speak>` markup per beat for a cloud TTS (Google, Azure, Polly) if you want studio-quality voices later.

Voice quality depends on the installed system voices. On macOS, download an "Enhanced" or "Premium" English voice (System Settings → Accessibility → Spoken Content → System voice → Manage Voices) and pick it in the player.

## Demo (CLI)

```bash
./demo_enriched.sh            # dry run, no LLM; writes the trace
./demo_enriched.sh ollama     # CQ+graph and CQ-only side by side with the local Ollama model
```

## Evaluation grid

`CQOnly` is the fair baseline for Enriched. It runs `pipeline_enriched.py --max_hops 0 --variant_name CQOnly`, so it shares the planner, retriever and prompt and only lacks graph expansion. `KG` uses a different generator, so KG vs Enriched also measures prompt differences.

```bash
../.venv/bin/python run_narrative_grid.py --personas Emma --lengths Medium --patterns CQOnly Enriched KG --runs 3 --llm_provider ollama
```

- `--llm_provider` / `--llm_model` default to Gemini; `ollama` defaults to `qwen2.5:14b-instruct-q8_0`; `none` dry-runs Enriched/CQOnly for plumbing checks.
- `--variant_name` on `pipeline_enriched.py` sets the artifact suffix (`answers_<name>.jsonl`, …), which is the pattern name the evaluator reports.
- Re-render a trace for any variant: `python -m generator.trace_report <run_dir> --variant CQOnly`.
