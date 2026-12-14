#!/usr/bin/env bash
# Usage: ./demo_enriched.sh [none|ollama|gemini] [persona] [length]
set -euo pipefail
cd "$(dirname "$0")"

PROVIDER="${1:-none}"
PERSONA="${2:-Emma}"
LENGTH="${3:-Medium}"
PY="${PYTHON:-../.venv/bin/python}"
case "$PROVIDER" in
  ollama) MODEL="${LLM_MODEL:-qwen2.5:14b-instruct-q8_0}" ;;
  gemini) MODEL="${LLM_MODEL:-gemini-2.5-flash}" ;;
  *)      MODEL="none" ;;
esac
OUT="runs/demo-$(date +%Y%m%d-%H%M%S)"

run_variant() {
  "$PY" pipeline_enriched.py \
    --kg_meta index/KG/cq_metadata.json --hy_meta index/Hybrid/cq_metadata.json \
    --narrative_plans data/narrative_plans.json --rdf data/liveaid_instances_master.ttl \
    --persona "$PERSONA" --length "$LENGTH" --seed 42 \
    --llm_provider "$PROVIDER" --llm_model "$MODEL" \
    --max_hops "$2" --persist_params --run_root "$OUT/$1"
}

run_variant cq_graph 2
if [ "$PROVIDER" != "none" ]; then
  run_variant cq_only 0
fi

echo
echo "Trace:      $OUT/cq_graph/generator/trace_Enriched.md"
echo "Packs:      $OUT/cq_graph/retriever/evidence_packs_Enriched.json"
if [ "$PROVIDER" != "none" ]; then
  echo "Stories:    $OUT/cq_graph/generator/story_Enriched.md  vs  $OUT/cq_only/generator/story_Enriched.md"
fi
