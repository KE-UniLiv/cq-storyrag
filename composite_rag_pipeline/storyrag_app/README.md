# CQ StoryRAG app

The Enriched pipeline (CQ plan, SPARQL evidence, bounded graph expansion, persona-conditioned writing,
prosody plans) as a service: a web UI where visitors pick who the story is for and how long it is,
watch the beats arrive and hear them narrated, plus a REST API that does the same.

Every story the app writes is also a complete research run. Its planner, retriever, evidence-pack,
generator and trace files sit in `<stories_dir>/<story_id>/pipeline/`, in the same layout as
`pipeline_enriched.py` writes, so the evaluator can read them.

## Modules

| File | Role |
|---|---|
| `settings.py` | All configuration, read from environment variables (table below) |
| `engine.py` | `StoryEngine`: validates a `StoryRequest`, loads the KG once, runs `run_enriched` and reports progress through callbacks |
| `jobs.py` | `JobManager`: bounded queue, worker threads, per-story event log (for live updates), cancellation |
| `store.py` | Stories as `story.json` on disk, plus the featured list |
| `api.py` | FastAPI app: `/api/v1` and the web UI |
| `cli.py` | `serve`, `featured generate/list/add/remove`, `import-run` |
| `static/` | The web UI (plain HTML/CSS/JS, self-hosted fonts, no build step) |

## Run it locally

```bash
cd composite_rag_pipeline
pip install -r requirements-app.txt        # or use the repo's full .venv
export GOOGLE_API_KEY=...                   # Gemini is the default model
python -m storyrag_app serve --port 8765
```

Open http://localhost:8765. Interactive API docs are at http://localhost:8765/api/docs.

With a local Ollama instead of Gemini:

```bash
STORYRAG_LLM_PROVIDER=ollama STORYRAG_LLM_MODEL=qwen2.5:14b-instruct \
STORYRAG_DISCOVER_OLLAMA=1 STORYRAG_ENABLE_DRY_RUN=1 python -m storyrag_app serve
```

Without any model, `STORYRAG_LLM_PROVIDER=none` runs the whole pipeline but writes placeholder text.
That's useful for checking the plumbing.

## Deploy on a lab server

```bash
cd composite_rag_pipeline
cp .env.example .env            # set GOOGLE_API_KEY; adjust limits if you like
docker compose -f compose.app.yaml up -d --build
docker compose -f compose.app.yaml exec storyrag python -m storyrag_app featured generate
```

The last line writes four stories (Emma and Luca, Short and Medium) and features them. They open
instantly in the "Ready to play" list, which is the safe choice for a live demo. They also mean
visitors can see the app working even if the Gemini quota runs out.

The image holds only the app, the pipeline code and the KG and plan files (`.dockerignore` is an
allow-list). Stories and the pipeline's prompt log live on the `storyrag-data` volume at `/data`.
Back that volume up to keep them.

### Behind the lab's reverse proxy

The compose file binds to `127.0.0.1:8765`. For nginx, serving the app at `https://<host>/storyrag/`:

```nginx
location /storyrag/ {
    proxy_pass http://127.0.0.1:8765/;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_buffering off;          # live story updates are Server-Sent Events
    proxy_read_timeout 1h;
}
```

and in `.env`:

```bash
STORYRAG_ROOT_PATH=/storyrag
STORYRAG_TRUST_PROXY=1
```

Served at the root of its own (sub)domain, leave `STORYRAG_ROOT_PATH` unset.

With `STORYRAG_TRUST_PROXY=1` the app takes the visitor's address from the **last** `X-Forwarded-For`
entry, the one your proxy added; earlier entries come from the visitor and are ignored. That assumes
exactly one proxy in front of the app, as above.

### Without Docker

Any Python 3.10+ works. Run `python -m storyrag_app serve` from `composite_rag_pipeline/`, for example
from a systemd unit with `WorkingDirectory=` set to that folder and `EnvironmentFile=` pointing at the `.env`.

Run **one** server process. The queue, live updates and rate limits live in that process. For more
stories at once, raise `STORYRAG_WORKERS` rather than starting more processes.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | none | Needed for Gemini |
| `STORYRAG_LLM_PROVIDER` | `gemini` | `gemini`, `ollama` or `none` (dry run) |
| `STORYRAG_LLM_MODEL` | `gemini-2.5-flash` | Default model for that provider |
| `STORYRAG_EXTRA_MODELS` | none | More models visitors may pick, e.g. `gemini:gemini-2.5-pro,ollama:qwen2.5:14b-instruct` |
| `STORYRAG_DISCOVER_OLLAMA` | `0` | List every model on the local Ollama server |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama address for discovery |
| `STORYRAG_ENABLE_DRY_RUN` | `0` (`1` when provider is `none`) | Offer the no-LLM option |
| `STORYRAG_ALLOW_LLM_PROSODY` | `0` | Allow model-written intonation markup (one extra call per beat) |
| `GEMINI_TIMEOUT_S` / `GEMINI_MAX_ATTEMPTS` | `90` / `3` | Per-call timeout; retries on 429/503 with backoff |
| `STORYRAG_WORKERS` | `1` | Stories written at the same time |
| `STORYRAG_MAX_QUEUE` | `20` | Waiting stories before new requests get 503 |
| `STORYRAG_RATE_LIMIT_PER_HOUR` | `12` | New stories per visitor address per hour; `0` turns it off |
| `STORYRAG_LIST_RECENT` | `1` | Show everyone's recent stories in the gallery |
| `STORYRAG_TRUST_PROXY` | `0` | Take the visitor address from the last `X-Forwarded-For` entry (one proxy in front) |
| `STORYRAG_ROOT_PATH` | none | Sub-path the proxy serves the app under, e.g. `/storyrag` |
| `STORYRAG_STORIES_DIR` | `runs/app` (`/data/stories` in Docker) | Where stories are saved |
| `STORYRAG_FEATURED_FILE` | `<stories_dir>/featured.json` | The featured list |
| `STORYRAG_KG_FILES` | `data/liveaid_instances_master.ttl` | Comma-separated RDF files |
| `PROMPT_LOG_MAX_MB` | `50` | Size at which `outputs/prompts_log.jsonl` is rotated to `.1` (one old file kept) |

## API

Base path `/api/v1`. The full schema is at `/api/docs`.

| Method and path | What it does |
|---|---|
| `GET /health` | Status, whether the model is configured, queue size |
| `GET /options` | Personas, lengths (with beats per persona), variants, models, defaults, limits |
| `POST /stories` | Start a story. Returns `202` with its `id`, queue position and a stop `token` |
| `GET /stories?featured=true&limit=24` | Finished stories, newest first (or the featured list) |
| `GET /stories/{id}` | The story so far: status, plan, beats with evidence and prosody |
| `GET /stories/{id}/events` | Live updates as Server-Sent Events |
| `DELETE /stories/{id}` | Stop a queued or running story (header `X-Story-Token`: the token from `POST`); beats written so far are kept |
| `GET /stories/{id}/markdown`, `/ssml` | Exports |
| `POST /prosody` | `{"text": ...}` to a prosody plan (clauses, contours, pauses, SSML) |

```bash
# start a story (omit seed for a random plan; the chosen seed comes back in "request")
curl -s -X POST localhost:8765/api/v1/stories -H 'Content-Type: application/json' \
  -d '{"persona": "Luca", "length": "Short", "variant": "cq_graph", "max_hops": 2, "seed": 42}'

# follow it live
curl -N localhost:8765/api/v1/stories/s_0123456789/events

# stop it (only with the token the POST returned)
curl -X DELETE -H 'X-Story-Token: <token>' localhost:8765/api/v1/stories/s_0123456789
```

Request fields: `persona` (`Emma`, `Luca`), `length` (`Short`, `Medium`, `Long`), `variant`
(`cq_graph` = CQ + graph facts, `cq_only` = the CQ-only ablation), `max_hops` (1 or 2), `seed`,
`model` (`provider:model` from `/options`) and `prosody` (`rules`, or `llm` if allowed).

The event stream starts with a `snapshot` (the whole story so far), so a client that connects late
or reconnects needs nothing else. After that come `queued` (`position`), `started`, `status`
(`stage`: `plan`, `retrieve`, `write`, `narrate`; `message`), `plan` (beat titles and CQ ids),
one `beat` per beat, and finally `done`, `error` or `cancelled`.

Errors: `400` for an invalid request, `403` for a stop without the story's token, `429` (with
`Retry-After`) for the rate limit, and `503` when the queue is full or the model isn't configured. A
request refused because the queue is full doesn't count towards the rate limit.

## Featured stories

```bash
python -m storyrag_app featured generate --personas Emma Luca --lengths Short Medium
python -m storyrag_app featured list
python -m storyrag_app featured add s_0123456789
python -m storyrag_app featured remove s_0123456789
# bring in a run written by the old demo or the grid runner
python -m storyrag_app import-run runs/ui/20261211-042721-emma-short-enriched --featured \
  --model ollama:qwen2.5:14b-instruct --seed 42
```

## Tests

```bash
pip install pytest httpx
python -m pytest tests -q
```

The tests use the dry-run provider and a stand-in model, so they need no API key or network. They
cover the story lifecycle for both variants, seeded reproducibility, validation, the rate limit, the
queue and cancellation, parallel workers, the event stream, persistence, featured stories and serving
under a sub-path.

## Listening controls

- **Play/pause** (or Space) stops on the current clause and carries on from it.
- **Previous/next beat** (or the left and right arrow keys) skip whole beats. Previous goes back to the start of the
  current beat first, like a music player.
- Each browser remembers where you stopped in every story, so reopening or reloading it offers
  "Resume at 4. Performance Detail". This lives in the browser's local storage, not on the server.
- **Fresh set of questions** (in the story bar, and at the end of a story) writes a new story for the same
  reader, length and settings with a new random plan seed, so the plan picks different competency
  questions. If the current story is still being written, it is stopped first.
- **Hear it again** restarts the narration from the first beat. **Change reader or length** goes back
  to the composer with this story's choices already selected.

## Narration

The browser speaks each clause with the pitch, speed and pause from `generator/prosody.py`. Voice
quality therefore depends on the visitor's device. On macOS, the Premium and Enhanced voices
(System Settings, Accessibility, Spoken Content) sound much better than the defaults. The SSML
export carries the same plan, for a cloud text-to-speech service.
