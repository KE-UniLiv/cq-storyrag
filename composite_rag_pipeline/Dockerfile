# CQ StoryRAG web app + API.
# Build from composite_rag_pipeline/:   docker build -t cq-storyrag .
# Run:   docker run -p 8765:8765 -e GOOGLE_API_KEY=... -v storyrag-data:/data cq-storyrag
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STORYRAG_STORIES_DIR=/data/stories

WORKDIR /app
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# .dockerignore keeps this to the app, the pipeline code and the KG/plan data it reads.
COPY . .

# COPY keeps the host's file modes, and a checkout with owner-only (600/700) permissions would be
# unreadable to the non-root user below; make the code world-readable (still root-owned, not writable).
# Stories and the pipeline's prompt log (outputs/prompts_log.jsonl) both live on the /data volume.
RUN chmod -R a+rX,go-w /app \
 && useradd --create-home --uid 10001 storyrag \
 && mkdir -p /data/stories /data/prompt-logs \
 && ln -s /data/prompt-logs /app/outputs \
 && chown -R storyrag:storyrag /data
USER storyrag
VOLUME ["/data"]

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/v1/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "storyrag_app", "serve", "--host", "0.0.0.0", "--port", "8765"]
