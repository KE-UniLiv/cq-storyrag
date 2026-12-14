"""Stories on disk: <stories_dir>/<story_id>/story.json, plus the pipeline artifacts in <story_id>/pipeline/."""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

STORY_ID = re.compile(r"^s_[a-z0-9]{6,32}$")


def new_story_id() -> str:
    return "s_" + secrets.token_hex(5)


def _atomic_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def summarize(story: Dict[str, Any], featured: bool = False) -> Dict[str, Any]:
    req = story.get("request") or {}
    beats = story.get("beats") or []
    first = (beats[0]["text"] if beats else "").strip()
    return {
        "id": story["id"],
        "status": story.get("status"),
        "title": story.get("title"),
        "persona": req.get("persona"),
        "length": req.get("length"),
        "variant": req.get("variant"),
        "seed": req.get("seed"),
        "model": req.get("model"),
        "beats": len(beats),
        "preview": (first[:180] + "…") if len(first) > 180 else first,
        "created_at": story.get("created_at"),
        "featured": featured,
    }


class StoryStore:
    def __init__(self, root: Path, featured_path: Path):
        self.root = root
        self.featured_path = featured_path
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}  # summaries of finished stories, keyed by id

    def story_dir(self, story_id: str) -> Path:
        if not STORY_ID.match(story_id):
            raise KeyError(story_id)
        return self.root / story_id

    def save(self, story: Dict[str, Any]) -> None:
        _atomic_write(self.story_dir(story["id"]) / "story.json", story)
        with self._lock:
            self._cache.pop(story["id"], None)

    def load(self, story_id: str) -> Optional[Dict[str, Any]]:
        try:
            path = self.story_dir(story_id) / "story.json"
        except KeyError:
            return None
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- listing
    def featured_ids(self) -> List[str]:
        if not self.featured_path.exists():
            return []
        try:
            ids = json.loads(self.featured_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return [i for i in ids if isinstance(i, str) and STORY_ID.match(i)]

    def set_featured(self, ids: List[str]) -> None:
        _atomic_write(self.featured_path, list(dict.fromkeys(ids)))

    def _summary(self, story_id: str, featured: set) -> Optional[Dict[str, Any]]:
        with self._lock:
            hit = self._cache.get(story_id)
        if hit is None:
            story = self.load(story_id)
            if not story or story.get("status") != "done":
                return None
            hit = summarize(story)
            with self._lock:
                self._cache[story_id] = hit
        return {**hit, "featured": story_id in featured}

    def list(self, featured_only: bool = False, limit: int = 30) -> List[Dict[str, Any]]:
        featured = self.featured_ids()
        fset = set(featured)
        if featured_only:
            ids = featured
        else:
            dirs = [d for d in self.root.iterdir() if d.is_dir() and STORY_ID.match(d.name) and (d / "story.json").exists()]
            dirs.sort(key=lambda d: (d / "story.json").stat().st_mtime, reverse=True)
            ids = [d.name for d in dirs]
        out = []
        for sid in ids:
            s = self._summary(sid, fset)
            if s:
                out.append(s)
            if len(out) >= limit:
                break
        return out
