// CQ StoryRAG web UI. Talks to /api/v1 (see /api/docs). No build step, no framework.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = (path) => new URL(`api/v1/${path}`, document.baseURI).toString();
const MARKS = { rise: "↗", level: "→", fall: "↘", question: "↗?", final: "⤓" };
const LIVE = new Set(["queued", "running"]);

// The server hands a stop token to whoever starts a story; a shared link without it can watch but not stop.
const tokenKey = (id) => `storyrag:token:${id}`;
function saveToken(id, token) { try { if (token) localStorage.setItem(tokenKey(id), token); } catch { /* storage off */ } }
function storyToken(id) { try { return localStorage.getItem(tokenKey(id)) || ""; } catch { return ""; } }
function dropToken(id) { try { localStorage.removeItem(tokenKey(id)); } catch { /* storage off */ } }
const canStop = () => LIVE.has(state.story?.status) && !!storyToken(state.story?.id);

const state = { options: null, story: null, beats: [], es: null };

async function getJSON(url, init) {
  const r = await fetch(url, init);
  let data = null;
  try { data = await r.json(); } catch { /* empty body */ }
  if (!r.ok) {
    const d = data && data.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join("; ") : d || `Request failed (${r.status})`);
  }
  return data;
}

// ------------------------------------------------------------------ wording
const personaOf = (name) => state.options?.personas.find((p) => p.name === name);
const personaPhrase = (p) => (p.title ? `${p.name}, ${p.title.replace(/^The /, "the ").toLowerCase()}` : p.name);
const lengthWord = (l) => String(l || "").toLowerCase();
function evidencePhrase(req) {
  if (req.variant === "cq_only") return "question answers only";
  return `answers plus graph facts up to ${req.max_hops} ${req.max_hops === 1 ? "hop" : "hops"} away`;
}
function storyName(s) {
  const persona = s.persona ?? s.request?.persona;
  const length = s.length ?? s.request?.length;
  return `${length} story for ${persona}`;
}
function modelPhrase(story) {
  const id = story.request?.model || "";
  if (id.startsWith("none:")) return "no language model (dry run)";
  return story.model_label || id;
}

// ------------------------------------------------------------------ routing
function storyIdFromPath() {
  const base = new URL(document.baseURI).pathname;
  const rel = location.pathname.startsWith(base) ? location.pathname.slice(base.length) : location.pathname;
  const m = rel.match(/^s\/(s_[a-z0-9]+)/);
  return m ? m[1] : null;
}
function go(path, { replace = false } = {}) {
  const url = new URL(path, document.baseURI);
  history[replace ? "replaceState" : "pushState"]({}, "", url);
  route();
}
function route() {
  const id = storyIdFromPath();
  if (id) openStory(id);
  else showCompose();
}
window.addEventListener("popstate", route);
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-nav]");
  if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  go(a.getAttribute("href"));
});

// ------------------------------------------------------------------ compose
async function init() {
  narrator.init();
  try {
    state.options = await getJSON(api("options"));
  } catch (e) {
    composeMessage(`The server did not answer: ${e.message}`, true);
    return;
  }
  const o = state.options;
  $("#persona").innerHTML = o.personas.map((p) =>
    `<option value="${esc(p.name)}" data-long="${esc(personaPhrase(p))}" data-short="${esc(p.name)}">${esc(personaPhrase(p))}</option>`).join("");
  $("#length").innerHTML = o.lengths.map((l) => `<option value="${esc(l.name)}">${esc(lengthWord(l.name))}</option>`).join("");
  $("#persona").value = o.defaults.persona;
  $("#length").value = o.defaults.length;
  $("#model").innerHTML = o.models.map((m) =>
    `<option value="${esc(m.id)}" ${m.available ? "" : "disabled"}>${esc(m.label)}${m.available ? "" : " (not configured)"}</option>`).join("");
  $("#model").value = o.default_model;
  $("#prosody-field").hidden = !o.prosody_modes.includes("llm");

  $("#persona").addEventListener("change", () => { describePersona(); sizeWords(); });
  $("#length").addEventListener("change", () => { describePersona(); sizeWords(); });
  $$('input[name="variant"]').forEach((r) => r.addEventListener("change", () => {
    $("#hops-field").hidden = variantValue() === "cq_only";
  }));
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); submitStory(); });
  $("#surprise").addEventListener("click", surprise);
  $("#open-how").addEventListener("click", () => $("#how").showModal());
  $("#cancel").addEventListener("click", cancelStory);
  $("#copy-link").addEventListener("click", copyLink);
  $("#fresh").addEventListener("click", freshSet);
  $("#fresh-top").addEventListener("click", freshSet);
  $("#again").addEventListener("click", () => narrator.restart());
  $("#change").addEventListener("click", (e) => {
    // Back to the composer with this story's reader and length already chosen.
    const req = state.story?.request;
    if (req && personaOf(req.persona)) $("#persona").value = req.persona;
    if (req && state.options.lengths.some((l) => l.name === req.length)) $("#length").value = req.length;
    describePersona();
    e.preventDefault();
    go("./");
  });
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", sizeWords);
  document.fonts?.ready.then(sizeWords);
  describePersona();
  sizeWords();
  checkModel();
  route();
}

// Native selects can't shrink to their chosen option, so size each one to its text.
// A select can't wrap either: on narrow screens the persona falls back to just the name.
function sizeWords() {
  const m = $("#measure");
  const room = $(".sentence").getBoundingClientRect().width;
  const persona = $("#persona");
  [...persona.options].forEach((o) => (o.text = o.dataset.long));
  m.textContent = persona.options[persona.selectedIndex]?.text || "";
  if (m.getBoundingClientRect().width + 40 > room) [...persona.options].forEach((o) => (o.text = o.dataset.short));
  $$(".sentence .word").forEach((sel) => {
    m.textContent = sel.options[sel.selectedIndex]?.text || "";
    sel.style.width = `calc(${Math.min(m.getBoundingClientRect().width, room)}px + 0.68em)`;
  });
}

function describePersona() {
  const p = personaOf($("#persona").value);
  if (!p) return;
  const len = state.options.lengths.find((l) => l.name === $("#length").value);
  const beats = len?.beats_by_persona?.[p.name];
  const parts = [p.description];
  if (p.reading_level) parts.push(`Reading level ${p.reading_level.replace(/^~/, "about ")}.`);
  if (beats) parts.push(`${beats} beats.`);
  $("#persona-note").textContent = parts.join(" ");
}

function checkModel() {
  const m = state.options.models.find((x) => x.id === state.options.default_model);
  const anyReady = state.options.models.some((x) => x.available);
  $("#write").disabled = $("#surprise").disabled = !anyReady;
  if (!anyReady) composeMessage("Writing new stories is switched off on this server. The stories below still play.");
  else if (m && !m.available) {
    const next = state.options.models.find((x) => x.available);
    $("#model").value = next.id;
  }
}

function composeMessage(text, isError = false) {
  const el = $("#compose-msg");
  el.textContent = text || "";
  el.classList.toggle("is-error", !!isError);
}

const variantValue = () => $('input[name="variant"]:checked').value;

function requestBody() {
  const seed = $("#seed").value.trim();
  return {
    persona: $("#persona").value,
    length: $("#length").value,
    variant: variantValue(),
    max_hops: Number($("#hops").value),
    seed: seed === "" ? null : Number(seed),
    model: $("#model").value || null,
    prosody: $("#prosody-field").hidden ? "rules" : $("#prosody-mode").value,
  };
}

async function submitStory(overrides = {}) {
  composeMessage("");
  $("#write").disabled = $("#surprise").disabled = true;
  try {
    const story = await getJSON(api("stories"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...requestBody(), ...overrides }),
    });
    saveToken(story.id, story.token);
    narrator.userStopped = false;
    go(`s/${story.id}`);
  } catch (e) {
    composeMessage(e.message, true);
  } finally {
    $("#write").disabled = $("#surprise").disabled = false;
  }
}

function surprise() {
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  $("#persona").value = pick(state.options.personas).name;
  $("#length").value = pick(state.options.lengths).name;
  describePersona();
  sizeWords();
  submitStory({ seed: Math.floor(Math.random() * 100000) });
}

async function showCompose() {
  closeStream();
  narrator.stop();
  $("#story-view").hidden = true;
  $("#player").hidden = true;
  document.body.classList.remove("has-player");
  $("#compose-view").hidden = false;
  document.title = "CQ StoryRAG: stories of Live Aid 1985";
  sizeWords();
  loadShelves();
}

async function loadShelves() {
  const [featured, recent] = await Promise.all([
    getJSON(api("stories?featured=true&limit=12")).catch(() => []),
    getJSON(api("stories?limit=12")).catch(() => []),
  ]);
  const row = (s) => `
    <li><a class="story-row" href="s/${esc(s.id)}" data-nav>
      <span class="row-title">${esc(storyName(s))}</span>
      <span class="row-meta">${s.variant === "cq_only" ? "Question answers only" : "Answers plus graph facts"}, seed ${esc(s.seed ?? "unknown")}</span>
      <span class="row-preview">${esc(s.preview)}</span>
    </a></li>`;
  $("#featured").innerHTML = featured.length
    ? featured.map(row).join("")
    : `<li class="empty-shelf">Nothing here yet. Write a story above, or feature one with <code>python -m storyrag_app featured add</code>.</li>`;
  const seen = new Set(featured.map((s) => s.id));
  const rest = recent.filter((s) => !seen.has(s.id));
  $("#recent").innerHTML = rest.map(row).join("");
  $("#recent-shelf").hidden = !rest.length;
}

// -------------------------------------------------------------------- story
function closeStream() {
  if (state.es) state.es.close();
  state.es = null;
}

function openStory(id) {
  closeStream();
  narrator.stop();
  $("#compose-view").hidden = true;
  $("#story-view").hidden = false;
  $("#player").hidden = false;
  document.body.classList.add("has-player");
  $("#beats").innerHTML = "";
  $("#running-order").innerHTML = "";
  $("#story-end").hidden = true;
  $("#story-msg").textContent = "";
  $("#story-summary").textContent = "Loading…";
  state.story = { id, status: "queued", beats: [] };
  state.beats = [];
  $("#dl-md").href = api(`stories/${id}/markdown`);
  $("#dl-ssml").href = api(`stories/${id}/ssml`);
  window.scrollTo(0, 0);

  const es = new EventSource(api(`stories/${id}/events`));
  state.es = es;
  const on = (name, fn) => es.addEventListener(name, (e) => fn(e.data ? JSON.parse(e.data) : null, e));
  on("snapshot", renderSnapshot);
  on("queued", (d) => showQueue(d));
  on("started", () => { state.story.status = "running"; setProgress("plan", "Starting"); });
  on("status", (d) => setProgress(d.stage, d.message));
  on("plan", (d) => renderPlan(d));
  on("beat", (d) => {
    addBeat(d);
    if ($("#autoplay").checked && !narrator.active && !narrator.userStopped) narrator.playFrom(narrator.nextUnread(), 0);
  });
  on("done", (d) => finish("done", d?.message));
  on("cancelled", (d) => finish("cancelled", d?.message));
  on("error", (d) => {
    if (d) return finish("failed", d.message); // an error event sent by the server
    if (es.readyState === EventSource.CLOSED) finish("failed", "Lost the connection to the server. Reload to try again.");
    // otherwise the browser reconnects by itself and the server sends a fresh snapshot
  });
}

function renderSnapshot(story) {
  state.story = story;
  state.beats = [];
  $("#beats").innerHTML = "";
  $("#running-order").innerHTML = "";
  const req = story.request || {};
  document.title = `${storyName(story)}: CQ StoryRAG`;
  $("#story-summary").textContent = `${req.length} story for ${req.persona}, ${evidencePhrase(req)}` +
    `${req.seed == null ? "" : `, plan seed ${req.seed}`}, written by ${modelPhrase(story)}.`;
  if (story.plan) renderPlan(story.plan);
  (story.beats || []).forEach(addBeat);
  narrator.restore(story.id);
  if (story.status === "queued") showQueue({ position: story.queue_position || 1, running: 1 });
  else if (story.status === "running") setProgress(story.stage || "plan", story.message || "Working");
  else finish(story.status, story.error || story.message, { quiet: story.status === "done" });
  $("#cancel").hidden = !canStop();
  narrator.update();
}

function showQueue(d) {
  state.story.status = "queued";
  const ahead = Math.max(0, (d.position || 1) - 1) + (d.running || 0);
  setProgress("queued", ahead ? `In the queue: ${ahead} ${ahead === 1 ? "story" : "stories"} ahead of yours.` : "Starting");
}

function setProgress(stage, message) {
  $("#progress").hidden = false;
  $("#progress").classList.remove("is-failed");
  $("#cancel").hidden = !canStop();
  const order = ["plan", "retrieve", "write"];
  const idx = order.indexOf(stage === "narrate" ? "write" : stage);
  $$(".steps li").forEach((li, i) => {
    li.classList.toggle("is-active", i === idx);
    li.classList.toggle("is-done", idx > i || stage === "done");
  });
  if (message !== undefined) $("#progress-msg").textContent = message;
  markWriting();
}

function finish(status, message, { quiet = false } = {}) {
  closeStream();
  state.story.status = status;
  dropToken(state.story.id);
  $("#cancel").hidden = true;
  $$(".beat.is-pending").forEach((el) => el.remove());
  $$(".running-order li.is-pending").forEach((li) => {
    li.querySelector(".ro-state").textContent = status === "done" ? "" : "Not written";
  });
  if (quiet) {
    $("#progress").hidden = true;
  } else {
    setProgress("done", status === "done" ? (message || "Finished") : (message || "Stopped"));
    $("#progress").classList.toggle("is-failed", status === "failed");
  }
  renderEnd(status, message);
  narrator.beatArrived();
  narrator.update();
}

function renderEnd(status, message) {
  const titles = { done: "End of the story", cancelled: "Stopped before the end", failed: "This story didn't finish" };
  $("#end-h").textContent = titles[status] || titles.failed;
  const fresh = "Fresh set of questions writes a new story for the same reader and length, with competency questions picked at random.";
  $("#end-note").textContent = status === "done" ? fresh : `${message ? `${message} ` : ""}${fresh}`;
  $("#again").hidden = !state.beats.some(Boolean);
  $("#story-end").hidden = false;
}

// Same reader, length and settings; a new random seed, so the plan picks a different set of questions.
async function freshSet() {
  const req = state.story?.request || {};
  const o = state.options;
  const modelOk = o.models.some((m) => m.id === req.model && m.available);
  const body = {
    persona: req.persona, length: req.length, variant: req.variant || "cq_graph",
    max_hops: req.variant === "cq_only" ? 2 : (req.max_hops || 2),
    seed: null, model: modelOk ? req.model : null,
    prosody: o.prosody_modes.includes(req.prosody) ? req.prosody : "rules",
  };
  const buttons = [$("#fresh"), $("#fresh-top")];
  buttons.forEach((b) => (b.disabled = true));
  $("#story-msg").textContent = "";
  try {
    if (canStop()) {
      // Leaving our own story while it's still being written: stop it rather than let it use up the model quota.
      await fetch(api(`stories/${state.story.id}`), { method: "DELETE", headers: { "X-Story-Token": storyToken(state.story.id) } }).catch(() => {});
    }
    const next = await getJSON(api("stories"), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    saveToken(next.id, next.token);
    narrator.userStopped = false;
    go(`s/${next.id}`);
  } catch (e) {
    $("#story-msg").textContent = e.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

function onKey(e) {
  if ($("#story-view").hidden || e.altKey || e.ctrlKey || e.metaKey || e.repeat) return;
  // Leave keys alone in form fields and on focused controls (Space already presses a focused button).
  if (e.target.closest("input, select, textarea, button, a, summary, dialog, [contenteditable]")) return;
  if (e.key === " ") { e.preventDefault(); narrator.toggle(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); narrator.next(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); narrator.prev(); }
}

async function cancelStory() {
  $("#cancel").disabled = true;
  try { await getJSON(api(`stories/${state.story.id}`), { method: "DELETE", headers: { "X-Story-Token": storyToken(state.story.id) } }); }
  catch (e) { $("#progress-msg").textContent = e.message; }
  finally { $("#cancel").disabled = false; }
}

async function copyLink() {
  const btn = $("#copy-link");
  try {
    await navigator.clipboard.writeText(location.href);
    btn.textContent = "Link copied";
  } catch {
    btn.textContent = "Copy failed";
  }
  setTimeout(() => (btn.textContent = "Copy link"), 2000);
}

function renderPlan(plan) {
  const have = new Set(state.beats.filter(Boolean).map((b) => b.beat_index));
  $("#running-order").innerHTML = plan.beats.map((b) => `
    <li id="ro-${b.beat_index}" class="${have.has(b.beat_index) ? "" : "is-pending"}">
      <a href="#beat-${b.beat_index}"><span class="ro-title">${esc(b.beat_title)}</span><span class="ro-state">${have.has(b.beat_index) ? "" : "Waiting"}</span></a>
    </li>`).join("");
  plan.beats.forEach((b) => {
    if (have.has(b.beat_index) || document.getElementById(`beat-${b.beat_index}`)) return;
    $("#beats").insertAdjacentHTML("beforeend", `
      <section class="beat is-pending" id="beat-${b.beat_index}">
        <header class="beat-head"><span class="beat-no">${b.beat_index + 1}</span><h3>${esc(b.beat_title)}</h3></header>
        <p class="pending-note">Not written yet.</p>
      </section>`);
  });
  markWriting();
}

function markWriting() {
  if (!LIVE.has(state.story?.status)) return;
  const first = $(".running-order li.is-pending");
  $$(".running-order li.is-pending .ro-state").forEach((s) => (s.textContent = "Waiting"));
  if (first && state.story.status === "running" && $(".steps li.is-active")?.dataset.step === "write") {
    first.querySelector(".ro-state").textContent = "Writing";
    const beat = document.getElementById(first.id.replace("ro-", "beat-"));
    if (beat) beat.querySelector(".pending-note").textContent = "Being written…";
  }
}

function sourcesHTML(b) {
  const qs = b.questions.map((q, i) => `<li><span class="cq-id">${esc(b.cq_ids[i] || "")}</span>${esc(q)}</li>`).join("");
  const direct = Object.entries(b.direct_evidence_by_cq || {}).map(([cq, lines]) =>
    `<li><span class="cq-id">${esc(cq)}</span>${lines.length ? esc(lines.join("; ")) : '<span class="muted">The graph returned nothing for this question.</span>'}</li>`).join("");
  const seeds = Object.entries(b.seeds_by_cq || {}).flatMap(([, s]) => s.map((x) => x.label));
  const uniqueSeeds = [...new Set(seeds)];
  const facts = (b.supporting_facts || []).map((f) => `
    <tr><td>${esc(f.subject)} <em>${esc(f.predicate)}</em> ${esc(f.object)}</td><td>${esc(f.seed)}</td><td class="num">${esc(f.hop)}</td></tr>`).join("");
  const isCqOnly = state.story?.request?.variant === "cq_only";
  return `
    <div class="sources-body">
      <h4>Questions this beat answers</h4><ul>${qs}</ul>
      <div class="src-primary" style="margin-top:1rem">
        <h4>Answers from the knowledge graph</h4><ul>${direct || '<li class="muted">None</li>'}</ul>
      </div>
      <div class="src-graph">
        <h4>Nearby facts given as background</h4>
        ${isCqOnly ? '<p class="muted">None: this story uses question answers only.</p>' : `
          <p class="muted">Starting points: ${uniqueSeeds.length ? esc(uniqueSeeds.join(", ")) : "none found"}.</p>
          ${facts ? `<table class="facts"><thead><tr><th>Fact</th><th>Reached from</th><th>Hops</th></tr></thead><tbody>${facts}</tbody></table>`
                  : '<p class="muted">No nearby facts were relevant enough to include.</p>'}`}
      </div>
      <p class="muted" style="margin:1rem 0 0">Narration: ${b.prosody.segments.length} clauses, intonation from ${b.prosody.source === "rules" ? "rules" : "the model's markup"}.</p>
    </div>`;
}

function addBeat(b) {
  state.beats[b.beat_index] = b;
  let el = document.getElementById(`beat-${b.beat_index}`);
  if (!el) {
    el = document.createElement("section");
    el.id = `beat-${b.beat_index}`;
    const after = [...$("#beats").children].find((c) => Number(c.id.split("-")[1]) > b.beat_index);
    $("#beats").insertBefore(el, after || null);
  }
  el.className = "beat";
  const prose = b.prosody.segments.map((s, i) =>
    `<span class="seg" data-beat="${b.beat_index}" data-seg="${i}" data-contour="${esc(s.contour)}" title="${esc(s.contour)}, ${s.pitch_st > 0 ? "+" : ""}${s.pitch_st} semitones, ${s.pause_ms} ms pause">${esc(s.text)}</span><span class="mark ${esc(s.contour)}" aria-hidden="true">${MARKS[s.contour] || ""}</span>`).join(" ");
  const nFacts = (b.supporting_facts || []).length;
  const count = `${b.cq_ids.length} ${b.cq_ids.length === 1 ? "question" : "questions"}${nFacts ? `, ${nFacts} graph ${nFacts === 1 ? "fact" : "facts"}` : ""}`;
  el.innerHTML = `
    <header class="beat-head"><span class="beat-no">${b.beat_index + 1}</span><h3>${esc(b.beat_title)}</h3></header>
    <p class="beat-questions">${esc(b.questions.join(" "))}</p>
    <p class="prose">${prose}</p>
    <details class="sources"><summary>Where this came from (${count})</summary>${sourcesHTML(b)}</details>`;
  el.querySelectorAll(".seg").forEach((s) => s.addEventListener("click", () => {
    narrator.userStopped = false;
    narrator.playFrom(+s.dataset.beat, +s.dataset.seg);
  }));
  const ro = document.getElementById(`ro-${b.beat_index}`);
  if (ro) {
    ro.classList.remove("is-pending");
    ro.querySelector(".ro-state").textContent = "";
  }
  markWriting();
  narrator.update();
  narrator.beatArrived();
}

// ----------------------------------------------------------------- narrator
// Browser speech, clause by clause, following each beat's prosody plan.
const narrator = {
  synth: window.speechSynthesis,
  active: false,
  userStopped: false,
  token: 0,
  pos: { beat: 0, seg: 0 },
  lastBeat: -1,
  waiter: null,

  init() {
    $("#contours").addEventListener("change", (e) => $("#beats").classList.toggle("contours", e.target.checked));
    $("#play").addEventListener("click", () => this.toggle());
    $("#prev").addEventListener("click", () => this.prev());
    $("#next").addEventListener("click", () => this.next());
    if (!this.synth) {
      $("#voice").innerHTML = "<option>No speech in this browser</option>";
      return;
    }
    const fill = () => {
      const novelty = /^(Albert|Bad News|Bahh|Bells|Boing|Bubbles|Cellos|Good News|Jester|Organ|Superstar|Trinoids|Whisper|Wobble|Zarvox|Junior|Ralph|Fred|Kathy)\b/;
      const voices = this.synth.getVoices().filter((v) => v.lang.startsWith("en") && !novelty.test(v.name));
      if (!voices.length) return;
      const prefer = ["Google UK English Female", "Serena", "Daniel", "Samantha", "Karen", "Google US English", "Microsoft Libby", "Microsoft Aria"];
      const best = voices.find((v) => /Premium|Enhanced|Natural/.test(v.name)) || prefer.map((n) => voices.find((v) => v.name.includes(n))).find(Boolean) || voices[0];
      const current = $("#voice").value;
      $("#voice").innerHTML = voices.map((v) => `<option value="${esc(v.name)}">${esc(v.name)} (${esc(v.lang)})</option>`).join("");
      $("#voice").value = voices.some((v) => v.name === current) ? current : best.name;
    };
    fill();
    this.synth.onvoiceschanged = fill;
  },

  nextUnread() { return this.lastBeat >= 0 ? this.lastBeat + 1 : 0; },

  update() {
    const has = state.beats.some(Boolean) && !!this.synth;
    $("#play").disabled = !has;
    $("#prev").disabled = !has;
    $("#next").disabled = !has || (!state.beats[this.pos.beat + 1] && !LIVE.has(state.story?.status));
    $("#player").classList.toggle("is-playing", this.active);
    $("#play").setAttribute("aria-label", this.active ? "Pause narration" : "Play narration");
  },

  // ---- transport: pause/resume keeps the clause; beats skip whole; restart goes to beat 1
  toggle() {
    if (this.active) { this.userStopped = true; this.pause(); this.showPaused(); }
    else if (!$("#play").disabled) { this.userStopped = false; this.playFrom(this.pos.beat, this.pos.seg); }
  },
  next() {
    const target = this.pos.beat + 1;
    if (!state.beats[target] && !LIVE.has(state.story?.status)) return;
    this.jump(target);
  },
  prev() {
    // Like a music player: back to the start of this beat, or to the previous one if already at its start.
    this.jump(this.pos.seg > 0 ? this.pos.beat : Math.max(0, this.pos.beat - 1));
  },
  restart() { this.jump(0); },
  jump(beat) {
    this.userStopped = false;
    this.lastBeat = beat - 1;
    this.playFrom(beat, 0);
  },
  showPaused() {
    const b = state.beats[this.pos.beat];
    if (!b) return;
    $("#now-beat").textContent = `${this.pos.beat + 1}. ${b.beat_title}`;
    $("#now-seg").textContent = "Paused. Press play or Space to carry on.";
  },

  // ---- remember where each story was left, per browser
  key: (id) => `storyrag:pos:${id}`,
  savePos() {
    if (!state.story?.id) return;
    try { localStorage.setItem(this.key(state.story.id), JSON.stringify(this.pos)); } catch { /* storage off */ }
  },
  clearPos(id) {
    try { localStorage.removeItem(this.key(id)); } catch { /* storage off */ }
  },
  restore(id) {
    if (this.active) return; // a reconnect mid-narration must not move the reader
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(this.key(id)) || "null"); } catch { /* storage off */ }
    const b = saved && state.beats[saved.beat];
    if (!b || (saved.beat === 0 && saved.seg === 0)) return;
    this.pos = { beat: saved.beat, seg: Math.min(saved.seg, b.prosody.segments.length - 1) };
    this.lastBeat = saved.beat - 1;
    this.userStopped = true; // wait for the listener rather than auto-playing on the next beat
    this.highlight(this.pos.beat, this.pos.seg);
    this.markPaused();
    $("#now-beat").textContent = `Resume at ${saved.beat + 1}. ${b.beat_title}`;
    $("#now-seg").textContent = "Press play to carry on where you left off.";
    this.update();
  },

  voice() { return this.synth.getVoices().find((v) => v.name === $("#voice").value); },

  playFrom(beat, seg) {
    if (!this.synth) return;
    document.body.classList.remove("narration-paused");
    this.synth.cancel();
    this.pos = { beat, seg };
    this.active = true;
    const t = ++this.token;
    this.update();
    this.loop(t);
  },

  pause() {
    this.token++;
    if (this.active) this.savePos(); // also covers leaving the page or opening another story
    this.active = false;
    if (this.synth) this.synth.cancel();
    this.markPaused();
    this.update();
  },

  // Paused keeps the place marked, in signal blue rather than on-air red.
  markPaused() {
    document.body.classList.add("narration-paused");
    const st = $(".running-order li.is-on-air .ro-state");
    if (st) st.textContent = "Paused";
  },

  stop() {
    this.pause();
    this.pos = { beat: 0, seg: 0 };
    this.lastBeat = -1;
    this.highlight(null);
    $("#now-beat").textContent = "Narration";
    $("#now-seg").textContent = "";
  },

  beatArrived() {
    if (this.waiter) { const w = this.waiter; this.waiter = null; w(); }
  },

  highlight(beat, seg) {
    $$(".seg.is-speaking").forEach((s) => s.classList.remove("is-speaking"));
    $$(".is-on-air").forEach((s) => s.classList.remove("is-on-air"));
    $$(".running-order .ro-state").forEach((s) => { if (s.textContent === "Reading now" || s.textContent === "Paused") s.textContent = ""; });
    if (beat === null) {
      document.body.classList.remove("narration-paused");
      return;
    }
    const span = document.querySelector(`.seg[data-beat="${beat}"][data-seg="${seg}"]`);
    if (span) {
      span.classList.add("is-speaking");
      const r = span.getBoundingClientRect();
      if (r.top < 80 || r.bottom > window.innerHeight - 140) {
        span.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      }
    }
    document.getElementById(`beat-${beat}`)?.classList.add("is-on-air");
    const ro = document.getElementById(`ro-${beat}`);
    if (ro) { ro.classList.add("is-on-air"); ro.querySelector(".ro-state").textContent = "Reading now"; }
  },

  sleep(ms) { return new Promise((r) => setTimeout(r, ms)); },

  speak(seg, prosodyOn) {
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(seg.text);
      const v = this.voice();
      if (v) { u.voice = v; u.lang = v.lang; }
      const base = parseFloat($("#rate").value) || 1;
      u.rate = prosodyOn ? base * seg.rate : base;
      u.pitch = prosodyOn ? Math.min(2, Math.max(0, Math.pow(2, seg.pitch_st / 12))) : 1;
      // Chrome can drop onend if the utterance is garbage-collected: keep a reference and a watchdog.
      this.current = u;
      const words = seg.text.split(/\s+/).length;
      const watchdog = setTimeout(done, (words / (2.6 * u.rate)) * 1000 + 2500);
      function done() { clearTimeout(watchdog); resolve(); }
      u.onend = u.onerror = done;
      this.synth.speak(u);
    });
  },

  async loop(t) {
    while (this.token === t) {
      const b = state.beats[this.pos.beat];
      if (!b) {
        if (LIVE.has(state.story?.status) && this.pos.beat < 50) {
          $("#now-seg").textContent = "Waiting for the next beat";
          await new Promise((r) => (this.waiter = r));
          continue;
        }
        break;
      }
      const segs = b.prosody.segments;
      if (this.pos.seg >= segs.length) {
        this.lastBeat = this.pos.beat;
        this.pos = { beat: this.pos.beat + 1, seg: 0 };
        this.savePos();
        await this.sleep($("#prosody-on").checked ? 900 : 250);
        continue;
      }
      const seg = segs[this.pos.seg];
      const prosodyOn = $("#prosody-on").checked;
      this.savePos();
      this.update();
      this.highlight(this.pos.beat, this.pos.seg);
      $("#now-beat").textContent = `${this.pos.beat + 1}. ${b.beat_title}`;
      $("#now-seg").textContent = prosodyOn
        ? `${seg.contour}, ${seg.pitch_st > 0 ? "+" : ""}${seg.pitch_st} st, ${Math.round(seg.rate * 100)}% speed`
        : "flat intonation";
      await this.speak(seg, prosodyOn);
      if (this.token !== t) return;
      await this.sleep(prosodyOn ? seg.pause_ms : 40);
      this.pos.seg++;
    }
    if (this.token === t) {
      this.active = false;
      this.pos = { beat: 0, seg: 0 };
      this.lastBeat = -1;
      this.highlight(null);
      if (state.story?.id) this.clearPos(state.story.id);
      $("#now-seg").textContent = "Finished";
      this.update();
      if (!$("#story-end").hidden) $("#story-end").scrollIntoView({ block: "nearest" });
    }
  },
};

init();
