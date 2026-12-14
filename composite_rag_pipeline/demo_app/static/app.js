const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const MARKS = { rise: "↗", level: "→", fall: "↘", question: "↗?", final: "⤓" };

const state = { personas: [], beats: [], generating: false, es: null, meta: {} };

function segmented(el, values, current, onChange) {
  el.innerHTML = values.map((v) => `<button data-value="${esc(v.value)}" class="${v.value === current ? "on" : ""}">${esc(v.label)}</button>`).join("");
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onChange && onChange(b.dataset.value);
  };
}
const segValue = (el) => el.querySelector("button.on")?.dataset.value;

async function init() {
  const opts = await fetch("/api/options").then((r) => r.json());
  state.personas = opts.personas;
  segmented($("#persona"), opts.personas.map((p) => ({ value: p.name, label: p.name })), opts.personas[0]?.name, showPersona);
  showPersona(opts.personas[0]?.name);
  segmented($("#length"), opts.lengths.map((l) => ({ value: l, label: l })), opts.lengths.includes("Medium") ? "Medium" : opts.lengths[0]);
  $("#variant").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $("#variant").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    $("#hops-row").hidden = b.dataset.value !== "graph";
  };
  $("#model").innerHTML = opts.models.map((m, i) => `<option value="${i}">${esc(m.provider === "none" ? m.model : `${m.model} · ${m.provider}${m.gb ? ` · ${m.gb} GB` : ""}`)}</option>`).join("");
  state.models = opts.models;
  $("#model").value = String(Math.max(0, opts.models.findIndex((m) => m.model === opts.default_model.model && m.provider === opts.default_model.provider)));
  $("#dice").onclick = () => { $("#seed").value = Math.floor(Math.random() * 1000); };
  $("#generate").onclick = startGeneration;
  $("#stop").onclick = stopGeneration;
  $("#export-ssml").onclick = exportSSML;
  $("#contours").onchange = (e) => $("#beats").classList.toggle("contours", e.target.checked);
  loadRuns();
  narrator.initVoices();
}

function showPersona(name) {
  const p = state.personas.find((x) => x.name === name);
  $("#persona-desc").textContent = p ? p.description : "";
}

async function loadRuns() {
  const runs = await fetch("/api/runs").then((r) => r.json()).catch(() => []);
  $("#runs").innerHTML = runs.length
    ? runs.map((r) => `<li><button data-id="${esc(r.id)}" title="${esc(r.label)}"><span class="run-label">${esc(r.label)}</span><span class="tag">${esc(r.variant)}</span></button></li>`).join("")
    : `<li class="hint">No saved stories yet.</li>`;
  $("#runs").onclick = async (e) => {
    const b = e.target.closest("button[data-id]");
    if (!b || state.generating) return;
    const run = await fetch(`/api/runs/${b.dataset.id}`).then((r) => r.json());
    narrator.stop();
    resetStory({ label: b.dataset.id.split("/").slice(-1)[0], variant: run.variant, replay: true });
    run.beats.forEach(addBeat);
    setProgress(null);
  };
}

function resetStory(meta) {
  state.beats = [];
  state.meta = meta;
  $("#empty").hidden = true;
  $("#story").hidden = false;
  $("#beats").innerHTML = "";
  const chips = [];
  if (meta.persona) chips.push(`<span class="chip">${esc(meta.persona)}</span>`);
  if (meta.length) chips.push(`<span class="chip">${esc(meta.length)}</span>`);
  if (meta.variant) chips.push(`<span class="chip accent">${esc(meta.variant === "CQOnly" ? "CQ only" : meta.variant === "Enriched" ? "CQ + graph" : meta.variant)}</span>`);
  if (meta.model) chips.push(`<span class="chip">${esc(meta.model)}</span>`);
  if (meta.replay) chips.push(`<span class="chip">saved: ${esc(meta.label)}</span>`);
  $("#story-meta").innerHTML = chips.join("");
  narrator.update();
}

function skeleton(plan) {
  $("#beats").innerHTML = plan.beats.map((b) => `
    <section class="beat pending" id="beat-${b.beat_index}">
      <div class="beat-head"><span class="beat-num">${String(b.beat_index + 1).padStart(2, "0")}</span><h3>${esc(b.beat_title)}</h3></div>
      <p class="questions">${esc(b.cq_ids.join(" · "))}</p>
      <div class="prose"><span class="shimmer"></span><span class="shimmer short"></span></div>
    </section>`).join("");
  const m = $("#story-meta");
  m.insertAdjacentHTML("beforeend", `<span class="chip">${plan.cqs} CQs</span>`);
  if (plan.graph_facts) m.insertAdjacentHTML("beforeend", `<span class="chip">${plan.graph_facts} graph facts found</span>`);
}

function evidenceHTML(b) {
  const direct = Object.entries(b.direct_evidence_by_cq || {}).map(([cq, lines]) =>
    `<li><span class="cq">${esc(cq)}</span> ${lines.length ? esc(lines.join(" · ")) : '<span class="empty-note">no rows returned</span>'}</li>`).join("");
  const seeds = Object.entries(b.seeds_by_cq || {}).map(([cq, s]) =>
    `<li><span class="cq">${esc(cq)}</span> ${s.length ? s.map((x) => `${esc(x.label)} <span class="empty-note">(${esc(x.source.replace("_", " "))})</span>`).join(", ") : '<span class="empty-note">none</span>'}</li>`).join("");
  const facts = (b.supporting_facts || []).map((f) =>
    `<tr><td>${esc(f.subject)} <em>${esc(f.predicate)}</em> ${esc(f.object)}</td><td>${esc(f.seed)}</td><td class="num">${esc(f.hop)}</td><td>${esc(f.cq_id)}</td></tr>`).join("");
  return `
    <div class="ev">
      <h4>Questions this beat answers</h4>
      <ul>${b.questions.map((q, i) => `<li><span class="cq">${esc(b.cq_ids[i] || "")}</span> ${esc(q)}</li>`).join("")}</ul>
      <h4>Direct CQ evidence (primary)</h4><ul>${direct || '<li class="empty-note">none</li>'}</ul>
      <h4>Seed entities</h4><ul>${seeds || '<li class="empty-note">none</li>'}</ul>
      <h4>Graph facts given to the writer (supporting)</h4>
      ${facts ? `<table><thead><tr><th>Fact</th><th>Reached from</th><th>Hop</th><th>CQ</th></tr></thead><tbody>${facts}</tbody></table>` : '<p class="empty-note">None — CQ-only beat.</p>'}
      <h4>Prosody</h4><p class="empty-note">${esc(b.prosody.source)} · ${b.prosody.segments.length} clauses</p>
    </div>`;
}

function addBeat(b) {
  state.beats[b.beat_index] = b;
  let el = document.getElementById(`beat-${b.beat_index}`);
  if (!el) {
    el = document.createElement("section");
    el.id = `beat-${b.beat_index}`;
    $("#beats").appendChild(el);
  }
  el.className = "beat";
  const prose = b.prosody.segments.map((s, i) =>
    `<span class="seg" data-beat="${b.beat_index}" data-seg="${i}" data-contour="${s.contour}" title="${esc(s.contour)} · ${s.pitch_st > 0 ? "+" : ""}${s.pitch_st} st · pause ${s.pause_ms} ms">${esc(s.text)}</span><span class="contour-mark">${MARKS[s.contour] || ""}</span> `).join("");
  const nFacts = (b.supporting_facts || []).length;
  el.innerHTML = `
    <div class="beat-head"><span class="beat-num">${String(b.beat_index + 1).padStart(2, "0")}</span><h3>${esc(b.beat_title)}</h3></div>
    <p class="questions">${esc(b.questions.join("  ·  "))}</p>
    <p class="prose">${prose}</p>
    <details class="evidence"><summary>Evidence · ${b.cq_ids.length} CQs${nFacts ? ` · ${nFacts} graph facts` : ""}</summary>${evidenceHTML(b)}</details>`;
  el.querySelectorAll(".seg").forEach((s) => s.onclick = () => narrator.playFrom(+s.dataset.beat, +s.dataset.seg));
  narrator.update();
  narrator.beatArrived();
}

function setProgress(stage, message) {
  $("#progress").hidden = !stage;
  if (!stage) return;
  const order = ["plan", "retrieve", "write", "done"];
  const idx = order.indexOf(stage === "prosody" ? "write" : stage);
  $("#progress").querySelectorAll("li").forEach((li, i) => {
    li.classList.toggle("active", i === idx);
    li.classList.toggle("complete", i < idx || stage === "done");
  });
  if (message !== undefined) $("#status").textContent = message;
}

function startGeneration() {
  if (state.generating) return;
  const model = state.models[+$("#model").value];
  const params = new URLSearchParams({
    persona: segValue($("#persona")), length: segValue($("#length")), seed: $("#seed").value || 42,
    variant: segValue($("#variant")), max_hops: $("#hops").value,
    provider: model.provider, model: model.model, prosody: $("#prosody-mode").value,
  });
  narrator.stop();
  resetStory({ persona: params.get("persona"), length: params.get("length"),
    variant: params.get("variant") === "graph" ? "Enriched" : "CQOnly", model: model.provider === "none" ? "dry run" : model.model });
  state.generating = true;
  $("#generate").disabled = true;
  $("#stop").hidden = false;
  setProgress("plan", "Starting…");

  const es = new EventSource(`/api/generate?${params}`);
  state.es = es;
  es.addEventListener("status", (e) => { const d = JSON.parse(e.data); setProgress(d.stage, d.message); });
  es.addEventListener("plan", (e) => skeleton(JSON.parse(e.data)));
  es.addEventListener("beat", (e) => {
    addBeat(JSON.parse(e.data));
    if ($("#autoplay").checked && !narrator.active) narrator.playFrom(firstUnplayed(), 0);
  });
  es.addEventListener("done", (e) => { const d = JSON.parse(e.data); finish(); setProgress("done", `Saved to ${d.run_dir}`); loadRuns(); });
  es.addEventListener("error", (e) => {
    const msg = e.data ? JSON.parse(e.data).message : "Connection lost.";
    finish();
    setProgress("done", msg);
  });
}

function firstUnplayed() {
  return narrator.lastBeat >= 0 ? narrator.lastBeat + 1 : 0;
}

function finish() {
  state.es && state.es.close();
  state.es = null;
  state.generating = false;
  $("#generate").disabled = false;
  $("#stop").hidden = true;
  document.querySelectorAll(".beat.pending").forEach((el) => el.remove());
  narrator.beatArrived();
}

function stopGeneration() {
  finish();
  setProgress("done", "Stopped. Beats written so far are kept.");
}

function exportSSML() {
  const ssml = state.beats.filter(Boolean).map((b) => `<!-- ${b.beat_title} -->\n${b.prosody.ssml}`).join("\n\n");
  const blob = new Blob([ssml], { type: "application/ssml+xml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "story.ssml";
  a.click();
  URL.revokeObjectURL(a.href);
}

const narrator = {
  synth: window.speechSynthesis,
  active: false,
  token: 0,
  pos: { beat: 0, seg: 0 },
  lastBeat: -1,
  waiter: null,

  initVoices() {
    if (!this.synth) {
      $("#voice").innerHTML = "<option>Speech not supported in this browser</option>";
      return;
    }
    const fill = () => {
      const novelty = /^(Albert|Bad News|Bahh|Bells|Boing|Bubbles|Cellos|Good News|Jester|Organ|Superstar|Trinoids|Whisper|Wobble|Zarvox|Junior|Ralph|Fred|Kathy)\b/;
      const voices = this.synth.getVoices().filter((v) => v.lang.startsWith("en") && !novelty.test(v.name));
      if (!voices.length) return;
      const prefer = ["Google UK English Female", "Serena", "Daniel", "Samantha", "Karen", "Google US English", "Microsoft Libby", "Microsoft Aria"];
      const best = prefer.map((n) => voices.find((v) => v.name.includes(n))).find(Boolean) || voices.find((v) => /Enhanced|Premium|Natural/.test(v.name)) || voices[0];
      $("#voice").innerHTML = voices.map((v) => `<option value="${esc(v.name)}" ${v === best ? "selected" : ""}>${esc(v.name)} (${esc(v.lang)})</option>`).join("");
    };
    fill();
    this.synth.onvoiceschanged = fill;
    $("#play").onclick = () => (this.active ? this.pause() : this.playFrom(this.pos.beat, this.pos.seg));
    $("#pstop").onclick = () => this.stop();
  },

  update() {
    const has = state.beats.some(Boolean);
    $("#play").disabled = !has || !this.synth;
    $("#pstop").disabled = !this.active;
    $("#play").textContent = this.active ? "❚❚" : "▶";
    $("#play").setAttribute("aria-label", this.active ? "Pause narration" : "Play narration");
  },

  voice() {
    const name = $("#voice").value;
    return this.synth.getVoices().find((v) => v.name === name);
  },

  playFrom(beat, seg) {
    if (!this.synth) return;
    this.synth.cancel();
    this.pos = { beat, seg };
    this.active = true;
    const t = ++this.token;
    this.update();
    this.loop(t);
  },

  pause() {
    this.token++;
    this.active = false;
    this.synth.cancel();
    this.update();
  },

  stop() {
    this.pause();
    this.pos = { beat: 0, seg: 0 };
    this.lastBeat = -1;
    document.querySelectorAll(".seg.speaking").forEach((s) => s.classList.remove("speaking"));
    $("#now-beat").textContent = "Narration";
    $("#now-seg").textContent = "";
  },

  beatArrived() {
    if (this.waiter) { const w = this.waiter; this.waiter = null; w(); }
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
      // Chrome can drop onend if the utterance is garbage-collected, so keep a reference and a watchdog.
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
        if (state.generating && this.pos.beat < 50) {
          $("#now-seg").textContent = "Waiting for the next beat…";
          await new Promise((r) => (this.waiter = r));
          continue;
        }
        break;
      }
      const segs = b.prosody.segments;
      if (this.pos.seg >= segs.length) {
        this.lastBeat = this.pos.beat;
        this.pos = { beat: this.pos.beat + 1, seg: 0 };
        await this.sleep($("#prosody-on").checked ? 900 : 250);
        continue;
      }
      const seg = segs[this.pos.seg];
      const prosodyOn = $("#prosody-on").checked;
      document.querySelectorAll(".seg.speaking").forEach((s) => s.classList.remove("speaking"));
      const span = document.querySelector(`.seg[data-beat="${this.pos.beat}"][data-seg="${this.pos.seg}"]`);
      if (span) {
        span.classList.add("speaking");
        span.scrollIntoView({ block: "center", behavior: "smooth" });
      }
      $("#now-beat").textContent = `${String(this.pos.beat + 1).padStart(2, "0")} · ${b.beat_title}`;
      $("#now-seg").textContent = prosodyOn ? `${seg.contour} · ${seg.pitch_st > 0 ? "+" : ""}${seg.pitch_st} st · ${Math.round(seg.rate * 100)}% speed` : "prosody off (flat)";
      await this.speak(seg, prosodyOn);
      if (this.token !== t) return;
      await this.sleep(prosodyOn ? seg.pause_ms : 40);
      this.pos.seg++;
    }
    if (this.token === t) {
      this.active = false;
      this.pos = { beat: 0, seg: 0 };
      document.querySelectorAll(".seg.speaking").forEach((s) => s.classList.remove("speaking"));
      $("#now-seg").textContent = "Finished";
      this.update();
    }
  },
};

init();
