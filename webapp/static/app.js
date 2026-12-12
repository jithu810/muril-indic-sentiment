"use strict";

const EXAMPLES = [
  { lang: "Malayalam", text: "ഈ സിനിമ വളരെ നല്ലതാണ്, എനിക്ക് ഒരുപാട് ഇഷ്ടപ്പെട്ടു." },
  { lang: "Malayalam", text: "സേവനം വളരെ മോശമായിരുന്നു, ഇനി ഒരിക്കലും വരില്ല." },
  { lang: "Manglish", text: "Ee cinema adipoli aanu, ellarum kaananam!" },
  { lang: "Manglish", text: "Service valare mosham aayirunnu, ini varilla." },
  { lang: "Hindi", text: "यह फिल्म बहुत अच्छी थी, मुझे बहुत पसंद आई।" },
  { lang: "Hinglish", text: "Bahut acchi movie hai yaar, zaroor dekho!" },
  { lang: "Tamil", text: "இந்த உணவு மிகவும் சுவையாக இருந்தது." },
  { lang: "Malayalam", text: "നാളെ രാവിലെ പത്ത് മണിക്ക് യോഗം നടക്കും." },
  { lang: "English", text: "The delivery was late and the package was damaged." },
  { lang: "Person", text: "Veena George handled the health crisis very well." },
  { lang: "Person", text: "പി രാജീവ് നിയമസഭയിൽ റിപ്പോർട്ട് സമർപ്പിച്ചു." },
  { lang: "People", text: "P A Mohamed Riyas clarified the plan, Pinarayi Vijayan faced backlash, and V Sivankutty remained noncommittal." },
];
const LABELS = ["POSITIVE", "NEGATIVE", "NEUTRAL"];
const NICE = { POSITIVE: "Positive", NEGATIVE: "Negative", NEUTRAL: "Neutral" };
const FIG_CAPTIONS = {
  "03_confusion_normalized.png": "Confusion matrix on the test set (share of each true class)",
  "03_confusion_counts.png": "Confusion matrix on the test set (counts)",
  "03_accuracy_by_script.png": "Test accuracy for each writing system",
  "02_training_curves.png": "Loss and validation metrics during the 3-epoch training run",
  "03_confidence.png": "Model confidence for correct and wrong predictions",
  "01_label_distribution.png": "Sentiment labels in train, validation and test",
  "01_script_distribution.png": "Writing systems covered by the dataset",
  "01_script_by_label.png": "Label balance within each script",
  "01_token_lengths.png": "Tokens per text against the 128-token limit",
  "01_entity_dataset.png": "Bilingual entity dataset: labels, scripts, people per sentence",
  "02_demo_vs_final.png": "Laptop demo training compared with the final Colab run",
};
const FIG_ORDER = Object.keys(FIG_CAPTIONS);

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  for (const k of kids) n.append(k);
  return n;
};
const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;

let mode = "single";
let info = null;
const history = [];

/* ---------- theme ---------- */
try {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch (_) { /* storage unavailable */ }
$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch (_) {}
  window.dispatchEvent(new CustomEvent("muril:theme"));
});

/* ---------- tabs ---------- */
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.setAttribute("aria-selected", String(x === t)));
    for (const name of ["analyse", "space", "results"]) $(`tab-${name}`).hidden = t.dataset.tab !== name;
    window.dispatchEvent(new CustomEvent("muril:tab", { detail: t.dataset.tab }));
  })
);

/* ---------- input mode ---------- */
const modeButtons = document.querySelectorAll(".mode-switch .mode");
modeButtons.forEach((b) =>
  b.addEventListener("click", () => {
    mode = b.dataset.mode;
    modeButtons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    $("text-label").textContent = mode === "single"
      ? "Type or paste a sentence in any Indian language"
      : "One sentence per line (up to 50 lines)";
    $("analyse").textContent = mode === "single" ? "Analyse sentiment" : "Analyse all lines";
    $("text").rows = mode === "single" ? 3 : 9;
  })
);

/* ---------- example chips ---------- */
for (const ex of EXAMPLES) {
  const chip = el("button", { className: "chip", type: "button", title: ex.text },
    el("span", { className: "lang", textContent: ex.lang }),
    el("span", { className: "ex", textContent: ex.text }));
  chip.addEventListener("click", () => {
    if (mode === "batch") {
      const t = $("text");
      t.value = (t.value.trim() ? t.value.trim() + "\n" : "") + ex.text;
    } else {
      $("text").value = ex.text;
      analyse();
    }
  });
  $("chips").append(chip);
}

/* ---------- API ---------- */
async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  if (!res.ok) {
    let msg = `The server answered ${res.status}.`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : "Check the input text."; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

async function analyse() {
  const raw = $("text").value;
  showError("");
  if (!raw.trim()) { showError("Type a sentence first, or pick an example."); $("text").focus(); return; }
  const btn = $("analyse");
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = "Analysing…";
  try {
    if (mode === "single") {
      const r = await api("/api/predict", { text: raw });
      renderSingle(r);
      addHistory(r);
    } else {
      const lines = raw.split("\n").map((s) => s.trim()).filter(Boolean).slice(0, 50);
      const r = await api("/api/batch", { texts: lines });
      renderBatch(r.results);
      r.results.forEach(addHistory);
    }
  } catch (e) {
    showError(e.message.includes("fetch") ? "The model server is not reachable. Start it with run_webapp.bat." : e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}
$("analyse").addEventListener("click", analyse);
$("text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyse(); });
$("clear").addEventListener("click", () => { $("text").value = ""; $("text").focus(); });

// Lets the 3D space tab analyse a sentence through the same API
window.murilAnalyse = (text) => api("/api/predict", { text }).then((r) => { addHistory(r); return r; });

/* ---------- render: single ---------- */
function renderSingle(r) {
  $("empty").hidden = true;
  $("batch-out").hidden = true;
  const v = $("verdict");
  v.hidden = false;
  v.dataset.s = r.sentiment;
  v.classList.remove("reveal"); void v.offsetWidth; v.classList.add("reveal");

  $("v-text").textContent = r.text;
  $("v-label").textContent = NICE[r.sentiment];
  $("v-conf").textContent = pct(r.confidence);

  const strip = $("v-strip");
  strip.replaceChildren(...LABELS.map((l) => {
    const i = el("i"); i.dataset.l = l; i.style.width = "0%"; i.title = `${NICE[l]} ${pct(r.probabilities[l])}`;
    return i;
  }));
  requestAnimationFrame(() => strip.querySelectorAll("i").forEach((i) => { i.style.width = pct(r.probabilities[i.dataset.l], 2); }));
  strip.setAttribute("aria-label", LABELS.map((l) => `${NICE[l]} ${pct(r.probabilities[l])}`).join(", "));
  $("v-legend").replaceChildren(...LABELS.map((l) => {
    const d = el("span", { className: "dot" }); d.dataset.l = l;
    return el("li", {}, d, `${NICE[l]} `, el("b", { textContent: pct(r.probabilities[l]) }));
  }));

  $("v-script").textContent = r.script;
  $("v-tokens").textContent = `${r.token_count}${r.truncated ? " (first 126 shown)" : ""}`;
  $("v-latency").textContent = `${Math.round(r.latency_ms)} ms`;

  $("details").hidden = false;
  $("tokens").replaceChildren(...r.tokens.map((t) =>
    el("span", { className: "tok" + (t.startsWith("##") ? " cont" : ""), textContent: t })));
  renderEntities(r.entities);
  $("json").textContent = JSON.stringify(r, null, 2);
}

function renderEntities(list) {
  $("entity-mode").textContent = info ? `Detected with ${info.entity_mode}, mapped to ${info.entity_count} known people.` : "";
  if (!list.length) {
    $("entities").replaceChildren(el("p", { className: "none", textContent: "No known person found in this sentence." }));
    return;
  }
  $("entities").replaceChildren(...list.map((e) => {
    const [en, ml] = e.entity.split(" / ");
    return el("div", { className: "entity" },
      el("div", {}, el("strong", { textContent: en }), el("small", { textContent: `${ml || ""}  ·  found as “${e.detected_as}”` })),
      el("span", { className: "score", textContent: `${Math.round(e.match_score)}% match` }));
  }));
}

/* ---------- render: batch ---------- */
function renderBatch(results) {
  $("empty").hidden = true;
  $("verdict").hidden = true;
  $("details").hidden = true;
  $("batch-out").hidden = false;
  $("batch-rows").replaceChildren(...results.map((r) => {
    const p = el("span", { className: "pill", textContent: NICE[r.sentiment] }); p.dataset.l = r.sentiment;
    return el("tr", {},
      el("td", { textContent: r.text }),
      el("td", {}, p),
      el("td", { textContent: pct(r.confidence) }),
      el("td", { textContent: r.entities.map((e) => e.entity.split(" / ")[0]).join(", ") || "–" }));
  }));
  const counts = LABELS.map((l) => `${results.filter((r) => r.sentiment === l).length} ${NICE[l].toLowerCase()}`);
  $("batch-summary").textContent = `${results.length} sentences: ${counts.join(", ")}.`;
}

/* ---------- history ---------- */
function addHistory(r) {
  window.dispatchEvent(new CustomEvent("muril:result", { detail: r }));  // the 3D space adds it as a dot
  history.unshift(r);
  history.splice(30);
  $("history-wrap").hidden = false;
  $("history").replaceChildren(...history.map((h) => {
    const p = el("span", { className: "pill", textContent: NICE[h.sentiment] }); p.dataset.l = h.sentiment;
    const b = el("button", { type: "button" }, p,
      el("span", { className: "h-text", textContent: h.text }),
      el("span", { className: "h-conf", textContent: pct(h.confidence) }));
    b.addEventListener("click", () => {
      document.querySelector('.mode[data-mode="single"]').click();
      $("text").value = h.text;
      renderSingle(h);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    return el("li", {}, b);
  }));
}
$("history-clear").addEventListener("click", () => { history.length = 0; $("history-wrap").hidden = true; });

/* ---------- results tab ---------- */
function renderResults(d) {
  const m = d.metrics;
  if (m) {
    $("r-acc").textContent = pct(m.accuracy, 2);
    $("r-n").textContent = m.n_samples.toLocaleString("en-US");
    $("r-f1w").textContent = m.f1_weighted.toFixed(4);
    $("r-f1m").textContent = m.f1_macro.toFixed(4);
  }
  $("r-perclass").replaceChildren(...d.per_class.map((c) => {
    const p = el("span", { className: "pill", textContent: NICE[c.label] }); p.dataset.l = c.label;
    return el("tr", {}, el("td", {}, p), el("td", { textContent: c.precision.toFixed(4) }),
      el("td", { textContent: c.recall.toFixed(4) }), el("td", { textContent: c.f1.toFixed(4) }),
      el("td", { textContent: c.support.toLocaleString("en-US") }));
  }));
  const facts = [
    ["Base model", d.base_model], ["Weights", d.model_dir], ["Parameters", `${d.parameters_m} M`],
    ["Vocabulary", `${d.vocab_size.toLocaleString("en-US")} tokens`], ["Running on", d.device],
    ["Entity layer", d.entity_mode],
    ["Dataset", `${d.dataset.train.toLocaleString("en-US")} train / ${d.dataset.validation.toLocaleString("en-US")} validation / ${d.dataset.test.toLocaleString("en-US")} test`],
  ];
  $("r-model").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]));

  const figs = [...d.figures].sort((a, b) => (FIG_ORDER.indexOf(a) + 1 || 99) - (FIG_ORDER.indexOf(b) + 1 || 99));
  $("figures").replaceChildren(...figs.map((f) => {
    const cap = FIG_CAPTIONS[f] || f.replace(/^\d+_|\.png$/g, "").replace(/_/g, " ");
    const img = el("img", { src: `/figures/${f}`, alt: cap, loading: "lazy" });
    const btn = el("button", { type: "button", "aria-label": `Enlarge: ${cap}` }, img);
    btn.addEventListener("click", () => { $("zoom-img").src = img.src; $("zoom-img").alt = cap; $("zoom").showModal(); });
    return el("figure", { className: "fig" }, btn, el("figcaption", { textContent: cap }));
  }));
}

/* ---------- start ---------- */
(async function init() {
  for (let attempt = 0; attempt < 120; attempt++) {
    try {
      info = await api("/api/info");
      const gpu = info.device.replace(/^NVIDIA\s+(GeForce\s+)?/i, "").replace(/\s+with Max-Q Design/i, "");
      $("status").textContent = `Model ready on ${gpu}`;
      $("status").title = info.device;
      $("status").className = "status ready";
      renderResults(info);
      // ?q=<sentence> pre-fills and analyses (bookmarkable demo sentences); ?tab=results opens results
      const params = new URLSearchParams(location.search);
      if (params.get("q")) { $("text").value = params.get("q"); analyse(); }
      const tab = params.get("tab");
      if (tab === "results" || tab === "space") document.querySelector(`.tab[data-tab="${tab}"]`).click();
      return;
    } catch (_) {
      $("status").textContent = "Loading model…";
      await new Promise((r) => setTimeout(r, 1500));
    }
  }
  $("status").textContent = "Model server not reachable";
  $("status").className = "status error";
})();
