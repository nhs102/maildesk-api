"use strict";

const $ = (selector) => document.querySelector(selector);
const all = (selector) => document.querySelectorAll(selector);
const input = $("#question");
const form = $("#question-form");
const result = $("#result");
const source = $("#source");
const json = $("#json");
let benchmark, pendingCase;
let split = "challenge";
let busy = false;

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function bar(parent, label, value, width, bonus = 0, cls = "bar") {
  const item = el("div", null, cls);
  const line = el("div", null, "row");
  line.append(el("span", label), el("small", value));
  const track = el("div", null, "track");
  track.setAttribute("aria-hidden", "true");
  for (const fraction of [width, bonus]) {
    const segment = el("span");
    segment.style.width = Math.max(0, fraction) * 100 + "%";
    track.append(segment);
  }
  item.append(line, track);
  parent.append(item);
}

function clearAnswer() {
  for (const node of [result, source, $("#live"), $("#jump"), $("#comparison")]) node.hidden = true;
  $("#intro").hidden = false;
  $("#copy").textContent = "Copy JSON";
  all("details").forEach(node => node.open = false);
  json.textContent = "";
  $("#answer").replaceChildren();
}

function renderTrace(data, elapsed) {
  const t = data.trace;
  $("#intro").hidden = true;
  $("#live").hidden = false;
  $("#jump").hidden = false;
  $("#time").textContent = elapsed + " ms round trip";
  const ranks = $("#ranks");
  ranks.replaceChildren();
  const max = 1 + t.max_lexical_bonus;
  for (const hit of t.candidates) {
    bar(ranks, hit.title, hit.score.toFixed(3), hit.cosine / max, hit.lexical_bonus / max, "rank");
  }
  const similarity = t.candidates[0].cosine.toFixed(3);
  let explanation;
  if (data.reason === "insufficient_evidence") {
    explanation = "The top result’s cosine score of " + similarity + " falls below " + t.min_cosine + ". Generation skipped.";
  } else if (data.status === "abstained") {
    explanation = "A scope rule blocked this request before generation. A high search score alone cannot authorize an answer.";
  } else {
    explanation = "The first passage cleared the " + t.min_cosine + " cosine threshold at " + similarity + ". ";
    explanation += data.highlight ? "FLAN-T5 extracted the highlighted text. The full passage preserves its context."
      : "The model’s proposed highlight failed a text check, so the full passage appears without a highlight.";
  }
  $("#decision").textContent = explanation;
  const methods = $("#methods");
  methods.replaceChildren();
  for (const [label, value] of [
    ["Keywords · BM25", t.bm25_first], ["Meaning · MiniLM", t.vector_first],
    ["Hybrid · used for the decision", t.candidates[0].title],
  ]) methods.append(el("dt", label), el("dd", value || "No positive match"));
  methods.append(el("dd", "Hybrid scores add up to " + t.max_lexical_bonus + " to cosine similarity for keyword matches. The scores are ranking values, not probabilities."));
  json.textContent = JSON.stringify(data, null, 2);
}

function renderAnswer(data, elapsed, replay) {
  $("#answer-type").textContent = data.status === "answered" ? "From the guides" : "Answer withheld";
  const at = data.highlight ? data.answer.indexOf(data.highlight) : -1;
  if (at >= 0) {
    $("#answer").replaceChildren(data.answer.slice(0, at), el("mark", data.highlight), data.answer.slice(at + data.highlight.length));
  } else $("#answer").textContent = data.answer;
  if (data.sources.length) {
    source.href = data.sources[0].url;
    source.textContent = "USPS · " + data.sources[0].title + " ↗";
    source.hidden = false;
  }
  if (replay) {
    const right = (data.sources[0]?.id ?? null) === replay.expected;
    if (!right) $("#answer-type").textContent = data.sources.length ? "Test case · incorrect source" : "Test case · missed answer";
    const back = el("a", "Return to evaluation →");
    back.href = "#evaluation";
    $("#comparison").replaceChildren(el("b", right ? "Matched the label." : "Missed the label."),
      " Expected “" + titleFor(replay.expected) + "”.", back);
    $("#comparison").hidden = false;
  }
  renderTrace(data, elapsed);
}

async function ask(question, replay) {
  if (busy) return;
  clearAnswer();
  result.hidden = false;
  if (question.length < 4) {
    $("#answer-type").textContent = "Please add a little more detail.";
    return;
  }
  busy = true;
  all("#ask-view button, textarea, .case").forEach(node => node.disabled = true);
  $("#answer-type").textContent = "Searching the guides…";
  const started = performance.now();
  try {
    const response = await fetch("/answer?explain=true", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question}), signal: AbortSignal.timeout(60000)
    });
    if (!response.ok) throw new Error(String(response.status));
    const data = await response.json();
    renderAnswer(data, Math.round(performance.now() - started), replay);
  } catch (error) {
    $("#answer-type").textContent = error.message === "429" ? "All workers are busy" : "Service unavailable";
    $("#answer").textContent = "Please try again in a moment.";
  } finally {
    busy = false;
    all("#ask-view button, textarea, .case").forEach(node => node.disabled = false);
    if (!$("#ask-view").hidden) {
      result.focus({preventScroll:true});
      result.scrollIntoView({block:"nearest"});
    }
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  ask(input.value.trim());
});
input.addEventListener("input", clearAnswer);
input.addEventListener("focus", () => input.select(), {once:true});
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});
for (const button of all(".examples button")) {
  button.onclick = () => {
    input.value = button.textContent;
    ask(input.value);
  };
}
$("#copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(json.textContent);
    $("#copy").textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(json);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    $("#copy").textContent = "JSON selected";
  }
};
$("#jump").onclick = event => {
  event.preventDefault();
  $("#trace").focus({preventScroll:true});
  $("#trace").scrollIntoView({block:"start"});
};

const titleFor = id => id ? benchmark.titles[id] : "Withhold answer";

function renderCases() {
  const list = $("#cases");
  list.replaceChildren();
  const misses = $("#misses").checked;
  const rows = benchmark.reports[split].cases.filter(c => !misses || c.expected !== c.citation);
  $("#case-title").textContent = "Replay a case (" + rows.length + ")";
  for (const c of rows) {
    const button = el("button", null, "case");
    button.type = "button";
    button.disabled = busy;
    const copy = el("span");
    copy.append(el("strong", c.question));
    copy.append(el("small", c.citation === c.expected ? "Matched · " + titleFor(c.expected)
      : "Expected “" + titleFor(c.expected) + "” · Got “" + titleFor(c.citation) + "”"));
    button.append(copy);
    button.onclick = () => {
      pendingCase = c;
      location.hash = "ask";
    };
    list.append(button);
  }
}

function renderReport() {
  const report = benchmark.reports[split];
  const s = report.summary;
  const n = s.supported;
  $("#metrics").hidden = false;
  $("#set-note").textContent = split === "challenge"
    ? "One question per passage and ten unsupported requests. These regression results include changes made after the first run. See the methodology for the original results."
    : "Forty answerable questions and ten unsupported requests. These cases informed the wording, ranking weights and cutoff.";
  $("#chart-sub").textContent = "Hit@1 across " + n + " answerable questions, before any decision to decline.";
  const bars = $("#bars");
  bars.replaceChildren();
  for (const [key, label] of [["bm25","BM25"], ["vector","MiniLM"], ["hybrid","Hybrid · live"], ["reranked","Reranked · offline"]]) {
    const hits = key === "reranked" ? report.reranked_hits : Math.round(n * s.retrieval[key]["hit@1"]);
    bar(bars, label, hits + "/" + n + " · " + (100*hits/n).toFixed(1) + "%", hits/n, 0, key === "hybrid" ? "bar active" : "bar");
  }
  $("#interpretation").textContent = split === "challenge"
    ? "MiniLM and hybrid search tied for first place. The top three hybrid results included the target in 28 cases, compared with 27 for MiniLM."
    : "The retriever found all 40 target passages. One correct result fell below the cosine threshold, so the API withheld that answer.";
  const counts = $("#counts");
  counts.replaceChildren();
  for (const [label, count, total] of [
    ["Correct source or refusal", s.correct_decisions, s.questions],
    ["Correct sources among answers", s.correct_citations, s.answered],
    ["Supported questions answered", s.answered - (s.questions - n - s.correct_abstentions), n],
    ["Unsupported requests declined", s.correct_abstentions, s.questions - n]
  ]) counts.append(el("dt", label), el("dd", count + " / " + total));
  renderCases();
}

async function showReport() {
  try {
    if (!benchmark) {
      const response = await fetch("/benchmark");
      if (!response.ok) throw new Error();
      benchmark = await response.json();
    }
    renderReport();
  } catch {
    $("#set-note").textContent = "Couldn’t load this report. See Methodology for the saved results.";
  }
}
for (const button of all("[data-split]")) {
  button.onclick = () => {
    split = button.dataset.split;
    all("[data-split]").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    showReport();
  };
}
$("#misses").onchange = renderCases;

function route() {
  const report = location.hash === "#evaluation";
  $("#ask-view").hidden = report;
  $("#eval-view").hidden = !report;
  $(report ? "#ask-link" : "#eval-link").removeAttribute("aria-current");
  $(report ? "#eval-link" : "#ask-link").setAttribute("aria-current", "page");
  $("#headline").textContent = report ? "Retrieval evaluation" : "Ask about U.S. mail";
  $("#subtitle").textContent = report ? "Compare four methods on 90 synthetic questions. Replay any case against the live API."
    : "Get a sourced answer and see how Maildesk chose it.";
  document.title = report ? "Evaluation · Maildesk" : "Maildesk · Postal support with source citations";
  window.scrollTo(0,0);
  if (report) showReport();
  else if (pendingCase) {
    input.value = pendingCase.question;
    ask(input.value, pendingCase);
    pendingCase = null;
  }
}
window.addEventListener("hashchange", route);
route();
