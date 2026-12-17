"use strict";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const labels = {
  stream: "Stream Lab", bench: "Benchmarks", classic: "Classic Demo",
  selective: "Selective memory", always_write: "Matched always-write",
  forced: "Gate disabled · same weights", gru: "GRU", transferred: "Transferred GRU",
  frozen_random: "Frozen random GRU", fresh_trainable: "Fresh trainable GRU",
  learned: "Learned adapter", short_context: "Short context", full_context: "Full context",
  oracle_reinsert: "Cue reinserted", one_bit_oracle: "One-bit oracle",
  explicit_signed: "Explicit signed parser", explicit_always_write: "Explicit always-write",
};
const slotColors = ["#ffbe79", "#66ead2", "#b5b4ff"];
const reportCache = new Map();
const state = {
  config: null, page: "stream", pair: null, live: null, side: 0, step: 1,
  mode: "selective", busy: false, version: 0, benchVersion: 0, timer: null,
};

function node(tag, text, className) {
  const value = document.createElement(tag);
  if (text !== undefined) value.textContent = String(text);
  if (className) value.className = className;
  return value;
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status}).`);
  return result;
}

function status(id, text, tone = "") {
  $(id).textContent = text;
  $(id).dataset.tone = tone;
}

function selectOptions(id, options, initial) {
  $(id).replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (initial !== undefined) $(id).value = initial;
}

function showPage(page) {
  state.page = page;
  stopPlayback();
  for (const key of ["stream", "bench", "classic"]) {
    $(`${key}-view`).hidden = key !== page;
  }
  for (const button of all("[data-view]")) {
    if (button.dataset.view === page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  $("breadcrumb").textContent = labels[page];
  document.title = `SONAMIX Studio · ${labels[page]}`;
  $("receipt-link").href = `/api/reports/${page === "bench" ? $("bench-protocol").value : "write-ignore"}`;
  $("receipt-link").hidden = page === "classic";
  if (page === "bench") renderBenchmark();
  if (page === "stream") drawHistory();
}

function selection() {
  return {
    host: $("stream-host").value, split: $("stream-split").value,
    seed: Number($("stream-seed").value), pair: $("stream-pair").valueAsNumber,
  };
}

function metric(id, score) {
  $(id).replaceChildren(document.createTextNode(score ? String(score.correct) : "—"));
  if (score) $(id).append(node("span", ` / ${score.pairs}`));
}

function paintPair(scroll = true) {
  const pair = state.pair;
  for (const key of ["selective", "forced", "explicit"]) {
    metric(`score-${key}`, pair?.summary[key]);
  }
  $("pair-caption").textContent = pair
    ? `Pair ${pair.pair} · ${pair.query_key} route · cue changes at step ${pair.change_step}`
    : "Select a valid pair to inspect its events.";
  $("run-stream").disabled = state.busy || !pair;
  $("download-run").disabled = !state.live;
  for (const button of all("[data-side]")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.side) === state.side));
  }
  for (const button of all("[data-mode]")) {
    const mode = button.dataset.mode;
    button.hidden = mode === "intervention" && !state.live?.traces.intervention;
    button.setAttribute("aria-pressed", String(mode === state.mode));
  }

  const trace = currentTrace();
  const events = pair?.episodes[state.side].events || [];
  const rows = events.map((event, index) => {
    const step = index + 1;
    const frame = trace?.frames[index];
    const row = node("tr");
    row.dataset.step = step;
    const ordinal = node("td");
    const button = node("button", String(step).padStart(2, "0"), "step-button");
    button.type = "button";
    button.setAttribute("aria-label", `Inspect event ${step}`);
    ordinal.append(button);

    const record = node("td", undefined, "event-text");
    const status = node("span", event.signed ? "Signed" : "Draft", `event-badge ${event.signed ? "signed" : ""}`);
    record.append(status);
    if (step === pair.change_step) record.append(node("span", "Pair cue", "event-badge changed"));
    record.append(document.createTextNode(event.text));
    const action = node("td");
    if (frame?.action === "write") action.append(node("span", `${frame.key} → ${frame.direction}`, "action-write"));
    else if (frame?.action === "ignore") action.textContent = "Ignore";
    else if (frame?.action === "skip") action.append(node("span", "Omitted", "action-skip"));
    else action.textContent = "—";
    row.append(ordinal, record, action);
    return row;
  });
  $("event-rows").replaceChildren(...rows);
  paintOutcomes();
  paintStep(scroll);
}

function currentTrace() {
  return state.live?.traces[state.mode]?.[state.side];
}

function valueText(value) {
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
}

function paintStep(scroll) {
  const count = state.pair?.episodes[state.side].events.length || 0;
  $("event-position").textContent = count ? `${state.step} / ${count}` : "—";
  $("event-range").max = Math.max(count, 1);
  $("event-range").value = state.step;
  $("event-range").disabled = !count;
  $("prev-event").disabled = state.step <= 1;
  $("next-event").disabled = !count || state.step >= count;
  $("play-events").disabled = !count;
  $("skip-event").disabled = !state.live || state.busy;
  $("skip-event").textContent = state.mode === "intervention" ? "Restore event" : `Omit event ${state.step}`;
  for (const row of $("event-rows").rows) {
    const selected = Number(row.dataset.step) === state.step;
    row.classList.toggle("active", selected);
    const button = row.querySelector("button");
    if (selected) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  }
  const active = $("event-rows").querySelector(".active");
  if (active && scroll) {
    const viewport = $("timeline-scroll");
    const rowRect = active.getBoundingClientRect();
    const frameRect = viewport.getBoundingClientRect();
    const header = $("timeline-scroll").querySelector("thead").getBoundingClientRect().height;
    if (rowRect.top < frameRect.top + header || rowRect.bottom > frameRect.bottom) {
      viewport.scrollTop += rowRect.top - frameRect.top - viewport.clientHeight / 2 + rowRect.height / 2;
    }
  }
  const frame = currentTrace()?.frames[state.step - 1];
  $("slot-caption").textContent = frame
    ? (frame.action === "skip" ? "Event omitted. Slot state held." : `After event ${state.step} · gate logit ${valueText(frame.gate_logit)}`)
    : "Run the model to inspect slot values.";
  const magnitude = Math.max(1, ...((currentTrace()?.frames || []).flatMap(({slots}) => slots.map(Math.abs))));
  $("slot-bars").replaceChildren(...(state.config?.keys || []).map((key, i) => {
    const row = node("div", undefined, "slot-line");
    row.classList.toggle("queried", state.pair?.query_key === key);
    const name = node("span", key, "slot-name");
    name.style.color = slotColors[i];
    const track = node("div", undefined, "slot-track");
    const value = frame?.slots[i];
    if (value !== undefined) {
      const fill = node("span", undefined, value < 0 ? "slot-fill negative" : "slot-fill");
      const width = 50 * Math.abs(value) / magnitude;
      fill.style.width = `${width}%`;
      fill.style.left = `${value < 0 ? 50 - width : 50}%`;
      track.append(fill);
    }
    row.append(name, track, node("span", value === undefined ? "—" : valueText(value), "mono"));
    return row;
  }));
  drawHistory();
}

function drawHistory() {
  const canvas = $("slot-chart");
  const drawing = canvas.getContext("2d");
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height || !drawing) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  drawing.scale(ratio, ratio);
  const frames = currentTrace()?.frames || [];
  const margin = 8;
  const x = (step) => margin + step * (width - 2 * margin) / Math.max(1, frames.length);
  const peak = Math.max(1, ...frames.flatMap(({slots}) => slots.map(Math.abs)));
  const y = (value) => height / 2 - value * (height / 2 - margin) / peak;
  const line = (x1, y1, x2, y2, color) => {
    drawing.beginPath();
    drawing.strokeStyle = color;
    drawing.moveTo(x1, y1);
    drawing.lineTo(x2, y2);
    drawing.stroke();
  };
  for (const mark of [-peak, 0, peak]) line(margin, y(mark), width - margin, y(mark), "#26374a");
  if (!frames.length) return;
  line(x(state.step), margin, x(state.step), height - margin, "#638198");
  slotColors.forEach((color, i) => {
    drawing.beginPath();
    drawing.lineWidth = state.pair?.query_key === state.config.keys[i] ? 2 : 1.25;
    drawing.strokeStyle = color;
    drawing.moveTo(x(0), y(0));
    frames.forEach((frame, index) => {
      const before = index ? frames[index - 1].slots[i] : 0;
      drawing.lineTo(x(index + 1), y(before));
      drawing.lineTo(x(index + 1), y(frame.slots[i]));
    });
    drawing.stroke();
    drawing.beginPath();
    drawing.fillStyle = color;
    drawing.arc(x(state.step), y(frames[state.step - 1].slots[i]), 2.6, 0, 2 * Math.PI);
    drawing.fill();
  });
}

function paintOutcomes() {
  const pair = state.pair;
  const actual = state.live?.traces[state.mode];
  $("decision-caption").textContent = actual ? "Live forced-choice logits" : "Saved receipt";
  $("pair-outcomes").replaceChildren(...(pair?.episodes || []).map(({expected}, index) => {
    const on = actual?.[index].on ?? pair.saved[state.mode]?.[index] ?? "—";
    const card = node("div", undefined, "outcome");
    card.classList.toggle("selected", state.side === index);
    card.append(node("small", `Expected ${expected}`),
                node("strong", on, on === expected ? "correct" : "incorrect"));
    if (actual) card.append(node("small", `Hook off: ${actual[index].off}`));
    return card;
  }));
  let audit = "Live replay checks saved decisions and hook removal.";
  if (actual && state.mode === "intervention") {
    audit = `Event ${state.live.skip} omitted in both streams. Host digest and hook removal verified.`;
  } else if (actual) {
    audit = `Receipt matched · exact hook removal · logit error ${state.live.audit.max_abs_logit_error.toExponential(1)}`;
  }
  $("decision-audit").textContent = audit;
}

function goToStep(step, scroll = true) {
  const last = state.pair?.episodes[state.side].events.length;
  if (!last) return;
  state.step = Math.min(last, Math.max(1, step));
  paintStep(scroll);
}

function stopPlayback() {
  clearInterval(state.timer);
  state.timer = null;
  $("play-events").textContent = "Play";
}

function togglePlayback() {
  if (state.timer) return stopPlayback();
  const last = state.pair?.episodes[state.side].events.length;
  if (!last) return;
  if (last === state.step) goToStep(1);
  $("play-events").textContent = "Pause";
  state.timer = setInterval(() => {
    goToStep(state.step + 1);
    if (state.step === last) stopPlayback();
  }, 570);
}

async function previewPair() {
  stopPlayback();
  const version = ++state.version;
  state.pair = null;
  state.live = null;
  state.mode = "selective";
  state.step = 1;
  paintPair(false);
  if (!$("stream-form").checkValidity()) {
    status("stream-status", "Enter a valid pair number.", "error");
    return;
  }
  status("stream-status", "Loading saved pair…");
  try {
    const params = new URLSearchParams(selection());
    const result = await api(`/api/pair?${params}`);
    if (version !== state.version) return;
    state.pair = result;
    state.step = result.change_step;
    status("stream-status", "Saved pair loaded. Run live to compare slot updates.");
    paintPair();
  } catch (error) {
    if (version === state.version) status("stream-status", error.message, "error");
  }
}

async function runPair(skip) {
  if (state.busy || !state.pair || !$("stream-form").reportValidity()) return;
  stopPlayback();
  const request = selection();
  if (skip !== undefined) request.skip = skip;
  state.busy = true;
  for (const control of $("stream-form").elements) control.disabled = true;
  $("skip-event").disabled = true;
  status("stream-status", skip ? `Testing omission of event ${skip} in both streams…`
    : "Running both streams on the local host. The first model load may take a moment…");
  try {
    state.live = await api("/api/trace", request);
    state.pair = state.live;
    state.mode = skip === undefined ? "selective" : "intervention";
    state.step = skip ?? state.pair.change_step;
    status("stream-status", skip ? `Intervention complete. Event ${skip} was omitted from both streams.`
      : "Live run complete. Both write policies matched the saved receipt.", "ok");
  } catch (error) {
    status("stream-status", error.message, "error");
  } finally {
    for (const control of $("stream-form").elements) control.disabled = false;
    state.busy = false;
    paintPair();
  }
}

function exportRun() {
  if (!state.live) return;
  const body = new Blob([JSON.stringify(state.live, null, 2) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(body);
  const link = node("a");
  link.href = url;
  link.download = `sonamix-${state.live.host}-${state.live.split}-pair-${state.live.pair}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function details(id, entries) {
  $(id).replaceChildren(...entries.map(([label, value]) => {
    const group = node("div");
    group.append(node("dt", label), node("dd", value));
    return group;
  }));
}

function chart(entries) {
  $("score-chart").replaceChildren(...entries.map(([name, score, isControl]) => {
    const row = node("div", undefined, `score-line${isControl ? " control" : ""}`);
    const track = node("div", undefined, "score-track");
    track.setAttribute("aria-hidden", "true");
    const fill = node("div", undefined, "score-fill");
    fill.style.width = `${100 * score.both_correct / score.pairs}%`;
    track.append(fill);
    row.append(node("span", labels[name] || name), track, node("span", `${score.both_correct}/${score.pairs}`, "mono"));
    return row;
  }));
}

async function renderBenchmark() {
  const version = ++state.benchVersion;
  const name = $("bench-protocol").value;
  const host = $("bench-host").value;
  const seed = Number($("bench-seed").value);
  const split = $("bench-split").value;
  const isStream = name === "write-ignore";
  $("bench-split-label").hidden = !isStream;
  const path = `/api/reports/${name}`;
  $("download-report").href = path;
  $("download-report").download = `${name}-report.json`;
  $("receipt-link").href = path;
  status("bench-status", "Loading saved results…");
  try {
    if (!reportCache.has(name)) reportCache.set(name, await api(path));
    if (version !== state.benchVersion) return;
    const report = reportCache.get(name);
    const run = report.runs[host];
    const pick = (arm) => run.arms[arm].find((trial) => trial.seed === seed);
    const baseline = isStream ? run.baselines[split] : run.baselines;
    const entries = Object.keys(run.arms).map((arm) => {
      const trial = pick(arm);
      const score = isStream ? trial[split].memory : trial.curve[Math.max(...Object.keys(trial.curve))];
      return [arm, score, false];
    });
    if (isStream) entries.push(["forced", pick("selective")[split].forced_write, true]);
    entries.push(...Object.entries(baseline).map(([key, stats]) => [key, stats, true]));
    chart(entries);
    if (isStream) {
      const decoder = pick("selective")[split].decoder;
      const events = decoder.signed_total + decoder.draft_total;
      $("bench-detail-title").textContent = "Event decoding";
      $("bench-detail-caption").textContent = "Selective adapter diagnostics";
      details("bench-details", [
        ["Addresses correct", `${decoder.address_correct} / ${events}`],
        ["Directions correct", `${decoder.value_correct} / ${events}`],
        ["Signed accepted", `${decoder.signed_accepted} / ${decoder.signed_total}`],
        ["Drafts ignored", `${decoder.drafts_ignored} / ${decoder.draft_total}`],
        ["Carried state", `${pick("selective").persistent_state_bytes} bytes`],
      ]);
    } else {
      $("bench-detail-title").textContent = "Live hook audit";
      $("bench-detail-caption").textContent = "Recorded checks for the selected seed";
      const checks = Object.keys(run.arms).map((arm) => [labels[arm],
        `${pick(arm).live_hook_rows} rows · error ${pick(arm).live_max_abs_error.toExponential(1)}`]);
      details("bench-details", [["Host tensor digest", run.host_tensor_sha256], ...checks]);
    }
    status("bench-status", `Saved results · seed ${seed}`);
  } catch (error) {
    if (version === state.benchVersion) status("bench-status", error.message, "error");
  }
}

async function runClassic(event) {
  event.preventDefault();
  const controls = $("classic-form").elements;
  const request = Object.fromEntries(new FormData($("classic-form")));
  for (const control of controls) control.disabled = true;
  status("classic-status", "Running the forced-choice prompt on the local host…");
  try {
    const demo = await api("/api/classic", request);
    details("classic-inputs", [["Earlier cue", demo.events[0]], ["Current prompt", demo.prompt],
                              ["Expected", demo.expected]]);
    const logits = (values) => `left ${valueText(values[0])} · right ${valueText(values[1])}`;
    details("classic-results", [["Adapter off", demo.off], ["Adapter on", demo.on],
                               ["Logits off", logits(demo.logits_off)], ["Logits on", logits(demo.logits_on)]]);
    status("classic-status", "Live run complete. Removing the hook restored the original logits.", "ok");
  } catch (error) {
    status("classic-status", error.message, "error");
  } finally {
    for (const control of controls) control.disabled = false;
  }
}

function connectControls() {
  for (const button of all("[data-view]")) button.addEventListener("click", () => showPage(button.dataset.view));
  for (const control of [$("stream-host"), $("stream-split"), $("stream-seed"), $("stream-pair")]) {
    control.addEventListener("change", previewPair);
  }
  $("stream-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const current = selection();
    if (!state.pair || Object.entries(current).some(([key, value]) => value !== state.pair[key])) {
      await previewPair();
    }
    await runPair();
  });
  $("event-rows").addEventListener("click", (event) => {
    const row = event.target.closest("[data-step]");
    if (row) goToStep(Number(row.dataset.step));
  });
  $("event-range").addEventListener("input", (event) => goToStep(Number(event.target.value)));
  $("prev-event").addEventListener("click", () => goToStep(state.step - 1));
  $("next-event").addEventListener("click", () => goToStep(state.step + 1));
  $("play-events").addEventListener("click", togglePlayback);
  $("download-run").addEventListener("click", exportRun);
  $("skip-event").addEventListener("click", () => {
    if (state.mode === "intervention") {
      state.mode = "selective";
      paintPair();
    } else runPair(state.step);
  });
  for (const button of all("[data-side]")) button.addEventListener("click", () => {
    state.side = Number(button.dataset.side);
    paintPair();
  });
  for (const button of all("[data-mode]")) button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    paintPair();
  });
  $("bench-form").addEventListener("change", renderBenchmark);
  $("bench-form").addEventListener("submit", (event) => event.preventDefault());
  $("classic-form").addEventListener("submit", runClassic);
  new ResizeObserver(drawHistory).observe($("slot-chart"));
}

async function boot() {
  try {
    state.config = await api("/api/config");
    const hosts = state.config.hosts.map(({id, label}) => [id, label]);
    for (const id of ["stream-host", "bench-host", "classic-host"]) selectOptions(id, hosts, "smol");
    const seeds = state.config.seeds.map((seed) => [seed, seed]);
    for (const id of ["stream-seed", "bench-seed"]) selectOptions(id, seeds, "7");
    selectOptions("bench-protocol", Object.entries(state.config.reports), "write-ignore");
    $("stream-pair").max = state.config.splits.stress.pairs;
    connectControls();
    await previewPair();
    if (new URLSearchParams(location.search).get("run") === "1") await runPair();
  } catch (error) {
    $("startup-error").hidden = false;
    $("startup-error").textContent = `Unable to load the local Studio: ${error.message}`;
  }
}

boot();
