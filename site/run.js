/* Python in the book's pages (site/run.py builds the markup; run-worker.js
   runs the code). A block the page can run (pre[data-run]) gets Run, Edit
   and Reset, and its output below it; a block saved as python/mine/x.py is
   saved there, in the browser, so later programs import the reader's
   version (or the book's, if they haven't run it yet). An exercise
   (.exercise) is code to complete, with Run, Check (its checks, run by
   pytest), Reset and the answer. Edits are kept in the browser. */
const config = JSON.parse(document.getElementById("run-config")?.textContent || "{}");
const T = config.text || {};
const say = (key, values = {}) => (T[key] || key).replace(/\{(\w+)\}/g, (_, k) => values[k] ?? "");
const KEEP = "leangrad-run:";

let worker = null, nextId = 1, running = null; // running: {id, ui}
// The GPU in the page is WebGPU, and Python waits for it with JSPI: both, or no GPU runs.
const GPU = "gpu" in navigator && typeof WebAssembly.Suspending === "function";

function hash(s) { // FNV-1a: an edit's key when the block saves no file
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193) >>> 0;
  return h.toString(16);
}

function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

// ------------------------------------------------------------ the worker

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL("run-worker.js", import.meta.url), { type: "module" });
    worker.onmessage = ({ data: m }) => {
      if (!running || (m.id && m.id !== running.id)) return;
      running.ui.message(m);
      if (m.type === "done") running = null;
    };
    worker.onerror = (e) => {
      if (running) { running.ui.message({ type: "done", unavailable: e.message || "the worker failed" }); running = null; }
    };
  }
  return worker;
}

function stop() {
  if (worker) { worker.terminate(); worker = null; }
  if (running) { running.ui.message({ type: "done", stopped: true }); running = null; }
}

function send(ui, message) {
  if (running) stop(); // one run at a time: a new one interrupts the last
  const id = nextId++;
  running = { id, ui };
  getWorker().postMessage({ ...message, id, data: config.data });
}

// ------------------------------------------------------------ the book's files

const saved = [...document.querySelectorAll("pre[data-file]")]; // in book order
function bookFiles(before) {
  // The book's version of every file saved before this block (the latest of each).
  const files = {};
  for (const pre of saved) {
    if (pre === before || before.compareDocumentPosition(pre) & Node.DOCUMENT_POSITION_FOLLOWING) break;
    files[pre.dataset.file] = original(pre);
  }
  return files;
}
const original = (pre) => pre.querySelector("code").textContent;

// ------------------------------------------------------------ one block or exercise

function editor(code, onRun) {
  const area = el("textarea", { className: "run-editor", value: code, spellcheck: false,
                                autocapitalize: "off", autocomplete: "off" });
  area.setAttribute("autocorrect", "off");
  // As tall as its lines (rows, not a measured height: the chapter may still be hidden).
  const fit = () => { area.rows = Math.max(3, area.value.replace(/\n+$/, "").split("\n").length + 1); };
  area.addEventListener("input", fit);
  area.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      area.setRangeText("    ", area.selectionStart, area.selectionEnd, "end");
      area.dispatchEvent(new Event("input"));
    } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault(); onRun();
    }
  });
  fit();
  return area;
}

function block(pre, exercise) {
  const host = exercise || pre;
  const name = exercise ? exercise.dataset.exercise : null;
  const file = exercise ? exercise.dataset.file : pre.dataset.file;
  const key = KEEP + (name ? "exercise:" + name : file || hash(original(pre)));
  const checks = name && document.querySelector(`.exercise-checks[data-checks="${name}"] code`)?.textContent;
  const answer = name && document.querySelector(`template[data-answer="${name}"]`);
  let area = null;

  const go = el("button", { type: "button", className: "run-go", textContent: say("run") });
  const check = checks ? el("button", { type: "button", className: "run-check", textContent: say("check") }) : null;
  const edit = exercise ? null : el("button", { type: "button", className: "run-edit", textContent: say("edit") });
  const reset = el("button", { type: "button", className: "run-reset", textContent: say("reset"), hidden: true });
  const show = answer ? el("button", { type: "button", className: "run-answer", textContent: say("answer") }) : null;
  const bar = el("div", { className: "run-bar" }, ...[go, check, edit, reset, show].filter(Boolean));
  if (file) bar.append(el("span", { className: "run-file", textContent: "python/" + file }));
  const status = el("p", { className: "run-status" });
  const text = el("pre", { className: "run-text" });
  const results = el("ul", { className: "run-results" });
  const out = el("div", { className: "run-out", hidden: true }, status, text, results);
  out.setAttribute("role", "status");
  out.setAttribute("aria-live", "polite");
  host.after(bar, out);
  [bar, out].forEach((n) => n.addEventListener("dblclick", (e) => e.stopPropagation())); // not the editor's double-click

  const code = () => (area ? area.value : original(pre));
  function openEditor(value) {
    if (area) return;
    area = editor(value, () => go.click());
    area.addEventListener("input", () => { localStorage.setItem(key, area.value); reset.hidden = false; });
    area.addEventListener("dblclick", (e) => e.stopPropagation());
    pre.hidden = true;
    pre.after(area);
    if (edit) edit.hidden = true;
  }
  const kept = localStorage.getItem(key);
  if (exercise || kept !== null) openEditor(kept ?? original(pre));
  if (kept !== null) reset.hidden = false;

  const ui = messages(go, status, text, report, () => (file && !exercise ? " " + say("saved", { file }) : ""));
  function report(list) {
    const passed = list.filter((r) => r.passed).length;
    status.textContent = list.length ? say(passed === list.length ? "all_pass" : "some_pass", { passed, total: list.length }) : "";
    results.replaceChildren(...list.map((r) => el("li", { className: r.passed ? "pass" : "fail" },
      el("span", { className: "run-name", textContent: r.name.replace(/^test_/, "").replace(/_/g, " ") }),
      ...(r.message ? [el("pre", { className: "run-why", textContent: r.message })] : []))));
    results.hidden = !list.length;
  }
  function start(kind) {
    if (running && running.ui === ui) { stop(); return; }
    out.hidden = false;
    text.replaceChildren(); text.hidden = true;
    results.replaceChildren(); results.hidden = true;
    status.textContent = "";
    ui.checking = kind === "check";
    go.textContent = say("stop");
    go.classList.add("is-running");
    send(ui, { type: kind, code: code(), file, args: JSON.parse(pre.dataset.args || "[]"),
               book: bookFiles(host), checks, name });
  }
  go.addEventListener("click", () => start("run"));
  check?.addEventListener("click", () => start("check"));
  edit?.addEventListener("click", () => { openEditor(original(pre)); reset.hidden = false; area.focus(); });
  reset.addEventListener("click", () => {
    localStorage.removeItem(key);
    if (exercise) { area.value = original(pre); area.rows = Math.max(3, area.value.replace(/\n+$/, "").split("\n").length + 1); }
    else if (area) { area.remove(); area = null; pre.hidden = false; edit.hidden = false; }
    reset.hidden = true;
  });
  show?.addEventListener("click", () => {
    const open = document.querySelector(`.exercise-shown[data-answer="${name}"]`);
    if (open) { open.remove(); show.textContent = say("answer"); return; }
    if (!confirm(say("answer_ask"))) return;
    const box = el("div", { className: "exercise-shown" });
    box.dataset.answer = name;
    box.append(answer.content.cloneNode(true));
    out.after(box);
    show.textContent = say("hide_answer");
  });
}

// What a run says back, shown in its output box. `idle` is the Run button's
// label; `after` adds to the status of a run that went well.
function messages(go, status, text, report, after = () => "", idle = say("run")) {
  const ui = {
    message(m) {
      if (m.type === "status") {
        status.textContent = m.text === "loading" ? say("loading") : m.text === "running" ? (ui.checking ? say("checking") : "") : "";
      } else if (m.type === "out") {
        text.hidden = false;
        text.append(m.stream === "err" ? el("span", { className: "err", textContent: m.text }) : m.text);
      } else if (m.type === "done") {
        go.textContent = idle;
        go.classList.remove("is-running");
        if (m.unavailable) status.textContent = say("unavailable", { error: m.unavailable });
        else if (m.stopped) status.textContent = say("stopped");
        else if (m.blank) status.textContent = say("blank", { line: m.blank });
        else if (m.results) report(m.results);
        else if (m.error) status.textContent = m.error;
        else status.textContent = say(m.ok ? "ran" : "failed", { seconds: m.seconds }) + (m.ok ? after() : "");
        if (!text.textContent) text.hidden = true;
      }
    },
  };
  return ui;
}

// A command in the text that runs one of the repository's programs
// (`uv run examples/perceptron.py --no-fuse`): a Run here button after it,
// its output under the paragraph. They all use the GPU.
function command(code) {
  const go = el("button", { type: "button", className: "run-cmd", textContent: say("run_here") });
  code.after(go);
  const status = el("p", { className: "run-status" });
  const text = el("pre", { className: "run-text" });
  const out = el("div", { className: "run-out", hidden: true }, status, text);
  out.setAttribute("role", "status");
  out.setAttribute("aria-live", "polite");
  (code.closest("p, li") || code).after(out);
  [go, out].forEach((n) => n.addEventListener("dblclick", (e) => e.stopPropagation()));
  const ui = messages(go, status, text, null, () => "", say("run_here"));
  go.addEventListener("click", () => {
    if (running && running.ui === ui) { stop(); return; }
    out.hidden = false;
    text.replaceChildren(); text.hidden = true;
    status.textContent = "";
    go.textContent = say("stop");
    go.classList.add("is-running");
    send(ui, { type: "run", path: code.dataset.command, args: JSON.parse(code.dataset.args || "[]"), book: {} });
  });
}

// ------------------------------------------------------------ the page

document.querySelectorAll("pre.hl[data-run]").forEach((pre) => {
  if (pre.hasAttribute("data-gpu") && !GPU) pre.after(el("p", { className: "run-note", textContent: say("gpu") }));
  else block(pre, null);
});
if (GPU) document.querySelectorAll("code[data-command]").forEach(command);
document.querySelectorAll(".exercise").forEach((ex) => block(ex.querySelector("pre"), ex));
document.querySelectorAll(".exercise-checks").forEach((box) => {
  const code = box.querySelector("pre");
  const label = box.querySelector(".exercise-label");
  const toggle = el("button", { type: "button", className: "run-toggle", textContent: say("show_checks") });
  code.hidden = true;
  label.replaceChildren(toggle);
  toggle.addEventListener("click", () => {
    code.hidden = !code.hidden;
    toggle.textContent = say(code.hidden ? "show_checks" : "hide_checks");
  });
});
document.querySelectorAll("pre[data-norun]").forEach((pre) =>
  pre.after(el("p", { className: "run-note", textContent: say(pre.dataset.norun) })));
