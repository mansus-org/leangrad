/* The book editor (site/edit.py), in its build only. Every text on the page
   carries data-src: the file it comes from, and either data-lines (lines of
   Markdown) or data-key (a string of site/text.toml). Double-click a text, or
   press the ✎ beside it, to edit its source in place; Ctrl+Enter saves. The
   page reloads, where it was, whenever the server rebuilds. */
(function () {
  "use strict";
  var KEEP = "leangrad-edit-place";
  var FIGURE = "leangrad-edit-figure"; // a figure panel to open again after a reload
  var figure = null; // the figure panel that is open: {name, el, panel, old, file, lines, dirty}
  var open = null; // the editor that is open: {el, box, dirty}
  var pendingReload = false;
  var nvim = false;

  // ------------------------------------------------------------ reloading where we were

  function placeOf(el) {
    var range = (el.getAttribute("data-lines") || "").split("-");
    return { file: el.getAttribute("data-src"), line: +range[0] || 0, key: el.getAttribute("data-key"),
             top: el.getBoundingClientRect().top };
  }

  function topmost() { // the first text in view, to come back to after a reload
    var all = document.querySelectorAll("[data-lines], [data-key]");
    for (var i = 0; i < all.length; i++) {
      var r = all[i].getBoundingClientRect();
      if (r.height && r.bottom > 0) return all[i];
    }
    return null;
  }

  function reload(el) {
    var target = el || (figure && figure.el) || topmost();
    sessionStorage.setItem(KEEP, JSON.stringify({ y: scrollY, place: target ? placeOf(target) : null }));
    if (figure) sessionStorage.setItem(FIGURE, figure.name); // the panel opens again after the reload
    location.reload();
  }

  function restore() {
    var saved = sessionStorage.getItem(KEEP);
    if (!saved) return;
    sessionStorage.removeItem(KEEP);
    saved = JSON.parse(saved);
    var p = saved.place, best = null;
    if (p && p.key) {
      best = document.querySelector('[data-key="' + p.key + '"]');
    } else if (p) {
      var all = document.querySelectorAll('[data-src="' + p.file + '"][data-lines]');
      for (var i = 0; i < all.length; i++) { // the text that holds the line now, or the next one
        var r = all[i].getAttribute("data-lines").split("-");
        if (!all[i].getBoundingClientRect().height) continue;
        if (+r[1] >= p.line) { best = all[i]; break; }
      }
    }
    if (best) scrollTo(0, scrollY + best.getBoundingClientRect().top - p.top);
    else scrollTo(0, saved.y);
  }

  function changed() {
    if (figure && figure.dirty) {
      pendingReload = true;
      figureNote("The book changed on disk. It reloads when you save or close this.");
    } else if (open && open.dirty) { // never throw away typing: reload when the editor closes
      pendingReload = true;
      say(open.box, "The book changed on disk. It reloads when you save or cancel.");
    } else {
      reload(open && open.el);
    }
  }

  var seen = null;
  var events = new EventSource("/__edit/events");
  events.addEventListener("version", function (e) {
    var v = String(JSON.parse(e.data).version);
    if (seen === null) seen = v;
    else if (v !== seen) { seen = v; changed(); }
  });

  // ------------------------------------------------------------ the editor

  function source(el) {
    var q = "file=" + encodeURIComponent(el.getAttribute("data-src"));
    q += el.hasAttribute("data-key") ? "&key=" + encodeURIComponent(el.getAttribute("data-key"))
                                     : "&lines=" + el.getAttribute("data-lines");
    return fetch("/__edit/source?" + q).then(function (r) { return r.json(); });
  }

  function say(box, text, isError) {
    var note = box.querySelector(".edit-note");
    note.textContent = text;
    note.classList.toggle("edit-error", !!isError);
  }

  function inPlace(el) { // a block of Markdown is edited where it stands; a short string, in a box below it
    return el.hasAttribute("data-lines") && /^(DIV|FIGURE|P)$/.test(el.tagName) && !el.closest("a, h2, h3");
  }

  function edit(el) {
    if (open) { open.box.querySelector("textarea").focus(); return; }
    source(el).then(function (data) {
      if (data.error) { alert(data.error); return; }
      var box = document.createElement("div");
      box.className = "edit-box" + (inPlace(el) ? "" : " edit-pop") + (el.querySelector("pre") ? " edit-code" : "");
      box.innerHTML = '<textarea spellcheck="true" aria-label="Source of this text"></textarea>' +
        '<div class="edit-bar"><button type="button" class="edit-save">Save</button>' +
        '<button type="button" class="edit-cancel">Cancel</button>' +
        (nvim && el.hasAttribute("data-lines") ? '<button type="button" class="edit-nvim">nvim</button>' : "") +
        '<span class="edit-note">' + where(el) + " · Ctrl+Enter saves, Esc cancels</span></div>";
      var area = box.querySelector("textarea");
      area.value = data.text;
      open = { el: el, box: box, dirty: false, old: data.text };
      if (inPlace(el)) {
        el.parentNode.insertBefore(box, el);
        el.hidden = true;
      } else {
        document.body.appendChild(box);
        var r = el.getBoundingClientRect();
        box.style.top = (scrollY + r.bottom + 8) + "px";
        box.style.left = Math.max(8, Math.min(scrollX + r.left, innerWidth - box.offsetWidth - 8)) + "px";
      }
      grow(area);
      area.addEventListener("input", function () { open.dirty = area.value !== open.old; grow(area); });
      area.addEventListener("keydown", function (e) {
        if (e.key === "Escape") { e.preventDefault(); close(); }
        if ((e.ctrlKey || e.metaKey) && (e.key === "Enter" || e.key === "s")) { e.preventDefault(); save(); }
      });
      box.querySelector(".edit-save").addEventListener("click", save);
      box.querySelector(".edit-cancel").addEventListener("click", close);
      var n = box.querySelector(".edit-nvim");
      if (n) n.addEventListener("click", function () { jump(el); });
      area.focus();
      area.setSelectionRange(area.value.length, area.value.length);
    });
  }

  function where(el) {
    return el.getAttribute("data-src") + (el.hasAttribute("data-key") ? " · " + el.getAttribute("data-key")
                                                                       : ":" + el.getAttribute("data-lines"));
  }

  function grow(area) {
    area.style.height = "auto";
    area.style.height = (area.scrollHeight + 4) + "px";
  }

  function close() {
    if (!open) return;
    if (open.dirty && !confirm("Throw away your changes to this text?")) return;
    open.box.remove();
    open.el.hidden = false;
    var el = open.el;
    open = null;
    if (pendingReload) reload(el);
  }

  function save() {
    var el = open.el, box = open.box, area = box.querySelector("textarea");
    if (!open.dirty) { open.dirty = false; close(); return; }
    var body = { file: el.getAttribute("data-src"), old: open.old, text: area.value };
    if (el.hasAttribute("data-key")) body.key = el.getAttribute("data-key");
    else body.lines = el.getAttribute("data-lines");
    say(box, "Saving and rebuilding…");
    box.querySelectorAll("button").forEach(function (b) { b.disabled = true; });
    fetch("/__edit/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) { return r.json().then(function (d) { return [r.status, d]; }); })
      .then(function (res) {
        var status = res[0], d = res[1];
        if (status === 200) {
          if (d.error) say(box, "Saved, but the site didn't build: " + d.error, true);
          seen = String(d.version); // this rebuild is ours: don't reload twice
          open.dirty = false;
          reload(el);
          return;
        }
        box.querySelectorAll("button").forEach(function (b) { b.disabled = false; });
        say(box, d.error + (status === 409 ? ". Copy your text if you need it, then cancel to reload." : ""), true);
        if (status === 409) pendingReload = true;
      });
  }

  function jump(el) {
    var line = +(el.getAttribute("data-lines") || "1").split("-")[0];
    fetch("/__edit/nvim", { method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ file: el.getAttribute("data-src"), line: line }) })
      .then(function (r) { return r.json(); })
      .then(function (d) { if (d.error) alert(d.error); });
  }

  // ------------------------------------------------------------ figures

  function post(path, body) {
    return fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) { return r.json().then(function (d) { d.status = r.status; return d; }); });
  }

  function blockOf(el) { // a top-level block of a chapter's text (the only places a figure can go)
    return el && el.hasAttribute("data-lines") && /^docs\/\d\d-/.test(el.getAttribute("data-src") || "") &&
      el.parentElement && el.parentElement.classList.contains("view") ? el : null;
  }
  function blocks(el) {
    return Array.prototype.filter.call(el.parentElement.children, function (b) { return !!blockOf(b); });
  }

  function moveFigure(fig, target, where) {
    var line = +fig.getAttribute("data-lines").split("-")[0];
    status("Moving the figure…");
    post("/__figure/move", { file: fig.getAttribute("data-src"), name: fig.getAttribute("data-figure"), line: line,
                             target: target.getAttribute("data-lines"), where: where })
      .then(function (d) { if (d.status !== 200) { alert(d.error); status("Editing"); } else reload(fig); });
  }

  function step(fig, by) {
    var all = blocks(fig), i = all.indexOf(fig), next = all[i + by];
    if (next) moveFigure(fig, next, by < 0 ? "before" : "after");
  }

  function newFigure(el) {
    var name = prompt("The new figure's name (lowercase letters, digits and hyphens; the chapter's number is added):", "");
    if (!name) return;
    var caption = prompt("Its caption:", "") || "";
    status("Starting the figure…");
    post("/__figure/new", { file: el.getAttribute("data-src"), after: el.getAttribute("data-lines"), name: name, caption: caption })
      .then(function (d) {
        if (d.status !== 200) { alert(d.error); status("Editing"); return; }
        sessionStorage.setItem(FIGURE, d.name);
        reload(el);
      });
  }

  // Dragging a figure by its handle: a line shows where it would go.
  var dragged = null, mark = document.createElement("div");
  mark.className = "edit-drop";
  mark.hidden = true;
  document.body.appendChild(mark);
  document.addEventListener("dragstart", function (e) { // the handle's ⠿, made further down
    if (!e.target.closest || !e.target.closest(".edit-drag")) return;
    dragged = hovered;
    e.dataTransfer.setData("text/plain", dragged.getAttribute("data-figure"));
    e.dataTransfer.effectAllowed = "move";
  });
  function dropAt(e) {
    var target = blockOf(e.target.closest ? e.target.closest("[data-lines]") : null);
    if (!dragged || !target || target === dragged || target.parentElement !== dragged.parentElement) return null;
    var r = target.getBoundingClientRect();
    return { target: target, where: e.clientY < r.top + r.height / 2 ? "before" : "after", rect: r };
  }
  document.addEventListener("dragover", function (e) {
    var at = dropAt(e);
    if (!at) { mark.hidden = true; return; }
    e.preventDefault();
    mark.hidden = false;
    mark.style.left = (scrollX + at.rect.left) + "px";
    mark.style.width = at.rect.width + "px";
    mark.style.top = (scrollY + (at.where === "before" ? at.rect.top - 10 : at.rect.bottom + 6)) + "px";
  });
  document.addEventListener("drop", function (e) {
    var at = dropAt(e);
    mark.hidden = true;
    if (!at) return;
    e.preventDefault();
    moveFigure(dragged, at.target, at.where);
  });
  document.addEventListener("dragend", function () { mark.hidden = true; dragged = null; });

  // The figure panel: the function beside its drawing; Ctrl+S saves and redraws.
  function figureNote(text, isError) {
    if (!figure) return;
    var n = figure.panel.querySelector(".fig-note");
    n.textContent = text;
    n.classList.toggle("edit-error", !!isError);
  }

  function openFigure(name) {
    if (figure) return;
    var el = document.querySelector('[data-figure="' + name + '"]');
    Promise.all([
      fetch("/__figure/source?name=" + encodeURIComponent(name)).then(function (r) { return r.json(); }),
      el ? fetch("/__edit/source?file=" + encodeURIComponent(el.getAttribute("data-src")) + "&lines=" + el.getAttribute("data-lines"))
             .then(function (r) { return r.json(); }) : Promise.resolve({ text: "" })
    ]).then(function (res) {
      var d = res[0], marker = res[1].text || "";
      if (d.error) { alert(d.error); return; }
      var panel = document.createElement("div");
      panel.className = "fig-panel";
      panel.setAttribute("role", "dialog");
      panel.setAttribute("aria-label", "Figure " + name);
      var label = el ? el.querySelector(".fig-label").textContent : name;
      panel.innerHTML = '<div class="fig-head"><strong></strong> <code class="fig-where"></code>' +
        '<span class="fig-buttons"><button type="button" class="fig-save">Save and redraw</button>' +
        (nvim ? '<button type="button" class="fig-nvim">nvim</button>' : "") +
        '<button type="button" class="fig-close">Close</button></span></div>' +
        '<label class="fig-caption"><span>Caption</span><input type="text"></label>' +
        '<div class="fig-body"><textarea class="fig-code" spellcheck="false" aria-label="The Python function that draws the figure"></textarea>' +
        '<div class="fig-view"><div class="fig fig-drawing"></div><pre class="fig-error" hidden></pre></div></div>' +
        '<p class="fig-foot"><span class="fig-note">Ctrl+S saves and redraws · Esc closes · Tab indents</span></p>';
      panel.querySelector("strong").textContent = label + " · " + name;
      panel.querySelector(".fig-where").textContent = d.file + ":" + d.lines;
      var m = /^<!-- figure: \S+ \| (.*) -->$/.exec(marker);
      var caption = panel.querySelector(".fig-caption input");
      caption.value = m ? m[1] : "";
      var code = panel.querySelector(".fig-code");
      code.value = d.text;
      panel.querySelector(".fig-drawing").innerHTML = d.svg;
      document.body.appendChild(panel);
      document.documentElement.classList.add("fig-open");
      figure = { name: name, el: el, panel: panel, old: d.text, file: d.file, lines: d.lines, dirty: false,
                 marker: marker, captionOld: caption.value };
      handle.hidden = true;
      code.addEventListener("input", function () { figure.dirty = code.value !== figure.old || caption.value !== figure.captionOld; });
      caption.addEventListener("input", function () { figure.dirty = code.value !== figure.old || caption.value !== figure.captionOld; });
      panel.addEventListener("keydown", function (e) {
        if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); saveFigure(); }
        else if (e.key === "Escape") { e.preventDefault(); closeFigure(); }
        else if (e.key === "Tab" && e.target === code) { // four spaces, as the modules are written
          e.preventDefault();
          var a = code.selectionStart;
          code.setRangeText("    ", a, code.selectionEnd, "end");
          code.dispatchEvent(new Event("input"));
        }
      });
      panel.querySelector(".fig-save").addEventListener("click", saveFigure);
      panel.querySelector(".fig-close").addEventListener("click", closeFigure);
      var nv = panel.querySelector(".fig-nvim");
      if (nv) nv.addEventListener("click", function () {
        post("/__edit/nvim", { file: figure.file, line: +figure.lines.split("-")[0] }).then(function (r) { if (r.error) alert(r.error); });
      });
      code.focus();
    });
  }

  function saveFigure() {
    var f = figure, code = f.panel.querySelector(".fig-code"), caption = f.panel.querySelector(".fig-caption input");
    var captionChanged = caption.value.trim() !== f.captionOld.trim() && f.el;
    figureNote("Drawing…");
    var drawn = code.value === f.old ? Promise.resolve(null) :
      post("/__figure/save", { name: f.name, file: f.file, lines: f.lines, old: f.old, text: code.value });
    drawn.then(function (d) {
      if (d) {
        var err = f.panel.querySelector(".fig-error");
        if (d.status !== 200) { figureNote(d.error, true); return Promise.reject(); }
        if (d.lines) { f.old = d.text; f.lines = d.lines; f.panel.querySelector(".fig-where").textContent = d.file + ":" + d.lines; }
        else f.old = code.value;
        err.hidden = !d.error;
        err.textContent = d.error || "";
        if (d.svg && !d.error) f.panel.querySelector(".fig-drawing").innerHTML = d.svg;
        figureNote(d.error ? "Saved, but it didn't draw: see below." : "Drawn in " + d.seconds + " s. The page catches up behind.", !!d.error);
      }
      if (!captionChanged) return null;
      var marker = "<!-- figure: " + f.name + " | " + caption.value.trim() + " -->";
      return post("/__edit/save", { file: f.el.getAttribute("data-src"), lines: f.el.getAttribute("data-lines"), old: f.marker, text: marker });
    }).then(function (d) {
      f.dirty = code.value !== f.old;
      if (d && d.status === 200) { f.captionOld = caption.value; f.dirty = false; reload(f.el); }
      else if (d) figureNote(d.error, true);
    }, function () { /* shown already */ });
  }

  function closeFigure() {
    if (!figure) return;
    if (figure.dirty && !confirm("Throw away your changes to this figure?")) return;
    figure.panel.remove();
    document.documentElement.classList.remove("fig-open");
    var el = figure.el;
    figure = null;
    sessionStorage.removeItem(FIGURE);
    if (pendingReload) reload(el);
  }

  // ------------------------------------------------------------ finding texts

  var handle = document.createElement("div");
  handle.className = "edit-handle";
  handle.hidden = true;
  handle.innerHTML = '<button type="button" class="edit-pen" title="Edit this text (or double-click it)">✎</button>' +
                     '<button type="button" class="edit-jump" title="Show this text in nvim" hidden>nvim</button>' +
                     '<button type="button" class="edit-code" title="The Python function that draws this figure (or double-click it)" hidden>code</button>' +
                     '<button type="button" class="edit-up" title="Move this figure above the text before it" hidden>↑</button>' +
                     '<button type="button" class="edit-drag" title="Drag this figure to another place in the chapter" draggable="true" hidden>⠿</button>' +
                     '<button type="button" class="edit-down" title="Move this figure below the text after it" hidden>↓</button>' +
                     '<button type="button" class="edit-add" title="Start a new figure after this text" hidden>+ figure</button>';
  document.body.appendChild(handle);
  var hovered = null;

  function textAt(node) {
    var el = node && node.closest ? node.closest("[data-src]") : null;
    return el && !el.closest(".edit-box") ? el : null;
  }

  function hover(el) {
    if (hovered === el) return;
    if (hovered) hovered.classList.remove("edit-hover");
    hovered = el;
    if (!el || open || figure) { handle.hidden = true; return; }
    el.classList.add("edit-hover");
    var r = el.getBoundingClientRect();
    handle.hidden = false;
    var isFigure = el.hasAttribute("data-figure"), inChapter = !!blockOf(el);
    handle.querySelector(".edit-jump").hidden = !(nvim && el.hasAttribute("data-lines"));
    handle.querySelector(".edit-pen").hidden = isFigure;
    ["edit-code", "edit-up", "edit-drag", "edit-down"].forEach(function (c) { handle.querySelector("." + c).hidden = !isFigure; });
    handle.querySelector(".edit-add").hidden = !inChapter;
    handle.style.top = (scrollY + r.top) + "px";
    handle.style.left = Math.max(4, scrollX + r.left - handle.offsetWidth - 10) + "px";
  }

  document.addEventListener("mouseover", function (e) {
    if (handle.contains(e.target)) return;
    hover(textAt(e.target));
  });
  document.addEventListener("dblclick", function (e) {
    var el = textAt(e.target);
    if (!el || open || figure) return;
    e.preventDefault();
    getSelection().removeAllRanges();
    if (el.hasAttribute("data-figure")) openFigure(el.getAttribute("data-figure"));
    else edit(el);
  });
  handle.querySelector(".edit-pen").addEventListener("click", function () { if (hovered) edit(hovered); });
  handle.querySelector(".edit-code").addEventListener("click", function () { if (hovered) openFigure(hovered.getAttribute("data-figure")); });
  handle.querySelector(".edit-up").addEventListener("click", function () { if (hovered) step(hovered, -1); });
  handle.querySelector(".edit-down").addEventListener("click", function () { if (hovered) step(hovered, 1); });
  handle.querySelector(".edit-add").addEventListener("click", function () { if (hovered) newFigure(hovered); });
  handle.querySelector(".edit-jump").addEventListener("click", function () { if (hovered) jump(hovered); });

  var bar = document.createElement("div");
  bar.className = "edit-status";
  document.body.appendChild(bar);
  var signOut = "";
  function status(text) {
    bar.innerHTML = '<span></span> · <a href="/__rewrite/">Rewrite view</a>' + signOut;
    bar.firstChild.textContent = text;
  }
  status("Editing: double-click any text");
  fetch("/__edit/status").then(function (r) {
    if (r.status === 401) { location.href = "/__auth/login"; throw new Error("signed out"); }
    return r.json();
  }).then(function (s) {
    nvim = s.nvim;
    if (s.online) { // online: each save is a commit
      signOut = ' · <a href="/__auth/logout">Sign out</a>';
      status("Editing as " + s.login + ": every save is a commit to " + s.branch);
      return;
    }
    status("Editing: double-click any text" + (s.nvim ? " · nvim connected" : ""));
    if (s.error) { status("The last build failed: " + s.error); bar.classList.add("edit-error"); }
  });

  // ------------------------------------------------------------ the rewrite's progress, on the book

  function meter(done, changed) {
    return '<span class="rw-fill rw-done" style="width:' + (done * 100) + '%"></span>' +
           '<span class="rw-fill rw-changed" style="width:' + (changed * 100) + '%"></span>';
  }
  function percent(x) { return Math.round(x * 100) + "%"; }
  fetch("/__rewrite/progress").then(function (r) { return r.json(); }).then(function (book) {
    book.chapters.forEach(function (c) {
      var row = document.querySelector('.toc a[href="#ch-' + c.number + '"]');
      if (row) { // the contents: a bar under each chapter
        var m = document.createElement("a");
        m.className = "rw-row";
        m.href = "/__rewrite/#" + c.number + "/0";
        m.title = "Rewrite chapter " + c.number + ": " + percent(c.done) + " done";
        m.innerHTML = '<span class="rw-bar">' + meter(c.done, c.changed) + "</span><span>" + percent(c.done) + "</span>";
        row.parentNode.appendChild(m);
      }
      var view = document.getElementById("ch-" + c.number);
      var head = view && view.querySelector(".chapter-head");
      if (!head) return;
      var sections = document.createElement("div"); // the chapter: a bar of its sections
      sections.className = "rw-chapter";
      sections.innerHTML = '<p>Rewrite: ' + percent(c.done) + " done" +
        (c.changed > 0.005 ? ", " + percent(c.changed) + " edited" : "") + "</p>" +
        '<div class="rw-bar rw-bar--sections">' + c.sections.map(function (s) {
          var state = s.done ? "done" : s.changed ? "changed" : "todo";
          return '<a class="rw-seg rw-' + state + '" style="flex-grow:' + Math.max(s.words, 20) + '" href="/__rewrite/#' +
            c.number + "/" + s.index + '" title="' + s.heading.replace(/"/g, "&quot;") + " · " +
            (s.done ? "done" : s.changed ? "edited" : "not started") + '"></a>';
        }).join("") + "</div>";
      head.parentNode.insertBefore(sections, head.nextSibling);
      c.sections.forEach(function (s) { // and each section's heading: a way into the rewrite view
        if (!s.slug) return;
        var h = view.querySelector('[data-src="docs/' + c.file + '"][data-lines^="' + s.first + '-"] h2');
        if (!h) return;
        var link = document.createElement("a");
        link.className = "rw-link";
        link.href = "/__rewrite/#" + c.number + "/" + s.index;
        link.textContent = (s.done ? "Done" : s.changed ? "Edited" : "Rewrite") + " ⇆";
        link.title = "Rewrite this section beside the original";
        h.appendChild(link);
      });
    });
  });

  addEventListener("load", function () {
    restore();
    var again = sessionStorage.getItem(FIGURE);
    if (again) { sessionStorage.removeItem(FIGURE); openFigure(again); }
  });
})();
