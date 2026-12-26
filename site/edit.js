/* The book editor (site/edit.py), in its build only. Every text on the page
   carries data-src: the file it comes from, and either data-lines (lines of
   Markdown) or data-key (a string of site/text.toml). Double-click a text, or
   press the ✎ beside it, to edit its source in place; Ctrl+Enter saves. The
   page reloads, where it was, whenever the server rebuilds. */
(function () {
  "use strict";
  var KEEP = "leangrad-edit-place";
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
    var target = el || topmost();
    sessionStorage.setItem(KEEP, JSON.stringify({ y: scrollY, place: target ? placeOf(target) : null }));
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
    if (open && open.dirty) { // never throw away typing: reload when the editor closes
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

  // ------------------------------------------------------------ finding texts

  var handle = document.createElement("div");
  handle.className = "edit-handle";
  handle.hidden = true;
  handle.innerHTML = '<button type="button" class="edit-pen" title="Edit this text (or double-click it)">✎</button>' +
                     '<button type="button" class="edit-jump" title="Show this text in nvim" hidden>nvim</button>';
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
    if (!el || open) { handle.hidden = true; return; }
    el.classList.add("edit-hover");
    var r = el.getBoundingClientRect();
    handle.hidden = false;
    handle.querySelector(".edit-jump").hidden = !(nvim && el.hasAttribute("data-lines"));
    handle.style.top = (scrollY + r.top) + "px";
    handle.style.left = Math.max(4, scrollX + r.left - handle.offsetWidth - 10) + "px";
  }

  document.addEventListener("mouseover", function (e) {
    if (handle.contains(e.target)) return;
    hover(textAt(e.target));
  });
  document.addEventListener("dblclick", function (e) {
    var el = textAt(e.target);
    if (!el || open) return;
    e.preventDefault();
    getSelection().removeAllRanges();
    edit(el);
  });
  handle.querySelector(".edit-pen").addEventListener("click", function () { if (hovered) edit(hovered); });
  handle.querySelector(".edit-jump").addEventListener("click", function () { if (hovered) jump(hovered); });

  var bar = document.createElement("div");
  bar.className = "edit-status";
  document.body.appendChild(bar);
  function status(text) {
    bar.innerHTML = '<span></span> · <a href="/__rewrite/">Rewrite view</a>';
    bar.firstChild.textContent = text;
  }
  status("Editing: double-click any text");
  fetch("/__edit/status").then(function (r) { return r.json(); }).then(function (s) {
    nvim = s.nvim;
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

  addEventListener("load", restore);
  if (document.readyState === "complete") restore();
})();
