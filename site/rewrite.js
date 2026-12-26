/* The rewrite view of the book editor (site/edit.py, site/rewrite.py): one
   section at a time, your Markdown on the right, the same section as it was
   on the left, and each chapter's progress. The address names the section:
   #28/3 is chapter 28's fourth section (0 is the text under the title). */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var book = null;      // /__rewrite/progress
  var sec = null;       // /__rewrite/section: the section open
  var against = localStorage.getItem("leangrad-rewrite-against") || "original";
  var oldMode = "text", newMode = "source";
  var editor = $("editor");

  function api(path, body) {
    var opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
    return fetch(path, opts).then(function (r) {
      return r.json().then(function (d) { d.status = r.status; return d; });
    });
  }
  function dirty() { return sec && editor.value !== sec.flow; } // the editor holds each paragraph on one line
  function note(text, isError) { $("note").textContent = text; $("note").classList.toggle("rw-error", !!isError); }
  function pct(x) { return Math.round(x * 100) + "%"; }

  // ------------------------------------------------------------ progress

  function meter(done, changed) {
    return '<span class="rw-fill rw-done" style="width:' + (done * 100) + '%"></span>' +
           '<span class="rw-fill rw-changed" style="width:' + (changed * 100) + '%"></span>';
  }
  function chapterOf(n) { return book.chapters.filter(function (c) { return c.number === n; })[0]; }
  function firstOpen(c) {
    var open = c.sections.filter(function (s) { return !s.done; })[0];
    return open ? open.index : 0;
  }
  function describe(c) {
    return pct(c.done) + " done" + (c.changed > 0.005 ? ", " + pct(c.changed) + " edited" : "");
  }

  function drawProgress() {
    $("book-bar").innerHTML = meter(book.done, book.changed);
    $("book-pct").textContent = pct(book.done);
    $("book-bar").parentNode.title = "The whole book: " + describe(book) + ", by words. Beside your text: " +
      "the original is " + book.baseline_label + ".";
    $("chapters").innerHTML = book.chapters.map(function (c) {
      return '<li><a href="#' + c.number + "/" + firstOpen(c) + '" data-n="' + c.number + '">' +
        '<span class="num">' + c.number + '</span><span class="t">' + esc(c.title) + "</span>" +
        '<span class="rw-bar rw-bar--mini">' + meter(c.done, c.changed) + '</span>' +
        '<span class="rw-pct">' + pct(c.done) + "</span></a></li>";
    }).join("");
    if (sec) drawChapter();
  }

  function drawChapter() {
    var c = chapterOf(+sec.file.slice(0, 2));
    $("chapter-num").textContent = c.number;
    $("chapter-title").textContent = c.title;
    $("chapter-pct").textContent = "Chapter " + c.number + ": " + describe(c) + " · section " + (sec.index + 1) +
      " of " + c.sections.length;
    $("sections").innerHTML = c.sections.map(function (s) {
      var state = s.done ? "done" : s.changed ? "changed" : "todo";
      return '<a role="listitem" class="rw-seg rw-' + state + (s.index === sec.index ? " rw-here" : "") +
        '" style="flex-grow:' + Math.max(s.words, 20) + '" href="#' + c.number + "/" + s.index + '" title="' +
        esc(s.heading) + " · " + s.words + " words · " + (s.done ? "done" : s.changed ? "edited" : "not started") +
        '"><span class="sr">' + esc(s.heading) + "</span></a>";
    }).join("");
    document.querySelectorAll("#chapters a").forEach(function (a) {
      if (+a.getAttribute("data-n") === c.number) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    $("back").href = "/#ch-" + c.number;
  }

  function refreshProgress() { return api("/__rewrite/progress").then(function (d) { book = d; drawProgress(); }); }

  // ------------------------------------------------------------ a section

  function route() {
    var m = /^#(\d+)\/(\d+)$/.exec(location.hash);
    if (m) return { n: +m[1], i: +m[2] };
    for (var k = 0; k < book.chapters.length; k++) { // where the work is: the first section not done
      var c = book.chapters[k], open = c.sections.filter(function (s) { return !s.done; })[0];
      if (open) return { n: c.number, i: open.index };
    }
    return { n: book.chapters[0].number, i: 0 };
  }

  function load() {
    var r = route(), c = chapterOf(r.n);
    if (!c) { note("There is no chapter " + r.n + ".", true); return Promise.resolve(); }
    return api("/__rewrite/section?file=" + encodeURIComponent(c.file) + "&index=" + Math.min(r.i, c.sections.length - 1) +
               "&against=" + against).then(function (d) {
      if (d.error) { note(d.error, true); return; }
      sec = d;
      editor.value = d.flow;
      grow();
      $("section-title").textContent = d.heading;
      $("done").checked = d.done;
      $("new-ref").textContent = "docs/" + d.file + ":" + d.lines;
      $("old-title").textContent = against === "original" ? "The original" : "The last commit";
      $("old-ref").textContent = d.old.found ? d.old.ref : "";
      note("");
      drawChapter();
      drawOld();
      drawNew();
      document.title = d.heading + " · " + c.number + ". " + c.title + " · Rewrite";
    });
  }

  var timer = null;
  function later(fn) { clearTimeout(timer); timer = setTimeout(fn, 350); }

  function drawOld() {
    if (!sec.old.found) {
      $("old").innerHTML = '<p class="rw-none">' + (against === "original" ? "The original" : "The last commit") +
        " has no section like this one: it is new.</p>";
      return;
    }
    if (oldMode === "text") { $("old").innerHTML = sec.old.html; return; }
    api("/__rewrite/changes", { old: sec.old.text, text: editor.value }).then(function (d) {
      $("old").innerHTML = '<div class="rw-diff">' + d.html + "</div>";
    });
  }

  function drawNew() {
    var preview = newMode === "preview";
    editor.hidden = preview;
    $("preview").hidden = !preview;
    if (preview) api("/__rewrite/preview", { text: editor.value }).then(function (d) { $("preview").innerHTML = d.html; });
  }

  function grow() {
    editor.style.height = "auto";
    editor.style.height = Math.max(editor.scrollHeight + 4, 240) + "px";
  }

  function save() {
    if (!dirty()) return Promise.resolve(true);
    note("Saving…");
    return api("/__rewrite/save", { file: sec.file, index: sec.index, lines: sec.lines, old: sec.text, text: editor.value })
      .then(function (d) {
        if (d.status !== 200) {
          note(d.error + (d.status === 409 ? ". Copy your text, then Undo changes to load the file as it is now." : ""), true);
          return false;
        }
        note("Saved.");
        if (d.index !== sec.index) history.replaceState(null, "", "#" + (+sec.file.slice(0, 2)) + "/" + d.index);
        return refreshProgress().then(load).then(function () { return true; });
      });
  }

  function setDone(done) {
    return save().then(function (ok) {
      if (!ok) { $("done").checked = sec.done; return false; }
      return api("/__rewrite/done", { file: sec.file, slug: sec.slug, done: done }).then(function () {
        sec.done = done;
        $("done").checked = done;
        return refreshProgress().then(function () { return true; });
      });
    });
  }

  function step(by) { // the section `by` away, across chapters
    var k = book.chapters.indexOf(chapterOf(+sec.file.slice(0, 2))), i = sec.index + by;
    var c = book.chapters[k];
    if (i < 0) { c = book.chapters[k - 1]; if (!c) return null; i = c.sections.length - 1; }
    else if (i >= c.sections.length) { c = book.chapters[k + 1]; if (!c) return null; i = 0; }
    return "#" + c.number + "/" + i;
  }

  function go(hash) {
    if (!hash) return;
    save().then(function (ok) { if (ok) location.hash = hash; });
  }

  // ------------------------------------------------------------ wiring

  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function toggle(on, off) { $(on).setAttribute("aria-pressed", "true"); $(off).setAttribute("aria-pressed", "false"); }
  $("show-text").onclick = function () { oldMode = "text"; toggle("show-text", "show-changes"); drawOld(); };
  $("show-changes").onclick = function () { oldMode = "changes"; toggle("show-changes", "show-text"); drawOld(); };
  $("show-source").onclick = function () { newMode = "source"; toggle("show-source", "show-preview"); drawNew(); };
  $("show-preview").onclick = function () { newMode = "preview"; toggle("show-preview", "show-source"); drawNew(); };
  $("against").value = against;
  $("against").onchange = function () {
    against = this.value;
    localStorage.setItem("leangrad-rewrite-against", against);
    var keep = editor.value;
    load().then(function () { if (keep !== sec.flow) { editor.value = keep; grow(); drawOld(); } });
  };
  editor.addEventListener("input", function () {
    grow();
    note(dirty() ? "Not saved" : "");
    if (oldMode === "changes") later(drawOld);
    else if (newMode === "preview") later(drawNew);
  });
  $("save").onclick = function () { save(); };
  $("done").onchange = function () { setDone(this.checked); };
  $("done-next").onclick = function () { setDone(true).then(function (ok) { if (ok) go(step(1)); }); };
  $("revert").onclick = function () {
    if (dirty() && !confirm("Undo your changes to this section since it was last saved?")) return;
    load();
  };
  $("prev").onclick = function () { go(step(-1)); };
  $("next").onclick = function () { go(step(1)); };
  document.addEventListener("click", function (e) { // section and chapter links save first
    var a = e.target.closest("a[href^='#']");
    if (!a || !sec || !dirty()) return;
    e.preventDefault();
    go(a.getAttribute("href"));
  });
  document.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); save(); }
    else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); $("done-next").click(); }
    else if (e.altKey && e.key === "ArrowLeft") { e.preventDefault(); go(step(-1)); }
    else if (e.altKey && e.key === "ArrowRight") { e.preventDefault(); go(step(1)); }
  });
  addEventListener("hashchange", function () { load().then(function () { scrollTo(0, 0); }); });
  addEventListener("beforeunload", function (e) { if (dirty()) { e.preventDefault(); e.returnValue = ""; } });

  // The file changed on disk (nvim, git): show it, unless that would throw away typing.
  var seen = null;
  new EventSource("/__edit/events").addEventListener("version", function (e) {
    var d = JSON.parse(e.data), v = String(d.version);
    if (seen === null || v === seen) { seen = v; return; }
    seen = v;
    if (/^rewrite: /.test(d.reason)) return; // a save from this view: already shown
    if (dirty()) note("The book changed on disk. Save to keep your text, or Undo changes to load the new file.", true);
    else refreshProgress().then(load);
  });

  refreshProgress().then(load);
})();
