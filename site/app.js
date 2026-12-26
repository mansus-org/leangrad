// The LeanGrad Book: the small amount of script the site uses. The chapters
// themselves switch without it (CSS :target, see style.css).
//
// 0. The site used to have a separate course. Its addresses (#lesson-8) go to
//    the chapters its lessons became.
// 1. The theme buttons in the menu: "System" follows the operating system;
//    the other two set data-theme on <html>, which the colour tokens in
//    style.css read. The choice is remembered in this browser.
// 1b. The menu (a <details>, so it opens without script too) closes with Esc,
//    a click outside it, or a link followed; it marks the chapter shown.
// 2. After moving to another chapter, the view starts at its top, the tab
//    title names the chapter, keyboard focus moves to its heading (so a
//    screen reader announces it), and an address that names no page shows a note.
// 3. The skip link (see below).
// 4. A table, figure or code block wider than the screen scrolls sideways in its own box;
//    such a box gets a tab stop, so it can be scrolled with the keyboard.
(function () {
  var root = document.documentElement;
  var modes = ["system", "light", "dark"];
  var themeButtons = document.querySelectorAll(".menu-theme [data-mode]");

  function apply(mode) {
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
    for (var i = 0; i < themeButtons.length; i++) {
      themeButtons[i].setAttribute("aria-pressed", String(themeButtons[i].getAttribute("data-mode") === mode));
    }
  }

  var saved = "system";
  try { saved = localStorage.getItem("leangrad-theme") || "system"; } catch (e) { /* storage blocked: use the system theme */ }
  if (modes.indexOf(saved) < 0) saved = "system";
  apply(saved);
  for (var t = 0; t < themeButtons.length; t++) {
    themeButtons[t].addEventListener("click", function () {
      var mode = this.getAttribute("data-mode");
      apply(mode);
      try { localStorage.setItem("leangrad-theme", mode); } catch (e) { /* not remembered: fine */ }
    });
  }

  // 1b. The menu.
  var menu = document.querySelector("details.menu");
  if (menu) {
    var close = function () { if (menu.open) { menu.open = false; menu.querySelector("summary").focus(); } };
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
    document.addEventListener("click", function (e) {
      if (menu.open && !e.target.closest(".menu-panel, .menu > summary")) close();
      else if (e.target.closest(".menu-panel a")) menu.open = false; // a link followed: the page or view changes
    });
  }
  function markChapter(id) {
    var links = document.querySelectorAll(".menu-chapters a");
    for (var i = 0; i < links.length; i++) {
      if (links[i].hash === "#" + id) links[i].setAttribute("aria-current", "page");
      else links[i].removeAttribute("aria-current");
    }
  }

  // 3. The "skip to the text" link moves focus to the text without changing
  //    the address (which would change the chapter shown).
  var main = document.getElementById("main");
  var skip = document.querySelector(".skip");
  if (skip && main) {
    skip.addEventListener("click", function (e) {
      e.preventDefault();
      main.focus();
    });
  }

  // Views exist only on the main page. A source file's page has none, and
  // there an address like #L-42 is a line to scroll to, so leave it alone.
  var missing = document.getElementById("missing");
  var hasViews = !!document.querySelector(".view");
  // Lesson number -> chapter number.
  var lessons = { 1: 4, 2: 5, 3: 6, 4: 11, 5: 12, 6: 13, 7: 14, 8: 15, 9: 16, 10: 20, 11: 22, 12: 27, 13: 26, 14: 35 };
  function moved(id) {
    if (id === "course") return "contents";
    var lesson = /^lesson-(\d+)$/.exec(id);
    return lesson && lessons[lesson[1]] ? "ch-" + lessons[lesson[1]] : null;
  }

  function show(event) {
    if (!hasViews) { markScrollable(); return; }
    var now = moved(location.hash.slice(1));
    if (now) { location.replace("#" + now); return; } // comes back here through hashchange
    var id = location.hash.slice(1);
    var target = id ? document.getElementById(id) : null;
    var view = target && target.closest(".view"); // the target may be a section of a view: #code-gpu, #answers-5
    var known = !!view;
    markChapter(view ? view.id : "");
    missing.hidden = !id || known || id === "main";
    var heading = known ? view.querySelector("h2") : null;
    document.title = heading && id !== "contents" ? heading.textContent + " · The LeanGrad Book" : "The LeanGrad Book";
    if (known && view !== target) target.scrollIntoView();
    else window.scrollTo(0, 0);
    if (event && heading && view === target) heading.focus({ preventScroll: true });
    markScrollable();
  }

  function markScrollable() {
    var boxes = document.querySelectorAll(".scroll, pre");
    for (var i = 0; i < boxes.length; i++) {
      var box = boxes[i];
      if (box.scrollWidth > box.clientWidth + 1) box.setAttribute("tabindex", "0");
      else box.removeAttribute("tabindex");
    }
  }

  window.addEventListener("hashchange", show);
  window.addEventListener("resize", markScrollable);
  window.addEventListener("load", function () {
    markScrollable(); // the #target is only known once the page has loaded
    // The browser scrolls to a chapter's #id once loaded, past the wordmark
    // that opens the page: a whole view starts at the top, as in show().
    var target = hasViews && location.hash ? document.getElementById(location.hash.slice(1)) : null;
    if (target && target.classList.contains("view")) window.scrollTo(0, 0);
  });
  show();
})();
