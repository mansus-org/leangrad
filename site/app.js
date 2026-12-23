// The LeanGrad Book: the small amount of script the site uses. The chapters
// themselves switch without it (CSS :target, see style.css).
//
// 0. The site used to have a separate course. Its addresses (#lesson-8) go to
//    the chapters its lessons became.
// 1. The theme button cycles system -> light -> dark. "System" follows the
//    operating system; the other two set data-theme on <html>, which the
//    colour tokens in style.css read. The choice is remembered in this browser.
// 2. After moving to another chapter, the view starts at its top, the tab
//    title names the chapter, keyboard focus moves to its heading (so a
//    screen reader announces it), and an address that names no page shows a note.
// 3. The skip link (see below).
// 4. A table, figure or code block wider than the screen scrolls sideways in its own box;
//    such a box gets a tab stop, so it can be scrolled with the keyboard.
(function () {
  var root = document.documentElement;
  var button = document.getElementById("theme");
  var modes = ["system", "light", "dark"];

  function apply(mode) {
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
    button.textContent = "Theme: " + mode;
    // The accessible name starts with the visible text (WCAG 2.5.3, label in name).
    button.setAttribute("aria-label", "Theme: " + mode + (mode === "system" ? ", as the operating system" : "") +
      ". Activate to switch to " + modes[(modes.indexOf(mode) + 1) % modes.length] + ".");
  }

  var saved = "system";
  try { saved = localStorage.getItem("leangrad-theme") || "system"; } catch (e) { /* storage blocked: use the system theme */ }
  if (modes.indexOf(saved) < 0) saved = "system";
  apply(saved);

  button.addEventListener("click", function () {
    var current = root.getAttribute("data-theme") || "system";
    var next = modes[(modes.indexOf(current) + 1) % modes.length];
    apply(next);
    try { localStorage.setItem("leangrad-theme", next); } catch (e) { /* not remembered: fine */ }
  });

  // 3. The "skip to the text" link moves focus to the text without changing
  //    the address (which would change the chapter shown).
  var main = document.getElementById("main");
  document.querySelector(".skip").addEventListener("click", function (e) {
    e.preventDefault();
    main.focus();
  });

  // Views exist only on the main page. A source file's page has none, and
  // there an address like #L-42 is a line to scroll to, so leave it alone.
  var missing = document.getElementById("missing");
  var hasViews = !!document.querySelector(".view");
  // Lesson number -> chapter number.
  var lessons = { 1: 4, 2: 5, 3: 6, 4: 11, 5: 12, 6: 13, 7: 14, 8: 15, 9: 16, 10: 20, 11: 22, 12: 25, 13: 27, 14: 34 };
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
  window.addEventListener("load", markScrollable); // the #target is only known once the page has loaded
  show();
})();
