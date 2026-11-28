/* Interaction for sklink.plotting figures. The figures are complete without
   this script: it only selects tree nodes and highlights sankey flows. It is
   inlined in every figure, so it must stay small and load nothing. */
(function () {
  "use strict";
  if (window.sklinkPlot) return;

  function attr(el, name) { return el ? el.getAttribute(name) : null; }

  function tree(root) {
    var panels = root.querySelectorAll("[data-panel]");
    var nodes = root.querySelectorAll("[data-node]");
    function select(id) {
      var chosen = null;
      panels.forEach(function (p) { p.hidden = attr(p, "data-panel") !== id; });
      nodes.forEach(function (n) {
        var on = attr(n, "data-node") === id;
        if (on) chosen = n;
        n.classList.toggle("sel", on);
        n.setAttribute("aria-pressed", on ? "true" : "false");
      });
      return chosen;
    }
    root.addEventListener("click", function (event) {
      var target = event.target.closest("[data-node],[data-go]");
      if (!target || !root.contains(target)) return;
      var node = select(attr(target, "data-node") || attr(target, "data-go"));
      if (target.hasAttribute("data-go") && node && node.focus) node.focus();
    });
    root.addEventListener("keydown", function (event) {
      var target = event.target;
      if ((event.key === "Enter" || event.key === " ") && target.hasAttribute &&
          target.hasAttribute("data-node")) {
        event.preventDefault();
        select(attr(target, "data-node"));
      }
    });
    var scroller = root.querySelector(".skl-scroll");
    var first = root.querySelector("[data-node].sel");
    if (scroller && first && first.getBBox) {
      try {
        var box = first.getBBox();
        scroller.scrollTop = Math.max(0, box.y + box.height / 2 - scroller.clientHeight / 2);
        scroller.scrollLeft = Math.max(0, box.x + box.width - scroller.clientWidth + 24);
      } catch (error) {
        /* Not rendered yet, as in a hidden tab: keep the scroll at the origin. */
      }
    }
    var trace = root.querySelector(".skl-trace");
    if (trace) {
      var svg = root.querySelector("svg");
      var sync = function () { svg.classList.toggle("traced", trace.checked); };
      trace.addEventListener("change", sync);
      sync();
    }
  }

  function sankey(root) {
    var svg = root.querySelector("svg");
    var links = root.querySelectorAll("[data-a]");
    function focus(key) {
      svg.classList.toggle("focus", key !== null);
      links.forEach(function (l) {
        l.classList.toggle("on", key !== null &&
          (attr(l, "data-a") === key || attr(l, "data-b") === key));
      });
    }
    root.querySelectorAll("[data-key]").forEach(function (n) {
      n.addEventListener("mouseenter", function () { focus(attr(n, "data-key")); });
      n.addEventListener("mouseleave", function () { focus(null); });
      n.addEventListener("focus", function () { focus(attr(n, "data-key")); });
      n.addEventListener("blur", function () { focus(null); });
    });
  }

  window.sklinkPlot = function (id) {
    var root = document.getElementById(id);
    if (!root || root.hasAttribute("data-ready")) return;
    root.setAttribute("data-ready", "");
    root.classList.add("js");
    var kind = attr(root, "data-kind");
    if (kind === "tree") tree(root);
    if (kind === "importance") sankey(root);
  };
})();
