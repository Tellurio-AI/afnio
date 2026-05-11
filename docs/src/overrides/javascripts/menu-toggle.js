// Mobile "Menu" bar toggle. Clicking the bar toggles the panel and switches
// the container's data-state so CSS can promote it to a full-viewport overlay
// when expanded.

document.addEventListener("click", (event) => {
  const toggle = event.target.closest("[data-menu-toggle]");
  if (!toggle) return;
  const menu = toggle.closest("[data-menu]");
  const panel = menu && menu.querySelector("[data-menu-panel]");
  if (!menu || !panel) return;
  const expanded = toggle.getAttribute("aria-expanded") === "true";
  toggle.setAttribute("aria-expanded", String(!expanded));
  menu.setAttribute("data-state", expanded ? "closed" : "open");
  if (expanded) {
    panel.setAttribute("hidden", "");
  } else {
    panel.removeAttribute("hidden");
  }
});
