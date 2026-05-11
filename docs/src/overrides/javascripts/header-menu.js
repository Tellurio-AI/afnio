// Mobile header menu toggle. Mirrors landing's Header.tsx behavior:
// clicking the chevron button toggles the panel below the header.
// The panel only closes when the chevron is clicked again — clicks elsewhere
// on the screen do NOT dismiss it.

document.addEventListener("click", (event) => {
  const toggle = event.target.closest("[data-mobile-menu-toggle]");
  if (!toggle) return;
  const panel = document.querySelector("[data-mobile-menu-panel]");
  if (!panel) return;
  const expanded = toggle.getAttribute("aria-expanded") === "true";
  toggle.setAttribute("aria-expanded", String(!expanded));
  if (expanded) {
    panel.setAttribute("hidden", "");
  } else {
    panel.removeAttribute("hidden");
  }
});
