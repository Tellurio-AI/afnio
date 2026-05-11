// Close the sidebar switcher dropdown when clicking anywhere outside it.
// HTML <details> doesn't natively close on outside-click; this restores that
// expected dropdown behavior.

document.addEventListener("click", (event) => {
  const switcher = document.querySelector(".afnio-nav-switcher");
  if (!switcher || !switcher.hasAttribute("open")) return;
  if (switcher.contains(event.target)) return;
  switcher.removeAttribute("open");
});

// Also close on Escape — standard dropdown affordance.
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const switcher = document.querySelector(".afnio-nav-switcher");
  if (!switcher || !switcher.hasAttribute("open")) return;
  switcher.removeAttribute("open");
});
