// Close the sidebar switcher dropdown when clicking outside or pressing Escape.
// NOTE: the header mobile menu is intentionally excluded — it should only
// toggle when the chevron itself is clicked.

document.addEventListener("click", (event) => {
  const switcher = document.querySelector(".afnio-nav-switcher");
  if (!switcher || !switcher.hasAttribute("open")) return;
  if (switcher.contains(event.target)) return;
  switcher.removeAttribute("open");
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const switcher = document.querySelector(".afnio-nav-switcher");
  if (switcher && switcher.hasAttribute("open")) {
    switcher.removeAttribute("open");
  }
});
