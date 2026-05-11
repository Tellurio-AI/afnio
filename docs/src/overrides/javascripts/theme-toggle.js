// Theme toggle: clicking the pill cycles between Zensical's light (__palette_1)
// and dark (__palette_2) radio inputs. Material/Zensical's palette JS handles
// the rest (setting body[data-md-color-scheme], persisting to localStorage).

document.addEventListener("click", (event) => {
  const toggle = event.target.closest("[data-theme-toggle]");
  if (!toggle) return;
  const current = document.body.getAttribute("data-md-color-scheme");
  // Currently dark? Switch to light. Otherwise switch to dark.
  const target = current === "slate" ? "__palette_1" : "__palette_2";
  const input = document.getElementById(target);
  if (input) input.click();
});
