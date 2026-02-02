function installCopyDoctest() {
  if (window.__copyDoctestInstalled) return;
  window.__copyDoctestInstalled = true;

  console.log('[copy-doctest] installed');

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-md-type="copy"], [data-clipboard-target]');
    if (!btn) return;

    const target = btn.getAttribute('data-clipboard-target');
    if (!target) return;

    const codeEl = document.querySelector(target);
    if (!codeEl) return;

    const lines = (codeEl.innerText || '').split('\n');

    // Keep only REPL input lines and strip prompts
    const script = lines
      .filter(l => l.startsWith('>>> ') || l.startsWith('... '))
      .map(l => l.slice(4))
      .join('\n')
      .trim();

    // Only override for doctest-like blocks
    if (!script) return;

    e.preventDefault();
    e.stopImmediatePropagation();
    await navigator.clipboard.writeText(script);

    console.log('[copy-doctest] copied script');
  }, true); // capture: run before Material handler
}

if (typeof document$ !== 'undefined' && document$?.subscribe) {
  document$.subscribe(() => installCopyDoctest());
} else {
  document.addEventListener('DOMContentLoaded', () => installCopyDoctest());
}
