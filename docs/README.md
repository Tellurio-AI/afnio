<!-- TODO: document Zensical -->

# Afnio Documentation

This folder contains the Zensical project for the **Afnio** docs.

---

## Quick start

> [!IMPORTANT]
> Requires **Python ≥ 3.12** for the docs toolchain.

From the repo root:

```bash
cd docs
make build  # build once → docs/site
# or
make serve  # live reload at http://127.0.0.1:8000
# or
make serve-inject-html  # live reload at http://127.0.0.1:8000 with Notebooks conversion
```

Open `site/index.html` in your browser (or use the `livehtml` URL).

> [!IMPORTANT]
> Use `make serve-inject-html` rather than `make serve` to be able to convert Jupyter 
> Notebooks into HTML. [Zensical does not yet support `mkdocs-jupyter` plugin](https://github.com/zensical/zensical/issues/52).

---

## Why a second Python virtual environment?

Our main development/runtime environment may be on Python **3.9** (or another version), 
but the modern docs stack—especially **zensical** (live reload) and friends—requires 
**Python ≥ 3.10**. Mixing them in a single venv leads to dependency and errors.

To keep the experience reliable and simple:

- The **project venv** (e.g., `.venv`) stays on your app’s Python (e.g., 3.9).
- The **docs venv** lives in `docs/.venv-docs` and uses **Python 3.12**.
- The `Makefile` auto-creates and verifies the docs venv so you don’t have 
  to manage it manually.

This separation avoids conflicts and makes builds reproducible.

---

## One-time prerequisite

Install Python **3.12** on your machine.

- **Ubuntu/Debian**

  ```bash
  sudo apt-get update
  sudo apt-get install -y python3.12 python3.12-venv
  ```

- **macOS (Homebrew)**

  ```bash
  brew install python@3.12
  ```

- **Windows (PowerShell)**

  ```powershell
  py -3.12 -m venv .venv-docs
  ```

> [!NOTE]
> You do **not** need extra tools like direnv/pyenv.
> The `Makefile` handles the docs venv.

Additionally, the live notebook re-inject watcher used by `make serve-inject-html` 
requires `inotifywait` (provided by the `inotify-tools` package) on Linux. 
Install it with:

- **Ubuntu/Debian**

  ```bash
  sudo apt-get install -y inotify-tools
  ```

---

## Makefile targets

Run these from `docs/`:

- `make build`
  - Builds the site into the `site/`
  - Ensures the docs virtualenv (`.venv-docs`) using Python 3.12 is present
  - Installs `requirements.txt`
  - Runs zensical build to generate the static site
  - Runs `make convert-notebooks` to convert notebooks into HTML pages

- `make serve`
  - Live rebuild with auto-refresh at `http://127.0.0.1:8000`
  - Whatches both `docs/source/` and `afnio/`

- `make serve-inject-html`
  - Builds the site
  - Backs up generated notebook HTML
  - Serves with a watcher that re-injects converted notebook HTML into `site/` 
    on changes — useful when converting notebooks to HTML

- `make convert-notebooks`
  - Convert Jupyter notebooks found in `source/` into HTML/Markdown and place the 
    results under `site/`. This calls `docs/source/utils/convert_notebooks.py`.

- `make clean`
  - Remove `.notebook-backup` and the `site/` output directory.

- `make nuke`
  - Remove both the docs venv (`.venv-docs`) and the `site/` output directory. 
    Use when dependencies get messy; the next `make build` recreates everything.

- `make pip-freeze`
  - Print the package pins from the docs venv (`.venv-docs`)
    to help update `requirements.txt`.
---

## Dependencies

We pin the docs toolchain in `requirements-docs.txt`. The Makefile installs **only** 
from this file. Example pins:

```
zensical>=0.0.19,<1.0.0
nbformat>=5.10.4,<6.0.0
beautifulsoup4>=4.14.3,<5.0.0
click>=8.3.1,<9.0.0
mkdocstrings-python>=2.0.1,<3.0.0
```

To refresh pins from the current venv:

```bash
cd docs
make pip-freeze > requirements-docs.txt
```

---

## Speed tips

- Use `make serve` or `make serve-inject-html` while writing docs; it rebuilds on save 
  and refreshes the browser.

---

## Troubleshooting

- **“python3.12 not found”** → Install Python 3.12 (see prerequisites) and rerun.
- **Live reload ASGI crash** → Ensure you’re using the docs venv via `make serve` 
  or `make serve-inject-html` from `docs/`.
- **Weird dependency issues** → `make nuke && make build` to fully reset 
  the docs environment.
