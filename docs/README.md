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

Run all commands from the `docs/` directory.

- `make build`: Build the static documentation site into the `site/` directory, ensuring
  the docs virtual environment is set up, dependencies are installed, and all required
  artifacts are generated.
- `make serve`: Serve the documentation locally with live reload at `http://127.0.0.1:8000`.
  Use `make serve-all` instead to avoid current Zensical limitations.
- `make serve-all`: Generate all documentation artifacts (API reference stubs, merged
  configuration, and converted notebooks) and serve the site with live reload, including
  automatic re-injection of notebook HTML on rebuilds. This is the recommended target
  during active documentation development.
- `make convert-notebooks`: Convert Jupyter notebooks under `source/` into Markdown/HTML
  artifacts placed in the `site/` directory.
- `make gen-ref-pages`: Generate stub pages for the API reference from the Afnio codebase.
- `make gen-merged-tomls`: Generate the final `zensical.generated.toml` by merging the
  base configuration with the generated API Reference navigation.
- `make clean`: Remove generated documentation artifacts, including the built site and
  notebook HTML backups.
- `make nuke`: Remove all documentation build artifacts and the docs virtual environment
  (`.venv-docs`), forcing a full rebuild on the next run.
- `make pip-freeze`: Print the currently installed packages from the docs virtual
  environment, useful when updating `requirements.txt`.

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
