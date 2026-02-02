# Configurable variables
PY312           := python3.12
DOCS_VENV_DIR   := .venv-docs
PY              := $(DOCS_VENV_DIR)/bin/python
PIP             := $(DOCS_VENV_DIR)/bin/pip
ZENSICAL        := $(DOCS_VENV_DIR)/bin/zensical

DOCS_REQ        := requirements.txt
ZENSICAL_PORT   := 8000
DOCS_DIR        := source
SITE_DIR        := site	

.PHONY: serve serve-all build clean nuke pip-freeze check-py312 \
				convert-notebooks gen-ref-pages gen-merged-tomls

# ----------------------------------------------------------------------
# Serving & building
# ----------------------------------------------------------------------

# NOTE: This target is necessary till Zensical supports notebook HTML injection natively
#				https://github.com/zensical/backlog/issues/9
serve-all: .ensure-deps
	@$(MAKE) build
	@$(MAKE) .notebooks.backup-html
	@echo "==> Serving Zensical with live reload at http://127.0.0.1:$(ZENSICAL_PORT) (press Ctrl-C to stop)"
	@set -e; \
	\
	# Hard requirement: inotifywait must exist
	@command -v inotifywait >/dev/null 2>&1 || { \
		echo "WARN: inotifywait not found; skipping background re-inject. (Install: sudo apt-get install inotify-tools)"; \
		exit 1; \
	}; \
	\
	# Start watcher in its own session (no orphan processes)
	@setsid sh -c '\
		while inotifywait -e modify,create,delete,move -r "$(SITE_DIR)" >/dev/null 2>&1; do \
			if [ -d .notebook-backup ]; then \
				rsync -a .notebook-backup/ "$(SITE_DIR)/" || true; \
			fi; \
		done \
	' & WATCH_PID=$$!; \
	\
	# Ensure watcher is always killed when this target exits
	@trap 'kill $$WATCH_PID 2>/dev/null || true' EXIT INT TERM; \
	\
	# Start Zensical server (foreground)
	@. $(DOCS_VENV_DIR)/bin/activate && \
	$(ZENSICAL) serve -f zensical.generated.toml --dev-addr 127.0.0.1:$(ZENSICAL_PORT)

serve: gen-merged-tomls .ensure-deps
	@echo "==> Serving Zensical with live reload at http://127.0.0.1:$(ZENSICAL_PORT)"
	@. $(DOCS_VENV_DIR)/bin/activate && \
	$(ZENSICAL) serve -f zensical.generated.toml --dev-addr 127.0.0.1:$(ZENSICAL_PORT)

build: gen-merged-tomls .ensure-deps
	@echo "==> Building Zensical site -> $(SITE_DIR)"
	@. $(DOCS_VENV_DIR)/bin/activate && $(ZENSICAL) build -f zensical.generated.toml -c
	@$(MAKE) convert-notebooks

clean:
	@echo "==> Cleaning Zensical build output"
	rm -rf nav.generated.toml
	rm -rf zensical.generated.toml
	rm -rf .notebook-backup
	rm -rf .cache
	rm -rf $(DOCS_DIR)/api
	rm -rf $(SITE_DIR)

nuke:
	@echo "==> Removing venv and build output"
	@$(MAKE) clean
	rm -rf $(DOCS_VENV_DIR)

pip-freeze: .ensure-venv
	@$(PIP) freeze

# ----------------------------------------------------------------------
# Documentation generation
# ----------------------------------------------------------------------

# NOTE: This target is necessary till Zensical supports notebook HTML injection natively
#				https://github.com/zensical/backlog/issues/9
convert-notebooks: .ensure-site-dir .ensure-deps
	@echo "==> Converting Jupyter notebooks to Markdown"
	@. $(DOCS_VENV_DIR)/bin/activate && \
	$(PY) utils/convert_notebooks.py --docs-dir $(DOCS_DIR) --output-dir $(SITE_DIR)

# NOTE: This target is necessary till Zensical supports mkdocs-gen-files natively
#				https://github.com/zensical/backlog/issues/8
gen-ref-pages: .ensure-deps
	@echo "==> Generating stubs for API reference pages"
	@. $(DOCS_VENV_DIR)/bin/activate && \
	$(PY) utils/gen_ref_pages.py

# NOTE: This target is necessary till Zensical supports mkdocs-literate-nav natively
#				https://github.com/zensical/backlog/issues/13
gen-merged-tomls: gen-ref-pages .ensure-deps
	@echo "==> Generating Zensical toml with merged API Reference nav"
	@. $(DOCS_VENV_DIR)/bin/activate && \
	$(PY) utils/merge_nav_into_zensical.py

# NOTE: This target is necessary till Zensical supports notebook HTML injection natively
#				https://github.com/zensical/backlog/issues/9
.notebooks.backup-html: .ensure-site-dir
	@echo "==> Backing up notebook HTML corresponding to site/*.ipynb"
	@rm -rf .notebook-backup
	@mkdir -p .notebook-backup
	@set -e; \
	find "$(SITE_DIR)" -name '*.ipynb' | while IFS= read -r nb; do \
		rel=$${nb#$(SITE_DIR)/}; \
		html="$(SITE_DIR)/$${rel%.ipynb}.html"; \
		dst=".notebook-backup/$${rel%.ipynb}.html"; \
		mkdir -p "$$(dirname "$$dst")"; \
		if [ -f "$$html" ]; then cp "$$html" "$$dst"; fi; \
	done

# ----------------------------------------------------------------------
# Environment & dependency management
# ----------------------------------------------------------------------

check-py312:
	@command -v $(PY312) >/dev/null 2>&1 || { echo "ERROR: $(PY312) not found."; exit 1; }

.ensure-site-dir:
	@echo "==> Ensuring site directory exists at $(CURDIR)/$(SITE_DIR)"
	@mkdir -p "$(CURDIR)/$(SITE_DIR)"

.ensure-venv: check-py312
	@if [ ! -x "$(PY)" ]; then \
	  echo "==> Creating docs venv ($(DOCS_VENV_DIR)) with $(PY312)"; \
	  $(PY312) -m venv $(DOCS_VENV_DIR); \
	fi; \
	$(PY) -c 'import sys; \
v= sys.version_info[:2]; \
assert v >= (3,12), f"Docs venv must be 3.12+, got {v}"' || { \
	  echo "==> Recreating venv with $(PY312)"; \
	  rm -rf $(DOCS_VENV_DIR); \
	  $(PY312) -m venv $(DOCS_VENV_DIR); \
	}; \
	$(PIP) install -U pip >/dev/null

.ensure-deps: .ensure-venv
	@test -f "$(DOCS_REQ)" || { \
	  echo "ERROR: $(DOCS_REQ) not found. Create it and rerun."; \
	  exit 1; \
	}
	@echo "==> Installing docs requirements from $(DOCS_REQ)"
	@$(PIP) install -r "$(DOCS_REQ)"
	@echo "==> Installing afnio and its dependencies in docs venv"
	@$(PIP) install -e ..
