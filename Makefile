# =====================================================================
# Makefile — common tasks for meemer-meemer
# Run `make help` to see all targets.
# =====================================================================

PYTHON     ?= python3
VENV       ?= .venv
PIP        := $(VENV)/bin/pip
PY         := $(VENV)/bin/python

# ============================================================
# Setup
# ============================================================

.PHONY: help
help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "  setup          Create virtualenv and install dependencies"
	@echo "  test           Run the unit test suite"
	@echo ""
	@echo "  annotate       Annotate videos with Gemini (full video mode)"
	@echo "  annotate-thumb Annotate videos (thumbnail-only, cheaper)"
	@echo "  build-rag      Build ChromaDB index from annotations"
	@echo "  build-rag-reset  Wipe + rebuild the ChromaDB index"
	@echo ""
	@echo "  run HEADLINE='...'  Generate a single meme"
	@echo "  news N=5           Scrape N headlines and generate memes"
	@echo "  demo               Run pipeline on built-in demo headlines"
	@echo "  search Q='...'     Search the meme RAG index"
	@echo "  clean              Delete output/ folder contents"
	@echo ""
	@echo "  download-tg    Download new videos from Telegram"

.PHONY: setup
setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo ""
	@echo "✅ Done. Activate with: source $(VENV)/bin/activate"

# ============================================================
# Tests
# ============================================================

.PHONY: test
test:
	$(PY) -m pytest tests/ -v

.PHONY: test-fast
test-fast:
	$(PY) -m pytest tests/ -v -x --tb=short

# ============================================================
# RAG Setup
# ============================================================

.PHONY: annotate
annotate:
	$(PY) setup_rag.py annotate

.PHONY: annotate-thumb
annotate-thumb:
	$(PY) setup_rag.py annotate --thumb-only

.PHONY: annotate-dry
annotate-dry:
	$(PY) setup_rag.py annotate --dry-run

.PHONY: build-rag
build-rag:
	$(PY) setup_rag.py build

.PHONY: build-rag-reset
build-rag-reset:
	$(PY) setup_rag.py build --reset

.PHONY: all-setup
all-setup:
	$(PY) setup_rag.py all

# ============================================================
# Meme Generation
# ============================================================

HEADLINE ?= "Bitcoin hits all-time high"
N        ?= 5
Q        ?= "sad moment"

.PHONY: run
run:
	$(PY) memer.py run "$(HEADLINE)"

.PHONY: news
news:
	$(PY) memer.py news --count $(N)

.PHONY: demo
demo:
	$(PY) memer.py demo

.PHONY: search
search:
	$(PY) memer.py search "$(Q)"

.PHONY: clean
clean:
	$(PY) memer.py clean

# ============================================================
# Telegram
# ============================================================

.PHONY: download-tg
download-tg:
	$(PY) telegram_dl.py
