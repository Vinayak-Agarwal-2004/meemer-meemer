# 🎭 meemer-meemer

> AI-powered meme video generator. Feed it a headline, get back a rendered meme video.

## Pipeline

```mermaid
flowchart LR
    A["📡 Scrape\nRSS Feeds"] --> B["✍️ Script\nLLM (GPT-OSS-120B)"]
    B --> C["🔍 Match\nChromaDB RAG"]
    C --> D["🎬 Render\nFFmpeg overlay"]
    D --> E["📁 output/meme_*.mp4"]
```

| Stage | What happens |
|-------|-------------|
| **Scrape** | Fetches headlines from 20+ RSS feeds (tech, politics, world, finance, India, sports, entertainment) |
| **Script** | `gpt-oss-120b` via OpenRouter writes setup + punchline in an unhinged voice |
| **Match** | ChromaDB finds the best video template (embedding similarity + tone + sentiment) |
| **Render** | FFmpeg draws semi-transparent text bars on the video |

---

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/Vinayak-Agarwal-2004/meemer-meemer
cd meemer-meemer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure secrets
cp .env.example .env   # then edit .env with your API key

# 3. Annotate your videos + build the RAG index (run once)
python setup_rag.py annotate   # or: python setup_rag.py annotate --thumb-only
python setup_rag.py build

# 4. Generate a meme!
python memer.py run "Elon Musk buys the moon"
```

Or use `make`:
```bash
make setup
make annotate
make build-rag
make run HEADLINE="Bitcoin hits all time high"
make news N=10
```

---

## File Structure

```
meemer-meemer/
├── memer.py            # Main pipeline (Scrape → Script → Match → Render)
├── setup_rag.py        # One-time setup: annotate videos + build ChromaDB index
├── telegram_dl.py      # Download new meme videos from Telegram
├── meme_dataset.jsonl  # Annotated video metadata (used for RAG)
├── video/              # Meme video templates (.mp4) — gitignored
├── chroma_db/          # ChromaDB vector index — gitignored
├── output/             # Generated memes — gitignored
├── tests/              # Unit tests
│   ├── test_memer.py
│   └── test_setup_rag.py
├── requirements.txt
├── pyproject.toml
└── Makefile
```

---

## Usage

### Generate a single meme
```bash
python memer.py run "Your headline here"
python memer.py run "Markets crash 50%" --quiet
```

### Generate from live news
```bash
python memer.py news --count 10
python memer.py news --count 5 --category tech,politics
```

### Demo mode (no API needed for news scraping)
```bash
python memer.py demo --count 3
```

### Search the meme index
```bash
python memer.py search "sad crying moment"
python memer.py search "celebration" --top 10
```

### Clean output folder
```bash
python memer.py clean
```

---

## Setup RAG

### Annotate videos
```bash
# Full video + audio (best quality, higher cost)
python setup_rag.py annotate

# Thumbnail only (cheaper, ~10x less cost)
python setup_rag.py annotate --thumb-only

# Preview what would be annotated without API calls
python setup_rag.py annotate --dry-run

# Control concurrency (default: 3 parallel requests)
python setup_rag.py annotate --batch-size 5
```

### Build/rebuild the index
```bash
python setup_rag.py build           # Incremental update
python setup_rag.py build --reset   # Wipe and rebuild from scratch
```

### Do both at once
```bash
python setup_rag.py all
python setup_rag.py all --thumb-only --reset
```

---

## Telegram Video Download
```bash
python telegram_dl.py               # Download up to 50 new videos
python telegram_dl.py --limit 200   # Custom limit
python telegram_dl.py --dest ./video/new_batch
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENROUTER_API_KEY` | ✅ | — | OpenRouter API key |
| `TELEGRAM_API_ID` | ☑️ Telegram only | — | From my.telegram.org |
| `TELEGRAM_API_HASH` | ☑️ Telegram only | — | From my.telegram.org |
| `TELEGRAM_CHANNEL` | ☑️ Telegram only | — | `@channelname` or numeric ID |
| `MEMER_MODEL` | ❌ | `openai/gpt-oss-120b` | LLM to use for script generation |
| `MEMER_VIDEO_DIR` | ❌ | `./video` | Video templates folder |
| `MEMER_OUTPUT_DIR` | ❌ | `./output` | Generated meme output folder |
| `MEMER_CHROMA_DIR` | ❌ | `./chroma_db` | ChromaDB persistence path |
| `MEMER_FFMPEG_TIMEOUT` | ❌ | `120` | FFmpeg render timeout in seconds |
| `SETUP_ANNOTATION_MODEL` | ❌ | `google/gemini-2.5-flash` | Model used for video annotation |

---

## `meme_dataset.jsonl` Schema

Each line is a JSON object with these fields:

| Field | Type | Description |
|-------|------|-------------|
| `filename` | str | Video file name (e.g. `distracted_bf.mp4`) |
| `template_name` | str | Canonical meme name |
| `meaning` | str | What this meme conveys |
| `usage_scenario` | str | When to use it (3 specific situations) |
| `visual_description` | str | What happens on screen |
| `audio_description` | str | Background music / sound effects |
| `punchline_moment` | str | Where the funniest moment occurs |
| `emotional_arc` | str | e.g. `calm → panic` |
| `sentiment` | str | `positive` / `negative` / `neutral` |
| `humor_type` | list[str] | e.g. `["dark", "sarcastic"]` |
| `keywords` | list[str] | 15-20 searchable tags |
| `text_safe_zones` | str | `top` / `bottom` / `top_and_bottom` / `center` |
| `face_position` | str | `top` / `center` / `bottom` / `none` |
| `aspect_ratio` | str | `vertical` / `horizontal` / `square` |
| `recommended_text_color` | str | `white` / `yellow` |
| `has_existing_text_overlay` | bool | Whether the video already has text |

---

## Cost Estimates

> Based on Gemini 2.5 Flash via OpenRouter pricing: $0.15/M input, $0.60/M output

| Mode | Est. cost per video | 100 videos |
|------|--------------------|----|
| Full video + audio | ~$0.005–0.02 | ~$0.50–2.00 |
| Thumbnail only | ~$0.0005–0.002 | ~$0.05–0.20 |

> Script generation (GPT-OSS-120B): ~$0.001–0.003 per meme

---

## Tests

```bash
pip install pytest pytest-asyncio
python -m pytest tests/ -v
```

---

## Requirements

- Python 3.11+
- FFmpeg (installed system-wide)
- A valid `OPENROUTER_API_KEY`
