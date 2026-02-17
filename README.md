# 🎬 Meemer Meemer

AI-powered meme video generator — scrapes news headlines, writes comedy scripts via LLM, matches them to meme templates using RAG, and renders the final video.

## Pipeline

```
News RSS → LLM Script → ChromaDB RAG Match → FFmpeg Render → Meme Video
```

| Stage | What it does |
|-------|-------------|
| **A — Scrape** | Pulls headlines from RSS feeds (tech, world, business, etc.) |
| **B — Script** | LLM (`gpt-oss-120b` via OpenRouter) writes setup + punchline |
| **C — Match** | ChromaDB vector search finds the best meme template |
| **D — Render** | FFmpeg overlays text on the matched video |

## Files

| File | Purpose |
|------|---------|
| `memer.py` | Main pipeline — scrape, script, match, render (CLI) |
| `setup_rag.py` | One-time setup — annotate videos with Gemini Flash + build ChromaDB index |
| `telegram_dl.py` | Download meme videos from a Telegram channel |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENROUTER_API_KEY=sk-or-...
```

### Build the RAG Index (one-time)

1. Put meme videos in `./video/`
2. Run: `python setup_rag.py annotate` → annotates videos via Gemini
3. Run: `python setup_rag.py build` → builds ChromaDB index

### Generate Memes

```bash
# Auto-scrape headlines and generate
python memer.py auto

# From a specific headline
python memer.py run "Breaking: AI takes over the world"

# Search the meme index
python memer.py search "confused reaction"
```

### Download Videos from Telegram (optional)

Add to `.env`:
```
TELEGRAM_API_ID=...
TELEGRAM_API_HASH=...
TELEGRAM_CHANNEL=@channelname
```
Then: `python telegram_dl.py`

## Requirements

- Python 3.10+
- FFmpeg installed (`sudo apt install ffmpeg`)
- OpenRouter API key
