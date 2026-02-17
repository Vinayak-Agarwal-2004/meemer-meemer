#!/usr/bin/env python3
"""
memer.py — Monolith meme generator: scrape news → write script → match template → render.

Designed to run headless on a server. Single file, no imports from local modules.

Usage:
    python memer.py "Elon Musk tweets about dogecoin"        # Single headline
    python memer.py --news 10                                # Scrape 10 headlines → memes
    python memer.py --news 5 --category tech                 # Tech news only
    python memer.py --news 5 --category politics,world       # Multi-category
    python memer.py --batch-random 5                         # Random test headlines
    python memer.py --search "sad moment"                    # Search RAG index only
    python memer.py --clean                                  # Clear output folder
"""

import os
import sys
import json
import time
import random
import argparse
import subprocess
import textwrap
import re

import feedparser
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

load_dotenv()
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not API_KEY:
    print("✗ OPENROUTER_API_KEY not set. Add it to .env or export it.", file=sys.stderr)
    sys.exit(1)
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-oss-120b"

VIDEO_FOLDER = "./video"
OUTPUT_FOLDER = "./output"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "meme_videos"

# ══════════════════════════════════════════════════════════════
#  MEME SCRIPT GENERATION (Stage B)
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a DERANGED meme scriptwriter who reacts to every piece of news like it's either the GREATEST or WORST thing to ever happen in human history. There is no middle ground.

Your job: take a news headline and write a meme script that captures the MOST EXTREME emotional reaction possible.

VOICE: You are the unhinged internet commenter, the guy who acts like gas prices going up means civilization is collapsing, or who celebrates a minor software update like it cured cancer. You take EVERYTHING to the absolute extreme. Every headline is either "we're all gonna make it" or "it's over."

Return a PURE JSON object (no markdown, no explanation) with exactly these fields:
{
  "setup": "The situation — frame it like the most dramatic moment in history (max 60 chars)",
  "punchline": "The extreme reaction — either peak euphoria or total meltdown (max 80 chars)",
  "tone": ["list", "of", "emotional tones"],
  "category": ["list", "of", "topic categories"],
  "joke_structure": "One of: dramatic_reveal | before_after | escalation | understatement | ironic_comparison | reaction"
}

RULES FOR MAXIMUM HUMOR:
- React like a COMPLETELY unhinged person would
- If the news is good: act like humanity just achieved enlightenment
- If the news is bad: act like the apocalypse is literally starting
- If the news is neutral: pick a side and GO ALL IN
- Use dramatic irony — the gap between reality and reaction IS the joke
- Channel the energy of someone who is either ascending to heaven or being dragged to hell
- Reference relatable internet culture: "we eating good tonight", "it's joever", "we're so back", "it's giving", "no cap"
- Think: how would the most dramatic person you know react to this headline?
- Be genuinely funny, not cringe — the humor comes from the ABSURD OVERREACTION
- Setup should feel like a movie trailer narration
- Punchline should hit like a physical impact
- Return ONLY valid JSON"""


def generate_script(headline: str) -> dict:
    """Stage B: Convert a news headline into a meme script via LLM."""
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"News headline: {headline}"},
        ],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(1).strip())
        else:
            raise ValueError(f"Could not parse LLM response as JSON: {raw[:200]}")

    for field in ["setup", "punchline", "tone", "category"]:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")
    if isinstance(data.get("tone"), str):
        data["tone"] = [data["tone"]]
    if isinstance(data.get("category"), str):
        data["category"] = [data["category"]]
    data["source_headline"] = headline
    return data


# ══════════════════════════════════════════════════════════════
#  TEMPLATE MATCHING (Stage C)
# ══════════════════════════════════════════════════════════════

EMBEDDING_WEIGHT = 0.60
TONE_WEIGHT = 0.25
SENTIMENT_WEIGHT = 0.15

TONE_SENTIMENT = {
    "panic": "negative", "dramatic": "negative", "shocked": "negative",
    "confused": "neutral", "sarcastic": "neutral", "smug": "neutral",
    "wholesome": "positive", "happy": "positive", "relieved": "positive",
    "dark": "negative", "sad": "negative", "angry": "negative",
}


def _build_query_text(script: dict) -> str:
    parts = []
    if script.get("setup"):
        parts.append(script["setup"])
    if script.get("punchline"):
        parts.append(script["punchline"])
    if script.get("tone"):
        parts.append("Tone: " + ", ".join(script["tone"]))
    if script.get("category"):
        parts.append("Category: " + ", ".join(script["category"]))
    return " | ".join(parts)


def _tone_overlap(script_tones: list, meta: dict) -> float:
    if not script_tones:
        return 0.0
    template_tones = set()
    for field in ("humor_type", "keywords"):
        val = meta.get(field, "")
        if val:
            template_tones.update(t.strip().lower() for t in val.split(","))
    script_set = set(t.lower() for t in script_tones)
    if not template_tones:
        return 0.0
    return len(script_set & template_tones) / max(len(script_set), 1)


def _sentiment_score(script: dict, meta: dict) -> float:
    script_sent = None
    for tone in script.get("tone", []):
        if tone.lower() in TONE_SENTIMENT:
            script_sent = TONE_SENTIMENT[tone.lower()]
            break
    if not script_sent:
        return 0.5
    tpl_sent = meta.get("sentiment", "neutral")
    if script_sent == tpl_sent:
        return 1.0
    return 0.5 if tpl_sent == "neutral" else 0.0


def match_templates(script: dict, top_k: int = 5) -> list[dict]:
    """Stage C: Match a meme script to the best templates from ChromaDB."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        raise RuntimeError(f"Collection '{COLLECTION_NAME}' not found. Run setup_rag.py first.")

    count = collection.count()
    if count == 0:
        raise RuntimeError("No memes in the index. Run setup_rag.py first.")

    query_text = _build_query_text(script)
    fetch_k = min(top_k * 4, count)
    results = collection.query(query_texts=[query_text], n_results=fetch_k)

    candidates = []
    for doc_id, distance, metadata in zip(
        results["ids"][0], results["distances"][0], results["metadatas"][0]
    ):
        emb_sim = 1 / (1 + distance)
        tone_sc = _tone_overlap(script.get("tone", []), metadata)
        sent_sc = _sentiment_score(script, metadata)
        final = EMBEDDING_WEIGHT * emb_sim + TONE_WEIGHT * tone_sc + SENTIMENT_WEIGHT * sent_sc
        candidates.append({
            "score": round(final, 4),
            "filename": metadata.get("filename", doc_id),
            "template_name": metadata.get("template_name", "Unknown"),
            "usage_scenario": metadata.get("usage_scenario", ""),
            "text_safe_zones": metadata.get("text_safe_zones", "top_and_bottom"),
            "face_position": metadata.get("face_position", "center"),
            "aspect_ratio": metadata.get("aspect_ratio", "vertical"),
            "recommended_text_color": metadata.get("recommended_text_color", "white"),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


# ══════════════════════════════════════════════════════════════
#  RENDERING (Stage D)
# ══════════════════════════════════════════════════════════════

DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FALLBACK_FONTS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-Bold.ttf",
]
BORDER_W = 4
TEXT_PAD = 20


def _find_font() -> str:
    if os.path.exists(DEFAULT_FONT):
        return DEFAULT_FONT
    for f in FALLBACK_FONTS:
        if os.path.exists(f):
            return f
    r = subprocess.run(["find", "/usr/share/fonts", "-name", "*.ttf", "-type", "f"],
                       capture_output=True, text=True, timeout=5)
    fonts = r.stdout.strip().split("\n")
    return fonts[0] if fonts and fonts[0] else ""


def _video_dims(path: str) -> tuple[int, int]:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path],
        capture_output=True, text=True, timeout=10,
    )
    try:
        w, h = r.stdout.strip().split("x")
        return int(w), int(h)
    except (ValueError, IndexError):
        return 720, 1280


def _esc(text: str) -> str:
    text = text.replace("\\", "\\\\")
    text = text.replace("'", "'\\''")
    text = text.replace(":", "\\:")
    text = text.replace("%", "%%")
    text = text.replace('"', '\\"')
    return text


def _wrap(text: str, max_chars: int = 35) -> str:
    return "\n".join(textwrap.wrap(text, width=max_chars))


def _font_size(w: int, h: int, aspect: str) -> int:
    ref = min(w, h)
    if aspect == "horizontal":
        s = int(ref * 0.055)
    elif aspect == "square":
        s = int(ref * 0.05)
    else:
        s = int(ref * 0.06)
    return max(20, min(56, s))


def _layout(safe: str, vid_h: int, fs: int, setup_n: int, punch_n: int) -> dict:
    line_h = int(fs * 1.4)
    sb = (setup_n * line_h) + (TEXT_PAD * 2)
    pb = (punch_n * line_h) + (TEXT_PAD * 2)
    L = {"setup_bar_h": sb, "punch_bar_h": pb}

    if safe == "top":
        L["setup_bar_y"] = 0; L["setup_text_y"] = TEXT_PAD
        L["punch_bar_y"] = sb + 4; L["punch_text_y"] = sb + 4 + TEXT_PAD
    elif safe == "bottom":
        L["punch_bar_y"] = vid_h - pb; L["punch_text_y"] = vid_h - pb + TEXT_PAD
        L["setup_bar_y"] = vid_h - pb - sb - 4; L["setup_text_y"] = vid_h - pb - sb - 4 + TEXT_PAD
    elif safe == "center":
        total = sb + pb + 8; start = (vid_h - total) // 2
        L["setup_bar_y"] = start; L["setup_text_y"] = start + TEXT_PAD
        L["punch_bar_y"] = start + sb + 8; L["punch_text_y"] = start + sb + 8 + TEXT_PAD
    else:  # top_and_bottom or none
        L["setup_bar_y"] = 0; L["setup_text_y"] = TEXT_PAD
        L["punch_bar_y"] = vid_h - pb; L["punch_text_y"] = vid_h - pb + TEXT_PAD
    return L


def render_meme(video_filename: str, setup_text: str, punchline_text: str,
                text_safe_zones="top_and_bottom", face_position="center",
                aspect_ratio="vertical", recommended_text_color="white",
                font_size=None, color=None) -> str:
    """Stage D: Render text overlays on a meme video template."""
    video_path = os.path.join(VIDEO_FOLDER, video_filename)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    base = os.path.splitext(video_filename)[0]
    output_path = os.path.join(OUTPUT_FOLDER, f"meme_{base}.mp4")

    font = _find_font()
    if not font:
        raise RuntimeError("No TTF fonts found.")

    vid_w, vid_h = _video_dims(video_path)
    tc = color or recommended_text_color or "white"
    fs = font_size or _font_size(vid_w, vid_h, aspect_ratio)

    usable_w = vid_w - (TEXT_PAD * 4)
    max_chars = max(15, int(usable_w / (fs * 0.7)))
    sw = _wrap(setup_text, max_chars)
    pw = _wrap(punchline_text, max_chars)
    se = _esc(sw)
    pe = _esc(pw)
    sn = sw.count("\n") + 1
    pn = pw.count("\n") + 1

    lay = _layout(text_safe_zones, vid_h, fs, sn, pn)

    filters = [
        f"drawbox=x=0:y={lay['setup_bar_y']}:w=iw:h={lay['setup_bar_h']}:color=black@0.55:t=fill",
        f"drawtext=fontfile='{font}':text='{se}':fontsize={fs}:fontcolor={tc}"
        f":borderw={BORDER_W}:bordercolor=black:x=(w-text_w)/2:y={lay['setup_text_y']}",
        f"drawbox=x=0:y={lay['punch_bar_y']}:w=iw:h={lay['punch_bar_h']}:color=black@0.55:t=fill",
        f"drawtext=fontfile='{font}':text='{pe}':fontsize={fs}:fontcolor={tc}"
        f":borderw={BORDER_W}:bordercolor=black:x=(w-text_w)/2:y={lay['punch_text_y']}",
    ]

    cmd = ["ffmpeg", "-y", "-i", video_path, "-vf", ",".join(filters),
           "-codec:a", "copy", "-preset", "ultrafast", "-q:v", "5", output_path]

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr[-500:]}")
    return output_path


# ══════════════════════════════════════════════════════════════
#  NEWS SCRAPING
# ══════════════════════════════════════════════════════════════

FEEDS = {
    "tech": [
        ("TechCrunch", "https://techcrunch.com/feed/"),
        ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
        ("The Verge", "https://www.theverge.com/rss/index.xml"),
        ("Wired", "https://www.wired.com/feed/rss"),
        ("Hacker News 100+", "https://hnrss.org/frontpage?points=100"),
        ("Engadget", "https://www.engadget.com/rss.xml"),
    ],
    "politics": [
        ("CNN Politics", "http://rss.cnn.com/rss/cnn_allpolitics.rss"),
        ("NPR Politics", "https://feeds.npr.org/1014/rss.xml"),
        ("POLITICO", "https://rss.politico.com/politics-news.xml"),
        ("The Hill", "https://thehill.com/feed/"),
        ("Fox News Politics", "https://moxie.foxnews.com/google-publisher/politics.xml"),
        ("BBC Politics", "https://feeds.bbci.co.uk/news/politics/rss.xml"),
    ],
    "world": [
        ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
        ("France 24", "https://www.france24.com/en/rss"),
        ("DW News", "https://rss.dw.com/rdf/rss-en-all"),
    ],
    "finance": [
        ("CNBC", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ],
    "india": [
        ("Times of India", "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"),
        ("The Hindu", "https://www.thehindu.com/feeder/default.rss"),
        ("Indian Express", "https://indianexpress.com/feed/"),
        ("India Today", "https://www.indiatoday.in/rss/home"),
    ],
    "sports": [
        ("ESPN", "https://www.espn.com/espn/rss/news"),
        ("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ],
    "entertainment": [
        ("Variety", "https://variety.com/feed/"),
    ],
}

ALL_CATEGORIES = list(FEEDS.keys())


def scrape_headlines(categories=None, max_per_feed=8, max_total=50):
    """Scrape headlines from RSS feeds."""
    if categories is None:
        categories = ALL_CATEGORIES

    all_h = []
    for cat in categories:
        feeds = FEEDS.get(cat, [])
        if not feeds:
            print(f"  ⚠ Unknown category: {cat}")
            continue
        print(f"📡 Scraping {cat} ({len(feeds)} feeds)...")
        for name, url in feeds:
            try:
                feed = feedparser.parse(url)
                count = 0
                for entry in feed.entries[:max_per_feed]:
                    title = entry.get("title", "").strip()
                    if not title or len(title) < 15:
                        continue
                    title = title.replace("\n", " ").replace("  ", " ")
                    if " - " in title and title.index(" - ") < 15:
                        title = title.split(" - ", 1)[1].strip()
                    all_h.append({"headline": title, "source": name, "category": cat})
                    count += 1
                print(f"  {'✓' if count else '✗'} {name}: {count} headlines")
            except Exception as e:
                print(f"  ✗ {name}: {e}")

    # Dedupe
    seen = set()
    unique = []
    for h in all_h:
        key = h["headline"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(h)
    random.shuffle(unique)
    result = unique[:max_total]
    print(f"\n📰 {len(result)} unique headlines (from {len(all_h)} raw)")
    return result


# ══════════════════════════════════════════════════════════════
#  RAG SEARCH (standalone)
# ══════════════════════════════════════════════════════════════

def search_rag(query: str, top_k: int = 5):
    """Search the meme index and print results."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print(f"✗ Collection not found. Run setup_rag.py first.")
        return

    count = collection.count()
    print(f"Searching {count} memes for: \"{query}\"\n")
    results = collection.query(query_texts=[query], n_results=min(top_k, count) or 1)

    if not results["ids"][0]:
        print("No results.")
        return

    print(f"{'#':<4} {'Score':<8} {'Template':<35} {'Filename'}")
    print("─" * 90)
    for i, (doc_id, dist, meta) in enumerate(
        zip(results["ids"][0], results["distances"][0], results["metadatas"][0])
    ):
        tpl = meta.get("template_name", "Unknown")[:33]
        fname = meta.get("filename", doc_id)
        score = 1 / (1 + dist)
        usage = meta.get("usage_scenario", "")
        print(f"{i+1:<4} {score:<8.3f} {tpl:<35} {fname}")
        if usage:
            print(f"     └─ {usage[:80]}")
        print()

    if results["documents"][0]:
        print("─" * 90)
        print(f"🏆 Best match context:\n   {results['documents'][0][0][:300]}")


# ══════════════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════════════

RANDOM_HEADLINES = [
    "Stock market drops 8% after AI regulation bill passes",
    "Elon Musk tweets about dogecoin causing 200% spike",
    "Student submits homework written entirely by ChatGPT and gets an A+",
    "Netflix raises prices again for the 5th time this year",
    "New iPhone costs $2000 and doesnt include a charger",
    "Developer deploys to production on a Friday at 5pm",
    "WiFi goes down during the most important Zoom meeting",
    "India beats Australia in cricket World Cup final",
    "Exam results come out and you passed by 1 mark",
    "Your crush texts you back after 3 months",
    "Boss schedules a meeting that could have been an email",
    "NASA finds water on Mars but your city has water shortage",
    "Gym membership renewed but you went only twice",
    "Alarm didnt ring and you wake up 2 hours late for work",
    "Government announces free WiFi but the speed is 2 Mbps",
    "AI replaces half the jobs but creates new job called AI supervisor",
    "Rent increases by 30% but salary increases by 2%",
    "You finally fix a bug after 6 hours and it was a missing semicolon",
    "Friend says lets split the bill equally after ordering the most expensive dish",
    "Your favorite show gets cancelled after a cliffhanger season finale",
]


def run_pipeline(headline: str, verbose: bool = True) -> dict:
    """Run the full pipeline for one headline."""
    result = {"headline": headline, "success": False}
    try:
        if verbose:
            print(f"\n{'='*60}")
            print(f"📰 Headline: {headline}")
            print(f"{'='*60}")
            print(f"\n⏳ Stage B: Generating meme script...")

        t0 = time.time()
        script = generate_script(headline)
        t_script = time.time() - t0

        if verbose:
            print(f"   ✓ Setup:     {script['setup']}")
            print(f"   ✓ Punchline: {script['punchline']}")
            print(f"   ✓ Tone:      {', '.join(script.get('tone', []))}")
            print(f"   ✓ Time:      {t_script:.1f}s")

        result["script"] = script

        if verbose:
            print(f"\n⏳ Stage C: Matching template...")
        t0 = time.time()
        matches = match_templates(script, top_k=3)
        t_match = time.time() - t0

        best = matches[0]
        if verbose:
            print(f"   ✓ Best:  {best['template_name']} (score: {best['score']:.4f})")
            print(f"   ✓ File:  {best['filename']}")
            if len(matches) > 1:
                print(f"   ✓ Runner-up: {matches[1]['template_name']} ({matches[1]['score']:.4f})")
            print(f"   ✓ Time:  {t_match:.2f}s")

        result["match"] = best

        if verbose:
            print(f"\n⏳ Stage D: Rendering meme...")
        t0 = time.time()
        output_path = render_meme(
            video_filename=best["filename"],
            setup_text=script["setup"],
            punchline_text=script["punchline"],
            text_safe_zones=best.get("text_safe_zones", "top_and_bottom"),
            face_position=best.get("face_position", "center"),
            aspect_ratio=best.get("aspect_ratio", "vertical"),
            recommended_text_color=best.get("recommended_text_color", "white"),
        )
        t_render = time.time() - t0

        if verbose:
            print(f"   ✓ Output: {output_path}")
            print(f"   ✓ Time:   {t_render:.1f}s")

        result["output_path"] = output_path
        result["success"] = True
        result["timing"] = {
            "script_gen": round(t_script, 2),
            "matching": round(t_match, 3),
            "rendering": round(t_render, 2),
            "total": round(t_script + t_match + t_render, 2),
        }
        if verbose:
            total = t_script + t_match + t_render
            print(f"\n✅ Done in {total:.1f}s → {output_path}")

    except Exception as e:
        result["error"] = str(e)
        if verbose:
            print(f"\n✗ Error: {e}")
    return result


def run_batch(headlines: list[dict | str], verbose=True) -> list[dict]:
    """Run pipeline for multiple headlines. Each item is str or dict with 'headline' key."""
    items = []
    for h in headlines:
        if isinstance(h, str):
            items.append({"headline": h, "source": "manual", "category": ""})
        else:
            items.append(h)

    total = len(items)
    print(f"\n{'#'*60}")
    print(f"# BATCH MEME GENERATION — {total} headlines")
    print(f"{'#'*60}")

    results = []
    for i, item in enumerate(items):
        print(f"\n[{i+1}/{total}] {item['headline'][:70]}")
        r = run_pipeline(item["headline"], verbose=verbose)
        r["source"] = item.get("source", "")
        r["category"] = item.get("category", "")
        results.append(r)
        if i < total - 1:
            time.sleep(1)

    success = sum(1 for r in results if r["success"])
    print(f"\n{'='*60}")
    print(f"📊 BATCH SUMMARY")
    print(f"{'='*60}")
    print(f"   Total:     {total}")
    print(f"   Success:   {success}")
    print(f"   Failed:    {total - success}")
    if success > 0:
        avg = sum(r.get("timing", {}).get("total", 0) for r in results if r["success"]) / success
        print(f"   Avg time:  {avg:.1f}s per meme")

    log_path = os.path.join(OUTPUT_FOLDER, "batch_results.json")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"   Log:       {log_path}")

    if success > 0:
        print(f"\n📁 Generated memes:")
        for r in results:
            if r["success"]:
                print(f"   ✓ {r['output_path']}")
    return results


# ══════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="memer.py — Scrape news, generate memes. All-in-one.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python memer.py "Elon Musk buys Mars"
  python memer.py --news 5
  python memer.py --news 10 --category tech,politics
  python memer.py --batch-random 5
  python memer.py --search "sad crying moment"
  python memer.py --clean
""",
    )
    parser.add_argument("headline", nargs="?", help="Single headline to memeify")
    parser.add_argument("--news", type=int, metavar="N", help="Scrape N headlines from RSS and generate memes")
    parser.add_argument("--category", type=str, default=None,
                        help=f"RSS categories: {', '.join(ALL_CATEGORIES)} (comma-separated)")
    parser.add_argument("--batch-random", type=int, metavar="N", help="Generate N memes from random test headlines")
    parser.add_argument("--search", type=str, metavar="QUERY", help="Search the RAG index (no meme generation)")
    parser.add_argument("--clean", action="store_true", help="Delete all files in output/")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    args = parser.parse_args()

    if args.clean:
        import glob
        files = glob.glob(os.path.join(OUTPUT_FOLDER, "*"))
        for f in files:
            os.remove(f)
        print(f"🗑  Cleaned {len(files)} files from {OUTPUT_FOLDER}/")
        return

    if args.search:
        search_rag(args.search)
        return

    if args.news:
        cats = [c.strip() for c in args.category.split(",")] if args.category else None
        headlines = scrape_headlines(categories=cats, max_total=args.news)
        if not headlines:
            print("✗ No headlines scraped!")
            sys.exit(1)
        run_batch(headlines, verbose=not args.quiet)

    elif args.batch_random:
        n = min(args.batch_random, len(RANDOM_HEADLINES))
        hl = random.sample(RANDOM_HEADLINES, n)
        run_batch(hl, verbose=not args.quiet)

    elif args.headline:
        run_pipeline(args.headline, verbose=not args.quiet)

    else:
        parser.error("Provide a headline, --news N, --batch-random N, --search QUERY, or --clean")


if __name__ == "__main__":
    main()
