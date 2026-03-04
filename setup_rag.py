#!/usr/bin/env python3
"""
setup_rag.py — Annotate meme videos + build ChromaDB RAG index. Run once.

Combines video annotation (Gemini 2.5 Flash) and RAG index building into one script.

Usage:
    python setup_rag.py annotate                  # Annotate all videos (full video+audio)
    python setup_rag.py annotate --thumb-only     # Cheaper thumbnail-only mode
    python setup_rag.py annotate --dry-run        # Scan only, no API calls
    python setup_rag.py build                     # Build RAG index from annotations
    python setup_rag.py build --reset             # Wipe + rebuild index
    python setup_rag.py all                       # Annotate then build
    python setup_rag.py all --reset               # Full re-annotation + rebuild
"""

import asyncio
import base64
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import chromadb
from dotenv import load_dotenv
from openai import AsyncOpenAI

# ══════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

load_dotenv()
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not API_KEY:
    print("✗ OPENROUTER_API_KEY not set. Add it to .env or export it.", file=sys.stderr)
    sys.exit(1)

BASE_URL = "https://openrouter.ai/api/v1"
ANNOTATION_MODEL = os.environ.get("SETUP_ANNOTATION_MODEL", "google/gemini-2.5-flash")

VIDEO_FOLDER = Path(os.environ.get("MEMER_VIDEO_DIR", "./video"))
OUTPUT_FILE = Path(os.environ.get("SETUP_OUTPUT_FILE", "meme_dataset.jsonl"))
USAGE_FILE = Path("usage_report.json")
CHROMA_DIR = os.environ.get("MEMER_CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = "meme_videos"

# Retry / concurrency config
ANNOTATION_MAX_RETRIES = 5
ANNOTATION_RETRY_BASE_WAIT = 5   # seconds; doubles each attempt (exponential backoff)
ANNOTATION_TIMEOUT_WAIT = 3

# Max video size in bytes before transcoding for the API
MAX_VIDEO_BYTES = 4 * 1024 * 1024  # 4 MB

# Pricing (Gemini 2.5 Flash via OpenRouter, per 1M tokens)
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60

# ══════════════════════════════════════════════════════════════
#  ANNOTATION PROMPT
# ══════════════════════════════════════════════════════════════

ANNOTATION_PROMPT = """You are analyzing a meme video template. Watch the ENTIRE video including the audio track carefully.

Return a PURE JSON object (no markdown, no code fences) with ALL of these fields:
{
  "template_name": "Exact name of this meme format (e.g. 'Distracted Boyfriend', 'This is Fine', 'GTA San Andreas - Ah Shit Here We Go Again')",
  "ocr_text": "All visible text/captions in the video, or 'none' if there is no text",
  "visual_description": "Detailed description of what happens visually across the full video. Mention key characters, actions, camera movements, transitions, and scene changes",
  "audio_description": "What does the audio contain? Describe any: background music genre/mood, sound effects, dialogue/speech, silence. Say 'silent' if no audio",
  "punchline_moment": "At what point in the video does the funniest/most dramatic moment occur? e.g. 'at the end when the character turns around' or 'the sudden cut at 3 seconds'",
  "motion_pattern": "still | slow | moderate | fast | chaotic (how much movement/action is in the video)",
  "video_duration_estimate": "short (<3s) | medium (3-8s) | long (>8s)",
  "meaning": "The underlying joke, metaphor, or emotional beat this meme conveys. Be specific about WHEN and WHY someone would use this",
  "sentiment": "positive | negative | neutral",
  "humor_type": ["list", "of", "humor styles from: sarcastic, wholesome, dark, surreal, self-deprecating, absurd, relatable, dramatic, smug, confused, panic, deadpan, ironic, schadenfreude"],
  "usage_scenario": "Describe 3 specific real-world situations where this meme template fits perfectly. Be creative and specific",
  "emotional_arc": "What emotion does the viewer feel at the START vs the END? e.g. 'calm → shock', 'confusion → realization', 'tension → relief'",
  "keywords": ["list", "of", "15-20", "searchable", "tags", "including", "emotions", "situations", "characters", "themes"],
  "aspect_ratio": "vertical | horizontal | square",
  "text_safe_zones": "top | bottom | top_and_bottom | center | none (where can overlay text be placed WITHOUT blocking the key visual subject)",
  "face_position": "top | center | bottom | none (where is the main face/subject in frame)",
  "background_brightness": "dark | medium | bright (overall brightness of the background behind the subject)",
  "recommended_text_color": "white | yellow (what color text would be most readable)",
  "has_existing_text_overlay": false,
  "related_memes": ["list", "of", "similar", "meme templates"]
}
Return ONLY valid JSON. No markdown. No explanation."""


# ══════════════════════════════════════════════════════════════
#  ANNOTATION HELPERS
# ══════════════════════════════════════════════════════════════


def _load_done(output_file: Path) -> set[str]:
    """Return filenames already present in the output JSONL (for resuming)."""
    done: set[str] = set()
    if output_file.exists():
        with open(output_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line).get("filename", ""))
                    except json.JSONDecodeError:
                        pass
    return done


def _discover_videos(folder: Path) -> list[dict]:
    """Return list of dicts with video_path, thumb_path, filename for all MP4s."""
    videos = []
    for mp4 in sorted(folder.glob("*.mp4")):
        thumb = Path(str(mp4) + "_thumb.jpg")
        videos.append({
            "video_path": mp4,
            "thumb_path": thumb if thumb.exists() else None,
            "filename": mp4.name,
        })
    return videos


def _file_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _compress_video(src: Path) -> Path:
    """Compress a video to <4MB using FFmpeg. Returns path to temp file."""
    tmp = Path(tempfile.mktemp(suffix=".mp4"))
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-vf", "scale='min(480,iw)':-2",
         "-b:v", "500k", "-b:a", "64k", "-preset", "ultrafast", str(tmp)],
        capture_output=True, timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg compression failed for {src.name}:\n{r.stderr[-300:]}")
    return tmp


async def _annotate_one(
    client: AsyncOpenAI,
    video_info: dict,
    thumb_only: bool,
    sem: asyncio.Semaphore,
) -> Optional[dict]:
    """Annotate a single video with exponential backoff on rate limits."""
    async with sem:
        fname = video_info["filename"]
        try:
            content_parts = []
            if thumb_only:
                if not video_info["thumb_path"]:
                    log.warning("No thumbnail for %s — skipping", fname)
                    return None
                b64 = _file_b64(video_info["thumb_path"])
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )
            else:
                video_path: Path = video_info["video_path"]
                sz = video_path.stat().st_size
                tmp_path: Optional[Path] = None
                try:
                    if sz > MAX_VIDEO_BYTES:
                        tmp_path = _compress_video(video_path)
                        b64 = _file_b64(tmp_path)
                    else:
                        b64 = _file_b64(video_path)
                finally:
                    if tmp_path and tmp_path.exists():
                        tmp_path.unlink()
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:video/mp4;base64,{b64}"}}
                )

            content_parts.append({"type": "text", "text": ANNOTATION_PROMPT})

            t0 = time.time()
            response = None
            for attempt in range(ANNOTATION_MAX_RETRIES):
                try:
                    response = await client.chat.completions.create(
                        model=ANNOTATION_MODEL,
                        messages=[{"role": "user", "content": content_parts}],
                        response_format={"type": "json_object"},
                    )
                    break
                except Exception as e:
                    err = str(e)
                    if "429" in err or "rate" in err.lower():
                        wait = ANNOTATION_RETRY_BASE_WAIT * (2 ** attempt)
                        log.warning("Rate limit on %s, waiting %ds (attempt %d/%d)",
                                    fname, wait, attempt + 1, ANNOTATION_MAX_RETRIES)
                        await asyncio.sleep(wait)
                    elif "timeout" in err.lower():
                        wait = ANNOTATION_TIMEOUT_WAIT * (2 ** attempt)
                        log.warning("Timeout on %s, retrying in %ds (attempt %d/%d)",
                                    fname, wait, attempt + 1, ANNOTATION_MAX_RETRIES)
                        await asyncio.sleep(wait)
                    else:
                        raise

            if response is None:
                log.error("%s: Failed after %d retries", fname, ANNOTATION_MAX_RETRIES)
                return None

            elapsed = time.time() - t0
            raw = response.choices[0].message.content.strip()

            # Strip accidental markdown code fences
            if raw.startswith("```"):
                lines = raw.split("\n")
                end_idx = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
                raw = "\n".join(lines[1:end_idx])

            data = json.loads(raw)
            data["filename"] = fname
            data["_elapsed_sec"] = round(elapsed, 2)
            data["_mode"] = "thumbnail" if thumb_only else "full_video"

            usage: dict = {}
            if response.usage:
                usage = {
                    "input_tokens": response.usage.prompt_tokens or 0,
                    "output_tokens": response.usage.completion_tokens or 0,
                    "total_tokens": response.usage.total_tokens or 0,
                }
            data["_usage"] = usage

            tpl = data.get("template_name", "?")
            audio = data.get("audio_description", "?")[:40]
            print(f"  ✓ {fname} → {tpl} | audio: {audio} ({elapsed:.1f}s)")
            return data

        except json.JSONDecodeError as e:
            log.error("%s: JSON parse error: %s", fname, e)
            return None
        except Exception as e:
            log.error("%s: %s", fname, e)
            return None


async def run_annotate(
    thumb_only: bool = False,
    dry_run: bool = False,
    batch_size: int = 3,
) -> None:
    """Annotate all unannotated videos in VIDEO_FOLDER."""
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    videos = _discover_videos(VIDEO_FOLDER)
    print(f"Found {len(videos)} videos in {VIDEO_FOLDER}/")
    print(f"Mode: {'thumbnail only' if thumb_only else 'FULL VIDEO + AUDIO'}")
    print(f"Model: {ANNOTATION_MODEL} via OpenRouter")

    done = _load_done(OUTPUT_FILE)
    remaining = [v for v in videos if v["filename"] not in done]
    print(f"Already annotated: {len(done)}, remaining: {len(remaining)}")

    if dry_run:
        print("\n[DRY RUN] Would annotate these videos:")
        for v in remaining[:10]:
            sz = v["video_path"].stat().st_size / 1024
            print(f"  {v['filename']} ({sz:.0f} KB)")
        if len(remaining) > 10:
            print(f"  ... and {len(remaining) - 10} more")
        est_in = len(remaining) * (500 if thumb_only else 5000)
        est_out = len(remaining) * 500
        est_cost = (est_in / 1e6) * PRICE_INPUT_PER_M + (est_out / 1e6) * PRICE_OUTPUT_PER_M
        print(f"\nEstimated cost: ~${est_cost:.4f}")
        return

    if not remaining:
        print("All videos already annotated!")
        return

    # Rate limit mitigation: process in chunks with a semaphore
    sem = asyncio.Semaphore(batch_size)
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "count": 0}
    failed = 0
    t_start = time.time()

    chunk = batch_size * 2
    for i in range(0, len(remaining), chunk):
        batch = remaining[i:i + chunk]
        bn = i // chunk + 1
        tb = (len(remaining) + chunk - 1) // chunk
        print(f"\nBatch {bn}/{tb} ({len(batch)} videos)...")

        tasks = [_annotate_one(client, v, thumb_only, sem) for v in batch]
        results = await asyncio.gather(*tasks)

        # Write results atomically by appending to the JSONL file
        with open(OUTPUT_FILE, "a") as f:
            for res in results:
                if res is not None:
                    usage = res.pop("_usage", {})
                    f.write(json.dumps(res) + "\n")
                    f.flush()  # flush after each line so partial results survive crashes
                    total_usage["input_tokens"] += usage.get("input_tokens", 0)
                    total_usage["output_tokens"] += usage.get("output_tokens", 0)
                    total_usage["total_tokens"] += usage.get("total_tokens", 0)
                    total_usage["count"] += 1
                else:
                    failed += 1

        await asyncio.sleep(2)

    t_total = time.time() - t_start
    cost_in = (total_usage["input_tokens"] / 1e6) * PRICE_INPUT_PER_M
    cost_out = (total_usage["output_tokens"] / 1e6) * PRICE_OUTPUT_PER_M
    report = {
        "model": ANNOTATION_MODEL,
        "mode": "thumbnail" if thumb_only else "full_video+audio",
        "videos_annotated": total_usage["count"],
        "videos_failed": failed,
        "total_tokens": total_usage["total_tokens"],
        "estimated_cost_usd": round(cost_in + cost_out, 4),
        "total_time_sec": round(t_total, 1),
    }
    with open(USAGE_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*50}")
    print(f"✅ Annotated {total_usage['count']} videos in {t_total:.0f}s")
    if failed:
        print(f"⚠️  Failed: {failed}")
    print(f"💰 Cost: ${report['estimated_cost_usd']:.4f}")
    print(f"📁 Output: {OUTPUT_FILE}")


# ══════════════════════════════════════════════════════════════
#  RAG INDEX BUILDER
# ══════════════════════════════════════════════════════════════

# Fields included in the document text (for embedding / semantic search)
_DOC_FIELDS = [
    "meaning", "usage_scenario", "visual_description", "template_name",
    "ocr_text", "audio_description", "emotional_arc", "punchline_moment",
]
# Fields stored as filterable metadata in ChromaDB
_META_FIELDS = [
    "filename", "template_name", "sentiment", "ocr_text", "usage_scenario",
    "text_safe_zones", "face_position", "aspect_ratio", "recommended_text_color",
    "audio_description", "motion_pattern", "punchline_moment",
    "emotional_arc", "video_duration_estimate", "background_brightness",
]
_META_LIST_FIELDS = ["humor_type", "keywords", "related_memes"]


def _build_document(entry: dict) -> str:
    """Build the embedding document text (concatenation of rich semantic fields)."""
    parts = []
    for field in _DOC_FIELDS:
        val = entry.get(field, "")
        if val:
            parts.append(" ".join(str(v) for v in val) if isinstance(val, list) else str(val))
    kw = entry.get("keywords", [])
    if kw:
        parts.append("Keywords: " + ", ".join(str(k) for k in kw))
    humor = entry.get("humor_type", [])
    if humor:
        parts.append("Humor: " + ", ".join(str(h) for h in humor))
    return " | ".join(parts)


def _build_metadata(entry: dict) -> dict:
    """Build the ChromaDB metadata dict from a JSONL entry."""
    meta: dict = {}
    for field in _META_FIELDS:
        val = entry.get(field, "")
        if val:
            meta[field] = str(val)
    meta["has_existing_text_overlay"] = str(entry.get("has_existing_text_overlay", False)).lower()
    for field in _META_LIST_FIELDS:
        val = entry.get(field, [])
        if val and isinstance(val, list):
            meta[field] = ", ".join(str(v) for v in val)
    return meta


def run_build_rag(reset: bool = False, input_file: Optional[Path] = None) -> None:
    """Build ChromaDB index from annotation JSONL."""
    if input_file is None:
        input_file = OUTPUT_FILE

    if not input_file.exists():
        print(f"✗ Dataset not found: {input_file}")
        print(f"  Run: python setup_rag.py annotate")
        return

    entries = []
    with open(input_file) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    log.warning("Skipping invalid JSON on line %d", i + 1)
    print(f"Loaded {len(entries)} entries from {input_file}")

    if not entries:
        print("✗ No entries to index.")
        return

    if reset and Path(CHROMA_DIR).exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"🗑  Wiped {CHROMA_DIR}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Meme video RAG index"},
    )

    existing = collection.count()
    print(f"Collection '{COLLECTION_NAME}' has {existing} existing entries")

    ids, documents, metadatas = [], [], []
    for entry in entries:
        doc_id = entry.get("filename", f"unknown_{len(ids)}")
        doc_text = _build_document(entry)
        meta = _build_metadata(entry)
        if doc_text.strip():
            ids.append(doc_id)
            documents.append(doc_text)
            metadatas.append(meta)

    BATCH = 500
    for i in range(0, len(ids), BATCH):
        bi = ids[i:i + BATCH]
        bd = documents[i:i + BATCH]
        bm = metadatas[i:i + BATCH]
        collection.upsert(ids=bi, documents=bd, metadatas=bm)
        print(f"  Indexed batch {i // BATCH + 1} ({len(bi)} entries)")

    print(f"\n✅ Done! Collection now has {collection.count()} entries")
    print(f"📁 Stored in {CHROMA_DIR}/")


# ══════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="setup_rag.py — Annotate videos + build RAG index",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Commands:
  annotate    Annotate videos with Gemini 2.5 Flash
  build       Build ChromaDB index from annotations
  all         Annotate then build
""",
    )
    parser.add_argument("command", choices=["annotate", "build", "all"], help="What to do")
    parser.add_argument("--thumb-only", action="store_true", help="Thumbnail-only (cheaper)")
    parser.add_argument("--dry-run", action="store_true", help="Scan only, no API calls")
    parser.add_argument("--batch-size", type=int, default=3,
                        help="Concurrent annotation requests (default: 3)")
    parser.add_argument("--reset", action="store_true", help="Wipe and rebuild the RAG index")
    parser.add_argument("--input", type=Path, default=None,
                        help=f"JSONL file for build (default: {OUTPUT_FILE})")
    args = parser.parse_args()

    if args.command in ("annotate", "all"):
        asyncio.run(run_annotate(
            thumb_only=args.thumb_only,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
        ))

    if args.command in ("build", "all"):
        run_build_rag(reset=args.reset, input_file=args.input)


if __name__ == "__main__":
    main()
