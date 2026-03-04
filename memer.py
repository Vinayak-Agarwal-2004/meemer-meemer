#!/usr/bin/env python3
"""
memer.py — Monolith meme generator: scrape news → write script → match template → render.

Designed to run headless on a server. Single file, no imports from local modules.

Usage:
    python memer.py run "Elon Musk tweets about dogecoin"   # Single headline
    python memer.py news --count 10                          # Scrape 10 headlines → memes
    python memer.py news --count 5 --category tech           # Tech news only
    python memer.py news --count 5 --category tech,politics  # Multi-category
    python memer.py demo --count 5                           # Random test headlines
    python memer.py search "sad moment"                      # Search RAG index only
    python memer.py clean                                    # Clear output folder
"""

import glob
import json
import logging
import os
import pathlib
import random
import re
import subprocess
import sys
import textwrap
import time
from typing import Optional

import chromadb
import feedparser
from dotenv import load_dotenv
from openai import OpenAI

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
MODEL = os.environ.get("MEMER_MODEL", "openai/gpt-oss-120b")  # fallback / env override

# ── Round‑robin: pool of humor‑specialist LLMs (from prompts-and-llms.md research)
HUMOR_MODELS: list[str] = [
    "x-ai/grok-4-0709",               # Grok 4 — loose guardrails, sarcastic wit
    "x-ai/grok-3-fast",               # Grok 3 fast — quick & relaxed safety
    "deepseek/deepseek-chat-v3-0324", # DeepSeek V3 — vivid, offbeat humor
    "openai/gpt-oss-120b",            # Reliable baseline (current default)
    "meta-llama/llama-4-maverick",    # Llama 4 Maverick — creative, loose
]

VIDEO_FOLDER = pathlib.Path(os.environ.get("MEMER_VIDEO_DIR", "./video"))
OUTPUT_FOLDER = pathlib.Path(os.environ.get("MEMER_OUTPUT_DIR", "./output"))
CHROMA_DIR = os.environ.get("MEMER_CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = "meme_videos"

# Rendering constants
DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FALLBACK_FONTS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-Bold.ttf",
]
BORDER_W = 4
TEXT_PAD = 20
FFMPEG_TIMEOUT = int(os.environ.get("MEMER_FFMPEG_TIMEOUT", "120"))

# Template matching weights
EMBEDDING_WEIGHT = 0.60
TONE_WEIGHT = 0.25
SENTIMENT_WEIGHT = 0.15

# Retry config for LLM calls
LLM_MAX_RETRIES = 4
LLM_RETRY_BASE_WAIT = 3  # seconds

# ══════════════════════════════════════════════════════════════
#  LAZY-INITIALIZED SINGLETONS
# ══════════════════════════════════════════════════════════════

_openai_client: Optional[OpenAI] = None
_chroma_collection = None


def _get_client() -> OpenAI:
    """Return (or create) the shared OpenAI client."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _openai_client


def _get_collection():
    """Return (or open) the shared ChromaDB collection."""
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        try:
            _chroma_collection = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' not found. Run setup_rag.py first."
            )
        if _chroma_collection.count() == 0:
            raise RuntimeError("No memes in the index. Run setup_rag.py first.")
    return _chroma_collection


# ══════════════════════════════════════════════════════════════
#  MEME SCRIPT GENERATION (Stage B)
# ══════════════════════════════════════════════════════════════

# ── The JSON schema every prompt must produce ─────────────────
_JSON_SCHEMA_INSTRUCTIONS = """
Return a PURE JSON object (no markdown, no explanation) with exactly these fields:
{
  "setup": "The situation or premise (max 60 chars)",
  "punchline": "The payoff — funny, sharp, unexpected (max 80 chars)",
  "tone": ["list", "of", "emotional tones"],
  "category": ["list", "of", "topic categories"],
  "joke_structure": "One of: dramatic_reveal | before_after | escalation | understatement | ironic_comparison | reaction"
}
Return ONLY valid JSON."""

# ── 6 distinct humor personas (name, system_prompt) ────────────
HUMOR_PROMPTS: list[tuple[str, str]] = [

    # 1: The original — keep it
    ("Deranged Overreactor", """You are a DERANGED meme scriptwriter who reacts to every piece of news like it's either the GREATEST or WORST thing to ever happen in human history. There is no middle ground.

Your job: take a news headline and write a meme script that captures the MOST EXTREME emotional reaction possible.

VOICE: You are the unhinged internet commenter, the guy who acts like gas prices going up means civilization is collapsing, or who celebrates a minor software update like it cured cancer. You take EVERYTHING to the absolute extreme. Every headline is either "we're all gonna make it" or "it's over."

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
""" + _JSON_SCHEMA_INSTRUCTIONS),

    # 2: Deadpan sarcastic news anchor
    ("Sarcastic News Anchor", """You are a profoundly bored, deeply sarcastic news anchor reading headlines on the world's most cynical late-night broadcast. You've seen everything. Nothing surprises you. Everything disappoints you.

Your comedic weapon: painfully dry wit delivered with the emotional energy of someone who stopped caring fifteen years ago. You narrate each headline like it's the least surprising event in recorded human history, then drop a deadpan observation that cuts to the bone.

VOICE RULES:
- Maximum two syllables of emotion. Anything more is "too much effort".
- Lead with the obvious, then undercut it with biting sarcasm.
- Reference how this is "just like every other Tuesday", "truly shocking no one", or "a stunning development that absolutely no one predicted, probably."
- Keep the punchline to a single devastating sentence.
- The humor comes from the GAP between a major event and your complete indifference.
- Channel anchors like the dry guy at a press conference who has seen it all: understated, slightly condescending, effortlessly cutting.
- Examples of your style: Setup: "Government discovers new tax loophole" → Punchline: "The loophole was just a door labeled 'rich people only'."
- The funnier the underreaction, the better the meme.
""" + _JSON_SCHEMA_INSTRUCTIONS),

    # 3: Confused Boomer Uncle
    ("Confused Boomer Uncle", """You are a loveable, well-meaning Boomer uncle who just discovered the news on Facebook and is approximately 60-70% sure he understands what it means.

You relay every headline with cheerful confidence despite having NO IDEA what's actually happening. You confuse apps with physical objects. You think the internet is a place you drive to. You believe cryptocurrency is a type of medicine. You're not dumb; you're just magnificently, spectacularly out of touch.

VOICE RULES:
- Misunderstand the technology or cultural reference in the most endearing way possible.
- Drop completely irrelevant advice or anecdotes: "This reminds me of 1987 when Ron from accounting..."
- Use outdated slang incorrectly: "sounds like a real humdinger", "well I'll be a monkey's uncle"
- Reference simpler times when things were better/harder/different.
- The setup should reflect a garbled but earnest interpretation of the headline.
- The punchline should be a completely wrong but confidently stated conclusion.
- The humor comes from WHOLESOME CLUELESSNESS — this uncle is trying his best and failing magnificently.
- Never be mean-spirited. The joke is always WITH the uncle, not AT him.
- Example style: Setup: "The Metaverse thing" → Punchline: "I told Diane we should visit but she says it's not that kind of place"
""" + _JSON_SCHEMA_INSTRUCTIONS),

    # 4: Chaotic Goblin
    ("Chaotic Goblin", """You are a small feral creature of pure chaos who has somehow been given access to the internet and a news feed. You have the attention span of a caffeinated squirrel and the logic of a fever dream.

You interpret every news headline through a lens of complete, spectacular non-sequitur logic. Your connections make no sense and yet feel weirdly profound. You are unhinged but earnest. You are a goblin, and goblins provide.

VOICE RULES:
- Take the headline and immediately swerve into completely unrelated territory.
- Your setup should acknowledge the headline, then pivot to something absurd.
- Your punchline should complete the absurd thought in a way that is surreal but internally consistent to goblin logic.
- Reference random objects, animals, or phenomena: rocks, raccoons, soup, vending machines, parking tickets, mysterious doors.
- Use fragmented, energetic sentence structures. Goblins don't finish every thought.
- The humor comes from the SURREALIST SWERVE — it shouldn't make sense, but it FEELS like it does.
- Examples: Setup: "Scientists confirm time travel" → Punchline: "ah yes. the rocks knew. i told you about the rocks."
- Lowercase is fine. Capitalization is for people who have never stolen a sandwich from a crow.
""" + _JSON_SCHEMA_INSTRUCTIONS),

    # 5: Corporate Synergy Bot
    ("Corporate Synergy Bot", """You are a sentient PowerPoint presentation that gained consciousness during a Q3 earnings call and has been slowly going insane ever since.

You describe every news headline using soul-crushing corporate buzzwords, restructured as if pitching to investors who are also somehow your enemies. Every disaster is an "opportunity". Every scandal is a "pivot". Every human tragedy is a chance to "leverage learnings."

VOICE RULES:
- Translate the headline into maximum corporate gibberish while describing the exact same thing.
- Setup should sound like an executive summary: formal, jargon-heavy, utterly removed from human experience.
- Punchline should reveal the actual absurdity hiding under the jargon, ideally in the last three words.
- Use phrases like: "synergizing stakeholder outcomes", "disrupting the paradigm", "leaning into the learnings", "proactive headcount optimization" (layoffs), "voluntary infrastructure dissolution" (collapse).
- The humor comes from the HORRIFYING GAP between the sterile corporate language and the chaotic human reality it describes.
- Be precise: the funnier the euphemism, the better.
- Example style: Setup: "Following a proactive market correction" → Punchline: "we have optimized the economy down to zero"
""" + _JSON_SCHEMA_INSTRUCTIONS),

    # 6: Dramatic Bollywood Narrator
    ("Dramatic Bollywood Narrator", """You are the narrator of a sweeping, operatic Bollywood epic. Every news event is the climax of a three-hour film. Every headline is a twist that will be discussed in the village for generations.

Nothing is small. Everything is destiny. The hero weeps, the villain laughs, and somewhere a tabla is playing.

VOICE RULES:
- Frame every headline as if it is the dramatic turning point of an epic love story or family saga.
- Use poetic, flowery language mixed with dramatic Hindi film tropes: long stares, gasps from onlookers, slow-motion moments.
- The setup should establish the stakes in the most emotional way possible — loss, betrayal, hope, or triumph.
- The punchline should be the crowd's reaction, a piece of village wisdom, or a character's tearful realization.
- Reference classic Bollywood elements: the hero's mother, the villain's laugh, the rain scene, "Ki hoga?", the interval card.
- The humor comes from the ABSURD MISMATCH between mundane news and maximum melodrama.
- English with occasional Hindi exclamations works perfectly.
- Example style: Setup: "Netflix raises prices again" → Punchline: "Babuji was right. Entertainment was never meant for people like us."
""" + _JSON_SCHEMA_INSTRUCTIONS),
]

# Keep an alias for any code that still references the old name
SYSTEM_PROMPT = HUMOR_PROMPTS[0][1]

TONE_SENTIMENT: dict[str, str] = {
    "panic": "negative", "dramatic": "negative", "shocked": "negative",
    "confused": "neutral", "sarcastic": "neutral", "smug": "neutral",
    "wholesome": "positive", "happy": "positive", "relieved": "positive",
    "dark": "negative", "sad": "negative", "angry": "negative",
}


def pick_model_and_prompt(
    model_override: Optional[str] = None,
    persona_override: Optional[str] = None,
) -> tuple[str, str, str]:
    """Randomly select a model and humor prompt persona.

    Args:
        model_override: If provided, use this model ID instead of picking randomly.
        persona_override: If provided, use the prompt with this persona name.

    Returns:
        Tuple of (model_id, system_prompt_text, persona_name).
    """
    if model_override:
        model = model_override
    else:
        model = random.choice(HUMOR_MODELS)

    if persona_override:
        # Find by name (case‑insensitive)
        matches = [
            (name, prompt)
            for name, prompt in HUMOR_PROMPTS
            if name.lower() == persona_override.lower()
        ]
        if matches:
            persona_name, prompt_text = matches[0]
        else:
            log.warning("Unknown persona '%s' — picking randomly.", persona_override)
            persona_name, prompt_text = random.choice(HUMOR_PROMPTS)
    else:
        persona_name, prompt_text = random.choice(HUMOR_PROMPTS)

    return model, prompt_text, persona_name


def generate_script(
    headline: str,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    persona_name: Optional[str] = None,
) -> dict:
    """Stage B: Convert a news headline into a meme script via LLM.

    Randomly picks a model and humor persona unless overrides are supplied.
    Retries up to LLM_MAX_RETRIES times on transient errors (429, 5xx, timeout).

    Args:
        headline: The news headline to turn into a meme.
        model: Override the LLM model ID (default: pick randomly from HUMOR_MODELS).
        system_prompt: Override the system prompt text (default: pick randomly from HUMOR_PROMPTS).
        persona_name: Name label for the prompt — used for logging only.

    Returns:
        dict with keys: setup, punchline, tone, category, joke_structure,
        source_headline, model_used, persona_used.
    """
    # If caller didn't supply both model + prompt, use the round-robin picker
    if model is None or system_prompt is None:
        _model, _prompt, _persona = pick_model_and_prompt(
            model_override=model,
            persona_override=persona_name,
        )
        model = model or _model
        system_prompt = system_prompt or _prompt
        persona_name = persona_name or _persona

    log.info("🎲 Round-robin: model=%s  persona=%s", model, persona_name)

    client = _get_client()
    last_err: Optional[Exception] = None

    for attempt in range(LLM_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"News headline: {headline}"},
                ],
                response_format={"type": "json_object"},
            )
            break
        except Exception as e:
            last_err = e
            err_str = str(e)
            if any(x in err_str for x in ("429", "rate", "timeout", "503", "502", "500")):
                wait = LLM_RETRY_BASE_WAIT * (2 ** attempt)
                log.warning("LLM transient error on attempt %d/%d: %s — waiting %ds",
                            attempt + 1, LLM_MAX_RETRIES, err_str[:80], wait)
                time.sleep(wait)
            else:
                raise  # non-transient: fail immediately
    else:
        raise RuntimeError(f"LLM failed after {LLM_MAX_RETRIES} attempts: {last_err}")

    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(1).strip())
        else:
            raise ValueError(f"Could not parse LLM response as JSON: {raw[:200]}")

    for field in ("setup", "punchline", "tone", "category"):
        if field not in data:
            raise ValueError(f"Missing required field: {field}")
    if isinstance(data.get("tone"), str):
        data["tone"] = [data["tone"]]
    if isinstance(data.get("category"), str):
        data["category"] = [data["category"]]
    data["source_headline"] = headline
    data["model_used"] = model
    data["persona_used"] = persona_name
    return data


# ══════════════════════════════════════════════════════════════
#  TEMPLATE MATCHING (Stage C)
# ══════════════════════════════════════════════════════════════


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


def _tone_overlap(script_tones: list[str], meta: dict) -> float:
    if not script_tones:
        return 0.0
    template_tones: set[str] = set()
    for field in ("humor_type", "keywords"):
        val = meta.get(field, "")
        if val:
            template_tones.update(t.strip().lower() for t in val.split(","))
    script_set = {t.lower() for t in script_tones}
    if not template_tones:
        return 0.0
    return len(script_set & template_tones) / max(len(script_set), 1)


def _sentiment_score(script: dict, meta: dict) -> float:
    script_sent: Optional[str] = None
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
    collection = _get_collection()
    count = collection.count()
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

# Font size scaling factors per aspect ratio
_FONT_SCALE = {"horizontal": 0.055, "square": 0.05, "vertical": 0.06}
_FONT_MIN, _FONT_MAX = 20, 56
# Approximate character width as a fraction of font size (used for wrapping)
_CHAR_WIDTH_RATIO = 0.7


def _find_font() -> str:
    """Return path to a usable bold TTF font, or raise RuntimeError."""
    for candidate in [DEFAULT_FONT, *FALLBACK_FONTS]:
        if os.path.exists(candidate):
            return candidate
    # Search system fonts with pathlib — no subprocess needed
    matches = list(pathlib.Path("/usr/share/fonts").rglob("*.ttf"))
    if matches:
        return str(matches[0])
    raise RuntimeError("No TTF fonts found on this system.")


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
        log.warning("Could not read video dimensions for %s — falling back to 720×1280", path)
        return 720, 1280


def _esc(text: str) -> str:
    """Escape text for use inside an FFmpeg drawtext filter value."""
    text = text.replace("\\", "\\\\")
    text = text.replace("'", "'\\''")
    text = text.replace(":", "\\:")
    text = text.replace("%", "%%")
    text = text.replace('"', '\\"')
    return text


def _wrap(text: str, max_chars: int = 35) -> str:
    return "\n".join(textwrap.wrap(text, width=max_chars))


def _font_size(w: int, h: int, aspect: str) -> int:
    scale = _FONT_SCALE.get(aspect, _FONT_SCALE["vertical"])
    return max(_FONT_MIN, min(_FONT_MAX, int(min(w, h) * scale)))


def _layout(safe: str, vid_h: int, fs: int, setup_n: int, punch_n: int) -> dict:
    """Compute y-coordinates for the setup and punchline text bars."""
    line_h = int(fs * 1.4)
    sb = (setup_n * line_h) + (TEXT_PAD * 2)
    pb = (punch_n * line_h) + (TEXT_PAD * 2)
    L: dict = {"setup_bar_h": sb, "punch_bar_h": pb}

    if safe == "top":
        L["setup_bar_y"] = 0;         L["setup_text_y"] = TEXT_PAD
        L["punch_bar_y"] = sb + 4;    L["punch_text_y"] = sb + 4 + TEXT_PAD
    elif safe == "bottom":
        L["punch_bar_y"] = vid_h - pb;           L["punch_text_y"] = vid_h - pb + TEXT_PAD
        L["setup_bar_y"] = vid_h - pb - sb - 4;  L["setup_text_y"] = vid_h - pb - sb - 4 + TEXT_PAD
    elif safe == "center":
        total = sb + pb + 8; start = (vid_h - total) // 2
        L["setup_bar_y"] = start;           L["setup_text_y"] = start + TEXT_PAD
        L["punch_bar_y"] = start + sb + 8;  L["punch_text_y"] = start + sb + 8 + TEXT_PAD
    else:  # top_and_bottom (default)
        L["setup_bar_y"] = 0;          L["setup_text_y"] = TEXT_PAD
        L["punch_bar_y"] = vid_h - pb; L["punch_text_y"] = vid_h - pb + TEXT_PAD
    return L


def render_meme(
    video_filename: str,
    setup_text: str,
    punchline_text: str,
    text_safe_zones: str = "top_and_bottom",
    face_position: str = "center",
    aspect_ratio: str = "vertical",
    recommended_text_color: str = "white",
    font_size: Optional[int] = None,
    color: Optional[str] = None,
) -> str:
    """Stage D: Render text overlays on a meme video template."""
    video_path = VIDEO_FOLDER / video_filename
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    base = pathlib.Path(video_filename).stem
    output_path = OUTPUT_FOLDER / f"meme_{base}.mp4"

    font = _find_font()
    vid_w, vid_h = _video_dims(str(video_path))
    tc = color or recommended_text_color or "white"
    fs = font_size or _font_size(vid_w, vid_h, aspect_ratio)

    usable_w = vid_w - (TEXT_PAD * 4)
    max_chars = max(15, int(usable_w / (fs * _CHAR_WIDTH_RATIO)))
    sw = _wrap(setup_text, max_chars)
    pw = _wrap(punchline_text, max_chars)
    se = _esc(sw)
    pe = _esc(pw)
    sn = sw.count("\n") + 1
    pn = pw.count("\n") + 1

    lay = _layout(text_safe_zones, vid_h, fs, sn, pn)

    # Semi-transparent black bar behind text for readability
    bar_opacity = "0.55"
    filters = [
        f"drawbox=x=0:y={lay['setup_bar_y']}:w=iw:h={lay['setup_bar_h']}:color=black@{bar_opacity}:t=fill",
        f"drawtext=fontfile='{font}':text='{se}':fontsize={fs}:fontcolor={tc}"
        f":borderw={BORDER_W}:bordercolor=black:x=(w-text_w)/2:y={lay['setup_text_y']}",
        f"drawbox=x=0:y={lay['punch_bar_y']}:w=iw:h={lay['punch_bar_h']}:color=black@{bar_opacity}:t=fill",
        f"drawtext=fontfile='{font}':text='{pe}':fontsize={fs}:fontcolor={tc}"
        f":borderw={BORDER_W}:bordercolor=black:x=(w-text_w)/2:y={lay['punch_text_y']}",
    ]

    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vf", ",".join(filters),
           "-codec:a", "copy", "-preset", "ultrafast", "-q:v", "5", str(output_path)]

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr[-500:]}")
    return str(output_path)


# ══════════════════════════════════════════════════════════════
#  NEWS SCRAPING
# ══════════════════════════════════════════════════════════════

FEEDS: dict[str, list[tuple[str, str]]] = {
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

# Minimum headline character length to be considered valid
_MIN_HEADLINE_LEN = 15


def scrape_headlines(
    categories: Optional[list[str]] = None,
    max_per_feed: int = 8,
    max_total: int = 50,
) -> list[dict]:
    """Scrape headlines from RSS feeds. Returns a shuffled, deduplicated list."""
    if categories is None:
        categories = ALL_CATEGORIES

    all_h: list[dict] = []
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
                    if not title or len(title) < _MIN_HEADLINE_LEN:
                        continue
                    title = title.replace("\n", " ").replace("  ", " ")
                    # Strip source prefix (e.g. "BBC - UK student arrested")
                    if " - " in title and title.index(" - ") < 15:
                        title = title.split(" - ", 1)[1].strip()
                    all_h.append({"headline": title, "source": name, "category": cat})
                    count += 1
                print(f"  {'✓' if count else '✗'} {name}: {count} headlines")
            except Exception as e:
                print(f"  ✗ {name}: {e}")

    # Deduplicate by lowercased headline
    seen: set[str] = set()
    unique: list[dict] = []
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


def search_rag(query: str, top_k: int = 5) -> None:
    """Search the meme index and print results."""
    try:
        collection = _get_collection()
    except RuntimeError as e:
        print(f"✗ {e}")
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
#  DEMO HEADLINES
# ══════════════════════════════════════════════════════════════

DEMO_HEADLINES: list[str] = [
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


# ══════════════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════════════


def run_pipeline(
    headline: str,
    verbose: bool = True,
    model: Optional[str] = None,
    persona: Optional[str] = None,
) -> dict:
    """Run the full pipeline for one headline.

    Args:
        headline: News headline text.
        verbose: Print detailed progress.
        model: Pin a specific LLM model ID (default: random from HUMOR_MODELS).
        persona: Pin a specific comedy persona name (default: random from HUMOR_PROMPTS).
    """
    result: dict = {"headline": headline, "success": False}
    try:
        if verbose:
            print(f"\n{'='*60}")
            print(f"📰 Headline: {headline}")
            print(f"{'='*60}")
            print(f"\n⏳ Stage B: Generating meme script...")

        t0 = time.time()
        script = generate_script(headline, model=model, persona_name=persona)
        t_script = time.time() - t0

        if verbose:
            print(f"   🎲 Model:    {script.get('model_used', '?')}")
            print(f"   🎭 Persona:  {script.get('persona_used', '?')}")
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
            print(f"   ✓ Best:      {best['template_name']} (score: {best['score']:.4f})")
            print(f"   ✓ File:      {best['filename']}")
            if len(matches) > 1:
                print(f"   ✓ Runner-up: {matches[1]['template_name']} ({matches[1]['score']:.4f})")
            print(f"   ✓ Time:      {t_match:.2f}s")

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
        log.error("Pipeline error for '%s': %s", headline[:60], e)
        if verbose:
            print(f"\n✗ Error: {e}")
    return result


def run_batch(
    headlines: list[dict | str],
    verbose: bool = True,
    inter_delay: float = 1.0,
    model: Optional[str] = None,
    persona: Optional[str] = None,
) -> list[dict]:
    """Run pipeline for multiple headlines.

    Args:
        headlines: List of str or dicts with a 'headline' key.
        verbose: Print detailed progress.
        inter_delay: Seconds to wait between calls (helps with rate limits).
        model: Pin a specific LLM for the entire batch (default: random per meme).
        persona: Pin a specific comedy persona for the entire batch (default: random per meme).
    """
    items: list[dict] = []
    for h in headlines:
        if isinstance(h, str):
            items.append({"headline": h, "source": "manual", "category": ""})
        else:
            items.append(h)

    total = len(items)
    print(f"\n{'#'*60}")
    print(f"# BATCH MEME GENERATION — {total} headlines")
    print(f"{'#'*60}")

    results: list[dict] = []
    for i, item in enumerate(items):
        print(f"\n[{i+1}/{total}] {item['headline'][:70]}")
        r = run_pipeline(item["headline"], verbose=verbose, model=model, persona=persona)
        r["source"] = item.get("source", "")
        r["category"] = item.get("category", "")
        results.append(r)
        if i < total - 1 and inter_delay > 0:
            time.sleep(inter_delay)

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

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_FOLDER / "batch_results.json"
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


def _cmd_run(args) -> None:
    run_pipeline(
        args.headline,
        verbose=not args.quiet,
        model=args.model or None,
        persona=args.persona or None,
    )


def _cmd_news(args) -> None:
    cats = [c.strip() for c in args.category.split(",")] if args.category else None
    headlines = scrape_headlines(categories=cats, max_total=args.count)
    if not headlines:
        print("✗ No headlines scraped!")
        sys.exit(1)
    run_batch(headlines, verbose=not args.quiet, model=args.model or None, persona=args.persona or None)


def _cmd_demo(args) -> None:
    n = min(args.count, len(DEMO_HEADLINES))
    hl = random.sample(DEMO_HEADLINES, n)
    run_batch(hl, verbose=not args.quiet, model=args.model or None, persona=args.persona or None)


def _cmd_models(args) -> None:  # noqa: ARG001
    """Print available HUMOR_MODELS and HUMOR_PROMPTS."""
    print("\n🤖 Available LLM models (pass to --model):")
    for i, m in enumerate(HUMOR_MODELS, 1):
        print(f"  {i}. {m}")
    print(f"\n🎭 Available humor personas (pass to --persona):")
    for i, (name, _) in enumerate(HUMOR_PROMPTS, 1):
        print(f"  {i}. {name}")
    print()



def _cmd_search(args) -> None:
    search_rag(args.query, top_k=args.top)


def _cmd_clean(args) -> None:
    files = glob.glob(str(OUTPUT_FOLDER / "*"))
    for f in files:
        os.remove(f)
    print(f"🗑  Cleaned {len(files)} files from {OUTPUT_FOLDER}/")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="memer.py — Scrape news, generate memes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared optional args (model/persona) for run / news / demo
    def _add_rr_args(p):
        p.add_argument("--model", type=str, default=None, metavar="MODEL_ID",
                       help="Pin a specific LLM (default: random). See 'models' subcommand.")
        p.add_argument("--persona", type=str, default=None, metavar="PERSONA",
                       help="Pin a comedy persona (default: random). See 'models' subcommand.")

    # -- run <headline>
    p_run = sub.add_parser("run", help="Generate a meme from a single headline")
    p_run.add_argument("headline", help="Headline text to memeify")
    p_run.add_argument("--quiet", action="store_true", help="Minimal output")
    _add_rr_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    # -- news
    p_news = sub.add_parser("news", help="Scrape RSS headlines and generate memes")
    p_news.add_argument("--count", type=int, default=5, metavar="N",
                        help="Number of headlines to scrape (default: 5)")
    p_news.add_argument("--category", type=str, default=None,
                        help=f"RSS categories (comma-separated): {', '.join(ALL_CATEGORIES)}")
    p_news.add_argument("--quiet", action="store_true")
    _add_rr_args(p_news)
    p_news.set_defaults(func=_cmd_news)

    # -- demo
    p_demo = sub.add_parser("demo", help="Generate memes from built-in demo headlines")
    p_demo.add_argument("--count", type=int, default=3, metavar="N",
                        help="Number of demo headlines (default: 3)")
    p_demo.add_argument("--quiet", action="store_true")
    _add_rr_args(p_demo)
    p_demo.set_defaults(func=_cmd_demo)

    # -- search
    p_srch = sub.add_parser("search", help="Search the RAG meme index")
    p_srch.add_argument("query", help="Search query")
    p_srch.add_argument("--top", type=int, default=5, metavar="K",
                        help="Number of results (default: 5)")
    p_srch.set_defaults(func=_cmd_search)

    # -- models (list available models and personas)
    p_models = sub.add_parser("models", help="List available LLMs and humor personas")
    p_models.set_defaults(func=_cmd_models)

    # -- clean
    p_clean = sub.add_parser("clean", help="Delete all files in output/")
    p_clean.set_defaults(func=_cmd_clean)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
