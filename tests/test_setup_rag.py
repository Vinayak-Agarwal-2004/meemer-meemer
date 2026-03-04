"""
tests/test_setup_rag.py — Unit tests for pure helper functions in setup_rag.py.

Tests cover: _build_document, _build_metadata, _load_done, _discover_videos.
No API calls, no ChromaDB, no FFmpeg required.
"""

import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Stub dependencies BEFORE importing setup_rag.
# - chromadb: stub PersistentClient so no real DB is opened.
# - openai: use the real installed package (AsyncOpenAI is used at module level).
# - dotenv: stub load_dotenv so no .env file is needed.
# ---------------------------------------------------------------------------
if "chromadb" not in sys.modules:
    mod = types.ModuleType("chromadb")
    mod.PersistentClient = MagicMock()  # type: ignore[attr-defined]
    sys.modules["chromadb"] = mod

if "dotenv" not in sys.modules:
    _dotenv = types.ModuleType("dotenv")
    _dotenv.load_dotenv = lambda: None  # type: ignore[attr-defined]
    sys.modules["dotenv"] = _dotenv

os.environ.setdefault("OPENROUTER_API_KEY", "test-key-for-unit-tests")

import setup_rag  # noqa: E402


# ══════════════════════════════════════════════════════════════
#  _build_document
# ══════════════════════════════════════════════════════════════

_BASE_ENTRY = {
    "filename": "test.mp4",
    "meaning": "This meme means chaos",
    "usage_scenario": "Use when things go wrong",
    "visual_description": "A man staring at fire",
    "template_name": "This is Fine",
    "ocr_text": "This is fine",
    "audio_description": "Calm music",
    "emotional_arc": "calm → panic",
    "punchline_moment": "at the end",
    "keywords": ["fire", "calm", "panic"],
    "humor_type": ["dark", "sarcastic"],
}


class TestBuildDocument:
    def test_returns_string(self):
        assert isinstance(setup_rag._build_document(_BASE_ENTRY), str)

    def test_contains_meaning(self):
        assert "chaos" in setup_rag._build_document(_BASE_ENTRY)

    def test_contains_template_name(self):
        assert "This is Fine" in setup_rag._build_document(_BASE_ENTRY)

    def test_contains_keywords(self):
        assert "fire" in setup_rag._build_document(_BASE_ENTRY)

    def test_contains_humor_type(self):
        assert "dark" in setup_rag._build_document(_BASE_ENTRY)

    def test_pipe_separated(self):
        assert " | " in setup_rag._build_document(_BASE_ENTRY)

    def test_empty_entry_returns_string(self):
        assert isinstance(setup_rag._build_document({}), str)

    def test_list_values_joined(self):
        doc = setup_rag._build_document({"meaning": ["one", "two", "three"]})
        assert "one" in doc and "two" in doc

    def test_none_values_skipped(self):
        doc = setup_rag._build_document({"meaning": "real", "usage_scenario": None, "template_name": ""})
        assert "real" in doc


# ══════════════════════════════════════════════════════════════
#  _build_metadata
# ══════════════════════════════════════════════════════════════

_BASE_META = {
    "filename": "test.mp4",
    "template_name": "Distracted Boyfriend",
    "sentiment": "positive",
    "text_safe_zones": "top_and_bottom",
    "face_position": "center",
    "aspect_ratio": "vertical",
    "recommended_text_color": "white",
    "humor_type": ["sarcastic", "absurd"],
    "keywords": ["distracted", "attention"],
    "has_existing_text_overlay": False,
}


class TestBuildMetadata:
    def test_returns_dict(self):
        assert isinstance(setup_rag._build_metadata(_BASE_META), dict)

    def test_filename_present(self):
        assert setup_rag._build_metadata(_BASE_META)["filename"] == "test.mp4"

    def test_sentiment_present(self):
        assert setup_rag._build_metadata(_BASE_META)["sentiment"] == "positive"

    def test_has_existing_text_overlay_is_string(self):
        val = setup_rag._build_metadata(_BASE_META).get("has_existing_text_overlay")
        assert val in ("false", "true")

    def test_list_fields_comma_joined(self):
        meta = setup_rag._build_metadata(_BASE_META)
        assert isinstance(meta.get("humor_type", ""), str)
        assert "sarcastic" in meta.get("humor_type", "")

    def test_all_values_are_strings(self):
        meta = setup_rag._build_metadata(_BASE_META)
        for k, v in meta.items():
            assert isinstance(v, str), f"Key {k!r} has non-string value: {v!r}"

    def test_empty_entry_has_overlay_key(self):
        assert "has_existing_text_overlay" in setup_rag._build_metadata({})


# ══════════════════════════════════════════════════════════════
#  _load_done
# ══════════════════════════════════════════════════════════════

class TestLoadDone:
    def test_empty_file_returns_empty_set(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            p = Path(f.name)
        try:
            assert setup_rag._load_done(p) == set()
        finally:
            p.unlink(missing_ok=True)

    def test_reads_filenames_from_jsonl(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"filename": "a.mp4"}) + "\n")
            f.write(json.dumps({"filename": "b.mp4"}) + "\n")
            p = Path(f.name)
        try:
            result = setup_rag._load_done(p)
            assert "a.mp4" in result and "b.mp4" in result
        finally:
            p.unlink(missing_ok=True)

    def test_skips_invalid_json_lines(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"filename": "good.mp4"}\n')
            f.write("INVALID JSON\n")
            f.write('{"filename": "also_good.mp4"}\n')
            p = Path(f.name)
        try:
            result = setup_rag._load_done(p)
            assert "good.mp4" in result and "also_good.mp4" in result
        finally:
            p.unlink(missing_ok=True)

    def test_nonexistent_file_returns_empty_set(self):
        assert setup_rag._load_done(Path("/tmp/nonexistent_xyz123_abc.jsonl")) == set()

    def test_returns_set_type(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"filename": "a.mp4"}) + "\n")
            p = Path(f.name)
        try:
            assert isinstance(setup_rag._load_done(p), set)
        finally:
            p.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════
#  _discover_videos
# ══════════════════════════════════════════════════════════════

class TestDiscoverVideos:
    def test_finds_mp4_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "video1.mp4").touch()
            (d / "video2.mp4").touch()
            assert len(setup_rag._discover_videos(d)) == 2

    def test_ignores_non_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "video.mp4").touch()
            (d / "image.jpg").touch()
            result = setup_rag._discover_videos(d)
        assert len(result) == 1 and result[0]["filename"] == "video.mp4"

    def test_result_has_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "test.mp4").touch()
            r = setup_rag._discover_videos(d)[0]
        for k in ("video_path", "thumb_path", "filename"):
            assert k in r

    def test_filename_is_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "my_meme.mp4").touch()
            assert setup_rag._discover_videos(d)[0]["filename"] == "my_meme.mp4"

    def test_thumb_none_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "video.mp4").touch()
            assert setup_rag._discover_videos(d)[0]["thumb_path"] is None

    def test_thumb_detected_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "video.mp4").touch()
            (d / "video.mp4_thumb.jpg").touch()
            assert setup_rag._discover_videos(d)[0]["thumb_path"] is not None

    def test_sorted_alphabetically(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for n in ("c.mp4", "a.mp4", "b.mp4"):
                (d / n).touch()
            names = [r["filename"] for r in setup_rag._discover_videos(d)]
        assert names == sorted(names)

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            assert setup_rag._discover_videos(Path(tmp)) == []
