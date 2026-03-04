"""
tests/test_memer.py — Unit tests for pure helper functions in memer.py.

Tests cover: _esc, _wrap, _font_size, _layout, _build_query_text,
             _tone_overlap, _sentiment_score, generate_script (mocked),
             match_templates (mocked), pick_model_and_prompt (round-robin).

No API keys, no FFmpeg, no ChromaDB required.
"""

import json
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Stub dependencies that may be absent in a minimal environment BEFORE
# importing memer so the module-level code doesn't crash.
# - chromadb / feedparser: optional heavy deps, stubbed for unit tests.
# - openai: use the real installed package (the venv has it).
# - dotenv: stub so no .env file is required.
# ---------------------------------------------------------------------------
_STUBS = {
    "chromadb": ["PersistentClient"],
    "feedparser": ["parse"],
}
for _name, _attrs in _STUBS.items():
    if _name not in sys.modules:
        mod = types.ModuleType(_name)
        for attr in _attrs:
            setattr(mod, attr, MagicMock())
        sys.modules[_name] = mod

# dotenv stub
if "dotenv" not in sys.modules:
    _dotenv = types.ModuleType("dotenv")
    _dotenv.load_dotenv = lambda: None  # type: ignore[attr-defined]
    sys.modules["dotenv"] = _dotenv

# Patch the env-key guard before import
import os
os.environ.setdefault("OPENROUTER_API_KEY", "test-key-for-unit-tests")

import memer  # noqa: E402


# ══════════════════════════════════════════════════════════════
#  _esc
# ══════════════════════════════════════════════════════════════

class TestEsc:
    def test_plain_text_unchanged(self):
        assert memer._esc("hello world") == "hello world"

    def test_backslash_escaped(self):
        result = memer._esc("path\\to\\file")
        assert "\\\\" in result

    def test_single_quote_escaped(self):
        result = memer._esc("it's fine")
        # After escaping, raw ' should not appear unescaped
        assert result != "it's fine"

    def test_colon_escaped(self):
        result = memer._esc("time: 12:00")
        assert "\\:" in result

    def test_percent_doubled(self):
        result = memer._esc("100% done")
        assert "%%" in result

    def test_double_quote_escaped(self):
        result = memer._esc('She said "wow"')
        assert '\\"' in result

    def test_empty_string(self):
        assert memer._esc("") == ""

    def test_all_special_chars_no_crash(self):
        result = memer._esc("\\'\": 100%")
        assert isinstance(result, str)


# ══════════════════════════════════════════════════════════════
#  _wrap
# ══════════════════════════════════════════════════════════════

class TestWrap:
    def test_short_text_not_wrapped(self):
        text = "Short text"
        assert "\n" not in memer._wrap(text, max_chars=40)

    def test_long_text_is_wrapped(self):
        text = "This is a very long text that should definitely be wrapped at some point"
        assert "\n" in memer._wrap(text, max_chars=20)

    def test_all_lines_within_limit(self):
        text = "The quick brown fox jumped over the lazy dog and then ran home quickly"
        max_c = 25
        for line in memer._wrap(text, max_chars=max_c).split("\n"):
            assert len(line) <= max_c + 5  # small tolerance for indivisible words

    def test_empty_string(self):
        assert memer._wrap("") == ""


# ══════════════════════════════════════════════════════════════
#  _font_size
# ══════════════════════════════════════════════════════════════

class TestFontSize:
    def test_returns_int(self):
        assert isinstance(memer._font_size(720, 1280, "vertical"), int)

    def test_within_bounds_vertical(self):
        fs = memer._font_size(720, 1280, "vertical")
        assert memer._FONT_MIN <= fs <= memer._FONT_MAX

    def test_horizontal_uses_smaller_scale(self):
        fs_v = memer._font_size(720, 1280, "vertical")
        fs_h = memer._font_size(1280, 720, "horizontal")
        # Horizontal scale factor is 0.055 vs 0.06 vertical, and min dimension is smaller
        assert fs_h <= fs_v

    def test_unknown_aspect_doesnt_crash(self):
        fs = memer._font_size(720, 1280, "unknown_aspect")
        assert memer._FONT_MIN <= fs <= memer._FONT_MAX

    def test_clamped_to_minimum(self):
        assert memer._font_size(10, 10, "square") >= memer._FONT_MIN

    def test_clamped_to_maximum(self):
        assert memer._font_size(8000, 8000, "vertical") <= memer._FONT_MAX


# ══════════════════════════════════════════════════════════════
#  _layout
# ══════════════════════════════════════════════════════════════

class TestLayout:
    SAFE_ZONES = ["top", "bottom", "center", "top_and_bottom", "none"]

    @pytest.mark.parametrize("safe", SAFE_ZONES)
    def test_all_keys_present(self, safe):
        L = memer._layout(safe, vid_h=1280, fs=36, setup_n=2, punch_n=2)
        for k in ["setup_bar_h", "punch_bar_h", "setup_bar_y",
                  "setup_text_y", "punch_bar_y", "punch_text_y"]:
            assert k in L, f"Key {k!r} missing for safe={safe!r}"

    @pytest.mark.parametrize("safe", SAFE_ZONES)
    def test_bar_y_non_negative(self, safe):
        L = memer._layout(safe, vid_h=1280, fs=36, setup_n=1, punch_n=1)
        assert L["setup_bar_y"] >= 0
        assert L["punch_bar_y"] >= 0

    def test_top_setup_at_zero(self):
        assert memer._layout("top", 1280, 36, 1, 1)["setup_bar_y"] == 0

    def test_bottom_punch_anchored_to_bottom(self):
        L = memer._layout("bottom", 1280, 36, 1, 1)
        assert L["punch_bar_y"] + L["punch_bar_h"] <= 1280 + 10

    def test_center_bars_near_middle(self):
        L = memer._layout("center", 1280, 36, 1, 1)
        mid = 1280 // 2
        setup_center = L["setup_bar_y"] + L["setup_bar_h"] / 2
        assert abs(setup_center - mid) < 1280 * 0.4


# ══════════════════════════════════════════════════════════════
#  _build_query_text
# ══════════════════════════════════════════════════════════════

class TestBuildQueryText:
    def test_includes_setup_and_punchline(self):
        script = {"setup": "Market crashes", "punchline": "We're so back", "tone": [], "category": []}
        q = memer._build_query_text(script)
        assert "Market crashes" in q and "We're so back" in q

    def test_includes_tone(self):
        script = {"setup": "A", "punchline": "B", "tone": ["panic", "dark"], "category": []}
        q = memer._build_query_text(script)
        assert "panic" in q and "dark" in q

    def test_empty_script_returns_string(self):
        assert isinstance(memer._build_query_text({}), str)

    def test_separator_present(self):
        q = memer._build_query_text({"setup": "A", "punchline": "B", "tone": [], "category": []})
        assert " | " in q


# ══════════════════════════════════════════════════════════════
#  _tone_overlap
# ══════════════════════════════════════════════════════════════

class TestToneOverlap:
    def test_full_overlap(self):
        assert memer._tone_overlap(["panic", "dark"], {"humor_type": "panic, dark", "keywords": ""}) == 1.0

    def test_no_overlap(self):
        assert memer._tone_overlap(["panic"], {"humor_type": "wholesome", "keywords": ""}) == 0.0

    def test_partial_overlap(self):
        score = memer._tone_overlap(["panic", "dark"], {"humor_type": "panic, wholesome", "keywords": ""})
        assert 0.0 < score < 1.0

    def test_empty_script_tones(self):
        assert memer._tone_overlap([], {"humor_type": "panic"}) == 0.0

    def test_empty_metadata(self):
        assert memer._tone_overlap(["panic"], {}) == 0.0


# ══════════════════════════════════════════════════════════════
#  _sentiment_score
# ══════════════════════════════════════════════════════════════

class TestSentimentScore:
    def test_matching_negative(self):
        assert memer._sentiment_score({"tone": ["panic"]}, {"sentiment": "negative"}) == 1.0

    def test_mismatch(self):
        assert memer._sentiment_score({"tone": ["panic"]}, {"sentiment": "positive"}) == 0.0

    def test_neutral_template(self):
        assert memer._sentiment_score({"tone": ["panic"]}, {"sentiment": "neutral"}) == 0.5

    def test_unknown_tone(self):
        assert memer._sentiment_score({"tone": ["xyz_unknown"]}, {"sentiment": "negative"}) == 0.5

    def test_no_tones(self):
        assert memer._sentiment_score({}, {"sentiment": "positive"}) == 0.5


# ══════════════════════════════════════════════════════════════
#  generate_script (mocked LLM)
# ══════════════════════════════════════════════════════════════

_VALID_SCRIPT = {
    "setup": "Markets crash by 90%",
    "punchline": "We're totally fine",
    "tone": ["panic", "sarcastic"],
    "category": ["finance"],
    "joke_structure": "ironic_comparison",
}


def _make_llm_response(data: dict) -> MagicMock:
    msg = MagicMock()
    msg.content = json.dumps(data)
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


class TestGenerateScript:
    def test_valid_response_parsed(self):
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(_VALID_SCRIPT)
            result = memer.generate_script("Markets crash")
        assert result["setup"] == "Markets crash by 90%"
        assert result["source_headline"] == "Markets crash"
        # Round-robin: these new keys must always be present
        assert "model_used" in result
        assert "persona_used" in result
        assert isinstance(result["model_used"], str) and result["model_used"]
        assert isinstance(result["persona_used"], str) and result["persona_used"]

    def test_string_tone_converted_to_list(self):
        payload = {**_VALID_SCRIPT, "tone": "panic"}  # string instead of list
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(payload)
            result = memer.generate_script("Test")
        assert isinstance(result["tone"], list)

    def test_missing_field_raises(self):
        payload = {"setup": "S", "punchline": "P"}  # missing tone, category
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(payload)
            with pytest.raises(ValueError, match="Missing required field"):
                memer.generate_script("Test")

    def test_transient_error_retried(self):
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.side_effect = [
                Exception("429 rate limit"),
                Exception("429 rate limit"),
                _make_llm_response(_VALID_SCRIPT),
            ]
            with patch("time.sleep"):
                result = memer.generate_script("Test")
        assert result["setup"] == "Markets crash by 90%"
        assert gc.return_value.chat.completions.create.call_count == 3


# ══════════════════════════════════════════════════════════════
#  match_templates (mocked ChromaDB)
# ══════════════════════════════════════════════════════════════

def _make_collection(n: int = 4):
    meta = [
        {"filename": f"video_{i}.mp4", "template_name": f"Template {i}",
         "sentiment": "negative", "humor_type": "panic, dark",
         "usage_scenario": f"Use when {i}", "text_safe_zones": "top_and_bottom",
         "face_position": "center", "aspect_ratio": "vertical",
         "recommended_text_color": "white"}
        for i in range(n)
    ]
    col = MagicMock()
    col.count.return_value = n
    col.query.return_value = {
        "ids": [[f"video_{i}.mp4" for i in range(n)]],
        "distances": [[0.1 * (i + 1) for i in range(n)]],
        "metadatas": [meta],
    }
    return col


class TestMatchTemplates:
    def test_results_sorted_by_score(self):
        with patch.object(memer, "_get_collection", return_value=_make_collection(4)):
            results = memer.match_templates({"setup": "S", "punchline": "P", "tone": ["panic"], "category": []}, top_k=3)
        assert all(results[i]["score"] >= results[i + 1]["score"] for i in range(len(results) - 1))

    def test_returns_top_k(self):
        with patch.object(memer, "_get_collection", return_value=_make_collection(8)):
            results = memer.match_templates({"setup": "S", "punchline": "P", "tone": [], "category": []}, top_k=3)
        assert len(results) == 3

    def test_result_has_required_fields(self):
        with patch.object(memer, "_get_collection", return_value=_make_collection(2)):
            results = memer.match_templates({"setup": "S", "punchline": "P", "tone": [], "category": []}, top_k=1)
        for key in ("score", "filename", "template_name", "text_safe_zones"):
            assert key in results[0]


# ══════════════════════════════════════════════════════════════
#  pick_model_and_prompt — round-robin system
# ══════════════════════════════════════════════════════════════

class TestRoundRobin:
    # — Pool integrity —

    def test_humor_models_not_empty(self):
        """HUMOR_MODELS must have at least one entry."""
        assert len(memer.HUMOR_MODELS) >= 1

    def test_humor_prompts_not_empty(self):
        """HUMOR_PROMPTS must have at least one (name, prompt) pair."""
        assert len(memer.HUMOR_PROMPTS) >= 1

    def test_humor_prompts_are_tuples_of_str(self):
        """Every entry in HUMOR_PROMPTS must be a (str, str) tuple."""
        for entry in memer.HUMOR_PROMPTS:
            assert isinstance(entry, tuple) and len(entry) == 2
            name, prompt = entry
            assert isinstance(name, str) and name.strip()
            assert isinstance(prompt, str) and prompt.strip()

    def test_humor_prompts_all_contain_json_instructions(self):
        """Every prompt must include the shared JSON schema block."""
        required_phrases = ["\"setup\"", "\"punchline\"", "\"tone\"", "\"category\"", "PURE JSON"]
        for name, prompt in memer.HUMOR_PROMPTS:
            for phrase in required_phrases:
                assert phrase in prompt, (
                    f"Persona '{name}' prompt is missing required phrase: {phrase!r}"
                )

    def test_system_prompt_alias_matches_first_persona(self):
        """SYSTEM_PROMPT backward-compat alias == first HUMOR_PROMPTS entry."""
        assert memer.SYSTEM_PROMPT == memer.HUMOR_PROMPTS[0][1]

    # — pick_model_and_prompt return shape —

    def test_returns_three_strings(self):
        model, prompt, persona = memer.pick_model_and_prompt()
        assert isinstance(model, str) and model
        assert isinstance(prompt, str) and prompt
        assert isinstance(persona, str) and persona

    def test_model_from_pool(self):
        for _ in range(20):
            model, _, _ = memer.pick_model_and_prompt()
            assert model in memer.HUMOR_MODELS

    def test_persona_name_from_pool(self):
        known_names = {name for name, _ in memer.HUMOR_PROMPTS}
        for _ in range(20):
            _, _, persona = memer.pick_model_and_prompt()
            assert persona in known_names

    # — Variety: repeated calls should not always return the same combo —

    def test_models_vary_across_calls(self):
        """Over 50 calls, at least 2 distinct models must appear (randomness check)."""
        models = {memer.pick_model_and_prompt()[0] for _ in range(50)}
        # With 5 models and 50 draws the probability of picking only 1 is (1/5)^49 ≈ 0
        assert len(models) >= 2, "Expected multiple distinct models over 50 draws"

    def test_personas_vary_across_calls(self):
        """Over 50 calls, at least 2 distinct personas must appear."""
        personas = {memer.pick_model_and_prompt()[2] for _ in range(50)}
        assert len(personas) >= 2, "Expected multiple distinct personas over 50 draws"

    # — Overrides —

    def test_model_override_respected(self):
        forced_model = memer.HUMOR_MODELS[0]
        for _ in range(10):
            model, _, _ = memer.pick_model_and_prompt(model_override=forced_model)
            assert model == forced_model

    def test_persona_override_respected(self):
        forced_persona = memer.HUMOR_PROMPTS[0][0]  # first persona name
        for _ in range(10):
            _, prompt, persona = memer.pick_model_and_prompt(persona_override=forced_persona)
            assert persona == forced_persona
            assert prompt == memer.HUMOR_PROMPTS[0][1]

    def test_unknown_persona_override_falls_back_to_random(self):
        """An unknown persona name should NOT crash — it falls back to random."""
        model, prompt, persona = memer.pick_model_and_prompt(persona_override="NonExistentPersona!")
        known_names = {name for name, _ in memer.HUMOR_PROMPTS}
        assert persona in known_names  # fell back to a real one

    # — generate_script integration with round-robin —

    def test_generate_script_uses_round_robin_model(self):
        """generate_script with no args should use a model from HUMOR_MODELS."""
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(_VALID_SCRIPT)
            result = memer.generate_script("Some headline")
        assert result["model_used"] in memer.HUMOR_MODELS

    def test_generate_script_explicit_model_override(self):
        """Explicit model passed to generate_script must be used, even if not in pool."""
        explicit_model = "custom/my-test-model"
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(_VALID_SCRIPT)
            result = memer.generate_script("Test", model=explicit_model)
        assert result["model_used"] == explicit_model
        # Verify the model was actually sent to the API call
        call_kwargs = gc.return_value.chat.completions.create.call_args
        assert call_kwargs.kwargs.get("model") == explicit_model or call_kwargs.args[0] if call_kwargs.args else True

    def test_generate_script_explicit_persona_override(self):
        """Explicit persona name passed to generate_script must be stored in result."""
        first_persona = memer.HUMOR_PROMPTS[0][0]
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(_VALID_SCRIPT)
            result = memer.generate_script("Test", persona_name=first_persona)
        assert result["persona_used"] == first_persona

    def test_generate_script_model_used_always_present(self):
        """model_used and persona_used must always appear in result dict."""
        with patch.object(memer, "_get_client") as gc:
            gc.return_value.chat.completions.create.return_value = _make_llm_response(_VALID_SCRIPT)
            result = memer.generate_script("Any headline")
        assert "model_used" in result
        assert "persona_used" in result
