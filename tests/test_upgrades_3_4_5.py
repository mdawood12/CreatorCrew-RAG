"""Tests for the three upgrades of 2026-12-01.

3) Speed [audit 6.7b] — src/tools.py: successful transcripts are
   cached on disk (a repeat "Detect scenes" no longer re-runs the
   chain; a changed local file re-transcribes), and the Whisper
   model is loaded once per size and reused.
4) Generation — src/generators.py: three scored hook options the
   creator can choose from, a chosen hook locked into the pack
   prompt verbatim, and a duration lock that rescales the beats to
   total the target format's length exactly.
5) Transformer — src/transformer.py + src/schemas.py: every result
   carries the source list it was built from, and every beat a
   source-grounding flag (word-coverage heuristic).

Offline throughout: every network/LLM/model seam is monkeypatched.

Run:  .venv/bin/python -m pytest tests/test_upgrades_3_4_5.py -q
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, generators, tools, transformer  # noqa: E402
from src.schemas import (MasterPromptTemplate, ScriptBeat,  # noqa: E402
                         TransformResult)

YT_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
SEGS = [{"text": "hello world", "start": 0.0, "duration": 2.0},
        {"text": "second line", "start": 2.0, "duration": 2.0}]


# ---------------------------------------------------------------------------
# Upgrade 3 — transcript cache + Whisper model reuse
# ---------------------------------------------------------------------------
@pytest.fixture()
def cache_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRANSCRIPT_CACHE_DIR", str(tmp_path / "tcache"))
    return tmp_path


def test_transcript_cache_hit_skips_chain(monkeypatch, cache_env):
    calls = {"api": 0}

    def fake_api(vid):
        calls["api"] += 1
        return SEGS

    monkeypatch.setattr(tools, "transcript_via_api", fake_api)
    monkeypatch.setattr(tools, "transcript_via_ytdlp", lambda url: None)
    monkeypatch.setattr(tools, "transcript_via_whisper",
                        lambda *a, **k: None)
    first = tools.get_transcript(YT_URL)
    second = tools.get_transcript(YT_URL)
    assert calls["api"] == 1  # second call served from the cache
    assert first == second
    assert second["method"] == "transcript-api"
    assert second["text"] == "hello world second line"


def test_transcript_cache_invalidates_when_file_changes(monkeypatch,
                                                        cache_env):
    video = cache_env / "video.mp4"
    video.write_bytes(b"fake-video-v1")
    calls = {"whisper": 0}

    def fake_whisper(path, model_name=None):
        calls["whisper"] += 1
        return SEGS

    monkeypatch.setattr(tools, "transcript_via_whisper", fake_whisper)
    tools.get_transcript(str(video))
    tools.get_transcript(str(video))
    assert calls["whisper"] == 1  # unchanged file -> cache hit
    video.write_bytes(b"fake-video-v2-with-different-size")
    tools.get_transcript(str(video))
    assert calls["whisper"] == 2  # changed file -> re-transcribed


def test_transcript_cache_corrupt_entry_falls_through(monkeypatch,
                                                      cache_env):
    key = tools._transcript_cache_key(YT_URL, None)
    folder = cache_env / "tcache"
    folder.mkdir(parents=True)
    (folder / f"{key}.json").write_text("not json at all",
                                        encoding="utf-8")
    monkeypatch.setattr(tools, "transcript_via_api", lambda vid: SEGS)
    monkeypatch.setattr(tools, "transcript_via_ytdlp", lambda url: None)
    monkeypatch.setattr(tools, "transcript_via_whisper",
                        lambda *a, **k: None)
    result = tools.get_transcript(YT_URL)
    assert result is not None and result["text"].startswith("hello")


def test_whisper_model_loaded_once(monkeypatch, tmp_path):
    builds = {"n": 0}

    class FakeModel:
        def __init__(self, name, device=None, compute_type=None):
            builds["n"] += 1
            self.name = name

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(tools, "_WHISPER_MODELS", {})
    monkeypatch.setattr(tools, "_whisper_segments",
                        lambda model, src: SEGS)
    src = tmp_path / "audio.mp4"
    src.write_bytes(b"x")
    assert tools.transcript_via_whisper(str(src), model_name="tiny")
    assert tools.transcript_via_whisper(str(src), model_name="tiny")
    assert builds["n"] == 1  # loaded once, reused on the second call


# ---------------------------------------------------------------------------
# Upgrade 4 — hook options + duration lock
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    def __init__(self, responses: list[str], prompts: list[str]):
        self._responses = list(responses)
        self._prompts = prompts

    def invoke(self, prompt):
        self._prompts.append(prompt)
        assert self._responses, "LLM called more times than expected"
        return _FakeResponse(self._responses.pop(0))


@pytest.fixture()
def gen_rig(monkeypatch):
    state = {"prompts": []}
    monkeypatch.setattr(config, "get_llm", lambda: object())

    def install(responses: list[str]):
        fake = _FakeLLM(responses, state["prompts"])

        def _failover(make_call, attempts=3):
            return make_call(fake)

        monkeypatch.setattr(config, "call_llm_with_failover", _failover)

    state["install"] = install
    return state


TEMPLATE = MasterPromptTemplate(
    name="Test Template", target_format="Reel 60s",
    hook_style="Curiosity gap", cta="LIKE • SHARE • FOLLOW",
    hashtags="#test")

HOOKS_RESPONSE = json.dumps({"hook_options": [
    {"hook": "Bold claim hook", "angle": "bold claim", "score": 105},
    {"hook": "Curiosity hook", "angle": "curiosity gap", "score": 82},
    {"hook": "Story hook", "angle": "story opening", "score": 40},
    {"hook": "", "angle": "broken entry", "score": 10},
]})


def _pack_response(hook="Model hook"):
    beats = []
    start = 0.0
    for i, dur in enumerate((10.0, 12.0, 15.0, 10.0), start=1):
        beats.append({"start_sec": start, "duration_sec": dur,
                      "narration": f"Narration {i}",
                      "visual_prompt": f"Visual {i}",
                      "on_screen_text": "", "music_cue": ""})
        start += dur
    return json.dumps({"title": "Pack title", "hook": hook,
                       "beats": beats, "cta": "CTA line",
                       "caption": "Caption", "hashtags": "#test",
                       "total_duration_sec": 47})


def test_hook_options_parsed_sorted_clamped(gen_rig):
    gen_rig["install"]([HOOKS_RESPONSE])
    options = generators.generate_hook_options(TEMPLATE, "A topic")
    assert len(options) == 3
    assert [o["score"] for o in options] == [100, 82, 40]  # 105 clamped
    assert options[0]["hook"] == "Bold claim hook"
    assert options[0]["angle"] == "bold claim"


def test_hook_options_empty_response_raises(gen_rig):
    gen_rig["install"]([json.dumps({"hook_options": []})])
    with pytest.raises(RuntimeError):
        generators.generate_hook_options(TEMPLATE, "A topic")


def test_duration_lock_totals_target_exactly(gen_rig):
    gen_rig["install"]([_pack_response()])
    pack = generators.generate_topic_pack(TEMPLATE, "A topic")
    durations = [b["duration_sec"] for b in pack["beats"]]
    assert abs(sum(durations) - 60.0) < 0.051  # model said 47s total
    assert pack["total_duration_sec"] == 60.0
    starts = [b["start_sec"] for b in pack["beats"]]
    assert starts[0] == 0.0
    for prev, beat in zip(pack["beats"], pack["beats"][1:]):
        assert beat["start_sec"] == pytest.approx(
            prev["start_sec"] + prev["duration_sec"], abs=0.051)


def test_chosen_hook_locked_into_prompt_and_pack(gen_rig):
    gen_rig["install"]([_pack_response(hook="Model hook")])
    options = [{"hook": "Chosen hook line", "angle": "bold claim",
                "score": 91}]
    pack = generators.generate_topic_pack(
        TEMPLATE, "A topic", hook="Chosen hook line",
        hook_options=options)
    assert "CHOSEN HOOK" in gen_rig["prompts"][0]
    assert "Chosen hook line" in gen_rig["prompts"][0]
    assert pack["hook"] == "Chosen hook line"
    assert pack["hook_options"] == options


def test_pack_without_hook_keeps_model_hook(gen_rig):
    gen_rig["install"]([_pack_response(hook="Model hook")])
    pack = generators.generate_topic_pack(TEMPLATE, "A topic")
    assert "CHOSEN HOOK" not in gen_rig["prompts"][0]
    assert pack["hook"] == "Model hook"
    assert pack["hook_options"] == []


def test_format_pack_lists_options_and_marks_chosen(gen_rig):
    options = [{"hook": "Chosen hook line", "angle": "bold claim",
                "score": 91},
               {"hook": "Other hook", "angle": "story", "score": 55}]
    pack = {"title": "T", "hook": "Chosen hook line",
            "hook_options": options,
            "beats": [{"start_sec": 0.0, "duration_sec": 60.0,
                       "narration": "N", "visual_prompt": "V",
                       "on_screen_text": "", "music_cue": ""}],
            "cta": "CTA", "caption": "C", "hashtags": "#t",
            "total_duration_sec": 60.0}
    text = generators.format_production_pack(TEMPLATE, "A topic", pack)
    assert "## Hook options" in text
    assert "Chosen hook line" in text and "← chosen" in text
    assert "Other hook" in text


# ---------------------------------------------------------------------------
# Upgrade 5 — Transformer sources + grounding flags
# ---------------------------------------------------------------------------
SOURCE = ("the quick brown fox jumps over the lazy dog near the river "
          "bank every single morning before the sun rises over the "
          "quiet hills")


def test_beat_confidence_thresholds():
    grounded = "quick brown fox jumps over lazy dog river"
    assert transformer.beat_confidence(grounded, SOURCE) == "high"
    mixed = "quick brown fox cooking rice"
    assert transformer.beat_confidence(mixed, SOURCE) == "medium"
    novel = ("Cooking rice at home takes patience and exactly the "
             "right amount of water")
    assert transformer.beat_confidence(novel, SOURCE) == "low"


def test_transform_result_carries_sources_and_confidence(monkeypatch):
    beats = [
        {"start_sec": 0, "narration": "quick brown fox jumps over "
                                      "lazy dog river",
         "visual_prompt": "A fox by a river at dawn, wide shot",
         "on_screen_text": ""},
        {"start_sec": 5, "narration": "Cooking rice at home takes "
                                      "patience and exactly the right "
                                      "amount of water",
         "visual_prompt": "Hands rinsing rice in a steel bowl",
         "on_screen_text": ""},
    ]
    response = json.dumps({"source_ideas": ["idea"], "angle": "fresh",
                           "cta": "Follow for more", "beats": beats})
    saved = {}
    monkeypatch.setattr(transformer, "extract_source",
                        lambda url: (SOURCE, "video"))
    monkeypatch.setattr(transformer.tools, "retrieve",
                        lambda *a, **k: [])
    monkeypatch.setattr(
        transformer.tools, "format_context",
        lambda chunks: ("ctx", ["kb-hooks.md", "kb-policy.pdf"]))
    monkeypatch.setattr(transformer.memory, "save_output",
                        lambda *a, **k: saved.update(payload=a[3]))
    monkeypatch.setattr(transformer.config, "get_llm", lambda: object())
    fake = _FakeLLM([response], [])
    monkeypatch.setattr(transformer.config, "call_llm_with_failover",
                        lambda make_call, attempts=3: make_call(fake))
    res = transformer.transform_link(YT_URL)
    assert res.sources == [f"Source (video): {YT_URL}",
                           "Knowledge base: kb-hooks.md",
                           "Knowledge base: kb-policy.pdf"]
    assert [b.confidence for b in res.beats] == ["high", "low"]
    assert saved["payload"]["sources"] == res.sources


def test_schema_defaults_stay_backward_compatible():
    beat = ScriptBeat(start_sec=0, narration="n", visual_prompt="v")
    assert beat.confidence == "medium"
    res = TransformResult(source_url="u", source_ideas=[], angle="",
                          original_script="s", overlap_pct=0)
    assert res.sources == []
