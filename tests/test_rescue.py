"""Tests for the discriminator rescue mechanism.

Uses a stub LLM client so no network calls happen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from src.cascade import classify_cascade
from src.ontology import build_signal_profile
from src.rescue import RescueResult, rescue_close_call


@dataclass
class StubLLMClient:
    """Emulates the anthropic client for tests."""
    scripted_answer: str
    calls: list[dict] = None

    def __post_init__(self):
        self.calls = []

    def messages_create(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return {
            "content": [{"type": "text", "text": self.scripted_answer}],
            "stop_reason": "end_turn",
        }


def test_rescue_does_not_fire_on_non_close_call(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = profiles["joy"].copy()
    cascade = classify_cascade(vec, ontology)
    client = StubLLMClient(scripted_answer="joy")
    res = rescue_close_call(cue_vector=vec, cascade=cascade, ontology=ontology, client=client)
    assert res.fired is False
    assert res.final_signal == cascade.predicted_signal
    assert len(client.calls) == 0


def test_rescue_fires_on_close_call(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = 0.5 * profiles["anxiety"] + 0.5 * profiles["fear"]
    cascade = classify_cascade(vec, ontology, close_call_delta=0.1)
    assert cascade.close_call  # sanity

    # Stub responds "fear" — opposite of whatever cascade picked, to force a flip
    cascade_top1 = cascade.predicted_signal
    rescue_answer = "fear" if cascade_top1 == "anxiety" else "anxiety"
    client = StubLLMClient(scripted_answer=rescue_answer)

    res = rescue_close_call(cue_vector=vec, cascade=cascade, ontology=ontology, client=client)
    assert res.fired is True
    assert res.final_signal == rescue_answer
    assert res.flipped is True
    assert len(client.calls) == 1


def test_rescue_call_payload_includes_discriminator_rule(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = 0.5 * profiles["anxiety"] + 0.5 * profiles["fear"]
    cascade = classify_cascade(vec, ontology, close_call_delta=0.1)
    client = StubLLMClient(scripted_answer=cascade.predicted_signal)
    _ = rescue_close_call(cue_vector=vec, cascade=cascade, ontology=ontology, client=client)

    call = client.calls[0]
    # The prompt must reference the two contender signals
    prompt_text = str(call)
    assert cascade.top_2[0][0] in prompt_text
    assert cascade.top_2[1][0] in prompt_text


def test_rescue_robust_to_malformed_llm_output(ontology: dict) -> None:
    """If the LLM emits junk, rescue must fall back to cascade's top1."""
    profiles = build_signal_profile(ontology)
    vec = 0.5 * profiles["anxiety"] + 0.5 * profiles["fear"]
    cascade = classify_cascade(vec, ontology, close_call_delta=0.1)
    client = StubLLMClient(scripted_answer="<???>garbage<???>")
    res = rescue_close_call(cue_vector=vec, cascade=cascade, ontology=ontology, client=client)
    assert res.fired is True
    assert res.final_signal == cascade.predicted_signal  # fallback
    assert res.parse_failed is True
