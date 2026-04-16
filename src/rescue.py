"""LLM-based discriminator rescue for close calls at cascade L3.

When classify_cascade flags `close_call=True`, this module calls the LLM
with a minimal prompt containing only the relevant discriminator rule
from the ontology plus the observed cue vector, and asks it to pick one
of the two contender signals.

Uses a lightweight client-protocol: any object with `.messages_create(**kwargs)`
returning {"content": [{"type": "text", "text": <str>}], ...} works.
This lets tests inject a stub.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .cascade import CascadeResult
from .ontology import get_flat_cue_list


DEFAULT_MODEL = "claude-sonnet-4-20250514"


class LLMClient(Protocol):
    def messages_create(self, **kwargs) -> dict: ...


@dataclass
class RescueResult:
    fired: bool
    final_signal: str
    flipped: bool
    parse_failed: bool
    raw_response: str | None
    prompt: str | None


def _extract_top2_discriminator(
    ontology: dict, sig_a: str, sig_b: str,
) -> str:
    """Look up the discriminator rule for the (sig_a, sig_b) pair."""
    a_data = ontology["signals"][sig_a]
    b_data = ontology["signals"][sig_b]

    a_key = f"vs_{sig_b}"
    b_key = f"vs_{sig_a}"
    a_rule = a_data.get("discriminators", {}).get(a_key)
    b_rule = b_data.get("discriminators", {}).get(b_key)

    parts: list[str] = []
    if a_rule:
        parts.append(f"{sig_a} {a_key}: {a_rule}")
    if b_rule:
        parts.append(f"{sig_b} {b_key}: {b_rule}")
    if not parts:
        parts.append(f"(no discriminator rule found for {sig_a} vs {sig_b})")
    return "\n".join(parts)


def _build_prompt(
    cue_vector: np.ndarray,
    ontology: dict,
    cascade: CascadeResult,
) -> str:
    cue_names = get_flat_cue_list(ontology)
    activations = sorted(
        [(name, float(cue_vector[i])) for i, name in enumerate(cue_names)],
        key=lambda kv: kv[1], reverse=True,
    )
    top_cues = [f"  - {n}: {v:.2f}" for n, v in activations[:10] if v > 0.1]

    sig_a, score_a = cascade.top_2[0]
    sig_b, score_b = cascade.top_2[1]
    rule = _extract_top2_discriminator(ontology, sig_a, sig_b)

    return (
        f"You are a close-call disambiguation step in an emotion classifier.\n"
        f"The cascade is uncertain between '{sig_a}' (score {score_a:.3f}) "
        f"and '{sig_b}' (score {score_b:.3f}).\n\n"
        f"Observed cue activations (top 10):\n"
        + "\n".join(top_cues)
        + f"\n\nDiscriminator rule:\n{rule}\n\n"
        f"Based on the cues and the discriminator rule, which signal is it? "
        f"Respond with a single JSON object: "
        f'{{"signal": "<one of {sig_a!r} or {sig_b!r}>", "reason": "<one sentence>"}}. '
        f"No other output."
    )


def _parse_response(text: str, allowed: list[str]) -> str | None:
    """Return the chosen signal if the response matches one of the allowed signals.

    Accepts either:
      1. A plain-text response whose stripped form case-insensitively matches
         one of `allowed`, or
      2. A JSON object with a "signal" field whose value is in `allowed`.

    Returns None if neither form yields a valid choice.
    """
    if not isinstance(text, str):
        return None

    stripped = text.strip()
    lowered_allowed = {a.lower(): a for a in allowed}

    # Plain-text match first (cheap, common when stub returns a bare name)
    if stripped.lower() in lowered_allowed:
        return lowered_allowed[stripped.lower()]

    # Try to extract a JSON object
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < 0 or end <= start:
        return None
    try:
        obj = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    sig = obj.get("signal")
    if isinstance(sig, str) and sig in allowed:
        return sig
    return None


def rescue_close_call(
    cue_vector: np.ndarray,
    cascade: CascadeResult,
    ontology: dict,
    client: LLMClient | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 200,
) -> RescueResult:
    """If the cascade flagged a close call, consult the LLM to pick top1 vs top2.

    Falls back to `cascade.predicted_signal` on any parse failure.
    """
    if not cascade.close_call or len(cascade.top_2) < 2:
        return RescueResult(
            fired=False,
            final_signal=cascade.predicted_signal,
            flipped=False,
            parse_failed=False,
            raw_response=None,
            prompt=None,
        )

    prompt = _build_prompt(cue_vector, ontology, cascade)
    sig_a, _ = cascade.top_2[0]
    sig_b, _ = cascade.top_2[1]

    if client is None:
        from anthropic import Anthropic
        real = Anthropic()
        def _call(**kwargs):
            msg = real.messages.create(**kwargs)
            return {"content": [{"type": "text", "text": msg.content[0].text}]}
        client_call = _call
    else:
        client_call = client.messages_create

    raw = client_call(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    text = raw["content"][0]["text"]
    chosen = _parse_response(text, [sig_a, sig_b])

    if chosen is None:
        return RescueResult(
            fired=True,
            final_signal=cascade.predicted_signal,  # fallback
            flipped=False,
            parse_failed=True,
            raw_response=text,
            prompt=prompt,
        )

    flipped = chosen != cascade.predicted_signal
    return RescueResult(
        fired=True,
        final_signal=chosen,
        flipped=flipped,
        parse_failed=False,
        raw_response=text,
        prompt=prompt,
    )
