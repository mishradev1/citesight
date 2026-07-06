"""LLM-as-judge groundedness scoring.

Used by the verifier node (agents/nodes.verify) to decide whether an answer is
supported by the retrieved pages, and reusable by the eval harness for a faithfulness
metric. Uses the pluggable LLM layer (Gemini by default) with ``judge_model``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from citesight.config import Settings, get_settings
from citesight.llm import get_llm_client

_JUDGE_SYSTEM = (
    "You are a strict grader. Decide whether the ANSWER is fully supported by the page "
    "excerpts in CONTEXT. It is grounded only if every factual claim appears in the "
    "context. Reply with ONE JSON object and nothing else: "
    '{"grounded": true|false, "score": 0.0-1.0, "reason": "<short>"}.'
)


@dataclass
class GroundednessVerdict:
    grounded: bool
    score: float
    reason: str


def _extract_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class LLMJudge:
    def __init__(self, settings: Settings | None = None, client=None) -> None:
        self._settings = settings or get_settings()
        self._client = client or get_llm_client(self._settings, self._settings.judge_model)

    def grounded(self, question: str, answer: str, context: str) -> GroundednessVerdict:
        user = f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"
        data = _extract_json(self._client.complete(_JUDGE_SYSTEM, user, max_tokens=256)) or {}
        try:
            score = float(data.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        grounded = bool(data.get("grounded", score >= 0.5))
        return GroundednessVerdict(grounded=grounded, score=score, reason=str(data.get("reason", ""))[:300])
