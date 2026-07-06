from citesight.evaluation.judge import LLMJudge, _extract_json


class _FakeClient:
    def __init__(self, text: str) -> None:
        self._text = text

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        return self._text


def test_extract_json_from_noisy_output():
    assert _extract_json('sure: {"grounded": true, "score": 0.9}')["grounded"] is True
    assert _extract_json("no json at all") is None


def test_judge_parses_verdict():
    judge = LLMJudge(client=_FakeClient('{"grounded": true, "score": 0.8, "reason": "supported"}'))
    verdict = judge.grounded("q", "a", "context")
    assert verdict.grounded is True
    assert verdict.score == 0.8
    assert verdict.reason == "supported"


def test_judge_defaults_when_unparseable():
    verdict = LLMJudge(client=_FakeClient("garbage, no json")).grounded("q", "a", "ctx")
    assert verdict.grounded is False
    assert verdict.score == 0.0


def test_judge_infers_grounded_from_score_when_flag_missing():
    verdict = LLMJudge(client=_FakeClient('{"score": 0.7}')).grounded("q", "a", "ctx")
    assert verdict.grounded is True  # score >= 0.5
