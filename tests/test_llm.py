"""The LLM path, with the OpenAI client mocked (no network, no key needed)."""
from types import SimpleNamespace

import openai

from medguard import llm


class _FakeClient:
    def __init__(self, api_key):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.seen = None

    def _create(self, **kwargs):
        _FakeClient.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Takes loratadine 5 MG daily [S1]."))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50),
        )


def test_llm_mode_uses_versioned_prompt_and_tracks_cost(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", _FakeClient)
    sources = [{"doc_type": "medications", "date": "2025-01-01", "text": "ACTIVE: Loratadine 5 MG Chewable Tablet"}]
    g = llm.generate("What medications?", "PT-TEST", sources, api_key="sk-test")
    assert g.mode == "llm" and g.prompt_version == llm.load_prompt()["version"]
    assert g.input_tokens == 1000 and g.output_tokens == 50 and g.cost_usd > 0
    msgs = _FakeClient.last_kwargs["messages"]
    assert "[S1] (medications, 2025-01-01)" in msgs[1]["content"]
    assert _FakeClient.last_kwargs["temperature"] == 0
