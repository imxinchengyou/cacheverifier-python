"""write_check: an opt-in check run before an answer is written to the cache."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from cacheverifier import CacheVerifier
from cacheverifier.integrations._write_check import WriteGate
from cacheverifier.integrations.gptcache import CheckedDataManager


def test_gate_counts_and_never_blocks_on_a_broken_check(caplog):
    gate = WriteGate(lambda q, a: "wrong" not in a)
    writes: list = []
    gate.write("q", "right answer", lambda: writes.append(1))
    gate.write("q", "wrong answer", lambda: writes.append(2))
    assert writes == [1] and (gate.checked, gate.skipped) == (2, 1)

    none_gate = WriteGate(lambda q, a: None)
    assert none_gate.allows("q", "a") is True and none_gate.skipped == 0

    def boom(q, a):
        raise RuntimeError("judge down")

    with caplog.at_level(logging.WARNING):
        assert WriteGate(boom).allows("q", "a") is True  # cache as before, log it
    assert "write_check raised" in caplog.text


def test_background_gate_writes_later():
    gate = WriteGate(lambda q, a: a != "bad", background=True)
    writes: list = []
    gate.write("q", "good", lambda: writes.append("good"))
    gate.write("q", "bad", lambda: writes.append("bad"))
    gate.close()
    assert writes == ["good"]


class _FakeDataManager:
    def __init__(self):
        self.saved: list = []
        self.imported: list = []

    def save(self, question, answer, embedding_data, **kwargs):
        self.saved.append((question, answer, kwargs))

    def import_data(self, questions, answers, embedding_datas, session_ids):
        self.imported.append((questions, answers, embedding_datas, session_ids))

    def search(self, x):
        return ["passthrough", x]


class _Question:
    def __init__(self, content):
        self.content = content


def test_checked_data_manager_skips_answers_the_check_rejects():
    dm = _FakeDataManager()
    checked = CheckedDataManager(dm, write_check=lambda q, a: not a.startswith("DM us"))
    checked.save("my parcel is late", "Track it under Orders > Track.", [0.1], session=None)
    checked.save(_Question("refund status?"), ("DM us your order number", 0), [0.2])
    checked.save("an image", object(), [0.3])  # non-text answer: saved unchecked
    assert [s[0] for s in dm.saved] == ["my parcel is late", "an image"]
    assert dm.saved[0][2] == {"session": None}
    assert (checked.gate.checked, checked.gate.skipped) == (2, 1)

    checked.import_data(["a", "b"], ["fine", "DM us"], ["e1", "e2"], [None, "s"])
    assert dm.imported == [(["a"], ["fine"], ["e1"], [None])]
    assert checked.search(5) == ["passthrough", 5]  # everything else passes through


langchain_core = pytest.importorskip("langchain_core")
from langchain_core.caches import InMemoryCache
from langchain_core.outputs import Generation

from cacheverifier.integrations.langchain import VerifiedCache


def _cache(check, **kw) -> VerifiedCache:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"approved": True, "score": 1.0, "latency_ms": 5.0, "model_version": "stock", "threshold": 0.0}
        )

    client = CacheVerifier(api_key="cv_test", transport=httpx.MockTransport(handler))
    return VerifiedCache(InMemoryCache(), client=client, write_check=check, **kw)


def test_langchain_write_check_keeps_rejected_answers_out():
    seen: list = []

    def check(question, answer):
        seen.append((question, answer))
        return "sorry" not in answer

    cache = _cache(check)
    cache.update("which gate", "llm", [Generation(text="Gate B12.")])
    cache.update("baggage allowance", "llm", [Generation(text="sorry, I can't help")])
    assert cache.cache.lookup("which gate", "llm")[0].text == "Gate B12."
    assert cache.cache.lookup("baggage allowance", "llm") is None
    assert seen == [("which gate", "Gate B12."), ("baggage allowance", "sorry, I can't help")]
    assert (cache.write_gate.checked, cache.write_gate.skipped) == (2, 1)


def test_langchain_write_check_async_and_background():
    cache = _cache(lambda q, a: a != "bad")
    asyncio.run(cache.aupdate("q1", "llm", [Generation(text="good")]))
    asyncio.run(cache.aupdate("q2", "llm", [Generation(text="bad")]))
    assert cache.cache.lookup("q1", "llm") is not None and cache.cache.lookup("q2", "llm") is None

    bg = _cache(lambda q, a: a != "bad", write_check_background=True)
    bg.update("q1", "llm", [Generation(text="good")])
    asyncio.run(bg.aupdate("q2", "llm", [Generation(text="bad")]))
    bg.close()
    assert bg.cache.lookup("q1", "llm") is not None and bg.cache.lookup("q2", "llm") is None


def test_langchain_without_write_check_is_unchanged():
    cache = _cache(None)
    assert cache.write_gate is None
    cache.update("q", "llm", [Generation(text="a")])
    assert cache.cache.lookup("q", "llm")[0].text == "a"
