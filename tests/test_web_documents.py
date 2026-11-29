"""The web-documents stage (chunk, contextualize, embed) without a database.

The contract under test:
  * only artifacts of a served kind are selected, at every step, and each step is bounded
  * no LLM client, or a contextualize that fails, still embeds the chunks (bare)
  * a transport failure stops contextualizing for the pass, embeds anyway, and is not
    held against the artifact
  * the poller stage is a no-op without an embedder or when switched off, gives up on an
    artifact after repeated failures, and pauses contextualizing after a transport error
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any

import pytest

from ingestion import web_documents as wd
from ingestion.llm_client import LLMHTTPError, UsageLimitError


class _Conn:
    """Counts commits; the stage's SQL is replaced by the fakes below."""

    def __init__(self) -> None:
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1


class _Resp:
    def __init__(self, text: str) -> None:
        self.content = [type("C", (), {"text": text})()]


class _LLM:
    """``messages.create`` stand-in: answers a context for every chunk in the prompt, or
    raises / returns the queued replies."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kw: Any) -> _Resp:
        self.calls.append(kw)
        if self.replies:
            r = self.replies.pop(0)
            if isinstance(r, BaseException):
                raise r
            return _Resp(r)
        m = re.search(r"Below are (\d+) chunks", kw["messages"][0]["content"])
        n = int(m.group(1)) if m else 0
        return _Resp(
            json.dumps({"contexts": [{"idx": i, "context": f"ctx {i}"} for i in range(n)]})
        )


class _Embedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str], task: str = "document") -> list[list[float]]:
        assert task == "document"
        self.calls.append(list(texts))
        return [[0.0] for _ in texts]


class _Store:
    """In-memory web_chunks for the process_pending fakes: artifact id -> chunk rows."""

    def __init__(
        self,
        to_chunk: dict[int, int] | None = None,
        chunks: dict[int, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.to_chunk = dict(to_chunk or {})  # artifact id -> chunks it will produce
        self.chunks = chunks or {}
        self.seen: dict[str, list[Any]] = {}
        self.next_id = 1000

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def pending_chunk(conn, kinds, limit=None, exclude=()):
            self.seen.setdefault("chunk", []).append((tuple(kinds), limit, tuple(exclude)))
            ids = [a for a in sorted(self.to_chunk) if a not in exclude]
            return [(a, "x", None, "research_brief", "t") for a in ids[:limit]]

        def chunk_artifact(conn, aid):
            n = self.to_chunk.pop(aid)
            self.chunks[aid] = []
            for i in range(n):
                self.next_id += 1
                self.chunks[aid].append(
                    {"id": self.next_id, "idx": i, "content": f"c{i}", "prefix": None, "emb": False}
                )
            return n

        def pending_context(conn, kinds, limit, exclude=()):
            self.seen.setdefault("context", []).append((tuple(kinds), limit, tuple(exclude)))
            ids = [
                a
                for a in sorted(self.chunks)
                if a not in exclude and any(c["prefix"] is None for c in self.chunks[a])
            ]
            return [(a, "document text") for a in ids[:limit]]

        def artifact_chunks(conn, aid):
            return [(c["id"], c["idx"], c["content"]) for c in self.chunks.get(aid, [])]

        def write_contexts(conn, ids, contexts):
            for c in self._all():
                if c["id"] in ids:
                    c["prefix"] = contexts[list(ids).index(c["id"])]
                    c["emb"] = False

        def pending_embed(conn, limit, kinds=None):
            self.seen.setdefault("embed", []).append(
                (None if kinds is None else tuple(kinds), limit)
            )
            rows = [(c["id"], c["content"], c["prefix"]) for c in self._all() if not c["emb"]]
            return rows[:limit]

        def write_embeddings(conn, rows, embeddings):
            ids = {r[0] for r in rows}
            for c in self._all():
                if c["id"] in ids:
                    c["emb"] = True
            return len(rows)

        for fn in (
            pending_chunk,
            chunk_artifact,
            pending_context,
            artifact_chunks,
            write_contexts,
            pending_embed,
            write_embeddings,
        ):
            monkeypatch.setattr(wd, fn.__name__, fn)

    def _all(self) -> list[dict[str, Any]]:
        return [c for cs in self.chunks.values() for c in cs]


def test_new_artifact_is_chunked_contextualized_then_embedded_once(monkeypatch):
    store = _Store(to_chunk={1: 3})
    store.install(monkeypatch)
    emb, llm = _Embedder(), _LLM()

    stats = wd.process_pending(_Conn(), emb, llm, limit=5, model="m")

    assert (stats.chunked, stats.chunks, stats.contextualized, stats.embedded) == (1, 3, 1, 3)
    assert emb.calls == [["ctx 0\n\nc0", "ctx 1\n\nc1", "ctx 2\n\nc2"]]
    assert llm.calls[0]["model"] == "m"
    assert stats.worked()


def test_without_an_llm_chunks_are_embedded_bare_and_stay_pending(monkeypatch):
    store = _Store(to_chunk={1: 2})
    store.install(monkeypatch)
    emb = _Embedder()

    stats = wd.process_pending(_Conn(), emb, None, limit=5)

    assert (stats.contextualized, stats.embedded) == (0, 2)
    assert emb.calls == [["c0", "c1"]]
    assert "context" not in store.seen  # no LLM: the step does not even select
    assert all(c["prefix"] is None for c in store.chunks[1])  # a later pass can contextualize

    # A later pass with a client contextualizes and re-embeds them, with the prefix.
    stats = wd.process_pending(_Conn(), emb, _LLM(), limit=5)
    assert (stats.contextualized, stats.embedded) == (1, 2)
    assert emb.calls[-1] == ["ctx 0\n\nc0", "ctx 1\n\nc1"]


def test_a_failed_contextualize_is_reported_and_still_embedded_bare(monkeypatch):
    store = _Store(to_chunk={1: 2})
    store.install(monkeypatch)
    emb = _Embedder()
    llm = _LLM("not json", "not json", "not json")  # three attempts, none validates

    stats = wd.process_pending(_Conn(), emb, llm, limit=5)

    assert stats.failed == [1]
    assert stats.stopped == ""
    assert stats.embedded == 2
    assert emb.calls == [["c0", "c1"]]
    assert all(c["prefix"] is None for c in store.chunks[1])
    assert "contextualize failed for 1" in stats.line()


def test_an_artifact_that_breaks_calls_on_its_own_does_not_block_the_queue(monkeypatch):
    store = _Store(to_chunk={1: 2, 2: 2})
    store.install(monkeypatch)
    llm = _LLM(LLMHTTPError("HTTP 400: prompt rejected", status_code=400))

    stats = wd.process_pending(_Conn(), _Embedder(), llm, limit=5)

    assert len(llm.calls) == 2  # artifact 2 was still tried
    assert stats.contextualized == 1
    assert stats.failed == [1]  # the provider answered after it: its own failure
    assert stats.stopped == ""
    assert stats.embedded == 4


def test_transport_errors_with_no_success_stop_and_count_nothing(monkeypatch):
    store = _Store(to_chunk={1: 2, 2: 2, 3: 2})
    store.install(monkeypatch)
    llm = _LLM(LLMHTTPError("HTTP 401", status_code=401), LLMHTTPError("HTTP 401"))

    stats = wd.process_pending(_Conn(), _Embedder(), llm, limit=5)

    assert len(llm.calls) == 2  # two in a row: the provider is down, artifact 3 not tried
    assert stats.stopped.startswith("LLMHTTPError")
    assert stats.failed == []
    assert stats.embedded == 6

    # A lone suspect with nothing after it is not counted either.
    store = _Store(to_chunk={1: 2})
    store.install(monkeypatch)
    stats = wd.process_pending(_Conn(), _Embedder(), _LLM(LLMHTTPError("x")), limit=5)
    assert stats.failed == [] and stats.stopped


def test_a_usage_limit_stops_contextualizing_but_not_embedding(monkeypatch):
    store = _Store(to_chunk={1: 2, 2: 2})
    store.install(monkeypatch)
    emb = _Embedder()
    llm = _LLM(UsageLimitError("cap"))

    stats = wd.process_pending(_Conn(), emb, llm, limit=5)

    assert len(llm.calls) == 1  # stopped at once, artifact 2 never tried
    assert stats.stopped.startswith("UsageLimitError")
    assert stats.failed == []  # not held against the artifact
    assert stats.embedded == 4


def test_a_single_chunk_document_gets_an_empty_prefix_without_a_call(monkeypatch):
    store = _Store(to_chunk={1: 1})
    store.install(monkeypatch)
    llm = _LLM()

    stats = wd.process_pending(_Conn(), _Embedder(), llm, limit=5)

    assert llm.calls == []
    assert stats.contextualized == 1
    assert store.chunks[1][0]["prefix"] == ""


def test_every_step_selects_served_kinds_only_and_is_bounded(monkeypatch):
    store = _Store(to_chunk={i: 1 for i in range(1, 9)})
    store.install(monkeypatch)

    stats = wd.process_pending(
        _Conn(), _Embedder(), _LLM(), limit=3, skip_chunk=[7], skip_context=[2], embed_cap=2
    )

    assert store.seen["chunk"] == [(wd.SERVED_KINDS, 3, (7,))]
    assert store.seen["context"] == [(wd.SERVED_KINDS, 3, (2,))]
    assert all(k == wd.SERVED_KINDS for k, _ in store.seen["embed"])
    assert stats.chunked == 3
    assert stats.contextualized == 2  # artifacts 1 and 3; 2 is skipped
    assert stats.embedded == 2  # the embed cap


def test_served_kinds_are_the_ones_recall_serves():
    from mcp_server import recall_web

    assert recall_web.SERVED_KINDS is wd.SERVED_KINDS
    assert wd.SERVED_KINDS == ("research_brief",)
    for k in ("web_scrape", "search_result_set", "research_job_ref"):
        assert k not in wd.SERVED_KINDS


def test_an_unchunkable_artifact_is_reported(monkeypatch):
    store = _Store(to_chunk={1: 0})
    store.install(monkeypatch)

    stats = wd.process_pending(_Conn(), _Embedder(), None, limit=5)

    assert stats.unchunkable == [1]
    assert not stats.worked()


def test_parse_contexts_pads_one_missing_entry_and_rejects_low_coverage():
    ok = json.dumps({"contexts": [{"idx": 0, "context": "a"}, {"idx": 1, "context": "b"}]})
    assert wd.parse_contexts(ok, 3) == (["a", "b", ""], None)
    low = json.dumps({"contexts": [{"idx": 0, "context": "a"}]})
    contexts, reason = wd.parse_contexts(low, 10)
    assert contexts is None and reason and "1/10" in reason
    assert wd.parse_contexts("{", 1)[0] is None


@pytest.mark.parametrize(("raw", "on"), [(None, True), ("1", True), ("0", False), ("no", False)])
def test_kill_switch(monkeypatch, raw, on):
    if raw is None:
        monkeypatch.delenv("SYNAPSE_WEB_DOCUMENTS", raising=False)
    else:
        monkeypatch.setenv("SYNAPSE_WEB_DOCUMENTS", raw)
    assert wd.enabled() is on


@pytest.mark.parametrize(("raw", "want"), [(None, 5), ("2", 2), ("0", 1), ("x", 5)])
def test_batch_from_env(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv("SYNAPSE_WEB_DOCUMENTS_BATCH", raising=False)
    else:
        monkeypatch.setenv("SYNAPSE_WEB_DOCUMENTS_BATCH", raw)
    assert wd.batch_from_env() == want


# --- the poller stage ------------------------------------------------------------------


class _DB:
    @contextmanager
    def _conn(self):
        yield _Conn()


def _poller(**kw: Any):
    from ingestion.poller import Poller

    return Poller(db=_DB(), **kw)  # type: ignore[arg-type]


class _Recorder:
    def __init__(self, *results: wd.ProcessStats) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, conn: Any, embedder: Any, llm: Any, **kw: Any) -> wd.ProcessStats:
        self.calls.append({"llm": llm, **kw})
        return self.results.pop(0) if self.results else wd.ProcessStats()


def test_poller_stage_is_a_no_op_without_an_embedder_or_when_switched_off(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(wd, "process_pending", rec)
    assert _poller(web_llm=object()).process_web_documents() == 0
    monkeypatch.setenv("SYNAPSE_WEB_DOCUMENTS", "0")
    assert _poller(web_embedder=object()).process_web_documents() == 0
    assert rec.calls == []


def test_poller_stage_passes_the_batch_and_model(monkeypatch):
    rec = _Recorder(wd.ProcessStats(embedded=4))
    monkeypatch.setattr(wd, "process_pending", rec)
    monkeypatch.setenv("SYNAPSE_WEB_DOCUMENTS_BATCH", "2")
    from ingestion import llm_client

    stages: list[str] = []
    monkeypatch.setattr(llm_client, "stage_model", lambda s: stages.append(s) or "stage-model")
    llm = object()

    assert _poller(web_embedder=object(), web_llm=llm).process_web_documents() == 4

    (call,) = rec.calls
    assert call["llm"] is llm
    assert call["limit"] == 2
    assert call["model"] == "stage-model"
    assert stages == [wd.STAGE]


def test_poller_stage_without_an_llm_still_runs(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(wd, "process_pending", rec)
    _poller(web_embedder=object()).process_web_documents()
    assert rec.calls[0]["llm"] is None
    assert rec.calls[0]["model"] is None


def test_poller_gives_up_on_an_artifact_after_repeated_failures(monkeypatch):
    from ingestion import poller as poller_mod

    n = poller_mod._WEB_CONTEXT_MAX_FAILURES
    rec = _Recorder(*[wd.ProcessStats(failed=[9]) for _ in range(n)])
    monkeypatch.setattr(wd, "process_pending", rec)
    p = _poller(web_embedder=object(), web_llm=object())

    for _ in range(n + 1):
        p.process_web_documents()

    assert [c["skip_context"] for c in rec.calls] == [[]] * n + [[9]]


def test_poller_remembers_unchunkable_artifacts(monkeypatch):
    rec = _Recorder(wd.ProcessStats(unchunkable=[4]))
    monkeypatch.setattr(wd, "process_pending", rec)
    p = _poller(web_embedder=object())
    p.process_web_documents()
    p.process_web_documents()
    assert [c["skip_chunk"] for c in rec.calls] == [[], [4]]


def test_poller_pauses_contextualizing_after_a_transport_error(monkeypatch):
    from ingestion import poller as poller_mod

    rec = _Recorder(wd.ProcessStats(stopped="UsageLimitError: cap"))
    monkeypatch.setattr(wd, "process_pending", rec)
    clock = [1000.0]
    monkeypatch.setattr(poller_mod.time, "monotonic", lambda: clock[0])
    llm = object()
    p = _poller(web_embedder=object(), web_llm=llm)

    p.process_web_documents()
    p.process_web_documents()  # paused: embed-only pass, no LLM
    clock[0] += poller_mod._WEB_CONTEXT_PAUSE_S + 1
    p.process_web_documents()

    assert [c["llm"] for c in rec.calls] == [llm, None, llm]


def test_poller_logs_once_when_work_was_done_and_is_silent_when_idle(monkeypatch, caplog):
    rec = _Recorder(wd.ProcessStats(chunked=1, chunks=2, embedded=2), wd.ProcessStats())
    monkeypatch.setattr(wd, "process_pending", rec)
    p = _poller(web_embedder=object())
    with caplog.at_level("INFO", logger="ingestion.poller"):
        p.process_web_documents()
        p.process_web_documents()
    msgs = [r.getMessage() for r in caplog.records if r.name == "ingestion.poller"]
    assert msgs == ["web documents: chunked 1 (2 chunks), contextualized 0, embedded 2 chunks"]


def test_make_poller_wires_the_embedder_and_llm(monkeypatch):
    from ingestion import embedding, llm_client, poller

    sentinel_llm, sentinel_emb = object(), object()
    monkeypatch.setattr(llm_client, "create_llm_client", lambda *a, **k: sentinel_llm)
    monkeypatch.setattr(embedding, "create_embedder", lambda *a, **k: sentinel_emb)
    monkeypatch.setattr("ingestion.extractor.ExtractionPipeline", lambda **k: object())
    monkeypatch.setattr("ingestion.kg_client.KGClient", lambda *a, **k: object())

    p = poller.make_poller("postgresql://x/y_test", voyage_api_key="k")

    assert p._web_embedder is sentinel_emb
    assert p._web_llm is sentinel_llm
