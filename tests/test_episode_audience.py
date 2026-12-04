"""The episode labeller's text handling (schema 072): the prompt it sends, how a turn is
cut into windows, its throughput knobs, and how one worker's share of a cycle is settled
(``_label_group``, with a stand-in classifier). The parts that write are
``test_audience_labels_db.py``.
"""

from __future__ import annotations

from ingestion import audience_labels
from ingestion import episode_audience as ea
from ingestion import fact_audience as fa
from ingestion.llm_client import UsageLimitError
from tests.helpers.labels import Judge


def test_the_episode_prompt_carries_the_fact_rules_and_names_career_moves():
    assert "P1." in ea.PROMPT and "P6." in ea.PROMPT and "\nW. " in ea.PROMPT
    p3 = ea.PROMPT.split("P3.", 1)[1].split("P4.", 1)[0]
    for word in ("Job searching", "recruiters", "interviews", "offers", "salary", "resume"):
        assert word in p3, word
    assert ea.PROMPT.count("{facts}") == 1


def test_windows_cover_the_whole_text_with_overlap():
    assert ea.windows(None) == [] and ea.windows("  \n ") == []
    assert ea.windows("a  b\n c") == ["a b c"]
    text = "".join(f"<{i}>" for i in range(500))[:2500]  # no window repeats another
    w = ea.windows(text)
    assert all(len(x) <= ea.WINDOW_CHARS for x in w)
    step = ea.WINDOW_CHARS - ea.WINDOW_OVERLAP
    assert [text.index(x) for x in w] == [i * step for i in range(len(w))]
    assert w[-1].endswith(text[-10:]) and len(w) == 4


def test_every_window_is_led_by_the_request_and_still_fits_one_prompt_line():
    text = "".join(f"<{i}>" for i in range(900))[:4000]
    w = ea.windows(text, "please   fix\nthe build " + "x" * 500)
    said = "please fix the build "
    lead = "[user asked: " + said + "x" * (ea.LEAD_CHARS - len(said)) + "] "
    assert len(w) > 3 and all(x.startswith(lead) for x in w)
    assert all(len(x) <= fa.FACT_CHARS for x in w)  # render() would cut anything longer
    assert [x[len(lead) :] for x in w] == ea.windows(text)  # the lead does not move the cut
    assert ea.windows("a b", None) == ea.windows("a b", "  ") == ["a b"]
    assert ea.windows("the body", "a title", "note") == ["[note: a title] the body"]
    assert "[user asked: ...]" in ea.PROMPT and "[note: ...]" in ea.PROMPT
    # The two cases a sample of real turns showed the model misses in technical text.
    assert "carries a QUERY" in ea.PROMPT and "prepared for a job interview" in ea.PROMPT


def test_strikes_are_read_from_the_end_of_the_label_model():
    assert ea.strikes(None) == ea.strikes("") == ea.strikes("m1") == 0
    assert ea.strikes("|failed:2") == 2 and ea.strikes("m1|failed:11") == 11
    assert ea.strikes("error:failed:3") == 0


def test_a_stale_version_is_open_and_version_zero_never_is():
    assert ea.open_sql("audience", 1) == "(audience IS NULL OR label_version BETWEEN 1 AND 0)"
    assert "BETWEEN 1 AND 2)" in ea.open_sql("audience", 3)


def test_the_digest_is_the_database_md5():
    assert ea.digest(None) == ea.digest("") == "d41d8cd98f00b204e9800998ecf8427e"


def test_the_throughput_knobs_are_clamped(monkeypatch):
    monkeypatch.setenv("SYNAPSE_EPISODE_AUDIENCE_WORKERS", "999")
    assert ea.workers_from_env() == ea.MAX_WORKERS
    monkeypatch.setenv("SYNAPSE_EPISODE_AUDIENCE_WORKERS", "junk")
    assert ea.workers_from_env() == ea.DEFAULT_WORKERS
    monkeypatch.setenv("SYNAPSE_EPISODE_AUDIENCE_BATCH", "0")
    assert ea.batch_from_env() == 1
    monkeypatch.setenv("SYNAPSE_EPISODE_AUDIENCE_CALLS", "-3")
    assert ea.calls_from_env() == 1


def test_the_backfill_clamps_batch_and_workers():
    assert audience_labels._clamp(10**6, 40, ea.MAX_BATCH) == ea.MAX_BATCH
    assert audience_labels._clamp(0, 40, ea.MAX_BATCH) == audience_labels._clamp(-5, 40, 100) == 1
    assert audience_labels._clamp(None, 40, ea.MAX_BATCH) == 40


# ---------------------------------------------------------------------------
# _label_group: pure apart from the write callback
# ---------------------------------------------------------------------------


def _turn(ep_id, *windows):
    return {"id": ep_id, "digest": f"d{ep_id}", "windows": list(windows), "strikes": 0}


def _group(monkeypatch, judge, episodes, batch, **kw):
    monkeypatch.setattr(fa, "structured_call", judge)
    writes: list[dict] = []
    stats = ea._label_group(
        object(), episodes, lambda rows: writes.append(dict(rows)), batch, "m1", **kw
    )
    written = {k: (v.audience, v.source, d) for w in writes for k, (v, d) in w.items()}
    return stats, written


def test_a_group_writes_each_turn_once_all_its_windows_are_answered(monkeypatch):
    judge = Judge()
    turns = [
        _turn(1, "a", "b", "c"),
        _turn(2, "d SECRET"),
        _turn(3),
        _turn(4, *["w"] * (ea.MAX_WINDOWS + 1)),
    ]
    stats, written = _group(monkeypatch, judge, turns, 2)
    assert written == {
        1: ("work-safe", "model", "d1"),
        2: ("personal", "model", "d2"),
        3: ("work-safe", "empty", "d3"),
        4: ("personal", "oversize", "d4"),
    }
    assert judge.calls == 2 and not stats.stopped and not stats.struck and not stats.unconfirmed
    assert stats.labelled == {
        "work-safe": 1,
        "personal": 1,
        "work-safe/empty": 1,
        "personal/oversize": 1,
    }


def test_one_private_window_in_a_later_batch_makes_the_turn_personal(monkeypatch):
    _stats, written = _group(monkeypatch, Judge(), [_turn(1, "a", "b", "c", "d SECRET")], 3)
    assert written == {1: ("personal", "model", "d1")}


def test_a_failed_window_in_a_turn_that_spans_batches_is_personal_once_a_later_call_succeeds(
    monkeypatch,
):
    # Turn 1 spans the first two calls and its last window breaks every call it is in.
    # Turn 3's call succeeds afterwards, so the failure was the text's, not the backend's.
    turns = [_turn(1, "a", "b", "c POISON"), _turn(2, "d"), _turn(3, "e")]
    stats, written = _group(monkeypatch, Judge(poison="POISON"), turns, 2)
    assert written == {
        1: ("personal", "error", "d1"),
        2: ("work-safe", "model", "d2"),
        3: ("work-safe", "model", "d3"),
    }
    assert not stats.stopped and not stats.unconfirmed and not stats.struck
    assert stats.labelled == {"work-safe": 2, "personal/error": 1}


def test_a_failure_with_no_success_after_it_is_written_by_nobody(monkeypatch):
    turns = [_turn(1, "a"), _turn(2, "b"), _turn(3, "c", "d POISON")]
    stats, written = _group(monkeypatch, Judge(poison="POISON"), turns, 2)
    assert written == {1: ("work-safe", "model", "d1"), 2: ("work-safe", "model", "d2")}
    assert stats.stopped == "classifier failing"
    assert {k: v[0].source for k, v in stats.unconfirmed.items()} == {3: "error"}


def test_a_turn_whose_windows_all_break_calls_ends_the_group_with_a_strike(monkeypatch):
    turns = [_turn(1, *["POISON"] * 6), _turn(2, "fine")]
    stats, written = _group(monkeypatch, Judge(poison="POISON"), turns, 4)
    assert written == {} and stats.stopped == "classifier failing"
    assert stats.struck == {1} and not stats.unconfirmed  # turn 2 was not in the failing call


def test_alone_a_failing_turn_is_left_to_the_caller_to_judge(monkeypatch):
    for windows in (["POISON"] * 6, ["a", "b POISON", "c"]):
        stats, written = _group(
            monkeypatch, Judge(poison="POISON"), [_turn(1, *windows)], 4, alone=True
        )
        assert written == {} and not stats.struck and not stats.stopped
        assert {k: v[0].source for k, v in stats.unconfirmed.items()} == {1: "error"}
    stats, written = _group(monkeypatch, Judge(), [_turn(1, "a", "b")], 4, alone=True)
    assert written == {1: ("work-safe", "model", "d1")} and not stats.unconfirmed


def test_a_usage_limit_ends_the_group_with_what_was_written(monkeypatch):
    judge = Judge(fail=UsageLimitError("limit"), fail_after=1)
    stats, written = _group(monkeypatch, judge, [_turn(1, "a"), _turn(2, "b")], 1)
    assert written == {1: ("work-safe", "model", "d1")} and stats.stopped == "usage limit"
    assert not stats.struck and not stats.unconfirmed
