"""The episode labeller's text handling (schema 072): the prompt it sends, how a turn is
cut into windows, and its throughput knobs. The parts that write are
``test_audience_labels_db.py``.
"""

from __future__ import annotations

from ingestion import episode_audience as ea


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
    assert w[-1].endswith(text[-10:]) and len(w) == 3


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
