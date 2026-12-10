"""dream->skills: a new skill is drafted and reviewed from what its sessions show.

session_evidence.derive_excerpts turns a derive row's evidence sessions into the user's
requests and the tool calls that bear on the candidate; skill_draft writes from that block
and autoreview shows the reviewer and verifier the same block. The ledger's derive identity
also takes the summary-embedding cosine, so one procedure worded differently on another
night joins its row."""

from __future__ import annotations

from datetime import UTC, datetime

from dream.skills import autoreview as AR
from dream.skills import session_evidence as SE
from dream.skills import skill_derive as SD
from dream.skills import skill_draft as DR
from dream.skills.skill_ledger import SUMMARY_COS, _DeriveMatchRow, _resolve_id

_BODY = "---\nname: adb-tv-triage\ndescription: debug an app on the tv over adb\n---\n# adb\n1. x\n"
_DAY = datetime(2026, 12, 8, 1, 0, tzinfo=UTC)


def _ep(seq, human, content, sid="sess-adb-1"):
    return SE._EpisodeRow(sid, seq, human, content, _DAY)


_ROW = {
    "id": 9,
    "kind": "derive",
    "name": "adb-android-tv-app-triage",
    "summary": "Connect to the Android TV over adb, read logcat for the app, diagnose it.",
    "signature": "adb connect <ip>:5555 -> adb shell pidof -> adb logcat --pid",
    "trigger_phrasings": ["why won't the app sign in on my tv"],
    "evidence": [
        {"session_id": "sess-adb-1", "class": "judge", "signal": "gap_scan", "date": "2026-12-08"},
        {"session_id": "sess-adb-0", "class": "judge", "signal": "gap_scan", "date": "2026-11-02"},
    ],
}

_EPS = [
    _ep(1, "the tsn app won't sign in on my tv", "[user] the tsn app won't sign in on my tv"),
    _ep(
        2,
        None,
        "[tool:ToolSearch] select:recall\n\n"
        "[tool:Bash] adb connect 192.168.20.180:5555; adb -s 192.168.20.180:5555 shell pidof ca.tsn\n\n"
        "[result] connected",
    ),
    _ep(3, "now place the call", "[tool:Bash] cd ~/services/phone-agent && ./call.py --help"),
    _ep(
        4,
        None,
        "[tool:Bash] adb -s 192.168.20.180:5555 shell logcat -d --pid=123 TOKEN=abcdef123456",
    ),
    _ep(5, "Base directory for this skill: /home/x/.claude/skills/adb", "[user] Base directory"),
]


def test_a_session_block_keeps_the_lines_about_the_candidate():
    block = SE.session_block("sess-adb-1", _EPS, SE.topic_tokens(_ROW))
    assert block.startswith("SESSION sess-adb (2026-12-08)")
    assert "$ adb connect 192.168.20.180:5555" in block
    assert "logcat -d --pid=123" in block
    assert "phone-agent" not in block  # the session's other work is left out
    assert "ToolSearch" not in block and "Base directory" not in block
    assert "the tsn app won't sign in on my tv" in block
    assert "abcdef123456" not in block and "TOKEN=<redacted>" in block


def test_the_agents_own_memory_calls_are_not_part_of_the_procedure():
    eps = [
        _ep(
            1,
            "the app won't sign in on my tv",
            "[tool:mcp__plugin_synapse_synapse__recall] adb tv app sign in logcat",
        ),
        _ep(2, None, "[tool:mcp__claude_ai_Synapse__recall_feedback] adb tv app sign in logcat"),
        _ep(3, None, "[tool:mcp__plugin_synapse_synapse__remember] adb connect needs the tv ip"),
        _ep(4, None, "[tool:Bash] adb connect 192.168.20.180:5555"),
        _ep(5, None, "[tool:mcp__firecrawl__firecrawl_scrape] https://example.com/adb-logcat-docs"),
    ]
    block = SE.session_block("sess-adb-1", eps, SE.topic_tokens(_ROW))
    assert "synapse" not in block.lower() and "$ adb connect" in block
    assert "firecrawl_scrape" in block  # another server's tool is still a step


def test_a_session_with_no_matching_call_gives_no_block():
    eps = [_ep(1, "sign in on my tv is broken", "[assistant] looking"), _EPS[2]]
    assert SE.session_block("sess-adb-1", eps, SE.topic_tokens(_ROW)) == ""


def test_an_explicit_request_row_gets_the_work_before_the_request():
    row = {"name": "explicit:ab7432d1", "summary": "should we update/create a skill for this?"}
    assert SE.topic_tokens(row) == set()
    eps = [
        _ep(1, "restore the nas share", "[tool:Bash] ssh nas zfs list -t snapshot"),
        _ep(2, None, "[tool:Bash] ssh nas zfs rollback tank/share@monday"),
        _ep(3, "should we update/create a skill for this?", "[tool:Bash] ls ~/.claude/skills"),
    ]
    block = SE.session_block("s", eps, set(), "should we update/create a skill for this?")
    assert "zfs rollback tank/share@monday" in block and "restore the nas share" in block
    assert "ls ~/.claude/skills" not in block  # what came after the request is not the procedure


def test_evidence_sessions_are_distinct_newest_first_and_capped():
    ev = [
        {"session_id": f"s{i}", "date": f"2026-12-0{i}", "signal": "gap_scan"} for i in range(1, 7)
    ]
    ev += [{"session_id": "s6", "date": "2026-12-06", "phrasing": "make this a skill"}, {"x": 1}]
    got = SE.evidence_sessions(ev)
    assert [sid for sid, _ in got] == ["s6", "s5", "s4", "s3"][: SE.MAX_SESSIONS]
    assert got[0][1] == "make this a skill"


class _Conn:
    """A connection that serves `rows` to the excerpt query (or fails it)."""

    def __init__(self, rows=None, fail=False):
        self.rows, self.fail, self.rolled_back = rows or [], fail, False

    def cursor(self, **kw):
        return self

    def execute(self, *a):
        if self.fail:
            raise RuntimeError("db gone")
        return self

    def fetchall(self):
        return self.rows

    def commit(self):
        pass

    def rollback(self):
        self.rolled_back = True


def test_derive_excerpts_reads_the_evidence_sessions_and_never_raises():
    text = SE.derive_excerpts(_Conn(_EPS), _ROW)
    assert "SESSION sess-adb" in text and "adb connect" in text
    assert SE.derive_excerpts(_Conn(_EPS), {"evidence": []}) == ""
    broken = _Conn(fail=True)
    assert SE.derive_excerpts(broken, _ROW) == "" and broken.rolled_back


def test_a_new_skill_is_drafted_from_the_excerpts(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(SD, "_draft_call", lambda p: calls.append(p) or _BODY)
    excerpts = SE.derive_excerpts(_Conn(_EPS), _ROW)
    assert DR.draft(_ROW, None, excerpts) == (_BODY, None)
    assert "WHAT THE SESSIONS SHOW" in calls[0] and "$ adb connect 192.168.20.180:5555" in calls[0]


def test_a_new_skill_with_nothing_to_write_from_is_not_drafted(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(SD, "_draft_call", lambda p: calls.append(p) or _BODY)
    assert DR.draft(_ROW, None, "") is None  # a bare gap_scan sighting: nothing to write from
    assert calls == []


def test_the_draft_pass_fetches_excerpts_for_derive_rows(monkeypatch):
    seen = {}
    monkeypatch.setattr(SE, "derive_excerpts", lambda conn, row: "SESSION x\n  $ adb devices")

    def fake_draft(row, registry_body, excerpts=""):
        seen[row["kind"]] = excerpts
        return None

    monkeypatch.setattr(DR, "draft", fake_draft)

    class _Cur:
        description = tuple(
            type("C", (), {"name": n}) for n in ("id", "kind", "name", "proposal_body")
        )

        def execute(self, *a):
            return self

        def fetchall(self):
            return [(1, "derive", "a", None), (2, "retune", "b", None)]

    conn = type("Cn", (), {"cursor": lambda self: _Cur(), "commit": lambda self: None})()
    DR.draft_pending(conn)
    assert seen == {"derive": "SESSION x\n  $ adb devices", "retune": ""}


def test_the_reviewer_and_the_verifier_read_the_excerpts():
    row = {**_ROW, "proposal_body": _BODY, "session_excerpts": "SESSION sess-adb\n  $ adb connect"}
    for prompt in (
        AR.reviewer_prompt(row, None, []),
        AR.verifier_prompt(row, None, [], reverse=False),
        AR.verifier_prompt(row, None, [], reverse=True),
    ):
        assert "- gap_scan" in prompt
        assert "WHAT THE SESSIONS SHOW" in prompt and "$ adb connect" in prompt
    bare = AR.reviewer_prompt({**_ROW, "proposal_body": _BODY}, None, [])
    assert "WHAT THE SESSIONS SHOW" not in bare


# ------------------------------------------------------------ derive identity: cosine leg
class _Cur:
    def __init__(self, rows):
        self._rows, self.connection, self.params = rows, self, None

    def cursor(self, **kw):
        return self

    def execute(self, sql, params=None):
        self.sql, self.params = sql, params
        return self

    def fetchall(self):
        return self._rows


def _match(cid, cos, sigkey="pm list logcat reboot tailscale", cooling=False):
    ev = [{"session_id": f"old-{cid}", "class": "judge", "signal": "gap_scan"}]
    return _DeriveMatchRow(cid, ev, sigkey, cooling, cos)


def test_the_same_procedure_in_other_words_joins_its_row():
    # no shared session and signatures that barely overlap (the adb rows of 2026-12)
    cur = _Cur([_match(1, 0.55), _match(2, SUMMARY_COS + 0.02), _match(3, SUMMARY_COS + 0.01)])
    got = _resolve_id(
        cur, "derive", "adb-tv", None, None, "adb connect dumpsys install", {"new"}, "[0.1]"
    )
    assert got is not None and got[0] == 2  # the closest summary wins
    assert cur.params[0] == "[0.1]" and "summary_embedding <=>" in cur.sql


def test_a_merely_related_summary_is_not_identity():
    cur = _Cur([_match(1, SUMMARY_COS - 0.01), _match(2, None)])
    assert _resolve_id(cur, "derive", "adb-tv", None, None, "adb connect", {"new"}, "[0.1]") is None


def test_session_overlap_outranks_a_similar_summary():
    shared = _DeriveMatchRow(
        7, [{"session_id": "new", "signal": "gap_scan"}], "adb connect install", False, 0.5
    )
    cur = _Cur([_match(1, 0.95), shared])
    got = _resolve_id(cur, "derive", "adb-tv", None, None, "adb connect install", {"new"}, "[0.1]")
    assert got is not None and got[0] == 7
