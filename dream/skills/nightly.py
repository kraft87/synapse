#!/usr/bin/env python3
# mypy: ignore-errors
"""dream->skills nightly lane (runs server-side in the dream container; entry: run_lane()).

Sequences the whole lane against the skills_lane ledger, reading its catalog from the
skill_registry table (the client's skills_sync owns the disk<->registry publish):
  1. consolidate    — embed any active skills missing a description embedding; skills whose
                      descriptions embed alike are read side by side by a judge, and the
                      pairs it says to merge are proposed (no disk access, no auto-merge)
  2. sync_usage     — episode [tool:Skill] markers -> skill_usage (+ dismissal); rollup into registry
  3. DERIVE         — gap scan -> cluster -> ledger (judge evidence)
  4. RETUNE         — under-trigger judge -> ledger retune/widen (judge evidence), each
                      session judged only against the skills served to it
  5. grounded       — dismissals -> retune/narrow; explicit "make a skill" -> derive grounded
     (then the v2 detectors, and a re-gate of open derive rows)
  6. draft          — every proposed derive/retune without a body (or with a stale retune
                      draft) gets a complete SKILL.md + base_body_hash (skill_draft.py)
  7. review queue   — auto-reject undeliverable retunes, expire unanswered proposals, store
                      a recommendation per draft (review_queue.py)
  7b. autopilot     — autoreview.run: roll back auto-applies that went wrong, and (when this
                      container has the reviewer) judge the queue and apply/reject the routine
                      rows; SKILLS_AUTOREVIEW = off | shadow | live
  8. decay + report — retire stale 'observe' candidates (proposed rows wait for review);
                      the verdict-first report when the queue changed, weekly otherwise
Incremental via skill_scan_cursor (whole-session scan since last_scan_at). --backfill ignores the watermark.

The LLM finders honor SKILL_MEASURE_MODEL (deepseek for cheap backfill); drafting uses Opus.
Nothing here writes skill_registry or sets status='promoted' except through
skill_sync_routes.apply_candidate: a person's review accept, or the autopilot's own apply
(dream/skills/autoreview.py, a recorded review row each).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

from psycopg.rows import class_row, dict_row

from . import (
    autoreview,
    config,
    post_fire,
    procedure_miner,
    review_queue,
    skill_draft,
    struggle_arc,
)
from . import skill_db_source as DB
from . import skill_derive as SD
from . import skill_doc as D
from . import skill_ledger as L

SM = SD.skill_measure

PROPOSALS_DIR = config.PROPOSALS_DIR
# Description-embedding cosine at which two skills are read side by side for a merge. The
# old bar (0.90, no judge) found one pair in six months and never proposed it: on 2026-12-10
# the closest two of the 38 active skills sat at 0.75. A cosine only nominates; the judge
# below reads both skills and decides.
OVERLAP_COS = float(os.environ.get("SKILLS_OVERLAP_COS", "0.65"))
OVERLAP_JUDGE_CAP = 3  # pairs judged per run (one judge call each); the rest wait a night
OVERLAP_BODY_CHARS = 6000  # each skill's body as the judge reads it

_OVERLAP_PROMPT = """You maintain a library of Claude Code skills (SKILL.md procedure documents). The
model picks a skill by matching the user's request against its description, so two skills that
do the same job compete for the same requests and each one costs context in every session.

Decide whether these two skills should be MERGED into one.

merge: they cover the same job or one is a subset of the other, so one skill with one
description would serve every request both serve now.
distinct: they do different jobs, serve different requests, or one is a general method and the
other a specific procedure. Sharing a domain, a tool or a few words is not a reason to merge.
When unsure, answer distinct: a wrong merge loses a working skill.

SKILL A: {a}
<<<
{a_body}
>>>

SKILL B: {b}
<<<
{b_body}
>>>

Output ONLY a JSON object, no prose:
{{"verdict": "merge" | "distinct", "keep": "the name of the skill that should absorb the other, or null",
 "reason": "one or two short sentences in plain words, no markdown"}}"""


def _cosine(a, b):
    import math

    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ------------------------------------------------- 1. consolidate pass (registry-based)
@dataclass(frozen=True, slots=True)
class _UnembeddedSkillRow:
    """One active skill with a description and no description embedding yet."""

    name: str
    description: str


@dataclass(frozen=True, slots=True)
class _SkillEmbeddingRow:
    """One active skill as the overlap pass reads it (embedding is pgvector text)."""

    name: str
    scope: str | None
    body: str
    description_embedding: str


def _judge_overlap(a: _SkillEmbeddingRow, b: _SkillEmbeddingRow) -> dict | None:
    """{verdict, keep, reason} for one pair, or None when the judge gave no usable answer."""
    try:
        raw = SM.run_judge(
            _OVERLAP_PROMPT.format(
                a=a.name,
                b=b.name,
                a_body=a.body[:OVERLAP_BODY_CHARS],
                b_body=b.body[:OVERLAP_BODY_CHARS],
            )
        )
    except Exception as e:
        print(f"  overlap judge failed for {a.name}+{b.name}: {e}")
        return None
    obj = SM._extract_json(raw or "") or {}
    verdict = str(obj.get("verdict") or "").strip().lower()
    reason = " ".join(str(obj.get("reason") or "").split())[:400]
    if verdict not in ("merge", "distinct") or not reason:
        return None
    keep = obj.get("keep") if obj.get("keep") in (a.name, b.name) else None
    return {"verdict": verdict, "keep": keep, "reason": reason}


def _overlap_memo(conn) -> dict:
    cur = conn.cursor()
    cur.execute("SELECT config->'overlap_judged' FROM skills_lane.skill_scan_cursor WHERE id=1")
    row = cur.fetchone()
    return (row[0] if row else None) or {}


def _retire_stale_merges(conn) -> int:
    """Retire open merge candidates that name a skill which is no longer active: the merge
    was done by hand, or one side was retired."""
    cur = conn.cursor()
    cur.execute(
        """UPDATE skills_lane.skill_gap_candidates c
              SET status='retired', reject_reason='target_gone', updated_at=now()
            WHERE c.kind='consolidate' AND c.status IN ('observe','proposed')
              AND EXISTS (SELECT 1 FROM unnest(c.target_skills) t
                           WHERE NOT EXISTS (SELECT 1 FROM skills_lane.skill_registry r
                                              WHERE r.name = t AND r.status = 'active'))"""
    )
    n = cur.rowcount
    conn.commit()
    return n


def consolidate_pass(conn, seen_ids):
    """Server-side: embed any active-skill descriptions that lack an embedding (Voyage), then
    look for skills that should be one. Pairs in the same scope whose descriptions embed
    alike (OVERLAP_COS) are read side by side by the judge, closest first, and a pair it
    says to merge goes to the review queue as a proposed merge with its reason. A pair is
    judged once per pair of bodies (skill_scan_cursor.config.overlap_judged). Reads the
    skill_registry (published by the client's skills_sync); no disk access, no auto-merge:
    a merge is done by hand and the review accept records it."""
    cur = conn.cursor()

    # (1) backfill description embeddings for active skills missing one.
    missing = (
        conn.cursor(row_factory=class_row(_UnembeddedSkillRow))
        .execute(
            "SELECT name, description FROM skills_lane.skill_registry "
            "WHERE status='active' AND description IS NOT NULL AND description <> '' "
            "AND description_embedding IS NULL"
        )
        .fetchall()
    )
    if missing:
        vecs = L.embed([m.description for m in missing], "document")
        for m, v in zip(missing, vecs, strict=False):
            cur.execute(
                "UPDATE skills_lane.skill_registry SET description_embedding=%s::halfvec, "
                "updated_at=now() WHERE name=%s",
                (L.vec_literal(v), m.name),
            )
        conn.commit()

    stale = _retire_stale_merges(conn)

    # (2) nominate: same-scope pairs whose descriptions embed alike, closest first.
    embedded = (
        conn.cursor(row_factory=class_row(_SkillEmbeddingRow))
        .execute(
            "SELECT name, scope, COALESCE(body, '') AS body, description_embedding "
            "FROM skills_lane.skill_registry "
            "WHERE status='active' AND description_embedding IS NOT NULL"
        )
        .fetchall()
    )
    vecs = {
        r.name: [float(x) for x in str(r.description_embedding).strip("[]").split(",")]
        for r in embedded
    }
    cand = []
    for i in range(len(embedded)):
        for j in range(i + 1, len(embedded)):
            a, b = sorted((embedded[i], embedded[j]), key=lambda r: r.name)
            if (a.scope or "global") != (b.scope or "global") or not a.body or not b.body:
                continue
            c = _cosine(vecs[a.name], vecs[b.name])
            if c >= OVERLAP_COS:
                cand.append((c, a, b))
    cand.sort(key=lambda t: -t[0])

    # (3) judge the pairs not yet judged on these bodies; propose the merges.
    memo, judged, merges = _overlap_memo(conn), 0, 0
    for c, a, b in cand:
        key, bodies = f"{a.name}+{b.name}", D.body_hash(a.body + "\x00" + b.body)
        if (memo.get(key) or {}).get("bodies") == bodies:
            continue
        if judged >= OVERLAP_JUDGE_CAP:
            break
        verdict = _judge_overlap(a, b)
        if verdict is None:
            continue  # no answer: not recorded, so the pair is tried again tomorrow
        judged += 1
        cur.execute(
            "UPDATE skills_lane.skill_scan_cursor SET config = jsonb_set("
            "COALESCE(config,'{}'::jsonb), '{overlap_judged}', "
            "COALESCE(config->'overlap_judged','{}'::jsonb) || %s::jsonb), updated_at=now() "
            "WHERE id=1",
            (json.dumps({key: {"bodies": bodies, "verdict": verdict["verdict"]}}),),
        )
        conn.commit()
        if verdict["verdict"] != "merge":
            continue
        keep = f" Keep {verdict['keep']}." if verdict["keep"] else ""
        res = L.merge_candidate(
            conn,
            "consolidate",
            key,
            [{"session_id": None, "class": "judge", "signal": "overlap", "why": verdict["reason"]}],
            target_skills=[a.name, b.name],
            summary=f"{a.name} and {b.name} do the same job (cos={c:.2f}): "
            f"{verdict['reason']}{keep}",
            do_embed=False,
        )
        if res.get("id") is None:
            continue
        seen_ids.add(res["id"])
        if res["status"] == "observe":
            # the judge read both skills: that is the review-worthy signal (the score gate
            # needs three sightings, and a pair is sighted once)
            L._mark_proposed(conn, cur, res["id"])
            if L.queue_ready(conn):
                cur.execute(
                    "UPDATE skills_lane.skill_gap_candidates SET recommendation = %s::jsonb "
                    "|| jsonb_build_object('at', now()) WHERE id=%s",
                    (
                        json.dumps(
                            {
                                "verdict": "accept",
                                "reason": f"{verdict['reason']}{keep}",
                                "source": "overlap_judge",
                            }
                        ),
                        res["id"],
                    ),
                )
            conn.commit()
            merges += 1
    return {
        "embedded": len(missing),
        "overlap_pairs": len(cand),
        "judged": judged,
        "merges": merges,
        "stale_retired": stale,
    }


# -------------------------------------------------------------------- 2. usage sync
def sync_usage(conn, last_scan_at):
    cur = conn.cursor()
    events = DB.fire_events(last_scan_at)
    for e in events:
        cur.execute(
            """INSERT INTO skills_lane.skill_usage (skill, fired_at, session_id, via, dismissed)
                 VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (skill, session_id, fired_at) DO UPDATE SET dismissed=EXCLUDED.dismissed""",
            (e["skill"], e["fired_at"], e["session_id"], e["via"], e["dismissed"]),
        )
    # rollup into registry
    cur.execute(
        """UPDATE skills_lane.skill_registry r SET
             fire_count = u.cnt, last_fired = u.last, updated_at = now()
           FROM (SELECT skill, count(*) cnt, max(fired_at) last FROM skills_lane.skill_usage GROUP BY skill) u
           WHERE r.name = u.skill"""
    )
    conn.commit()
    return {"fire_events": len(events), "dismissals": sum(1 for e in events if e["dismissed"])}


# --------------------------------------------------------------- 3+4+5 candidate gen
def run_derive(conn, substantive, catalog, seen_ids):
    gaps = []
    for s in substantive:
        gaps += SD.scan_session(s, catalog)
    clusters = SD.cluster_gaps(gaps)
    n_proposed = 0
    night = SM.scan_night()
    dates = {s["session"]: s.get("date") for s in substantive}
    for c in clusters:
        sessions = c.get("sessions") or []
        ev = [
            {
                "session_id": sid,
                "class": "judge",
                "signal": "gap_scan",
                "scan_night": night,
                "date": dates.get(sid),
            }
            for sid in sessions
        ]
        if not ev:
            continue
        res = L.merge_candidate(
            conn,
            "derive",
            c.get("procedure", "unnamed"),
            ev,
            signature=c.get("signature"),
            tools=_tools_from_bash(c.get("bash_evidence", [])),
            summary=c.get("what", ""),
            trigger_phrasings=c.get("trigger_phrasings", []),
        )
        seen_ids.add(res["id"])
        if res["status"] == "proposed":
            n_proposed += 1  # drafted by the draft pass, from the sessions' own commands
    return {"gaps": len(gaps), "clusters": len(clusters), "proposed": n_proposed}


def run_retune(conn, substantive, catalog, seen_ids, descriptions, scopes=None):
    """Under-trigger judge -> retune/widen candidates, gated on a REAL description gap.

    A would_have_helped skill whose current description already covers the request was a
    match the model simply didn't invoke; more trigger words change nothing, so it must not
    become a widen proposal. Only SM.under_trigger_verdict() == "gap" merges evidence. The
    rest is counted, never merged: covered / backstop-covered items are tallied per skill
    (matched-but-not-invoked telemetry), and items with no stated gap (incl. legacy judge
    output without description_covers / missing_phrasing) are dropped as `no_gap_stated`.
    `descriptions` is name -> current description (the catalog the judge saw).

    `scopes` (name -> registry scope): each session is judged only against the skills
    served to it (its view's `scope`, see _session_scopes; global when unset). A project
    skill can't fire in a session of another project whatever its description says, so
    widening it there is noise: #76 asked to widen docx (project:transcribe_ai) on two
    jobs/neuron sessions."""
    stats = {"under_trigger": 0, "covered_not_fired": 0, "backstop_covered": 0, "no_gap_stated": 0}
    covered_by_skill: dict[str, int] = {}
    night = SM.scan_night()
    for s in substantive:
        served, cat = descriptions, catalog
        if scopes is not None:
            served = SM.served_skills(descriptions, scopes, s.get("scope", "global"))
            cat = SM.format_catalog(sorted(served.items()))
        v = SM.judge_session(s, cat)
        if not v:
            continue
        for m in v.get("would_have_helped", []):
            sk = m.get("skill")
            # a skill missing from the catalog has no description to widen
            if not sk or sk in s["fired"] or sk not in served:
                continue
            phrasing = s.get("first_user", "")[:160]
            verdict = SM.under_trigger_verdict(m, descriptions[sk], phrasing)
            if verdict in ("covered", "backstop"):
                stats["covered_not_fired"] += 1
                if verdict == "backstop":  # judge claimed a gap the description already has
                    stats["backstop_covered"] += 1
                covered_by_skill[sk] = covered_by_skill.get(sk, 0) + 1
                continue
            if verdict != "gap":
                stats["no_gap_stated"] += 1
                continue
            missing = str(m["missing_phrasing"]).strip()[:160]
            ev = [
                {
                    "session_id": s["session"],
                    "class": "judge",
                    "signal": "under_trigger",
                    "skill": sk,
                    "phrasing": phrasing,
                    "missing_phrasing": missing,
                    "why": m.get("why", ""),
                    "scan_night": night,
                    "date": s.get("date"),
                }
            ]
            res = L.merge_candidate(
                conn,
                "retune",
                sk,
                ev,
                direction="widen",
                target_skills=[sk],
                summary=f"under-fires; description lacks {missing[:60]!r}: {m.get('why', '')[:120]}",
                do_embed=False,
            )
            seen_ids.add(res["id"])
            stats["under_trigger"] += 1
    if covered_by_skill:
        stats["covered_by_skill"] = dict(sorted(covered_by_skill.items()))
    return stats


def capture_grounded(conn, last_scan_at, seen_ids):
    # dismissals -> retune/narrow (grounded)
    dis = [e for e in DB.fire_events(last_scan_at) if e["dismissed"]]
    for e in dis:
        ev = [
            {
                "session_id": e["session_id"],
                "class": "grounded",
                "signal": "dismissal",
                "skill": e["skill"],
            }
        ]
        res = L.merge_candidate(
            conn,
            "retune",
            e["skill"],
            ev,
            direction="narrow",
            target_skills=[e["skill"]],
            summary=f"{e['skill']} fired then was overridden — consider narrowing its trigger.",
            do_embed=False,
        )
        seen_ids.add(res["id"])
    # explicit "make this a skill" -> derive (grounded). Attach session so identity can resolve.
    reqs = DB.explicit_skill_requests(last_scan_at)
    for r in reqs:
        ev = [
            {
                "session_id": r["session_id"],
                "class": "grounded",
                "signal": "explicit_request",
                "phrasing": r["phrasing"],
            }
        ]
        res = L.merge_candidate(
            conn,
            "derive",
            f"explicit:{r['session_id'][:8]}",
            ev,
            summary=r["phrasing"],
            do_embed=False,
        )
        seen_ids.add(res["id"])
    return {"dismissals": len(dis), "explicit_requests": len(reqs)}


def _tools_from_bash(bash_heads):
    return sorted({h.split()[0] for h in bash_heads if h and h.split()})[:8]


# ------------------------------------------------------------- 7. counts + scopes
def _tally(counts: dict, stage: str, stats: dict) -> dict:
    """Copy a stage's integer stats into the run's flat counts as `<stage>_<key>`, and hand
    the stats back for the log line."""
    for k, v in (stats or {}).items():
        if isinstance(v, int) and not isinstance(v, bool):
            counts[f"{stage}_{k}"] = v
    return stats


def _session_scopes(conn, views) -> None:
    """Stamp each view's `scope`: where its skills were served from, by the accept path's
    own rule (mcp_server.skill_sync_routes._evidence_scope; one project is
    project:<label>, a session that spans projects or can't be placed is global)."""
    from mcp_server.skill_sync_routes import _evidence_scope

    cur = conn.cursor(row_factory=dict_row)
    for v in views:
        v["scope"] = _evidence_scope(cur, [{"session_id": v["session"]}])


@dataclass(frozen=True, slots=True)
class _LedgerCountsRow:
    """How many candidate rows the run created and merged into."""

    new: int
    merged: int


def _ledger_counts(conn, since) -> dict:
    """Candidate rows the run created, merged into, and raised to proposed (schema 062's
    proposed_at; absent before it is applied)."""
    counts = (
        conn.cursor(row_factory=class_row(_LedgerCountsRow))
        .execute(
            "SELECT count(*) FILTER (WHERE created_at >= %s) AS new, "
            "count(*) FILTER (WHERE created_at < %s AND last_seen >= %s) AS merged "
            "FROM skills_lane.skill_gap_candidates",
            (since, since, since),
        )
        .fetchone()
    )
    out = {"candidates_new": counts.new, "candidates_merged": counts.merged}
    if L.queue_ready(conn):
        cur = conn.cursor()
        cur.execute(
            "SELECT count(*) FROM skills_lane.skill_gap_candidates WHERE proposed_at >= %s",
            (since,),
        )
        out["to_proposed"] = cur.fetchone()[0]
    return out


def run_lane(limit: int = 40, backfill: bool = False, no_discord: bool = False) -> dict:
    """Run the whole dream→skills lane once. No argparse, so the dream container's run_once
    can call it directly (the catalog comes from the registry, not disk). Returns the run's
    flat counts (`<stage>_<key>` per stage, plus sessions and the candidate tallies), which
    dream/__main__ records in dream_runs.counts as skills_*."""
    conn = L.connect()
    cur = conn.cursor()
    cur.execute("SELECT now()")
    run_started = cur.fetchone()[0]
    cur_state = L.get_cursor(conn)
    last = None if backfill else cur_state.get("last_scan_at")

    skills = SM.load_skills()
    scopes = SM.load_scopes(conn)
    catalog = "\n".join(f"- {n}: {d}" for n, d in sorted(skills.items()))
    seen: set[int] = set()
    counts: dict = {}

    print(
        f"[dream→skills] last_scan_at={last}  model={os.environ.get('SKILL_MEASURE_MODEL', 'opus')}"
    )
    print("consolidate:", _tally(counts, "consolidate", consolidate_pass(conn, seen)))
    print("usage:", _tally(counts, "usage", sync_usage(conn, last)))

    views = DB.sessions_since(last, max_sessions=limit * 4)
    substantive = [v for v in views if SM.is_substantive(v)][:limit]
    _session_scopes(conn, substantive)
    counts["sessions_touched"], counts["sessions"] = len(views), len(substantive)
    print(f"substantive sessions to judge: {len(substantive)}")

    print("derive:", _tally(counts, "derive", run_derive(conn, substantive, catalog, seen)))
    print(
        "retune:",
        _tally(counts, "retune", run_retune(conn, substantive, catalog, seen, skills, scopes)),
    )
    print("grounded:", _tally(counts, "grounded", capture_grounded(conn, last, seen)))

    # v2 detectors — on by default; SYNAPSE_SKILLS_DETECTORS is the kill switch
    # (comma list to run a subset, empty string to disable all).
    detectors = {
        d.strip()
        for d in os.environ.get(
            "SYNAPSE_SKILLS_DETECTORS", "struggle_arc,post_fire,procedure_miner"
        ).split(",")
        if d.strip()
    }
    if "struggle_arc" in detectors:
        print("struggle_arc:", _tally(counts, "struggle_arc", struggle_arc.run(conn, since=last)))
    if "post_fire" in detectors:
        print("post_fire:", _tally(counts, "post_fire", post_fire.run(conn, since=last)))
    if "procedure_miner" in detectors and procedure_miner.due(conn):
        print("procedure_miner:", _tally(counts, "procedure_miner", procedure_miner.run(conn)))

    print("regate:", _tally(counts, "regate", L.regate_observe(conn)))
    print("drafts:", _tally(counts, "drafts", skill_draft.draft_pending(conn)))
    rejected = review_queue.auto_reject(conn)
    expired = review_queue.expire(conn)
    counts["auto_rejected"], counts["expired"] = rejected["auto_rejected"], expired["expired"]
    print(f"review: auto_rejected={rejected['auto_rejected']} expired={expired['expired']}")
    # The autopilot (autoreview): always reconciles what it applied before; judges and acts on
    # the queue here only when SKILLS_AUTOREVIEW_REVIEW=1 (the reviewer is a logged-in claude
    # CLI; the usual deployment runs it from the host, scripts/skills_autopilot.py).
    auto = autoreview.run(
        conn, run_started, review=os.environ.get("SKILLS_AUTOREVIEW_REVIEW", "") == "1"
    )
    print("autopilot:", _tally(counts, "autoreview", autoreview.flat_counts(auto)))
    print("recommend:", _tally(counts, "recommend", review_queue.recommend(conn)))
    decay = L.decay_stale(conn)
    counts["retired"] = decay["retired"]
    print("decay:", decay)
    changes = {
        "auto_rejected": rejected["items"],
        "expired": expired["items"],
        "autopilot": auto,
    }
    rep = review_queue.report(conn, run_started, changes, no_discord)
    counts["digest_sent"] = rep["sent"]
    print("report:", rep)
    counts.update(_ledger_counts(conn, run_started))

    L.update_cursor(
        conn,
        run_started,
        config={
            "excluded_projects": ["transcribe_ai"],
            "propose_score": L.PROPOSE_SCORE,
            "session_jaccard": L.SESSION_JACCARD,
            "limit": limit,
        },
    )
    conn.close()
    print("done.")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true", help="ignore watermark; scan 30d")
    ap.add_argument("--limit", type=int, default=40, help="max substantive sessions to judge")
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()
    run_lane(limit=args.limit, backfill=args.backfill, no_discord=args.no_discord)


if __name__ == "__main__":
    main()
