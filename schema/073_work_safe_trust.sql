-- 073_work_safe_trust.sql
-- Two trust levels: `full` and `work-safe`. Every `restricted` surface becomes `work-safe`.
--
-- Trust names the audience a credential may read. `full` reads everything. `work-safe`
-- reads only items labelled work-safe, within its project scope (`allowed_projects`: a
-- list of projects, or the single entry `*` for every project; an empty list is nothing).
-- A credential is minted per harness install (one coding agent on one machine), so a
-- machine can hold a full credential for one harness and a work-safe one for another.
--
-- This file only renames. WHAT a work-safe credential is served is decided by the server
-- setting SYNAPSE_SERVE_LABELLED: off (the default), exactly what a restricted surface
-- was served before this file; on, the label rule (docs/audience-scoping-spec.md).
--
-- `restricted` stays a legal value for one release. The code reads it as `work-safe`
-- (ingestion/surfaces.normalize_trust and every statement that selects non-full rows),
-- so a new build can run before the file is applied: until its probe sees this CHECK it
-- writes the old spelling
-- (ingestion/surfaces._stored_trust; the probe re-checks every 60 seconds, so a row
-- minted or revoked in the minute after this file runs can still carry it). The later
-- migration that drops the old spelling renames once more before it narrows the CHECK.
--
-- Deploy order: image first, then this file. Not the other way round: a build from
-- before this file serves a renamed row as it did, but its statements that select
-- `trust = 'restricted'` no longer see it (note audience rule 3, the fact and web
-- labellers, scope inheritance at mint), and it logs the value as unknown.
-- schema-check: optional
-- A re-run is a no-op.

ALTER TABLE surfaces DROP CONSTRAINT IF EXISTS surfaces_trust_chk;
ALTER TABLE surfaces ADD CONSTRAINT surfaces_trust_chk
    CHECK (trust IN ('full', 'work-safe', 'restricted'));

-- Every row, revoked ones included: a revoked row's trust is the floor it was reset to,
-- and the floor is now this level. updated_at is left alone: no grant changed.
UPDATE surfaces SET trust = 'work-safe' WHERE trust = 'restricted';
ALTER TABLE surfaces ALTER COLUMN trust SET DEFAULT 'work-safe';
