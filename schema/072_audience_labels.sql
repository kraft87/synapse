-- 072_audience_labels.sql
-- A sensitivity label on every episode, timeline event and preference.
--
-- Notes (053), web research (063) and KG facts (066) already carry `audience`
-- ('personal' | 'work-safe'). This file gives the three remaining served kinds the same
-- column, so one rule can decide what a work-safe credential reads (schema 073 and
-- SYNAPSE_SERVE_LABELLED): an item is served iff it is labelled work-safe and its project
-- is in the credential's project scope. Nothing reads these columns until that switch is
-- on; this file only makes the labels exist so they can be filled first.
--
--   <table>.audience        'personal' | 'work-safe'. NULL = not labelled yet, which the
--                           label rule never serves.
--   <table>.label_version   the prompt version that produced the label (0 = taken from
--                           the source episode's label, timeline only).
--   <table>.label_model     the model id that produced it. 'error:<model>' and
--                           'oversize:<model>' mark a 'personal' fallback, 'empty' a
--                           work-safe episode with no text, 'episode' a timeline label
--                           copied from its source episode.
--   for episodes, timeline_events, preferences.
--
-- A label describes one text. The triggers clear it when that text is rewritten (the
-- ingest upsert rewrites a turn that grew; a preference merge rewrites its wording), so
-- the labeller sees the new text before anything is served under the old label. A
-- statement that does not set the text column never fires them.
--
-- No index holds a label column, on purpose. An index on (or filtered by) `audience`
-- would make every labelling UPDATE a non-HOT update: a new entry in every index of
-- `episodes`, the BM25 and HNSW ones included, for each of the store's episodes. The
-- labeller finds its work by walking the primary key backwards, and the label rule tests
-- the column on the heap row (the BM25 leg's filter is a heap check too).
--
-- Locks: every statement that takes ACCESS EXCLUSIVE is a catalog-only change, and
-- lock_timeout makes it give up, rather than queue ahead of every reader, when a long
-- transaction holds the table. Re-run the file then. Each VALIDATE is a statement of its
-- own, so the scan runs after the ADD's lock is released, under a lock writers do not
-- wait on.
--
-- Deploy order: the image may ship before this file is applied. The poller's labellers
-- probe for the columns (ingestion/surfaces.LABELS_PROBE) and do nothing until they
-- exist, and the label rule is off by default. The marker lets the boot-time schema guard
-- start a build on a database behind only by this file:
-- schema-check: optional
-- Every statement is guarded, so a re-run is a no-op. The column adds are catalog-only.

SET lock_timeout = '5s';

ALTER TABLE episodes
    ADD COLUMN IF NOT EXISTS audience      TEXT,
    ADD COLUMN IF NOT EXISTS label_version SMALLINT,
    ADD COLUMN IF NOT EXISTS label_model   TEXT;
ALTER TABLE timeline_events
    ADD COLUMN IF NOT EXISTS audience      TEXT,
    ADD COLUMN IF NOT EXISTS label_version SMALLINT,
    ADD COLUMN IF NOT EXISTS label_model   TEXT;
ALTER TABLE preferences
    ADD COLUMN IF NOT EXISTS audience      TEXT,
    ADD COLUMN IF NOT EXISTS label_version SMALLINT,
    ADD COLUMN IF NOT EXISTS label_model   TEXT;

-- NOT VALID here (one short transaction), VALIDATE below (one statement per table).
DO $$
DECLARE
    t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY['episodes', 'timeline_events', 'preferences'] LOOP
        BEGIN
            EXECUTE format(
                'ALTER TABLE %I ADD CONSTRAINT %I CHECK (audience IN (''personal'', ''work-safe'')) NOT VALID',
                t, t || '_audience_chk');
        EXCEPTION
            WHEN duplicate_object THEN NULL;
        END;
    END LOOP;
END
$$;
ALTER TABLE episodes        VALIDATE CONSTRAINT episodes_audience_chk;
ALTER TABLE timeline_events VALIDATE CONSTRAINT timeline_events_audience_chk;
ALTER TABLE preferences     VALIDATE CONSTRAINT preferences_audience_chk;

-- A rewritten text is an unlabelled text.
CREATE OR REPLACE FUNCTION episodes_audience_reset_trg()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.content IS DISTINCT FROM OLD.content THEN
        NEW.audience := NULL; NEW.label_version := NULL; NEW.label_model := NULL;
    END IF;
    RETURN NEW;
END
$$;
DROP TRIGGER IF EXISTS episodes_audience_reset ON episodes;
CREATE TRIGGER episodes_audience_reset
    BEFORE UPDATE OF content ON episodes
    FOR EACH ROW EXECUTE FUNCTION episodes_audience_reset_trg();

CREATE OR REPLACE FUNCTION timeline_events_audience_reset_trg()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.fact IS DISTINCT FROM OLD.fact THEN
        NEW.audience := NULL; NEW.label_version := NULL; NEW.label_model := NULL;
    END IF;
    RETURN NEW;
END
$$;
DROP TRIGGER IF EXISTS timeline_events_audience_reset ON timeline_events;
CREATE TRIGGER timeline_events_audience_reset
    BEFORE UPDATE OF fact ON timeline_events
    FOR EACH ROW EXECUTE FUNCTION timeline_events_audience_reset_trg();

CREATE OR REPLACE FUNCTION preferences_audience_reset_trg()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.pref IS DISTINCT FROM OLD.pref THEN
        NEW.audience := NULL; NEW.label_version := NULL; NEW.label_model := NULL;
    END IF;
    RETURN NEW;
END
$$;
DROP TRIGGER IF EXISTS preferences_audience_reset ON preferences;
CREATE TRIGGER preferences_audience_reset
    BEFORE UPDATE OF pref ON preferences
    FOR EACH ROW EXECUTE FUNCTION preferences_audience_reset_trg();

RESET lock_timeout;
