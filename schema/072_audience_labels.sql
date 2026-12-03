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
-- episodes_audience_pending_idx is how the labeller finds unlabelled episodes without
-- reading the table. It makes the labelling UPDATE a non-HOT update (the column is in the
-- index predicate), so each labelled episode gets new index entries once.
--
-- Deploy order: the image may ship before this file is applied. The poller's labellers
-- probe for the columns (ingestion/surfaces.LABELS_PROBE) and do nothing until they
-- exist, and the label rule is off by default. The marker lets the boot-time schema guard
-- start a build on a database behind only by this file:
-- schema-check: optional
-- Every statement is guarded, so a re-run is a no-op. The column adds are catalog-only.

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

-- NOT VALID, then VALIDATE: the ADD takes its exclusive lock only for the catalog
-- change; the scan runs under SHARE UPDATE EXCLUSIVE, which writers do not wait on.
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
        EXECUTE format('ALTER TABLE %I VALIDATE CONSTRAINT %I', t, t || '_audience_chk');
    END LOOP;
END
$$;

CREATE INDEX IF NOT EXISTS episodes_audience_pending_idx
    ON episodes (id) WHERE audience IS NULL;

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
