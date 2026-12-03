-- 074_note_content_label.sql
-- A content verdict on every note, and whether its stored audience was stated or derived.
--
-- `notes.audience` (053) has been filled three ways: stated on remember(), derived from
-- the writing device (rule 2), derived from the note's project (rule 3, and the 053
-- backfill). Only the first is a decision about the text. Under the label rule
-- (SYNAPSE_SERVE_LABELLED) a work-safe credential must be served a note only when its
-- TEXT is work-safe, so the text gets a verdict of its own, beside the stored audience:
--
--   notes.content_audience   'personal' | 'work-safe', from the classifier, over hook and
--                            body. NULL = not classified yet, which the label rule never
--                            serves.
--   notes.label_version      the prompt version that produced it.
--   notes.label_model        the model id ('error:<model>' / 'oversize:<model>' mark a
--                            'personal' fallback).
--   notes.audience_source    'explicit' when the stored audience was passed to remember(),
--                            'derived' when a rule produced it. NULL on every row written
--                            before this file: nothing recorded which it was, so those
--                            are treated as derived.
--
-- The label a note is served under with the rule on is
--   CASE WHEN audience_source = 'explicit' THEN audience ELSE content_audience END
-- (ingestion/surfaces.NOTE_LABEL_SQL): a stated audience wins over the classifier in
-- both directions, anything else follows the text. `notes.audience` itself is not
-- rewritten, so with the rule off every caller is served what it was served before.
--
-- A rewritten hook or body is an unclassified text: the trigger clears the verdict.
-- notes_history (070) gains audience_source, so an old version shows whether its audience
-- was stated; the verdict is not kept there (it is a function of the text the row holds),
-- and writing a verdict adds no history row.
--
-- Deploy order: the image may ship first. The writers and the labeller probe for the
-- columns (ingestion/surfaces.NOTE_LABEL_PROBE) and the rule is off by default:
-- schema-check: optional
-- Every statement is guarded, so a re-run is a no-op. The column adds are catalog-only.
-- lock_timeout and the separate VALIDATE statements are as in 072.

SET lock_timeout = '5s';

ALTER TABLE notes
    ADD COLUMN IF NOT EXISTS content_audience TEXT,
    ADD COLUMN IF NOT EXISTS label_version    SMALLINT,
    ADD COLUMN IF NOT EXISTS label_model      TEXT,
    ADD COLUMN IF NOT EXISTS audience_source  TEXT;

DO $$
BEGIN
    BEGIN
        ALTER TABLE notes ADD CONSTRAINT notes_content_audience_chk
            CHECK (content_audience IN ('personal', 'work-safe')) NOT VALID;
    EXCEPTION
        WHEN duplicate_object THEN NULL;
    END;
    BEGIN
        ALTER TABLE notes ADD CONSTRAINT notes_audience_source_chk
            CHECK (audience_source IN ('explicit', 'derived')) NOT VALID;
    EXCEPTION
        WHEN duplicate_object THEN NULL;
    END;
END
$$;
ALTER TABLE notes VALIDATE CONSTRAINT notes_content_audience_chk;
ALTER TABLE notes VALIDATE CONSTRAINT notes_audience_source_chk;

CREATE OR REPLACE FUNCTION notes_content_label_reset_trg()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.hook IS DISTINCT FROM OLD.hook OR NEW.body IS DISTINCT FROM OLD.body THEN
        NEW.content_audience := NULL; NEW.label_version := NULL; NEW.label_model := NULL;
    END IF;
    RETURN NEW;
END
$$;
DROP TRIGGER IF EXISTS notes_content_label_reset ON notes;
CREATE TRIGGER notes_content_label_reset
    BEFORE UPDATE OF hook, body ON notes
    FOR EACH ROW EXECUTE FUNCTION notes_content_label_reset_trg();

-- notes_history (070): record whether the old version's audience was stated.
ALTER TABLE notes_history ADD COLUMN IF NOT EXISTS audience_source TEXT;

CREATE OR REPLACE FUNCTION notes_history_record() RETURNS trigger AS $$
BEGIN
    INSERT INTO notes_history (note_id, owner_id, project, type, hook, body, audience,
                               audience_source, superseded_by, source_ref, note_created_at,
                               note_updated_at, op)
        VALUES (OLD.id, OLD.owner_id, OLD.project, OLD.type, OLD.hook, OLD.body, OLD.audience,
                OLD.audience_source, OLD.superseded_by, OLD.source_ref, OLD.created_at,
                OLD.updated_at,
                CASE WHEN TG_OP = 'DELETE' THEN 'deleted' ELSE 'updated' END);
    RETURN OLD;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS notes_history_update_trg ON notes;
CREATE TRIGGER notes_history_update_trg
    AFTER UPDATE ON notes
    FOR EACH ROW WHEN (
        OLD.hook IS DISTINCT FROM NEW.hook OR OLD.body IS DISTINCT FROM NEW.body
        OR OLD.type IS DISTINCT FROM NEW.type OR OLD.project IS DISTINCT FROM NEW.project
        OR OLD.audience IS DISTINCT FROM NEW.audience
        OR OLD.audience_source IS DISTINCT FROM NEW.audience_source
        OR OLD.superseded_by IS DISTINCT FROM NEW.superseded_by
    )
    EXECUTE FUNCTION notes_history_record();

RESET lock_timeout;
