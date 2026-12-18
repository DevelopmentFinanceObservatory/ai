-- `conversations.last_write_xid`: the transaction that last wrote a row
-- `harness.db.conversion_restore` puts back. That is `conversations.turn_state`
-- and any row of `conversation_turns`, `conversation_components`, `turn_cursors`
-- and `conversation_card_lineage`, whoever writes it: the Studio and turn
-- stores, the rewrite jobs, the restore itself, or SQL run by hand. A lease,
-- stop, renew, composition or version update of `conversations` leaves it.
--
-- The triggers set the column alone and never `version`: `write_delta` returns
-- the version its compare-and-swap reuses before it writes the item rows. A
-- statement on a child table sets it once per conversation it touched, and
-- not again in the same transaction. The UPDATE takes the conversation's row
-- lock. Every writer locks that row first, `FOR UPDATE` or, in the turn
-- store's fence, `FOR NO KEY UPDATE`, so the trigger waits on no other lock.
--
-- `plan_rewrite_conversations.written_xid` is the transaction that wrote the
-- record, by its default. A conversion's record names it, and a restore finds
-- the conversation written since its conversion when `last_write_xid` differs.
-- A record from before this migration holds none. `plan_rewrite --drop-backup`
-- may have dropped the table; `harness.db.plan_rewrite.ensure_tables` adds the
-- column when a job creates it again.
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS last_write_xid xid8;

ALTER TABLE IF EXISTS plan_rewrite_conversations ADD COLUMN IF NOT EXISTS written_xid xid8;
ALTER TABLE IF EXISTS plan_rewrite_conversations
    ALTER COLUMN written_xid SET DEFAULT pg_current_xact_id();

CREATE OR REPLACE FUNCTION conversation_rows_written() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        UPDATE conversations SET last_write_xid = pg_current_xact_id()
        WHERE id IN (SELECT conversation FROM written_new)
            AND last_write_xid IS DISTINCT FROM pg_current_xact_id();
    ELSIF TG_OP = 'UPDATE' THEN
        UPDATE conversations SET last_write_xid = pg_current_xact_id()
        WHERE id IN (
                SELECT conversation FROM written_new
                UNION SELECT conversation FROM written_old
            )
            AND last_write_xid IS DISTINCT FROM pg_current_xact_id();
    ELSE
        UPDATE conversations SET last_write_xid = pg_current_xact_id()
        WHERE id IN (SELECT conversation FROM written_old)
            AND last_write_xid IS DISTINCT FROM pg_current_xact_id();
    END IF;
    RETURN NULL;
END
$$;

CREATE OR REPLACE FUNCTION conversation_state_written() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    NEW.last_write_xid := pg_current_xact_id();
    RETURN NEW;
END
$$;

CREATE TRIGGER turn_state_written
    BEFORE UPDATE OF turn_state ON conversations
    FOR EACH ROW WHEN (OLD.turn_state IS DISTINCT FROM NEW.turn_state)
    EXECUTE FUNCTION conversation_state_written();

CREATE TRIGGER conversation_turns_inserted AFTER INSERT ON conversation_turns
    REFERENCING NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_turns_updated AFTER UPDATE ON conversation_turns
    REFERENCING OLD TABLE AS written_old NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_turns_deleted AFTER DELETE ON conversation_turns
    REFERENCING OLD TABLE AS written_old
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();

CREATE TRIGGER conversation_components_inserted AFTER INSERT ON conversation_components
    REFERENCING NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_components_updated AFTER UPDATE ON conversation_components
    REFERENCING OLD TABLE AS written_old NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_components_deleted AFTER DELETE ON conversation_components
    REFERENCING OLD TABLE AS written_old
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();

CREATE TRIGGER turn_cursors_inserted AFTER INSERT ON turn_cursors
    REFERENCING NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER turn_cursors_updated AFTER UPDATE ON turn_cursors
    REFERENCING OLD TABLE AS written_old NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER turn_cursors_deleted AFTER DELETE ON turn_cursors
    REFERENCING OLD TABLE AS written_old
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();

CREATE TRIGGER conversation_card_lineage_inserted AFTER INSERT ON conversation_card_lineage
    REFERENCING NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_card_lineage_updated AFTER UPDATE ON conversation_card_lineage
    REFERENCING OLD TABLE AS written_old NEW TABLE AS written_new
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
CREATE TRIGGER conversation_card_lineage_deleted AFTER DELETE ON conversation_card_lineage
    REFERENCING OLD TABLE AS written_old
    FOR EACH STATEMENT EXECUTE FUNCTION conversation_rows_written();
