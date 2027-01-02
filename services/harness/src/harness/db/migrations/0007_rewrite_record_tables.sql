-- The record a stored-row rewrite keeps of each conversation it writes
-- (`harness.db.plan_rewrite.record`): the whole-row before-image of every row
-- it changes (`plan_rewrite_backup`), the conversations it wrote and under which
-- targets (`plan_rewrite_conversations`), and each plan revision it moved
-- (`plan_rewrite_maps`). `harness.db.plan_rewrite` and
-- `harness.db.price_key_rewrite` write them, and so does the conversion
-- `harness.turn.conversation.store.store.StudioStore.load` runs on a conversation
-- stored before Studio read `/v2` datasets, which takes no DDL on the request path.
-- `plan_rewrite --drop-backup` drops them, and either job creates them again
-- before it writes.
CREATE TABLE IF NOT EXISTS plan_rewrite_backup (
    rewrite_id text NOT NULL,
    conversation bigint NOT NULL,
    table_name text NOT NULL,
    row json NOT NULL,
    taken_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS plan_rewrite_conversations (
    rewrite_id text NOT NULL,
    conversation bigint NOT NULL,
    targets text NOT NULL,
    PRIMARY KEY (rewrite_id, conversation)
);
CREATE TABLE IF NOT EXISTS plan_rewrite_maps (
    rewrite_id text NOT NULL,
    conversation bigint NOT NULL,
    old_revision text NOT NULL,
    new_revision text NOT NULL,
    PRIMARY KEY (rewrite_id, conversation, old_revision)
);
