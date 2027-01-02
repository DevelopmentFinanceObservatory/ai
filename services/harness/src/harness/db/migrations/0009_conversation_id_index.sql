-- Every Studio request finds its conversation by `conversation_id` alone
-- (`StudioStore.stored_principal`), which the UNIQUE constraint on
-- (principal, conversation_id) cannot serve.
CREATE INDEX conversations_conversation_id ON conversations (conversation_id);
