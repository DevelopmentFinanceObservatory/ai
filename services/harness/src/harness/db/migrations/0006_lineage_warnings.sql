-- The warnings the step that produced a frame raised for its whole answer
-- (`executor.outcomes.StepRecord.warnings`, such as `reporters_summed`),
-- stored beside each lineage row so a card drawn after a restore states them
-- when the frame's derived manifest does not read back
-- (`harness.provenance.ProvenanceStore.warnings`). Each entry is a
-- `{code, severity, message}` object. A row written before this column
-- existed reads as no warnings.
--
-- Adding a column with a constant default rewrites no rows. It takes ACCESS
-- EXCLUSIVE on each table for the catalogue change only.
ALTER TABLE conversation_card_lineage ADD COLUMN warnings json NOT NULL DEFAULT '[]';
ALTER TABLE turn_frame_lineage ADD COLUMN warnings json NOT NULL DEFAULT '[]';
