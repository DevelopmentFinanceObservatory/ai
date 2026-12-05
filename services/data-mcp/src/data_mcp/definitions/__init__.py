"""The definition store: persists the canonical definition behind a spec_id
for the window between `search` (which mints ids without registering them)
and the first `get_data` (after which the platform registry holds the
definition permanently).
"""
