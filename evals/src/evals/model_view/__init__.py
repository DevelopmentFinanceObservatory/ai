"""What a public MCP client's model reads from `/mcp/`, call by call.

`capture` drives fixed journeys (`journeys/*.json`) through the public tools as a
Claude.ai, Claude Code or unknown client would connect, records every result as sent,
and writes a transcript per journey with each call as each host's model reads it.
`diff` compares two captures on their normalised model views.

    uv run --package evals python -m evals.model_view capture --url http://localhost:8080 \
        --journeys all --out <dir> --profile all
    uv run --package evals python -m evals.model_view diff <before-dir> <after-dir>
"""
