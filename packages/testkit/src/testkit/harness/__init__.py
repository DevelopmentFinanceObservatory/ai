"""Test doubles and suite guards for the tests that drive the harness.

These modules import `harness`, `data_mcp`, `analysis_mcp` and `presentation_mcp`, which `testkit`
does not declare, so they load only where those packages are installed.
"""
