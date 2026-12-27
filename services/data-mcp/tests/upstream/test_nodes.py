"""Tests for the node lookup client: fixture round-trips, batching, dedup, errors, and the
planner line."""

from __future__ import annotations

import ast
import inspect

from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream.graph_wire import (
    Constraint,
    Measure,
    NodeRef,
    StatVarNode,
)
from data_mcp.upstream.nodes import (
    definition_line,
    variable_text,
)
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.node_fixtures import (
    node_fixture,
)


def _ref(ref: str, label: str | None = None) -> NodeRef:
    return NodeRef(ref=ref, label=label)


def test_variable_text_is_the_description_where_present() -> None:
    node = node_fixture("node_stat_var")
    assert isinstance(node, StatVarNode)

    assert variable_text(node) == "Gross domestic product at current prices."


def test_variable_text_composes_the_definition_without_a_description() -> None:
    node = node_fixture("node_stat_var", description=None)
    assert isinstance(node, StatVarNode)

    assert variable_text(node) == "Measures gross domestic product of Economic activity."


def test_definition_line_names_measure_and_constraints_by_label_else_ref() -> None:
    node = node_fixture("node_stat_var")
    assert isinstance(node, StatVarNode)
    definition = node.stat_var.definition.model_copy(
        update={
            "measured_property": _ref("amount", "amount"),
            "population_type": _ref("FinancialTransaction"),
            "measure": Measure(label="gross disbursements"),
            "constraints": [
                Constraint(property=_ref("sector", "sector"), value=_ref("CRS_121", "Health")),
                Constraint(property=_ref("financingRecipient"), value=_ref("country/KEN")),
            ],
        }
    )

    assert definition_line(definition) == (
        "Measures amount of FinancialTransaction as gross disbursements; "
        "sector Health; financingRecipient country/KEN."
    )


def test_definition_line_is_none_when_the_definition_names_no_part() -> None:
    node = node_fixture("node_stat_var")
    assert isinstance(node, StatVarNode)
    definition = node.stat_var.definition.model_copy(
        update={"measured_property": None, "population_type": None, "constraints": None}
    )

    assert definition_line(definition) is None


# 10. The module imports nothing from `data_mcp.refusals.refusal`.


def test_module_imports_nothing_from_tool_errors() -> None:
    source = inspect.getsource(node_lookup)
    tree = ast.parse(source)
    imported_modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "data_mcp.refusals.refusal" not in imported_modules
