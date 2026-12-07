"""MCP servers with emit_documents: a result shaped as {"documents": [...]} becomes
citable SearchDocs, so the agent adds the documents to its citations and sources
and the renderer shows them as documents. Other results keep the raw JSON path."""

import json
from typing import Any
from unittest.mock import patch

from mcp.types import CallToolResult, TextContent

from onyx.agents.tools import ToolInvocation
from onyx.chat.tool_results import tool_result_sources
from onyx.context.search.models import SearchDocsResponse
from onyx.db.enums import IntegrationAuthMethod
from onyx.integrations.call_credentials import CallCredentials
from onyx.llm.cancellation import CancellationSignal
from onyx.llm.models import ToolResult
from onyx.tools.interface import CITATIONS_PER_TOOL_CALL
from onyx.tools.models import CustomToolCallSummary, ToolContext
from onyx.tools.tool_implementations.mcp.mcp_tool import (
    MCP_DOC_ID_PREFIX,
    MCPTool,
    citable_documents_result,
)

MODULE = "onyx.tools.tool_implementations.mcp.mcp_tool"

_CREDENTIALS = CallCredentials(
    integration_id=1,
    auth_method=IntegrationAuthMethod.API_KEY,
    connection_id=7,
    connection_user_id=None,
    headers={"Authorization": "Bearer valid"},
)

_ENVELOPE: dict[str, Any] = {
    "documents": [
        {
            "id": "doc-1",
            "title": "Drilling report",
            "content": "Well A reached target depth.",
            "url": "https://example.com/doc-1",
            "updated_at": "2026-07-01T10:00:00Z",
            "metadata": {"well": "A", "tags": ["drilling", "report"]},
        },
        {"id": "doc-2", "title": "Mud log", "content": "Losses at 1200 m."},
    ]
}


def _tool(emit_documents: bool) -> MCPTool:
    return MCPTool(
        integration_id=1,
        integration_name="Docs",
        integration_description=None,
        server_url="https://mcp.example",
        transport=None,
        tool_name="search",
        tool_description="Search documents",
        tool_definition={"type": "object", "properties": {}},
        acting_user_id=None,
        credentials=_CREDENTIALS,
        emit_documents=emit_documents,
    )


def _run(tool: MCPTool, text: str, context: ToolContext | None = None) -> ToolResult:
    with patch(
        f"{MODULE}.call_mcp_tool",
        return_value=CallToolResult(content=[TextContent(type="text", text=text)]),
    ):
        response = tool.run(
            ToolInvocation(
                call_id="call",
                arguments={"question": "target depth"},
                cancellation=CancellationSignal(),
                update=lambda _: None,
            ),
            context or ToolContext(),
        )
    assert isinstance(response, ToolResult)
    return response


def _citable(
    value: Any, context: ToolContext | None = None, call_index: int = 0
) -> ToolResult | None:
    return citable_documents_result(
        value,
        arguments={"question": "target depth", "limit": 5},
        context=context or ToolContext(),
        call_index=call_index,
    )


def test_valid_envelope_builds_search_docs_response() -> None:
    result = _citable(json.dumps(_ENVELOPE), ToolContext(next_citation_num=4))

    assert result is not None
    details = result.details
    assert isinstance(details, SearchDocsResponse)
    assert details.citation_mapping == {
        4: f"{MCP_DOC_ID_PREFIX}doc-1",
        5: f"{MCP_DOC_ID_PREFIX}doc-2",
    }
    assert details.queries == ["target depth"]
    first = details.search_docs[0]
    assert first.semantic_identifier == "Drilling report"
    assert first.link == "https://example.com/doc-1"
    assert first.metadata == {"well": "A", "tags": ["drilling", "report"]}
    assert first.updated_at is not None
    assert "[4] Drilling report (id: doc-1)" in result.content
    # The agent reads its citations from the details.
    sources = tool_result_sources(details)
    assert sources is not None
    assert set(sources.citations) == {4, 5}


def test_dict_input_is_accepted() -> None:
    assert _citable(_ENVELOPE) is not None


def test_already_cited_document_keeps_its_number() -> None:
    context = ToolContext(
        next_citation_num=10, citation_mapping={3: f"{MCP_DOC_ID_PREFIX}doc-2"}
    )
    result = _citable(_ENVELOPE, context)

    assert result is not None
    assert isinstance(result.details, SearchDocsResponse)
    assert result.details.citation_mapping == {
        10: f"{MCP_DOC_ID_PREFIX}doc-1",
        3: f"{MCP_DOC_ID_PREFIX}doc-2",
    }


def test_parallel_calls_draw_from_separate_blocks() -> None:
    result = _citable(_ENVELOPE, ToolContext(next_citation_num=1), call_index=2)

    assert result is not None
    assert isinstance(result.details, SearchDocsResponse)
    assert min(result.details.citation_mapping) == 1 + 2 * CITATIONS_PER_TOOL_CALL


def test_not_document_shaped_returns_none() -> None:
    assert _citable("not json") is None
    assert _citable(json.dumps({"results": []})) is None
    assert _citable(json.dumps({"documents": []})) is None
    assert _citable(json.dumps(["a", "b"])) is None
    assert _citable(42) is None


def test_entries_missing_required_fields_are_skipped() -> None:
    envelope = {
        "documents": [
            {"title": "No id", "content": "x"},
            {"id": "no-title", "content": "x"},
            {"id": "no-content", "title": "No content"},
            "not a dict",
            {"id": "ok", "title": "Kept", "content": ""},
        ]
    }
    result = _citable(envelope)

    assert result is not None
    assert isinstance(result.details, SearchDocsResponse)
    assert [doc.document_id for doc in result.details.search_docs] == [
        f"{MCP_DOC_ID_PREFIX}ok"
    ]
    assert _citable({"documents": [{"title": "No id", "content": "x"}]}) is None


def test_run_returns_documents_when_opted_in() -> None:
    response = _run(_tool(emit_documents=True), json.dumps(_ENVELOPE))

    assert not response.is_error
    assert isinstance(response.details, SearchDocsResponse)
    assert len(response.details.search_docs) == 2


def test_run_keeps_json_when_not_opted_in() -> None:
    response = _run(_tool(emit_documents=False), json.dumps(_ENVELOPE))

    assert isinstance(response.details, CustomToolCallSummary)


def test_run_falls_back_when_result_not_document_shaped() -> None:
    response = _run(_tool(emit_documents=True), json.dumps({"answer": 42}))

    assert isinstance(response.details, CustomToolCallSummary)
    assert json.loads(response.content) == {"tool_result": {"answer": 42}}
