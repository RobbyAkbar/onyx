import json
import time
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import JsonValue

from onyx.agents.tools import PendingToolInput, ToolInvocation
from onyx.configs.constants import DocumentSource
from onyx.context.search.models import SearchDoc, SearchDocsResponse
from onyx.db.enums import MCPTransport
from onyx.integrations.call_credentials import (
    credentials_near_expiry,
    mark_credential_rejected,
    mcp_oauth_provider,
    resolve_fresh_call_credentials,
)
from onyx.integrations.connection_models import ConnectionState
from onyx.integrations.connections import ConnectionProblem
from onyx.integrations.models import CallCredentials
from onyx.llm.cancellation import AgentCancelled
from onyx.llm.models import ToolDefinition, ToolResult
from onyx.server.features.mcp.client import (
    call_mcp_tool,
    has_auth_rejection_response,
    has_unauthorized_response,
    http_status,
    is_unreachable_error,
    process_mcp_result,
)
from onyx.server.features.mcp.models import (
    DENYLISTED_MCP_HEADERS,
    MCPServerConnection,
    merge_mcp_headers,
)
from onyx.server.features.mcp.oauth import MCPReauthenticationRequired
from onyx.server.metrics.mcp_client import record_mcp_client_tool_outcome
from onyx.server.metrics.mcp_common import MCPToolCallStatus
from onyx.tools.interface import CITATIONS_PER_TOOL_CALL, Tool
from onyx.tools.models import (
    CUSTOM_TOOL_ERROR_RESPONSE_TYPE,
    CodeModeExposure,
    CodeModeFunctionName,
    CodeModeResultKind,
    CodeModeResultSpec,
    CustomToolCallSummary,
    IntegrationActionRef,
    ToolApprovalScope,
    ToolContext,
)
from onyx.tools.ordering import ToolRank
from onyx.tools.tool_implementations.api_app.connect_tool import (
    ask_to_connect_or,
    card_can_connect,
)
from onyx.tools.tool_implementations.http_request import failed_tool_result
from onyx.tools.tool_name import normalize_external_tool_name, sanitize_tool_name
from onyx.utils.fleet_query_telemetry import CURRENT_QUERY_OBSERVATION
from onyx.utils.logger import setup_logger

logger = setup_logger()

_AUTH_ERROR_INDICATORS = (
    "401",
    "unauthorized",
    "authentication",
    "forbidden",
    "access denied",
    "invalid token",
    "invalid api key",
    "invalid credentials",
    "please reconnect to the server",
)

# Prefix used for document ids of citable documents surfaced from MCP tool results.
MCP_DOC_ID_PREFIX = "MICROO_MCP_DOC_"
# Max characters kept for the source-card preview (blurb) of an MCP document.
MCP_DOC_BLURB_MAX_CHARS = 400

# TODO: for now we're fitting MCP tool responses into the CustomToolCallSummary class
# In the future we may want custom handling for MCP tool responses
# class MCPToolCallSummary(BaseModel):
#     tool_name: str
#     server_url: str
#     tool_result: Any
#     server_name: str


def _reject_non_finite_number(constant: str) -> float:
    raise ValueError(f"Non-finite JSON number: {constant}")


def _tool_result_value(text: str) -> JsonValue:
    """The server's text, parsed when it is a JSON object or array, so the
    result is JSON-encoded once rather than as an escaped string inside JSON.
    Any other text, including a JSON scalar, stays a string."""
    try:
        parsed = json.loads(text, parse_constant=_reject_non_finite_number)
    except (ValueError, RecursionError):
        return text
    return parsed if isinstance(parsed, dict | list) else text


def _coerce_metadata(value: Any) -> dict[str, str | list[str]]:
    """Coerce arbitrary MCP metadata into the str/list[str] shape SearchDoc expects."""
    if not isinstance(value, dict):
        return {}
    result: dict[str, str | list[str]] = {}
    for k, v in value.items():
        if isinstance(v, list):
            result[str(k)] = [str(item) for item in v]
        else:
            result[str(k)] = str(v)
    return result


def _parse_updated_at(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp; return None if absent or malformed."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def citable_documents_result(
    tool_result: Any,
    *,
    arguments: dict[str, Any],
    context: ToolContext,
    call_index: int,
) -> ToolResult | None:
    """Surface a document-shaped MCP result as citable SearchDocs.

    Expects the tool result to be (or contain) JSON of the form
    ``{"documents": [{"id", "title", "content", "url"?, "updated_at"?,
    "metadata"?}, ...]}``. Returns None when the result is not
    document-shaped so the caller falls back to the raw JSON result.

    A document already cited in the conversation keeps its number, so a
    repeated search does not leave the model citing a dangling [N]. New
    documents draw from this call's reserved block of numbers, so parallel
    calls in one step cannot collide. The ``SearchDocsResponse`` details make
    the agent add the documents to its citations and sources
    (``tool_result_sources``), and the renderer shows them as documents, live
    and on reload.
    """
    if isinstance(tool_result, str):
        try:
            parsed = json.loads(tool_result)
        except (json.JSONDecodeError, ValueError):
            return None
    elif isinstance(tool_result, dict):
        parsed = tool_result
    else:
        return None

    if not isinstance(parsed, dict):
        return None
    raw_documents = parsed.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        return None

    seen: dict[str, int] = {
        document_id: number for number, document_id in context.citation_mapping.items()
    }
    next_number = context.next_citation_num + CITATIONS_PER_TOOL_CALL * call_index
    search_docs: list[SearchDoc] = []
    citation_mapping: dict[int, str] = {}
    sections: list[str] = []

    for raw in raw_documents:
        if not isinstance(raw, dict):
            continue
        doc_id = raw.get("id")
        title = raw.get("title")
        content = raw.get("content")
        # Required fields; skip malformed entries rather than failing the tool.
        if not doc_id or not title or content is None:
            continue

        document_id = f"{MCP_DOC_ID_PREFIX}{doc_id}"
        if document_id in {doc.document_id for doc in search_docs}:
            continue
        content_str = str(content)
        number = seen.get(document_id)
        if number is None:
            number = next_number
            next_number += 1
            seen[document_id] = number

        search_docs.append(
            SearchDoc(
                document_id=document_id,
                chunk_ind=0,
                semantic_identifier=str(title),
                link=raw.get("url") or None,
                blurb=content_str[:MCP_DOC_BLURB_MAX_CHARS],
                source_type=DocumentSource.NOT_APPLICABLE,
                boost=0,
                hidden=False,
                metadata=_coerce_metadata(raw.get("metadata")),
                score=None,
                match_highlights=[],
                updated_at=_parse_updated_at(raw.get("updated_at")),
                is_internet=False,
            )
        )
        citation_mapping[number] = document_id
        # Surface the raw `id` so the model can reference this document in
        # follow-up tool calls (e.g. fetching its summary / full content).
        sections.append(f"[{number}] {title} (id: {doc_id})\n{content_str}")

    if not search_docs:
        return None

    # The tool's string arguments (e.g. `question`) show as query chips.
    queries = [
        value.strip()
        for value in arguments.values()
        if isinstance(value, str) and value.strip()
    ]
    return ToolResult(
        content="\n\n".join(sections),
        details=SearchDocsResponse(
            queries=queries,
            search_docs=search_docs,
            citation_mapping=citation_mapping,
            displayed_docs=search_docs,
        ),
    )


def _normalize_parameters_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    # Azure OpenAI rejects object schemas that omit `properties` with
    # "object schema missing properties". MCP servers (e.g. AWS Knowledge MCP's
    # aws___list_regions) may legally return `{"type": "object"}` with no
    # properties for zero-arg tools, so seed `properties: {}` ourselves.
    if not schema:
        return {"type": "object", "properties": {}}
    if schema.get("type", "object") == "object" and "properties" not in schema:
        return {**schema, "type": "object", "properties": {}}
    return schema


class MCPTool(Tool):
    """One tool of an MCP server integration. A call sends the credential
    that construction resolved, and resolves it again when its token is near
    expiry or ``oauth_server`` is set. ``oauth_server`` lets the MCP SDK
    refresh an OAuth2 token during the call."""

    counts_as_action_call = True

    rank = ToolRank.INTEGRATION

    def __init__(
        self,
        *,
        integration_id: int,
        integration_name: str,
        integration_description: str | None,
        server_url: str,
        transport: MCPTransport | None,
        tool_name: str,
        tool_description: str,
        tool_definition: dict[str, Any],
        acting_user_id: UUID | None,
        credentials: CallCredentials,
        oauth_server: MCPServerConnection | None = None,
        output_schema: dict[str, JsonValue] | None = None,
        additional_headers: dict[str, str] | None = None,
        approval: ToolApprovalScope | None = None,
        emit_documents: bool = False,
    ) -> None:
        self.approval = approval
        # The server opted in: document-shaped results become citable SearchDocs.
        self.emit_documents = emit_documents
        self.integration_action = IntegrationActionRef(
            integration_id=integration_id, action=tool_name
        )
        self._integration_id = integration_id
        self._integration_name = integration_name
        self._integration_description = integration_description
        self._server_url = server_url
        self._transport = transport
        self._acting_user_id = acting_user_id
        self._credentials = credentials
        self._oauth_server = oauth_server
        self._additional_headers = additional_headers or {}
        self._awaits_reconnect = False

        self._mcp_tool_name = tool_name
        self._name = normalize_external_tool_name(
            self.code_mode_function_name.qualified
        )
        self._tool_definition = tool_definition
        self._output_schema = output_schema
        self._description = tool_description
        self._display_name = tool_definition.get("displayName", tool_name)

    @property
    def id(self) -> int | None:
        return None

    @property
    def code_mode_exposure(self) -> CodeModeExposure:
        return CodeModeExposure.DEFERRED

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def display_name(self) -> str:
        return self._display_name

    @property
    def code_mode_function_name(self) -> CodeModeFunctionName:
        return CodeModeFunctionName(
            name=self._mcp_tool_name,
            namespace=f"mcp__{self._integration_id}__{sanitize_tool_name(self._integration_name)}",
            namespace_description=self._integration_description,
        )

    @property
    def code_mode_result(self) -> CodeModeResultSpec:
        return CodeModeResultSpec(
            kind=CodeModeResultKind.MCP,
            output_schema=self._output_schema,
            returns=None
            if self._output_schema is not None
            else "The server's result. Structured content and JSON objects or "
            "arrays arrive parsed; other output arrives as a string. Print a small "
            "sample first if the shape is unknown.",
        )

    def tool_definition(self) -> ToolDefinition:
        """Return the tool definition from the MCP server"""
        return ToolDefinition(
            name=self._name,
            description=self._description,
            parameters=_normalize_parameters_schema(self._tool_definition),
        )

    def _error_result(self, message: JsonValue) -> ToolResult:
        error_result = {"error": message}
        return ToolResult(
            details=CustomToolCallSummary(
                tool_name=self._name,
                integration_id=self._integration_id,
                response_type=CUSTOM_TOOL_ERROR_RESPONSE_TYPE,
                tool_result=error_result,
            ),
            content=json.dumps(error_result),
            is_error=True,
        )

    def _sign_in_failed(
        self, failure: ToolResult, invocation: ToolInvocation, context: ToolContext
    ) -> ToolResult | PendingToolInput:
        """A call that could not sign in waits for the user to connect again,
        when the sign-in is the user's own."""
        outcome = ask_to_connect_or(
            failure,
            context=context,
            call_id=invocation.call_id,
            integration_id=self._integration_id,
            integration_name=self._integration_name,
            user_can_connect=self._credentials.connection_user_id is not None
            and card_can_connect(self._credentials.auth_method),
        )
        # A run that takes the answer without a park keeps this tool, so its
        # next call reads the user's new sign-in.
        self._awaits_reconnect = outcome is not failure
        return outcome

    def _run(
        self, invocation: ToolInvocation, context: ToolContext
    ) -> ToolResult | PendingToolInput:
        """Check credentials, call the server, and report tool or authentication errors."""
        _start = time.monotonic()
        _server = self._integration_name
        outcome = MCPToolCallStatus.ERROR
        credentials: CallCredentials | None = None
        try:
            request_headers = {
                name: value
                for name, value in self._additional_headers.items()
                if name.lower() not in DENYLISTED_MCP_HEADERS
            }
            if denylisted := sorted(
                set(self._additional_headers) - set(request_headers)
            ):
                logger.warning(
                    "MCP tool '%s' received denylisted headers that were filtered: %s",
                    self._name,
                    denylisted,
                )
            # The OAuth provider sends the stored token, which can be newer
            # than the construction credential.
            if (
                self._oauth_server is not None
                or self._awaits_reconnect
                or credentials_near_expiry(self._credentials)
            ):
                resolved = resolve_fresh_call_credentials(
                    self._credentials, self._acting_user_id
                )
                if isinstance(resolved, ConnectionProblem):
                    logger.warning(
                        "MCP tool '%s' cannot authenticate: %s",
                        self._name,
                        resolved.code.value,
                    )
                    outcome = MCPToolCallStatus.AUTH_ERROR
                    failure = failed_tool_result(
                        tool_name=self._name,
                        integration_id=self._integration_id,
                        message=f"The {self._name} tool from "
                        f"{self._integration_name} cannot run: {resolved.reason}",
                        is_auth_error=True,
                    )
                    # A sign-in that is not set up needs an admin, not the user.
                    if resolved.code is ConnectionState.NOT_SET_UP:
                        return failure
                    return self._sign_in_failed(failure, invocation, context)
                self._credentials = resolved
                self._awaits_reconnect = False
            credentials = self._credentials
            headers = merge_mcp_headers(request_headers, credentials.headers)
            auth = (
                mcp_oauth_provider(self._oauth_server, credentials)
                if self._oauth_server is not None
                else None
            )

            tool_result = call_mcp_tool(
                self._server_url,
                self._mcp_tool_name,
                invocation.arguments,
                connection_headers=headers,
                transport=self._transport or MCPTransport.STREAMABLE_HTTP,
                auth=auth,
                cancellation=invocation.cancellation,
            )

            if tool_result.isError:
                # A server-reported tool failure does not reject its credentials.
                message = _tool_result_value(process_mcp_result(tool_result))
                logger.info("MCP tool '%s' reported an error", self._name)
                return self._error_result(message)

            logger.info("MCP tool '%s' executed successfully", self._name)

            if self.emit_documents:
                # Structured content first, then the text content.
                for candidate in (
                    tool_result.structuredContent,
                    process_mcp_result(tool_result),
                ):
                    citable = citable_documents_result(
                        candidate,
                        arguments=invocation.arguments,
                        context=context,
                        call_index=invocation.call_index,
                    )
                    if citable is not None:
                        outcome = MCPToolCallStatus.SUCCESS
                        return citable

            tool_result_dict = {
                "tool_result": _tool_result_value(process_mcp_result(tool_result))
            }
            response = ToolResult(
                details=CustomToolCallSummary(
                    tool_name=self._name,
                    integration_id=self._integration_id,
                    response_type="json",
                    tool_result=tool_result_dict,
                    structured_result=tool_result.structuredContent,
                ),
                content=json.dumps(tool_result_dict),
            )
            outcome = MCPToolCallStatus.SUCCESS
            return response

        except AgentCancelled:
            outcome = MCPToolCallStatus.CANCELLED
            raise
        except Exception as e:
            status_code = http_status(e)
            rejected_token_fingerprint = (
                e.rejected_token_fingerprint
                if isinstance(e, MCPReauthenticationRequired)
                else None
            )
            # Only a sign-in that is now marked rejected can be fixed by the
            # user's reconnect, so only that failure waits for one.
            rejected = False
            if credentials is not None and (
                has_unauthorized_response(e) or rejected_token_fingerprint is not None
            ):
                try:
                    rejected = mark_credential_rejected(
                        credentials,
                        rejected_token_fingerprint=rejected_token_fingerprint,
                    )
                except Exception:
                    logger.exception("Could not record rejected MCP credentials")
            error_str = str(e).lower()
            logger.error("Failed to execute MCP tool '%s': %s", self._name, e)

            # The text check is only for errors without a status: an HTTP
            # error's text holds its URL, which can contain "authentication".
            is_auth_error = (
                has_auth_rejection_response(e)
                or isinstance(e, MCPReauthenticationRequired)
                or (
                    status_code is None
                    and not is_unreachable_error(e)
                    and any(
                        indicator in error_str for indicator in _AUTH_ERROR_INDICATORS
                    )
                )
            )

            if is_auth_error:
                outcome = MCPToolCallStatus.AUTH_ERROR
                failure = failed_tool_result(
                    tool_name=self._name,
                    integration_id=self._integration_id,
                    message=f"Authentication failed for the {self._name} tool "
                    f"from {self._integration_name}. Reconnect "
                    f"{self._integration_name} in Customize > Integrations. "
                    f"Original error: {e}",
                    status_code=status_code,
                    is_auth_error=True,
                )
                if not rejected:
                    return failure
                return self._sign_in_failed(failure, invocation, context)
            if is_unreachable_error(e):
                return failed_tool_result(
                    tool_name=self._name,
                    integration_id=self._integration_id,
                    message=f"The {self._name} tool could not reach "
                    f"{self._integration_name}: {e}",
                    is_unreachable=True,
                )
            if status_code is not None:
                return failed_tool_result(
                    tool_name=self._name,
                    integration_id=self._integration_id,
                    message=f"The {self._name} tool from {self._integration_name} "
                    f"failed with HTTP {status_code}: {e}",
                    status_code=status_code,
                )
            return self._error_result(f"Tool execution failed: {e}")
        finally:
            record_mcp_client_tool_outcome(
                server_name=_server,
                tool_name=self._name,
                start_time=_start,
                status=outcome,
            )
            if outcome == MCPToolCallStatus.AUTH_ERROR and (
                observation := CURRENT_QUERY_OBSERVATION.get()
            ):
                observation.mcp_auth_failed()
