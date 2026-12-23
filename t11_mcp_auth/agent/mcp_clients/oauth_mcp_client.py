from contextlib import AsyncExitStack
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent

from t11_mcp_auth.agent.mcp_clients._base import T11MCPClient
from t11_mcp_auth.agent.mcp_clients._oauth_keycloak import OAuthTokenManager


class OauthHttpMCPClient(T11MCPClient):
    """
    MCP client that authenticates via OAuth 2.0 + PKCE.

    On __aenter__:
      1. Runs the PKCE browser flow (opens Keycloak login once)
      2. Connects to the MCP server with the resulting Bearer token

    On tool calls:
      - Refreshes the token and reconnects before expiry
    """

    def __init__(self, mcp_server_url: str) -> None:
        super().__init__()
        self.mcp_server_url = mcp_server_url
        self.token_manager = OAuthTokenManager()
        self._streams_context = None
        self._session_context = None
        self._exit_stack = AsyncExitStack()
        self._http_client: httpx.AsyncClient | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self):
        await self.token_manager.authenticate()
        await self._connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            return await self._exit_stack.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self.session = None
            self._http_client = None

    async def _connect(self) -> None:
        self._exit_stack = AsyncExitStack()
        try:
            http_client = await self._exit_stack.enter_async_context(
                httpx.AsyncClient(headers=await self.token_manager.auth_headers())
            )
            self._http_client = http_client
            self._streams_context = streamable_http_client(
                self.mcp_server_url, http_client=http_client
            )
            read_stream, write_stream, _ = await self._exit_stack.enter_async_context(
                self._streams_context
            )
            self._session_context = ClientSession(read_stream, write_stream)
            self.session = await self._exit_stack.enter_async_context(self._session_context)
            init_result = await self.session.initialize()
            print(init_result.model_dump_json(indent=2))
        except BaseException:
            self.session = None
            self._http_client = None
            await self._exit_stack.aclose()
            raise

    async def get_tools(self) -> list[dict[str, Any]]:
        """Get available tools from MCP server"""
        if not self.session:
            raise RuntimeError("MCP client not connected")

        result = await self.session.list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in result.tools
        ]

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """
        Call a tool on the MCP server.
        Proactively refreshes the token before it expires to avoid broken streams.
        """
        if not self.session:
            raise RuntimeError("MCP client not connected")

        print(f"    🔧 Calling `{tool_name}` with {tool_args}")

        if self.token_manager.is_token_expired():
            print("    🔄 Token is expiring; reconnecting...")
            await self._reconnect_with_fresh_token()
        return await self._do_call_tool(tool_name, tool_args)

    async def _do_call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        if not self.session:
            raise RuntimeError("MCP client not connected")
        tool_result: CallToolResult = await self.session.call_tool(tool_name, tool_args)
        if not tool_result.content:
            raise RuntimeError("Tool returned no content")
        content = tool_result.content[0]
        print(f"    ⚙️: {content}")
        text = content.text if isinstance(content, TextContent) else str(content)
        if tool_result.isError:
            raise RuntimeError(f"Tool error: {text}")
        return text

    async def _reconnect_with_fresh_token(self) -> None:
        """Refresh OAuth token and re-establish the MCP session with the new token"""
        await self.token_manager.refresh()
        if self._http_client is None:
            raise RuntimeError("MCP HTTP client not connected")
        self._http_client.headers.update(await self.token_manager.auth_headers())
        try:
            await self._exit_stack.aclose()
        finally:
            self.session = None
            self._http_client = None
        await self._connect()
        print("    ✅ Reconnected with fresh token")