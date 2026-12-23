from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent
from contextlib import AsyncExitStack

from t11_mcp_auth.agent.mcp_clients._base import T11MCPClient


class ApiKeyMCPClient(T11MCPClient):
    """Handles MCP server connection and tool execution via http"""

    def __init__(self, mcp_server_url: str, api_key: str) -> None:
        super().__init__()
        self.mcp_server_url = mcp_server_url
        self.api_key = api_key
        self._streams_context = None
        self._session_context = None
        self._exit_stack = AsyncExitStack()

    async def __aenter__(self):
        try:
            http_client = await self._exit_stack.enter_async_context(
                httpx.AsyncClient(headers={"X-API-Key": self.api_key})
            )
    
            self._streams_context = streamable_http_client(
                self.mcp_server_url,
                http_client=http_client,
            )
            read_stream, write_stream, _ = await self._exit_stack.enter_async_context(
                self._streams_context
            )
    
            self._session_context = ClientSession(read_stream, write_stream)
            self.session = await self._exit_stack.enter_async_context(
                self._session_context
            )
    
            result = await self.session.initialize()
            print(result.model_dump_json(indent=2))
            return self
    
        except BaseException:
            await self._exit_stack.aclose()
            raise

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return await self._exit_stack.__aexit__(exc_type, exc_val, exc_tb)
    
    async def get_tools(self) -> list[dict[str, Any]]:
        if not self.session:
            raise RuntimeError("MCP client not connected. Call connect() first.")
    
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
        if not self.session:
            raise RuntimeError("MCP client not connected. Call connect() first.")
    
        print(f"    🔧 Calling `{tool_name}` with {tool_args}")
    
        tool_result: CallToolResult = await self.session.call_tool(
            tool_name, tool_args
        )
    
        if not tool_result.content:
            raise RuntimeError("Tool returned no content")
    
        content = tool_result.content[0]
        print(f"    ⚙️: {content}")
    
        text = content.text if isinstance(content, TextContent) else str(content)
    
        if tool_result.isError:
            raise RuntimeError(f"Tool error: {text}")
    
        return text