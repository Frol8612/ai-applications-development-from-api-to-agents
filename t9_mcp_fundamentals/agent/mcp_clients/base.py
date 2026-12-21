from abc import abstractmethod, ABC
from typing import Optional, Any

from mcp import ClientSession
from mcp.types import CallToolResult, TextContent, GetPromptResult, ReadResourceResult, Resource, TextResourceContents, BlobResourceContents, Prompt
from pydantic import AnyUrl


class MCPClient(ABC):

    def __init__(self) -> None:
        self.session: Optional[ClientSession] = None

    @abstractmethod
    async def __aenter__(self):
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        ...

    async def get_tools(self) -> list[dict[str, Any]]:
        """Get available tools from MCP server"""
        if not self.session:
            raise RuntimeError("MCP client not connected. Call connect() first.")

        response = await self.session.list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in response.tools
        ]

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Call a specific tool on the MCP server"""
        if not self.session:
            raise RuntimeError("MCP client not connected. Call connect() first.")

        tool_result: CallToolResult = await self.session.call_tool(tool_name, tool_args)
        content = tool_result.content[0]
        print(f"    ⚙️: {content}\n")
        if isinstance(content, TextContent):
            return content.text
        return content

    async def get_resources(self) -> list[Resource]:
        """Get available resources from MCP server"""
        if not self.session:
            raise RuntimeError("MCP client not connected.")
       
        try:
            list_resources = await self.session.list_resources()
            return list_resources
        except Exception as e:
            print(f"Error fetching resources: {e}")
            return []

    async def get_resource(self, uri: AnyUrl) -> str:
        """Get specific resource content"""
        if not self.session:
            raise RuntimeError("MCP client not connected.")

        try:
            resource = await self.session.read_resource(uri)
            content = resource.contents[0]
            if isinstance(content, TextResourceContents):
                return content.text
            if isinstance(content, BlobResourceContents):
                return content.blob
        except Exception as e:
            print(f"Error fetching resource: {e}")
            return ""


    async def get_prompts(self) -> list[Prompt]:
        """Get available prompts from MCP server"""
        if not self.session:
            raise RuntimeError("MCP client not connected.")

        try:
            list_prompts = await self.session.list_prompts()
            return list_prompts
        except Exception as e:
            print(f"Error fetching prompts: {e}")
            return []
    

    async def get_prompt(self, name: str) -> str:
        """Get specific prompt content"""
        if not self.session:
            raise RuntimeError("MCP client not connected.")
    
        try:
            prompt = await self.session.get_prompt(name)
            combined_content = ""
            for msg in prompt.messages:
                if hasattr(msg, "content"):
                    if isinstance(msg.content, TextContent):
                        combined_content += msg.content.text + "\n"
                    elif isinstance(msg.content, str):
                        combined_content += msg.content + "\n"
            return combined_content
        except Exception as e:
            print(f"Error fetching prompt: {e}")
            return ""