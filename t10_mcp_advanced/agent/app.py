import asyncio
import json
import os

from commons.constants import OPENAI_API_KEY, OPENAI_TERRA_MODEL
from commons.models.message import Message
from commons.models.role import Role
from t10_mcp_advanced.agent.agent import CustomAgentMCP
from t10_mcp_advanced.agent.clients.custom_mcp_client import CustomMCPClient
from t10_mcp_advanced.agent.clients.mcp_client import MCPClient


async def main():
    tools = []
    tool_name_client_map = {}
    ums_client = await CustomMCPClient.create("http://localhost:8006/mcp")
    
    try:
        ums_tools = await ums_client.get_tools()
        tools.extend(ums_tools)

        for tool in ums_tools:
            tool_name_client_map[tool["function"]["name"]] = ums_client

        remote_client = await MCPClient.create("http://localhost:8010/mcp")
        try:
            remote_tools = await remote_client.get_tools()
            tools.extend(remote_tools)
            for tool in remote_tools:
                tool_name_client_map[tool["function"]["name"]] = remote_client
        
            agent = CustomAgentMCP(
                api_key=OPENAI_API_KEY,
                model=OPENAI_TERRA_MODEL,
                tools=tools,
                tool_name_client_map=tool_name_client_map,
            )
        
            messages = [
                Message(
                    role=Role.SYSTEM,
                    content="You help users use available MCP tools.",
                )
            ]
        
            while True:
                user_input = input("\n> ").strip()
        
                if user_input.lower() == "exit":
                    break
        
                messages.append(Message(role=Role.USER, content=user_input))
                ai_message = await agent.get_completion(messages)
                messages.append(ai_message)
        finally:
            await remote_client.close()
    finally:
        await ums_client.close()




if __name__ == "__main__":
    asyncio.run(main())


# Check if Arkadiy Dobkin present as a user, if not then search info about him in the web and add him