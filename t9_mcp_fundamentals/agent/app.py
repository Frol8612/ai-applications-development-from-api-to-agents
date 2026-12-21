import os
import sys
import asyncio
import json
from pathlib import Path

from mcp import Resource
from mcp.types import Prompt

from commons.constants import OPENAI_API_KEY, OPENAI_TERRA_MODEL
from commons.models.message import Message
from commons.models.role import Role
from t9_mcp_fundamentals.agent.agent import AgentMCPFundamentals
from t9_mcp_fundamentals.agent.mcp_clients.http import HttpMCPClient
from t9_mcp_fundamentals.agent.mcp_clients.stdio import StdioMCPClient
from t9_mcp_fundamentals.agent.prompts import SYSTEM_PROMPT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STDIO_SERVER_PATH = PROJECT_ROOT / "t9_mcp_fundamentals" / "mcp_server" / "stdio_server.py"

async def main():
    client = StdioMCPClient(
        command=sys.executable,
        args=[str(STDIO_SERVER_PATH)],
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )
    
    async with client as mcp_client:
        resources = await mcp_client.get_resources()
        print("Available Resources:")
        print(resources)

        tools = await mcp_client.get_tools()
        print("Available Tools:")
        print(tools)

        agent = AgentMCPFundamentals(
            mcp_client=mcp_client,
            api_key=OPENAI_API_KEY,
            model=OPENAI_TERRA_MODEL,
            tools=tools,
        )
        messages = [Message(role=Role.SYSTEM, content=SYSTEM_PROMPT)]

        prompts = await mcp_client.get_prompts()
        print("Available Prompts:")
        print(prompts)

        while True:
            user_input = input("\n>").strip()
            if user_input.lower() == "exit":
                break

            messages.append(Message(role=Role.USER, content=user_input))
            ai_message = await agent.get_response(messages)
            messages.append(ai_message)
            print("AI Response:")
            print(ai_message.content)



if __name__ == "__main__":
    asyncio.run(main())
