import asyncio
import argparse
import json

from commons.constants import OPENAI_API_KEY, DEFAULT_SYSTEM_PROMPT, OPENAI_TERRA_MODEL
from commons.models.message import Message
from commons.models.role import Role
from t11_mcp_auth.agent._agent import AgentMCPAuth
from t11_mcp_auth.agent.mcp_clients.api_key_mcp_client import ApiKeyMCPClient
from t11_mcp_auth.agent.mcp_clients.oauth_mcp_client import OauthHttpMCPClient

MCP_API_KEY: str = "dev-secret-key"

async def main(use_oauth: bool = False):
    client = (
        OauthHttpMCPClient(mcp_server_url="http://localhost:8008/mcp")
        if use_oauth
        else ApiKeyMCPClient(
            mcp_server_url="http://localhost:8007/mcp",
            api_key=MCP_API_KEY,
        )
    )
    async with client as mcp_client:
        tools = await mcp_client.get_tools()

        for tool in tools:
            print(json.dumps(tool, indent=2))

        agent = AgentMCPAuth(
            api_key=OPENAI_API_KEY,
            model=OPENAI_TERRA_MODEL,
            tools=tools,
            mcp_client=mcp_client,
        )

        messages = [Message(role=Role.SYSTEM, content=DEFAULT_SYSTEM_PROMPT)]
        print("Agent ready. Enter 'exit' to quit.")

        while True:
            user_input = input("\n> ").strip()
            if user_input.lower() == "exit":
                break

            messages.append(Message(role=Role.USER, content=user_input))
            ai_message = await agent.get_completion(messages)
            messages.append(ai_message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oauth", action="store_true", help="Authenticate through Keycloak")
    args = parser.parse_args()
    asyncio.run(main(use_oauth=args.oauth))