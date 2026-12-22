from typing import Any
import asyncio
from t10_mcp_advanced.mcp_server.tools.users.base import BaseUserServiceTool


class SearchUsersTool(BaseUserServiceTool):

    @property
    def name(self) -> str:
        return "search_users"

    @property
    def description(self) -> str:
        return "Tool to search users based on various criteria"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "surname": {"type": "string"},
                "email": {"type": "string"},
                "gender": {"type": "string"}
            },
            "required": []
        }

    async def execute(self, arguments: dict[str, Any]) -> str:
        return await asyncio.to_thread(
            self._user_client.search_users, **arguments
        )