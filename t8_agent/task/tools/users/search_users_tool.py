from typing import Any

from t8_agent.task.tools.users.base import BaseUserServiceTool


class SearchUsersTool(BaseUserServiceTool):

    @property
    def name(self) -> str:
        return "search_users"
    
    @property
    def description(self) -> str:
        return "Search for users based on various criteria such as name, surname, email, and gender."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The name of the user"},
                "surname": {"type": "string", "description": "The surname of the user"},
                "email": {"type": "string", "description": "The email of the user"},
                "gender": {"type": "string", "description": "The gender of the user"}
            },
            "required": []
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        try:
            return self._user_client.search_users(**arguments)
        except Exception as e:
            return f"Error while searching users: {str(e)}"
