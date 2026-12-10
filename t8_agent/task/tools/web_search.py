from typing import Any

import requests

from commons.constants import OPENAI_RESPONSES_ENDPOINT
from t8_agent.task.tools.base import BaseTool


class WebSearchTool(BaseTool):

    def __init__(self, open_ai_api_key: str):
        self.__api_key = f"Bearer {open_ai_api_key}"
        self.__endpoint = OPENAI_RESPONSES_ENDPOINT

    @property
    def name(self) -> str:
        return "web_search_tool"

    @property
    def description(self) -> str:
        return "Perform a web search using the OpenAI web search tool."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": "The search query"}
            },
            "required": ["request"]
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        request = arguments.get("request")
        if not isinstance(request, str) or not request.strip():
            return "Error: A non-empty search request is required."

        try:
            response = requests.post(
                url=f"{self.__endpoint}/responses",
                headers={
                    "Authorization": self.__api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-5.2",
                    "tools": [{"type": "web_search"}],
                    "input": request,
                },
                timeout=60,
            )
        except requests.RequestException as error:
            return f"Error while performing web search: {error}"

        if response.status_code != 200:
            return f"Error: {response.status_code} {response.text}"

        try:
            data = response.json()
        except requests.exceptions.JSONDecodeError as error:
            return f"Error: Invalid JSON response from web search: {error}"

        output_text = [
            content.get("text", "")
            for item in data.get("output", [])
            if item.get("type") == "message"
            for content in item.get("content", [])
            if content.get("type") == "output_text"
        ]
        if not output_text:
            return "Error: No output text found in web search response."
        return "\n".join(output_text)
