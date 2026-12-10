from commons.constants import OPENAI_API_KEY
from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from commons.user_service.client import UserServiceClient

from t8_agent.task.agents.anthropic import AnthropicBasedAgent
from t8_agent.task.agents.openai import OpenAIBasedAgent
from t8_agent.task.prompts import SYSTEM_PROMPT
from t8_agent.task.tools.users.create_user_tool import CreateUserTool
from t8_agent.task.tools.users.delete_user_tool import DeleteUserTool
from t8_agent.task.tools.users.get_user_by_id_tool import GetUserByIdTool
from t8_agent.task.tools.users.search_users_tool import SearchUsersTool
from t8_agent.task.tools.users.update_user_tool import UpdateUserTool
from t8_agent.task.tools.web_search import WebSearchTool


def main():
    user_client = UserServiceClient()
    tools = [
        WebSearchTool(OPENAI_API_KEY),
        GetUserByIdTool(user_client),
        SearchUsersTool(user_client),
        CreateUserTool(user_client),
        UpdateUserTool(user_client),
        DeleteUserTool(user_client),
    ]
    agent = OpenAIBasedAgent(
        model="gpt-4.1-mini-2025-04-14",
        api_key=OPENAI_API_KEY,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
    conversation = Conversation()
    print("User management assistant. Enter exit or quit to stop.")
    while True:
        user_input = input("> ").strip()
        if user_input.lower() in ["exit", "quit"]:
            break
        if not user_input:
            continue

        conversation.add_message(Message(role=Role.USER, content=user_input))
        response = agent.get_response(conversation.get_messages())
        conversation.add_message(response)
        print(response.content)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted.")
