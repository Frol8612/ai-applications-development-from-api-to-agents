import asyncio
from typing import Any

from openai import AsyncOpenAI

from commons.constants import OPENAI_API_KEY, OPENAI_HOST
from t6_grounding.user_service_client import UserServiceClient


BATCH_SYSTEM_PROMPT = """
You are a user search assistant.

Analyze the search criteria in the user's question and examine every user
provided in the context. Return the full details of all matching users in
exactly the same format as they appear in the original context.

Do not add explanations, headings, or any information that was not present
in the original user data.

If no users match, return exactly:
NO_MATCHES_FOUND
"""

FINAL_SYSTEM_PROMPT = """
You are an assistant that compiles user search results.

Review all batch search results, combine all matching users, and remove
duplicates. Present the unique users in a clear, organized manner while
preserving their original details.

Do not invent or modify user information. If no matching users are provided,
state that no users were found.
"""

USER_PROMPT = """
User data:
{context}

Search question:
{query}

Find all users matching the search question.
"""


class TokenTracker:

    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens: list[int] = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self) -> dict:
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }


MODEL = "gpt-4.1-nano-2025-04-14"
llm_client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=f"{OPENAI_HOST}/openai/deployments/{MODEL}",
)

token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]]) -> str:
    result = ""
    for user in context:
        result += "User:\n"
        for key, value in user.items():
            result += f"  {key}: {value}\n"
        result += "\n"
    return result


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")

    #TODO:
    # - Build a messages list with a system role entry and a user role entry
    # - Call llm_client.chat.completions.create with:
    #   - model='gpt-4.1-nano' (gpt-4.1-nano-2025-04-14)
    #   - temperature=0.0
    #   - messages=messages
    # - Extract total_tokens from response.usage (default to 0 if usage is None)
    # - Track tokens using token_tracker.add_tokens(...)
    # - Extract the content string from response.choices[0].message.content (default to "")
    # - Print the response content and token count to console
    # - Return the content string
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    response = await llm_client.chat.completions.create(
        model=MODEL,
        temperature=0.0,
        messages=messages
    )

    total_tokens = getattr(response.usage, 'total_tokens', 0)
    token_tracker.add_tokens(total_tokens)

    content = getattr(response.choices[0].message, 'content', "")
    print(f"Response:\n{content}\nTokens used: {total_tokens}")

    return content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()

    if not user_question:
        print("No question provided.")
        return

    print("\n--- Searching user database ---")
    users = UserServiceClient().get_all_users()
    batches = [users[i:i + 100] for i in range(0, len(users), 100)]

    coroutines = [
        generate_response(
            BATCH_SYSTEM_PROMPT,
            USER_PROMPT.format(context=join_context(batch), query=user_question)
        )
        for batch in batches
    ]

    batch_results = await asyncio.gather(*coroutines)

    print("\n--- Compiling results ---")
    relevant_results = [result for result in batch_results if result.strip() != "NO_MATCHES_FOUND"]

    print("\n=== SEARCH RESULTS ===")
    if relevant_results:
        combined_results = "\n\n".join(relevant_results)
        await generate_response(
            FINAL_SYSTEM_PROMPT,
            f"Context:\n{combined_results}\n\nQuestion:\n{user_question}"
        )
    else:
        print("No users found. Please refine your search.")

    summary = token_tracker.get_summary()
    print(f"\n=== Performance ===\nTotal API calls: {len(batches)}\nTotal tokens: {summary}")


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation