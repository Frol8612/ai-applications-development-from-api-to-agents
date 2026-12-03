from enum import StrEnum
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from commons.constants import OPENAI_API_KEY, OPENAI_HOST
from t6_grounding.user_service_client import UserServiceClient

QUERY_ANALYSIS_PROMPT = """
You are a query analysis system.

Available search fields: name, surname, email

Analyze the user question and extract explicit search values.
Map extracted values to the appropriate search fields.
Only extract values that are clearly stated - do not infer or assume.

Examples:
  "Who is John?" → name: "John"
  "Find John Smith" → name: "John", surname: "Smith"
"""

SYSTEM_PROMPT = """
You are a RAG-powered assistant.

The user message contains two sections: RAG CONTEXT and USER QUESTION.
Answer ONLY based on the provided RAG CONTEXT and conversation history.
If no relevant information exists in RAG CONTEXT, state that the question cannot be answered.
Format user information clearly when presenting it.
"""

USER_PROMPT = """
RAG CONTEXT:
{context}

USER QUESTION:
{query}
"""


class SearchField(StrEnum):
    NAME = "name"
    SURNAME = "surname"
    EMAIL = "email"


class SearchRequest(BaseModel):
    search_field: SearchField = Field(description="Search field")
    search_value: str = Field(description="Search value. Sample: Adam.")


class SearchRequests(BaseModel):
    search_request_parameters: list[SearchRequest] = Field(
        description="List of search parameters to execute",
        default_factory=list
    )


MODEL = "gpt-4.1-nano-2025-04-14"
ANSWER_MODEL = "gpt-4.1-mini-2025-04-14"
llm_client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=f"{OPENAI_HOST}/openai/deployments/{MODEL}",
)

user_client = UserServiceClient()


def retrieve_context(user_question: str) -> list[dict[str, Any]]:
    response = llm_client.beta.chat.completions.parse(
        model=MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": QUERY_ANALYSIS_PROMPT},
            {"role": "user", "content": user_question},
        ],
        response_format=SearchRequests,
    )
    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError(f"Query analysis returned no parsed response: {message.refusal}")

    parameters = {
        parameter.search_field.value: parameter.search_value
        for parameter in message.parsed.search_request_parameters
    }
    if not parameters:
        print("No specific search parameters found!")
        return []

    print(f"Searching with parameters: {parameters}")
    return user_client.search_users(**parameters)


def augment_prompt(user_question: str, context: list[dict[str, Any]]) -> str:
    formatted_context = ""
    for user in context:
        formatted_context += "User:\n"
        for key, value in user.items():
            formatted_context += f"  {key}: {value}\n"
        formatted_context += "\n"

    augmented_prompt = USER_PROMPT.format(context=formatted_context, query=user_question)
    print(augmented_prompt)
    return augmented_prompt


def generate_answer(augmented_prompt: str) -> str:
    response = llm_client.with_options(
        base_url=f"{OPENAI_HOST}/openai/deployments/{ANSWER_MODEL}",
    ).chat.completions.create(
        model=ANSWER_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": augmented_prompt},
        ],
    )
    message = response.choices[0].message
    if message.content is None:
        raise ValueError(f"Answer generation returned no content: {message.refusal}")
    return message.content


def main():
    print("Query samples:")
    print(" - I need user emails that filled with hiking and psychology")
    print(" - Who is John?")
    print(" - Find users with surname Adams")
    print(" - Do we have smbd with name John that love painting?")

    while True:
        user_question = input("> ").strip()
        if user_question:
            if user_question.lower() in ['quit', 'exit']:
                break

            print("\n--- Retrieving context ---")
            context = retrieve_context(user_question)
            if context:
                print("\n--- Augmenting prompt ---")
                augmented_prompt = augment_prompt(user_question, context)
                print("\n--- Generating answer ---")
                answer = generate_answer(augmented_prompt)
                print(f"\nAnswer: {answer}\n")
            else:
                print("\n--- No relevant information found ---")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")


# The problems with API based Grounding approach are:
#   - We need a Pre-Step to figure out what field should be used for search (Takes time)
#   - Values for search should be correct (✅ John -> ❌ Jonh)
#   - Is not so flexible
# Benefits are:
#   - We fetch actual data (new users added and deleted every 5 minutes)
#   - Costs reduce