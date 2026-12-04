import asyncio
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import SecretStr

from commons.constants import (
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_ENDPOINT,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_HOST,
)
from t6_grounding.user_service_client import UserServiceClient

SYSTEM_PROMPT = """
You are a RAG-powered assistant.
The user message contains RAG CONTEXT and USER QUESTION sections.
Answer only using the provided RAG CONTEXT and conversation history.
If the context contains no relevant information, say that the question cannot be answered.
"""

USER_PROMPT = """
RAG CONTEXT:
{context}

USER QUESTION:
{query}
"""

ANSWER_MODEL = "gpt-4.1-mini-2025-04-14"


def format_user_document(user: dict[str, Any]) -> str:
    fields = "".join(f"  {key}: {value}\n" for key, value in user.items())
    return f"User:\n{fields}\n"


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings):
        self.embeddings = embeddings
        self._llm_client = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=f"{OPENAI_HOST}/openai/deployments/{ANSWER_MODEL}",
        )
        self.vectorstore: FAISS | None = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        users = UserServiceClient().get_all_users()
        print(f"Formatting {len(users)} user documents...")
        documents = [Document(page_content=format_user_document(user)) for user in users]
        print(f"↗️ Creating embeddings and vectorstore for {len(documents)} documents...")
        self.vectorstore = await self._create_vectorstore_with_batching(documents, batch_size=100)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        if not documents:
            raise ValueError("No user documents to index")

        batches = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
        vectorstores = await asyncio.gather(
            *(FAISS.afrom_documents(batch, self.embeddings) for batch in batches)
        )
        final_vectorstore = vectorstores[0]
        for batch_vectorstore in vectorstores[1:]:
            final_vectorstore.merge_from(batch_vectorstore)
        return final_vectorstore

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        print("Retrieving context...")
        if self.vectorstore is None:
            raise RuntimeError("Vectorstore has not been initialized")

        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=k, score_threshold=score
        )
        context_parts = []
        for doc, relevance_score in results:
            context_parts.append(doc.page_content)
            print(f"Retrieved (Score: {relevance_score:.3f}): {doc.page_content}")
        print("=" * 100 + "\n")
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    def generate_answer(self, augmented_prompt: str) -> str:
        response = self._llm_client.chat.completions.create(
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


async def main():
    embeddings = OpenAIEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        base_url=OPENAI_EMBEDDING_ENDPOINT,
        api_key=SecretStr(OPENAI_API_KEY),
        dimensions=384,
    )

    async with UserRAG(embeddings) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break

            if not user_question:
                continue

            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            print(rag.generate_answer(augmented_prompt))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce