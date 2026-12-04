# AI Grounding

A comprehensive Python implementation demonstrating different approaches to grounding AI systems with external data sources.
This task explores three distinct grounding strategies for user search and retrieval systems.

## Learning Goals

By exploring this project, you will learn:
- Different approaches to AI grounding: **No Grounding**, **Input Grounding**, and **Input-Output Grounding**
- How to implement vector-based similarity search using FAISS and Chroma
- API-based data retrieval and search parameter extraction
- Token optimization strategies and cost management
- Trade-offs between accuracy, performance, and cost in AI systems

### If the task in the main branch is hard for you, then switch to the `main-detailed` branch

---

## Task

### 0. Run [docker-compose.yml](docker-compose.yml) with User Service.
The mock user service runs on `localhost:8041` and provides several rest endpoints to work with:
- `GET /v1/users` — list all users
- `GET /v1/users/{id}` — get a specific user
- `GET /v1/users/search` — search users by fields
- `GET /health` — service health check
- Swagger UI 👉 http://localhost:8041/docs
- Use [mock-user-service.postman_collection.json](mock-user-service.postman_collection.json) in Postman to play with API

---

### 1. No Grounding — [t1/no_grounding.py](t1/no_grounding.py)
Direct LLM processing without external knowledge integration.

Run it as a module from the repository root so that the shared `commons` package is importable:

```bash
python -m t6_grounding.t1.no_grounding
```

For the VS Code run button on macOS, open a new integrated terminal after opening the
repository: the workspace settings add the repository root to `PYTHONPATH`.

The example uses the DIAL host and `DIAL_KEY` configured in `commons.constants`.
Its `gpt-4.1-nano-2025-04-14` deployment must be available to your DIAL account.

Open [t1/no_grounding.py](t1/no_grounding.py) and explore how it works:
- Loads all users into context
- Processes user batches in parallel
- Combines results for final answer

**Pros:** Simple implementation, no external dependencies
**Cons:** High token usage and costs, context window limitations, risk of data modification through LLM processing

---

### 2. Input-based Grounding — [t2](t2)

#### API-based — [t2/input_api_based.py](t2/input_api_based.py)
Run from the repository root:

```bash
python -m t6_grounding.t2.input_api_based
```

This example uses `DIAL_KEY` and requires access to the DIAL deployments
`gpt-4.1-nano-2025-04-14` and `gpt-4o-mini`. Enter `exit` or `quit` to stop.

Open [t2/input_api_based.py](t2/input_api_based.py) and explore how it works:
- Analyzes query to extract search fields (name, surname, email) using structured output
- Makes targeted API calls with specific parameters
- Returns exact matches from live data

**Pros:** Real-time data access, cost-efficient for exact matches, no embedding overhead
**Cons:** Requires exact parameter matching, less flexible than semantic search, additional LLM call for parameter extraction

#### Vector-based — [t2/input_vector_based.py](t2/input_vector_based.py)
Run from the repository root:

```bash
python -m t6_grounding.t2.input_vector_based
```

This example uses `DIAL_KEY` and the configured DIAL embeddings deployment and
`gpt-4.1-mini-2025-04-14` for answers. It creates embeddings at startup, which may incur costs.
Enter `exit` or `quit` to stop.

Open [t2/input_vector_based.py](t2/input_vector_based.py) and explore how it works:
- Creates vector embeddings for all users
- Performs similarity search using FAISS
- Retrieves top-k most relevant users

**Pros:** Semantic understanding, flexible search queries, reduced API costs
**Cons:** Static data (needs manual refresh), top-k limitations, embedding costs

---

### 3. Input-Output Grounding — [t3/in_out_grounding.py](t3/in_out_grounding.py)
Combines vector search with structured output and real-time data retrieval.

Run from the repository root with User Service running:

```bash
python -m t6_grounding.t3.in_out_grounding
```

Uses `DIAL_KEY`, the configured embeddings deployment, and `gpt-4.1-mini-2025-04-14`.
The in-memory Chroma index embeds only user IDs and `about_me`, in batches of 100.
Before each search it removes deleted users and embeds only new or changed profiles.
The model groups the top 10 retrieved profiles by hobby; full user data is then
fetched from User Service. Unknown IDs and users deleted during the search are
reported and excluded. Results are printed as JSON mapping hobbies to user lists.
This is top-k search, not an exhaustive search of all users.
Enter `exit` or `quit`, or press Ctrl+C to stop.

Open [t3/in_out_grounding.py](t3/in_out_grounding.py) and explore how it works:
- Uses Chroma vector store for semantic similarity filtering
- Structures LLM output with Pydantic models and `response_format`
- Fetches live user data for final results (Output Grounding)
- Auto-updates vector store with new/deleted users

**Pros:** Best of both worlds — semantic search + live data, structured parseable outputs, automatic data synchronization
**Cons:** Most complex implementation, higher computational overhead

---

**Congratulations 🎉 You now understand the trade-offs between No Grounding, Input Grounding, and Input-Output Grounding approaches!**