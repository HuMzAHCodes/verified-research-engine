# Verified Research Engine

Verified Research Engine (VRE) writes sourced research briefs. You give it a topic, and optionally your own PDF documents; it splits the topic into questions, answers each one from public web pages, your documents, or both, and writes a brief in which every factual sentence cites a passage copied word for word from the page it came from.

> **Status: in development. Phase 7 of 12 is complete.** Every claim is checked against its cited passage by `citation-checker-mcp`, every superstep is checkpointed in SQLite (`data/checkpoints.db` via `AsyncSqliteSaver`), saved run defaults (`report_format`, `trusted_sources`, `blocked_sources`) carry across runs in SQLite (`data/store/preferences.db` via `AsyncSqliteStore`), and no brief becomes `final_report` until a human reviewer approves it (`human_approval` -> `finalize`, or rejects with feedback into `P-06` and re-verification). The REST API, background jobs, and observability arrive in later phases (see [Roadmap](#roadmap)).

When finished, VRE will differ from a general AI report writer in three ways:

- **It reads your files as well as the web**, and reports where the two disagree.
- **It checks its own citations.** A claim whose source does not support it is rewritten, removed, or labelled unverified.
- **Nothing is final until a person approves it**, and every run records what it did and what it used.

## Sample output

The same topic, at the end of each phase, so the two can be compared:

| Brief | What it shows |
| --- | --- |
| [Phase 7: preference-driven brief on Symbotic](notebooks/phase_07_brief.md) | Loaded `report_format`, `trusted_sources`, and `blocked_sources` from `data/store/preferences.db`, structured into 4 requested sections, verified `35/38` claims across `3` rounds (`142` requests), and isolated mid-run preference edits while paused in `data/checkpoints.db` |
| [Phase 6: verified, human-approved brief on Symbotic](notebooks/phase_06_brief.md) | Paused at `human_approval` in `data/checkpoints.db`, reopened checkpointer & rejected with feedback (`P-06` updated all 5 sections -> critic verified 37/44 claims across 2 rounds, `no_progress`), reopened again & approved -> `finalize`; 298 requests (`0` schema retries) |
| [Phase 5: verified brief on Symbotic, with its annual report](notebooks/phase_05_brief.md) | Every claim checked against its cited passage by `citation-checker-mcp`: 28 -> 24 claims (21/28 -> 24/24 supported after 1 revision round, `all_supported`), 83 of 83 allowed requests, 410.0 s |
| [Phase 4: due diligence on Symbotic, with its annual report](notebooks/phase_04_brief.md) | Three sub-questions answered from the annual report, two from the web, one from both: 9 web and 7 document findings, the document ones cited by page; 35 model requests of a budget of 118 sized to the plan; 42.5 s |
| [Phase 3: due diligence on Symbotic](notebooks/phase_03_brief.md) | The six sub-questions researched at the same time; 14 findings, 0 sub-questions without evidence. Four runs of this topic took 43.7 to 84.6 s, against 99.4 s in Phase 2 |
| [Phase 2: the same topic](notebooks/phase_02_brief.md) | Passages chosen from pages the system read, each checked to be on its page; sub-questions researched one after another |
| [Phase 1: the same topic](notebooks/phase_01_brief.md) | Passages were the snippets a search engine returned, some only loosely related to the question |

Each brief's header lists the prompt versions, the models, and the run numbers that produced it. [`notebooks/phase_07.ipynb`](notebooks/phase_07.ipynb) runs the preference-backed, approval-gated graph with `open_preference_store()` and `open_checkpointer()` on the annual report and verifies mid-run preference isolation.

## How it works (Phase 7)

**Once per document (ingestion):**

```text
your PDF in data/uploads/
  -> pdf-parser-mcp     reads the text of each page (MCP over HTTP)
  -> chunks             at most 600 characters, inside one page, each an exact slice of the page text
  -> bge-small-en-v1.5  embedded on this machine (fastembed), 32 chunks a batch; no key, no quota
  -> store              one FAISS index per document, with each chunk's page, in data/vectors/
```

A file already stored is recognised by its fingerprint and not embedded again, unless it was embedded with a different model: vectors are only comparable with vectors from the same model, so the store refuses to mix them.

**Every run:**

```text
topic (+ your stored documents)
  |
  v
load_preferences     reads default `report_format`, `trusted_sources`, and `blocked_sources`
  |                  from `data/store/preferences.db` once into run state (isolated from later edits)
  v
planner              one model call: up to 6 sub-questions, each routed to web, document, or both;
  |                  the run's request budget is then sized to this plan
  |
  |  one branch per sub-question and source, all running at the same time
  v
web_researcher       web_search -> 5 results (blocked domains dropped before fetch and after redirect,
  |                  trusted domains prioritised first); same page under two addresses read once;
  |                  fetch_page -> first 3 readable pages; P-02 proposes passages;
  |                  a passage is kept only if it is on its page, word for word
  |
document_researcher  the Self-RAG subgraph, over the run's documents only:
  |                    write a passage shaped like the answer (HyDE), search with it and the
  |                    question (keyword and meaning, merged), grade the chunks, answer,
  |                    check support and usefulness, revise into quotes if needed, or say
  |                    "not found"; cite only the chunks that hold the supporting quotes
  v
research_check       stops the run if every web search failed, instead of writing from nothing
  |
  v
writer               one outline call (honouring `report_format` when set), then one call per section,
  |                  given only that section's findings; every citation is checked against them in code
  v
critic               cuts sections at markers into cited units (uncited sentences fail at once),
  |                  splits units into claims (P-07 v2), checks each via citation-checker-mcp
  |                  (quote verified in code), checks web/document conflicts (P-09) in round 0;
  |                  sends failed sections back to writer (P-05 v2) up to 3 rounds, or stops
  |                  on all_supported / no_progress / budget; labels remaining failures unverified
  v
human_approval       pauses via interrupt() with draft, verdicts, and conflicts saved in
  |                  data/checkpoints.db (AsyncSqliteSaver); survives process restarts;
  |                  rejection resets revise_count and routes feedback through writer (P-06 v1)
  |                  into a fresh critic pass
  v
finalize             on approval, renders the final Markdown brief into final_report
  |
  v
brief                Markdown; conflicting evidence, cited sources (web by address, docs by page),
                     and the verification summary last
```

```text
graph (researchers) --MCP over HTTP--> search-mcp            --> Tavily (search), the page itself
ingestion           --MCP over HTTP--> pdf-parser-mcp        --> pypdf, inside data/uploads/ only
graph (claim checks)--MCP over HTTP--> citation-checker-mcp  --> its own Gemini model; the quote checked in code
```

The graph never imports a search, page-reading, or PDF library: it reaches tools only through MCP, and a test fails if any file in `graph/` imports one. Document text never reaches a web search: the document branch has no search tool, and a test plants a marker in a document and checks every outgoing search and web prompt. One run is one trace in LangSmith.

### Principles the code follows

| Principle | Where |
| --- | --- |
| Every model decision returns a validated Pydantic object, never free text | `graph/schemas.py` |
| Every model call goes through one gateway: retries, trace tags, and the limits below | `graph/llm.py` |
| Each model has its own rate limit, at 80% of the provider's, shared by the whole process; a refused request is retried after a randomised wait | `graph/llm.py` |
| A run's request budget is sized to its plan (every designed cap reached, one schema retry per call), never above 200, so a loop cannot keep spending | `graph/run_budget.py`, `graph/llm.py` |
| The model vendor is a setting, and every vendor's refusals are read one way: a per-minute limit waits the time the vendor names, a used-up daily quota stops the run at once with a plain reason, and the vendor's own retries are switched off so one layer counts every attempt | `graph/llm.py`, `settings.py` |
| Embeddings run on the machine that runs the project, so stored documents never depend on a vendor's free tier | `graph/local_embeddings.py` |
| Sub-questions are researched in parallel branches; results are kept in the planner's order, whatever order the branches finish in | `graph/supervisor.py`, `graph/state.py` |
| Ids (`Q2`, `Q2-F1`) are assigned by code, never by the model | `graph/nodes/planner.py`, `graph/extraction.py` |
| The model proposes; code verifies: a passage is kept only if it is on its page word for word, starting and ending on whole words and whole figures, so a cut-off "$1.2" never stands in for "$1.25 billion" | `shared/text_matching.py`, `graph/extraction.py` |
| A claim is judged only against the passage it cites, by a separate MCP server with its own model; a "supported" verdict whose quote is not in the passage is overturned in code. On 26 hand-labelled cases from an annual report: 25 verdicts exact, all 26 right on pass or fail, nothing that should fail approved | `mcp_servers/citation_checker_mcp/`, `evals/checker_set.jsonl` |
| Rules the graph and a server both need (the copy check, reading vendor errors) exist once, in a package that imports neither, so a server still runs on its own | `shared/`, `tests/unit/test_shared.py` |
| A document answer is checked for support and usefulness before it is used, and cites only the chunks that hold its supporting quotes, each an exact slice of its page | `graph/self_rag/`, `graph/nodes/document_researcher.py` |
| A document search sees only the run's own documents | `graph/retrieval.py` |
| Tools are reached only through MCP; the graph imports no tool library | `graph/mcp_client.py`, `tests/unit/test_graph_imports.py` |
| A page that cannot be read is skipped; a search server that is gone stops the run | `graph/nodes/researcher.py` |
| The search server refuses private and internal addresses, on every redirect, including ones hidden inside IPv6 forms or written as numbers | `mcp_servers/search_mcp/url_safety.py` |
| The whole graph is tested end to end with a scripted model, scripted embeddings, a fake toolbox, and a store in a temporary folder, with no network; replies to parallel calls are keyed to their prompt, so the tests do not depend on timing | `tests/` |
| Every phase closes with an outside test review: a reviewer that has seen none of the work reads the code and tests and looks for what they miss. Phase 4 close: 393 -> 501 scripted tests, 15 bugs fixed; Phase 5 close: 760 -> 784 scripted tests, 98% coverage, 12 bugs/security gaps fixed | `scripts/make_review_pack.py` |

## Stack

| Part | Choice |
| --- | --- |
| Models | The Gemini API's free tier, chosen by a setting (`VRE_CHAT_PROVIDER`, built with LangChain's `init_chat_model`): `gemini-3.5-flash-lite` for decisions, `gemini-3.1-flash-lite` for writing, each with its own daily quota; Groq supported as the backup. Embeddings on this machine: `BAAI/bge-small-en-v1.5` through fastembed. Until Phase 5: Mistral |
| Orchestration | LangGraph, with the Self-RAG subgraph inside the research step |
| Tools | `search-mcp`, `pdf-parser-mcp`, and `citation-checker-mcp`, FastMCP servers (MCP over HTTP), reached through FastMCP's client |
| Web search, page text | Tavily, inside `search-mcp`; pages read and cleaned with `trafilatura` |
| Documents | `pypdf` inside `pdf-parser-mcp`; FAISS (one exact index per document); `rank-bm25` (BM25Plus) for keyword search |
| Tracing | LangSmith |
| Environment | Python 3.12, `uv`, `ruff`, `pytest` |
| Coming | FastAPI with server-sent events, SQLite checkpoints, Docker |

Everything runs on free tiers, and every account has a spending cap: no payment card on any model or tracing account, and pay as you go switched off for search, so a free tier stops at its limit instead of charging.

## Run it

You need Python 3.12 (installed by `uv`), [`uv`](https://docs.astral.sh/uv/), and free API keys for Gemini (Google AI Studio, no billing), Tavily, and LangSmith. Commands are for Windows PowerShell. The first document you ingest downloads the embedding model once (about 67 MB) into `data/models/`.

```powershell
git clone https://github.com/HuMzAHCodes/verified-research-engine.git
cd verified-research-engine
uv sync
uv run nbstripout --install
Copy-Item .env.example .env
notepad .env
```

Fill in `GOOGLE_API_KEY`, `TAVILY_API_KEY`, and `LANGSMITH_API_KEY` in `.env`; the Groq and Mistral keys may stay empty. The file is ignored by git; never commit it.

**Tests that need no keys and no network** (the same ones CI runs on every push):

```powershell
uv run pytest -m "not live"
```

**Start the three MCP servers**, each in its own window; the script returns once all three are listening:

```powershell
.\scripts\start_mcp_servers.ps1
```

`search-mcp` listens on `http://127.0.0.1:8765/mcp`, `pdf-parser-mcp` on `http://127.0.0.1:8766/mcp`, and `citation-checker-mcp` on `http://127.0.0.1:8767/mcp`, on this machine only. Close a window, or press `Ctrl+C` in it, to stop a server.

**Add a document:** put a PDF with a text layer (not a scan) in `data/uploads/`, which git ignores, and ingest it once, with the servers running:

```powershell
uv run python -c "import asyncio; from app.ingestion import IngestionService; from graph.document_store import DocumentStore; from graph.llm import ModelGateway; result = asyncio.run(IngestionService(ModelGateway(), DocumentStore()).ingest('data/uploads/your-file.pdf')); print(result.document.document_id)"
```

It prints the document's id. The notebook uses Symbotic's annual report (Form 10-K), saved as `data/uploads/symbotic-annual-report.pdf` and ingested by `uv run pytest tests/live/test_ingestion_live.py -m live -s`. An upload endpoint arrives with the API in Phase 8.

**One real brief:** with the servers running and the annual report ingested, run `uv run pytest tests/live/test_graph_documents_live.py -m live -s`. It writes a brief from the web and the report and prints it with its run numbers: on Gemini, about 26 model requests, up to 6 searches, and about five minutes, most of it the writer.

`notebooks/phase_04.ipynb` is the record of the Phase 4 run on Mistral. Its first cells time ingestion through Mistral's embeddings client, which left the code at the Phase 5 set-up, so it runs as written only at the tag `phase-04`. `notebooks/phase_05.ipynb` runs the Phase 5 graph with the critic loop and writes `notebooks/phase_05_brief.md`.

**The claim checker on its labelled cases:** with the servers running, `uv run pytest tests/live/test_citation_checker_live.py -m live -s` checks the 26 cases in `evals/checker_set.jsonl` and prints the agreement per verdict and every miss (26 requests, about six and a half minutes).

**Live checks** against the real APIs and the running servers (they spend free-tier quota):

```powershell
uv run pytest -m live -s
```

## Keeping secrets out of this repository

- API keys are read only from `.env`, and are never printed. The graph reads its settings in one place (`settings.py`); `search-mcp` reads only the search key, in its own `config.py`; `citation-checker-mcp` reads only its model's key, in its own `config.py`; `pdf-parser-mcp` needs no key.
- Your documents stay on your machine: `data/` (uploads and the vector store) is ignored by git, and document text is never sent to a web search.
- `nbstripout` removes notebook outputs at commit time, so nothing a cell printed is committed.
- A test (`tests/unit/test_no_secrets.py`) runs in CI and fails if any tracked file contains a key-shaped string, an actual key value, a tracked `.env`, or a notebook with outputs.

## Project layout

```text
settings.py              the graph's only reader of environment variables
app/
  ingestion.py           a PDF into stored chunks: read, chunk, embed, store
  pdf_parser_client.py   the client for pdf-parser-mcp
graph/
  llm.py                 model gateway: the chat vendor, retries, limits, the run budget, embeddings
  local_embeddings.py    the embedding model that runs on this machine
  mcp_client.py          McpToolbox: the graph's only way to reach web tools
  citation_checker_client.py  the client for citation-checker-mcp
  cited_units.py         cuts sections into cited units and uncited sentences
  claim_checks.py        runs claim checks 3 in flight with circuit breaker and quote verification
  extraction.py          P-02 and the word-for-word checks
  document_store.py      FAISS indexes and chunks, one folder per document
  retrieval.py           keyword and meaning search, merged by rank
  routing.py             route_after_critic and route_after_approval
  checkpointer.py        open_checkpointer: AsyncSqliteSaver in WAL mode with model allowlist
  preferences.py         open_preference_store & PreferenceStore: AsyncSqliteStore in WAL mode for defaults
  run_budget.py          a run's request budget, sized to its plan and post-plan steps
  schemas.py             what each model call must return
  state.py               what a run keeps between steps
  supervisor.py          builds the graph
  report.py              renders a brief as Markdown
  self_rag/              the Self-RAG subgraph: its state, nodes, and wiring
  prompts/               prompt text, one module per prompt group, each with a version
  nodes/                 load_preferences, planner, web researcher, document researcher, writer, critic, human_approval, finalize
shared/                  rules the graph and the servers both use: the copy check, vendor errors, ClaimCheck
mcp_servers/
  search_mcp/            web_search and fetch_page; its own settings; the address check
  pdf_parser_mcp/        reads PDF pages, only inside data/uploads/
  citation_checker_mcp/  check_claim: its own model judges a claim against one passage; the quote check
evals/
  checker_set.jsonl      26 hand-labelled claims and passages that measure the claim checker
scripts/
  start_mcp_servers.ps1  starts the three servers and waits until they listen
  check_rate_limits.py   one tiny request to each chat model, and one local embedding, at every phase start
  make_review_pack.py    builds the pack for the outside test review at each phase close
  make_test_inventory.py lists the tests each phase added, from the tests and git history
tests/
  unit/                  scripted tests: no keys, no network
  live/                  real API checks, run on request
notebooks/
  phase_07.ipynb         the Phase 7 live run with AsyncSqliteStore preferences + AsyncSqliteSaver checkpoints
  phase_07_brief.md      the Phase 7 preference-driven, human-approved brief
  phase_06.ipynb         the Phase 6 live run across 3 SQLite checkpoint sessions (pause, reject/P-06, approve)
  phase_06_brief.md      the Phase 6 human-approved brief
  phase_05.ipynb         the Phase 5 verified brief run, record, and outside test review
  phase_05_brief.md      the Phase 5 verified brief
  phase_04.ipynb         ingestion timed, one real run with the annual report, and the Phase 4 record
  phase_04_brief.md      the brief it wrote
  phase_03.ipynb         the Phase 3 record (re-running it now uses the Phase 4 graph)
  phase_03_brief.md      the Phase 3 brief on the same topic
  phase_02.ipynb         the Phase 2 record (re-running it now uses the Phase 4 graph)
  phase_02_brief.md      the Phase 2 brief on the same topic
  phase_01.ipynb         the Phase 1 record (no longer runs: its search client was removed)
  phase_01_brief.md      the Phase 1 brief on the same topic
data/                    your uploads and the vector store; ignored by git
```

## Roadmap

| Phase | Delivers | Status |
| --- | --- | --- |
| 1 | Planner, researcher, and writer produce a cited brief from a topic | Done |
| 2 | Web research through a custom MCP server; only passages copied word for word are kept | Done |
| 3 | One researcher per sub-question, in parallel, with a rate limit per model and a request budget per run | Done |
| 4 | Your own PDFs as a second source, through a Self-RAG subgraph | Done |
| 5 | Every claim checked against its cited passage; failed claims revised | Done |
| 6 | Human approval before release; runs survive a restart | Done |
| 7 | Preferences that carry over between runs | Done |
| 8 | REST API (FastAPI) | Planned |
| 9 | Background jobs and live progress | Planned |
| 10 | Metrics from traces, evaluation, a user trial | Planned |
| 11 | Docker, cloud deployment, a remote MCP server | Planned |
| 12 | Optional extras | Optional |
