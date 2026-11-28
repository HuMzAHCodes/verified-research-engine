"""Scripted tests of the gateway's embeddings and the local model: no network, no download.

CONCEPT: document-ingestion, choice B (D-48). gateway.embed() sends
VRE_EMBED_BATCH_SIZE texts per batch and returns one vector per text, in
order; a failure returns no vectors at all (TC-DOC-06).

CONCEPT: local-embeddings, decisions 3 and 4 (D-69). The model runs on this
machine, so the gateway gives it no budget, no limiter, and no retry: a
failure is a bug and fails at once. Batches go one after another. The model
(graph/local_embeddings.py) is loaded once per process, on first use, even
when two branches embed at the same moment, and embeds in a worker thread.
Here its loader is a fake: the real model is downloaded and run only by the
live checks.
"""

import asyncio
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from langchain_core.runnables import RunnableLambda

from graph.llm import (
    MODEL_CALL_BUDGET_KEY,
    ModelCallBudget,
    ModelCallError,
    ModelGateway,
    summarise_embedding_inputs,
    summarise_embedding_outputs,
)
from graph.local_embeddings import LocalEmbeddings, shared_local_embeddings
from settings import settings
from tests.conftest import ScriptedEmbeddings, ScriptedModel, http_error, scripted_vector

PROMPT_ID = "INGEST:test-document"
CACHE_DIR = Path("data/models")


def chunk_texts(count: int) -> list[str]:
    """Distinct chunk texts, so each has its own scripted vector."""
    return [f"Chunk number {index} of the test document." for index in range(count)]


async def test_texts_are_sent_one_batch_at_a_time_and_come_back_in_order(make_gateway):
    embedding_model = ScriptedEmbeddings()
    gateway = make_gateway(embedding_model=embedding_model, embed_batch_size=32)
    texts = chunk_texts(70)

    vectors = await gateway.embed(texts, prompt_id=PROMPT_ID)

    # 70 chunks at 32 a batch: 32, 32, and the 6 left over, in that order.
    assert [len(batch) for batch in embedding_model.received_batches] == [32, 32, 6]
    # Every vector belongs to the chunk at the same position.
    assert vectors == [scripted_vector(text) for text in texts]


async def test_no_texts_send_no_batch(make_gateway):
    embedding_model = ScriptedEmbeddings()

    vectors = await make_gateway(embedding_model=embedding_model).embed([], prompt_id=PROMPT_ID)

    assert vectors == []
    assert embedding_model.received_batches == []


async def test_the_batch_size_defaults_to_the_setting(make_gateway):
    assert make_gateway().embed_batch_size == settings.vre_embed_batch_size


async def test_tc_doc_06_a_failed_batch_fails_at_once_and_returns_no_vectors(make_gateway):
    texts = chunk_texts(6)
    # The second batch (texts 2 and 3) fails; the first succeeded before it.
    embedding_model = ScriptedEmbeddings(failures_by_text={texts[2]: RuntimeError("model broke")})
    gateway = make_gateway(embedding_model=embedding_model, embed_batch_size=2)

    with pytest.raises(ModelCallError) as raised:
        await gateway.embed(texts, prompt_id=PROMPT_ID)

    # Nothing was returned, so the first batch's vectors cannot be stored on
    # their own: the caller gets all of a document's vectors or none.
    assert f"{PROMPT_ID}: embedding batch 2 of 3 failed" in str(raised.value)
    assert settings.vre_embed_model in str(raised.value)
    assert isinstance(raised.value.__cause__, RuntimeError)
    # No retry, and the third batch is never sent: a local failure is a bug.
    assert embedding_model.received_batches == [texts[:2], texts[2:4]]


async def test_even_a_rate_limit_shaped_error_is_not_retried(make_gateway):
    # A local model has no vendor limit, so nothing a wait could fix.
    embedding_model = ScriptedEmbeddings(scripted_failures=[http_error(429)])

    with pytest.raises(ModelCallError):
        await make_gateway(embedding_model=embedding_model).embed(
            chunk_texts(2), prompt_id=PROMPT_ID
        )

    assert len(embedding_model.received_batches) == 1


class ShortReplyEmbeddings(ScriptedEmbeddings):
    """Returns one vector too few, as a broken model might."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return (await super().aembed_documents(texts))[:-1]


async def test_a_reply_with_the_wrong_number_of_vectors_stops(make_gateway):
    gateway = make_gateway(embedding_model=ShortReplyEmbeddings())

    with pytest.raises(ModelCallError, match="asked for 3 vectors, got 2"):
        await gateway.embed(chunk_texts(3), prompt_id=PROMPT_ID)


async def test_inside_a_run_embeddings_spend_none_of_the_budget(make_gateway):
    # D-69: the budget caps what a run spends at a vendor; local embeddings spend nothing.
    gateway = make_gateway(embedding_model=ScriptedEmbeddings(), embed_batch_size=2)
    budget = ModelCallBudget(limit=1)

    async def node_like_step(_: object) -> list[list[float]]:
        return await gateway.embed(chunk_texts(6), prompt_id=PROMPT_ID)

    vectors = await RunnableLambda(node_like_step).ainvoke(
        None, config={"configurable": {MODEL_CALL_BUDGET_KEY: budget}}
    )

    assert len(vectors) == 6
    assert budget.requests_sent == 0


def test_the_embedding_model_has_no_limiter():
    gateway = ModelGateway(decision_model=ScriptedModel(), writer_model=ScriptedModel())

    assert set(gateway.rate_limiters_by_tier) == {"decision", "writer"}


def test_by_default_every_gateway_shares_the_one_local_model():
    first_gateway = ModelGateway(decision_model=ScriptedModel(), writer_model=ScriptedModel())
    second_gateway = ModelGateway(decision_model=ScriptedModel(), writer_model=ScriptedModel())

    assert isinstance(first_gateway.embedding_model, LocalEmbeddings)
    assert first_gateway.embedding_model is second_gateway.embedding_model
    assert first_gateway.embedding_model.model_name == settings.vre_embed_model
    # Inside data/, which git ignores (decision 2).
    assert first_gateway.embedding_model.cache_dir == settings.vre_data_dir / "models"


def test_a_trace_shows_the_texts_and_vector_counts_not_the_vectors():
    traced_inputs = summarise_embedding_inputs(
        {"embedding_model": object(), "model_name": "BAAI/bge-small-en-v1.5", "texts": ["a", "b"]}
    )
    traced_outputs = summarise_embedding_outputs([[0.1] * 384] * 32)

    assert traced_inputs == {"model": "BAAI/bge-small-en-v1.5", "texts": ["a", "b"]}
    assert traced_outputs == {"vector_count": 32, "dimensions": 384}


async def test_progress_is_logged_for_every_batch(make_gateway, caplog):
    caplog.set_level(logging.INFO, logger="graph.llm")
    gateway = make_gateway(embed_batch_size=2)

    await gateway.embed(chunk_texts(6), prompt_id=PROMPT_ID)

    for finished_batches in (1, 2, 3):
        assert f"{PROMPT_ID}: embedded batch {finished_batches} of 3" in caplog.text


# --- The local model, with a fake loader ---------------------------------


class FakeFastembedModel:
    """Stands in for fastembed's TextEmbedding: numpy vectors, one per text.

    Records the thread each call ran on and the batch size it was given.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int, str]] = []

    def embed(self, texts: list[str], batch_size: int):
        self.calls.append((list(texts), batch_size, threading.current_thread().name))
        for text in texts:
            yield np.array([len(text), 1.0, 0.5], dtype=np.float32)


class CountingLoader:
    """A loader that counts its calls and can be made slow, to provoke a race."""

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.loads: list[tuple[str, Path]] = []
        self.model = FakeFastembedModel()

    def __call__(self, model_name: str, cache_dir: Path) -> FakeFastembedModel:
        self.loads.append((model_name, cache_dir))
        time.sleep(self.delay_seconds)
        return self.model


def test_vectors_come_back_as_plain_floats_one_per_text():
    loader = CountingLoader()
    local_model = LocalEmbeddings("BAAI/bge-small-en-v1.5", CACHE_DIR, load_model=loader)

    vectors = local_model.embed_documents(["ab", "abcd"])

    # numpy float32 arrays become plain lists of Python floats, for FAISS and the trace.
    assert vectors == [[2.0, 1.0, 0.5], [4.0, 1.0, 0.5]]
    assert all(type(number) is float for vector in vectors for number in vector)
    # The gateway already cut the batch, so fastembed takes it whole.
    assert loader.model.calls[0][1] == 2
    assert local_model.embed_query("abc") == [3.0, 1.0, 0.5]


def test_no_texts_load_nothing():
    loader = CountingLoader()
    local_model = LocalEmbeddings("BAAI/bge-small-en-v1.5", CACHE_DIR, load_model=loader)

    assert local_model.embed_documents([]) == []
    assert loader.loads == []


def test_the_model_is_loaded_on_first_use_and_only_once():
    loader = CountingLoader()
    local_model = LocalEmbeddings("BAAI/bge-small-en-v1.5", CACHE_DIR, load_model=loader)

    # Building it loads nothing: importing or constructing the gateway stays fast.
    assert loader.loads == []
    local_model.embed_documents(["one"])
    local_model.embed_documents(["two"])

    assert loader.loads == [("BAAI/bge-small-en-v1.5", CACHE_DIR)]


async def test_two_branches_embedding_at_once_load_the_model_once():
    # A slow load gives the second branch time to arrive while the first loads.
    loader = CountingLoader(delay_seconds=0.2)
    local_model = LocalEmbeddings("BAAI/bge-small-en-v1.5", CACHE_DIR, load_model=loader)

    await asyncio.gather(
        local_model.aembed_documents(["first branch"]),
        local_model.aembed_documents(["second branch"]),
    )

    assert len(loader.loads) == 1


async def test_embedding_runs_in_a_worker_thread():
    loader = CountingLoader()
    local_model = LocalEmbeddings("BAAI/bge-small-en-v1.5", CACHE_DIR, load_model=loader)

    await local_model.aembed_documents(["off the event loop"])

    thread_name = loader.model.calls[0][2]
    assert thread_name != threading.main_thread().name


def test_the_process_has_one_local_model_per_name_and_folder():
    same = shared_local_embeddings("model-a", CACHE_DIR)

    assert shared_local_embeddings("model-a", CACHE_DIR) is same
    assert shared_local_embeddings("model-b", CACHE_DIR) is not same
