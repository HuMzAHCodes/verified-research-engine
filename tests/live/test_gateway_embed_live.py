"""Live check of the gateway's embeddings with the real local model.

CONCEPT: local-embeddings (D-69). Runs only on request (`uv run pytest -m
live`), never in CI. The first run on a machine downloads the model (about
67 MB) into data/models/; later runs load it from there. Three short texts:
it confirms the real model returns one 384-number vector per text, and that
texts about the same thing land closer together than texts about different
things. It prints the time, which on a first run includes the download.
"""

import math
import time

import pytest

from graph.llm import ModelGateway
from settings import settings

pytestmark = pytest.mark.live

BGE_SMALL_DIMENSIONS = 384

WAREHOUSE_TEXT = "Symbotic sells robotic systems that automate warehouse storage and retrieval."
SIMILAR_TEXT = "The company builds robots that move cases around distribution centres."
UNRELATED_TEXT = "Islamabad is the capital city of Pakistan."


def cosine_similarity(first_vector: list[float], second_vector: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(first_vector, second_vector, strict=True))
    first_length = math.sqrt(sum(a * a for a in first_vector))
    second_length = math.sqrt(sum(b * b for b in second_vector))
    return dot_product / (first_length * second_length)


async def test_the_local_model_returns_one_vector_per_text():
    gateway = ModelGateway()
    started_at = time.perf_counter()

    warehouse_vector, similar_vector, unrelated_vector = await gateway.embed(
        [WAREHOUSE_TEXT, SIMILAR_TEXT, UNRELATED_TEXT], prompt_id="LIVE-EMBED"
    )
    first_seconds = time.perf_counter() - started_at
    # Once loaded, the same three texts again: the time a real batch costs.
    started_at = time.perf_counter()
    await gateway.embed([WAREHOUSE_TEXT, SIMILAR_TEXT, UNRELATED_TEXT], prompt_id="LIVE-EMBED")
    loaded_seconds = time.perf_counter() - started_at

    similar_score = cosine_similarity(warehouse_vector, similar_vector)
    unrelated_score = cosine_similarity(warehouse_vector, unrelated_vector)
    print(
        f"\n{settings.vre_embed_model}: 3 vectors of {len(warehouse_vector)}; "
        f"first call {first_seconds:.1f} s (load, and download on a first run), "
        f"then {loaded_seconds:.2f} s; similar {similar_score:.3f}, "
        f"unrelated {unrelated_score:.3f}"
    )
    assert len(warehouse_vector) == BGE_SMALL_DIMENSIONS
    assert similar_score > unrelated_score
    assert (settings.embed_cache_dir).is_dir()
