"""The embedding model that runs on this machine, behind LangChain's interface.

CONCEPT: local-embeddings (D-69). fastembed runs BAAI/bge-small-en-v1.5 with
ONNX Runtime, on the CPU, inside this Python process: no key, no quota, no
vendor. "This machine" is whatever machine runs the project: a laptop while
developing, someone's laptop after a clone, the server once deployed.

The first use on a machine downloads the model (about 67 MB) from Hugging
Face into data/models/ (decision 2), once; later uses load it from there.
One model is loaded per process, on first use (decision 4): loading takes a
moment and the model holds no run data, so every gateway shares it.

Embedding is CPU work, so the asynchronous methods run it in a worker thread:
while the CPU embeds, the event loop keeps serving the other branches.
"""

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

# One loaded model per model name and folder, shared by the whole process.
_shared_local_embeddings: dict[tuple[str, Path], "LocalEmbeddings"] = {}
_shared_local_embeddings_lock = threading.Lock()


def load_fastembed_model(model_name: str, cache_dir: Path) -> Any:
    """Load a fastembed model, downloading it into cache_dir the first time.

    fastembed is imported here, not at the top, so importing the gateway (as
    every scripted test does) never loads ONNX Runtime.
    """
    from fastembed import TextEmbedding

    cache_dir.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))


class LocalEmbeddings(Embeddings):
    """A fastembed model behind LangChain's Embeddings interface.

    load_model is the loader, replaced by a fake in tests so they never
    download or run the real model.
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        load_model: Callable[[str, Path], Any] = load_fastembed_model,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._load_model = load_model
        self._loaded_model: Any = None
        # Two branches embedding at the same moment must not load it twice.
        self._load_lock = threading.Lock()

    def loaded_model(self) -> Any:
        """The model, loaded on first use and kept for the life of the process."""
        if self._loaded_model is None:
            with self._load_lock:
                if self._loaded_model is None:
                    self._loaded_model = self._load_model(self.model_name, self.cache_dir)
        return self._loaded_model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order, as plain lists of floats.

        Decision 6: chunks, questions, and HyDE passages are all embedded this
        way, with no query instruction. fastembed returns numpy arrays; FAISS
        and the JSON trace want plain numbers. The gateway has already cut the
        texts into batches (VRE_EMBED_BATCH_SIZE), so fastembed takes each
        batch whole.
        """
        if not texts:
            return []
        vectors = self.loaded_model().embed(texts, batch_size=len(texts))
        return [[float(number) for number in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """embed_documents in a worker thread, so the event loop keeps moving (decision 4)."""
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)


def shared_local_embeddings(model_name: str, cache_dir: Path) -> LocalEmbeddings:
    """The process's one LocalEmbeddings for this model and folder (decision 4)."""
    registry_key = (model_name, cache_dir)
    with _shared_local_embeddings_lock:
        if registry_key not in _shared_local_embeddings:
            _shared_local_embeddings[registry_key] = LocalEmbeddings(model_name, cache_dir)
        return _shared_local_embeddings[registry_key]
