"""
Load everything a question needs before the first member asks one.

The language model and the search index are otherwise loaded by the first question
after a restart, which then takes about two minutes. Nothing here involves a
member's text, and a failure only means the first question is slow, as before.
"""

import time

import requests

from .app_config import Settings

OLLAMA_WAIT_SECONDS = 120       # Ollama may still be starting when the API does
RETRY_SECONDS = 3
LOAD_TIMEOUT_SECONDS = 300      # reading the model from a cold disk is slow


def load_search_index() -> None:
    """Build the shared retriever and run one search, so the embedding model is on the GPU."""
    from .nodes.retrieve_context import retrieve_context

    result = retrieve_context({"user_query": "steel casting"})
    if result.get("error"):
        raise RuntimeError("the search index did not load")


def load_language_model(cfg: Settings) -> None:
    """Ask Ollama to load the model; a request with no prompt loads it and generates nothing."""
    deadline = time.monotonic() + OLLAMA_WAIT_SECONDS
    while True:
        try:
            response = requests.post(f"{cfg.ollama_base_url}/api/generate", json={"model": cfg.ollama_model},
                                     timeout=LOAD_TIMEOUT_SECONDS)
            response.raise_for_status()
            return
        except requests.ConnectionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(RETRY_SECONDS)


def warm_up(cfg: Settings) -> None:
    from . import graph  # noqa: F401 -- the pipeline's own imports take seconds too

    load_search_index()
    load_language_model(cfg)
