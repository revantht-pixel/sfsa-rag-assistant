"""The API loads the model and the index at start-up when asked to, and survives if that fails."""

import logging
import threading

import pytest
import requests
from fastapi.testclient import TestClient

import pipeline_fakes
from sfsa_rag_assistant import api, warm_up


def make_app(**overrides):
    cfg = pipeline_fakes.api_settings().model_copy(update=overrides)
    return api.create_app(cfg, verifier=pipeline_fakes.FakeVerifier(), workflow=lambda **_: {"response": "x"})


def wait_for_warm_up():
    for thread in threading.enumerate():
        if thread.name == "warm-up":
            thread.join(timeout=10)


def test_off_by_default(monkeypatch):
    monkeypatch.setattr(warm_up, "warm_up", lambda cfg: pytest.fail("should not run"))
    with TestClient(make_app()) as client:
        wait_for_warm_up()
        assert client.get("/health").status_code == 200


def test_the_api_answers_while_it_warms_up(monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def slow(cfg):
        started.set()
        release.wait(10)

    monkeypatch.setattr(warm_up, "warm_up", slow)
    with TestClient(make_app(warm_up_on_start=True)) as client:
        assert started.wait(5)
        assert client.get("/health").status_code == 200
        release.set()
        wait_for_warm_up()


def test_a_failed_warm_up_is_logged_without_details_and_the_api_stays_up(monkeypatch, caplog):
    def broken(cfg):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(warm_up, "warm_up", broken)
    with caplog.at_level(logging.INFO), TestClient(make_app(warm_up_on_start=True)) as client:
        wait_for_warm_up()
        assert client.get("/health").status_code == 200
    assert "warm-up failed error=RuntimeError" in caplog.text
    assert "internal detail" not in caplog.text


def test_it_waits_for_ollama_then_loads_the_configured_model(monkeypatch):
    posts = []

    class Loaded:
        def raise_for_status(self):
            pass

    def post(url, json, timeout):
        posts.append((url, json))
        if len(posts) < 3:
            raise requests.ConnectionError()
        return Loaded()

    monkeypatch.setattr(warm_up.requests, "post", post)
    monkeypatch.setattr(warm_up, "RETRY_SECONDS", 0)
    cfg = pipeline_fakes.api_settings().model_copy(update={"ollama_model": "some-model"})
    warm_up.load_language_model(cfg)

    assert len(posts) == 3
    assert posts[-1] == (f"{cfg.ollama_base_url}/api/generate", {"model": "some-model"})


def test_the_index_is_loaded_with_the_retriever_questions_use(fake_pipeline):
    retrieve = pipeline_fakes.node_module("retrieve_context")
    retrieve.clear_retriever_cache()
    try:
        warm_up.load_search_index()
        assert len(retrieve._retrievers) == 1
    finally:
        retrieve.clear_retriever_cache()
