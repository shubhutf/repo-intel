"""LLM client tests. No real network: httpx.MockTransport plays the provider."""

import json

import httpx
import pytest

from repo_intel.llm import LLMClient, LLMConfig, LLMError, load_config

CONFIG = LLMConfig(base_url="https://llm.example/v1/", model="test-model", api_key="secret-key")


def reply(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def make_client(responses, max_retries=2):
    """A client whose 'server' answers with the given responses, in order."""
    requests, waits = [], []
    answers = iter(responses)

    def handler(request):
        requests.append(request)
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = LLMClient(
        CONFIG, max_retries=max_retries, transport=httpx.MockTransport(handler), sleep=waits.append
    )
    return client, requests, waits


def test_chat_sends_model_key_and_messages():
    client, requests, _ = make_client([reply("hello")])
    messages = [{"role": "user", "content": "hi"}]

    assert client.chat(messages, json_mode=True) == "hello"

    request = requests[0]
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["messages"] == messages
    assert body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}


def test_rate_limit_waits_as_told_then_retries():
    client, requests, waits = make_client(
        [httpx.Response(429, headers={"retry-after": "7"}), reply("ok")]
    )
    assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert len(requests) == 2
    assert waits == [7.0]


def test_server_errors_and_timeouts_back_off_then_give_up():
    client, requests, waits = make_client(
        [httpx.Response(503), httpx.ReadTimeout("slow"), httpx.Response(503)], max_retries=2
    )
    with pytest.raises(LLMError, match="Gave up after 3 attempts"):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(requests) == 3
    assert waits == [1.0, 2.0]  # 1 s, then 2 s: exponential backoff


def test_bad_request_fails_at_once_without_retrying():
    client, requests, waits = make_client([httpx.Response(401, text="bad key")])
    with pytest.raises(LLMError, match="HTTP 401"):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(requests) == 1
    assert waits == []


def test_strange_response_is_a_clear_error():
    client, _, _ = make_client([httpx.Response(200, json={"error": "nope"})])
    with pytest.raises(LLMError, match="Unexpected response"):
        client.chat([{"role": "user", "content": "hi"}])


def test_list_models():
    client, _, _ = make_client(
        [httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})]
    )
    assert client.list_models() == ["model-a", "model-b"]


def test_load_config_needs_key_and_model(monkeypatch, tmp_path):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    missing = tmp_path / "missing.env"
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        load_config(missing)

    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=abc123\nLLM_MODEL=some-model\n")
    config = load_config(env_file)
    assert (config.model, config.api_key) == ("some-model", "abc123")
    assert "generativelanguage.googleapis.com" in config.base_url  # Gemini by default
    assert "abc123" not in repr(config)  # the key never leaks into logs
    for name in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)  # load_dotenv set them for real
