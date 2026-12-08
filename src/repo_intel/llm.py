"""A small client for chat LLMs that speak the OpenAI-compatible API.

Gemini, Groq and many other providers accept the same request format, so the
provider is just three settings in .env: LLM_BASE_URL, LLM_MODEL, LLM_API_KEY.
Switching provider means editing .env, not code.

We send plain HTTP requests (httpx) instead of using a provider's SDK, so there
is no hidden code between us and the API.
"""

import logging
import os
import time
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Worth retrying: 429 = "too many requests, slow down", 5xx = the server had a problem.
# Anything else (400 bad request, 401 wrong key, 404 unknown model) will fail again.
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_WAIT_SECONDS = 60.0


class LLMError(RuntimeError):
    """The LLM call failed and retrying won't help (or retries ran out)."""


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)  # so the key never shows up in prints or logs


def load_config(env_file: str = ".env") -> LLMConfig:
    """Read the provider settings from .env (or real environment variables)."""
    load_dotenv(env_file)
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    if not api_key or not model:
        raise LLMError("Set LLM_API_KEY and LLM_MODEL in .env (see .env.example).")
    base_url = os.environ.get("LLM_BASE_URL", GEMINI_BASE_URL)
    return LLMConfig(base_url=base_url, model=model, api_key=api_key)


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        timeout: float = 120.0,
        max_retries: int = 4,
        transport: httpx.BaseTransport | None = None,  # tests pass a fake network here
        sleep=time.sleep,  # tests pass a fake sleep so they don't really wait
    ):
        self.config = config
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float = 0.0) -> str:
        """Send a conversation, return the model's reply text.

        temperature=0 makes answers as repeatable as possible, which the eval needs.
        json_mode asks the provider to return valid JSON only.
        """
        body = {"model": self.config.model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        response = self._request("POST", "chat/completions", body)
        try:
            return response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError(f"Unexpected response: {response.text[:300]}") from error

    def chat_with_tools(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto",
                        temperature: float = 0.0) -> dict:
        """Send a conversation plus the tools the model may ask for. Returns the model's whole
        message: either text ("content") or requests to run tools ("tool_calls"). Append it to
        `messages` unchanged: Gemini puts a signature in it that must come back on the next call.
        tool_choice="none" forbids tool calls (used to make the agent answer when out of steps)."""
        body = {"model": self.config.model, "messages": messages, "tools": tools, "tool_choice": tool_choice,
                "temperature": temperature}
        response = self._request("POST", "chat/completions", body)
        try:
            message = response.json()["choices"][0]["message"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError(f"Unexpected response: {response.text[:300]}") from error
        if not isinstance(message, dict):
            raise LLMError(f"Unexpected response: {response.text[:300]}")
        return message

    def list_models(self) -> list[str]:
        """Model ids this key can use (handy to find the exact model name)."""
        response = self._request("GET", "models")
        return [model["id"] for model in response.json()["data"]]

    def _request(self, method: str, path: str, body: dict | None = None) -> httpx.Response:
        """Send one request, retrying on rate limits, server errors and network errors."""
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                response = self._http.request(method, path, json=body)
            except httpx.TransportError as error:  # timeout, connection dropped, DNS...
                problem = f"network error ({type(error).__name__})"
            else:
                if response.status_code < 400:
                    return response
                if response.status_code not in RETRY_STATUSES:
                    raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
                problem = f"HTTP {response.status_code}"
                retry_after = response.headers.get("retry-after")

            if attempt == self.max_retries:
                raise LLMError(f"Gave up after {attempt + 1} attempts, last: {problem}")
            wait = _wait_seconds(retry_after, attempt)
            logger.warning("LLM call failed (%s), retrying in %.0f s", problem, wait)
            self._sleep(wait)
        raise AssertionError("unreachable")


def _wait_seconds(retry_after: str | None, attempt: int) -> float:
    """Use the server's Retry-After if it gave one, else wait 1, 2, 4, 8... seconds."""
    if retry_after is not None:
        try:
            return min(float(retry_after), MAX_WAIT_SECONDS)
        except ValueError:
            pass  # it can also be a date; then just back off normally
    return min(2.0**attempt, MAX_WAIT_SECONDS)
