"""Stage 0 — the LM is a vending machine.

One non-streamed POST to /v1/chat/completions. No state is kept anywhere: the
`messages` list you hand in IS the model's entire world, and the reply is a
plain dict you can print and stare at. Everything later in this package is
built on exactly this call.

Poke it:
    python -m llmw.agent.llm "name three primes"
    python -m llmw.agent.llm --raw "name three primes"
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import requests

from llmw.config import SERVE_PORT
from llmw.tokens import get_api_token

DEFAULT_TIMEOUT = 120.0

DATA_PLANE_HINT = (
    "no model is being served at {base} — start one with `llmw use <repo>` "
    "(`llmw list` shows what is downloaded, `llmw status` what is running)"
)


class DataPlaneDown(RuntimeError):
    """The serving port is not answering, or is answering with a refusal.

    Its own type: a stack of `requests` internals is not an error message, and
    "the agent is offline" is a thing the user fixes in one command. Every call
    in this module raises this instead of leaking a transport exception.
    """


def _unreachable(base: str, exc: Exception) -> DataPlaneDown:
    if isinstance(exc, requests.ConnectionError):
        return DataPlaneDown(DATA_PLANE_HINT.format(base=base))
    if isinstance(exc, requests.Timeout):
        return DataPlaneDown(f"{base} accepted the connection but did not answer in time")
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        return DataPlaneDown(f"{base} rejected our token — `llmw token show` to check it")
    return DataPlaneDown(f"{base} answered with an error: {exc}")


def base_url() -> str:
    """Where the data plane listens. LLMW_AGENT_BASE overrides for remote rigs."""
    return os.environ.get("LLMW_AGENT_BASE", f"http://127.0.0.1:{SERVE_PORT}").rstrip("/")


def api_token() -> str:
    return os.environ.get("LLMW_AGENT_TOKEN") or get_api_token()


def served_model(base: str | None = None, token: str | None = None) -> str:
    """Ask the server what it is serving. vLLM wants the exact id back in the
    request, and hardcoding a repo name here would rot on the next `llmw use`."""
    base = base or base_url()
    try:
        r = requests.get(
            f"{base}/v1/models",
            headers={"Authorization": f"Bearer {token or api_token()}"},
            timeout=10,
        )
        r.raise_for_status()
    except requests.RequestException as exc:
        raise _unreachable(base, exc) from exc
    data = r.json().get("data") or []
    if not data:
        raise DataPlaneDown(DATA_PLANE_HINT.format(base=base))
    return data[0]["id"]


def build_body(
    messages: list[dict[str, Any]],
    model: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    think: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The whole request, as data. Kept separate from the POST so tests and the
    later stages can inspect or extend it without touching the network."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if not think:
        # Qwen3 family reads this chat-template kwarg; others ignore it.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        # Stage 1. Sending schemas is the whole difference between a chatbot and
        # an agent: the model may now answer with a *request to act* instead of
        # prose. "auto" leaves the choice to it — that choice is the loop's fork.
        body["tools"] = tools
        body["tool_choice"] = "auto"
    return body


def post_chat(body: dict[str, Any], *, base: str | None = None,
              token: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """The raw call. Returns the response JSON untouched — the point of stage 0
    is to see the envelope (choices, finish_reason, usage), not a cleaned string."""
    base = base or base_url()
    try:
        r = requests.post(
            f"{base}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token or api_token()}",
                     "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
        r.raise_for_status()
    except requests.RequestException as exc:
        # Mid-run too: a model that is stopped while the agent is thinking must
        # end the run with the same sentence it would have started it with.
        raise _unreachable(base, exc) from exc
    return r.json()


def complete(messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    """Convenience: resolve the model, build the body, POST it."""
    base = kwargs.pop("base", None) or base_url()
    token = kwargs.pop("token", None) or api_token()
    model = kwargs.pop("model", None) or served_model(base, token)
    timeout = kwargs.pop("timeout", DEFAULT_TIMEOUT)
    return post_chat(build_body(messages, model, **kwargs),
                     base=base, token=token, timeout=timeout)


def first_message(response: dict[str, Any]) -> dict[str, Any]:
    """choices[0].message — the only part of the envelope later stages need."""
    return response["choices"][0]["message"]


def _main(argv: list[str]) -> int:
    raw = "--raw" in argv
    args = [a for a in argv if a != "--raw"]
    if not args:
        print(__doc__)
        return 2
    response = complete([{"role": "user", "content": " ".join(args)}])
    if raw:
        print(json.dumps(response, indent=2))
    else:
        print(first_message(response).get("content", ""))
        usage = response.get("usage", {})
        print(f"\n[{response.get('model')}] "
              f"prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
              f"finish={response['choices'][0].get('finish_reason')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
