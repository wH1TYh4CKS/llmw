"""Thin HTTP client for the admin daemon. Used by the CLI when daemon is up."""
from __future__ import annotations

import json
from typing import Any

import requests

from llmw.config import ADMIN_PORT
from llmw.tokens import get_api_token


class AdminClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, timeout: float = 60.0):
        self.base_url = (base_url or f"http://127.0.0.1:{ADMIN_PORT}").rstrip("/")
        self._token = token
        self.timeout = timeout

    @property
    def token(self) -> str:  # read on first use: asking whether the daemon is up creates no key
        self._token = self._token or get_api_token()
        return self._token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def is_up(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=2)
            return r.ok
        except requests.RequestException:
            return False

    def _get(self, path: str, **kwargs: Any) -> Any:
        timeout = kwargs.pop("timeout", self.timeout)
        r = requests.get(f"{self.base_url}{path}", headers=self._headers(), timeout=timeout, **kwargs)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict[str, Any], timeout: float | None = None) -> Any:
        r = requests.post(
            f"{self.base_url}{path}", headers=self._headers(),
            json=body, timeout=timeout or self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def _delete(self, path: str) -> Any:
        r = requests.delete(f"{self.base_url}{path}", headers=self._headers(), timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def hw(self) -> dict[str, Any]:
        return self._get("/hw")

    def gpu(self, timeout: float = 10.0) -> dict[str, Any]:
        return self._get("/gpu", timeout=timeout)

    def vllm_metrics(self) -> dict[str, Any]:
        return self._get("/vllm/metrics", timeout=10)

    def list_catalog(self, timeout: float | None = None) -> dict[str, Any]:
        return self._get("/catalog", timeout=timeout or self.timeout)

    def search(
        self, query: str, limit: int = 20, sort: str = "downloads",
        quant: str | None = None, include_gguf: bool = False,
        fit: bool = False, no_enrich: bool = False,
        include_incompatible: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "q": query, "limit": limit, "sort": sort,
            "include_gguf": include_gguf, "fit": fit, "no_enrich": no_enrich,
            "include_incompatible": include_incompatible,
        }
        if quant:
            params["quant"] = quant
        return self._get("/search", params=params, timeout=120)

    def pull(self, repo: str, revision: str = "main") -> dict[str, Any]:
        return self._post("/catalog/pull", {"repo": repo, "revision": revision}, timeout=3600)

    def remove(self, repo: str) -> dict[str, Any]:
        return self._delete(f"/catalog/{repo}")

    def plan(self, repo: str, overrides: dict[str, Any] | None = None,
             timeout: float | None = None) -> dict[str, Any]:
        params = {"repo": repo}
        if overrides:
            params["overrides"] = json.dumps(overrides)
        return self._get("/plan", params=params, timeout=timeout or self.timeout)

    def serve(
        self, repo: str, overrides: dict[str, Any] | None = None, wait: bool = True,
        timeout_s: float = 600.0, http_timeout: float | None = None,
    ) -> dict[str, Any]:
        """`timeout_s` is the server-side wait; `http_timeout` is ours.

        They are separate knobs: with wait=false the caller polls /status itself
        and wants a short HTTP timeout regardless of the server-side budget.
        """
        return self._post(
            "/serve",
            {"repo": repo, "overrides": overrides or {}, "wait": wait, "timeout_s": timeout_s},
            timeout=http_timeout if http_timeout is not None else timeout_s + 30,
        )

    def stop(self, timeout: float | None = None) -> dict[str, Any]:
        # Must exceed the backend's own 30 s SIGTERM deadline, or a client
        # timeout fires exactly as the stop succeeds and reports a false failure.
        return self._post("/stop", {}, timeout=timeout)

    def status(self, timeout: float | None = None) -> dict[str, Any]:
        return self._get("/status", timeout=timeout or self.timeout)
