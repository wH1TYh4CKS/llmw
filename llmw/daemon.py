"""Admin daemon — FastAPI control plane (separate from vLLM data plane).

Endpoints (all require Bearer auth except /health):
  GET    /health
  GET    /hw
  GET    /catalog
  GET    /catalog/{repo:path}
  POST   /catalog/pull        {repo, revision?}
  DELETE /catalog/{repo:path}
  GET    /plan?repo=...       (preview vLLM launch args without starting)
  POST   /serve               {repo, overrides?}
  POST   /stop
  GET    /status

The daemon does NOT proxy /v1 — Windows clients talk to vLLM directly on
VLLM_PORT for inference, and only hit the admin port for control.
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from huggingface_hub.utils import HfHubHTTPError
from pydantic import BaseModel, Field

from llmw import autoconfig, catalog, downloader, hardware, hub_search, recover
from llmw.backends import backend_for_engine, get_active_backend, select_engine
from llmw.backends.base import ServerStateUnknown, SubprocessBackend
from llmw.config import ADMIN_PORT, BIND_HOST, SERVE_PORT
from llmw.tokens import get_api_token, mask_text, token_matches

log = logging.getLogger("llmw.daemon")

_security = HTTPBearer(auto_error=True)


def _resolve_backend():
    """Active backend if something is running, else a fresh vLLM backend."""
    return get_active_backend() or backend_for_engine("vllm")


def _auth(creds: HTTPAuthorizationCredentials = Depends(_security)) -> None:
    if creds.scheme.lower() != "bearer" or not token_matches(creds.credentials):
        raise HTTPException(status_code=401, detail="invalid bearer token")


class PullBody(BaseModel):
    repo: str
    revision: str = "main"


class ServeBody(BaseModel):
    repo: str
    revision: str = "main"
    overrides: dict[str, Any] = Field(default_factory=dict)
    wait: bool = True
    timeout_s: float = 600.0


@asynccontextmanager
async def _lifespan(app: FastAPI):
    uvicorn_log = logging.getLogger("uvicorn.error")
    backend = get_active_backend() or backend_for_engine("vllm")
    result = recover.reconcile_on_startup(backend)
    uvicorn_log.info("startup reconcile: %s", result)
    yield


def _model_name(repo: str) -> str:
    """A repo name that cannot be a model folder is a 422, never a 500."""
    try:
        catalog.local_path_for(repo)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return repo


def _plan_llama_cpp(hw_profile, entry, gguf_path, overrides):
    """A refused llama.cpp plan (for example no key on a network address) is a 422 with its text."""
    try:
        return autoconfig.plan_llama_cpp(hw_profile, entry, gguf_path, overrides=overrides)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _download(repo: str, revision: str):
    """A repo the Hub does not give out is a 4xx with one line, never a 500."""
    try:
        return downloader.ensure_downloaded(repo, revision)
    except HfHubHTTPError as exc:
        raise HTTPException(*downloader.hub_error(exc, repo)) from exc


def _resolve_gguf(snapshot_dir: str, quant: str | None) -> Path:
    """A quant that matches no file, or more than one, is a 422 with its text."""
    try:
        return catalog.resolve_gguf(snapshot_dir, quant)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _backend(engine: str, runtime: str):
    """An unknown engine or runtime is a 422 with its text."""
    try:
        return backend_for_engine(engine, runtime=runtime)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _parse_overrides(raw: str) -> dict[str, Any]:
    """Decode the `overrides` query string; a malformed value is a 400."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(400, f"overrides is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(400, "overrides must be a JSON object")
    return parsed


def build_app() -> FastAPI:
    app = FastAPI(title="llmw admin", version="0.1.0", lifespan=_lifespan)

    @app.exception_handler(hardware.NoCard)
    async def no_card(request: Request, exc: hardware.NoCard) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(ServerStateUnknown)
    async def state_unknown(request: Request, exc: ServerStateUnknown) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/hw", dependencies=[Depends(_auth)])
    async def hw() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(lambda: hardware.detect().to_dict())
        except Exception as exc:
            raise HTTPException(503, f"No NVIDIA card can be read: {exc}") from exc

    @app.get("/gpu", dependencies=[Depends(_auth)])
    async def gpu_snapshot() -> dict[str, Any]:
        return await asyncio.to_thread(hardware.snapshot)

    @app.get("/vllm/metrics", dependencies=[Depends(_auth)])
    async def vllm_metrics() -> dict[str, Any]:
        backend = _resolve_backend()
        return await asyncio.to_thread(backend.metrics)

    @app.get("/catalog", dependencies=[Depends(_auth)])
    async def list_catalog() -> dict[str, Any]:
        entries = await asyncio.to_thread(catalog.refresh_all)
        # `downloaded` is composed here, not stored on ModelEntry: to_dict() is
        # also the on-disk catalog.json format, so a disk-state boolean would be
        # cached and go stale. local_path is not a substitute — refresh_entry
        # sets it whenever the directory merely exists, so an aborted pull would
        # report downloaded=True.
        return {"models": [{**e.to_dict(), "downloaded": catalog.is_downloaded(e.repo)} for e in entries]}

    @app.get("/catalog/{repo:path}", dependencies=[Depends(_auth)])
    def get_one(repo: str) -> dict[str, Any]:
        entry = catalog.get(repo)
        if entry is None:
            raise HTTPException(404, f"unknown repo {repo}")
        return entry.to_dict()

    @app.post("/catalog/pull", dependencies=[Depends(_auth)])
    async def pull(body: PullBody) -> dict[str, Any]:
        _model_name(body.repo)
        loop = asyncio.get_event_loop()
        entry = await loop.run_in_executor(None, _download, body.repo, body.revision)
        return entry.to_dict()

    @app.get("/search", dependencies=[Depends(_auth)])
    def hub_search_endpoint(
        q: str, limit: int = 20, sort: str = "downloads",
        quant: str | None = None, include_gguf: bool = False,
        fit: bool = False, no_enrich: bool = False,
        include_incompatible: bool = False,
    ) -> dict[str, Any]:
        hw_dict, hw_error = None, None
        if not no_enrich:
            try:
                hw_dict = hardware.require().to_dict()
            except hardware.NoCard as exc:
                if fit:  # nothing to filter on
                    raise
                hw_error = str(exc)
        results, meta = hub_search.search(
            q, limit=limit, sort=sort, quant=quant, include_gguf=include_gguf,
            enrich=not no_enrich, fit_only=fit, hw=hw_dict,
            include_incompatible=include_incompatible,
        )
        from llmw.config import FIT_VRAM_FRACTION
        total_vram = sum(g["vram_total_gb"] for g in hw_dict["gpus"]) if hw_dict else None
        return {
            "results": results, "query": q,
            "hw_total_vram_gb": total_vram,
            "hw_budget_gb": (total_vram * FIT_VRAM_FRACTION) if total_vram else None,
            "fit_fraction": FIT_VRAM_FRACTION if hw_dict else None,
            "compat_meta": meta,
            "hw_error": hw_error,
        }

    @app.delete("/catalog/{repo:path}", dependencies=[Depends(_auth)])
    def delete(repo: str) -> dict[str, Any]:
        removed = catalog.remove(repo)
        return {"removed": removed, "repo": repo}

    @app.get("/plan", dependencies=[Depends(_auth)])
    async def plan(repo: str, overrides: str = "") -> dict[str, Any]:
        ov = _parse_overrides(overrides)
        entry = await asyncio.to_thread(catalog.refresh_entry, repo, False)  # a plan writes nothing
        if entry is None:
            entry = await asyncio.to_thread(catalog.get, repo, True)
        if entry is None:
            raise HTTPException(404, f"unknown repo {repo}; pull it first")
        hw_profile = await asyncio.to_thread(hardware.require)
        ov.setdefault("api_key", get_api_token())
        engine = select_engine(entry, ov.get("engine"))
        if engine == "llama-cpp":
            gguf_path = _resolve_gguf(entry.local_path or repo, ov.get("quant"))
            launch = _plan_llama_cpp(hw_profile, entry, gguf_path, ov)
        else:
            launch = autoconfig.plan(hw_profile, entry, overrides=ov)
        return {"engine": engine, **launch.to_dict()}

    @app.post("/serve", dependencies=[Depends(_auth)])
    async def serve(body: ServeBody) -> dict[str, Any]:
        _model_name(body.repo)
        await asyncio.to_thread(hardware.require, True)  # before any download
        entry = catalog.get(body.repo)
        if entry is None or not catalog.is_downloaded(body.repo):
            entry = await asyncio.to_thread(_download, body.repo, body.revision)
        entry = await asyncio.to_thread(catalog.refresh_entry, body.repo) or entry
        hw_profile = await asyncio.to_thread(hardware.require, True)
        overrides = dict(body.overrides)
        overrides.setdefault("api_key", get_api_token())
        engine = select_engine(entry, overrides.get("engine"))
        backend = _backend(
            engine, runtime=overrides.get("runtime") or (entry.runtime or "python")
        )
        if engine == "llama-cpp":
            gguf_path = _resolve_gguf(entry.local_path or body.repo, overrides.get("quant"))
            launch = _plan_llama_cpp(hw_profile, entry, gguf_path, overrides)
        else:
            launch = autoconfig.plan(hw_profile, entry, overrides=overrides)
        state = await asyncio.to_thread(
            backend.start, entry.repo, launch.args, port=SERVE_PORT,
            env_extra=launch.env, binary=launch.binary,
        )
        await asyncio.to_thread(catalog.touch_last_used, entry.repo, launch.args)
        healthy = None
        if body.wait:
            healthy = await asyncio.to_thread(backend.wait_healthy, state.port, body.timeout_s)
        return {
            "state": state.to_dict(),
            "plan": {"engine": engine, **launch.to_dict()},
            "healthy": healthy,
        }

    @app.post("/stop", dependencies=[Depends(_auth)])
    async def stop() -> dict[str, Any]:
        backend = _resolve_backend()
        stopped = await asyncio.to_thread(backend.stop)
        left = await asyncio.to_thread(SubprocessBackend.clear_dead_state)
        return {"stopped": stopped, **({"not_cleared": left} if left else {})}

    @app.get("/logs/tail", dependencies=[Depends(_auth)])
    def logs_tail(which: str = "daemon", lines: int = Query(30, ge=1)) -> dict[str, Any]:
        from llmw.config import LOG_DIR
        if which == "daemon":
            pattern = "daemon-*.log"
        else:
            backend = get_active_backend()
            pattern = (f"{backend.engine}-*.log" if backend else "vllm-*.log")
        candidates = sorted(Path(LOG_DIR).glob(pattern))
        if not candidates:
            return {"which": which, "path": None, "lines": []}
        latest = candidates[-1]
        try:
            text = latest.read_text("utf-8", errors="replace")
        except OSError:
            return {"which": which, "path": str(latest), "lines": []}
        # tqdm uses \r — split on both newlines and carriage returns so we see live progress.
        chunks = [c for c in mask_text(text).replace("\r", "\n").split("\n") if c.strip()]
        chunks = chunks[-lines:]
        return {"which": which, "path": str(latest), "lines": chunks}

    @app.get("/progress", dependencies=[Depends(_auth)])
    def progress(repo: str) -> dict[str, Any]:
        _model_name(repo)
        from llmw.config import MODELS_DIR
        safe = repo.replace("/", "__")
        d = Path(MODELS_DIR) / safe
        if not d.is_dir():
            return {"repo": repo, "exists": False, "size_gb": 0, "files": 0}
        total = 0
        files = 0
        for p in d.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
                    files += 1
            except OSError:
                continue
        return {
            "repo": repo,
            "exists": True,
            "size_gb": round(total / (1024 ** 3), 2),
            "files": files,
        }

    @app.get("/client/{name}", dependencies=[Depends(_auth)])
    def client_file(name: str) -> FileResponse:
        allowed = {"llmw.ps1", "COMMANDS.md", "README.md"}
        if name not in allowed:
            raise HTTPException(404, f"not a client file: {name}")
        root = Path(__file__).resolve().parent.parent / "windows"
        path = root / name
        if not path.exists():
            raise HTTPException(404, f"missing {path}")
        return FileResponse(path, media_type="text/plain", filename=name)

    @app.get("/status", dependencies=[Depends(_auth)])
    async def status() -> dict[str, Any]:
        backend = _resolve_backend()
        s = await asyncio.to_thread(backend.status)
        s["admin_port"] = ADMIN_PORT
        s["serve_port"] = SERVE_PORT
        return s

    return app


def run(host: str = BIND_HOST, port: int = ADMIN_PORT) -> None:
    # Auto-reap dead vLLM children so they don't linger as zombies.
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    uvicorn.run(build_app(), host=host, port=port, log_level="info", access_log=False)


if __name__ == "__main__":
    run()
