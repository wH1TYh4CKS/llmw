"""A whole llmw install inside tmp_path with a stand-in for the model server.

No GPU, no model, no real server: `subprocess.Popen` is swapped so the command
llmw builds is recorded and then a tiny script runs instead. The script writes
the arguments and the key variables it received to a file and sleeps. Ports and
folders are private to the test; nothing under the real data folder is touched.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from llmw import autoconfig, catalog, cli, daemon, tokens
from llmw.backends import base
from llmw.catalog import ModelEntry
from llmw.hardware import GPUInfo, HardwareProfile

KEY = "sk-llmw-made-up-key-0123456789"

STANDIN = '''
import json, os, sys, time
env = {k: os.environ[k] for k in ("VLLM_API_KEY", "LLAMA_API_KEY") if k in os.environ}
with open(os.environ["STANDIN_OUT"], "w") as f:
    json.dump({"argv": sys.argv[1:], "env": env}, f)
time.sleep(60)
'''


def hardware() -> HardwareProfile:
    gpus = [GPUInfo(i, "RTX 3090", f"u{i}", 24.0, 23.0, (8, 6), []) for i in range(2)]
    return HardwareProfile(gpus, "580", "12.9", 16, 64.0, 50.0)


class Stack:
    def __init__(self, monkeypatch, tmp_path: Path) -> None:
        self.root = tmp_path
        self.data = tmp_path / "data"
        self.models = self.data / "models"
        self.logs = self.data / "logs"
        self.run = self.data / "run"
        for d in (self.models, self.logs, self.run):
            d.mkdir(parents=True)
        self.catalog_file = self.data / "catalog.json"
        self.active_file = self.run / "active.json"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        mp = monkeypatch
        for mod in ("llmw.config",):
            mp.setattr(f"{mod}.DATA_DIR", self.data)
            mp.setattr(f"{mod}.MODELS_DIR", self.models)
            mp.setattr(f"{mod}.LOG_DIR", self.logs)
            mp.setattr(f"{mod}.RUN_DIR", self.run)
        mp.setattr(catalog, "CATALOG_PATH", self.catalog_file)
        mp.setattr(catalog, "MODELS_DIR", self.models)
        mp.setattr(base, "ACTIVE_FILE", self.active_file)
        mp.setattr(base, "LOG_DIR", self.logs)
        mp.setattr(base, "RUN_DIR", self.run)
        mp.setattr(base, "SERVE_PID_FILE", self.run / "serve.pid")
        for mod in (base, daemon, cli, autoconfig):
            mp.setattr(mod, "SERVE_PORT", self.port, raising=False)
        token_file = self.data / "api_token"
        token_file.write_text(KEY + "\n")
        mp.setattr(tokens, "API_TOKEN_PATH", token_file)
        mp.setattr("llmw.hardware.detect", hardware)
        mp.setattr(cli, "_client", lambda: None)
        self.script = tmp_path / "standin.py"
        self.script.write_text(STANDIN)
        self.out = tmp_path / "standin-out.json"
        mp.setenv("STANDIN_OUT", str(self.out))
        self.started: list[list[str]] = []
        real_popen = subprocess.Popen

        def popen(cmd, *a, **kw):
            self.started.append([str(c) for c in cmd])
            return real_popen([sys.executable, str(self.script), *map(str, cmd)], *a, **kw)

        mp.setattr(base.subprocess, "Popen", popen)
        self.headers = {"Authorization": f"Bearer {KEY}"}
        self.client = TestClient(daemon.build_app(), raise_server_exceptions=False)

    # -- models --
    def vllm_model(self, repo: str = "org/vmodel") -> str:
        path = self.models / repo.replace("/", "__")
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}))
        (path / "model.safetensors").write_bytes(b"x")
        catalog.upsert(ModelEntry(repo=repo, size_gb=1.0, context_length=4096, local_path=str(path)))
        return repo

    def llama_model(self, repo: str = "org/gmodel", runtime: str = "native") -> str:
        path = self.models / repo.replace("/", "__")
        path.mkdir()
        (path / "model.gguf").write_bytes(b"x")
        catalog.upsert(ModelEntry(repo=repo, size_gb=1.0, context_length=4096, local_path=str(path),
                                  runtime=runtime, binary="/bin/true" if runtime == "native" else None))
        return repo

    # -- daemon calls --
    def get(self, path: str, **params):
        return self.client.get(path, params=params, headers=self.headers)

    def serve(self, repo: str):
        return self.client.post("/serve", json={"repo": repo, "wait": False, "overrides": {"host": "127.0.0.1"}},
                                headers=self.headers)

    def stop(self) -> None:
        try:
            self.client.post("/stop", headers=self.headers)
        except Exception:
            pass

    def standin_got(self) -> dict:
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.out.is_file() and self.out.stat().st_size:
                return json.loads(self.out.read_text())
            time.sleep(0.05)
        raise AssertionError("the stand-in server never reported")

    def files(self) -> dict[str, str]:
        return {p.name: p.read_text() for p in (self.catalog_file, self.active_file) if p.is_file()}
