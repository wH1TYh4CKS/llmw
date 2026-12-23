"""The README's GPU-free demo (tools/plan_demo.py) must keep working."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent / "tools" / "plan_demo.py"


def _load():
    spec = importlib.util.spec_from_file_location("plan_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_prints_a_plan_on_the_nvlink_pair(capsys, monkeypatch):
    demo = _load()
    monkeypatch.setattr("sys.argv", ["plan_demo.py", "29"])
    assert demo.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["env"]["CUDA_VISIBLE_DEVICES"] == "0,2"
    assert "--tensor-parallel-size" in plan["args"]


def test_large_model_uses_both_pairs(capsys, monkeypatch):
    demo = _load()
    monkeypatch.setattr("sys.argv", ["plan_demo.py", "57"])
    assert demo.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["env"]["CUDA_VISIBLE_DEVICES"] == "0,2,1,3"
