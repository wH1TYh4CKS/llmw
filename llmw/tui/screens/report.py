"""REPORT — render the current snapshot as text and save it.

Written under `config.DATA_DIR/reports`, not a hardcoded `~/llm_workflow/…`:
the data root is overridable via `LLMW_DATA`, and a report that ignores it ends
up somewhere the rest of the install cannot see.
"""
from __future__ import annotations

import time
from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from llmw.config import DATA_DIR
from llmw.tui.models import GpuSnapshot, GpuStatic, ServingState
from llmw.tui.screens.dashboard import card_label, proc_rows, serving_text


def report_text(snapshot: GpuSnapshot | None, statics: tuple[GpuStatic, ...],
                serving: ServingState | None, when: float | None = None) -> str:
    """Plain text, no ANSI: this is meant to be pasted into an issue."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when or time.time()))
    peers = {s.index: s.nvlink_peers for s in statics}
    lines = [f"llmw report {stamp}", serving_text(serving), ""]
    if snapshot is None:
        lines.append("no GPU snapshot")
        return "\n".join(lines) + "\n"
    for card in snapshot.gpus:
        label = card_label(card.index, card.name)
        if card.error:
            lines.append(f"#{card.index} {label}: unreachable — {card.error}")
            continue
        nvlink = ",".join(str(p) for p in peers.get(card.index, ()))
        lines.append(
            f"#{card.index} {label:<14} util={card.gpu_util_pct}% "
            f"vram={card.vram_used_gb}/{card.vram_total_gb}GB temp={card.temp_c}C "
            f"power={card.power_w}/{card.power_limit_w}W fan={card.fan_pct}% "
            f"nvlink={nvlink or '-'}"
        )
    lines.append("")
    lines.append("processes:")
    rows = proc_rows(snapshot, serving.pid if serving else None)
    if not rows:
        lines.append("  (none)")
    for pid, vram, gpus, owner in rows:
        lines.append(f"  pid={pid:<8} {vram:>12}  gpus={gpus}  {owner}")
    return "\n".join(lines) + "\n"


def report_dir() -> Path:
    path = Path(DATA_DIR) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_report(text: str, when: float | None = None) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(when or time.time()))
    path = report_dir() / f"report-{stamp}.txt"
    path.write_text(text, encoding="utf-8")
    return path


class ReportScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss_none", "close"),
        Binding("s", "save", "save"),
    ]
    DEFAULT_CSS = """
    ReportScreen { align: center middle; }
    #report-box { width: 90%; height: 80%; border: round $primary 55%; background: $surface; }
    #report-body { padding: 0 1; height: 1fr; }
    #report-status { padding: 0 1; height: auto; color: $text-muted; }
    """

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        with Vertical(id="report-box"):
            yield Static(self.text, id="report-body")
            yield Static("s save · esc close", id="report-status")

    def action_save(self) -> None:
        try:
            path = save_report(self.text)
        except OSError as exc:  # a full or read-only disk must not kill the UI
            self.query_one("#report-status", Static).update(f"could not save: {exc}")
            return
        self.query_one("#report-status", Static).update(f"saved {path}")

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
