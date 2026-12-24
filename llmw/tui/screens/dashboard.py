"""Dashboard: GPU cards, process table, status banner, log strip.

Every formatter here is a module-level pure function taking DTOs and returning
strings, so the rendering rules are tested without a running app. The widgets
below only place those strings.

`None` telemetry is a first-class case, not an error: NVML refuses power, fan
and clock queries on some cards, and a card whose handle is unreachable arrives
with `error` set and every field None. Both render, neither crashes.
"""
from __future__ import annotations

from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Static

from llmw.config import GPU_LABELS
from llmw.tui.models import GpuCard, GpuSnapshot, GpuStatic, ServingState

NA = "n/a"
PROC_COLUMNS = ("pid", "vram", "gpus", "owner")


# ---------- pure formatters ----------
def card_label(index: int, name: str) -> str:
    """Physical slot name when the rig declares one, else the NVML name
    stripped of its vendor prefix — same rule `llmw monitor` uses."""
    return GPU_LABELS.get(index) or (name or "?").replace("NVIDIA GeForce ", "")


def pct_text(value: int | None) -> str:
    return NA if value is None else f"{value}%"


def vram_text(card: GpuCard) -> str:
    if card.vram_used_gb is None or card.vram_total_gb is None:
        return NA
    return f"{card.vram_used_gb:.1f}/{card.vram_total_gb:.0f} GB"


def temp_text(card: GpuCard) -> str:
    return NA if card.temp_c is None else f"{card.temp_c}°C"


def power_text(card: GpuCard) -> str:
    if card.power_w is None:
        return NA
    if card.power_limit_w is None:
        return f"{card.power_w:.0f}W"
    return f"{card.power_w:.0f}/{card.power_limit_w:.0f}W"


def fan_text(card: GpuCard) -> str:
    return NA if card.fan_pct is None else f"fan {card.fan_pct}%"


def nvlink_text(static: GpuStatic | None) -> str:
    """NVLink peers come only from `/hw`; `/gpu` does not carry them."""
    if static is None or not static.nvlink_peers:
        return ""
    return "NVL↔" + ",".join(str(p) for p in static.nvlink_peers)


def card_lines(card: GpuCard, static: GpuStatic | None = None) -> tuple[str, ...]:
    head = f"#{card.index} {card_label(card.index, card.name)}"
    link = nvlink_text(static)
    if link:
        head = f"{head}  {link}"
    if card.error:
        return (head, f"unreachable: {card.error}")
    return (
        head,
        f"util {pct_text(card.gpu_util_pct):>5}   {vram_text(card)}",
        f"{temp_text(card):>5}   {power_text(card)}   {fan_text(card)}",
    )


def proc_rows(snapshot: GpuSnapshot, serve_pid: int | None = None) -> tuple[tuple[str, ...], ...]:
    """One row per pid, VRAM summed across GPUs, GPUs listed in index order.

    Aggregating by pid is the honest view of a tensor/pipeline-parallel model:
    four per-GPU rows for one process read as four processes.
    """
    totals: dict[int, float] = {}
    gpus: dict[int, list[int]] = {}
    for card in snapshot.gpus:
        for proc in card.procs:
            totals[proc.pid] = totals.get(proc.pid, 0.0) + proc.vram_mb
            gpus.setdefault(proc.pid, []).append(card.index)
    return tuple(
        (
            str(pid),
            f"{totals[pid]:,.0f} MB",
            ",".join(str(i) for i in sorted(gpus[pid])),
            "llmw" if pid == serve_pid else "",
        )
        for pid in sorted(totals)
    )


def serving_text(state: ServingState | None) -> str:
    if state is None:
        return "serving: unknown"
    if not state.running:
        return "serving: nothing active"
    health = {True: "healthy", False: "not answering", None: "unknown"}[state.healthy]
    uptime = "" if state.uptime_s is None else f"  up {int(state.uptime_s // 60)}m"
    return f"serving: {state.repo} ({state.engine}) :{state.port} — {health}{uptime}"


# ---------- widgets ----------
class GpuCardPanel(Static):
    """One card. Holds its index so a refresh updates in place."""

    def __init__(self, index: int) -> None:
        super().__init__(id=f"gpu-{index}", classes="gpu-card")
        self.index = index

    def show(self, card: GpuCard, static: GpuStatic | None) -> None:
        self.update("\n".join(card_lines(card, static)))


class GpuCards(Horizontal):
    """Panels are created once, on the first snapshot, then updated in place —
    rebuilding four widgets every 2 s would churn the whole layout."""

    def __init__(self) -> None:
        super().__init__(id="gpu-cards")
        self._panels: dict[int, GpuCardPanel] = {}

    def show(self, snapshot: GpuSnapshot, statics: tuple[GpuStatic, ...]) -> None:
        by_index = {s.index: s for s in statics}
        for card in snapshot.gpus:
            panel = self._panels.get(card.index)
            if panel is None:
                panel = GpuCardPanel(card.index)
                self._panels[card.index] = panel
                self.mount(panel)
            panel.show(card, by_index.get(card.index))


class ProcTable(DataTable):
    def __init__(self) -> None:
        super().__init__(id="proc-table", zebra_stripes=True, cursor_type="row")

    def on_mount(self) -> None:
        for column in PROC_COLUMNS:
            self.add_column(column, key=column)

    def show(self, rows: tuple[tuple[str, ...], ...]) -> None:
        self.clear()
        for row in rows:
            self.add_row(*row)


class Dashboard(Vertical):
    """Composition of the four panes. Holds no data of its own."""

    DEFAULT_CSS = """
    /* Violet is chrome only: borders and labels. State colour stays with the
       success/warning/error tokens so a glance at a card reads as status. */
    #gpu-cards { height: auto; }
    .gpu-card {
        width: 1fr; padding: 0 1;
        border: round $primary 35%;
        border-title-color: $accent;
    }
    #banner { padding: 0 1; height: auto; color: $accent; text-style: bold; }
    #serving { padding: 0 1; height: auto; color: $foreground; }
    #gpu-error { padding: 0 1; height: auto; color: $warning; display: none; }
    #proc-table { height: auto; max-height: 10; }
    #logstrip { padding: 0 1; height: auto; color: $text-muted; }
    """

    def compose(self):
        yield Static(id="banner")
        yield Static(id="serving")
        yield Static(id="gpu-error", markup=False)
        yield GpuCards()
        yield ProcTable()
        yield Static(id="logstrip")

    def show_banner(self, text: str) -> None:
        self.query_one("#banner", Static).update(text)

    def show_serving(self, state: ServingState | None) -> None:
        self.query_one("#serving", Static).update(serving_text(state))

    def show_snapshot(self, snapshot: GpuSnapshot, statics: tuple[GpuStatic, ...],
                      serve_pid: int | None) -> None:
        reason = self.query_one("#gpu-error", Static)
        if snapshot.error:
            text = f"No NVIDIA card can be read: {snapshot.error}"
        else:
            text = "" if snapshot.gpus else "No NVIDIA card was found"
        reason.update(text)
        reason.display = bool(text)
        self.query_one(GpuCards).show(snapshot, statics)
        self.query_one(ProcTable).show(proc_rows(snapshot, serve_pid))

    def show_log(self, lines: tuple[str, ...]) -> None:
        self.query_one("#logstrip", Static).update("\n".join(lines))
