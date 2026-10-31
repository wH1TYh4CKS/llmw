"""MODEL LIST modal — fetch once on open, `r` to refresh, never on a timer.

`/catalog` runs `catalog.refresh_all()`, a full disk scan of the model
directory; polling it would hammer the disk for a list that changes when the
user pulls a model, i.e. almost never.

Row state is tri-state, not a boolean: `downloaded` may be True, False, or None
when the daemon predates the field. None keeps Deploy enabled and says why —
greying out every row because the daemon is old explains nothing.
"""
from __future__ import annotations

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static
from textual.worker import Worker, WorkerState

from llmw.tui.models import ModelRow
from llmw.tui.workers import InFlight

CATALOG = "catalog"
COLUMNS = ("model", "size", "quant", "ctx", "state")
BADGE_ACTIVE = "downloaded"
BADGE_ABSENT = "not downloaded"
BADGE_UNKNOWN = "unknown"


# ---------- pure formatters ----------
def size_text(row: ModelRow) -> str:
    return "?" if row.size_gb is None else f"{row.size_gb:.1f} GB"


def ctx_text(row: ModelRow) -> str:
    return "?" if row.context_length is None else f"{row.context_length:,}"


def quant_text(row: ModelRow) -> str:
    quant = row.quantization or (row.dtype or "—")
    return f"{quant} moe" if row.is_moe else quant


def badge(row: ModelRow) -> str:
    if row.downloaded is None:
        return BADGE_UNKNOWN
    return BADGE_ACTIVE if row.downloaded else BADGE_ABSENT


def row_cells(row: ModelRow) -> tuple[str, ...]:
    return (row.repo, size_text(row), quant_text(row), ctx_text(row), badge(row))


def hint_for(row: ModelRow | None) -> str:
    """What the footer says about the highlighted row."""
    if row is None:
        return ""
    if row.blocked_reason:
        return row.blocked_reason
    return f"enter to deploy {row.repo}"


class ModelList(ModalScreen[ModelRow | None]):
    """Dismisses with the chosen row, or None when cancelled.

    Returning the row rather than acting on it keeps the deploy decision in one
    place (the app) instead of split across a modal and its caller.
    """

    BINDINGS = [
        Binding("escape", "dismiss_none", "close"),
        Binding("r", "reload", "refresh"),
        Binding("enter", "choose", "deploy", priority=True),
    ]
    DEFAULT_CSS = """
    ModelList { align: center middle; }
    #model-list-box { width: 90%; height: 80%; border: round $primary 55%; background: $surface; }
    #model-list-status { padding: 0 1; height: auto; color: $accent; }
    #model-list-hint { padding: 0 1; height: auto; }
    #model-list-hint { color: $text-muted; }
    """

    def __init__(self, fetch) -> None:
        """`fetch` is a zero-arg callable returning Result[tuple[ModelRow, ...]] —
        injected so the modal never learns what a client is."""
        super().__init__()
        self._fetch = fetch
        self._rows: tuple[ModelRow, ...] = ()
        self._flight = InFlight()

    def compose(self) -> ComposeResult:
        with Vertical(id="model-list-box"):
            yield Static("loading catalog…", id="model-list-status")
            yield DataTable(id="model-table", cursor_type="row", zebra_stripes=True)
            yield Static("", id="model-list-hint")

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        for column in COLUMNS:
            table.add_column(column, key=column)
        self.reload()

    # -------- data --------
    @work(thread=True, group=CATALOG)
    def _catalog_worker(self):
        """`/catalog` can take tens of seconds; it must never run on the event
        loop. A ModalScreen is a DOMNode, so it can own its own worker."""
        return self._fetch()

    def reload(self) -> None:
        if self._flight.busy:
            return
        self.query_one("#model-list-status", Static).update("loading catalog…")
        self._flight.claim(self._catalog_worker())

    def action_reload(self) -> None:
        self.reload()

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.group != CATALOG:
            return
        if event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            self._flight.release()
            self.query_one("#model-list-status", Static).update("catalog worker failed — see log")
            return
        if event.state is not WorkerState.SUCCESS:
            return
        self._flight.release()
        self.show(event.worker.result)

    def show(self, result) -> None:
        """Takes the Result straight from workers; renders Ok or the error."""
        status = self.query_one("#model-list-status", Static)
        if getattr(result, "ok", False) is False:
            status.update(f"{result.code}: {result.message}")
            return
        self._rows = result.value
        table = self.query_one(DataTable)
        table.clear()
        for row in self._rows:
            table.add_row(*row_cells(row), key=row.repo)
        status.update(f"{len(self._rows)} models · r refresh · esc close")
        self._update_hint()

    # -------- selection --------
    def highlighted_row(self) -> ModelRow | None:
        table = self.query_one(DataTable)
        if not self._rows or table.cursor_row < 0:
            return None
        if table.cursor_row >= len(self._rows):
            return None
        return self._rows[table.cursor_row]

    def _update_hint(self) -> None:
        self.query_one("#model-list-hint", Static).update(hint_for(self.highlighted_row()))

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._update_hint()

    def action_choose(self) -> None:
        row = self.highlighted_row()
        if row is None:
            return
        if not row.deployable:
            # Refusing here rather than at the wizard keeps `/serve` from ever
            # being handed a repo that would trigger a multi-hour download.
            self.query_one("#model-list-hint", Static).update(row.blocked_reason or "not deployable")
            return
        self.dismiss(row)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
