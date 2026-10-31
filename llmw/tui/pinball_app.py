"""`llmw agent --pinball` — the agent screen with nothing else around it.

A separate App rather than a flag on `LlmwTui`: the manager UI polls the daemon
every 2 s and holds a QUIT flow that guards VRAM. Watching one agent run needs
neither, and booting the daemon just to see a ball fall would be silly.
"""
from __future__ import annotations

from textual.app import App

from llmw.agent.loop import LoopConfig
from llmw.tui.screens.agent import AgentScreen
from llmw.tui.theme import DEFAULT_THEME, THEMES


class PinballApp(App):
    TITLE = "llmw agent — pinball"

    def __init__(self, task: str | None = None, root: str | None = None,
                 cfg: LoopConfig | None = None) -> None:
        super().__init__()
        # `task` and `root` are both taken on an App (MessagePump.task, and
        # DOMNode's own tree root), so the prompt travels under its own name.
        self.prompt = task
        self.workspace_root = root
        self.cfg = cfg

    def on_load(self) -> None:
        for theme in THEMES:
            self.register_theme(theme)
        self.theme = DEFAULT_THEME

    def on_mount(self) -> None:
        self.push_screen(AgentScreen(task=self.prompt, root=self.workspace_root, cfg=self.cfg))


def run_pinball(task: str | None = None, root: str | None = None,
                cfg: LoopConfig | None = None) -> int:
    app = PinballApp(task=task, root=root, cfg=cfg)
    app.run()
    return int(app.return_code or 0)
