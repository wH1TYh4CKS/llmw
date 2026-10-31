"""Lilac — a muted violet theme for the manager UI.

Restraint is the point. This UI is read at a glance while a 90 GB model loads,
so colour carries meaning rather than decoration:

  * violet is *chrome* — borders, headers, the log strip. It never marks state.
  * green/amber/red are the only state colours, and all three are desaturated
    to sit next to lilac without shouting: healthy, loading, dead.
  * backgrounds are near-neutral with a slight violet cast, so a terminal with
    a photo wallpaper behind it still reads as one surface.

Everything is picked in the 55-75% lightness band with saturation under ~40%:
bright enough to survive a dim terminal, never neon.
"""
from __future__ import annotations

from textual.theme import Theme

LILAC = Theme(
    name="lilac",
    dark=True,
    # Chrome. `primary` is the lilac that borders and headings take.
    primary="#b3a1d4",       # soft lilac
    secondary="#8d7cae",     # dimmer violet, for second-rank chrome
    accent="#c9bce0",        # highlight — cursor row, focused border
    # State. Muted on purpose: these sit beside lilac without fighting it.
    success="#93b48b",       # healthy / VRAM released
    warning="#cbb27e",       # loading, plan warnings
    error="#c98d95",         # stop failed, unreachable card
    # Ground.
    background="#17151d",    # near-black, faint violet cast
    surface="#1f1c27",       # modal + panel bodies
    panel="#2a2533",         # borders, table headers
    foreground="#dcd7e6",    # off-white, slightly cool
    boost="#ffffff08",       # zebra stripes and hover lift
    luminosity_spread=0.16,
    text_alpha=0.95,
    variables={
        # Muted text: log strip, hints, secondary labels.
        "text-muted": "#9a92ab",
        "text-disabled": "#6b6479",
        # Borders read as structure, not as decoration, so they stay dim.
        "border": "#3a3346",
        "border-blurred": "#2a2533",
        "block-cursor-background": "#b3a1d4",
        "block-cursor-foreground": "#17151d",
        "block-cursor-text-style": "none",
        "footer-key-foreground": "#c9bce0",
        "footer-description-foreground": "#9a92ab",
        "datatable--header-background": "#2a2533",
        "datatable--header-foreground": "#c9bce0",
        "datatable--cursor-background": "#332c40",
        "datatable--hover-background": "#262130",
        "input-selection-background": "#b3a1d4 35%",
        "scrollbar": "#2a2533",
        "scrollbar-hover": "#3a3346",
        "scrollbar-active": "#b3a1d4",
    },
)

LILAC_LIGHT = Theme(
    name="lilac-light",
    dark=False,
    primary="#6f5f92",
    secondary="#8d7cae",
    accent="#5d4e7d",
    success="#5c7a55",
    warning="#8a7134",
    error="#8f4f57",
    background="#f4f2f7",
    surface="#ebe7f1",
    panel="#ded8e8",
    foreground="#2b2734",
    luminosity_spread=0.16,
    text_alpha=0.95,
    variables={
        "text-muted": "#5f5872",
        "border": "#c6bdd6",
        "footer-key-foreground": "#5d4e7d",
        "datatable--header-background": "#ded8e8",
        "datatable--header-foreground": "#3b3448",
    },
)

THEMES = (LILAC, LILAC_LIGHT)
DEFAULT_THEME = LILAC.name
