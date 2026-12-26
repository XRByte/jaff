# ABOUTME: Colour themes of the network figures (net.visualize): NetworkTheme,
# ABOUTME: the NETWORK_THEMES registry and reaction-category colour assignment
"""Colour themes for :class:`~jaff.plotting.NetworkVisualizer` figures."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.colors import to_hex, to_rgb

if TYPE_CHECKING:
    from ...core.reaction import Reaction

OKABE_ITO = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#f0e442")
SLATE = ("#cbd2d9", "#46525e")
#: Most reaction categories with their own colour and shape; one marker shape each.
CATEGORY_LIMIT = 7

#: Legend heading of each ``category`` choice of the network figures.
CATEGORY_HEADINGS = {
    "auto": "REACTION CATEGORY",
    "driver": "DRIVER",
    "mechanism": "MECHANISM",
    "collision": "COLLISION",
}


@dataclass(frozen=True)
class RateColormap:
    """A matplotlib colormap for rate coefficients, trimmed to part of its range.

    Attributes
    ----------
    name : str
        Name of a registered matplotlib colormap, e.g. ``"YlGnBu"``.
    low : float
        Position in the colormap of the smallest rate drawn, 0 to 1.
    high : float
        Position in the colormap of the largest rate drawn, 0 to 1.
    """

    name: str
    low: float = 0.0
    high: float = 1.0


@dataclass(frozen=True)
class NetworkTheme:
    """Colours of a network figure.

    Attributes
    ----------
    surface : str
        Figure background and species-pill fill.
    band : str
        Background band behind each atom-count column.
    ink : str
        Species outlines and names.
    text : str
        Equations and legend text.
    muted : str
        Column headers.
    halo : str
        Outline behind equations, so edges do not cut through them.
    edge : str
        Reactant edges (and product edges when ``category_edges`` is off).
    category_edges : bool
        Draw product edges in their reaction-category colour.
    category_arrows : bool
        Draw product arrowheads in their reaction-category colour.
    categories : tuple of str
        Reaction-category colours, given out to the commonest categories first.
    other : str
        Colour of ``unknown`` reactions and of categories beyond ``categories``.
    consumed : tuple of str
        Cell fill for a consumed species: count 1, count 2 or more.
    produced : tuple of str
        Cell fill for a produced species: count 1, count 2 or more.
    produced_outline : bool
        Draw produced cells as an outline (in ``outline``) instead of a fill.
    outline : str
        Outline colour of produced cells when ``produced_outline`` is on.
    rates : RateColormap
        Colormap of reactions coloured by rate (``colour_by``),
        slow to fast; by default ``YlGnBu`` from 0.3.
    """

    surface: str
    band: str
    ink: str
    text: str
    muted: str
    halo: str
    edge: str
    category_edges: bool
    category_arrows: bool
    categories: tuple[str, ...]
    other: str
    consumed: tuple[str, str]
    produced: tuple[str, str]
    produced_outline: bool
    outline: str
    rates: RateColormap = RateColormap("YlGnBu", 0.3, 1.0)


#: Colours shared by the light themes (keyword arguments of NetworkTheme).
_LIGHT: dict[str, Any] = dict(
    surface="#ffffff",
    band="#f5f6f8",
    ink="#1d2025",
    text="#33373d",
    muted="#8a8f98",
    halo="#ffffff",
    edge="#9aa0a8",
    other="#c3c8ce",
    outline="#3e4c59",
)

NETWORK_THEMES: dict[str, NetworkTheme] = {
    "vivid": NetworkTheme(
        **_LIGHT,
        category_edges=True,
        category_arrows=True,
        categories=(
            "#2e86ab",
            "#d1495b",
            "#3c9d4e",
            "#9b5de5",
            "#f18f01",
            "#00a6a6",
            "#c2185b",
            "#6b8e23",
            "#1d3557",
            "#b5651d",
        ),
        consumed=SLATE,
        produced=("#ffffff", "#ffffff"),
        produced_outline=True,
    ),
    "okabe": NetworkTheme(
        **_LIGHT,
        category_edges=True,
        category_arrows=True,
        categories=OKABE_ITO,
        consumed=("#f4a582", "#d6604d"),
        produced=("#92c5de", "#4393c3"),
        produced_outline=False,
        rates=RateColormap("cividis_r", 0.05, 1.0),
    ),
    "neutral": NetworkTheme(
        **_LIGHT,
        category_edges=False,
        category_arrows=True,
        categories=OKABE_ITO,
        consumed=SLATE,
        produced=("#ffffff", "#ffffff"),
        produced_outline=True,
    ),
    "muted": NetworkTheme(
        **_LIGHT,
        category_edges=True,
        category_arrows=True,
        categories=(
            "#5b7fa6",
            "#b5835a",
            "#6f9a7d",
            "#9c7fb0",
            "#c9a227",
            "#7a9eb1",
            "#b07a8c",
        ),
        consumed=("#c3b5d9", "#7a5ca6"),
        produced=("#f6c27a", "#e08a1e"),
        produced_outline=False,
        rates=RateColormap("PuBu", 0.3, 1.0),
    ),
    "print": NetworkTheme(
        **_LIGHT,
        category_edges=False,
        category_arrows=False,
        categories=("#1d2025", "#6b7280", "#a7adb5"),
        consumed=SLATE,
        produced=("#ffffff", "#ffffff"),
        produced_outline=True,
        rates=RateColormap("Greys", 0.3, 1.0),
    ),
    "dark": NetworkTheme(
        surface="#1e2228",
        band="#272c33",
        ink="#e6edf3",
        text="#c9d1d9",
        muted="#8b949e",
        halo="#1e2228",
        edge="#6e7681",
        category_edges=True,
        category_arrows=True,
        categories=(
            "#56b4e9",
            "#e69f00",
            "#2bc49b",
            "#e78ac3",
            "#f0e442",
            "#ff7f50",
            "#a6d854",
        ),
        other="#adb5bd",
        consumed=("#8b949e", "#c9d1d9"),
        produced=("#1e2228", "#1e2228"),
        produced_outline=True,
        outline="#c9d1d9",
        rates=RateColormap("viridis", 0.25, 1.0),
    ),
}
"""Registered themes by name; ``"vivid"`` is the default."""


#: Share of the text colour in :func:`heading_colour` (the rest is muted).
HEADING_MIX = 0.35


def heading_colour(theme: NetworkTheme) -> str:
    """Colour of the lane and column headers: the muted colour, a little darker.

    A mix of the theme's ``muted`` and ``text`` colours, :data:`HEADING_MIX`
    of the text colour.
    """
    muted, text = np.array(to_rgb(theme.muted)), np.array(to_rgb(theme.text))

    return to_hex((1 - HEADING_MIX) * muted + HEADING_MIX * text)


def resolve_theme(theme: str | NetworkTheme) -> NetworkTheme:
    """The theme named *theme*, or *theme* itself.

    Raises
    ------
    ValueError
        If *theme* is a name that is not registered.
    """
    if isinstance(theme, NetworkTheme):
        return theme
    if theme not in NETWORK_THEMES:
        raise ValueError(
            f"Unknown network theme {theme!r}; choose one of {sorted(NETWORK_THEMES)}"
        )

    return NETWORK_THEMES[theme]


def reaction_labels(reactions: Iterable[Reaction], category: str = "auto") -> list[str]:
    """The label each reaction is coloured by: one of its categories.

    *category* picks the axis: ``"driver"``, ``"mechanism"`` or ``"collision"``;
    ``"auto"`` takes the mechanism, else the driver.  A reaction with nothing on
    that axis is ``unknown`` (drawn in the "other" colour).

    Raises
    ------
    ValueError
        If *category* is not one of :data:`CATEGORY_HEADINGS`.
    """
    if category not in CATEGORY_HEADINGS:
        raise ValueError(
            f"Unknown category {category!r}; choose one of {', '.join(CATEGORY_HEADINGS)}"
        )
    labels = []
    for r in reactions:
        cats = r.categories
        named = (
            cats.mechanism or cats.driver
            if category == "auto"
            else getattr(cats, category)
        )
        labels.append(named.name if named is not None else "unknown")

    return labels


def ordered_labels(labels: Sequence[str]) -> list[str]:
    """Distinct labels, commonest first (ties in order of first appearance).

    ``unknown`` is left out.  The first :data:`CATEGORY_LIMIT` get their own
    colour and shape.
    """
    counts = Counter(t for t in labels if t != "unknown")

    return sorted(counts, key=lambda t: -counts[t])


def label_colours(theme: NetworkTheme, labels: Sequence[str]) -> dict[str, str]:
    """Colour of each label in *labels* (one entry per distinct label)."""
    count = min(len(theme.categories), CATEGORY_LIMIT)
    colours = {
        t: theme.categories[k] if k < count else theme.other
        for k, t in enumerate(ordered_labels(labels))
    }
    if "unknown" in labels:
        colours["unknown"] = theme.other

    return colours


def legend_labels(theme: NetworkTheme, labels: Sequence[str]) -> list[tuple[str, str]]:
    """Legend entries ``(label, colour)``: one per coloured label, then ``other``."""
    ordered = ordered_labels(labels)
    named = ordered[: min(len(theme.categories), CATEGORY_LIMIT)]
    entries = [(t.replace("_", " "), theme.categories[k]) for k, t in enumerate(named)]
    if "unknown" in labels or len(ordered) > len(named):
        entries.append(("other", theme.other))

    return entries


def legend_entries(
    theme: NetworkTheme, colours: dict[str, str], labels: Sequence[str]
) -> list[tuple[str, str]]:
    """Legend entries ``(label, colour)`` for the reaction *labels* drawn.

    *colours* is the whole network's assignment (:func:`label_colours`), so a
    figure showing only some reactions keeps their colours; labels drawn in the
    "other" colour share one ``other`` entry, listed where it first appears.
    """
    entries: dict[str, str] = {}
    for t in labels:
        label = "other" if colours[t] == theme.other else t.replace("_", " ")
        entries.setdefault(label, colours[t])

    return list(entries.items())
