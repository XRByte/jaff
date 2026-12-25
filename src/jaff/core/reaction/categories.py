# ABOUTME: Reaction categories: the vocabulary tree read from categories.json, one
# ABOUTME: category per axis on each reaction, and the collision count of reactants
"""Reaction categories.

Every reaction carries one category on each of four axes:

- ``collision``: how many particles meet (``1_body``, ``2_body``, ``3_body``,
  ``many_body``).
  Agent pseudo-species (``_PHOTON``, ``_CR``, ``_GRAIN``, ...) are not counted;
  electrons and grain species (``GRAIN-``) are.
- ``driver``: what supplies the energy (``thermal``, ``photon`` and its kinds
  ``uv``, ``x_ray``, ``cosmic_ray_photon``, or ``particle`` / ``cosmic_ray``),
  or ``None`` when the source file does not say.
- ``mechanism``: what happens to the species (``dissociative_recombination``,
  ``langmuir_hinshelwood``, ...), or ``None`` when the source file does not say.
- ``phase``: where it happens (``gas``, ``grain_catalysed``, ``gas_grain``,
  ``surface``, ``bulk``).

The categories form trees (``uv`` is a ``photon``; ``dissociative_recombination``
is a ``recombination``), listed with their descriptions in ``categories.json``
next to this module.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from ..species._names import is_special

__all__ = [
    "AXES",
    "CATEGORIES",
    "Category",
    "ReactionCategories",
    "build_categories",
    "category",
    "collision",
    "reaction_categories",
]

AXES: tuple[str, ...] = ("collision", "driver", "mechanism", "phase")
"""The four category axes, in the order a reaction lists them."""

_ENTRY_KEYS = ("name", "axis", "parent", "description")


@dataclass(frozen=True, eq=False)
class Category:
    """One category of the vocabulary, a node of its axis's tree.

    Each name has a single shared object (see :data:`CATEGORIES`), so categories
    compare by identity.

    Attributes
    ----------
    name : str
        Unique name, e.g. ``"dissociative_recombination"``.
    axis : str
        One of :data:`AXES`.
    description : str
        One-line meaning of the category.
    parent : Category or None
        The broader category this one belongs to, or ``None`` for a root.
    """

    name: str
    axis: str
    description: str
    parent: Category | None = None

    @property
    def ancestors(self) -> tuple[Category, ...]:
        """The broader categories above this one, nearest first."""
        chain: list[Category] = []
        node = self.parent
        while node is not None:
            chain.append(node)
            node = node.parent

        return tuple(chain)

    def is_a(self, other: Category | str) -> bool:
        """Whether this category is *other* or lies below it.

        Parameters
        ----------
        other : Category or str
            A category or its name.

        Returns
        -------
        bool
            ``True`` for the category itself and every ancestor.

        Raises
        ------
        KeyError
            If *other* is a name that is not in the vocabulary.
        """
        target = category(other) if isinstance(other, str) else other

        return self is target or target in self.ancestors

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Category({self.name!r})"


def build_categories(entries: Iterable[Mapping[str, Any]]) -> dict[str, Category]:
    """Build and check the category objects from vocabulary entries.

    Parameters
    ----------
    entries : iterable of mapping
        Each with ``name``, ``axis``, ``parent`` (a name or ``None``) and
        ``description``; a parent may be listed after its children.

    Returns
    -------
    dict[str, Category]
        Every category by name, parents linked to the shared objects.

    Raises
    ------
    ValueError
        If an entry lacks a key, a name repeats, an axis is unknown, a parent is
        missing or on another axis, or parents form a cycle.
    """
    raw: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        missing = [k for k in _ENTRY_KEYS if k not in entry]
        if missing:
            raise ValueError(f"category entry {dict(entry)} lacks {', '.join(missing)}")
        name = entry["name"]
        if name in raw:
            raise ValueError(f"duplicate category name {name!r}")
        if entry["axis"] not in AXES:
            raise ValueError(f"category {name!r} has unknown axis {entry['axis']!r}")
        raw[name] = entry

    built: dict[str, Category] = {}
    for name in raw:
        _build_one(name, raw, built, ())

    return built


def _build_one(
    name: str,
    raw: Mapping[str, Mapping[str, Any]],
    built: dict[str, Category],
    path: tuple[str, ...],
) -> Category:
    """Build *name* after its parents; *path* holds the names being built."""
    if name in built:
        return built[name]
    if name in path:
        raise ValueError(f"category parents form a cycle: {' -> '.join((*path, name))}")

    entry = raw[name]
    parent = None
    parent_name = entry["parent"]
    if parent_name is not None:
        if parent_name not in raw:
            raise ValueError(f"category {name!r} has parent {parent_name!r}, not listed")
        parent = _build_one(parent_name, raw, built, (*path, name))
        if parent.axis != entry["axis"]:
            raise ValueError(
                f"category {name!r} (axis {entry['axis']!r}) has parent "
                f"{parent_name!r} on axis {parent.axis!r}"
            )
    built[name] = Category(name, entry["axis"], entry["description"], parent)

    return built[name]


def _load() -> Mapping[str, Category]:
    """Read ``categories.json`` shipped with this package."""
    text = (
        files("jaff.core.reaction")
        .joinpath("categories.json")
        .read_text(encoding="utf-8")
    )

    return MappingProxyType(build_categories(json.loads(text)))


CATEGORIES: Mapping[str, Category] = _load()
"""Every reaction category by name, read once from ``categories.json``."""


def category(name: str) -> Category:
    """The category called *name*.

    Parameters
    ----------
    name : str
        A category name, e.g. ``"uv"``.

    Returns
    -------
    Category
        The shared category object.

    Raises
    ------
    KeyError
        If no category has that name; the message suggests close names.

    Examples
    --------
    >>> from jaff.core.reaction.categories import category
    >>> category("uv").parent
    Category('photon')
    >>> category("dissociative_recombination").is_a("recombination")
    True
    """
    try:
        return CATEGORIES[name]
    except KeyError:
        close = difflib.get_close_matches(name, CATEGORIES, n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise KeyError(f"unknown reaction category {name!r}{hint}") from None


@dataclass(frozen=True)
class ReactionCategories:
    """A reaction's category on each axis.

    Build one from names with :func:`reaction_categories`.

    Attributes
    ----------
    collision : Category
        How many particles meet: counted from the reactants (:func:`collision`),
        or ``3_body`` when the parser finds an implied third body.
    driver : Category or None
        What supplies the energy, or ``None`` when the source does not say.
    mechanism : Category or None
        What happens to the species, or ``None`` when the source does not say.
    phase : Category
        Where the reaction happens.
    """

    collision: Category
    driver: Category | None
    mechanism: Category | None
    phase: Category

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and value.axis != field.name:
                raise ValueError(
                    f"category {value.name!r} is on axis {value.axis!r}, "
                    f"not {field.name!r}"
                )

    @property
    def key(self) -> str:
        """Normalised ``collision|driver|mechanism|phase`` string (``-`` for None).

        Part of the reaction's identity: the same species with another key are
        another reaction.
        """
        return "|".join(
            "-" if c is None else c.name
            for c in (self.collision, self.driver, self.mechanism, self.phase)
        )

    def __contains__(self, name: object) -> bool:
        """Whether the category on any axis is *name* or lies below it."""
        if not isinstance(name, str):
            return False
        target = category(name)

        return any(c.is_a(target) for c in self)

    def __iter__(self) -> Iterator[Category]:
        """The categories that are set, in axis order."""
        for axis in AXES:
            value = getattr(self, axis)
            if value is not None:
                yield value


def reaction_categories(
    *,
    collision: Category | str,
    driver: Category | str | None,
    mechanism: Category | str | None,
    phase: Category | str,
) -> ReactionCategories:
    """Build a :class:`ReactionCategories` from categories or their names.

    Parameters
    ----------
    collision : Category or str
        The collision category, or its name.
    driver : Category, str or None
        The driver, its name, or ``None`` when the source does not say.
    mechanism : Category, str or None
        The mechanism, its name, or ``None`` when the source does not say.
    phase : Category or str
        The phase, or its name.

    Returns
    -------
    ReactionCategories

    Raises
    ------
    KeyError
        If a name is not in the vocabulary.
    ValueError
        If a category sits on another axis.

    Examples
    --------
    >>> from jaff.core.reaction.categories import reaction_categories
    >>> rc = reaction_categories(
    ...     collision="2_body",
    ...     driver="thermal",
    ...     mechanism="dissociative_recombination",
    ...     phase="gas",
    ... )
    >>> rc.key
    '2_body|thermal|dissociative_recombination|gas'
    >>> "recombination" in rc
    True
    """

    def resolve(value: Category | str) -> Category:
        return category(value) if isinstance(value, str) else value

    return ReactionCategories(
        collision=resolve(collision),
        driver=None if driver is None else resolve(driver),
        mechanism=None if mechanism is None else resolve(mechanism),
        phase=resolve(phase),
    )


def collision(reactants: Sequence[str]) -> Category:
    """The collision category of a reaction from its reactant names.

    Electrons and grain species (``GRAIN-``, ``GRAIN0``) count as particles; the
    special species do not: pseudo-species such as ``_PHOTON``, ``_CR``,
    ``_CRPHOT``, ``_GRAIN`` or the ``_DUMMY`` placeholder, and catalysts
    (``@GRAIN``).

    Parameters
    ----------
    reactants : sequence of str
        Reactant names as the network stores them (``"_PHOTON"``, ``"e-"``, ...).

    Returns
    -------
    Category
        ``1_body``, ``2_body``, ``3_body``, or ``many_body`` for four or more.

    Raises
    ------
    ValueError
        If no reactant is a particle.

    Examples
    --------
    >>> from jaff.core.reaction.categories import collision
    >>> collision(["H2", "_PHOTON"])
    Category('1_body')
    >>> collision(["HCO+", "e-"])
    Category('2_body')
    """
    count = sum(1 for r in reactants if not is_special(r))
    if count == 0:
        raise ValueError(f"no reactant of {list(reactants)} is a particle")
    if count > 3:
        return category("many_body")

    return category(f"{count}_body")
