# ABOUTME: Special species names: "_X" pseudo-species, "@X" catalysts, the data name
# ABOUTME: both share, and the placement of a reaction's catalyst on its reactant side

"""Names of the special species, the ones outside the kinetics.

Two prefixes mark them:

- ``_`` a **pseudo-species**: an agent driving the reaction (``_PHOTON``,
  ``_CR``) or a placeholder (``_DUMMY``);
- ``@`` a **catalyst**: present in the reaction and left unchanged by it
  (``@GRAIN``, a reaction on a dust grain).

The bundled data (``jaff.db``, ``data/atom_mass.csv``) holds each special name
once, in its ``_`` form: :func:`data_name` maps a catalyst onto that row, so
``@GRAIN`` is read from ``_GRAIN``.
"""

from __future__ import annotations

from collections.abc import Sequence

PSEUDO_PREFIX = "_"
"""Leading character of a pseudo-species name (``_PHOTON``)."""

CATALYST_PREFIX = "@"
"""Leading character of a catalyst name (``@GRAIN``)."""

_PREFIXES = PSEUDO_PREFIX + CATALYST_PREFIX


def _bare(name: str) -> str:
    """*name* without its special prefix."""
    return name[1:] if name[:1] in _PREFIXES else name


def as_pseudo(name: str) -> str:
    """The pseudo-species form of *name*: ``"PHOTON"`` -> ``"_PHOTON"``.

    Parameters
    ----------
    name : str
        A bare or prefixed special name.

    Returns
    -------
    str
        *name* with the ``_`` prefix.
    """
    return PSEUDO_PREFIX + _bare(name)


def as_catalyst(name: str) -> str:
    """The catalyst form of *name*: ``"GRAIN"`` -> ``"@GRAIN"``.

    Parameters
    ----------
    name : str
        A bare or prefixed special name.

    Returns
    -------
    str
        *name* with the ``@`` prefix.
    """
    return CATALYST_PREFIX + _bare(name)


def data_name(name: str) -> str:
    """The name the bundled data stores *name* under.

    A catalyst is stored as its pseudo-species (``@GRAIN`` -> ``_GRAIN``); every
    other name is stored as it is.

    Parameters
    ----------
    name : str
        A species name.

    Returns
    -------
    str
        The name to look up in the bundled data.
    """
    return as_pseudo(name) if is_catalyst(name) else name


def is_catalyst(name: str) -> bool:
    """Whether *name* is a catalyst (``@GRAIN``).

    Parameters
    ----------
    name : str
        A species name.

    Returns
    -------
    bool
    """
    return name.startswith(CATALYST_PREFIX)


def is_special(name: str) -> bool:
    """Whether *name* is a special species: a pseudo-species or a catalyst.

    Special species carry the reaction's identity but no density: they are left
    out of the species catalogue, the rates, the ODEs and the collision count.
    Real species never start with ``_`` or ``@`` (nor hold an underscore: a
    phase is a tag, ``H2O(ice)``).

    Parameters
    ----------
    name : str
        A species name.

    Returns
    -------
    bool
    """
    return name[:1] in _PREFIXES


def place_catalyst(
    reactants: Sequence[str], products: Sequence[str]
) -> tuple[list[str], list[str]]:
    """A reaction's species with its catalyst written once, among the reactants.

    A catalyst leaves the reaction unchanged, so a copy of it among the products
    is dropped.

    Parameters
    ----------
    reactants, products : sequence of str
        The reaction's species names.

    Returns
    -------
    tuple[list[str], list[str]]
        The reactants, and the products without the catalyst.

    Raises
    ------
    ValueError
        If the catalyst is only among the products, or the reaction has more than
        one catalyst.
    """
    held = [r for r in reactants if is_catalyst(r)]
    released = [p for p in products if is_catalyst(p)]
    if len(held) > 1 or len(released) > 1 or len(set(held + released)) > 1:
        raise ValueError(
            f"one catalyst at most per reaction: {held + released} in "
            f"{list(reactants)} -> {list(products)}"
        )
    if released and not held:
        raise ValueError(
            f"catalyst {released[0]} only among the products of "
            f"{list(reactants)} -> {list(products)}: write it among the reactants"
        )

    return list(reactants), [p for p in products if not is_catalyst(p)]
