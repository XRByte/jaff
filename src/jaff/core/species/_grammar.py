# ABOUTME: Species name grammar [prefix-]formula[charge][(phase)]: splits a name into
# ABOUTME: its prefix, core and phase; prefixes are the "x-" rows of the element table

"""The species name grammar.

A species name is ``[prefix-]formula[charge][(phase)]``: ``o-H2``, ``p-H2(ice)``,
``o-H3+``, ``CO(surf)``, ``HCO+``.

- **Prefix**: one lower-case letter and a dash, registered as an ``x-`` row of the
  bundled element table (``data/atom_mass.csv``), whose ``Name`` gives its meaning
  (``o-`` Ortho, ``c-`` Cyclic).  A new prefix is a new row.
- **Charge**: the trailing ``+`` / ``-`` signs of the formula, before any phase tag.
- **Phase**: where the species is.  Gas has no tag; ``(ice)``, ``(surf)``,
  ``(bulk)`` are written; ``grain`` is implied for grain species (``GRAIN0``).

Special species (``_PHOTON``, ``@GRAIN``) are outside the grammar.
"""

from __future__ import annotations

import re
from functools import cache

from ...chemistry import periodic_table
from ...errors import ParserError

__all__ = ["PHASES", "prefixes", "split_name"]

PHASES: tuple[str, ...] = ("gas", "ice", "surf", "bulk", "grain")
"""Where a species is: gas (no tag), ice, surface, bulk ice, or a grain."""

_TAGS = PHASES[1:]
_PREFIX_RE = re.compile(r"^([a-z])-(?=.)")
_PHASE_RE = re.compile(r"\(([^()]*)\)$")
_SUFFIX_RE = re.compile(r"_[A-Za-z]")


@cache
def prefixes() -> dict[str, str]:
    """The registered name prefixes: letter -> meaning.

    Read from the zero-mass ``x-`` rows of the element table (the electron
    ``e-`` has a mass, so it is not one).

    Returns
    -------
    dict[str, str]
        Prefix letter (``"o"``) to the row's name (``"Ortho"``).

    Examples
    --------
    >>> from jaff.core.species._grammar import prefixes
    >>> prefixes()["o"], prefixes()["c"]
    ('Ortho', 'Cyclic')
    """
    return {
        symbol[0]: element.name
        for symbol, element in periodic_table().items()
        if re.fullmatch(r"[a-z]-", symbol) and element.mass == 0
    }


def split_name(name: str) -> tuple[str | None, str, str]:
    """Split a species name into its prefix, core and phase.

    Parameters
    ----------
    name : str
        A species name, e.g. ``"p-H2(ice)"``.

    Returns
    -------
    tuple[str | None, str, str]
        The prefix letter (``None`` without one), the core (formula and charge, as
        written) and the phase (``"gas"`` without a tag).

    Raises
    ------
    ParserError
        If the name has an unregistered prefix, an unknown phase tag, or a suffix
        such as ``_DUST`` or ``_ORTHO`` (no species name: ``CO(ice)``, ``o-H2``).

    Examples
    --------
    >>> from jaff.core.species._grammar import split_name
    >>> split_name("p-H2(ice)")
    ('p', 'H2', 'ice')
    >>> split_name("HCO+")
    (None, 'HCO+', 'gas')
    """
    if _SUFFIX_RE.search(name):
        raise ParserError(
            f"Species {name!r}: a spin or phase is written as a prefix or a tag "
            "(o-H2, CO(ice), CO(surf), CO(bulk)), not as a suffix such as _ORTHO or "
            "_DUST"
        )

    prefix, core, phase = None, name, "gas"
    if match := _PHASE_RE.search(core):
        tag = match.group(1)
        if tag not in _TAGS:
            raise ParserError(
                f"Unknown phase '({tag})' in species {name!r}: the known tags are "
                f"{', '.join(_TAGS)} (gas has no tag)"
            )
        phase, core = tag, core[: match.start()]

    if match := _PREFIX_RE.match(core):
        letter = match.group(1)
        known = prefixes()
        if letter not in known:
            listed = ", ".join(sorted(f"{p}-" for p in known))
            raise ParserError(
                f"Unknown prefix '{letter}-' in species {name!r}: the known prefixes "
                f"are {listed}"
            )
        prefix, core = letter, core[match.end() :]

    return prefix, core, phase
