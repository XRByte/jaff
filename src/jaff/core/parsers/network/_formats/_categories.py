# ABOUTME: Helpers the network parsers share to report reaction categories: the
# ABOUTME: record dict, drivers from agent pseudo-species, charges, the grain catalyst
"""Helpers for the ``categories`` field of a parsed reaction record.

A parser reports the driver, mechanism and phase by name (see
:mod:`jaff.core.reaction.categories`), ``None`` where the source does not say;
the network counts the collision category from the reactants unless the parser
reports ``"collision": "3_body"`` for an implied third body.
"""

from __future__ import annotations

from collections.abc import Sequence

from ....species._names import as_catalyst, is_special

GRAIN_CATALYST: str = as_catalyst("GRAIN")
"""The catalyst of a reaction on a dust grain (``@GRAIN``)."""

#: Agent pseudo-species and the driver each one means.
AGENT_DRIVERS: dict[str, str] = {
    "_PHOTON": "uv",
    "_CR": "cosmic_ray",
    "_CRP": "cosmic_ray",
    "_CRPHOT": "cosmic_ray_photon",
}


def categories(
    driver: str | None,
    mechanism: str | None,
    phase: str = "gas",
    *,
    third_body: bool = False,
) -> dict[str, str | None]:
    """The ``categories`` record field.

    Parameters
    ----------
    driver, mechanism : str or None
        Category names, ``None`` when the source does not say.
    phase : str, optional
        Phase name; ``"gas"`` by default.
    third_body : bool, optional
        Add ``"collision": "3_body"``: the rate carries an implied third body
        (a factor of the total density).

    Returns
    -------
    dict[str, str or None]
    """
    fields: dict[str, str | None] = {
        "driver": driver,
        "mechanism": mechanism,
        "phase": phase,
    }
    if third_body:
        fields["collision"] = "3_body"

    return fields


def agent_driver(reactants: Sequence[str]) -> str | None:
    """The driver an agent pseudo-species among *reactants* means, or ``None``."""
    return next((AGENT_DRIVERS[r] for r in reactants if r in AGENT_DRIVERS), None)


def charge(name: str) -> int:
    """Net charge of a species name: trailing ``+`` / ``-`` signs, ``e-`` is -1."""
    if name == "e-":
        return -1
    stripped = name.rstrip("+-")

    return name[len(stripped) :].count("+") - name[len(stripped) :].count("-")


def _electron_target(reactants: Sequence[str]) -> str | None:
    """The species an electron meets: the other of exactly two real reactants."""
    real = [r for r in reactants if not is_special(r)]
    others = [r for r in real if r != "e-"]

    return others[0] if len(real) == 2 and len(others) == 1 else None


def is_recombination(reactants: Sequence[str]) -> bool:
    """Whether *reactants* are one cation and one electron (plus pseudo-species)."""
    target = _electron_target(reactants)

    return target is not None and charge(target) > 0


def radiative_capture(reactants: Sequence[str]) -> str | None:
    """Mechanism of an electron capture that emits a photon, from the target's charge.

    Parameters
    ----------
    reactants : sequence of str
        The reactants of a reaction with a ``_PHOTON`` product.

    Returns
    -------
    str or None
        ``"radiative_recombination"`` for a cation + ``e-``,
        ``"radiative_electron_attachment"`` for a neutral + ``e-``, else ``None``.
    """
    target = _electron_target(reactants)
    if target is None:
        return None
    if charge(target) > 0:
        return "radiative_recombination"
    if charge(target) == 0:
        return "radiative_electron_attachment"

    return None
