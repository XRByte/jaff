# ABOUTME: Species qualifiers written as name suffixes (X_DUST, X_ortho) in the PRIZMO and
# ABOUTME: KROME formats, rewritten in the JAFF name grammar (o-X, X(ice), X(surf))

"""Suffix spellings of species qualifiers.

PRIZMO (``CO_DUST``) and KROME / krome-x (``H2_ortho``, ``CO_ice``, ``CO_dust``)
qualify a species with a suffix, in any case and order, before or after the
charge.  JAFF writes the spin as a prefix and the phase as a tag
(:mod:`jaff.core.species._grammar`): :func:`from_suffixes` rewrites one into the
other.  KROME's ``_total``, ``_grain`` and chemisorbed ``_c_dust`` have no JAFF
form yet and are left as they are (the species then fails to parse).
"""

from __future__ import annotations

import re

__all__ = ["from_suffixes"]

PREFIX_SUFFIXES = {"ortho": "o", "para": "p", "meta": "m"}
"""Spin suffix -> name prefix."""

PHASE_SUFFIXES = {"dust": "ice", "ice": "ice", "surface": "surf", "bulk": "bulk"}
"""Phase suffix -> phase tag."""

_SUFFIX_RE = re.compile(
    r"(?<!_c)_(" + "|".join([*PREFIX_SUFFIXES, *PHASE_SUFFIXES]) + r")$",
    flags=re.IGNORECASE,
)


def from_suffixes(name: str) -> str:
    """*name* with its qualifier suffixes written as a prefix and a phase tag.

    Parameters
    ----------
    name : str
        A species name as the format writes it.

    Returns
    -------
    str
        The name in the JAFF grammar; *name* itself when it has no suffix.

    Examples
    --------
    >>> from jaff.core.parsers.network._formats._suffixes import from_suffixes
    >>> (
    ...     from_suffixes("H2_ortho_ice"),
    ...     from_suffixes("H3+_ORTHO"),
    ...     from_suffixes("CO_DUST"),
    ... )
    ('o-H2(ice)', 'o-H3+', 'CO(ice)')
    """
    prefix, phase, core = "", "", name
    while True:
        body = core.rstrip("+-")
        charge = core[len(body) :]
        match = _SUFFIX_RE.search(body)
        if match is None:
            break
        suffix = match.group(1).lower()
        if suffix in PREFIX_SUFFIXES:
            prefix = f"{PREFIX_SUFFIXES[suffix]}-"
        else:
            phase = f"({PHASE_SUFFIXES[suffix]})"
        core = body[: match.start()] + charge

    return f"{prefix}{core}{phase}"
