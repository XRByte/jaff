# ABOUTME: n("<species>") density calls in rates and .jfunc expressions: parsed as a
# ABOUTME: density symbol named like the call, and kept out of rate lower-casing

"""Density calls: ``n("p-H2(ice)")``.

A species name such as ``p-H2(ice)`` or ``o-H3+`` is no Python identifier, so a
rate or ``.jfunc`` expression names its density as a call with the exact name in
quotes.  Parsing turns each call into the density symbol ``n("<name>")`` (a SymPy
``Symbol`` named like the call), which
:meth:`~jaff.core.network.NetworkSymbols.standardize` replaces by the density of
the species of exactly that name (the ``n_X`` shorthands match case-insensitively).
"""

from __future__ import annotations

import re
from typing import Any

from sympy import Expr, Symbol, parse_expr

__all__ = ["density_symbol", "lower_outside_density_calls", "parse_with_density_calls"]

_CALL_RE = re.compile(r"""\bn\(\s*(["'])(.+?)\1\s*\)""")


def density_symbol(name: str) -> Symbol:
    """The density symbol of the species *name*: ``n("<name>")``, name as written.

    Parameters
    ----------
    name : str
        Exact species name, e.g. ``"p-H2(ice)"``.

    Returns
    -------
    Symbol

    Examples
    --------
    >>> from jaff.core.parsers._density_calls import density_symbol
    >>> density_symbol("p-H2(ice)")
    n("p-H2(ice)")
    """
    return Symbol(f'n("{name}")')


def lower_outside_density_calls(text: str) -> str:
    """Lower-case *text* except the species names inside ``n("...")`` calls.

    Parameters
    ----------
    text : str
        A rate expression.

    Returns
    -------
    str

    Examples
    --------
    >>> from jaff.core.parsers._density_calls import lower_outside_density_calls
    >>> lower_outside_density_calls('TGAS*n("CO(ice)")')
    'tgas*n("CO(ice)")'
    """
    parts, end = [], 0
    for match in _CALL_RE.finditer(text):
        parts += [text[end : match.start()].lower(), match.group(0)]
        end = match.end()

    return "".join(parts + [text[end:].lower()])


def parse_with_density_calls(text: str, **kwargs: Any) -> Expr:
    """``sympy.parse_expr`` of *text*, each ``n("<name>")`` read as its density symbol.

    Parameters
    ----------
    text : str
        The expression.
    **kwargs
        Passed on to ``parse_expr``; a ``local_dict`` is extended, not replaced.

    Returns
    -------
    Expr

    Examples
    --------
    >>> from jaff.core.parsers._density_calls import parse_with_density_calls
    >>> parse_with_density_calls('2*n("o-H2")')
    2*n("o-H2")
    """
    local_dict = dict(kwargs.pop("local_dict", None) or {})

    def placeholder(match: re.Match[str]) -> str:
        token = f"__jaff_density_{len(local_dict)}__"
        local_dict[token] = density_symbol(match.group(2))

        return token

    return parse_expr(_CALL_RE.sub(placeholder, text), local_dict=local_dict, **kwargs)
