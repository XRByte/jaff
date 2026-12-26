# ABOUTME: RateSegment: one rate expression valid over one temperature range
# ABOUTME: Frozen dataclass of rate, tmin, tmax, the source line and its notes

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from sympy import Expr

from ._reaction_source import ReactionSource


@dataclass(frozen=True)
class RateSegment:
    """A reaction's rate expression valid over one temperature range.

    Immutable: change a reaction's rates through its
    :class:`RateSegments` (:meth:`RateSegments.map_rates`, :meth:`RateSegments.add`).

    Attributes
    ----------
    rate : Expr
        SymPy rate-coefficient expression for this range.
    tmin : float or None
        Lower temperature bound in Kelvin (``None`` = unbounded below).
    tmax : float or None
        Upper temperature bound in Kelvin (``None`` = unbounded above).
    source : ReactionSource or None
        The network-file line the rate came from; ``None`` for a rate not
        read from a file.
    notes : tuple of Mapping[str, str]
        What the network file says about the rate, one mapping per line that
        contributed to it (two for fits summed by ``duplicate_policy = "sum"``),
        e.g. UMIST's ``{"source_type": "M", "accuracy": "A", "reference": <DOI>,
        "note": ...}``.  Empty when the format records nothing.  Not part of the
        segment's equality or hash.
    """

    rate: Expr
    tmin: float | None
    tmax: float | None
    source: ReactionSource | None = None
    notes: tuple[Mapping[str, str], ...] = field(default=(), compare=False)
