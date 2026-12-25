# ABOUTME: ReactionCatalysis: every reaction's catalysis component, held as
# ABOUTME: Reaction.catalysis: whether a catalyst ("@GRAIN") takes part, and which

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..species import Specie
    from .reaction import Reaction


class ReactionCatalysis:
    """Whether a reaction is catalysed, held as ``Reaction.catalysis``.

    A **catalyst** is a special species written with a leading ``@``
    (``@GRAIN``): it takes part in the reaction and leaves it unchanged.  It is
    written once, among the reactants, and belongs to the reaction's identity
    (``@GRAIN.H.H__H2`` and ``H.H__H2`` are different reactions), but it has no
    density: it is left out of the rate, the ODEs and the collision count.
    Built by :class:`~jaff.core.reaction.Reaction` for every reaction; it has
    no settings and holds no expressions.

    Attributes
    ----------
    reaction : Reaction
        The reaction it belongs to.

    Examples
    --------
    >>> from jaff import Network
    >>> net = Network("h_photoionization")
    >>> catalysis = net.reactions[0].catalysis
    >>> catalysis.is_catalysed, catalysis.catalyst
    (False, None)
    """

    def __init__(self, reaction: Reaction):
        """Bind the component to *reaction*.

        Parameters
        ----------
        reaction : Reaction
            The reaction.
        """
        self.reaction: Reaction = reaction

    @property
    def catalyst(self) -> Specie | None:
        """The reaction's catalyst (``@GRAIN``), or ``None`` when uncatalysed.

        Returns
        -------
        Specie or None
        """
        return next((r for r in self.reaction.reactants if r.is_catalyst), None)

    @property
    def is_catalysed(self) -> bool:
        """Whether a catalyst takes part in the reaction.

        Returns
        -------
        bool
        """
        return self.catalyst is not None
