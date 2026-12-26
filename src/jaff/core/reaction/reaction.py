# ABOUTME: Reaction class: one reaction's species, rate segments and photo props
# ABOUTME: Serialization, conservation checks, flux strings and rate plotting

"""Single astrochemical :class:`Reaction` for JAFF chemical networks.

A ``Reaction`` holds the symbolic rate expression, reactants, products, and
optional temperature bounds for a single astrochemical reaction.

Serialized form
---------------
The serialized form of a reaction is:

```text
"<sorted_reactant_names>__<sorted_product_names>"
```

where species names are sorted alphabetically and joined with ``"."``, and
the two sides are separated by ``"__"``.  For example
``H + H2O+ -> H2O + H+`` serializes as ``"H.H2O+__H+.H2O"``.  This canonical
form is used for hashing and duplicate detection.  Equality compares the
serialized form and the categories, so the same species under two mechanisms are two
distinct reactions; the hash uses ``serialized`` alone.

The ``"."`` species joiner (rather than ``"_"``) is required because special
pseudo-species names start with an underscore (e.g. ``_PHOTON``, ``_GRAIN``);
a ``"_"`` joiner would collide with those and make the form ambiguous.

Reaction categories
-------------------
Each reaction carries one category per axis in :attr:`Reaction.categories`
(:class:`~jaff.core.reaction.categories.ReactionCategories`): ``collision`` (``1_body``
/ ``2_body`` / ``3_body`` / ``many_body``), ``driver`` (``thermal``, ``uv``, ``x_ray``,
``cosmic_ray_photon``, ``cosmic_ray``) and ``mechanism``.  The network parser names
driver and mechanism from the source file (``None`` where it does not say); the collision
category is counted from the reactants.  Where a reaction happens follows from its
species: :attr:`Reaction.phases`.  The vocabulary and its trees live
in :mod:`jaff.core.reaction.categories`.
"""

from __future__ import annotations

from functools import cache, cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, cast

import numpy as np
from sympy import (
    Basic,
    Expr,
    Float,
    sympify,
)

from ...errors import ParserError
from ...io import JaffLogger
from ..elements import Elements
from ..species import Specie, Species
from .categories import ReactionCategories, collision, reaction_categories
from .config import PhotoConfig, ReactionConfig
from .photo_reaction import PhotoReaction
from .rate import Rate
from .reaction_energy import ReactionEnergy
from .reaction_catalysis import ReactionCatalysis
from .reaction_radiation import ReactionRadiation
from .types import RateSegment, RateSegments, ReactionSource

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

    from ...core import Network


class Reaction:
    """A single astrochemical reaction with a symbolic rate expression.

    Holds the reaction's reactants, products, symbolic rate coefficient, valid
    temperature bounds, energy change and radiation terms.  Reactions are
    normally built by :class:`~jaff.core.Network` while it parses a network
    file and are reached through ``net.reactions`` (a :class:`Reactions`
    catalogue).  Its settings (``t_cutoff``, photo-reaction options,
    shielding) are :attr:`config`: the global ``[network.reactions]`` table
    with any ``[network.reactions.reaction."<serialized>"]`` entry applied over
    it (see :meth:`~jaff.core.reaction.config.ReactionsConfig.resolve`).

    Attributes
    ----------
    net : Network
        Network the reaction belongs to.  Supplies the ``.jfunc`` auxiliary
        functions, the radiation field and the cross-section lookup.
    source : ReactionSource
        The network-file line that produced this reaction: raw ``line``, its
        line number ``nline``, ``index`` and the parser ``format``.  A
        reaction merged from several lines keeps each line on its rate
        segments (``rate_segments[i].source``); this is the first.
    reactants : Species
        Ordered species catalogue of reactant species.
    products : Species
        Ordered species catalogue of product species.
    rate : Rate
        The reaction rate per unit volume and its parts: ``rate.coefficient``,
        the SymPy rate coefficient (the photo band rate when a radiation field
        sets it, else the :attr:`rate_segments` collapsed into one expression;
        units depend on the reaction order, typically cm³ s⁻¹ for two-body
        reactions); ``rate.expanded``, the coefficient times the core reactants'
        number densities; ``rate.reduced``, the same with the coefficient as its
        symbol ``krate[r]``.  Used by every equation builder.
    tmin : float or None
        Minimum gas temperature at which the rate is valid (Kelvin), from the
        lowest rate segment.  ``None`` means no lower bound.  Read-only.
    tmax : float or None
        Maximum gas temperature at which the rate is valid (Kelvin), from the
        highest rate segment.  ``None`` means no upper bound.  Read-only.
    config : ReactionConfig
        The reaction's resolved settings, every key set: ``t_cutoff``
        (out-of-range behaviour of the rate segments, see
        :class:`~jaff.core.reaction.types.RateSegments`), ``duplicate_policy``
        and ``photo`` (``pi_database``, ``override_custom_rate``,
        ``override_custom_cross_section``, ``use_proxy_photoreaction``,
        ``shielding``).  Read-only.
    rate_segments : RateSegments
        Per-temperature-range rate pieces.  A single-range reaction holds one
        segment; reactions merged across disjoint ranges accumulate several,
        collapsed into ``rate.coefficient`` (``rate_segments.equivalent_rate``).
        Change the rates through it (``map_rates``, ``Reactions.add_rate``).
    verbatim : str
        Human-readable string ``"R1 + R2 -> P1 + P2"``.
    index : int
        File-side source number (``source_index``) of the reaction, i.e. its
        file-order row number.  Stable per parsed row and gapped when rows
        merge (``duplicate_policy`` or a temperature-range merge), so it is
        NOT a valid array subscript.  Used for ``.jfunc`` lookups (``chemRateCoeffN``,
        ``deltaEN``, ...; see :meth:`function`) and
        :meth:`Reactions.by_source_index`.
    catalogue_index : int
        Dense 0..count-1 position of this reaction in the parent ``Reactions``
        catalogue, assigned by :meth:`Reactions.add`.  Safe to use as an array
        subscript in generated code (what the ``reaction_idx`` template
        property emits).  ``-1`` until catalogued.
    categories : ReactionCategories
        The reaction's category on each axis (collision, driver, mechanism);
        see :mod:`jaff.core.reaction.categories`.
    serialized : str
        Canonical name-level (isomer-sensitive) form
        ``"<sorted_reactants>__<sorted_products>"``; see :meth:`serialize`.
    serialized_exploded : str
        Like ``serialized`` but built from the atom-level serialized forms of
        each species (isomer-insensitive comparison); see
        :meth:`serialize_exploded`.
    photo : PhotoReaction or None
        The photo-reaction component, ``None`` for non-photo reactions: its
        resolved photo settings (``photo.config``, the same object as
        ``config.photo``), cross sections (``photo.xsec``), per-band data
        (``photo.bands``, ``photo.band_xsecs``), ``custom_rad_rate`` and
        ``shielding_tables``.  See :class:`PhotoReaction`.
    rad : ReactionRadiation
        The reaction's radiation component: the radiation it emits
        (``rad.spectral_yield``, its ``.jfunc`` ``spectralYield<N>``
        function, erg eV⁻¹ per event as a function of ``ph_E``, or ``None``)
        and its per-group integrals (``rad.group_yields``, set when a
        radiation field is configured).  Any reaction type can emit, not only
        photo reactions.  See :class:`ReactionRadiation`.
    catalysis : ReactionCatalysis
        The reaction's catalysis component: whether a catalyst (``@GRAIN``)
        takes part (``catalysis.is_catalysed``) and which
        (``catalysis.catalyst``).  See :class:`ReactionCatalysis`.
    energy : ReactionEnergy
        The reaction's energy component: the energy one event adds to the gas
        (``energy.per_event``, erg: the ``.jfunc`` ``deltaE<N>``, else the
        energy-change plugin, else the file's value, else 0) and the
        reaction's term of ``dE/dt`` (``energy.change()``).  See
        :class:`ReactionEnergy`.

    Notes
    -----
    For a photo reaction the constructor also looks up its cross sections
    (from a ``.jfunc`` ``photoCrossSection<N>`` function or the
    cross-section databases) and, when the network has a radiation field,
    replaces ``rate.coefficient`` with the sum of its per-band rate
    coefficients.  A photo reaction whose rate comes from a ``.jfunc``
    ``chemRateCoeff<N>`` keeps that rate (``photo.custom_rad_rate`` is ``True``)
    and is not coupled to the bands, unless ``override_custom_rate`` is set.

    Two reactions compare equal when both their :attr:`serialized` form and
    :attr:`categories` match; ordering and hashing use :attr:`serialized` alone.
    Only a reaction driven by ``uv`` photons gets a :attr:`photo` component.

    Examples
    --------
    >>> from jaff import Network
    >>> net = Network("h_photoionization")
    >>> rxn = net.reactions["H+.e-__H"]
    >>> rxn.verbatim
    'H+ + e- -> H'
    >>> rxn.categories.key, rxn.index, rxn.catalogue_index
    ('2_body|-|-', 1, 1)
    >>> rxn.rate.coefficient
    2.63e-13/(tgas/10000.0)**0.7
    >>> net.reactions[0].categories.driver
    Category('uv')
    """

    def __init__(
        self,
        net: "Network",
        reactants: list[Specie],
        products: list[Specie],
        rate_coefficient: Expr,
        tmin: float | None,
        tmax: float | None,
        source: ReactionSource,
        dE: Expr | None = None,
        categories: ReactionCategories | None = None,
        metadata: dict | None = None,
        notes: dict[str, str] | None = None,
    ):
        """Construct a ``Reaction`` from its species and rate.

        Parameters
        ----------
        net : Network
            Network the reaction belongs to; supplies the auxiliary functions,
            radiation field and cross-section lookup.
        reactants : list[Specie]
            Reactant species (may contain duplicates for three-body reactions).
        products : list[Specie]
            Product species (may contain duplicates).
        rate_coefficient : Basic
            SymPy expression for the rate coefficient.
        tmin : float or None
            Lower temperature bound in Kelvin, or ``None``.
        tmax : float or None
            Upper temperature bound in Kelvin, or ``None``.
        source : ReactionSource
            The network-file line that produced this reaction.  Its ``index``
            becomes the reaction's ``index``.
        dE : Expr or None, optional
            Energy change per event (erg).  A ``.jfunc`` ``deltaE<N>``
            function takes precedence; ``None`` (default) without one means
            zero.
        categories : ReactionCategories or None, optional
            The reaction's categories, as the network builds them from the
            parser's names.  ``None`` (default) counts the collision from the
            reactants and leaves driver and mechanism unset.
        metadata : dict or None, optional
            Parser-private data attached at parse time; ``None`` (default)
            starts empty.
        notes : dict or None, optional
            What the network file says about the rate (e.g. UMIST's source
            type and reference); the first rate segment's
            :attr:`~jaff.core.reaction.types.RateSegment.notes` entry.  ``None``
            (default) or ``{}`` records nothing.

        Raises
        ------
        ParserError
            For invalid photo-reaction or shielding configuration (e.g. a
            ``pi_database`` set on a reaction whose cross section comes from
            a ``photoCrossSection<N>`` function), or an energy change depending
            on ``ph_E`` with no band photons to average it over (see
            :meth:`ReactionEnergy.compute`).
        """
        self.logger = JaffLogger().get_logger()
        self.net: "Network" = net
        self._metadata: dict = metadata if metadata is not None else {}
        self.source: ReactionSource = source
        self.index: int = source.index
        self.__check_functions()
        self.reactants: Species = Species(reactants, check_length=False)
        self.products: Species = Species(products, check_length=False)
        self.serialized: str = self.serialize(self.reactants, self.products)
        self.config: ReactionConfig = self.net.reactions.config.resolve(self.serialized)
        self.rate_segments: RateSegments = RateSegments(
            self,
            [
                RateSegment(
                    rate_coefficient, tmin, tmax, source, (notes,) if notes else ()
                )
            ],
        )
        model_dE = self.model("energy_change")
        self.energy: ReactionEnergy = ReactionEnergy(
            self,
            model_dE if model_dE is not None else (dE if dE is not None else Float(0.0)),
        )
        self.rad: ReactionRadiation = ReactionRadiation(self)
        self.catalysis: ReactionCatalysis = ReactionCatalysis(self)
        # verbatim is the "R1 + R2 -> P1 + P2" form built from the species
        # names; source.line keeps the raw source line
        self.verbatim: str = self.get_verbatim()
        self.catalogue_index: int = -1

        self.serialized_exploded: str = self.serialize_exploded()
        # The categories are concluded by the parser and supplied here, not
        # inferred from the rate expression.
        self.categories: ReactionCategories = (
            categories
            if categories is not None
            else reaction_categories(
                collision=collision([r.name for r in self.reactants]),
                driver=None,
                mechanism=None,
            )
        )

        uv = self.categories.driver is not None and self.categories.driver.name == "uv"
        self.photo: PhotoReaction | None = (
            PhotoReaction(self, self.__photo_config()) if uv else None
        )
        if self.photo is not None:
            self.photo.compute()

        self.rad.compute()
        self.energy.compute()

    def __repr__(self):
        """Return detailed string representation of this reaction.

        Returns
        -------
        str
            String of the form ``"ReactionObject(<verbatim>)"``.
        """
        return f"ReactionObject({self.verbatim})"

    def __str__(self):
        """Return the human-readable verbatim reaction string.

        Returns
        -------
        str
            Verbatim form ``"R1 + R2 -> P1 + P2"``.
        """
        return self.verbatim

    def __eq__(self, other):
        """Check equality by comparing serialized (name-level) forms and categories.

        Two reactions are equal when both :attr:`serialized` and
        :attr:`categories` match.

        Parameters
        ----------
        other : Reaction
            Reaction to compare against.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            If *other* is not a ``Reaction`` instance.
        """
        if not isinstance(other, Reaction):
            raise TypeError(
                f"'==' not supported between instances of 'Reaction' and '{other}'"
            )

        return self.serialized == other.serialized and self.categories == other.categories

    def __hash__(self):
        """Return hash based on the serialized (name-level) form.

        The categories are not hashed, so reactions that differ only in their
        categories share a hash (but compare unequal).

        Returns
        -------
        int
        """
        return hash(self.serialized)

    def __lt__(self, other):
        """Compare reactions lexicographically by serialized form.

        Parameters
        ----------
        other : Reaction
            Reaction to compare against.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            If *other* is not a ``Reaction`` instance.
        """
        if not isinstance(other, Reaction):
            raise TypeError(
                f"'<' not supported between instances of 'Reaction' and '{other}'"
            )

        return self.serialized < other.serialized

    def function(self, kind: str) -> Expr | None:
        """The reaction's ``.jfunc`` ``<kind><N>`` function, read as a network input.

        ``<N>`` is :attr:`index`; e.g. ``function("deltaE")`` is the reaction's
        ``deltaE<N>``, with its parameters read as network quantities (see
        :meth:`~jaff.core.prescription.Prescription.value`).

        Parameters
        ----------
        kind : str
            The function kind (case-insensitive): ``"chemRateCoeff"``, ``"deltaE"``,
            ``"photoCrossSection"``, ``"spectralYield"``, ...

        Returns
        -------
        sympy.Expr or None
            The standardized function, or ``None`` when the ``.jfunc`` file
            defines none for this reaction.

        Examples
        --------
        >>> from jaff import Network
        >>> net = Network("GOW")
        >>> rxn = net.reactions.by_source_index(0)
        >>> rxn.verbatim
        'H + _CR -> H+ + e-'
        >>> rxn.function("deltaE") is None, rxn.function("photoCrossSection") is None
        (False, True)
        """
        name = f"{kind}{self.index}"
        prescriptions = self.net.prescriptions

        return prescriptions[name].value() if name in prescriptions else None

    MODEL_KINDS: ClassVar[dict[str, str]] = {
        "energy_change": "deltaE",
        "rate_coefficient": "chemRateCoeff",
    }
    """The kinds :meth:`model` resolves, each with its ``.jfunc`` function kind."""

    def model(self, kind: str) -> Expr | None:
        """The reaction's *kind* model: its ``.jfunc`` function, else its plugin's value.

        The ``.jfunc`` function (e.g. ``deltaE<N>`` for ``"energy_change"``,
        ``chemRateCoeff<N>`` for ``"rate_coefficient"``) takes preference; without
        one, the plugin the reaction's config selects (``thermodynamics.energy_change``,
        ``rate_coefficient``) gives the value.  ``None`` when neither exists: the
        caller falls back (for the energy change: the network file's value, else 0;
        for the rate coefficient: the network file's rate).

        Parameters
        ----------
        kind : str
            One of :attr:`MODEL_KINDS` (``"energy_change"``, ``"rate_coefficient"``).

        Returns
        -------
        sympy.Expr or None

        Raises
        ------
        ValueError
            If *kind* is not one of :attr:`MODEL_KINDS`.
        """
        if kind not in self.MODEL_KINDS:
            raise ValueError(
                f"Unknown model kind {kind!r}; expected one of: "
                f"{', '.join(self.MODEL_KINDS)}"
            )

        function = self.function(self.MODEL_KINDS[kind])
        if function is not None:
            return function

        if kind == "rate_coefficient":
            return self.__plugin_rate_coefficient()

        return self.__plugin_energy_change()

    def __plugin_rate_coefficient(self) -> Expr | None:
        """The rate coefficient of the plugin ``rate_coefficient`` selects."""
        table = self.config.rate_coefficient
        if table is None:
            return None

        # Local import: the plugin registry imports the reaction config.
        from .rate_coefficient import rate_coefficient_function

        plugin = rate_coefficient_function(table.type, self.serialized)

        return plugin.rate_coefficient(self)

    def apply_rate_coefficient_plugin(self) -> None:
        """Replace the rate with the one its ``rate_coefficient`` plugin gives, if any.

        The plugin's expression, standardized, becomes the only rate segment (no
        temperature range).  A ``.jfunc`` ``chemRateCoeff<N>`` takes preference: the
        rate is kept and a warning names the ignored plugin.  Called once by
        :meth:`Reactions.apply_rate_coefficients
        <jaff.core.reaction.Reactions.apply_rate_coefficients>`, before ``rc_<N>``
        references are linked.
        """
        table = self.config.rate_coefficient
        if table is None:
            return

        if self.function("chemRateCoeff") is not None:
            self.logger.warning(
                f"{self.verbatim}: chemRateCoeff{self.index} takes preference over "
                f"the rate_coefficient plugin {table.type!r}, which is ignored"
            )
            return

        rate = self.__plugin_rate_coefficient()
        assert rate is not None  # the table is set
        rate = self.net.symbols.standardize(rate)
        self.rate_segments = RateSegments(
            self, [RateSegment(rate, None, None, self.source)]
        )

    def __plugin_energy_change(self) -> Expr | None:
        """The energy change of the plugin ``thermodynamics.energy_change`` selects."""
        thermodynamics = self.config.thermodynamics
        table = thermodynamics.energy_change if thermodynamics is not None else None
        if table is None:
            return None

        # Local import: the plugin registry imports the reaction config.
        from ...physics.thermodynamics.energy_change import energy_change_function

        return energy_change_function(table.type, self.serialized).energy_change(self)

    def expressions(self) -> list[Expr]:
        """Every expression the reaction and its components hold.

        Its rate segments, then those of :attr:`energy`, :attr:`rad` and
        :attr:`photo` (see their ``expressions``).  :meth:`substitute` changes
        exactly these.

        Returns
        -------
        list[Expr]
            The expressions.
        """
        exprs = [seg.rate for seg in self.rate_segments]
        exprs += self.energy.expressions()
        exprs += self.rad.expressions()
        if self.photo is not None:
            exprs += self.photo.expressions()

        return exprs

    def substitute(self, mapping: Mapping[Basic, Basic]) -> None:
        """Apply *mapping* (``xreplace``) to every expression in :meth:`expressions`.

        Parameters
        ----------
        mapping : Mapping[Basic, Basic]
            Old symbol or expression to its replacement.
        """
        self.rate_segments.map_rates(lambda rate: cast(Expr, rate.xreplace(mapping)))
        self.energy.substitute(mapping)
        self.rad.substitute(mapping)
        if self.photo is not None:
            self.photo.substitute(mapping)

    def __check_functions(self) -> None:
        """Reject a reaction with both a custom rate and a custom cross section."""
        prescriptions = self.net.prescriptions
        if (
            f"chemratecoeff{self.index}" in prescriptions
            and f"photocrosssection{self.index}" in prescriptions
        ):
            raise ParserError(
                "A reaction cannot have both a chemRateCoeff and a photoCrossSection "
                "auxiliary function"
            )

    def __photo_config(self) -> PhotoConfig:
        """The resolved photo settings (always set once resolved)."""
        photo = self.config.photo
        assert photo is not None, f"{self}: unresolved config"

        return photo

    @property
    def tmin(self) -> float | None:
        """Lower temperature bound of the lowest rate segment (K); see the attributes."""
        return self.rate_segments.sort()[0].tmin

    @property
    def tmax(self) -> float | None:
        """Upper temperature bound of the highest rate segment (K); see the attributes."""
        return self.rate_segments.sort()[-1].tmax

    @cached_property
    def rate(self) -> Rate:
        """Reaction rate per unit volume, ``rate.coefficient · Π nden[reactants]``.

        A :class:`~jaff.core.reaction.Rate`: ``rate.expanded`` writes the rate
        coefficient out, ``rate.reduced`` uses its symbol ``krate[r]``.  The densities
        are those (``net.symbols.ndens``) of the core reactants; pseudo-species such as
        ``_PHOTON`` or ``_CR`` carry no density.

        Returns
        -------
        Rate

        Examples
        --------
        >>> from jaff import Network
        >>> net = Network("h_photoionization")
        >>> net.reactions["H+.e-__H"].rate.expanded
        1.65941781598291e-10*nden[1]*nden[2]/tgas**0.7
        """
        return Rate(self)

    @cached_property
    def species(self) -> Species:
        """All unique species involved in this reaction (reactants ∪ products).

        Merges the reactant and product catalogues without double-counting a
        species that appears on both sides.  Cached after the first access.

        Returns
        -------
        Species
        """
        return Species(list(set(self.reactants._list) | set(self.products._list)))

    @property
    def phases(self) -> frozenset[str]:
        """The phases of the reaction's real species (reactants and products).

        ``{"gas"}`` for a gas-phase reaction, ``{"gas", "ice"}`` for a freeze-out
        or a desorption, ``{"gas", "grain"}`` for grain charging; special species
        (``_PHOTON``, the ``@GRAIN`` catalyst) have none.

        Returns
        -------
        frozenset[str]
            Values of :data:`~jaff.core.species._grammar.PHASES`.

        Examples
        --------
        >>> from jaff import Network
        >>> net = Network("h_photoionization")
        >>> sorted(net.reactions[0].phases)
        ['gas']
        """
        return frozenset(
            s.phase for s in (*self.reactants, *self.products) if not s.is_special
        )

    @cached_property
    def elements(self) -> Elements:
        """All elements present across reactants and products.

        Cached after the first access.

        Returns
        -------
        Elements
            Catalogue of every unique chemical element in the reaction's
            reactants and products.
        """
        return Elements([*self.reactants, *self.products])

    def is_isomer_version(self, other: "Reaction") -> bool:
        """Check whether *other* is an isomer variant of this reaction.

        Two reactions are considered isomer versions of each other when they
        involve the same set of atoms on each side (same ``serialized_exploded``
        form) but differ in at least one species name.

        Parameters
        ----------
        other : Reaction
            The reaction to compare against.

        Returns
        -------
        bool
            ``True`` if *other* is an isomeric version of this reaction (e.g.
            the same reaction with HOC+ in place of HCO+).
        """
        # Atom-level comparison ignores isomer distinctions (e.g. HCO+ ≡ HOC+).
        is_same_serialized = self.serialized_exploded == other.serialized_exploded

        # Name-level comparison detects the isomer distinction.
        rp1 = sorted([x.name for x in self.reactants._list + self.products._list])
        rp2 = sorted([x.name for x in other.reactants._list + other.products._list])
        has_different_species_names = rp1 != rp2

        return is_same_serialized and has_different_species_names

    def serialize_exploded(self) -> str:
        """Build the atom-level serialized form (isomer-insensitive).

        Each species is replaced by its ``Specie.serialized`` form (e.g.
        H2O+ → ``"+/H/H/O"``), then species tokens are sorted and joined
        with ``"."``.  Reactants and products are separated by ``"__"``.
        Two reactions that differ only in isomers (e.g. HCO+ vs HOC+) share
        this form.

        Returns
        -------
        str
            Atom-level canonical key, e.g. ``"+/H/H/O.H__+/H.H/H/O"`` for
            ``H + H2O+ -> H2O + H+``; also stored as
            :attr:`serialized_exploded`.
        """
        sr = ".".join(sorted([x.serialized for x in self.reactants]))
        sp = ".".join(sorted([x.serialized for x in self.products]))

        return f"{sr}__{sp}"

    @staticmethod
    def serialize(
        reactants: Species | list[Specie],
        products: Species | list[Specie],
    ) -> str:
        """Build the name-level serialized form (isomer-sensitive).

        Species names are sorted alphabetically and joined with ``"."``.
        Reactants and products are separated by ``"__"``.  The ``"."``
        joiner (not ``"_"``) is used because special pseudo-species names
        start with ``_`` (e.g. ``_PHOTON``).  A static method: the instance's form is
        stored as :attr:`serialized`.

        Parameters
        ----------
        reactants : Species or list[Specie]
            Reactant species.
        products : Species or list[Specie]
            Product species.

        Returns
        -------
        str
            Name-level canonical key, e.g. ``"H.H2O+__H+.H2O"`` for
            ``H + H2O+ -> H2O + H+``.

        Examples
        --------
        >>> from jaff import Network
        >>> from jaff.core.reaction import Reaction
        >>> net = Network("h_photoionization")
        >>> rxn = net.reactions[0]
        >>> Reaction.serialize(rxn.reactants, rxn.products)
        'H._PHOTON__H+.e-'
        """
        sr = ".".join(sorted([r.name for r in reactants]))
        sp = ".".join(sorted([p.name for p in products]))

        return f"{sr}__{sp}"

    @cache
    def normalized_proxy_reaction_str(self):
        """Serialize the reaction with proxy markers stripped from species names.

        Any reactant or product whose name ends in the proxy marker ``"x"`` has
        that trailing character removed, and the resulting species are
        re-serialized.  The returned string is used as the cross-section lookup
        key for proxy photo-reactions.

        Returns
        -------
        str
            The serialized reaction string with proxy markers removed.
        """
        rs = [Specie(r.name[:-1]) if r.name.endswith("x") else r for r in self.reactants]
        ps = [Specie(p.name[:-1]) if p.name.endswith("x") else p for p in self.products]

        return self.serialize(rs, ps)

    def check_mass(self) -> bool:
        """Return ``True`` if mass is conserved within one electron mass.

        The tolerance (9.1093837e-28 g) is chosen to accommodate reactions
        that appear to gain or lose a single electron mass due to ionisation
        (the electron mass is negligible for chemistry purposes).

        Returns
        -------
        bool
            ``True`` if the reactant–product mass difference is below
            9.1093837e-28 g.
        """
        return (
            abs(
                np.sum([r.mass for r in self.reactants])
                - np.sum([p.mass for p in self.products])
            )
            < 9.1093837e-28
        )

    def check_charge(self) -> bool:
        """Return ``True`` if the net charge is conserved.

        Returns
        -------
        bool
            ``True`` if the summed reactant charge equals the summed product
            charge.
        """
        return (
            np.sum([x.charge for x in self.reactants])
            - np.sum([x.charge for x in self.products])
        ) == 0

    def get_verbatim(self) -> str:
        """Return a human-readable reaction string ``"R1 + R2 -> P1 + P2"``.

        Built from the species names (pseudo-species included); the same
        string is stored as :attr:`verbatim`.

        Returns
        -------
        str
            E.g. ``"H + _PHOTON -> H+ + e-"``.
        """
        return (
            f"{' + '.join([x.name for x in self.reactants])}"
            " -> "
            f"{' + '.join([x.name for x in self.products])}"
        )

    def get_latex(self) -> str:
        """Return a LaTeX-formatted reaction equation wrapped in ``$...$``.

        Reactants and products are joined with ``+`` and separated by
        ``\\,\\to\\,``; each species is formatted by its own
        :meth:`Specie.latex`.  Used as the panel title by
        :meth:`plot_rate_coefficient`.

        Returns
        -------
        str
            Inline-math LaTeX string, e.g.
            ``"${\\rm H^{+}} + {\\rm e^{-}}\\,\\to\\,{\\rm H}$"``.
        """
        latex = (
            f"{' + '.join([r.latex() for r in self.reactants])}"
            "\\,\\to\\,"
            f"{' + '.join([x.latex() for x in self.products])}"
        )
        return f"${latex}$"

    def get_flux_expression(
        self,
        idx: int = 0,
        rate_variable: str = "k",
        species_variable: str = "y",
        brackets: str = "[]",
        idx_prefix: str = "",
    ) -> str:
        """Return a source-code string for the reaction flux.

        The flux has the form ``k[idx] * y[idx_R1] * y[idx_R2] * ...``,
        where ``idx_Ri`` is derived from each core reactant's ``fidx``
        attribute.  Special pseudo-species (``_PHOTON``, ``_CR``, ...) are
        excluded — they carry the reaction's identity but not its kinetics.

        Parameters
        ----------
        idx : int, optional
            Index into the rate-coefficient array, by default ``0``.
        rate_variable : str, optional
            Name of the rate array variable, by default ``"k"``.
        species_variable : str, optional
            Name of the species density array variable, by default ``"y"``.
        brackets : str, optional
            Two-character string whose first character is the left bracket and
            second is the right bracket (e.g. ``"[]"`` or ``"()"``),
            by default ``"[]"``.
        idx_prefix : str, optional
            Optional prefix prepended to each species index token, by default
            ``""``.

        Returns
        -------
        str
            E.g. ``"k[0] * y[idx_hj] * y[idx_e]"`` for ``H+ + e- -> H``.

        Raises
        ------
        ValueError
            If *brackets* is not exactly 2 characters.
        """
        if len(brackets) != 2:
            raise ValueError(
                f"brackets must be a string of length 2, e.g. '[]'; got {brackets!r}"
            )

        lb, rb = brackets[0], brackets[1]
        flux = f"{rate_variable}{lb}{idx}{rb} * " + " * ".join(
            [
                f"{species_variable}{lb}{idx_prefix + x.fidx}{rb}"
                for x in self.reactants.core
            ]
        )

        return flux

    def has_any_species(self, species: list[Specie | str] | str | Specie) -> bool:
        """Return ``True`` if *any* of *species* appear in reactants or products.

        Parameters
        ----------
        species : list[Specie | str] | str | Specie
            One or more species (objects or names) to test.

        Returns
        -------
        bool
            ``True`` if at least one of *species* is in this reaction.
        """
        sp_list: list[str] = []
        if isinstance(species, Specie):
            sp_list.append(species.name)
        elif isinstance(species, str):
            sp_list.append(species)
        elif isinstance(species, list):
            sp_list = [sp.name if isinstance(sp, Specie) else sp for sp in species]

        return any(
            [x.name in sp_list for x in self.reactants._list + self.products._list]
        )

    def has_reactant(self, species: list[Specie | str] | str | Specie) -> bool:
        """Return ``True`` if *all* of *species* appear in the reactants.

        Parameters
        ----------
        species : list[Specie | str] | str | Specie
            One or more species (objects or names) to test.

        Returns
        -------
        bool
            ``True`` if every one of *species* is among the reactants.
        """
        sp_list: list[str] = []
        if isinstance(species, Specie):
            sp_list.append(species.name)
        elif isinstance(species, str):
            sp_list.append(species)
        elif isinstance(species, list):
            sp_list = [sp.name if isinstance(sp, Specie) else sp for sp in species]

        return all([s in self.reactants for s in sp_list])

    def has_product(self, species: list[Specie | str] | str | Specie) -> bool:
        """Return ``True`` if *all* of *species* appear in the products.

        Parameters
        ----------
        species : list[Specie | str] | str | Specie
            One or more species (objects or names) to test.

        Returns
        -------
        bool
            ``True`` if every one of *species* is among the products.
        """
        sp_list: list[str] = []
        if isinstance(species, Specie):
            sp_list.append(species.name)
        elif isinstance(species, str):
            sp_list.append(species)
        elif isinstance(species, list):
            sp_list = [sp.name if isinstance(sp, Specie) else sp for sp in species]

        return all([s in self.products for s in sp_list])

    def get_code(self, lang="cpp") -> str:
        """Generate source code for the reaction rate expression.

        Parameters
        ----------
        lang : str, optional
            Target programming language, by default ``"cpp"``.
            Supported values: ``"python"``, ``"c"``, ``"cxx"``,
            ``"fortran"``, ``"rust"``, ``"julia"``, ``"r"``, and the aliases
            ``"py"``, ``"cpp"``, ``"c++"``, ``"f90"``, ``"rs"``, ``"jl"``.

        Returns
        -------
        str
            Source code string for the rate expression (of
            :meth:`get_sympy`).  Unknown functions are printed as calls.

        Raises
        ------
        InvalidLanguageError
            If *lang* is not one of the supported language keys.
        """
        from ...codegen import Language

        language = Language(lang)

        return language.code(self.get_sympy())

    def get_sympy(self) -> Basic:
        """Return the rate as a canonical SymPy expression.

        The ``rate.coefficient`` passed through ``sympify``; it can go
        straight to SymPy's code printers or differentiation routines.

        Returns
        -------
        Basic
        """
        return sympify(self.rate.coefficient)

    def plot_rate_coefficient(self, **kwargs: Any) -> tuple[plt.Figure, Any] | None:
        """Plot the rate coefficient as a function of gas temperature.

        Forwards to :func:`jaff.plotting.plot_rates` with this reaction as the
        only item; every ``plot_rates`` keyword is accepted (``grid``, ``tmin``,
        ``tmax``, ``xscale``, ``yscale``, ``labels``, ``style``, ``palette``,
        ``save``, ``show``, ``close`` ...).
        The panel is titled with the LaTeX reaction equation (see
        :meth:`get_latex`).

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray] or None
            ``(fig, axes)``, or ``None`` if the rate cannot be evaluated
            numerically (e.g. a photo reaction, whose rate carries the
            symbolic radiation-density variable).

        Notes
        -----
        The temperature axis spans [``tmin``, ``tmax``] on a log scale.
        When the ``tmin`` or ``tmax`` keyword is not given, the reaction's own
        bound is used, and when that is ``None``, 2.73 K and 1e6 K
        respectively.

        Examples
        --------
        >>> from jaff import Network
        >>> net = Network("GOW")
        >>> fig, axes = net.reactions["H+.e-__H"].plot_rate_coefficient(
        ...     tmin=10, tmax=1e4, save="rate.pdf", show=False
        ... )
        """
        from ...plotting import plot_rates

        return plot_rates(self, **kwargs)
