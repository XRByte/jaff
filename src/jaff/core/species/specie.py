# ABOUTME: Specie class: one chemical species' name, prefix, phase, mass, composition
# ABOUTME: and charge; parses formulas into exploded atom lists and serialized forms

"""Single chemical species (:class:`Specie`) for JAFF networks.

A *specie* is a single molecular or atomic entity present in a reaction
network.  Each ``Specie`` instance carries its chemical name, mass (CGS),
elemental composition (the ``exploded`` atom list), charge, and a canonical
serialized form used for identity comparisons.

The serialized form sorts atom tokens alphabetically and joins them with
``"/"``.  For example ``H2O+`` becomes ``"+/H/H/O"`` — so structural isomers
(e.g. HCO+ and HOC+) share the same serialized form.

The ``fidx`` attribute encodes the species name as a C/Fortran-compatible
identifier (``"idx_X"`` for most species; ``"idx_e"`` for electrons).
"""

from __future__ import annotations

import re
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING, Mapping

from ...chemistry import periodic_table
from ...errors import ParserError
from ...io import JaffLogger
from ..elements import Elements
from ._grammar import prefixes, split_name
from ._names import data_name, is_catalyst, is_special

if TYPE_CHECKING:
    import logging

    from ...physics.thermodynamics import SpecieThermodynamics
    from ..elements import Element


class Specie:
    """A single chemical species in a JAFF reaction network.

    A ``Specie`` represents an atom, molecule, ion, grain or special
    pseudo-species.  On construction the name is parsed to determine the
    elemental composition, total mass, net charge and LaTeX formatting.  An
    independent ``Specie`` can be created outside of a network; the *index*
    then only matters when it belongs to a :class:`Species` catalogue.

    Attributes
    ----------
    name : str
        Species name, ``[prefix-]formula[charge][(phase)]`` (e.g. ``"H2O+"``,
        ``"o-H2"``, ``"CO(ice)"``, ``"e-"``).
    prefix : str or None
        Name prefix letter (``"o"`` in ``o-H2``, ``"c"`` in ``c-C3H2``), a key of
        :func:`~jaff.core.species._grammar.prefixes`; ``None`` without one.
    formula : str
        The formula without prefix, charge or phase tag (``"H3"`` for ``o-H3+``).
    phase : str
        Where the species is: ``"gas"`` (no tag), ``"ice"``, ``"surf"``,
        ``"bulk"``, or ``"grain"`` (grain species).
    mass : float or None
        Total mass in grams (CGS), summed over constituent atoms.  Populated
        by the constructor, so it is always a ``float`` on a constructed
        instance.
    exploded : list[str]
        Sorted list of atomic symbols with repetition
        (e.g. ``["H", "H", "O"]`` for H2O).  Charge tokens (``"+"``, ``"-"``)
        are included so that the serialized form encodes charge; the prefix and
        phase hold no atoms (``p-H2(ice)`` gives ``["H", "H"]``).
    charge : int
        Net charge in units of elementary charge.  Trailing ``"+"`` or
        ``"-"`` characters at the end of *name* are counted; ``e-`` always
        has charge ``-1``.
    index : int
        Position of this species in the parent ``Species`` catalogue.
    fidx : str
        Flat index identifier, safe for use in generated C/Fortran/Python
        source.  ``"+"`` maps to ``"j"`` and ``"-"`` maps to ``"k"``, so
        H2O+ becomes ``"idx_h2oj"``; a prefix is spelled as its meaning and a
        phase tag appended (``p-H2(ice)`` gives ``"idx_para_h2_ice"``).
        Electrons are special-cased to ``"idx_e"``.
    serialized : str
        Canonical form built by sorting *exploded*, the prefix (``"o-"``) and the
        phase tag (``"(ice)"``) and joining with ``"/"``.  Isomers without a
        prefix share the same serialized form (e.g. HCO+ and HOC+ both become
        ``"+/C/H/O"``).
    elements : Elements
        Lazy-loaded ``Elements`` collection for this single species.
    thermodynamics : SpecieThermodynamics or None
        Thermodynamic properties under the network's EOS (adiabatic index),
        attached by :class:`~jaff.physics.thermodynamics.Thermodynamics`; ``None``
        for a species outside a network or an EOS without per-species properties.

    Raises
    ------
    KeyError
        If *name* contains a token that is not a known element symbol (or
        stoichiometric number) in the mass dictionary.

    Examples
    --------
    >>> from jaff.core.species import Specie
    >>> sp = Specie("H2O+")
    >>> sp.exploded
    ['+', 'H', 'H', 'O']
    >>> sp.serialized
    '+/H/H/O'
    >>> sp.charge
    1
    >>> sp.fidx
    'idx_h2oj'
    >>> Specie("HCO+").serialized == Specie("HOC+").serialized
    True
    """

    _ATTRS: frozenset[str] = frozenset(
        {
            "name",
            "prefix",
            "formula",
            "phase",
            "mass",
            "exploded",
            "charge",
            "index",
            "fidx",
            "serialized",
            "elements",
        }
    )

    def __init__(self, name: str, index: int = 0):
        """Construct a ``Specie`` and immediately parse its composition.

        Parameters
        ----------
        name : str
            Species name, ``[prefix-]formula[charge][(phase)]``.  The electron must
            be given as ``"e-"``; the names ``"E"``, ``"E-"`` and (in any case)
            ``"e"``, ``"eletron"``, ``"electrons"``, ``"el"`` and ``"els"``
            raise a fatal error.  ``"electron"`` itself is not in that list.
        index : int, optional
            Position in the parent ``Species`` catalogue, by default ``0``.

        Raises
        ------
        ParserError
            If *name* is one of the electron misspellings listed under *name*
            (the correct form is ``"e-"``), or has an unregistered prefix or an
            unknown phase tag.
        """
        self.logger: logging.Logger = JaffLogger().get_logger()
        if name.lower() in ["e", "eletron", "electrons", "el", "els"] or name in [
            "E",
            "E-",
        ]:
            raise ParserError(f"Electrons found with name: {name}. Use e- instead")

        self.prefix: str | None = None
        self.phase: str = "gas"
        self.__core: str = name.strip()
        if not is_special(self.__core):
            self.prefix, self.__core, self.phase = split_name(self.__core)
        self.mass: float | None = None
        self.exploded: list[str] = []
        self.charge: int = 0
        self.index: int = index
        self.__latex: str = ""
        self.serialized: str = ""
        self.thermodynamics: SpecieThermodynamics | None = None

        self._parse(periodic_table())
        if self.phase == "gas" and "GRAIN" in self.exploded:
            self.phase = "grain"
        self.name: str = self.__build_name()
        self.formula: str = (
            self.__core if self.__core == "e-" else self.__core.rstrip("+-")
        )
        self.fidx: str = self.get_fidx()
        self.serialize()

    @property
    def __tag(self) -> str:
        """The written phase tag (``"(ice)"``); empty for gas and grain species."""
        implied = self.phase == "gas" or (
            self.phase == "grain" and "GRAIN" in self.exploded
        )

        return "" if implied else f"({self.phase})"

    def __build_name(self) -> str:
        """The canonical name, rebuilt from the prefix, core and phase tag."""
        prefix = f"{self.prefix}-" if self.prefix else ""

        return f"{prefix}{self.__core}{self.__tag}"

    def __repr__(self):
        """Return detailed string representation of this species.

        Returns
        -------
        str
            String of the form ``"SpecieObject(<name>)"``.
        """
        return f"SpecieObject({self.name!r})"

    def __str__(self):
        """Return the species chemical name.

        Returns
        -------
        str
            Chemical name as used in the network file.
        """
        return self.name

    def __eq__(self, other):
        """Check equality by comparing species names.

        Parameters
        ----------
        other : Specie
            Species to compare against.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            If *other* is not a ``Specie`` instance.
        """
        if not isinstance(other, Specie):
            raise TypeError(
                f"'==' not supported between instances of 'Specie' and '{other}'"
            )

        return self.name == other.name

    def __hash__(self):
        """Return hash based on the species name.

        Returns
        -------
        int
        """
        return hash(self.name)

    def __lt__(self, other):
        """Compare species lexicographically by name.

        Parameters
        ----------
        other : Specie
            Species to compare against.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            If *other* is not a ``Specie`` instance.
        """
        if not isinstance(other, Specie):
            raise TypeError(
                f"'<' not supported between instances of 'Specie' and '{other}'"
            )

        return self.name < other.name

    @cached_property
    def elements(self) -> Elements:
        """Lazy ``Elements`` collection derived from this species' atoms.

        Returns
        -------
        Elements
        """
        return Elements(self)

    def get_fidx(self) -> str:
        """Compute the flat index identifier string for generated code.

        Since ``+`` and ``-`` are not valid in identifiers, they are replaced
        with ``j`` and ``k`` respectively and the result is lower-cased, giving
        a name usable in generated C, Fortran and Python source.  A prefix is
        spelled as its meaning (``o-`` as ``ortho_``) and a written phase tag is
        appended (``_ice``), so no two species share an identifier even in
        case-insensitive Fortran (``p-H2`` and ``PH2``).  Electrons (``e-``) are
        special-cased to ``"idx_e"``.

        Returns
        -------
        str
            ``"idx_e"`` for electrons; otherwise ``"idx_<name>"`` with
            ``"+"`` replaced by ``"j"`` and ``"-"`` replaced by ``"k"``.

        Examples
        --------
        >>> Specie("HCO+").get_fidx()
        'idx_hcoj'
        >>> Specie("H2O+").get_fidx()
        'idx_h2oj'
        >>> Specie("p-H2(ice)").get_fidx()
        'idx_para_h2_ice'
        >>> Specie("e-").get_fidx()
        'idx_e'
        """
        if self.name == "e-":
            return "idx_e"

        core = self.__core.replace("+", "j").replace("-", "k").lower()
        prefix = f"{prefixes()[self.prefix].lower()}_" if self.prefix else ""
        tag = self.__tag.strip("()")
        suffix = f"_{tag}" if tag else ""

        return f"idx_{prefix}{core}{suffix}"

    @property
    def is_special(self) -> bool:
        """Whether this is a special species: a pseudo-species or a catalyst.

        Pseudo-species (``_PHOTON``, ``_CR``, ``_GRAIN``, ``_DUMMY``, ...) are
        radiation/cosmic-ray/grain agents and markers; catalysts (``@GRAIN``) are
        present in a reaction and left unchanged by it.  Both carry the
        reaction's identity but do not participate in the mass-action kinetics
        or the integrated ODE state.  They are identified by a leading ``_`` or
        ``@`` — real species never start with either (underscore-suffixed
        grain/ice species such as ``H2O_DUST`` have the underscore mid-name).

        Returns
        -------
        bool
        """
        return is_special(self.name)

    @property
    def is_catalyst(self) -> bool:
        """Whether this is a catalyst (``@GRAIN``), a special species.

        A catalyst is read from the same data as its pseudo-species form
        (``@GRAIN`` from ``_GRAIN``).

        Returns
        -------
        bool
        """
        return is_catalyst(self.name)

    @property
    def is_core(self) -> bool:
        """Whether this is a core (real) species, i.e. not :attr:`is_special`.

        Returns
        -------
        bool
        """
        return not self.is_special

    def serialize(self) -> str:
        """Build and store the canonical serialized form of this species.

        The serialized form joins the sorted atoms of *exploded*, the prefix
        (``"o-"``) and the written phase tag (``"(ice)"``) with ``"/"``, which
        places isomers without a prefix into the same equivalence class while
        keeping ``o-H2``, ``H2`` and ``H2(ice)`` apart.  It is used for
        lookups and comparisons that must not depend on how the species was
        originally written.  Called automatically by the constructor.

        Returns
        -------
        str
            The serialized string (also stored in ``self.serialized``).

        Examples
        --------
        >>> Specie("H2O").serialize()
        'H/H/O'
        >>> Specie("H2O+").serialize()
        '+/H/H/O'
        >>> Specie("o-H2(ice)").serialize()
        '(ice)/H/H/o-'
        """
        extra = [f"{self.prefix}-"] if self.prefix else []
        extra += [self.__tag] if self.__tag else []
        self.serialized = "/".join(sorted(self.exploded + extra))

        return self.serialized

    def latex(self, dollars: bool = False):
        """Return a LaTeX representation of this species.

        Parameters
        ----------
        dollars : bool, optional
            When ``True``, wrap the string in ``$...$`` math delimiters,
            by default ``False``.

        Returns
        -------
        str
            LaTeX string with subscript digits, superscript charges, and
            ``\\rm`` roman font for element names.  A prefix is written
            before the formula (``o-H2`` gives ``oH_{2}``) and a phase tag after
            it (``CO(ice)``).  Suffixes ``_ORTHO``,
            ``_PARA``, ``_META`` become ``o``, ``p``, ``m`` prefixes;
            ``_DUST`` becomes an ``ice`` suffix; ``_GRAIN`` becomes ``g``.
            Repeated charges are collapsed (``Fe++`` gives ``Fe^{2+}``) and
            ``_PHOTON`` is rendered as ``\\gamma``.

        Examples
        --------
        >>> print(Specie("H2O").latex())
        {\\rm H_{2}O}
        >>> print(Specie("H2O+").latex(dollars=True))
        ${\\rm H_{2}O^{+}}$
        >>> print(Specie("H2_ORTHO").latex())
        {\\rm oH_{2}}
        >>> print(Specie("o-H3+(ice)").latex())
        {\\rm oH_{3}^{+}(ice)}
        """
        return f"${self.__latex}$" if dollars else self.__latex

    def _parse(self, table: Mapping[str, Element]) -> None:
        """Parse *name* into elemental composition, mass, and charge.

        This is called automatically during ``__init__``.  It uses a proxy
        substitution strategy to avoid ambiguous greedy matches when element
        symbols are substrings of each other (e.g. ``"C"`` inside ``"Ca"``):
        each element symbol is temporarily replaced by a unique 4-character
        proxy drawn from the alphabet ``{q, z, x, j}``, the formula is
        tokenized, then proxies are reversed back to real symbols.  Symbols
        are substituted longest-first so that multi-character symbols (e.g.
        ``"He"``) match before single-character ones (e.g. ``"H"``).

        Parameters
        ----------
        table : Mapping[str, Element]
            The periodic table (:func:`~jaff.chemistry.periodic_table`).

        Notes
        -----
        Numeric stoichiometry coefficients immediately following an element
        token are expanded into repeated atom entries (e.g. ``H2`` → ``["H",
        "H"]``).  The special coefficient ``"x"`` is treated as 1 so that
        wildcard species names are tolerated.

        Charge is determined by counting trailing ``"+"`` and ``"-"``
        characters at the *end* of the name only, which avoids misreading
        embedded signs (e.g. the lone minus in ``"e-"`` which is
        special-cased separately).
        """
        # Sort atoms longest-first so that multi-character symbols (e.g. "He")
        # are matched before single-character ones (e.g. "H").
        atoms = sorted(table.keys(), key=lambda x: len(x), reverse=True)
        ps = ["".join(x) for x in product("qzxj", repeat=4)][: len(atoms)]
        proxy = {a: p for a, p in zip(atoms, ps)}
        proxy_rev = {p: a for a, p in proxy.items()}

        # A catalyst is read as its pseudo-species (@GRAIN as _GRAIN); the prefix
        # and phase tag are already split off into their fields.
        pname = data_name(self.__core)
        for a in atoms:
            pname = pname.replace(a, f"${proxy[a]}$")

        def is_number(s: str) -> bool:
            if s == "x":
                return True
            try:
                float(s)
                return True
            except ValueError:
                return False

        alist = [x for x in pname.split("$") if x != ""]
        expl = []
        pold = None
        for p in alist:
            if not is_number(p):
                expl += [p]
            else:
                if p != "x":
                    # Repeat the previous atom (n-1) extra times to account
                    # for the first copy already appended in the previous step
                    # (an explicit count of 1, e.g. "C1", adds none).
                    expl += [pold] * (int(p) - 1)
            pold = p
        self.exploded = sorted([proxy_rev[x] for x in expl])
        self.mass = sum([table[x].mass for x in self.exploded])

        # --- Build LaTeX representation ---
        latex = data_name(self.__core)
        latex = re.sub(r"\d+", lambda m: "_{" + m.group() + "}", latex)
        # Trailing proxy marker "x" (CHx, OHx; see
        # Reaction.normalized_proxy_reaction_str) is a subscript, placed
        # before any charge; after a count it joins that subscript (C2x -> C_{2x}).
        latex = re.sub(r"_\{(\d+)\}x(?=[+-]*$)", r"_{\1x}", latex)
        latex = re.sub(r"(?<=[A-Za-z])x(?=[+-]*$)", "_{x}", latex)
        latex = re.sub(
            r"\++",
            lambda m: f"^{{{len(m.group()) if len(m.group()) > 1 else ''}+}}",
            latex,
        )
        latex = re.sub(
            r"-+",
            lambda m: f"^{{{len(m.group()) if len(m.group()) > 1 else ''}-}}",
            latex,
        )
        if "_ORTHO" in latex:
            latex = "o" + latex.replace("_ORTHO", "")
        if "_PARA" in latex:
            latex = "p" + latex.replace("_PARA", "")
        if "_META" in latex:
            latex = "m" + latex.replace("_META", "")
        if "_DUST" in latex:
            latex = latex.replace("_DUST", "") + "ice"

        latex = latex.replace("_GRAIN", "g")
        # Any remaining underscore (pseudo-species such as _PHOTON, suffixes
        # such as _BULK) is literal text, not a mathtext subscript.
        latex = re.sub(r"_(?!\{)", r"\\_", latex)

        if self.__core == "_PHOTON":
            latex = "\\gamma"

        self.__latex = f"{{\\rm {self.prefix or ''}{latex}{self.__tag}}}"

        # --- Determine net charge ---
        if self.__core == "e-":
            self.charge = -1
            return

        self.charge = 0
        name = self.__core
        # Count charge only at the end of the name so that mid-name hyphens
        # (e.g. compound names) are not misidentified as negative charges.
        while name.endswith("+") or name.endswith("-"):
            if name.endswith("+"):
                self.charge += 1
            elif name.endswith("-"):
                self.charge -= 1
            name = name[:-1]
        # self.charge = self.name.count("+") - self.name.count("-")
