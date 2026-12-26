# ABOUTME: UDFA (UMIST) colon-delimited reaction handler
# ABOUTME: Builds a rate per temperature range from the ka/kb/kc parameters

"""UDFA (UMIST) format: colon-delimited fixed-column reaction handler."""

from __future__ import annotations

import re

from ......errors import ParserError
from .._categories import categories


class UdfaReaction:
    """UDFA colon-delimited reaction line handler."""

    name = "udfa"
    priority = 50
    is_reaction = True

    #: A UDFA line starts with its index and a colon (a ``:`` elsewhere, e.g. in a KROME
    #: rate's ``n(:)`` or ``if(...):``, is not UDFA).
    global_re = re.compile(r"^\s*\d+\s*:")

    local_re = re.compile(
        r"^\s*\d+\s*:"
        r"\s*(?P<rtype>[^:]*?)\s*:"
        r"\s*(?P<reactants>(?:[^:]*:){2})"
        r"\s*(?P<products>(?:[^:]*:){4})"
        r"\s*(?P<flag>[^:]*)\s*:"
        r"\s*(?P<blocks>.*)$"
    )

    _MIN_FIELDS_PER_RANGE = 5

    _ZETA0 = 1.36e-17
    _ALBEDO = 0.5

    SPECIAL_MAP = {
        "CR": "_CR",
        "CRP": "_CRP",
        "CRPHOT": "_CRPHOT",
        "PHOTON": "_PHOTON",
    }

    def parse(self, line: str, nline: int, state: dict, file) -> list[dict]:
        """Parse a UDFA (UMIST/RATE22)-format reaction line into segment records.

        Extracts the reaction type, reactants, products, and the declared
        number of temperature ranges.  One parameter block (rate coefficients
        ``ka``, ``kb``, ``kc`` and temperature bounds) follows per range; each
        becomes its own segment record with shared participants and provenance.
        A block repeating an earlier block of the same line (same range and
        parameters, as UMIST 7244 and 7246 do) is one range: it is kept once and
        the line number is added to ``state["repeated_ranges"]`` for a warning.
        A rate expression is built per block based on the reaction type:
        direct cosmic-ray ionisation (``"CP"``), cosmic-ray-induced
        photoreaction (``"CR"``), UV photoreaction (``"PH"``), or standard
        Kooij/Arrhenius.

        Returns
        -------
        list[dict]
            One reaction dict per declared temperature range, in file order.

        Raises
        ------
        ParserError
            If the line does not match the expected UDFA format, if the
            range-count flag is not a positive integer, or if the number of
            parameter blocks does not match the declared range count.
        """
        local = self.local_re.match(line)
        if not local:
            raise ParserError("Invalid UDFA reaction detected", line, nline, file)

        rtype: str = local.group("rtype")
        reactants: str = local.group("reactants")
        products: str = local.group("products")

        try:
            nranges = int(local.group("flag"))
        except ValueError:
            raise ParserError(
                f"Invalid temperature-range count: {local.group('flag')!r}",
                line,
                nline,
                file,
            )

        if nranges < 1:
            raise ParserError(
                f"Temperature-range count must be positive, got {nranges}",
                line,
                nline,
                file,
            )

        tokens = self._tokenize(local.group("blocks"))

        if len(tokens) < nranges * self._MIN_FIELDS_PER_RANGE or len(tokens) % nranges:
            raise ParserError(
                f"Declared {nranges} temperature range(s) but parameter "
                f"blocks do not align ({len(tokens)} fields present)",
                line,
                nline,
                file,
            )
        fields_per_range = len(tokens) // nranges

        rr = [
            self.SPECIAL_MAP.get(r.strip(), r.strip())
            for r in reactants.split(":")[:-1]
            if r.strip() != ""
        ]
        pp = [
            self.SPECIAL_MAP.get(p.strip(), p.strip())
            for p in products.split(":")[:-1]
            if p.strip() != ""
        ]

        if rtype == "PH" and "_PHOTON" not in rr:
            rr.append("_PHOTON")
        elif rtype in ("CR", "CP") and not any(
            cr in rr for cr in ("_CR", "_CRP", "_CRPHOT")
        ):
            rr.append("_CR")

        cats = self._categories(rtype)
        string = line.strip()

        segments: list[dict] = []
        seen: set[tuple[float, ...]] = set()
        for i in range(nranges):
            base = i * fields_per_range
            try:
                ka = float(tokens[base])
                kb = float(tokens[base + 1])
                kc = float(tokens[base + 2])
                tmin = float(tokens[base + 3])
                tmax = float(tokens[base + 4])
            except ValueError as e:
                raise ParserError(
                    f"Invalid rate parameter in temperature range {i + 1}: {e}",
                    line,
                    nline,
                    file,
                )

            block = (ka, kb, kc, tmin, tmax)
            if block in seen:
                state.setdefault("repeated_ranges", []).append(nline)
                continue
            seen.add(block)

            segments.append(
                {
                    "reactants": rr,
                    "products": pp,
                    **self._bounds(tmin, tmax),
                    "rate": self._build_rate(rtype, *tokens[base : base + 3]),
                    "categories": cats,
                    "line": string,
                    "notes": self._notes(tokens[base + 5 : base + fields_per_range]),
                }
            )

        return segments

    #: Keys of the metadata fields after a range's bounds (Millar et al. 2024,
    #: sect. 2, entries 15-18): how the rate was determined (M measured,
    #: C calculated, E estimated, L literature), its accuracy (A <25 %,
    #: B <50 %, C within a factor of 2, D within an order of magnitude, E highly
    #: uncertain; McElroy et al. 2013, Table 1), a DOI or URL, and notes.
    NOTE_KEYS = ("source_type", "accuracy", "reference", "note")

    @staticmethod
    def _notes(fields: list[str]) -> dict[str, str]:
        """The metadata fields of one range as its rate segment's notes.

        Fields are unquoted; empty ones are left out.  Fields past the fourth
        (a stray ``! comment`` on four RATE22 lines) join the ``note``.

        Returns
        -------
        dict[str, str]
            The record's ``notes`` field, keyed by :data:`NOTE_KEYS`.
        """
        values = [f.strip().strip('"').strip() for f in fields]
        named = dict(zip(UdfaReaction.NOTE_KEYS, values[:4], strict=False))
        extra = [v for v in values[4:] if v]
        if extra:
            named["note"] = "; ".join([named.get("note", ""), *extra]).lstrip("; ")

        return {key: value for key, value in named.items() if value}

    @staticmethod
    def _bounds(tmin: float, tmax: float) -> dict[str, float | None]:
        """The ``tmin`` / ``tmax`` fields of one temperature range.

        A ``Tmin`` of zero or below means no lower bound and a ``Tmax`` of
        41000 K or above (UMIST's upper limit) no upper bound.  A range with
        ``Tmin == Tmax`` (28 RATE22 lines) is a rate measured at that one
        temperature: it has no bounds, so its formula applies at every
        temperature (as UCLCHEM reads a reaction listed once).  Kept as a range
        it would hold at no temperature (``Tmin <= T < Tmax``), and ``t_cutoff =
        "zero"`` would drop the reaction.

        Returns
        -------
        dict[str, float or None]
            The ``tmin`` and ``tmax`` record fields, ``None`` for no bound.
        """
        if tmin == tmax:
            return {"tmin": None, "tmax": None}

        return {
            "tmin": tmin if tmin > 0 else None,
            "tmax": tmax if tmax < 41000.0 else None,
        }

    @staticmethod
    def _build_rate(rtype: str, alpha: str, beta: str, gamma: str) -> str:
        """Build the rate expression string for one parameter block.

        The parameters are written **as the file gives them** (issue #190: no
        rounding); a temperature factor whose parameter is zero is left out.
        RATE22 cosmic-ray reactions (Millar et al. 2024, eqs. 2 and 4) are scaled
        by ``crate / zeta0`` so that they vanish when the ionisation rate
        ``crate`` is zero:

        - ``CP`` (direct cosmic-ray ionisation): ``k = alpha * zeta/zeta0``.
        - ``CR`` (cosmic-ray-induced photoreaction):
          ``k = alpha * (T/300)**beta * gamma/(1-omega) * zeta/zeta0``.

        ``PH`` is a UV photoreaction, ``alpha * chi * exp(-gamma * av)``: alpha is
        the rate in the standard interstellar field (eq. 3), scaled by the field
        strength ``chi`` in Draine units, as the KIDA parser does; anything else is
        Kooij/Arrhenius, ``alpha * (T/300)**beta * exp(-gamma/T)``.

        Parameters
        ----------
        rtype : str
            UMIST reaction-type code.
        alpha, beta, gamma : str
            The block's parameters, as written in the file.

        Returns
        -------
        str
            The rate expression.
        """
        temperature = f" * (tgas / 3e2)**({beta})" if float(beta) else ""
        crate = f" * crate / {UdfaReaction._ZETA0!r}"
        if rtype == "CP":
            return f"{alpha}{crate}"
        if rtype == "CR":
            omega = f"(1 - {UdfaReaction._ALBEDO!r})"
            return f"{alpha}{temperature} * {gamma} / {omega}{crate}"
        if rtype == "PH":
            return f"{alpha} * chi * exp(-({gamma}) * av)"

        barrier = f" * exp(-({gamma}) / tgas)" if float(gamma) else ""

        return f"{alpha}{temperature}{barrier}"

    @staticmethod
    def _tokenize(blocks: str) -> list[str]:
        """Split the parameter-block string on ``:`` outside quoted metadata.

        Reference and note fields are double-quoted and may themselves contain
        commas or colons, so a naive ``split(":")`` would corrupt the field
        alignment.  A trailing empty token from the line's final ``:`` is
        dropped.
        """
        tokens: list[str] = []
        current: list[str] = []
        in_quote = False
        for ch in blocks:
            if ch == '"':
                in_quote = not in_quote
                current.append(ch)
            elif ch == ":" and not in_quote:
                tokens.append("".join(current).strip())
                current = []
            else:
                current.append(ch)

        tail = "".join(current).strip()
        if tail:
            tokens.append(tail)

        return tokens

    #: UMIST reaction code -> ``(driver, mechanism)`` category names (Millar et al.
    #: 2024, Table 1; every RATE22 line checked).  ``CP`` / ``CR`` / ``PH`` name the
    #: driver only; the others are collisional (``thermal``) processes.
    CODE_CATEGORIES: dict[str, tuple[str, str | None]] = {
        "AD": ("thermal", "associative_detachment"),
        "CD": ("thermal", "collisional_dissociation"),
        "CE": ("thermal", "charge_exchange"),
        "CP": ("cosmic_ray", None),
        "CR": ("cosmic_ray_photon", None),
        "DR": ("thermal", "dissociative_recombination"),
        "IN": ("thermal", "ion_neutral"),
        "MN": ("thermal", "mutual_neutralisation"),
        "NN": ("thermal", "neutral_neutral"),
        "PH": ("uv", None),
        "RA": ("thermal", "radiative_association"),
        "REA": ("thermal", "radiative_electron_attachment"),
        "RR": ("thermal", "radiative_recombination"),
    }

    @staticmethod
    def _categories(rtype: str) -> dict[str, str | None]:
        """The reaction categories of a UMIST reaction code.

        See :data:`CODE_CATEGORIES`.  An unknown code says nothing: driver and
        mechanism ``None``.  The collision category is counted from the reactants.

        Parameters
        ----------
        rtype : str
            The UMIST reaction code (``"NN"``, ``"PH"``, ...).

        Returns
        -------
        dict[str, str or None]
            The record's ``categories`` field.
        """
        driver, mechanism = UdfaReaction.CODE_CATEGORIES.get(rtype, (None, None))

        return categories(driver, mechanism)


class UdfaReactionFallback(UdfaReaction):
    """Any other line with ``:``, tried after every format: it is reported as an
    invalid UDFA reaction (e.g. a missing index) rather than skipped."""

    name = "udfa_fallback"
    priority = 91

    global_re = re.compile(r"^(?!\s*[!#@]).*:.*$")
