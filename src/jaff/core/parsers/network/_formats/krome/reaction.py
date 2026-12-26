# ABOUTME: KROME comma-delimited reaction handler
# ABOUTME: Parses a reaction line against the active @format column layout

"""KROME comma-delimited reaction handler."""

from __future__ import annotations

import re

from ......common import f90_convert
from ......errors import ParserError
from .....species._names import is_special
from .._suffixes import from_suffixes
from .._categories import (
    GRAIN_CATALYST,
    agent_driver,
    categories,
    is_recombination,
    radiative_capture,
)


_INDEX_CALL_RE = re.compile(r"\bn(?:_global)?\(\s*idx_(\w+)\s*\)", flags=re.I)


def index_calls(text: str) -> str:
    """*text* with each KROME ``n(idx_X)`` / ``n_global(idx_X)`` written as ``n_X``.

    ``X`` is KROME's identifier of the species (``Cj`` for ``C+``), which the ``n_X``
    shorthand matches the same way (case-insensitively, ``j`` / ``k`` for charges).
    """
    return _INDEX_CALL_RE.sub(r"n_\1", text)


class KromeReaction:
    """KROME comma-delimited reaction line handler."""

    name = "krome"
    priority = 60
    is_reaction = True

    global_re = re.compile(
        r"^(?!\s*[!#@])"
        r"(?!.*,\s*(?i:NAN)\s*(?:,|$))"
        r"(?=.*,)"
        r"(?P<segment>.*)$"
    )

    SPECIAL_MAP = {
        "CR": "_CR",
        "CRP": "_CRP",
        "CRPHOT": "_CRPHOT",
        "PHOTON": "_PHOTON",
    }

    # KROME's ``g`` / ``G`` is the photon (KROME drops it from its rate equations).
    WHOLE_TOKEN_MAP = {
        "E": "e-",
        "e": "e-",
        "g": "_PHOTON",
        "G": "_PHOTON",
        **SPECIAL_MAP,
    }

    SUBSTRING_MAP = {"HE": "He"}

    TMINMAX_REPS = {
        "d": "e",
        ".le.": "",
        ".ge.": "",
        ".lt.": "",
        ".gt.": "",
        ">": "",
        "<": "",
    }

    RATE_REPS = {
        "user_crflux": "crate",
        "user_crate": "crate",
        "user_av": "av",
    }
    """Rate-variable aliases, matched as whole words in any case."""

    _RATE_REPS_RE = re.compile(r"\b(" + "|".join(RATE_REPS) + r")\b", flags=re.IGNORECASE)

    _AV_RE = re.compile(r"\bav\b", flags=re.IGNORECASE)

    _COMMENT_RE = re.compile(r"[!#]")
    """Where an end-of-line comment starts (``!`` or ``#``; no rate contains either)."""

    _GRAIN_RE = re.compile(r"\bgrains?\b", flags=re.IGNORECASE)
    """A comment marking a grain reaction (``# grain``, ``! H2 on grains``)."""

    _IF_RE = re.compile(r"^\s*if\s*\(", flags=re.IGNORECASE)
    """A conditional rate, ``if(<Fortran condition>): <rate>``."""

    COMPARISONS = {".ge.": ">=", ".le.": "<=", ".gt.": ">", ".lt.": "<"}
    """Fortran comparisons in an ``if()`` condition, as Python operators."""

    _UNSUPPORTED_RE = re.compile(r"\.eq\.|\.ne\.|\.not\.|==|/=")
    """Operators an ``if()`` condition may not use (yet)."""

    def local_re(self, state: dict) -> re.Pattern:
        """Build the field-extraction regex for the active KROME column layout."""
        return re.compile(
            r"^\s*"
            r"(?!.*,\s*(?i:NAN)\s*(?:,|$))"
            + (r"(?P<idx>[^,]*)\s*,\s*" if state["idx"] else "")
            + rf"(?P<reactants>(?:[^,]*\s*,\s*){{{state['nreact']}}})"
            + rf"(?P<products>(?:[^,]*\s*,\s*){{{state['nprod']}}})"
            + (r"(?P<tmin>[^,]*)\s*,\s*" if state["tmin"] else "")
            + (r"(?P<tmax>[^,]*)\s*,\s*" if state["tmax"] else "")
            + (r"(?P<rate>.*)" if state["rate"] else "")
            + r"\s*$"
        )

    def parse(self, line: str, nline: int, state: dict, file) -> dict:
        """Parse a KROME-format reaction line into its reaction fields.

        Extracts the index, reactants, products, temperature bounds, and rate
        expression from the comma-delimited KROME format.  Applies species
        normalisation (``E``/``e`` → ``e-``, ``g``/``G`` (the photon) → ``_PHOTON``,
        ``HE`` → ``He``), normalises exotic pseudo-species
        (``CR``/``CRP``/``CRPHOT``/``PHOTON`` → underscore form), and converts
        ``user_crflux``/``user_crate``/``user_av`` aliases (whole words, any
        case).  Fortran exponent
        notation is converted to Python notation via :func:`~jaff.common.f90_convert`.
        An end-of-line ``!`` / ``#`` comment is dropped from the rate; one mentioning
        ``grain`` or ``grains`` marks a reaction on grains: the ``@GRAIN`` catalyst is
        added to the reactants (see :meth:`_categories`).

        Raises
        ------
        ParserError
            If the line structure is inconsistent with the declared KROME format.
        """
        local = self.local_re(state).match(line)
        if not local:
            self._handle_errors(line, nline, state, file)

        reactants: str = local.group("reactants")
        products: str = local.group("products")
        tmin: str = local.groupdict().get("tmin", "").strip().lower()
        tmax: str = local.groupdict().get("tmax", "").strip().lower()
        rate, comment = self._split_comment(local.groupdict().get("rate", ""))

        rr: list[str] = [r.strip() for r in reactants.split(",")[:-1]]
        pp: list[str] = [p.strip() for p in products.split(",")[:-1]]

        if len(rr) != state["nreact"]:
            raise ParserError(
                "Invalid KROME line detected\n"
                f"Expected {state['nreact']} reactants\n"
                f"from line {state['format_nline']}.\n"
                f"Instead got {len(rr)} reactants",
                line,
                nline,
                file,
            )

        if len(pp) != state["nprod"]:
            raise ParserError(
                "Invalid KROME line detected\n"
                f"Expected {state['nprod']} products \n"
                f"from line {state['format_nline']}.\n"
                f"Instead got {len(pp)} products",
                line,
                nline,
                file,
            )

        t_min: None | float = None
        t_max: None | float = None

        rr = [self.WHOLE_TOKEN_MAP.get(r, r) for r in rr]
        pp = [self.WHOLE_TOKEN_MAP.get(p, p) for p in pp]

        for k, v in self.SUBSTRING_MAP.items():
            rr = [x.replace(k, v) for x in rr]
            pp = [x.replace(k, v) for x in pp]

        # Qualifier suffixes (H2_ortho, CO_ice) as the JAFF prefix / phase tag.
        rr = [from_suffixes(r) for r in rr]
        pp = [from_suffixes(p) for p in pp]

        rr = [r for r in rr if r != ""]
        pp = [p for p in pp if p != ""]

        if tmin != "none" and tmin != "":
            for k, v in self.TMINMAX_REPS.items():
                tmin = tmin.replace(k, v)
            t_min = float(tmin)

        if tmax != "none" and tmax != "":
            for k, v in self.TMINMAX_REPS.items():
                tmax = tmax.replace(k, v)
            t_max = float(tmax)

        rate = self._RATE_REPS_RE.sub(lambda m: self.RATE_REPS[m[1].lower()], rate)
        rate = index_calls(rate)

        rate = f90_convert(rate)
        # ``KromeParser.post_process`` turns krome_if(cond, k) into a Piecewise.
        rate = self._conditional(rate, line, nline, file)
        # ``KromeParser.post_process`` numbers the placeholder into photorates().
        if "auto" in rate:
            rate = rate.replace("auto", "krome_photo(1e99, 1e99)")

        # A reaction on grains: the grain is its catalyst, and the comment
        # overrides what the rate suggests (no photon for a "photo" rate).
        grain = bool(self._GRAIN_RE.search(comment))
        if grain:
            rr.append(GRAIN_CATALYST)
        elif "photo" in rate.lower() and "_PHOTON" not in rr:
            rr.append("_PHOTON")

        return {
            "reactants": rr,
            "products": pp,
            "tmin": t_min,
            "tmax": t_max,
            "rate": rate,
            "categories": self._categories(rate, rr, pp, grain=grain),
            "line": line.strip(),
        }

    @staticmethod
    def _split_comment(field: str) -> tuple[str, str]:
        """The rate field without its end-of-line comment, and the comment.

        KROME strips a ``!`` or ``#`` comment from a reaction line's last field; it
        may mark a grain reaction (``# grain``).  The comment is ``""`` without one.
        """
        match = KromeReaction._COMMENT_RE.search(field)
        if match is None:
            return field.strip(), ""

        return field[: match.start()].strip(), field[match.start() + 1 :].strip()

    @staticmethod
    def _conditional(rate: str, line: str, nline: int, file) -> str:
        """``if(cond): k`` as the placeholder ``krome_if(cond, k)``; else *rate*.

        KROME computes such a rate only while the Fortran condition holds (the
        rate stays ~0 otherwise).  Only a rate *starting* with ``if(`` is one, so a
        ``:`` elsewhere (``n(:)``) is not a condition.  ``KromeParser.post_process``
        makes the placeholder ``Piecewise((k, cond), (0, True))``.

        Raises
        ------
        ParserError
            If the parentheses do not close, no ``:`` follows them, or the
            condition uses an unsupported operator.
        """
        if not KromeReaction._IF_RE.match(rate):
            return rate

        start = rate.index("(")
        depth = 0
        for end in range(start, len(rate)):
            depth += {"(": 1, ")": -1}.get(rate[end], 0)
            if depth == 0:
                break
        rest = rate[end + 1 :].lstrip()
        if depth != 0 or not rest.startswith(":"):
            raise ParserError(
                "Invalid KROME conditional rate: expected if(<condition>): <rate>",
                line,
                nline,
                file,
            )

        condition = KromeReaction._condition(rate[start + 1 : end], line, nline, file)

        return f"krome_if({condition}, {rest[1:].strip()})"

    @staticmethod
    def _condition(condition: str, line: str, nline: int, file) -> str:
        """A Fortran ``if()`` condition as a Python one: ``.gt.`` etc. as ``>`` etc.,
        ``.and.`` / ``.or.`` as ``&`` / ``|`` with every comparison parenthesized
        (``.and.`` binds tighter than ``.or.``, as ``&`` does than ``|``)."""
        condition = f90_convert(condition.lower())
        if KromeReaction._UNSUPPORTED_RE.search(condition):
            raise ParserError(
                "KROME if() condition uses an unsupported operator "
                "(.eq., .ne., .not., == or /=)",
                line,
                nline,
                file,
            )
        for fortran, python in KromeReaction.COMPARISONS.items():
            condition = condition.replace(fortran, python)

        return " | ".join(
            "(" + " & ".join(f"({c.strip()})" for c in part.split(".and.")) + ")"
            for part in condition.split(".or.")
        )

    @staticmethod
    def _categories(
        rate: str, rr: list[str], pp: list[str], grain: bool = False
    ) -> dict[str, str | None]:
        """The reaction categories of a KROME line, from its species and rate.

        Structural signals first, so the result survives custom
        auxiliary-function rates: an agent reactant names the driver
        (``_PHOTON`` -> ``uv``, ``_CR`` / ``_CRP`` -> ``cosmic_ray``,
        ``_CRPHOT`` -> ``cosmic_ray_photon``); a ``_PHOTON`` product is a
        ``thermal`` radiative process: an electron capture
        (:func:`radiative_capture`, by the target's charge) with an ``e-``
        reactant, else ``radiative_association``.  Three or more real
        reactants say nothing more.  Only then is the rate read, in this order:
        ``photo`` -> ``uv``; ``crate`` -> ``cosmic_ray``; ``av`` as a whole word
        -> ``uv``; ``ntot``
        (the total density) -> an implied third body.  Anything else leaves
        driver and mechanism ``None``.

        A ``# grain`` comment (KROME itself ignores it) marks a reaction on
        grains and overrides the rate signals: driver ``thermal`` (gas species
        hitting a grain), phase ``grain_catalysed``, and mechanism
        ``recombination`` for a cation + ``e-`` (e.g. recombination on dust,
        Weingartner & Draine 2001), else ``None``.  A rate that depends on ``av``
        through the grain charge does not make it a photo reaction.

        Returns
        -------
        dict[str, str or None]
            The record's ``categories`` field.
        """
        if grain:
            mechanism = "recombination" if is_recombination(rr) else None
            return categories("thermal", mechanism, "grain_catalysed")

        return KromeReaction._signal_categories(rate, rr, pp)

    @staticmethod
    def _signal_categories(
        rate: str, rr: list[str], pp: list[str]
    ) -> dict[str, str | None]:
        """Categories from the agent species, a photon product, then the rate."""
        driver = agent_driver(rr)
        if driver is not None:
            return categories(driver, None)
        if "_PHOTON" in pp:
            mechanism = radiative_capture(rr) if "e-" in rr else "radiative_association"
            return categories("thermal", mechanism)
        if sum(1 for r in rr if not is_special(r)) >= 3:
            return categories(None, None)

        r = rate.lower()
        if "photo" in r:
            return categories("uv", None)
        if "crate" in r:
            return categories("cosmic_ray", None)
        if KromeReaction._AV_RE.search(r):
            return categories("uv", None)

        return categories(None, None, third_body="ntot" in r)

    def _handle_errors(self, line, nline, state, file) -> None:
        """Raise a descriptive error for a malformed KROME reaction line.

        Diagnoses the most likely cause (wrong field count, wrong reactant or
        product count) before falling back to a generic error message.
        """
        match = self.global_re.match(line)
        assert match is not None

        segment = match.group("segment").lower()
        props = state
        num_fields = (
            int(props["idx"])
            + props["nreact"]
            + props["nreact"]
            + int(props["tmin"])
            + int(props["tmax"])
            + int(props["rate"])
        )
        num_fields_detected: int = segment.count(",") + 1

        if num_fields != num_fields_detected:
            raise ParserError(
                "Number of fields in KROME reaction doesn't match\n"
                f"Number of fields detected: {num_fields_detected}\n"
                f"Number of fields expected: {num_fields}\n"
                + (
                    f"KROME format defined on line: {props['format_nline']}"
                    if props["format_nline"]
                    else ""
                ),
                line,
                nline,
                file,
            )

        if segment.count("r") != props["nreact"]:
            raise ParserError(
                "Expected number of reactants did not match krome format\n"
                f"Number of reactants expected: {props['nreact']}\n"
                f"Number of reactants detected: {segment.count('r')}\n"
                + (
                    f"KROME format defined on line: {props['format_nline']}"
                    if props["format_nline"]
                    else ""
                ),
                line,
                nline,
                file,
            )

        if segment.count("p") != props["nprod"]:
            raise ParserError(
                "Expected number of products did not match krome format\n"
                f"Number of products expected: {props['nprod']}\n"
                f"Number of products detected: {props['nprod']}\n"
                + (
                    f"KROME format defined on line: {props['format_nline']}"
                    if props["format_nline"]
                    else ""
                ),
                line,
                nline,
                file,
            )

        raise ParserError("Invalid KROME reaction detected", line, nline, file)
