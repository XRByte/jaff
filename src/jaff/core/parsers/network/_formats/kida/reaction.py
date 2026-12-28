# ABOUTME: KIDA fixed-width column reaction handler
# ABOUTME: Maps the KIDA itype column to reaction categories and agent species

"""KIDA format: fixed-width column reaction handler."""

from __future__ import annotations

import re
from pathlib import Path

from ......errors import ParserError
from .....species._names import is_special
from .._categories import GRAIN_CATALYST, categories, is_recombination

KIDA_OPEN_TMAX = 9999.0

#: Formulas whose rate needs grain physics JAFF does not have yet (0: grain charging;
#: 10, 11: kida.uva.2024's H2 formation through ``XH``); their rows get rate 0.
KIDA_GRAIN_FORMULAS = (0, 10, 11)

#: Formulas JAFF computes (1-5) or takes from the ``.jfunc`` file (7).
KIDA_FORMULAS = (1, 2, 3, 4, 5, 7)


class KidaReaction:
    """KIDA fixed-width reaction line handler."""

    name = "kida"
    priority = 80
    is_reaction = True

    global_re = re.compile(r"^(?!\s*[!#@]).{34}.{57}")

    #: Species come from the format's fixed columns (Fortran ``3A11, 1x, 5A11``:
    #: reactants 1-33, products 35-89), so a number filling its 11-column field from
    #: column 90 (a negative alpha) is never read as a product; the numbers that
    #: follow are split on whitespace.
    local_re = re.compile(
        r"^(?P<reactants>.{33})."
        r"(?P<products>.{55})"
        r"\s*(?P<ka>[^\s]+)"
        r"\s*(?P<kb>[^\s]+)"
        r"\s*(?P<kc>[^\s]+)"
        r"\s*[^\s]+\s*[^\s]+\s*[^\s]+"
        r"\s*(?P<itype>[^\s]+)"
        r"\s*(?P<tmin>[^\s]+)"
        r"\s*(?P<tmax>[^\s]+)"
        r"\s*(?P<formula>[^\s]+)"
        r".*$"
    )

    SPECIAL_MAP = {
        "CR": "_CR",
        "CRP": "_CRP",
        "CRPHOT": "_CRPHOT",
        "Photon": "_PHOTON",
        "PHOTON": "_PHOTON",
    }

    #: KIDA ``itype`` -> ``(driver, mechanism)`` category names.  Types 0-8
    #: are KIDA's own grouping (5 is "charge exchange" though it also holds ion-ion
    #: reactions; 8 is electronic recombination and attachment).  9 is
    #: grain-assisted (GOW: H2 formation, recombination; see :meth:`_categories`).
    #: 10 says nothing: GOW uses it for "other special reactions", kida.uva.2024
    #: for ``XH + XH -> H2``.  11 is kida.uva.2024's ``H -> XH``.
    ITYPE_CATEGORIES: dict[int, tuple[str | None, str | None]] = {
        0: ("thermal", "grain_charging"),
        1: ("cosmic_ray", None),
        2: ("cosmic_ray_photon", None),
        3: ("uv", None),
        4: ("thermal", None),
        5: ("thermal", "charge_exchange"),
        6: ("thermal", "radiative_association"),
        7: ("thermal", "associative_detachment"),
        8: ("thermal", "electron_capture"),
        11: ("thermal", "freeze_out"),
    }

    #: Pseudo-reactant -> the ``itype`` it stands for (see :meth:`_itype`).
    PSEUDO_ITYPE = {"_CR": 1, "_CRP": 2, "_CRPHOT": 2, "_PHOTON": 3}

    #: KIDA ``itype`` -> agent pseudo-species or catalyst injected as a reactant
    #: (9, grain-assisted: the ``@GRAIN`` catalyst).
    ITYPE_AGENT = {1: "_CR", 2: "_CRP", 3: "_PHOTON", 9: GRAIN_CATALYST}

    def parse(self, line: str, nline: int, state: dict, file: Path) -> dict:
        """Parse a KIDA-format reaction line into its reaction fields.

        Extracts reactants, products, rate parameters (``ka``, ``kb``, ``kc``),
        temperature bounds, and formula index from the fixed-width KIDA column
        format.  The rate expression is chosen as Nautilus does (see
        :meth:`_rate`): by ``itype`` for rows of type 1-3 (a contradicting
        ``CR``/``CRP``/``Photon`` reactant wins, :meth:`_itype`), by the formula index
        (3-5) otherwise.  A ``Tmax`` equal to
        :data:`KIDA_OPEN_TMAX` is returned unchanged;
        :meth:`KidaParser.process` decides whether it is open.

        Raises
        ------
        ParserError
            If the line does not match the expected KIDA format.
        """
        local = self.local_re.match(line)
        if not local:
            raise ParserError("Invalid KIDA reaction detected", line, nline, file)

        reactants: str = local.group("reactants")
        products: str = local.group("products")
        ka: float = float(local.group("ka"))
        kb: float = float(local.group("kb"))
        kc: float = float(local.group("kc"))
        tmin: float = float(local.group("tmin"))
        tmax: float = float(local.group("tmax"))
        formula: int = int(local.group("formula"))
        itype: int = int(local.group("itype"))

        t_min = tmin if tmin > 0 else None

        rr = [r.strip() for r in reactants.split() if r != "+"]
        pp = [p.strip() for p in products.split() if p != "+"]
        rr = [self.SPECIAL_MAP.get(r, r) for r in rr]
        pp = [self.SPECIAL_MAP.get(p, p) for p in pp]

        itype = self._itype(itype, rr)
        rate = self._rate(itype, formula, ka, kb, kc)

        agent = self.ITYPE_AGENT.get(itype)
        if agent is not None and not (set(rr) & {agent, "_CR", "_CRP", "_CRPHOT"}):
            rr.append(agent)

        return {
            "reactants": rr,
            "products": pp,
            "tmin": t_min,
            "tmax": tmax,
            "rate": rate,
            "categories": self._categories(itype, rr, pp),
            "line": line.strip(),
            "metadata": {} if formula in KIDA_FORMULAS else {"formula": formula},
        }

    @staticmethod
    def _itype(itype: int, reactants: list[str]) -> int:
        """The ``itype`` of a one-body row, corrected by its pseudo-reactant.

        A ``CR``, ``CRP`` or ``Photon`` reactant says which process a row of
        ``itype`` 1-3 is (:data:`PSEUDO_ITYPE`); where it contradicts the
        ``itype``, the reactant wins.  kida.uva.2024 has 9 such rows, ``Photon``
        reactants of ``itype`` 2 (e.g. ``HCCP + Photon -> H + CCP``, ID 7587):
        their parameters are a photo rate's (alpha ~1e-9, gamma ~2), each
        reaction has a separate ``CRP`` row, and UMIST lists the same reactions
        as photodissociation, so they are read as photo reactions.  Nautilus
        follows the ``itype`` (a rate of ~1e-26 s^-1), Athena++ rejects the rows
        and krome-x, like JAFF, follows the reactant.  Any other row keeps its
        ``itype``.
        """
        if itype not in (1, 2, 3):
            return itype

        implied = {
            KidaReaction.PSEUDO_ITYPE[r]
            for r in reactants
            if r in KidaReaction.PSEUDO_ITYPE
        }

        return implied.pop() if len(implied) == 1 else itype

    @staticmethod
    def _rate(itype: int, formula: int, ka: float, kb: float, kc: float) -> str:
        """The rate coefficient of a row, as Nautilus 2.1.4 computes it.

        Nautilus (the code kida.uva.2024 was released with) chooses the rate law
        by ``itype`` for cosmic-ray (1), cosmic-ray-induced photon (2) and photo
        (3) rows, and by ``formula`` only for the two-body rows (``itype`` 4-8):
        ``ode_solver.f90`` lines 1090 (1), 1518 (2), 1540 (3) and 1112-1256
        (formulas 3-5); *itype* is the row's, corrected by its pseudo-reactant
        (:meth:`_itype`).  The file's formula column disagrees with ``itype`` on
        some rows (CRP rows with formula 2, photo; Photon rows with formula 1),
        so for KIDA's cosmic-ray and photo formulas (1, 2) ``itype`` wins.  Any
        other formula keeps its meaning: 3-5 are the two-body laws, and 7 (a
        rate given by ``chemRateCoeff<N>`` in the ``.jfunc`` file, as in
        ``networks/GOW``), a grain formula (:data:`KIDA_GRAIN_FORMULAS`) or an
        unknown one is a ``0.0`` placeholder; :meth:`KidaParser.post_process`
        reports the last two.

        ``crate`` is the H2 cosmic-ray ionisation rate, so a CRP row is
        ``alpha * zeta * n(H2) / (n_H / 2)`` (Wakelam et al. 2012, eq. 7).
        alpha, beta and gamma are written exactly (``repr``), as the file gives
        them.
        """
        a, b, c = repr(ka), repr(kb), repr(kc)
        ab = repr(ka * kb)  # computed in double precision, as Nautilus does
        cosmic_ray = f"{a} * crate"
        crp = f"{a} * crate * 2.0 * n_H2 / n_H_nuc"
        photo = f"{a} * chi * exp(-({c}) * av)"
        if formula in (1, 2) and itype in (1, 2, 3):
            return {1: cosmic_ray, 2: crp, 3: photo}[itype]

        formulas = {
            1: cosmic_ray,
            2: photo,
            3: f"{a}"
            + (f" * (tgas / 300) ** ({b})" if kb != 0.0 else "")
            + (f" * exp(-({c}) / tgas)" if kc != 0.0 else ""),
            4: f"{ab} * (0.62 + 0.4767 * ({c}) * sqrt(300 / tgas))",
            5: f"{ab} * (1 + 0.0967 * ({c}) * sqrt(300 / tgas)"
            f" + ({c}) ** 2 * 300 / (10.526 * tgas))",
        }

        return formulas.get(formula, "0.0")

    @staticmethod
    def _categories(itype: int, rr: list[str], pp: list[str]) -> dict[str, str | None]:
        """The reaction categories a KIDA ``itype`` stands for.

        See :data:`ITYPE_CATEGORIES`.  ``itype`` 9 (grain-assisted, the ``@GRAIN``
        catalyst added) is ``thermal``, with mechanism ``recombination`` for a
        cation + ``e-``, ``h2_formation`` for ``H + H -> H2``, else ``None``.  Any
        other ``itype`` (10, or an unknown code) says nothing: driver and
        mechanism ``None``.  The collision category is
        counted later from the reactants.

        Parameters
        ----------
        itype : int
            KIDA reaction-type index.
        rr, pp : list[str]
            Reactant and product names (special species are ignored).

        Returns
        -------
        dict[str, str or None]
            The record's ``categories`` field.
        """
        if itype == 9:
            if is_recombination(rr):
                mechanism = "recombination"
            elif sorted(r for r in rr if not is_special(r)) == ["H", "H"] and pp == [
                "H2"
            ]:
                mechanism = "h2_formation"
            else:
                mechanism = None
            return categories("thermal", mechanism)

        driver, mechanism = KidaReaction.ITYPE_CATEGORIES.get(itype, (None, None))

        return categories(driver, mechanism)
