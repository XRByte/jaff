# ABOUTME: UDFA rates keep the file's numbers exactly (issue #190): alpha, beta, gamma as
# ABOUTME: written, and the CP/CR prefactors computed from them at full precision

import math

import pytest
import sympy as sp

from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction

ZETA0 = 1.36e-17
TAIL = ':M:A:"":"":'


def _rate(rtype, alpha, beta, gamma, reactants="H2:CRP", products="H2+:e-"):
    line = f"1:{rtype}:{reactants}:{products}:::1:{alpha}:{beta}:{gamma}:10:41000{TAIL}"
    (segment,) = UdfaReaction().parse(line, 1, {}, "r.rates")

    return segment["rate"]


def _value(rate, tgas=200.0, crate=ZETA0, av=1.0):
    subs = {
        sp.Symbol("tgas"): tgas,
        sp.Symbol("crate"): crate,
        sp.Symbol("av"): av,
        sp.Symbol("chi"): 1.0,
    }

    return float(sp.sympify(rate).subs(subs))


def test_kooij_keeps_every_digit():
    rate = _rate("NN", "6.647e-09", "0.295", "4.335", "C:H2", "CH:H")
    expected = 6.647e-09 * (200.0 / 300.0) ** 0.295 * math.exp(-4.335 / 200.0)

    assert _value(rate) == pytest.approx(expected, rel=1e-12, abs=0)


def test_the_numbers_are_written_as_in_the_file():
    rate = _rate("NN", "6.647e-09", "0.295", "4.335", "C:H2", "CH:H")

    for number in ("6.647e-09", "0.295", "4.335"):
        assert number in rate


def test_cp_prefactor_is_exact():
    rate = _rate("CP", "1.5834e-17", "0.0", "0.0")

    assert _value(rate) == pytest.approx(1.5834e-17, rel=1e-12, abs=0)


def test_cr_prefactor_is_exact():
    rate = _rate("CR", "1.30e-17", "1.17", "105.31", "C:CRPHOT", "C+:e-")
    expected = 1.30e-17 * (200.0 / 300.0) ** 1.17 * 105.31 / (1.0 - 0.5)

    assert _value(rate) == pytest.approx(expected, rel=1e-12, abs=0)


def test_ph_keeps_every_digit():
    rate = _rate("PH", "3.512e-10", "0.0", "3.765", "C:PHOTON", "C+:e-")

    assert _value(rate) == pytest.approx(3.512e-10 * math.exp(-3.765), rel=1e-12, abs=0)


def test_cp_and_cr_still_vanish_at_zero_crate():
    for rate in (
        _rate("CP", "1.5834e-17", "0.0", "0.0"),
        _rate("CR", "1.30e-17", "1.17", "105.31", "C:CRPHOT", "C+:e-"),
    ):
        assert _value(rate, crate=0.0) == pytest.approx(0.0, abs=1e-30)
