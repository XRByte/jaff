# ABOUTME: UDFA PH rates scale with the radiation field chi (Draine units), as RATE22
# ABOUTME: defines alpha for the standard field and the KIDA parser writes them (#196)

import math

import pytest
import sympy as sp

from jaff.core.parsers.network._formats.kida.reaction import KidaReaction
from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction

#: UMIST 8183, the photoionisation of carbon.
C_PHOTO = (
    "8183:PH:C:PHOTON:C+:e-:::1:3.50e-10:0.00:3.76:10:41000:C:C:"
    '"10.1051/0004-6361/201628742":"":'
)

CHI, AV = sp.Symbol("chi"), sp.Symbol("av")


def _rate(line=C_PHOTO):
    (segment,) = UdfaReaction().parse(line, 1, {}, "r.rates")

    return sp.sympify(segment["rate"])


def test_ph_rate_depends_on_chi():
    assert CHI in _rate().free_symbols


@pytest.mark.parametrize("chi", [0.1, 1.0, 10.0])
def test_ph_rate_scales_with_chi(chi):
    value = float(_rate().subs({CHI: chi, AV: 2.0}))

    assert value == pytest.approx(
        chi * 3.50e-10 * math.exp(-3.76 * 2.0), rel=1e-12, abs=0
    )


def test_udfa_and_kida_agree():
    kida = sp.sympify(KidaReaction._rate(3, 2, 3.50e-10, 0.0, 3.76))
    subs = {CHI: 3.0, AV: 1.5}

    assert float(_rate().subs(subs)) == pytest.approx(
        float(kida.subs(subs)), rel=1e-12, abs=0
    )


def test_cosmic_ray_rates_have_no_chi():
    line = '1:CR:C:CRPHOT:C+:e-:::1:1.30e-17:0.00:510.0:10:41000:C:C:"":"":'

    assert CHI not in _rate(line).free_symbols
