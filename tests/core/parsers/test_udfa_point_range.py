# ABOUTME: UDFA lines measured at one temperature (Tmin = Tmax, 28 in RATE22) have no
# ABOUTME: bounds: the formula applies at every temperature, whatever t_cutoff says

import pytest
import sympy as sp

from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction

#: RATE22 line 5522: measured at 300 K, with a temperature exponent.
POINT = (
    "5522:IN:H2CCCH+:C6H6:C5H5CCH2+:C2H2:::1:1.40E-09:-0.5:0.0:300:300:M:B:"
    '"10.1080/00102208208952550":"Smyth KC et al Comb Sci Tech, 28, 147 (1982)":'
)
#: RATE22 line 7694: measured at 873 K, with an activation energy.
ARRHENIUS = (
    "7694:NN:OH:H2SiO:HSiO:H2O:::1:6.25e-12:0.00:85.4:873:873:M:C:"
    '"10.1063/1.355115":"Kushner, M J, J Appl Phys, 74, 6538 (1993)":'
)


def _parse(line):
    return UdfaReaction().parse(line, 7, {}, "r.rates")


@pytest.mark.parametrize("line", [POINT, ARRHENIUS])
def test_point_range_has_no_bounds(line):
    (segment,) = _parse(line)

    assert (segment["tmin"], segment["tmax"]) == (None, None)


def test_a_real_range_keeps_its_bounds():
    (segment,) = _parse(POINT.replace(":300:300:", ":10:300:"))

    assert (segment["tmin"], segment["tmax"]) == (10.0, 300.0)


@pytest.mark.parametrize("t_cutoff", ["clip", "extrapolate", "zero"])
@pytest.mark.parametrize(
    "line, formula",
    [
        (POINT, lambda t: 1.40e-9 * (t / 300.0) ** -0.5),
        (ARRHENIUS, lambda t: 6.25e-12 * sp.exp(-85.4 / t)),
    ],
)
def test_formula_applies_at_every_temperature(tmp_path, line, formula, t_cutoff):
    from jaff import Network

    path = tmp_path / "point.rates"
    path.write_text(line + "\n", encoding="utf-8")
    net = Network(str(path), reactions={"t_cutoff": t_cutoff})
    (reaction,) = net.reactions
    tgas = net.symbols.tgas

    for t in (10.0, 300.0, 873.0, 3000.0):
        value = float(reaction.rate.coefficient.subs(tgas, t))
        assert value == pytest.approx(float(formula(t)), rel=1e-12, abs=0)
