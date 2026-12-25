# ABOUTME: Parsers write a grain-catalysed reaction's grain as the "@GRAIN" catalyst
# ABOUTME: (KIDA 9, UCLCHEM H2FORM, KROME "# grain"); PRIZMO GRAIN0/GRAIN stay "_GRAIN"

from __future__ import annotations

import pytest

from jaff.core.parsers.network._formats.kida.reaction import KidaReaction
from jaff.core.parsers.network._formats.krome.reaction import KromeReaction
from jaff.core.parsers.network._formats.prizmo.reaction import PrizmoReaction
from jaff.core.parsers.network._formats.uclchem.reaction import UclchemReaction

KIDA_9 = {
    "H.H": "H          H                      H2                                                       0.000e+00  0.000e+00  0.000e+00 0.00e+00 0.00e+00 logn  9  -9999   9999  7    15 1  1",
    "H+.e-": "H+         e-                     H                                                        0.000e+00  0.000e+00  0.000e+00 0.00e+00 0.00e+00 logn  9  -9999   9999  7    16 1  1",
}  # fmt: skip

KROME_STATE = {
    "idx": True,
    "nreact": 3,
    "nprod": 4,
    "tmin": True,
    "tmax": True,
    "rate": True,
}


@pytest.mark.parametrize(
    ("key", "reactants"),
    [("H.H", ["H", "H", "@GRAIN"]), ("H+.e-", ["H+", "e-", "@GRAIN"])],
)
def test_kida_grain_assisted_reaction(key, reactants):
    fields = KidaReaction().parse(KIDA_9[key], 1, {}, "k.dat")

    assert fields["reactants"] == reactants
    assert "@GRAIN" not in fields["products"]


def test_uclchem_h2_formation():
    line = "H,H,H2FORM,H2,NAN,NAN,NAN,1.0,0.0,0.0,0.0,10000.0,0.0,False"
    fields = UclchemReaction().parse(line, 1, {}, "u.csv")

    assert fields["reactants"] == ["H", "H", "@GRAIN"]
    assert fields["products"] == ["H2"]


@pytest.mark.parametrize(
    ("line", "reactants"),
    [
        ("1,C+,E,,C,,,,NONE,NONE,1e-14 # grain", ["C+", "e-", "@GRAIN"]),
        ("1,H,H,,H2,,,,NONE,NONE,1e-17 # grain", ["H", "H", "@GRAIN"]),
    ],
)
def test_krome_grain_comment(line, reactants):
    fields = KromeReaction().parse(line, 1, KROME_STATE, "net.jet")

    assert fields["reactants"] == reactants


def test_krome_without_a_grain_comment_has_no_catalyst():
    fields = KromeReaction().parse(
        "1,H,H,,H2,,,,NONE,NONE,1e-17", 1, KROME_STATE, "n.jet"
    )

    assert fields["reactants"] == ["H", "H"]


@pytest.mark.parametrize("name", ["GRAIN0", "GRAIN"])
def test_prizmo_grain_stays_a_pseudo_species(name):
    fields = PrizmoReaction().parse(f"H + H + {name} -> H2 [] 1e-17", 1, {}, "n.dat")

    assert fields["reactants"] == ["H", "H", "_GRAIN"]


@pytest.mark.parametrize(
    ("lines", "serialized"),
    [
        (["@format:idx,R,R,P,rate", "1,H,H,H2,3d-18 # grain"], "@GRAIN.H.H__H2"),
        (["H + H + @GRAIN -> H2 [] 1e-17"], "@GRAIN.H.H__H2"),
    ],
)
def test_the_network_holds_the_catalysed_reaction(make_network, lines, serialized):
    (reaction,) = list(make_network(lines).reactions)

    assert reaction.serialized == serialized
    assert reaction.catalysis.catalyst is not None
    assert reaction.catalysis.catalyst.name == "@GRAIN"
