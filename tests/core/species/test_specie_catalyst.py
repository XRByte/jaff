# ABOUTME: Specie for a catalyst ("@GRAIN"): special, not core, a catalyst, and read
# ABOUTME: from the same data row as its "_" pseudo-species form

from __future__ import annotations

import pytest

from jaff.core.species import Specie


def test_a_catalyst_is_special_and_not_core():
    grain = Specie("@GRAIN")

    assert (grain.is_special, grain.is_core, grain.is_catalyst) == (True, False, True)


@pytest.mark.parametrize("name", ["_GRAIN", "_PHOTON", "H2", "e-"])
def test_other_species_are_not_catalysts(name):
    assert Specie(name).is_catalyst is False


def test_a_catalyst_shares_its_pseudo_species_data():
    catalyst, pseudo = Specie("@GRAIN"), Specie("_GRAIN")

    assert catalyst.exploded == pseudo.exploded == ["_GRAIN"]
    assert catalyst.mass == pytest.approx(pseudo.mass, rel=1e-12, abs=0)
    assert catalyst.serialized == pseudo.serialized


def test_a_catalyst_keeps_its_name():
    assert Specie("@GRAIN").name == "@GRAIN"


def test_latex():
    assert Specie("@GRAIN").latex() == r"{\rm g}"
