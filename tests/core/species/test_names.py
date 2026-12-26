# ABOUTME: Special species names: the "_" pseudo-species and "@" catalyst prefixes,
# ABOUTME: the data name both share, and where a reaction's catalyst is placed

from __future__ import annotations

import pytest

from jaff.core.species._names import (
    as_catalyst,
    as_pseudo,
    data_name,
    is_catalyst,
    is_special,
    place_catalyst,
)


class TestPrefixes:
    def test_as_pseudo(self):
        assert as_pseudo("PHOTON") == "_PHOTON"

    def test_as_catalyst(self):
        assert as_catalyst("GRAIN") == "@GRAIN"

    @pytest.mark.parametrize("name", ["_GRAIN", "@GRAIN"])
    def test_prefixed_names_are_kept(self, name):
        assert as_pseudo(name) == "_GRAIN"
        assert as_catalyst(name) == "@GRAIN"

    @pytest.mark.parametrize(
        ("name", "expected"),
        [("@GRAIN", "_GRAIN"), ("_PHOTON", "_PHOTON"), ("H2O", "H2O"), ("e-", "e-")],
    )
    def test_data_name(self, name, expected):
        assert data_name(name) == expected


class TestKinds:
    @pytest.mark.parametrize(
        ("name", "special", "catalyst"),
        [
            ("_PHOTON", True, False),
            ("_GRAIN", True, False),
            ("@GRAIN", True, True),
            ("H2O(ice)", False, False),
            ("e-", False, False),
            ("GRAIN-", False, False),
        ],
    )
    def test_kinds(self, name, special, catalyst):
        assert is_special(name) is special
        assert is_catalyst(name) is catalyst


class TestPlaceCatalyst:
    def test_without_a_catalyst_nothing_changes(self):
        assert place_catalyst(["H", "H"], ["H2"]) == (["H", "H"], ["H2"])

    def test_a_reactant_catalyst_stays(self):
        assert place_catalyst(["H", "H", "@GRAIN"], ["H2"]) == (
            ["H", "H", "@GRAIN"],
            ["H2"],
        )

    def test_the_product_copy_is_dropped(self):
        assert place_catalyst(["@GRAIN", "H", "H"], ["H2", "@GRAIN"]) == (
            ["@GRAIN", "H", "H"],
            ["H2"],
        )

    def test_a_product_only_catalyst_is_rejected(self):
        with pytest.raises(ValueError, match="only among the products"):
            place_catalyst(["H", "H"], ["H2", "@GRAIN"])

    @pytest.mark.parametrize(
        ("reactants", "products"),
        [
            (["@GRAIN", "@GRAIN", "H"], ["H"]),
            (["@GRAIN", "@PAH", "H"], ["H"]),
            (["@GRAIN", "H"], ["H", "@PAH"]),
        ],
    )
    def test_more_than_one_catalyst_is_rejected(self, reactants, products):
        with pytest.raises(ValueError, match="one catalyst"):
            place_catalyst(reactants, products)
