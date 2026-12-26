# ABOUTME: Tests the species name grammar [prefix-]formula[charge][(phase)]: prefixes
# ABOUTME: from the element table, phase tags, and the identifiers built from them

from __future__ import annotations

import pytest

from jaff.chemistry import periodic_table
from jaff.core.species import Specie
from jaff.core.species._grammar import PHASES, prefixes
from jaff.errors import ParserError

H = periodic_table("H").mass


class TestPrefixRegistry:
    def test_prefixes_are_the_dash_rows_of_the_element_table(self):
        assert prefixes() == {
            "c": "Cyclic",
            "l": "Linear",
            "t": "Terminal",
            "o": "Ortho",
            "p": "Para",
            "m": "Meta",
        }

    def test_phases(self):
        assert PHASES == ("gas", "ice", "surf", "bulk", "grain")


class TestFields:
    @pytest.mark.parametrize(
        "name, prefix, formula, charge, phase",
        [
            ("H2", None, "H2", 0, "gas"),
            ("HCO+", None, "HCO", 1, "gas"),
            ("Fe++", None, "Fe", 2, "gas"),
            ("o-H2", "o", "H2", 0, "gas"),
            ("p-H2(ice)", "p", "H2", 0, "ice"),
            ("o-H3+", "o", "H3", 1, "gas"),
            ("CO(surf)", None, "CO", 0, "surf"),
            ("H2O+(bulk)", None, "H2O", 1, "bulk"),
            ("l-C3H2", "l", "C3H2", 0, "gas"),
            ("c-C3H3+", "c", "C3H3", 1, "gas"),
            ("GRAIN0", None, "GRAIN0", 0, "grain"),
            ("GRAIN-", None, "GRAIN", -1, "grain"),
        ],
    )
    def test_fields(self, name, prefix, formula, charge, phase):
        sp = Specie(name)
        assert (sp.prefix, sp.formula, sp.charge, sp.phase) == (
            prefix,
            formula,
            charge,
            phase,
        )
        assert sp.name == name

    def test_electron(self):
        sp = Specie("e-")
        assert (sp.prefix, sp.charge, sp.phase, sp.fidx) == (None, -1, "gas", "idx_e")

    def test_grain_tag_is_implied_for_grain_species(self):
        assert Specie("GRAIN0(grain)").name == "GRAIN0"


class TestComposition:
    @pytest.mark.parametrize("name", ["o-H2", "p-H2", "p-H2(ice)", "H2(surf)"])
    def test_prefix_and_phase_hold_no_atoms(self, name):
        sp = Specie(name)
        assert sp.exploded == ["H", "H"]
        assert sp.mass == pytest.approx(2 * H, rel=1e-12, abs=0)

    def test_isomer_prefix_not_an_atom(self):
        assert Specie("l-C3H2").exploded == ["C", "C", "C", "H", "H"]

    def test_charge_with_prefix_and_phase(self):
        assert Specie("o-H3+(ice)").exploded == ["+", "H", "H", "H"]

    def test_serialized_keeps_prefix_and_phase_apart(self):
        names = ["H2", "o-H2", "p-H2", "H2(ice)", "p-H2(ice)", "H2(surf)", "H2(bulk)"]
        assert len({Specie(n).serialized for n in names}) == len(names)

    def test_forms_are_different_species(self):
        assert Specie("o-H2") != Specie("H2")
        assert Specie("CO(ice)") != Specie("CO")


class TestIdentifiers:
    @pytest.mark.parametrize(
        "name, fidx",
        [
            ("H2", "idx_h2"),
            ("HCO+", "idx_hcoj"),
            ("o-H2", "idx_ortho_h2"),
            ("p-H2(ice)", "idx_para_h2_ice"),
            ("o-H3+", "idx_ortho_h3j"),
            ("CO(surf)", "idx_co_surf"),
            ("l-C3H2", "idx_linear_c3h2"),
            ("c-C3H3+", "idx_cyclic_c3h3j"),
            ("PH2", "idx_ph2"),
            ("GRAIN-", "idx_graink"),
        ],
    )
    def test_fidx(self, name, fidx):
        assert Specie(name).fidx == fidx


class TestLatex:
    @pytest.mark.parametrize(
        "name, latex",
        [
            ("o-H2", r"{\rm oH_{2}}"),
            ("o-H3+", r"{\rm oH_{3}^{+}}"),
            ("CO(ice)", r"{\rm CO(ice)}"),
            ("p-H2(surf)", r"{\rm pH_{2}(surf)}"),
            ("l-C3H2", r"{\rm lC_{3}H_{2}}"),
        ],
    )
    def test_latex(self, name, latex):
        assert Specie(name).latex() == latex


class TestErrors:
    def test_unknown_prefix(self):
        with pytest.raises(ParserError, match=r"prefix 'x-'.*c-, l-, m-, o-, p-, t-"):
            Specie("x-H2")

    def test_unknown_phase_tag(self):
        with pytest.raises(ParserError, match=r"phase '\(gas\)'.*ice, surf, bulk, grain"):
            Specie("CO(gas)")
