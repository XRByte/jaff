# ABOUTME: Tests parsers writing species in the JAFF name grammar: suffix spellings
# ABOUTME: (X_DUST, X_ortho) and UCLCHEM #X / @X become o-X, X(ice), X(surf), X(bulk)

from __future__ import annotations

from pathlib import Path

import pytest

from jaff import Network
from jaff.core.parsers.network._formats._suffixes import from_suffixes
from jaff.core.parsers.network._formats.prizmo.reaction import normalise_species
from jaff.core.parsers.network._formats.uclchem.reaction import UclchemReaction
from jaff.core.species import Specie
from jaff.errors import ParserError


class TestFromSuffixes:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("H2", "H2"),
            ("e-", "e-"),
            ("HCO+", "HCO+"),
            ("H2_ORTHO", "o-H2"),
            ("H2_para", "p-H2"),
            ("H3_meta+", "m-H3+"),
            ("H3+_ortho", "o-H3+"),
            ("CO_DUST", "CO(ice)"),
            ("CO_ice", "CO(ice)"),
            ("H2_ortho_ice", "o-H2(ice)"),
            ("H2O+_dust", "H2O+(ice)"),
            ("CO_surface", "CO(surf)"),
            ("CO_BULK", "CO(bulk)"),
            ("CO_c_dust", "CO_c_dust"),
            ("CO_total", "CO_total"),
        ],
    )
    def test_from_suffixes(self, name, expected):
        assert from_suffixes(name) == expected


class TestFormats:
    @pytest.mark.parametrize(
        "token, name",
        [("#CO", "CO(surf)"), ("@H2O", "H2O(bulk)"), ("#SIO", "SiO(surf)"), ("CO", "CO")],
    )
    def test_uclchem(self, token, name):
        assert UclchemReaction._normalize_species(token) == name

    @pytest.mark.parametrize(
        "token, name", [("CO_DUST", "CO(ice)"), ("HE", "He"), ("E", "e-")]
    )
    def test_prizmo(self, token, name):
        assert normalise_species(token) == name

    def test_krome(self, tmp_path: Path):
        path = tmp_path / "net.dat"
        path.write_text(
            "@format:idx,R,R,P,P,rate\n1,H2_ortho,H,H2_para,H,1d-10\n"
            "@format:idx,R,P,rate\n2,CO,CO_ice,1d-5\n",
            encoding="utf-8",
        )
        names = set(Network(str(path)).species.names())
        assert {"o-H2", "p-H2", "CO(ice)"} <= names


class TestOldSpellings:
    @pytest.mark.parametrize("name", ["H2_ORTHO", "CO_DUST", "CO_BULK"])
    def test_suffix_is_no_species_name(self, name):
        with pytest.raises(ParserError, match=r"o-H2.*\(ice\)"):
            Specie(name)
