# ABOUTME: Tests n("<species>") density calls: read in rates and .jfunc files as the
# ABOUTME: exact species' density, kept out of lower-casing; KROME n(idx_X) as n_X

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp

from jaff import Network
from jaff.core.parsers._density_calls import (
    density_symbol,
    lower_outside_density_calls,
    parse_with_density_calls,
)
from jaff.core.parsers.auxiliary_func import AuxiliaryFunctionParser
from jaff.errors import ParserError


class TestParse:
    @pytest.mark.parametrize(
        "call", ['n("p-H2(ice)")', "n('p-H2(ice)')", 'n( "p-H2(ice)" )']
    )
    def test_call_is_the_named_density(self, call):
        expr = parse_with_density_calls(f"2*{call}*tgas")
        assert expr == 2 * density_symbol("p-H2(ice)") * sp.Symbol("tgas")

    def test_density_symbol_keeps_the_name(self):
        assert density_symbol("o-H3+") == sp.Symbol('n("o-H3+")')

    def test_several_calls(self):
        expr = parse_with_density_calls('n("CO(ice)")/n("HCO+")')
        assert expr == density_symbol("CO(ice)") / density_symbol("HCO+")

    def test_plain_names_still_parse(self):
        assert parse_with_density_calls("n_H2*ntot") == sp.Symbol("n_H2") * sp.Symbol(
            "ntot"
        )


class TestLowerCase:
    def test_quoted_names_keep_their_case(self):
        text = "TGAS*n(\"CO(ice)\")*N_H2/n('o-H2')"
        assert lower_outside_density_calls(text) == "tgas*n(\"CO(ice)\")*n_h2/n('o-H2')"


def _net(tmp_path: Path, body: str) -> Network:
    path = tmp_path / "net.dat"
    path.write_text("@format:idx,R,R,P,rate\n" + body + "\n", encoding="utf-8")

    return Network(str(path))


class TestNetworkRates:
    def test_call_is_that_species_density(self, tmp_path):
        net = _net(
            tmp_path,
            '1,H,H,H2,1d-10*n("CO(ice)")\n2,CO,H,CO(ice),1d-5\n3,o-H2,H,PH2,1d-9*n("o-H2")',
        )
        nden = net.symbols.ndens
        rates = {str(r): r.rate.coefficient for r in net.reactions}
        ice, ortho = net.species["CO(ice)"].index, net.species["o-H2"].index
        assert rates["H + H -> H2"] == sp.Float(1e-10) * nden[ice]
        assert rates["o-H2 + H -> PH2"] == sp.Float(1e-9) * nden[ortho]

    def test_quoted_name_matches_exactly(self, tmp_path):
        with pytest.raises(
            ParserError, match=r"n\('Co\(ice\)'\) does not match.*'CO\(ice\)'"
        ):
            _net(tmp_path, '1,H,H,H2,1d-10*n("Co(ice)")\n2,CO,H,CO(ice),1d-5')


class TestKromeIndexCalls:
    @pytest.mark.parametrize("call", ["n(idx_Cj)", "n_global(idx_Cj)", "n(IDX_CJ)"])
    def test_index_call_is_the_density(self, tmp_path, call):
        net = _net(tmp_path, f"1,C+,e-,C,1d-10/{call}")
        (r,) = net.reactions
        assert (
            r.rate.coefficient
            == sp.Float(1e-10) / net.symbols.ndens[net.species["C+"].index]
        )


class TestJfunc:
    def test_call_in_return_var_and_local(self, tmp_path):
        path = tmp_path / "network.jfunc"
        path.write_text(
            "@var a = n(\"CO(ice)\")\n@function f(t)\n    b = n('o-H2')\n"
            '@return a*b*n("HCO+")*t\n',
            encoding="utf-8",
        )
        expr = AuxiliaryFunctionParser(path).get_dict()["f"].expr
        assert expr == (
            density_symbol("CO(ice)")
            * density_symbol("o-H2")
            * density_symbol("HCO+")
            * sp.Symbol("t")
        )
