# ABOUTME: Catalysed reactions: the "@" catalyst is part of the reaction's identity
# ABOUTME: but never of its rate, ODEs or collision count; reaction.catalysis, catalysed()

from __future__ import annotations

import pytest
import sympy as sp

from jaff.core.reaction import ReactionCatalysis
from jaff.errors import ParserError

NETWORK = [
    "H + H + @GRAIN -> H2 [] 3e-17",
    "H + H -> H2 [] 1e-30",
    "H2 -> H + H [] PHOTO, 11.2",
]


@pytest.fixture
def net(make_network):
    return make_network(NETWORK)


def _catalysed(net):
    return net.reactions["@GRAIN.H.H__H2"]


class TestIdentity:
    def test_the_catalyst_is_in_the_serialized_form(self, net):
        assert [r.serialized for r in net.reactions] == [
            "@GRAIN.H.H__H2",
            "H.H__H2",
            "H2._PHOTON__H.H",
        ]

    def test_the_catalyst_is_not_a_species_of_the_network(self, net):
        assert "@GRAIN" not in net.species.names()
        assert net.species.core.names() == net.species.names()

    def test_the_catalyst_is_not_counted_in_the_collision(self, net):
        assert _catalysed(net).categories.collision.name == "2_body"


class TestKinetics:
    def test_the_rate_has_no_catalyst_density(self, net):
        nden = net.symbols.ndens
        h = nden[net.species["H"].index]

        assert sp.simplify(_catalysed(net).rate.densities - h**2) == 0

    def test_one_ode_per_real_species(self, net):
        assert len(net.kinetics.odes()) == net.species.core.count

    def test_the_matrices_have_no_catalyst_column(self, net):
        assert net.reactant_matrix.shape == (3, net.species.count)
        assert net.product_matrix.shape == (3, net.species.count)


class TestComponent:
    def test_every_reaction_has_one(self, net):
        assert all(isinstance(r.catalysis, ReactionCatalysis) for r in net.reactions)

    def test_a_catalysed_reaction(self, net):
        catalysis = _catalysed(net).catalysis

        assert catalysis.is_catalysed is True
        assert catalysis.catalyst is not None
        assert catalysis.catalyst.name == "@GRAIN"
        assert catalysis.reaction is _catalysed(net)

    def test_an_uncatalysed_reaction(self, net):
        catalysis = net.reactions["H.H__H2"].catalysis

        assert (catalysis.is_catalysed, catalysis.catalyst) == (False, None)

    def test_a_pseudo_species_is_not_a_catalyst(self, net):
        assert net.reactions["H2._PHOTON__H.H"].catalysis.is_catalysed is False

    def test_catalysed_lists_them_in_order(self, net):
        assert [r.serialized for r in net.reactions.catalysed()] == ["@GRAIN.H.H__H2"]


class TestPlacement:
    def test_the_product_copy_is_dropped(self, make_network):
        net = make_network(["H + H + @GRAIN -> H2 + @GRAIN [] 3e-17"])
        (reaction,) = list(net.reactions)

        assert reaction.serialized == "@GRAIN.H.H__H2"
        assert reaction.products.names() == ["H2"]

    def test_a_product_only_catalyst_is_rejected(self, make_network):
        with pytest.raises(ParserError, match="only among the products"):
            make_network(["H + H -> H2 + @GRAIN [] 3e-17"])

    def test_two_catalysts_are_rejected(self, make_network):
        with pytest.raises(ParserError, match="one catalyst"):
            make_network(["H + H + @GRAIN + @PAH -> H2 [] 3e-17"])
