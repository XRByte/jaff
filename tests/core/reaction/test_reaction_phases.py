# ABOUTME: A reaction's phases, derived from its real species (reaction.phases), and
# ABOUTME: the Reactions.with_phases filter: reactions whose species are all in given phases

from __future__ import annotations

import pytest

NETWORK = [
    "H + H + @GRAIN -> H2 [] 3e-17",
    "CO -> CO_DUST []",
    "CO_DUST -> CO [] 1390.",
    "GRAIN-- + C+ -> GRAIN- + C [] 1e-7",
    "H2 -> H + H [] PHOTO, 11.2",
]


@pytest.fixture
def net(make_network):
    return make_network(NETWORK)


class TestReactionPhases:
    @pytest.mark.parametrize(
        "serialized, phases",
        [
            ("@GRAIN.H.H__H2", {"gas"}),
            ("CO__CO(ice)", {"gas", "ice"}),
            ("CO(ice)__CO", {"gas", "ice"}),
            ("C+.GRAIN--__C.GRAIN-", {"gas", "grain"}),
            ("H2._PHOTON__H.H", {"gas"}),
        ],
    )
    def test_phases_of_the_real_species(self, net, serialized, phases):
        assert net.reactions[serialized].phases == frozenset(phases)


class TestWithPhases:
    def test_gas_only(self, net):
        assert [r.serialized for r in net.reactions.with_phases("gas")] == [
            "@GRAIN.H.H__H2",
            "H2._PHOTON__H.H",
        ]

    def test_several_phases(self, net):
        assert [r.serialized for r in net.reactions.with_phases("gas", "ice")] == [
            "@GRAIN.H.H__H2",
            "CO__CO(ice)",
            "CO(ice)__CO",
            "H2._PHOTON__H.H",
        ]

    def test_unknown_phase(self, net):
        with pytest.raises(ValueError, match=r"'dust'.*gas, ice, surf, bulk, grain"):
            net.reactions.with_phases("dust")
