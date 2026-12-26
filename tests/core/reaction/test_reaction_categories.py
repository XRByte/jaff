# ABOUTME: Reaction.categories on built networks: identity (merge key), lookups by
# ABOUTME: category name, with_category, photo reactions, implied third bodies

from __future__ import annotations

import pytest
from sympy import Symbol

from jaff import Network
from jaff.core.reaction.categories import ReactionCategories, category
from jaff.errors import ParserError

NET = "H + H -> H2 [] 1e-17\nC -> C+ + E [] PHOTO, 11.3\nO -> O+ + E [] PHOTO, 13.6\n"


@pytest.fixture
def net(make_network):
    return make_network(NET, name="r.jet")


@pytest.fixture(scope="module")
def cothin():
    return Network("COthin")  # C + C -> C2 with and without an ntot factor


class TestReactionCategories:
    def test_type_is_gone(self, net):
        assert not hasattr(net.reactions[0], "type")

    def test_two_body_without_signal(self, net):
        cats = net.reactions["H.H__H2"].categories

        assert isinstance(cats, ReactionCategories)
        assert cats.collision is category("2_body")
        assert cats.driver is None
        assert cats.mechanism is None

    def test_photo_line(self, net):
        cats = net.reactions["C._PHOTON__C+.e-"].categories

        assert cats.collision is category("1_body")
        assert cats.driver is category("uv")
        assert "photon" in cats

    def test_photo_component_only_for_uv(self, net):
        assert net.reactions["C._PHOTON__C+.e-"].photo is not None
        assert net.reactions["H.H__H2"].photo is None


class TestFilters:
    def test_with_category_matches_children_in_order(self, net):
        found = net.reactions.with_category("photon")

        assert [r.verbatim for r in found] == [
            "C + _PHOTON -> C+ + e-",
            "O + _PHOTON -> O+ + e-",
        ]

    def test_with_category_is_cached(self, net):
        assert net.reactions.with_category("uv") is net.reactions.with_category("uv")

    def test_with_category_unknown_name(self, net):
        with pytest.raises(KeyError, match="photon"):
            net.reactions.with_category("photn")

    def test_categories_vector(self, net):
        assert [c.key for c in net.reactions.categories()] == [
            "2_body|-|-",
            "1_body|uv|-",
            "1_body|uv|-",
        ]

    def test_photo_reactions(self, net):
        assert len(net.reactions.photo_reactions()) == 2
        assert list(net.reactions.photo_reaction_truths()) == [0, 1, 1]
        assert list(net.reactions.photo_reaction_indices()) == [1, 2]

    def test_with_type_and_types_are_gone(self, net):
        assert not hasattr(net.reactions, "with_type")
        assert not hasattr(net.reactions, "types")


class TestImpliedThirdBody:
    def test_both_reactions_are_kept(self, cothin):
        keys = sorted(r.categories.key for r in cothin.reactions.all("C.C__C2"))

        assert keys == ["2_body|-|-", "3_body|-|-"]

    def test_tuple_lookup_by_category(self, cothin):
        three = cothin.reactions["C.C__C2", "3_body"]

        assert three.categories.collision is category("3_body")
        assert ("C.C__C2", "3_body") in cothin.reactions
        assert ("C.C__C2", "uv") not in cothin.reactions

    def test_tuple_lookup_must_be_unique(self):
        # popsicle: H2 -> H + H without a driver and by cosmic rays, both 1_body
        with pytest.raises(KeyError, match="2 matches"):
            Network("popsicle").reactions["H2__H.H", "1_body"]

    def test_get_with_category(self, cothin):
        found = cothin.reactions.get("C.C__C2", category="2_body")

        assert found is not None and not isinstance(found, list)
        assert found.categories.collision is category("2_body")
        assert cothin.reactions.get("C.C__C2", category="uv") is None

    def test_equality_includes_categories(self, cothin):
        two, three = cothin.reactions.all("C.C__C2")

        assert two != three
        assert hash(two) == hash(three)

    def test_reference_by_category(self, cothin):
        reactions = cothin.reactions
        ref = reactions.reference("C.C__C2", category="3_body")

        assert ref == Symbol("rc[C.C__C2|3_body]")
        assert (
            reactions.resolve_rate_references(ref)
            == reactions["C.C__C2", "3_body"].rate.coefficient
        )

    def test_ambiguous_reference(self, cothin):
        reactions = cothin.reactions

        with pytest.raises(ParserError, match="2_body.*3_body.*category="):
            reactions.resolve_rate_references(reactions.reference("C.C__C2"))
