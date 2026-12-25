# ABOUTME: Tests for the reaction-category vocabulary (categories.json) and the
# ABOUTME: Category / ReactionCategories classes and the collision count

from __future__ import annotations

import dataclasses

import pytest

from jaff.core.reaction.categories import (
    AXES,
    CATEGORIES,
    ReactionCategories,
    build_categories,
    category,
    collision,
    reaction_categories,
)


def _entry(name: str, axis: str = "mechanism", parent: str | None = None) -> dict:
    return {"name": name, "axis": axis, "parent": parent, "description": name}


class TestVocabulary:
    def test_axes(self):
        assert AXES == ("collision", "driver", "mechanism", "phase")

    def test_every_category_is_on_a_known_axis(self):
        assert {c.axis for c in CATEGORIES.values()} == set(AXES)

    def test_every_category_has_a_description(self):
        assert all(c.description for c in CATEGORIES.values())

    def test_parents_are_on_the_same_axis(self):
        for c in CATEGORIES.values():
            if c.parent is not None:
                assert c.parent.axis == c.axis, c.name

    def test_parent_is_the_shared_object(self):
        assert category("dissociative_recombination").parent is category("recombination")

    @pytest.mark.parametrize("name", ["1_body", "2_body", "3_body", "many_body"])
    def test_collision_values(self, name):
        assert category(name).axis == "collision"

    @pytest.mark.parametrize("name", ["uv", "x_ray", "cosmic_ray_photon"])
    def test_photon_kinds(self, name):
        assert category(name).parent is category("photon")

    def test_cosmic_ray_is_a_particle(self):
        assert category("cosmic_ray").parent is category("particle")

    @pytest.mark.parametrize(
        "name", ["gas", "grain_catalysed", "gas_grain", "surface", "bulk", "surface_bulk"]
    )
    def test_phases(self, name):
        assert category(name).axis == "phase"


class TestCategoryLookup:
    def test_lookup_returns_the_shared_object(self):
        assert category("uv") is CATEGORIES["uv"]

    def test_unknown_name_suggests_close_names(self):
        with pytest.raises(KeyError, match="recombination"):
            category("recombinaton")

    def test_unknown_name_without_close_match(self):
        with pytest.raises(KeyError, match="xyzzy"):
            category("xyzzy")


class TestCategory:
    def test_str_is_the_name(self):
        assert str(category("uv")) == "uv"

    def test_repr_names_the_category_only(self):
        assert repr(category("dissociative_recombination")) == (
            "Category('dissociative_recombination')"
        )

    def test_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            category("uv").name = "x"  # ty: ignore[invalid-assignment]

    def test_ancestors_nearest_first(self):
        assert category("dissociative_recombination").ancestors == (
            category("recombination"),
            category("electron_capture"),
        )

    def test_root_has_no_ancestors(self):
        assert category("photon").ancestors == ()

    def test_is_a_itself(self):
        assert category("uv").is_a("uv")

    def test_is_a_ancestor_by_name_and_object(self):
        c = category("dissociative_recombination")
        assert c.is_a("recombination")
        assert c.is_a(category("electron_capture"))

    def test_is_not_a_descendant(self):
        assert not category("recombination").is_a("dissociative_recombination")

    def test_is_not_a_sibling(self):
        assert not category("x_ray").is_a("uv")

    def test_is_a_unknown_name_raises(self):
        with pytest.raises(KeyError):
            category("uv").is_a("photn")


class TestBuildCategories:
    def test_parent_may_come_after_child(self):
        built = build_categories([_entry("child", parent="root"), _entry("root")])
        assert built["child"].parent is built["root"]

    def test_duplicate_name(self):
        with pytest.raises(ValueError, match="duplicate.*'a'"):
            build_categories([_entry("a"), _entry("a", axis="phase")])

    def test_unknown_axis(self):
        with pytest.raises(ValueError, match="axis 'colour'"):
            build_categories([_entry("a", axis="colour")])

    def test_missing_parent(self):
        with pytest.raises(ValueError, match="parent 'nope'"):
            build_categories([_entry("a", parent="nope")])

    def test_parent_on_another_axis(self):
        with pytest.raises(ValueError, match="axis"):
            build_categories([_entry("p", axis="driver"), _entry("a", parent="p")])

    def test_cycle(self):
        with pytest.raises(ValueError, match="cycle"):
            build_categories([_entry("a", parent="b"), _entry("b", parent="a")])

    def test_missing_key(self):
        with pytest.raises(ValueError, match="description"):
            build_categories([{"name": "a", "axis": "phase", "parent": None}])


def _dr() -> ReactionCategories:
    return reaction_categories(
        collision="2_body",
        driver="thermal",
        mechanism="dissociative_recombination",
        phase="gas",
    )


class TestReactionCategories:
    def test_fields_are_shared_categories(self):
        rc = _dr()
        assert rc.collision is category("2_body")
        assert rc.driver is category("thermal")
        assert rc.mechanism is category("dissociative_recombination")
        assert rc.phase is category("gas")

    def test_accepts_category_objects(self):
        rc = reaction_categories(
            collision=category("1_body"),
            driver=category("uv"),
            mechanism=None,
            phase=category("gas"),
        )
        assert rc.mechanism is None

    def test_category_on_the_wrong_axis(self):
        with pytest.raises(ValueError, match="'uv'.*driver.*phase"):
            ReactionCategories(
                collision=category("1_body"),
                driver=category("uv"),
                mechanism=None,
                phase=category("uv"),
            )

    def test_mechanism_on_the_wrong_axis(self):
        with pytest.raises(ValueError, match="mechanism"):
            reaction_categories(
                collision="1_body", driver="uv", mechanism="gas", phase="gas"
            )

    def test_unknown_name(self):
        with pytest.raises(KeyError):
            reaction_categories(
                collision="2_body", driver="thermal", mechanism="nope", phase="gas"
            )

    def test_key_lists_every_axis(self):
        assert _dr().key == "2_body|thermal|dissociative_recombination|gas"

    def test_key_marks_missing_mechanism(self):
        rc = reaction_categories(
            collision="1_body", driver="uv", mechanism=None, phase="gas"
        )
        assert rc.key == "1_body|uv|-|gas"

    def test_driver_may_be_none(self):
        rc = reaction_categories(
            collision="2_body", driver=None, mechanism=None, phase="gas"
        )
        assert rc.driver is None
        assert rc.key == "2_body|-|-|gas"
        assert [str(c) for c in rc] == ["2_body", "gas"]

    def test_implicit_third_body_differs_in_key(self):
        two = reaction_categories(
            collision="2_body", driver=None, mechanism=None, phase="gas"
        )
        three = reaction_categories(
            collision="3_body", driver=None, mechanism=None, phase="gas"
        )
        assert two.key != three.key

    def test_contains_leaf_and_ancestor(self):
        rc = _dr()
        assert "dissociative_recombination" in rc
        assert "recombination" in rc
        assert "electron_capture" in rc
        assert "2_body" in rc
        assert "gas" in rc

    def test_does_not_contain_other(self):
        rc = _dr()
        assert "photon" not in rc
        assert "radiative_recombination" not in rc

    def test_contains_unknown_name_raises(self):
        with pytest.raises(KeyError):
            "recombinaton" in _dr()  # noqa: B015

    def test_photon_kind_found_through_parent(self):
        rc = reaction_categories(
            collision="1_body", driver="x_ray", mechanism=None, phase="gas"
        )
        assert "photon" in rc
        assert "uv" not in rc

    def test_iter_in_axis_order_skipping_none(self):
        rc = reaction_categories(
            collision="1_body", driver="uv", mechanism=None, phase="gas"
        )
        assert [str(c) for c in rc] == ["1_body", "uv", "gas"]

    def test_equal_and_hashable(self):
        assert _dr() == _dr()
        assert len({_dr(), _dr()}) == 1

    def test_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            _dr().phase = category("bulk")  # ty: ignore[invalid-assignment]


class TestCollision:
    @pytest.mark.parametrize(
        ("reactants", "expected"),
        [
            (["H2", "_PHOTON"], "1_body"),
            (["H2", "_CR"], "1_body"),
            (["H2", "_CRP"], "1_body"),
            (["CO", "_CRPHOT"], "1_body"),
            (["HCO+", "e-"], "2_body"),
            (["GRAIN-", "C+"], "2_body"),
            (["H", "H", "_GRAIN"], "2_body"),
            (["C+", "e-", "_GRAIN"], "2_body"),
            (["H", "H", "@GRAIN"], "2_body"),
            (["H", "H"], "2_body"),
            (["H", "H", "H2"], "3_body"),
            (["#H", "#H"], "2_body"),
            (["H2O", "_DUMMY"], "1_body"),
        ],
    )
    def test_counts_real_particles(self, reactants, expected):
        assert collision(reactants) is category(expected)

    def test_no_real_reactant(self):
        with pytest.raises(ValueError, match="no reactant"):
            collision(["_PHOTON"])

    @pytest.mark.parametrize("count", [4, 5])
    def test_more_than_three_is_many_body(self, count):
        assert collision(["H"] * count + ["_PHOTON"]) is category("many_body")
