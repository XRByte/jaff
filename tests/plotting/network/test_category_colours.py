# ABOUTME: Network figures coloured by reaction category: the axis chosen (auto, driver,
# ABOUTME: mechanism, collision), colours and shapes by frequency, the legend heading

from __future__ import annotations

import matplotlib
import pytest

from jaff.plotting.network._markers import SHAPES, category_shapes
from jaff.plotting.network._themes import (
    NETWORK_THEMES,
    label_colours,
    ordered_labels,
    reaction_labels,
)

matplotlib.use("Agg")

NETWORK = [
    "H + H -> H2 [] 1e-10",
    "H2 -> H + H [] PHOTO, 11.2",
    "H2 + CR -> H + H [] 1e-17",
    "H + H + H -> H2 + H [] 1e-32",
]


@pytest.fixture
def net(make_network):
    return make_network(NETWORK)


class TestLabels:
    @pytest.mark.parametrize(
        "category, labels",
        [
            ("auto", ["unknown", "uv", "cosmic_ray", "unknown"]),
            ("driver", ["unknown", "uv", "cosmic_ray", "unknown"]),
            ("mechanism", ["unknown"] * 4),
            ("collision", ["2_body", "1_body", "1_body", "3_body"]),
        ],
    )
    def test_axis(self, net, category, labels):
        assert reaction_labels(net.reactions, category) == labels

    def test_unknown_axis(self, net):
        with pytest.raises(ValueError, match=r"'phase'.*auto, driver, mechanism"):
            reaction_labels(net.reactions, "phase")


class TestFrequencyOrder:
    def test_commonest_first_ties_in_order(self):
        labels = ["a", "b", "b", "c", "unknown", "c", "unknown", "unknown"]
        assert ordered_labels(labels) == ["b", "c", "a"]

    def test_colours_and_shapes_follow_it(self):
        theme = NETWORK_THEMES["vivid"]
        labels = ["a", "b", "b"]
        assert label_colours(theme, labels) == {
            "b": theme.categories[0],
            "a": theme.categories[1],
        }
        assert category_shapes(labels) == {"b": SHAPES[0], "a": SHAPES[1]}


class TestFigures:
    @pytest.mark.parametrize(
        "category, heading",
        [
            ("auto", "REACTION CATEGORY"),
            ("driver", "DRIVER"),
            ("mechanism", "MECHANISM"),
            ("collision", "COLLISION"),
        ],
    )
    def test_graph_heading(self, net, category, heading):
        _, ax = net.visualize.graph(category=category, show=False)
        assert heading in [t.get_text() for t in ax.texts]

    def test_collision_legend(self, net):
        _, ax = net.visualize.graph(category="collision", show=False)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels[:3] == ["1 body", "2 body", "3 body"]

    def test_species_and_stoichiometry_take_it(self, net):
        _, ax = net.visualize.species("H2", category="driver", show=False)
        assert "DRIVER" in [t.get_text() for t in ax.texts]
        _, ax = net.visualize.stoichiometry(category="collision", show=False)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "1 body" in labels
