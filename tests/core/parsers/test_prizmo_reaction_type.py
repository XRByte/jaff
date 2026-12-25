# ABOUTME: PRIZMO reaction categories from the rate: whole words only (av, photo, crate, ntot),
# ABOUTME: so names that merely contain them (avgval, photon_flux) stay "unknown"

import pytest

from jaff.core.parsers.network._formats.prizmo.reaction import PrizmoReaction


def _categories(rate, reaction="H + H -> H2"):
    return PrizmoReaction().parse(f"{reaction} [] {rate}", 1, {}, "n.dat")["categories"]


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        ("1e-10 * exp(-2 * av)", {"driver": "uv"}),
        ("1e-10 * exp(-2 * Av)", {"driver": "uv"}),
        ("1e-10 * photo", {"driver": "uv"}),
        ("0.46 * user_cr", {"driver": "cosmic_ray"}),
        ("1e-10 * crate", {"driver": "cosmic_ray"}),
        ("1e-30 * ntot", {"driver": None, "collision": "3_body"}),
    ],
)
def test_whole_words_set_the_categories(rate, expected):
    cats = _categories(rate)

    assert {key: cats.get(key) for key in expected} == expected


@pytest.mark.parametrize(
    "rate",
    [
        "1e-10 * exp(-avgval)",
        "1e-10 * wave",
        "1e-10 * photon_flux",
        "1e-10 * ntotal",
        "1e-10 * crate_scale",
    ],
)
def test_names_containing_them_do_not(rate):
    assert _categories(rate) == {"driver": None, "mechanism": None, "phase": "gas"}


def test_photo_keyword_still_makes_a_photo_reaction():
    assert _categories("PHOTO, 13.6", reaction="H -> H+ + E")["driver"] == "uv"
