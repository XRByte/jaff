# ABOUTME: The bundled RATE22 jaff.toml sums the database's sums of fits (same reaction,
# ABOUTME: same range, several lines) and leaves every other reaction to preserve-first

import math
import shutil

import pytest

from jaff import Network
from tests._paths import REPO_ROOT

RATE22 = REPO_ROOT / "networks" / "rate22_final"

#: Reaction -> the UMIST lines whose fits add up (Millar et al. 2024, sect. 2.2).
SUMS = {
    "H + CH2 -> CH + H2": ("7343", "7344"),
    "SiH + H2O -> SiOH + H2": ("7741", "7742"),
    "SiH + H2O -> HSiO + H2": ("7743", "7744"),
    "SiH + H2O -> H2SiO + H": ("7745", "7746"),
    "Al + H2O -> AlOH + H": ("7754", "7755"),
    "CN + HC3N -> NC4N + H": ("8053", "8054"),
    "C + S -> CS + _PHOTON": ("8601", "8602", "8603", "8604"),
    "O + Si -> SiO + _PHOTON": ("8666", "8667"),
}


def _lines():
    text = (RATE22 / "rate22_final.rates.jet").read_text(encoding="utf-8")

    return {line.split(":", 1)[0]: line for line in text.splitlines()}


def _kooij(line, tgas):
    alpha, beta, gamma = (float(x) for x in line.split(":")[9:12])

    return alpha * (tgas / 300.0) ** beta * math.exp(-gamma / tgas)


@pytest.fixture(scope="module")
def rate22(tmp_path_factory):
    """RATE22 without line 2061 (it repeats 1452's rate; see the network's docs)."""
    folder = tmp_path_factory.mktemp("rate22")
    lines = [line for n, line in _lines().items() if n != "2061"]
    (folder / "rate22.jet").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy(RATE22 / "jaff.toml", folder / "jaff.toml")

    return Network(folder / "rate22.jet", funcfile=False)


@pytest.mark.parametrize("verbatim", SUMS)
def test_the_fits_add_up(rate22, verbatim):
    lines = _lines()
    reaction = next(r for r in rate22.reactions if r.verbatim == verbatim)
    tgas = 300.0  # inside every listed range (the narrowest: 250-400 K)
    value = float(reaction.rate.coefficient.subs(rate22.symbols.tgas, tgas))

    expected = sum(_kooij(lines[n], tgas) for n in SUMS[verbatim])
    assert value == pytest.approx(expected, rel=1e-2)  # parser rounds (issue #190)


def test_other_duplicates_keep_the_first_line(rate22):
    reaction = next(r for r in rate22.reactions if r.verbatim == "CH4 + CN -> HCN + CH3")
    value = float(reaction.rate.coefficient.subs(rate22.symbols.tgas, 200.0))

    assert value == pytest.approx(_kooij(_lines()["7244"], 200.0), rel=1e-2)
