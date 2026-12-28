# ABOUTME: KIDA species are read from the format's fixed columns (3A11, 1x, 5A11), so a
# ABOUTME: wide alpha is not taken for a product; a trailing "!" comment is harmless

from pathlib import Path

import pytest

from jaff.core.parsers.network._formats.kida.reaction import KidaReaction

# kida.uva.2024 line 7973 (ID 7374): C+ + CS2 -> CS+ + CS, Kooij (formula 3)
ROW = "C+         CS2                    CS+        CS                                            1.000E-09  0.000E+00  0.000E+00 2.00e+00 0.00e+00 logn  4  -9999   9999  3  7374 1  1"

#: The alpha field: columns 90-100 (1-based) of the line.
ALPHA = slice(89, 100)


def _parse(line: str) -> dict:
    return KidaReaction().parse(line, 1, {}, Path("network.dat"))


def _with_alpha(alpha: str) -> str:
    return ROW[: ALPHA.start] + alpha.rjust(11) + ROW[ALPHA.stop :]


@pytest.mark.parametrize("alpha", ["-1.000E-09", "-1.0000E-09"])
def test_alpha_filling_its_field_is_not_a_product(alpha):
    fields = _parse(_with_alpha(alpha))

    assert fields["reactants"] == ["C+", "CS2"]
    assert fields["products"] == ["CS+", "CS"]
    assert fields["rate"] == "-1e-09"


def test_standard_row_is_unchanged():
    fields = _parse(ROW)

    assert fields["products"] == ["CS+", "CS"]
    assert fields["rate"] == "1e-09"


def test_trailing_comment_is_ignored():
    """Nautilus drops a line's text after "!"; after the last column it changes nothing."""
    commented = _parse(ROW + "  ! measured at 300 K")

    assert commented == {**_parse(ROW), "line": commented["line"]}
