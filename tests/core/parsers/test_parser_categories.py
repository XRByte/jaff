# ABOUTME: The reaction categories each network parser reports (driver, mechanism,
# ABOUTME: phase, and collision for an implied third body), per source-format code

from __future__ import annotations

import pytest

from jaff.core.parsers.network._formats.kida.reaction import KidaReaction
from jaff.core.parsers.network._formats.krome.reaction import KromeReaction
from jaff.core.parsers.network._formats.prizmo.reaction import PrizmoReaction
from jaff.core.parsers.network._formats.uclchem.reaction import UclchemReaction
from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction


def _cats(driver, mechanism, phase="gas", **extra) -> dict:
    return {"driver": driver, "mechanism": mechanism, "phase": phase, **extra}


class TestKida:
    LINES = {
        0: "GRAIN-     C+                     GRAIN0     C                                             2.300e-05  5.000e-01  0.000e+00 1.00e+00 0.00e+00 logn  0  -9999   9999  0  7353 1  1",
        1: "N2         CR                     N          N                                             5.000e+00  0.000e+00  0.000e+00 1.25e+00 0.00e+00 logn  1  -9999   9999  1     1 1  1",
        2: "HC7N       CRP                    CN         C6H                                           1.750e+03  0.000e+00  0.000e+00 1.50e+00 0.00e+00 logn  2  -9999   9999  1    12 1  1",
        3: "C4H2       Photon                 H          C4H                                           1.900e-09  0.000e+00  1.640e+00 2.00e+00 0.00e+00 logn  3  -9999   9999  2   269 1  2",
        4: "CH         C+                     H          C2+                                           4.300e-01  1.370e-09  3.330e+00 2.00e+00 0.00e+00 logn  4     10    800  4   621 2  2",
        5: "Fe         C+                     C          Fe+                                           2.600e-09  0.000e+00  0.000e+00 2.00e+00 0.00e+00 logn  5     10    280  3  5305 1  1",
        6: "H          C+                     CH+        Photon                                        1.700e-17  0.000e+00  0.000e+00 1.00e+01 0.00e+00 logn  6     10    280  3  6401 1  1",
        7: "C          C-                     C2         e-                                            5.000e-10  0.000e+00  0.000e+00 2.00e+00 0.00e+00 logn  7     10    280  3  6499 1  1",
        8: "C          e-                     C-                                                       3.000e-15  0.000e+00  0.000e+00 2.00e+00 0.00e+00 logn  8     10    280  3  6596 1  1",
        10: "XH         XH                     H2                                                       1.000e+00  0.000e-00  0.000e+00 1.00e+00 0.00e+00 logn 10  -9999   9999 10  7365 1  1",
        11: "H                                 XH                                                       7.920e-05  5.000e-01  0.000e+00 1.00e+00 0.00e+00 logn 11  -9999   9999 11  7366 1  1",
    }

    @pytest.mark.parametrize(
        ("itype", "expected"),
        [
            (0, _cats("thermal", "grain_charging", "grain_catalysed")),
            (1, _cats("cosmic_ray", None)),
            (2, _cats("cosmic_ray_photon", None)),
            (3, _cats("uv", None)),
            (4, _cats("thermal", None)),
            (5, _cats("thermal", "charge_exchange")),
            (6, _cats("thermal", "radiative_association")),
            (7, _cats("thermal", "associative_detachment")),
            (8, _cats("thermal", "electron_capture")),
            (10, _cats(None, None)),
            (11, _cats("thermal", "freeze_out", "gas_grain")),
        ],
    )
    def test_itype(self, itype, expected):
        fields = KidaReaction().parse(self.LINES[itype], 1, {}, "k.dat")

        assert fields["categories"] == expected

    @pytest.mark.parametrize("itype", [10, 12, 99])
    def test_unlisted_itype_says_nothing(self, itype):
        assert KidaReaction._categories(itype, ["CO", "H"], ["HCO+", "e-"]) == _cats(
            None, None
        )

    @pytest.mark.parametrize(
        ("rr", "pp", "mechanism"),
        [
            (["H", "H", "@GRAIN"], ["H2"], "h2_formation"),
            (["C+", "e-", "@GRAIN"], ["C"], "recombination"),
            (["CO", "@GRAIN"], ["CO"], None),
        ],
    )
    def test_grain_assisted(self, rr, pp, mechanism):
        assert KidaReaction._categories(9, rr, pp) == _cats(
            "thermal", mechanism, "grain_catalysed"
        )


class TestUdfa:
    LINES = {
        "CP": '821:CP:C:CRP:C+:e-:::1:2.30e-17:0.00:0.0:10:41000:L:C:"":"":',
        "CR": '833:CR:C-:CRPHOT:C:e-:::1:1.30e-17:0.00:250.0:10:41000:E:C:"":"":',
        "PH": '8057:PH:C-:PHOTON:C:e-:::1:1.45e-08:0.00:0.5:10:41000:C:C:"":"":',
        "NN": '7039:NN:C2:C2H2:C4H:H:::1:2.88e-10:-1.14:77.0:24:300:M:A:"":"":',
    }

    @pytest.mark.parametrize(
        ("code", "driver"),
        [
            ("CP", "cosmic_ray"),
            ("CR", "cosmic_ray_photon"),
            ("PH", "uv"),
            ("NN", "thermal"),
        ],
    )
    def test_driver_from_code(self, code, driver):
        (segment,) = UdfaReaction().parse(self.LINES[code], 1, {}, "r.rates")

        assert segment["categories"] == _cats(driver, None)


class TestUclchem:
    @staticmethod
    def _parse(line: str) -> dict:
        return UclchemReaction().parse(
            line + ",1.0,0.0,0.0,0.0,10000.0,0.0,False", 1, {}, "u.csv"
        )

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("C,PHOTON,NAN,C+,E-,NAN,NAN", _cats("uv", None)),
            ("C,CRP,NAN,C+,E-,NAN,NAN", _cats("cosmic_ray", None)),
            ("C,CRPHOT,NAN,C+,E-,NAN,NAN", _cats("cosmic_ray_photon", None)),
            ("#CO,PHOTON,NAN,#C,#O,NAN,NAN", _cats("uv", None, "surface")),
            ("C,OH,NAN,CO,H,NAN,NAN", _cats("thermal", None)),
            ("C,FREEZE,NAN,#C,NAN,NAN,NAN", _cats("thermal", "freeze_out", "gas_grain")),
            (
                "E-,FREEZE,NAN,NAN,NAN,NAN,NAN",
                _cats("thermal", "freeze_out", "gas_grain"),
            ),
            ("#C,THERM,NAN,C,NAN,NAN,NAN", _cats("thermal", "desorption", "gas_grain")),
            (
                "#C,DESCR,NAN,C,NAN,NAN,NAN",
                _cats("cosmic_ray", "desorption", "gas_grain"),
            ),
            (
                "#C,DEUVCR,NAN,C,NAN,NAN,NAN",
                _cats("cosmic_ray_photon", "desorption", "gas_grain"),
            ),
            (
                "#C,DESOH2,NAN,C,NAN,NAN,NAN",
                _cats("thermal", "h2_formation_desorption", "gas_grain"),
            ),
            (
                "#H,#H,LH,#H2,NAN,NAN,NAN",
                _cats("thermal", "langmuir_hinshelwood", "surface"),
            ),
            (
                "@H,@H,LH,@H2,NAN,NAN,NAN",
                _cats("thermal", "langmuir_hinshelwood", "bulk"),
            ),
            (
                "#H,#H,LHDES,H2,NAN,NAN,NAN",
                _cats("thermal", "langmuir_hinshelwood", "gas_grain"),
            ),
            ("H,#H,ER,#H2,NAN,NAN,NAN", _cats("thermal", "eley_rideal", "gas_grain")),
            ("H,#H,ERDES,H2,NAN,NAN,NAN", _cats("thermal", "eley_rideal", "gas_grain")),
            (
                "H,H,H2FORM,H2,NAN,NAN,NAN",
                _cats("thermal", "h2_formation", "grain_catalysed"),
            ),
            (
                "@C,BULKSWAP,NAN,#C,NAN,NAN,NAN",
                _cats("thermal", "bulk_swap", "surface_bulk"),
            ),
            (
                "#C,SURFSWAP,NAN,@C,NAN,NAN,NAN",
                _cats("thermal", "surface_swap", "surface_bulk"),
            ),
        ],
    )
    def test_categories(self, line, expected):
        assert self._parse(line)["categories"] == expected


KROME_STATE = {
    "idx": True,
    "nreact": 3,
    "nprod": 4,
    "tmin": True,
    "tmax": True,
    "rate": True,
}


def _krome(line: str) -> dict:
    return KromeReaction().parse(line, 1, KROME_STATE, "net.jet")["categories"]


class TestKrome:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("1,H2,g,,H,H,,,NONE,NONE,1e-10", _cats("uv", None)),
            ("1,H2,CR,,H2+,E,,,NONE,NONE,1e-17", _cats("cosmic_ray", None)),
            ("1,H2,CRP,,H2+,E,,,NONE,NONE,1e-17", _cats("cosmic_ray", None)),
            ("1,CO,CRPHOT,,C,O,,,NONE,NONE,1e-17", _cats("cosmic_ray_photon", None)),
            ("1,H2,H+,,H2+,H,,,NONE,NONE,1e-10*exp(-2*av)", _cats("uv", None)),
            ("1,H2,H+,,H2+,H,,,NONE,NONE,1e-17*crate", _cats("cosmic_ray", None)),
            ("1,H2,H+,,H2+,H,,,NONE,NONE,1e-10", _cats(None, None)),
            (
                "1,H+,E,,H,g,,,NONE,NONE,1e-12",
                _cats("thermal", "radiative_recombination"),
            ),
            (
                "1,H,E,,H-,g,,,NONE,NONE,1e-16",
                _cats("thermal", "radiative_electron_attachment"),
            ),
            (
                "1,H,H+,,H2+,g,,,NONE,NONE,1e-18",
                _cats("thermal", "radiative_association"),
            ),
        ],
    )
    def test_categories(self, line, expected):
        assert _krome(line) == expected

    def test_total_density_marks_an_implied_third_body(self):
        assert _krome("1,C,C,,C2,,,,NONE,NONE,5.99d-33*ntot") == _cats(
            None, None, collision="3_body"
        )

    def test_grain_comment_recombination(self):
        line = "1,C+,E,,C,,,,NONE,NONE,1e-14 # grain"
        assert _krome(line) == _cats("thermal", "recombination", "grain_catalysed")

    def test_grain_comment_other_reaction(self):
        line = "1,H,H,,H2,,,,NONE,NONE,1e-17 # grain"
        assert _krome(line) == _cats("thermal", None, "grain_catalysed")


def _prizmo(reaction: str, rate: str) -> dict:
    return PrizmoReaction().parse(f"{reaction} [] {rate}", 1, {}, "n.dat")["categories"]


class TestPrizmo:
    @pytest.mark.parametrize(
        ("rate", "expected"),
        [
            ("1e-10 * exp(-2 * av)", _cats("uv", None)),
            ("1e-10 * photo", _cats("uv", None)),
            ("0.46 * user_cr", _cats("cosmic_ray", None)),
            ("1e-10 * crate", _cats("cosmic_ray", None)),
            ("1e-30 * ntot", _cats(None, None, collision="3_body")),
            ("1e-10 * avgval", _cats(None, None)),
        ],
    )
    def test_rate_words(self, rate, expected):
        assert _prizmo("H + H -> H2", rate) == expected

    def test_photo_keyword(self):
        assert _prizmo("H -> H+ + E", "PHOTO, 13.6") == _cats("uv", None)

    def test_dust_freezing(self):
        assert _prizmo("CO -> CO_DUST", "1.0") == _cats(
            "thermal", "freeze_out", "gas_grain"
        )

    def test_dust_evaporation(self):
        assert _prizmo("CO_DUST -> CO", "1150.0") == _cats(
            "thermal", "desorption", "gas_grain"
        )
