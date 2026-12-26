# ABOUTME: UDFA per-range metadata (source type, accuracy, DOI, notes) kept as each rate
# ABOUTME: segment's notes; summed fits keep both lines' notes, dropped duplicates none

import pytest

from jaff.core.parsers.network._formats.udfa.reaction import UdfaReaction

FULL = (
    "1:AD:C-:C:C2:e-:::1:5.00e-10:0.00:0.0:10:41000:L:C:"
    '"10.1086/190665":"Prasad and Huntress 1980":'
)
NO_NOTE = "158:IN:H:CH2+:CH+:H2:::1:1.70e-11:0.00:0.0:10:41000:M:A:10.1086/161046:"
LETTERS_ONLY = "96:IN:C:H3+:CH+:H2:::1:5.80e-10:0.0:0.0:10:41000:E:B:"
EXTRA = (
    '1209:CR:CH2NH2:CRPHOT:CH2NH:H:::1:1.30E-17:0.00:4750.0:10:41000:E:D:"":'
    '"C Walsh via OSU": ! large gamma'
)
TWO_RANGES = (
    "74:AD:H-:H:H2:e-:::2:4.82e-09:0.02:4.3:10:100:M:A:"
    '"10.1103/PhysRevA.82.042708":"06_4031D.notes":'
    "4.32e-09:-0.39:39.4:101:3000:M:B:"
    '"10.1103/PhysRevA.82.042708":"06_4031D.notes":'
)
SUM_A = (
    "7343:NN:H:CH2:CH:H2:::1:2.50e-10:0.00:1.67:5:1000:C:C:"
    '"10.1021/acs.jpca9b06212":"Garcia E et al, JPC A, 123, 7408 (2019)":'
)
SUM_B = (
    "7344:NN:H:CH2:CH:H2:::1:5.98e-11:0.00:280.5:5:1000:M:B:"
    '"10.1021/other":"Second source":'
)


def _notes(line):
    return [segment["notes"] for segment in UdfaReaction().parse(line, 7, {}, "r")]


class TestParser:
    def test_all_four_fields(self):
        assert _notes(FULL) == [
            {
                "source_type": "L",
                "accuracy": "C",
                "reference": "10.1086/190665",
                "note": "Prasad and Huntress 1980",
            }
        ]

    def test_missing_fields_are_left_out(self):
        assert _notes(NO_NOTE) == [
            {"source_type": "M", "accuracy": "A", "reference": "10.1086/161046"}
        ]
        assert _notes(LETTERS_ONLY) == [{"source_type": "E", "accuracy": "B"}]

    def test_empty_reference_left_out_and_extra_fields_join_the_note(self):
        assert _notes(EXTRA) == [
            {
                "source_type": "E",
                "accuracy": "D",
                "note": "C Walsh via OSU; ! large gamma",
            }
        ]

    def test_each_range_has_its_own_notes(self):
        first, second = _notes(TWO_RANGES)

        assert (first["accuracy"], second["accuracy"]) == ("A", "B")


def _net(tmp_path, lines, **kwargs):
    from jaff import Network

    path = tmp_path / "n.rates"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return Network(str(path), **kwargs)


class TestSegments:
    def test_segment_holds_one_mapping_per_line(self, tmp_path):
        (reaction,) = _net(tmp_path, [FULL]).reactions
        (segment,) = reaction.rate_segments

        assert segment.notes == (_notes(FULL)[0],)

    def test_two_ranges_two_segments(self, tmp_path):
        (reaction,) = _net(tmp_path, [TWO_RANGES]).reactions

        accuracies = [s.notes[0]["accuracy"] for s in reaction.rate_segments.sort()]
        assert accuracies == ["A", "B"]

    def test_summed_fits_keep_both_lines(self, tmp_path):
        net = _net(tmp_path, [SUM_A, SUM_B], reactions={"duplicate_policy": "sum"})
        (segment,) = net.reactions[0].rate_segments

        assert [n["note"] for n in segment.notes] == [
            "Garcia E et al, JPC A, 123, 7408 (2019)",
            "Second source",
        ]

    @pytest.mark.parametrize(
        "policy, kept", [("preserve-first", "C"), ("preserve-last", "B")]
    )
    def test_a_dropped_duplicate_drops_its_notes(self, tmp_path, policy, kept):
        net = _net(tmp_path, [SUM_A, SUM_B], reactions={"duplicate_policy": policy})
        (segment,) = net.reactions[0].rate_segments

        assert [n["accuracy"] for n in segment.notes] == [kept]
