"""Run with: python -m pytest"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import parse_transcript  # noqa: E402


def table(*courses):
    rows = "".join(
        f"<tr><td>1</td><td>{code}</td><td>{name}</td><td>1</td>"
        f"<td>{credit}</td><td>{grade}</td><td></td></tr>"
        for code, name, credit, grade in courses
    )
    return f"<table><tbody>{rows}</tbody></table>"


def counted(*courses):
    return {k: v for k, v in parse_transcript(table(*courses)).items() if v}


def test_sample_matches_the_printed_total():
    totals = parse_transcript((ROOT / "transcript.pdf.ocr.md").read_text())
    assert totals == {"S": 0.0, "A": 86.0, "B": 42.0, "C": 24.0, "Pass": 0.0}
    assert sum(totals.values()) == 152


def test_passed_retake_is_counted():
    assert counted(("X1", "Kimia", 3, "E"), ("X1", "Kimia", 3, "B")) == {"B": 3.0}


def test_course_is_counted_once():
    assert counted(("X1", "Kimia", 3, "B"), ("X1", "Chemistry", 3, "B")) == {"B": 3.0}


def test_failed_and_unknown_grades_are_not_counted(capsys):
    assert counted(("X1", "Kimia", 3, "F"), ("X2", "Fisika", 2, "-")) == {}
    assert "X2: unknown grade '-'" in capsys.readouterr().err


def test_s_grade():
    assert counted(("X1", "Kimia", 3, "S")) == {"S": 3.0}
