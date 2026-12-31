"""Run with: python -m pytest"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
import pipeline  # noqa: E402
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


def test_text_without_a_table_gives_a_warning(capsys):
    assert not any(parse_transcript("1 RF1213 Kimia Dasar 1 3 AB").values())
    assert "no table found" in capsys.readouterr().err


@pytest.mark.parametrize("answer, expected", [
    ("VALID", "[1]"), ("VALID.", "[1]"), ("**VALID**", "[1]"), ("```json\n[2]\n```", "[2]"),
])
def test_validate_output(monkeypatch, answer, expected):
    monkeypatch.setattr(pipeline, "_chat", lambda *args: pipeline._clean(answer))
    assert pipeline.validate_output(None, "model", "[1]") == expected


def test_docker_server_uses_the_requested_model_name(monkeypatch):
    settings = SimpleNamespace(VLLM_GPUS="0", VLLM_MODEL_NAME="chandra")
    module = ModuleType("chandra.settings")
    module.settings = settings
    monkeypatch.setitem(sys.modules, "chandra", ModuleType("chandra"))
    monkeypatch.setitem(sys.modules, "chandra.settings", module)
    monkeypatch.setattr("shutil.which", lambda name: None)
    cmd = main._build_vllm_cmd("datalab-to/chandra")
    assert cmd[cmd.index("--served-model-name") + 1] == "datalab-to/chandra"
