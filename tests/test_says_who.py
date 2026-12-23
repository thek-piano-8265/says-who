import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import says_who as sw

SUITE = """import pytest
def test_a():
    assert f(1) == pytest.approx(3.14159)
def test_b():
    assert g(2) == 0
    assert g(3) == pytest.approx(1 / np.sqrt(2))
"""


def make(tmp_path):
    (tmp_path / "test_x.py").write_text(SUITE, encoding="utf-8")
    return str(tmp_path)


def test_draft_lists_numbers_and_formulas_and_skips_round_ones(tmp_path):
    d = make(tmp_path)
    assert sw.draft(d) == (2, 2)
    assert sorted(k[2] for k in sw.notes(d)) == ["1 / np.sqrt(2)", "3.14159"]


def test_draft_never_overwrites_a_note(tmp_path):
    d = make(tmp_path); sw.draft(d)
    p = tmp_path / "SAYS_WHO.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("3.14159,,", "3.14159,by_hand,ratio of a circle"), encoding="utf-8")
    assert sw.draft(d) == (2, 0)
    assert sw.notes(d)[("test_x.py", "test_a", "3.14159")] == ("by_hand", "ratio of a circle")


def test_check_counts_and_strict(tmp_path, capsys):
    d = make(tmp_path); sw.draft(d)
    assert sw.main(["check", d, "--strict"]) == 1
    p = tmp_path / "SAYS_WHO.csv"
    t = p.read_text(encoding="utf-8").replace("3.14159,,", "3.14159,own_output,").replace("1 / np.sqrt(2),,", "1 / np.sqrt(2),published,a book")
    p.write_text(t, encoding="utf-8")
    assert sw.main(["check", d, "--strict"]) == 0
    assert "1 rest on a source outside the code, 1 on the code's own output, 0 unsaid" in capsys.readouterr().out


def test_outside_kind_needs_a_written_source(tmp_path):
    d = make(tmp_path); sw.draft(d)
    p = tmp_path / "SAYS_WHO.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("3.14159,,", "3.14159,published,"), encoding="utf-8")
    assert sw.check(d)[1][""] == 2
