"""Sanity checks on the HTML replay and on the paper's citation record."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_figure_three():
    text = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="sample" type="application/json">(.*?)</script>', text, re.S)[1])
    assert data["source"] == "learn21"
    assert len(data["rows"]) == 19
    assert all(len(row) == 41 for row in data["rows"])
    targets = [p for row in data["rows"] for p in row if p]
    assert len(targets) == 302
    assert [sum(d <= t for d, _ in targets) for t in (0, 8, 12)] == [0, 297, 302]
    for d, key in targets:
        assert d > 0 and data["donors"][key][2] > 0
    p, r = data["rows"][9][17], data["rows"][9][20]
    assert p[1] == "210,179" and round(p[0], 2) == 5.79
    assert round(r[0], 2) == 8.59


def test_citation_matches_readme():
    c = json.loads((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["preferred-citation"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert c["title"] in readme and c["url"] in readme
    expected = [a["given-names"] + " " + a["family-names"] for a in c["authors"]]
    for path in ("README.md", "docs/README.zh-CN.md"):
        authors = _author_links(path)
        assert [name for _, name, _ in authors] == expected


def _author_links(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    return re.findall(
        r'<a href="https://openreview\.net/profile\?id=~([^"]+)">([^<]+)</a><sup>([^<]+)</sup>',
        text,
    )


def test_author_profiles_and_affiliations():
    authors = _author_links("README.md")
    assert authors == _author_links("docs/README.zh-CN.md")
    assert [profile for profile, _, _ in authors] == [
        "Yucheng_Xiao2", "Tinghe_Zhang3", "Haojia_Xiang2",
        "Shilei_Chen1", "Jiaxing_Li9", "Jiaheng_Chen2",
    ]
    assert [mark for _, _, mark in authors] == ["1,3", "1,2", "3", "3", "1,3", "1,3*"]
    assert [name for _, name, mark in authors if "*" in mark] == ["Jiaheng Chen"]
