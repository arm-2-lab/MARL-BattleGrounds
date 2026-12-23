"""Check that ported method code carries its source's license and has a credit.

Contracts: every file under baselines/ whose description names another project's
repository, or says that it adapts Mava or JaxMARL, starts with a license notice and is
named in docs/method_sources.md; every file that page names exists; every commit that
such a description names is written out in full on the page; and MIT notices keep their
copyright line and their whole permission text.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
BASELINES = ROOT / "src/marl_battlegrounds/baselines"
PAGE = (ROOT / "docs/method_sources.md").read_text()
DONORS = PAGE.split("## Donor Projects")[1].split("## What We Reused")[0]
SOURCE = re.compile(r"``[\w-]+/[\w-]+``|adapts\s+(Mava|JaxMARL)")


def described_sources() -> list[Path]:
    files = sorted(BASELINES.rglob("*.py"))
    return [
        path
        for path in files
        if SOURCE.search(ast.get_docstring(ast.parse(path.read_text())) or "")
    ]


def notice(path: Path) -> str:
    return path.read_text().split('"""', 1)[0]


def test_the_known_ports_are_found() -> None:
    names = {path.name for path in described_sources()}
    assert names >= {
        "poam.py",
        "mix.py",
        "gate.py",
        "losses.py",
        "networks.py",
        "bm_poam.py",
        "hypermarl.py",
        "qmix.py",
        "pqn.py",
    }


@pytest.mark.parametrize("path", described_sources(), ids=lambda path: path.name)
def test_ported_code_has_a_license_and_a_credit(path: Path) -> None:
    text = notice(path)
    assert "Licensed under the Apache License" in text or "MIT License" in text
    assert f"{path.name}`" in DONORS
    description = ast.get_docstring(ast.parse(path.read_text())) or ""
    for commit in re.findall(r"``([0-9a-f]{8,40})``", description):
        assert re.search(rf"`{commit}[0-9a-f]*`", DONORS)


@pytest.mark.parametrize(
    "path",
    [path for path in BASELINES.rglob("*.py") if "# MIT License" in notice(path)],
    ids=lambda path: path.name,
)
def test_mit_notices_are_whole(path: Path) -> None:
    text = notice(path)
    assert re.search(r"# Copyright \(c\) \d{4} \w+", text)
    assert "# Permission is hereby granted, free of charge" in text
    assert text.count("# SOFTWARE.") == text.count("# MIT License")


def test_every_credited_file_exists() -> None:
    folder = BASELINES
    for match in re.finditer(r"`(baselines/)?((?:\w+/)*\w+\.py)`", DONORS):
        if match[1]:
            folder = (BASELINES / match[2]).parent
        assert (folder / Path(match[2]).name).is_file(), match[0]
