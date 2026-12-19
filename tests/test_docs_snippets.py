"""Run the Python examples in README.md and docs/, and check that relative Markdown links resolve.

Each page's ``python`` fences run top to bottom in one namespace, so a guide can build on its earlier blocks. They run
in a temporary directory. The development suite installs all optional dependencies. A missing module
listed in a docs-test:requires tag must fail instead of silently dropping a block.
"""

import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = ("docs/designs/", "docs/dev/")
LINKED_ROOTS = ("docs", "examples", "benchmarks", "tests", "src")
_FENCE_OPEN = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})python(?P<info>[^`]*)$")
_ANY_FENCE = re.compile(r"^ *(`{3,}|~{3,})")
_TAG = re.compile(r"^docs-test:(?P<name>[a-z]+)(?:=(?P<value>\S+))?$")
_HEADING = re.compile(r"^#{1,6} +(?P<title>.+?) *#*$")
_LINK = re.compile(r"\[[^\]]*\]\((?P<target><[^>]*>|[^)\s]+)(?: +\"[^\"]*\")?\)")
_INLINE_CODE = re.compile(r"`[^`\n]*`")


@dataclass(frozen=True)
class Block:
    line: int
    code: str
    requires: tuple[str, ...]


def _blocks(page: Path) -> list[Block]:
    lines = page.read_text().splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        opening = _FENCE_OPEN.match(lines[index])
        index += 1
        if opening is None:
            continue
        indent = len(opening["indent"])
        closing = opening["indent"] + opening["fence"]
        start = index
        while index < len(lines) and lines[index].rstrip() != closing:
            index += 1
        if index == len(lines):
            raise ValueError(f"{page}:{start}: unterminated python fence")
        body = [line[indent:] for line in lines[start:index]]
        index += 1

        requires: tuple[str, ...] = ()
        for word in opening["info"].split():
            tag = _TAG.match(word)
            if tag is None:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
            if tag["name"] == "requires" and tag["value"] and not requires:
                requires = tuple(tag["value"].split(","))
            else:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
        # Leading newlines keep traceback line numbers equal to the Markdown file's.
        code = "\n" * start + "\n".join(body) + "\n"
        blocks.append(Block(start + 1, code, requires))
    return blocks


def _relative(page: Path) -> str:
    return page.relative_to(ROOT).as_posix()


def _example_pages() -> list[Path]:
    pages = [
        ROOT / "README.md",
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "examples").rglob("*.md")),
    ]
    return [
        page
        for page in pages
        if not _relative(page).startswith(EXCLUDED) and _blocks(page)
    ]


def _linked_pages() -> list[Path]:
    pages = sorted(ROOT.glob("*.md"))
    for name in LINKED_ROOTS:
        pages.extend(sorted((ROOT / name).rglob("*.md")))
    return pages


def _prose_lines(page: Path) -> list[str]:
    """Return the page's lines with fenced code blanked, so code is never read as headings or links."""
    prose = []
    fence = None
    for line in page.read_text().splitlines():
        opening = _ANY_FENCE.match(line)
        if fence is None and opening is not None:
            fence = opening[1][0] * 3
            prose.append("")
        elif fence is not None:
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
            prose.append("")
        else:
            prose.append(line)
    return prose


def _anchors(page: Path) -> set[str]:
    """Heading anchors as GitHub renders them: lowercase, punctuation dropped, spaces to hyphens, repeats numbered."""
    anchors: set[str] = set()
    for line in _prose_lines(page):
        heading = _HEADING.match(line)
        if heading is None:
            continue
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading["title"])
        slug = re.sub(r"[^\w\- ]", "", title.replace("`", "").lower()).replace(" ", "-")
        candidate, repeat = slug, 0
        while candidate in anchors:
            repeat += 1
            candidate = f"{slug}-{repeat}"
        anchors.add(candidate)
    return anchors


def _broken_links(page: Path) -> list[str]:
    broken = []
    for number, line in enumerate(_prose_lines(page), start=1):
        for link in _LINK.finditer(_INLINE_CODE.sub("", line)):
            target = link["target"].strip("<>")
            if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                continue
            path, _, anchor = target.partition("#")
            destination = (page.parent / path).resolve() if path else page
            if not destination.exists():
                broken.append(f"{_relative(page)}:{number}: {target} (missing file)")
            elif (
                anchor
                and destination.suffix == ".md"
                and anchor not in _anchors(destination)
            ):
                broken.append(f"{_relative(page)}:{number}: {target} (missing anchor)")
    return broken


@pytest.mark.parametrize("page", _example_pages(), ids=_relative)
def test_page_examples_run(page, tmp_path, offline_examples):
    namespace = {"__name__": "__docs__"}
    for block in _blocks(page):
        for module in block.requires:
            assert importlib.util.find_spec(module), (
                f"{page}:{block.line} requires {module}"
            )
        exec(compile(block.code, str(page), "exec"), namespace)  # noqa: S102


@pytest.mark.parametrize("page", _linked_pages(), ids=_relative)
def test_relative_links_resolve(page):
    assert _broken_links(page) == []


def test_api_map_points_to_supported_exports():
    exports = json.loads((ROOT / "tests/compat/public_api_v3.json").read_text())
    page = ROOT / "docs/reference/api/index.md"
    documented = set()
    for row in _prose_lines(page):
        if not row.startswith("| `"):
            continue
        _, package, entries, *_ = row.split("|")
        module = package.strip().strip("`")
        names = re.findall(r"`(\w+)`", entries)
        assert names and set(names) <= set(exports[module]), row
        documented.add(module)
    assert documented == set(exports)


def test_redirects_point_to_public_pages():
    redirects = json.loads((ROOT / "docs/redirects.json").read_text())
    for old, name in redirects.items():
        assert not (ROOT / "docs" / old).exists(), old
        assert name not in redirects
        page = ROOT / "docs" / name
        assert page.is_file() and not _relative(page).startswith(EXCLUDED)


def test_fence_tags_control_blocks(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(
        "```python docs-test:requires=optax,meristax\nx = 1\n```\n- item\n  ```python\n  y = 2\n  ```"
    )
    blocks = _blocks(page)
    assert [(b.line, b.requires) for b in blocks] == [
        (2, ("optax", "meristax")),
        (6, ()),
    ]
    assert blocks[1].code.strip() == "y = 2"
    assert blocks[1].code.count("\n") == 6


def test_unknown_fence_tag_is_rejected(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("```python docs-test:skip\nx = 1\n```\n")
    with pytest.raises(ValueError, match="unknown fence tag"):
        _blocks(page)


def test_link_check_reports_missing_files_and_anchors(tmp_path, monkeypatch):
    monkeypatch.setattr(f"{__name__}.ROOT", tmp_path)
    (tmp_path / "other.md").write_text(
        "# Other\n\n## A `code` heading!\n\n## Twice\n\n## Twice\n"
    )
    page = tmp_path / "page.md"
    page.write_text(
        "# Page\n\n[ok](other.md#a-code-heading) [dup](other.md#twice-1) [self](#page) [web](https://example.org/x)\n"
        "[gone](missing.md) [bad](other.md#nope) `[code](skipped.md)`\n\n```text\n[fenced](skipped.md)\n```\n"
    )
    assert _broken_links(page) == [
        "page.md:4: missing.md (missing file)",
        "page.md:4: other.md#nope (missing anchor)",
    ]
