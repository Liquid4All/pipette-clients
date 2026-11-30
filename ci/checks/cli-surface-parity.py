#!/usr/bin/env python3
"""Keep the pipette CLI's arguments the same on every target.

The `aarch64-linux-android` build pushed to phones is the same source as the
desktop builds, so its commands and flags match theirs by construction. The one
way to break that is `cfg`: a subcommand, variant, or flag compiled only on some
targets makes `pipette ... --help` differ between a laptop and a phone, and a
plan, runbook, or script written on one stops working on the other.

So a clap-derived type (`Parser`, `Subcommand`, `Args`, `ValueEnum`) carries no
`#[cfg]`, `#[cfg_attr]`, or `cfg!` on itself, its variants, or its fields, and
neither does `runtime_uri::Scheme`, the grammar every `--runtime` URI parses
against. What differs per target is the answer, not the question: the runtime
gate (`runtime_support` in `crates/pipette-cli/src/run.rs`) refuses at run time
what a target cannot run.

A `cfg(test)` inside such a type is refused too: a test-only flag would still be
a flag `--help` shows in test builds and nowhere else.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

CLI_SRC = "crates/pipette-cli/src/"
SCHEME_FILES = {
    "crates/pipette-cli/src/runtime_uri.rs",
    "crates/pipette-cli/src/model_uri.rs",
}
CLAP_DERIVES = {"Parser", "Subcommand", "Args", "ValueEnum"}

# Bare or inside `cfg_attr`: a type that derives `Args` on some targets only is
# the very thing this check exists to refuse.
DERIVE = re.compile(r"\bderive\s*\(([^)]*)\)")
CFG = re.compile(r"#\[\s*cfg(?:_attr)?\s*\(|\bcfg!\s*\(")
ITEM = re.compile(r"\b(?:struct|enum)\s+(\w+)")
# `r"..."`, `r#"..."#`, `br"..."`, `cr"..."`; `r#ident` has no quote and stays code.
RAW_STRING = re.compile(r'(?:b|c)?r(#*)"')
# A char or byte literal. A lifetime (`'a`) has no closing quote after one char.
CHAR = re.compile(r"b?'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.))'")


def tracked_sources() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--", f"{CLI_SRC}*.rs", f"{CLI_SRC}**/*.rs"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return sorted(set(out.split()))


def code_only(source: str) -> str:
    """`source` with comments and literal bodies blanked; offsets and newlines are kept.

    Prose about `#[cfg]` is not a `cfg`, and a `}` in a help string must not
    end a type's span early. The lexer is `plan-types-layering.py`'s.
    """
    out = list(source)
    size = len(source)

    def blank(start: int, end: int) -> None:
        for index in range(start, min(end, size)):
            if out[index] != "\n":
                out[index] = " "

    index = 0
    while index < size:
        # A literal's `b`/`r` prefix cannot follow an identifier character.
        prefix_ok = index == 0 or not (
            source[index - 1].isalnum() or source[index - 1] == "_"
        )
        raw = (
            RAW_STRING.match(source, index)
            if prefix_ok and source[index] in "bcr"
            else None
        )
        char = (
            CHAR.match(source, index) if prefix_ok and source[index] in "b'" else None
        )
        if source.startswith("//", index):
            end = source.find("\n", index)
            end = size if end < 0 else end
        elif source.startswith("/*", index):
            depth, end = 1, index + 2
            while end < size and depth:
                if source.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif source.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
        elif raw is not None:
            close = source.find('"' + raw.group(1), raw.end())
            end = size if close < 0 else close + 1 + len(raw.group(1))
        elif source[index] == '"':
            end = index + 1
            while end < size and source[end] != '"':
                end += 2 if source[end] == "\\" else 1
            end += 1
        elif char is not None:
            end = char.end()
        else:
            index += 1
            continue
        blank(index, end)
        index = end
    return "".join(out)


def enclosing_attribute(code: str, pos: int) -> int | None:
    """Where the `#[...]` holding `pos` opens, or `None` when `pos` is in none."""
    depth = 0
    for index in range(pos - 1, -1, -1):
        if code[index] == "]":
            depth += 1
        elif code[index] == "[":
            if depth == 0:
                return index - 1 if index > 0 and code[index - 1] == "#" else None
            depth -= 1
    return None


def item_span(code: str, anchor: int) -> tuple[int, int, str] | None:
    """The item `anchor` belongs to, from its first attribute through its end.

    `anchor` sits inside one of the item's attributes (a `derive`, perhaps
    wrapped in a `cfg_attr` rustfmt split over lines) or on its `struct` or
    `enum` keyword. Walks back one bracketed `#[...]` at a time, so an
    attribute spread over lines does not end the walk; doc comments are
    already blank in `code`.
    """
    opened = enclosing_attribute(code, anchor)
    start = code.rfind("\n", 0, anchor if opened is None else opened) + 1
    while True:
        end = len(code[:start].rstrip())
        if end == 0 or code[end - 1] != "]":
            break
        depth, pos = 0, end - 1
        while pos >= 0:
            depth += {"]": 1, "[": -1}.get(code[pos], 0)
            if depth == 0:
                break
            pos -= 1
        if pos <= 0 or code[pos - 1] != "#":
            break
        start = pos - 1
    found = ITEM.search(code, anchor)
    if not found:
        return None
    name = found.group(1)
    # A unit or tuple struct ends at its top-level `;`;
    # a braced item ends at its matching `}`.
    paren_depth = 0
    bracket_depth = 0
    brace = -1
    semi = -1
    for pos in range(found.end(), len(code)):
        ch = code[pos]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif paren_depth == 0 and bracket_depth == 0:
            if ch == "{":
                brace = pos
                break
            if ch == ";":
                semi = pos
                break
    if semi != -1:
        return start, semi + 1, name
    if brace == -1:
        return None
    depth = 0
    for pos in range(brace, len(code)):
        if code[pos] == "{":
            depth += 1
        elif code[pos] == "}":
            depth -= 1
            if depth == 0:
                return start, pos + 1, name
    return None


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def problems_in(path: str, source: str) -> tuple[int, list[str]]:
    """How many clap types `source` declares, and every `cfg` inside a guarded type."""
    code = code_only(source)
    spans: list[tuple[int, int, str]] = []
    for derive in DERIVE.finditer(code):
        names = {
            "".join(word.split()).split("::")[-1] for word in derive.group(1).split(",")
        }
        if names & CLAP_DERIVES:
            span = item_span(code, derive.start())
            if span:
                spans.append(span)
    clap_types = len(spans)
    found = []
    if path in SCHEME_FILES:
        scheme = re.search(r"\benum\s+Scheme\b", code)
        span = item_span(code, scheme.start()) if scheme else None
        if span:
            spans.append(span)
        else:
            found.append(f"{path}:1: missing `enum Scheme`")
    for start, end, name in spans:
        for cfg in CFG.finditer(code, start, end):
            found.append(f"{path}:{line_of(code, cfg.start())}: `cfg` in `{name}`")
    return clap_types, sorted(set(found))


def self_test() -> None:
    """Fixtures for the scanner. Raises AssertionError on failure."""
    cases = {
        "a cfg on a field": (
            "#[derive(Args)]\nstruct A { #[cfg(unix)] x: u32 }\n",
            1,
            ["A"],
        ),
        "a cfg on a variant": (
            "#[derive(Subcommand)]\nenum A { #[cfg(unix)] X }\n",
            1,
            ["A"],
        ),
        "a cfg on the item": (
            "#[cfg(unix)]\n/// Doc.\n#[derive(Args)]\nstruct A { x: u32 }\n",
            1,
            ["A"],
        ),
        "a cfg above a split attribute": (
            (
                "#[cfg(unix)]\n"
                "#[command(\n"
                '    about = "x",\n'
                ")]\n"
                "#[derive(Args)]\n"
                "struct A { x: u32 }\n"
            ),
            1,
            ["A"],
        ),
        "a derive split over lines": (
            "#[derive(\n    Debug,\n    clap::Args,\n)]\nstruct A(#[cfg(unix)] u32);\n",
            1,
            ["A"],
        ),
        "a derive behind cfg_attr": (
            "#[cfg_attr(unix, derive(Args))]\nstruct A { x: u32 }\n",
            1,
            ["A"],
        ),
        "a cfg_attr derive rustfmt split": (
            (
                "#[cfg_attr(\n"
                '    feature = "x",\n'
                "    derive(Args)\n"
                ")]\n"
                "struct A { x: u32 }\n"
            ),
            1,
            ["A"],
        ),
        "a brace in a string": (
            (
                "#[derive(Args)]\n"
                'struct A { #[arg(help = "}")] y: u32, #[cfg(unix)] x: u32 }\n'
            ),
            1,
            ["A"],
        ),
        "a brace in a char": (
            (
                "#[derive(Args)]\n"
                "struct A { #[arg(value_delimiter = '}')] y: u32, "
                "#[cfg(unix)] x: u32 }\n"
            ),
            1,
            ["A"],
        ),
        "cfg in prose": (
            (
                "#[derive(Args)]\n"
                "struct A {\n"
                "    /// No #[cfg] here.\n"
                '    #[arg(help = "nor #[cfg( here")]\n'
                "    /* nor cfg!( here */ x: u32,\n"
                "}\n"
            ),
            1,
            [],
        ),
        "a cfg outside the type": (
            (
                "#[derive(Args)]\n"
                "struct A { x: u32 }\n"
                "impl A {\n"
                "    #[cfg(unix)]\n"
                "    fn f() {}\n"
                "}\n"
            ),
            1,
            [],
        ),
        "a type clap does not derive": (
            "#[derive(Debug)]\nstruct A { #[cfg(unix)] x: u32 }\n",
            0,
            [],
        ),
    }
    for label, (source, types, flagged) in cases.items():
        count, found = problems_in("p.rs", source)
        names = [problem.rsplit("`", 2)[-2] for problem in found]
        if (count, names) != (types, flagged):
            raise AssertionError(
                f"cli-surface-parity self-test, {label}: "
                f"got {count} types and {names}, expected {types} and {flagged}"
            )
    scheme_path = sorted(SCHEME_FILES)[0]
    scheme_cases = {
        "a clean Scheme enum": ("pub enum Scheme { Hf, Url }\n", []),
        "a cfg on a Scheme variant": (
            "pub enum Scheme { Hf, #[cfg(unix)] Mlx }\n",
            ["Scheme"],
        ),
        "a cfg on Scheme itself": (
            "#[cfg(unix)]\npub enum Scheme { Hf }\n",
            ["Scheme"],
        ),
        "a missing Scheme enum": ("pub struct Other { x: u32 }\n", ["enum Scheme"]),
    }
    for label, (source, flagged) in scheme_cases.items():
        _, found = problems_in(scheme_path, source)
        names = [problem.rsplit("`", 2)[-2] for problem in found]
        if names != flagged:
            raise AssertionError(
                f"cli-surface-parity self-test, {label}: "
                f"got {names}, expected {flagged}"
            )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv not in ([], ["--self-test"]):
        print(f"usage: {sys.argv[0]} [--self-test]", file=sys.stderr)
        return 2
    try:
        self_test()
    except AssertionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if argv == ["--self-test"]:
        print("cli-surface-parity self-test OK")
        return 0

    sources = tracked_sources()
    missing = sorted(SCHEME_FILES - set(sources))
    if missing:
        print(
            f"cli-surface-parity: missing scheme file(s) {missing}; "
            "update SCHEME_FILES",
            file=sys.stderr,
        )
        return 1
    checked = [
        problems_in(path, Path(path).read_text(encoding="utf-8")) for path in sources
    ]
    types = sum(count for count, _ in checked)
    found = [problem for _, problems in checked for problem in problems]
    if types == 0:
        print(
            "cli-surface-parity: found no clap types; the derive pattern is stale",
            file=sys.stderr,
        )
        return 1
    if found:
        print(
            "cli-surface-parity: the pipette CLI's arguments must be the same on every "
            "target, so a clap type (and `runtime_uri::Scheme`) carries no `cfg`. "
            "Keep the subcommand or flag on every target and refuse at run time "
            "instead, the way `runtime_support` in crates/pipette-cli/src/run.rs "
            "refuses a runtime a target cannot run.",
            file=sys.stderr,
        )
        for problem in found:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(
        f"cli-surface-parity OK ({types} clap types and `Scheme` "
        f"in {len(sources)} files, no `cfg`)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
