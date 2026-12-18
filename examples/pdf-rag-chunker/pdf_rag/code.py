"""Code-block helpers.

The SSL 2 user guide contains no source-code blocks (it is a hardware manual),
so extraction detects zero code blocks.  The helpers below keep the code-fence
invariant explicit and are reused by validation/reporting.  They also implement
the fallback splitting order required for oversized fenced code: by top-level
function/class, blank lines, then lines, wrapping each part in fences.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

FENCE_LINE_RE = re.compile(r"^\s*```")


def count_fence_markers(text: str) -> int:
    return sum(1 for line in text.splitlines() if FENCE_LINE_RE.match(line))


def fences_balanced(text: str) -> bool:
    """True when ``` fences are paired and closed at end of content."""
    state = False
    for line in text.splitlines():
        if FENCE_LINE_RE.match(line):
            state = not state
    return not state


def detect_languages(text: str) -> list[str]:
    langs = set()
    in_fence = False
    for line in text.splitlines():
        m = re.match(r"^\s*```([A-Za-z0-9_+\-]+)?\s*$", line)
        if m:
            if not in_fence and m.group(1):
                langs.add(m.group(1).lower())
            in_fence = not in_fence
    return sorted(langs)


def split_code_block(code: str, language: Optional[str], max_tokens: int,
                     counter) -> list[str]:
    """Split an oversized code block, wrapping each part with fences.

    Order: top-level def/class boundaries -> blank lines -> single lines ->
    token hard split.  This doc has no code blocks, so this is a safety-net API.
    """
    lang = language or ""

    def wrap(body: str) -> str:
        return f"```{lang}\n{body.rstrip()}\n```"

    if counter.count(wrap(code)) <= max_tokens:
        return [wrap(code)]
    overhead = counter.count(wrap(""))
    budget = max(16, max_tokens - overhead)
    lines = code.splitlines()
    # candidate blocks: top-level definitions / classes
    defs: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if re.match(r"^(def |class |async def )", line) and cur:
            defs.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        defs.append(cur)
    # if only one top-level block, fall back to blank-line groups
    groups = defs if len(defs) > 1 else [g.splitlines() for g in "\n".join(lines).split("\n\n") if g.strip()]
    units: list[str] = []
    for g in groups:
        body = "\n".join(g).strip("\n")
        if counter.count(body) <= budget:
            units.append(body)
        else:
            for ln in g:
                if counter.count(ln) <= budget:
                    units.append(ln)
                else:
                    units.extend(counter.hard_split(ln, budget))
    parts: list[str] = []
    cur_lines: list[str] = []
    for u in units:
        trial = "\n".join(cur_lines + [u])
        if cur_lines and counter.count(trial) > budget:
            parts.append(wrap("\n".join(cur_lines)))
            cur_lines = [u]
        else:
            cur_lines.append(u)
    if cur_lines:
        parts.append(wrap("\n".join(cur_lines)))
    return parts
