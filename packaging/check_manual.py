# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Check the manual sources without building the PDF.

Usage, from the project root:

    python packaging/check_manual.py [--source docs/manual] [--strict]

It reads every chapter in docs/manual, resolves the cross-references and images, and prints:

* the outline (chapters and sections),
* problems: unresolved links and missing images,
* open points: the <!-- TODO: ... --> markers,
* the screenshot list: the <!-- SCREENSHOT: ... --> markers.

--strict makes the exit code non-zero while open points or screenshots remain.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_manual as bm  # noqa: E402
from markdown_it import MarkdownIt  # noqa: E402
from markdown_it.tree import SyntaxTreeNode  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the SpectraMap manual sources (no PDF is built).")
    parser.add_argument("--source", type=Path, default=bm.ROOT / "docs" / "manual")
    parser.add_argument("--strict", action="store_true", help="fail while TODO or SCREENSHOT markers remain")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    source = args.source.resolve()
    chapters = sorted(source.glob("[0-9][0-9]_*.md"))
    if not chapters:
        sys.exit("No chapters (01_*.md, 02_*.md, ...) found in %s" % source)

    bm.register_fonts()
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    trees = [(p, SyntaxTreeNode(md.parse(p.read_text(encoding="utf-8")))) for p in chapters]
    scan = bm.scan_headings(trees)
    heads = scan[0]
    ctx = bm.Context(bm.make_styles(), scan, bm.Collected(), bm.Collected())
    shots = []
    words = 0
    for path, tree in trees:
        ctx.file = path.name
        bm.blocks(tree.children, path.parent, ctx)
        text = path.read_text(encoding="utf-8")
        words += len(re.sub(r"<!--.*?-->", "", text, flags=re.S).split())
        for shot in re.findall(r"<!--\s*SCREENSHOT:(.*?)-->", text, re.S):
            shots.append("%s: %s" % (path.name, " ".join(shot.split())))

    print("OUTLINE")
    for head in heads:
        if head["level"] <= 2:
            print("  %s%s  %s" % ("" if head["level"] == 1 else "    ", head["number"], head["text"]))
    print()
    print("Chapters: %d, numbered sections: %d, about %d words" % (len(chapters), sum(1 for h in heads if h["number"]), words))
    print("Cross-references resolved: %d" % ctx.references)

    print("\nPROBLEMS (%d)" % len(ctx.warnings))
    for w in ctx.warnings:
        print("  " + w)
    print("\nOPEN POINTS (%d)" % len(ctx.todos))
    for todo in ctx.todos:
        print("  " + todo)
    print("\nSCREENSHOTS STILL TO TAKE (%d)" % len(shots))
    for shot in shots:
        print("  " + shot)

    if ctx.warnings or (args.strict and (ctx.todos or shots)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())