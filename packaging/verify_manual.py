# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Check the manual against the program itself.

Usage, from the project root:

    python packaging/verify_manual.py [--no-run] [--all]

Four checks. None of them builds a PDF and none changes a file of the project.

1. LABELS. Every caption in bold and every quoted message of the manual chapters on the
   windows must exist as a text in the source code of the program (src/spectramap).
2. FACTS. Names that the installation chapter mentions (archives, library names, the
   Python version) must exist in the release workflow, the packaging files or pyproject.
3. USAGE. The command-line examples of the tutorials are run in a temporary folder and
   the report that they print must contain every line that the manual shows.
4. VERSION. spectramap-cli --version must print what the manual says.

--no-run skips checks 3 and 4. --all also checks bold words at the start of a bullet.
The exit code is 1 when something differs.
"""

import argparse
import ast
import difflib
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "spectramap"
MANUAL = ROOT / "docs" / "manual"

FACTS = [
    ("SpectraMap-windows-x64.zip", "the Windows archive"),
    ("SpectraMap-linux-x64.tar.gz", "the Linux archive"),
    ("SpectraMap-examples.zip", "the archive of the example data"),
    (".sha256", "the checksum files"),
    ("libxcb-cursor0", "the Linux library"),
    ("ubuntu-24.04", "the Linux build system"),
    ("spectramap-cli", "the name of the command-line tool"),
    ("SpectraMap.exe", "the name of the Windows program"),
]

SKIP_CHAPTERS = ("01_", "02_")
BACKTICK = chr(96)
FENCE = BACKTICK * 3
WATCHED = ("Message", "Warning")


def normal(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\u2026", "...").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2019", "'").replace("\u00a0", " ").replace("&", "")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[^\w(\[\"'<{]+\s*", "", text)
    return text.rstrip(":").strip()


def template(text):
    """Replace every number and every format field by {} so that messages can be compared."""
    text = normal(text)
    text = re.sub(r"\{[^}]*\}", "{}", text)
    text = re.sub(r"%[-+# 0-9.]*[sdfgrx]", "{}", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "{}", text)
    text = re.sub(r"\b[NM]\b", "{}", text)
    text = text.replace("{}%", "{}")
    return text


def variants(text):
    base = template(text)
    found = [base]
    found.append(re.sub(r":\s*\.\.\.$", ": {}", base))
    found.append(re.sub(r"(: )[A-Za-z][\w -]*?(\.?)$", r"\1{}\2", base))
    return found


def source_strings():
    strings = set()
    for path in sorted(SOURCE.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = normal(node.value)
                if value:
                    strings.add(value)
            elif isinstance(node, ast.JoinedStr):
                pieces = []
                for part in node.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        pieces.append(part.value)
                    else:
                        pieces.append("{}")
                value = normal("".join(pieces))
                if value:
                    strings.add(value)
    return strings


def claims(path, include_leads):
    """Return (line number, kind, text) for every caption or message of a chapter."""
    found = []
    in_code = False
    table_header = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith(FENCE):
            in_code = not in_code
            continue
        if in_code or line.lstrip().startswith("<!--"):
            continue
        lead = re.match(r"^\s*[-*] \*\*([^*]+)\*\*", line)
        for match in re.finditer(r"\*\*([^*]+)\*\*", line):
            text = normal(match.group(1))
            if len(text) < 3 or text in ("Note.", "Tip.", "Warning.", "Note", "Tip", "Warning"):
                continue
            if text.endswith(".") and not text.endswith("..."):
                continue
            if lead and match.group(1) == lead.group(1) and not include_leads:
                continue
            found.append((number, "caption", text))
        for match in re.finditer(r'"([^"]{8,})"', line):
            found.append((number, "message", normal(match.group(1))))
        if not line.startswith("|"):
            table_header = None
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        first = cells[0] if cells else ""
        if table_header is None:
            table_header = first
            continue
        if table_header not in WATCHED or set(first) <= set("-: "):
            continue
        text = normal(first.replace("**", "").replace(BACKTICK, ""))
        if len(text) >= 8:
            found.append((number, "message", text))
    return found


def check_labels(include_leads):
    strings = source_strings()
    lowered = {s.casefold() for s in strings}
    long_strings = [s for s in strings if len(s) > 20]
    templates = {template(s) for s in strings}
    long_templates = [t for t in templates if len(t) > 20]
    problems = 0
    total = 0
    for path in sorted(MANUAL.glob("[0-9][0-9]_*.md")):
        if path.name.startswith(SKIP_CHAPTERS):
            continue
        for number, kind, text in claims(path, include_leads):
            total += 1
            if text in strings:
                continue
            if any(item in templates for item in variants(text)):
                continue
            if kind == "message" and any(text in s for s in long_strings):
                continue
            if kind == "message" and any(item in t for item in variants(text) for t in long_templates):
                continue
            problems += 1
            reason = "differs only in case" if text.casefold() in lowered else "not found"
            near = difflib.get_close_matches(text, list(strings), n=2, cutoff=0.7)
            print("  %s:%d  %s  %r  (%s)" % (path.name, number, kind, text, reason))
            for item in near:
                print("        close: %r" % item)
    print("  %d captions and messages checked, %d without a match" % (total, problems))
    return problems


def repository_text():
    chunks = []
    own = {"verify_manual.py", "check_manual.py", "build_manual.py"}
    places = [ROOT / ".github", ROOT / "packaging", ROOT / "tools", ROOT / "pyproject.toml"]
    for place in places:
        paths = [place] if place.is_file() else sorted(place.rglob("*")) if place.is_dir() else []
        for path in paths:
            if not path.is_file() or path.name in own or "__pycache__" in path.parts:
                continue
            try:
                chunks.append((path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")))
            except UnicodeDecodeError:
                continue
    return chunks


def check_facts():
    chunks = repository_text()
    problems = 0
    for term, what in FACTS:
        where = [name for name, text in chunks if term in text]
        if where:
            print("  found    %-30s %s  (%s)" % (term, what, where[0]))
        else:
            problems += 1
            print("  MISSING  %-30s %s" % (term, what))
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*"([^"]+)"', pyproject)
    shown = match.group(1) if match else "not found"
    print("  requires-python in pyproject.toml: %s (the manual says 3.11 or later)" % shown)
    if not match or "3.11" not in shown:
        problems += 1
    return problems


def cli_path():
    import os

    if os.environ.get("SPECTRAMAP_CLI"):
        return os.environ["SPECTRAMAP_CLI"]
    folder = Path(sys.executable).parent
    for name in ("spectramap-cli.exe", "spectramap-cli"):
        if (folder / name).is_file():
            return str(folder / name)
    sys.exit("spectramap-cli was not found next to %s" % sys.executable)


def code_blocks(path):
    blocks = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        if lines[index].startswith(FENCE):
            language = lines[index][3:].strip()
            start = index + 1
            index = start
            while index < len(lines) and not lines[index].startswith(FENCE):
                index += 1
            blocks.append((language, "\n".join(lines[start:index]), start))
        index += 1
    return blocks


HEADERS = {}


def csv_header(path):
    try:
        for row in path.read_text(encoding="utf-8").splitlines():
            if row.startswith("#") or row.count(",") < 2:
                continue
            return [cell.strip() for cell in row.split(",")]
    except (OSError, UnicodeDecodeError):
        pass
    return []


def check_usage():
    cli = cli_path()
    problems = 0
    for path in sorted(MANUAL.glob("[0-9][0-9]_*.md")):
        blocks = code_blocks(path)
        for position, (language, text, line) in enumerate(blocks):
            if language != "powershell" or "spectramap-cli" not in text:
                continue
            following = blocks[position + 1] if position + 1 < len(blocks) else None
            if not following or following[0] != "text":
                continue
            arguments = shlex.split(text.replace("spectramap-cli", "", 1))
            with tempfile.TemporaryDirectory() as folder:
                if "--output-dir" in arguments:
                    arguments[arguments.index("--output-dir") + 1] = folder
                result = subprocess.run([cli] + arguments, capture_output=True, text=True,
                                        encoding="utf-8", cwd=ROOT, timeout=600)
                for item in Path(folder).glob("*.csv"):
                    HEADERS[item.name] = csv_header(item)
            actual = [row.rstrip() for row in result.stdout.splitlines()]
            expected = [row.rstrip() for row in following[1].splitlines() if row.strip()]
            missing = [row for row in expected if row not in actual]
            label = "%s:%d" % (path.name, line)
            if result.returncode != 0:
                problems += 1
                print("  FAILED   %s  exit code %d" % (label, result.returncode))
                print("           " + (result.stderr.strip().splitlines() or [""])[-1])
            elif missing:
                problems += 1
                print("  DIFFERS  %s  %d of %d lines of the report" % (label, len(missing), len(expected)))
                for row in missing:
                    print("      manual: " + row)
                    close = difflib.get_close_matches(row, actual, n=1, cutoff=0.5)
                    print("      actual: " + (close[0] if close else "(nothing similar)"))
            else:
                print("  matches  %s  all %d lines of the report" % (label, len(expected)))
    return problems


def marked_names(path, kind):
    # A line "<!-- KIND value -->" is followed by a table; the first column holds the names.
    lines = path.read_text(encoding="utf-8").splitlines()
    found = []
    for index, line in enumerate(lines):
        match = re.match(r"^<!-- %s (\S+) -->$" % kind, line.strip())
        if not match:
            continue
        cursor = index + 1
        while cursor < len(lines) and not lines[cursor].startswith("|"):
            cursor += 1
        rows = []
        while cursor < len(lines) and lines[cursor].startswith("|"):
            rows.append(lines[cursor])
            cursor += 1
        names = []
        for row in rows[2:]:
            first = row.strip().strip("|").split("|")[0].strip()
            names.append(first.replace(BACKTICK, "").strip())
        found.append((match.group(1), index + 1, names))
    return found


def check_tables():
    cli = cli_path()
    problems = 0
    for path in sorted(MANUAL.glob("[0-9][0-9]_*.md")):
        for command, line, names in marked_names(path, "OPTIONS"):
            run = subprocess.run([cli, command, "--help"], capture_output=True, text=True, encoding="utf-8")
            helptext = run.stdout + run.stderr
            missing = []
            for name in names:
                options = re.findall(r"--[a-z][a-z0-9-]*", name)
                if options and not all(option in helptext for option in options):
                    missing.append(name)
            label = "%s:%d  options of %s" % (path.name, line, command)
            if missing:
                problems += 1
                print("  DIFFERS  %s: not in --help: %s" % (label, ", ".join(missing)))
            else:
                print("  matches  %s  all %d options exist" % (label, len(names)))
        for suffix, line, names in marked_names(path, "COLUMNS"):
            headers = [value for key, value in HEADERS.items() if key.endswith(suffix) and value]
            label = "%s:%d  columns of *%s" % (path.name, line, suffix)
            if not headers:
                print("  skipped  %s: the examples wrote no such file" % label)
                continue
            actual = headers[0]
            manual_only = [name for name in names if name not in actual]
            actual_only = [name for name in actual if name not in names]
            if manual_only or actual_only:
                problems += 1
                print("  DIFFERS  %s" % label)
                if manual_only:
                    print("      only in the manual: " + ", ".join(manual_only))
                if actual_only:
                    print("      only in the file:   " + ", ".join(actual_only))
            else:
                print("  matches  %s  all %d columns" % (label, len(names)))
        for relative, line, names in marked_names(path, "HEADER"):
            target = ROOT / relative
            label = "%s:%d  names in %s" % (path.name, line, relative)
            if not target.is_file():
                print("  skipped  %s: the file does not exist" % label)
                continue
            data = target.read_bytes().decode("utf-8", errors="replace")
            keys = re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", data, re.M)
            manual_only = [name for name in names if name not in keys]
            file_only = [key for key in keys if key not in names]
            if manual_only or file_only:
                problems += 1
                print("  DIFFERS  %s" % label)
                if manual_only:
                    print("      only in the manual: " + ", ".join(manual_only))
                if file_only:
                    print("      only in the file:   " + ", ".join(file_only))
            else:
                print("  matches  %s  all %d names" % (label, len(names)))
    return problems


def check_version():
    cli = cli_path()
    result = subprocess.run([cli, "--version"], capture_output=True, text=True, encoding="utf-8")
    printed = (result.stdout + result.stderr).strip()
    ok = printed == "SpectraMap 1.0.0"
    print("  %s  spectramap-cli --version prints %r (the manual says 'SpectraMap 1.0.0')"
          % ("matches " if ok else "DIFFERS ", printed))
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the manual against the program.")
    parser.add_argument("--no-run", action="store_true", help="skip the checks that run the program")
    parser.add_argument("--all", action="store_true", help="also check bold words at the start of a bullet")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    problems = 0
    print("1. LABELS AND MESSAGES against the source code")
    problems += check_labels(args.all)
    print("\n2. FACTS about the installation")
    problems += check_facts()
    if not args.no_run:
        print("\n3. USAGE: the command-line examples of the manual are run")
        problems += check_usage()
        print("\n4. VERSION")
        problems += check_version()
        print("\n5. OPTIONS AND COLUMNS named in the manual")
        problems += check_tables()
    print("\n%d difference(s)" % problems)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())