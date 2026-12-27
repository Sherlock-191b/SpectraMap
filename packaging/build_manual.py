# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Build the user manual (PDF) from the Markdown chapters in docs/manual.

Usage, from the project root:

    pip install -r packaging/requirements-manual.txt
    python packaging/build_manual.py [--source docs/manual] [--output PATH] [--date TEXT] [--strict]

The chapters are the files named 01_*.md, 02_*.md and so on.

Pictures wider than 3600 pixels are scaled down for the PDF, and the streams of the PDF are not ASCII85 encoded.
Together they keep the file at about 14 MB. The picture files are not changed.

Conventions that the tool understands:

* A first-level heading starts a chapter on a new page. Headings of levels 1 to 3 are numbered
  automatically and listed in the contents; level 4 is a plain run-in heading.
* A link such as [Colour bar](#colour-bar) or [text](05_windows.md#colour-bar) to a heading becomes a
  clickable cross-reference that also prints the section and page number ("section 4.2, page 31").
  The anchor is the heading text in lower case with hyphens (the GitHub rule).
* An image alone on a line, followed by a line in italics, becomes a figure with a caption.
* A block quote that starts with **Note.**, **Tip.** or **Warning.** becomes a coloured box.
* In a table whose first header cell is Control, Option, Setting, Menu entry, Button, Field, Column, Key,
  Term, Command, Status or Label, every first-column cell that consists only of bold text is added to
  the index at the back, with its page numbers.
* <!-- index: term one; term two --> adds index entries at that place.
* <!-- TODO: text --> marks something still to be checked. The tool lists all of them; --strict fails.

Matplotlib, which SpectraMap needs anyway, supplies the DejaVu fonts.
"""

import argparse
import io
import os
import re
import sys
import textwrap
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import Image as PILImage
# ASCII85 would make every stream of the PDF a quarter bigger. The setting must be in place before reportlab is imported.
os.environ.setdefault("RL_useA85", "0")
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, HRFlowable, Image, KeepTogether, ListFlowable, ListItem,
    NextPageTemplate, PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

try:
    from reportlab.platypus.flowables import BalancedColumns
except ImportError:  # pragma: no cover
    BalancedColumns = None

ROOT = Path(__file__).resolve().parents[1]
MARGIN_X = 2.2 * cm
PAGE_W, PAGE_H = A4
TEXT_W = PAGE_W - 2 * MARGIN_X
ACCENT = colors.HexColor("#1a56c4")
GRID = colors.HexColor("#c9cfd9")
CODE_WIDTH = 98
BOXES = {
    "note": ("#eef3fb", "#1a56c4"),
    "tip": ("#edf7ee", "#2e8b3d"),
    "warning": ("#fff6e0", "#d99a00"),
}


def register_fonts():
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    faces = {
        "Sans": "DejaVuSans.ttf",
        "Sans-Bold": "DejaVuSans-Bold.ttf",
        "Sans-Italic": "DejaVuSans-Oblique.ttf",
        "Sans-BoldItalic": "DejaVuSans-BoldOblique.ttf",
        "Mono": "DejaVuSansMono.ttf",
        "Mono-Bold": "DejaVuSansMono-Bold.ttf",
    }
    for name, file in faces.items():
        pdfmetrics.registerFont(TTFont(name, str(folder / file)))
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-BoldItalic")
    pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")


def make_styles():
    base = dict(fontName="Sans", textColor=colors.HexColor("#1b1f27"))
    s = {}
    s["body"] = ParagraphStyle("body", fontSize=9.5, leading=14, spaceAfter=7, **base)
    s["tight"] = ParagraphStyle("tight", parent=s["body"], spaceAfter=2)
    s["h1"] = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=22, leading=27, spaceAfter=14, textColor=colors.HexColor("#181b20"))
    s["h2"] = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=14.5, leading=19, spaceBefore=16, spaceAfter=7, textColor=colors.HexColor("#181b20"), keepWithNext=1)
    s["h3"] = ParagraphStyle("h3", fontName="Sans-Bold", fontSize=11.5, leading=15, spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#2a3140"), keepWithNext=1)
    s["h4"] = ParagraphStyle("h4", fontName="Sans-Bold", fontSize=10, leading=14, spaceBefore=9, spaceAfter=4, keepWithNext=1)
    s["caption"] = ParagraphStyle("caption", fontName="Sans-Italic", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#5a6372"), spaceBefore=3, spaceAfter=12)
    s["code"] = ParagraphStyle("code", fontName="Mono", fontSize=7.8, leading=10.4, backColor=colors.HexColor("#f1f3f6"), borderColor=colors.HexColor("#d5dae2"), borderWidth=0.5, borderPadding=5, leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=12, textColor=colors.HexColor("#1b1f27"))
    s["cell"] = ParagraphStyle("cell", fontName="Sans", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1b1f27"))
    s["head"] = ParagraphStyle("head", parent=s["cell"], fontName="Sans-Bold")
    s["toc_title"] = ParagraphStyle("toc_title", parent=s["h1"], spaceAfter=18)
    s["title"] = ParagraphStyle("title", fontName="Sans-Bold", fontSize=36, leading=42, alignment=TA_CENTER, textColor=colors.HexColor("#181b20"))
    s["subtitle"] = ParagraphStyle("subtitle", fontName="Sans", fontSize=18, leading=24, alignment=TA_CENTER, textColor=colors.HexColor("#5a6372"))
    s["centre"] = ParagraphStyle("centre", parent=s["body"], alignment=TA_CENTER)
    s["small"] = ParagraphStyle("small", parent=s["centre"], fontSize=8.5, leading=12, textColor=colors.HexColor("#5a6372"))
    s["index_entry"] = ParagraphStyle("index_entry", fontName="Sans", fontSize=8.3, leading=11, leftIndent=8, firstLineIndent=-8, textColor=colors.HexColor("#1b1f27"))
    s["index_letter"] = ParagraphStyle("index_letter", fontName="Sans-Bold", fontSize=10, leading=14, spaceBefore=7, spaceAfter=2, textColor=ACCENT, keepWithNext=1)
    return s


# ------------------------------------------------------------------ what one build pass learns

class Collected:
    """Facts that a pass of the build learns and the next pass uses (page numbers, index)."""

    def __init__(self):
        self.pages = {}
        self.chapter_of_page = {}
        self.index = {}

    def reset(self):
        self.pages.clear()
        self.chapter_of_page.clear()
        self.index.clear()

    def state(self):
        return (dict(self.pages), dict(self.chapter_of_page), {k: set(v) for k, v in self.index.items()})


class IndexMark(Flowable):
    """Zero-size flowable that records the page it is drawn on for one or more index terms."""

    def __init__(self, terms, collected):
        super().__init__()
        self.terms = terms
        self.collected = collected

    def wrap(self, available_width, available_height):
        return 0, 0

    def draw(self):
        page = self.canv.getPageNumber()
        for term in self.terms:
            self.collected.index.setdefault(term, set()).add(page)


# ------------------------------------------------------------------ text helpers

def slugify(text):
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text)


def plain(nodes):
    parts = []
    for n in nodes:
        if n.type in ("text", "code_inline"):
            parts.append(n.content)
        elif n.children:
            parts.append(plain(n.children))
        elif n.type == "softbreak":
            parts.append(" ")
    return "".join(parts)


def inline_children(par):
    return par.children[0].children if par.children else []


def meaningful(nodes):
    return [k for k in nodes if not (k.type == "text" and not k.content.strip()) and k.type != "softbreak"]


def sole_image(par):
    kids = meaningful(inline_children(par))
    return kids[0] if len(kids) == 1 and kids[0].type == "image" else None


def sole_emphasis(par):
    kids = meaningful(inline_children(par))
    return kids[0] if len(kids) == 1 and kids[0].type == "em" else None


def scan_headings(trees):
    heads, by_slug, by_file, seen = [], {}, {}, {}
    counters = [0, 0, 0]
    for path, tree in trees:
        for node in tree.walk():
            if node.type != "heading":
                continue
            level = int(node.tag[1])
            text = plain(inline_children(node)).strip()
            slug = slugify(text)
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            if count:
                slug = "%s-%d" % (slug, count)
            number = None
            if level <= 3:
                counters[level - 1] += 1
                for k in range(level, 3):
                    counters[k] = 0
                number = ".".join(str(c) for c in counters[:level])
            entry = {"level": level, "text": text, "slug": slug, "number": number, "key": "h%d" % (len(heads) + 1), "file": path.name}
            heads.append(entry)
            by_slug[slug] = entry
            by_file.setdefault(path.name, entry)
    return heads, by_slug, by_file


class Context:
    def __init__(self, styles, scan, previous, collected):
        self.styles = styles
        self.heads, self.by_slug, self.by_file = scan
        self.head_iter = iter(self.heads)
        self.previous = previous
        self.collected = collected
        self.warnings = []
        self.todos = []
        self.references = 0
        self.in_table = False
        self.file = ""

    def resolve(self, href):
        match = re.match(r"^(?P<file>[^#]*\.md)?(?:#(?P<slug>.+))?$", href)
        if not match or not (match.group("file") or match.group("slug")):
            return None
        if match.group("slug"):
            return self.by_slug.get(match.group("slug"))
        return self.by_file.get(Path(match.group("file")).name)


# ------------------------------------------------------------------ inline markup

def inline(nodes, ctx):
    out = []
    for n in nodes:
        t = n.type
        if t == "text":
            out.append(escape(n.content))
        elif t == "softbreak":
            out.append(" ")
        elif t == "hardbreak":
            out.append("<br/>")
        elif t == "code_inline":
            out.append('<font face="Mono" size="8.4" backColor="#eceff4">%s</font>' % escape(n.content))
        elif t == "strong":
            out.append("<b>%s</b>" % inline(n.children, ctx))
        elif t == "em":
            out.append("<i>%s</i>" % inline(n.children, ctx))
        elif t == "link":
            href = n.attrs.get("href", "")
            inner = inline(n.children, ctx)
            if re.match(r"(https?|mailto):", href):
                shown = '<a href="%s" color="#1a56c4">%s</a>' % (escape(href, {'"': "&quot;"}), inner)
                bare = href.split("://", 1)[-1].replace("mailto:", "")
                if not href.startswith("mailto:") and bare not in plain(n.children):
                    shown += ' <font size="7.5" color="#5a6372">(%s)</font>' % escape(href)
                out.append(shown)
            else:
                target = ctx.resolve(href)
                if target is None:
                    ctx.warnings.append("%s: unresolved link %s" % (ctx.file, href))
                    out.append(inner)
                else:
                    ctx.ref_count()
                    page = ctx.previous.pages.get(target["key"], "?")
                    if target["number"] is None:
                        suffix = " (page %s)" % page
                    elif ctx.in_table:
                        suffix = " (\u00a7%s)" % target["number"]
                    else:
                        suffix = " (section %s, page %s)" % (target["number"], page)
                    out.append('<a href="#%s" color="#1a56c4">%s</a>%s' % (target["key"], inner, suffix))
        elif t == "image":
            out.append(escape(n.content or ""))
        elif t == "html_inline":
            if re.match(r"<br\s*/?>", n.content):
                out.append("<br/>")
        else:
            out.append(escape(n.content or ""))
    return "".join(out)


Context.ref_count = lambda self: setattr(self, "references", self.references + 1)


# ------------------------------------------------------------------ block elements

PICTURE_MAX_WIDTH = 3600


@lru_cache(maxsize=None)
def reduced_picture(path):
    """PNG data of a picture that is wider than PICTURE_MAX_WIDTH pixels, scaled down; None if it needs no reduction.

    The files of the manual are not changed. The reduction keeps the PDF small without a visible loss.
    """
    with PILImage.open(path) as opened:
        if opened.width <= PICTURE_MAX_WIDTH:
            return None
        image = opened.copy()
    if image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
        image = image.convert("RGB")
    elif image.mode not in ("RGB", "L", "RGBA"):
        image = image.convert("RGB")
    height = round(image.height * PICTURE_MAX_WIDTH / image.width)
    image = image.resize((PICTURE_MAX_WIDTH, height), PILImage.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, compress_level=9)
    return buffer.getvalue()


def figure(img, caption_nodes, base, ctx):
    path = (base / img.attrs["src"]).resolve()
    if not path.is_file():
        ctx.warnings.append("%s: missing image %s" % (ctx.file, img.attrs["src"]))
        return Paragraph("[missing image: %s]" % escape(img.attrs["src"]), ctx.styles["body"])
    data = reduced_picture(str(path))
    width_px, height_px = ImageReader(io.BytesIO(data) if data else str(path)).getSize()
    width, height = width_px * 0.75, height_px * 0.75
    scale = min(1.0, TEXT_W / width, 11.5 * cm / height)
    source = io.BytesIO(data) if data else str(path)
    parts = [Image(source, width=width * scale, height=height * scale, hAlign="CENTER")]
    if caption_nodes is not None:
        parts.append(Paragraph(inline(caption_nodes, ctx), ctx.styles["caption"]))
    else:
        parts.append(Spacer(1, 10))
    return KeepTogether(parts)


def wrap_code(text):
    lines = []
    for line in text.rstrip("\n").split("\n"):
        line = line.replace("\t", "    ")
        if len(line) <= CODE_WIDTH:
            lines.append(line)
            continue
        indent = len(line) - len(line.lstrip(" "))
        pieces = textwrap.wrap(line, width=CODE_WIDTH, subsequent_indent=" " * (indent + 4), break_long_words=True, break_on_hyphens=False, drop_whitespace=False)
        lines.append(pieces[0])
        lines.extend("\u21b3" + p[1:] if p.startswith(" ") else "\u21b3" + p for p in pieces[1:])
    return "\n".join(lines)


INDEXED_HEADERS = {"control", "option", "setting", "menu entry", "button", "field", "column", "key", "term", "command", "status", "label"}


def table(node, ctx):
    rows, header_rows = [], 0
    ctx.in_table = True
    indexed = False
    for part in node.children:
        for tr in part.children:
            is_head = part.type == "thead"
            row = []
            for position, cell in enumerate(tr.children):
                kids = cell.children[0].children if cell.children else []
                style = ctx.styles["head"] if is_head else ctx.styles["cell"]
                content = [Paragraph(inline(kids, ctx), style)]
                shown = meaningful(kids)
                if is_head and position == 0:
                    indexed = plain(kids).strip().lower() in INDEXED_HEADERS
                if indexed and not is_head and position == 0 and len(shown) == 1 and shown[0].type == "strong":
                    term = plain(shown[0].children).strip().rstrip(":")
                    if term:
                        content.append(IndexMark([term], ctx.collected))
                text = plain(kids)
                longest = max([len(word) for word in text.split()] or [1])
                row.append((content, len(text), longest))
            rows.append(row)
            header_rows += 1 if is_head else 0
    ctx.in_table = False
    columns = max(len(r) for r in rows)
    weights = [min(60, max([8] + [r[c][1] for r in rows if c < len(r)])) for c in range(columns)]
    minimum = [min(TEXT_W / columns, 5.8 * max([4] + [r[c][2] for r in rows if c < len(r)]) + 12) for c in range(columns)]
    spare = max(TEXT_W - sum(minimum), 0)
    widths = [m + spare * w / sum(weights) for m, w in zip(minimum, weights)]
    data = [[cell[0] for cell in r] + [""] * (columns - len(r)) for r in rows]
    t = Table(data, colWidths=widths, repeatRows=header_rows or 0, hAlign="LEFT")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header_rows:
        style.append(("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#e8ecf3")))
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 10)]


def heading(node, ctx):
    entry = next(ctx.head_iter)
    level = entry["level"]
    text = inline(inline_children(node), ctx)
    style = ctx.styles["h%d" % min(level, 4)]
    if level >= 4:
        para = Paragraph('<a name="%s"/>%s' % (entry["key"], text), style)
        para._xref = entry["key"]
        return [para]
    para = Paragraph('<a name="%s"/>%s  %s' % (entry["key"], entry["number"], text), style)
    para._xref = entry["key"]
    para._toc = (level - 1, "%s  %s" % (entry["number"], entry["text"]), entry["key"])
    para._chapter = (level == 1, "%s  %s" % (entry["number"], entry["text"]))
    return [PageBreak(), para] if level == 1 else [para]


def box_kind(node):
    for child in node.children:
        if child.type == "paragraph":
            kids = meaningful(inline_children(child))
            if kids and kids[0].type == "strong":
                word = plain(kids[0].children).strip().rstrip(".:").lower()
                return word if word in BOXES else "note"
        break
    return "note"


def blocks(nodes, base, ctx, tight=False):
    out = []
    nodes = list(nodes)
    i = 0
    while i < len(nodes):
        n = nodes[i]
        t = n.type
        if t == "heading":
            out.extend(heading(n, ctx))
        elif t == "paragraph":
            img = sole_image(n)
            if img is not None:
                caption = None
                if i + 1 < len(nodes) and nodes[i + 1].type == "paragraph" and sole_emphasis(nodes[i + 1]) is not None:
                    caption = sole_emphasis(nodes[i + 1]).children
                    i += 1
                out.append(figure(img, caption, base, ctx))
            else:
                out.append(Paragraph(inline(inline_children(n), ctx), ctx.styles["tight" if tight else "body"]))
        elif t in ("bullet_list", "ordered_list"):
            items = [ListItem(blocks(li.children, base, ctx, tight=True), leftIndent=16) for li in n.children]
            if t == "bullet_list":
                out.append(ListFlowable(items, bulletType="bullet", start="\u2022", bulletFontName="Sans", bulletFontSize=9, leftIndent=16, bulletOffsetY=0))
            else:
                start = int(n.attrs.get("start", 1)) if n.attrs else 1
                out.append(ListFlowable(items, bulletType="1", start=start, bulletFormat="%s.", bulletFontName="Sans", bulletFontSize=9, leftIndent=18))
            out.append(Spacer(1, 6))
        elif t in ("fence", "code_block"):
            out.append(Preformatted(wrap_code(n.content), ctx.styles["code"]))
        elif t == "blockquote":
            background, bar = BOXES[box_kind(n)]
            inner = blocks(n.children, base, ctx)
            box = Table([[inner]], colWidths=[TEXT_W], hAlign="LEFT")
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(background)),
                ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(bar)),
                ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            out.extend([box, Spacer(1, 10)])
        elif t == "table":
            out.extend(table(n, ctx))
        elif t == "hr":
            out.append(HRFlowable(width="100%", thickness=0.6, color=GRID, spaceBefore=8, spaceAfter=8))
        elif t == "html_block":
            for todo in re.findall(r"<!--\s*TODO:?(.*?)-->", n.content, re.S):
                ctx.todos.append("%s: %s" % (ctx.file, " ".join(todo.split())))
            for terms in re.findall(r"<!--\s*index:(.*?)-->", n.content, re.S):
                out.append(IndexMark([x.strip() for x in terms.split(";") if x.strip()], ctx.collected))
        i += 1
    return out


# ------------------------------------------------------------------ document

class ManualDoc(BaseDocTemplate):
    def __init__(self, *args, collected=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.collected = collected

    def beforeDocument(self):
        self.collected.reset()

    def afterFlowable(self, flowable):
        key = getattr(flowable, "_xref", None)
        if key:
            self.collected.pages[key] = self.page
            self.canv.bookmarkPage(key)
        info = getattr(flowable, "_toc", None)
        if info:
            level, text, key = info
            self.notify("TOCEntry", (level, text, self.page, key))
            self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
        chapter = getattr(flowable, "_chapter", None)
        if chapter and chapter[0]:
            self.collected.chapter_of_page[self.page] = chapter[1]


def read_version():
    text = (ROOT / "src" / "spectramap" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", text)
    return match.group(1) if match else "unknown"


def title_page(version, date, styles):
    story = [Spacer(1, 5 * cm)]
    icon = ROOT / "docs" / "assets" / "app_icon.png"
    if icon.is_file():
        story.append(Image(str(icon), width=3.6 * cm, height=3.6 * cm, hAlign="CENTER"))
    story += [
        Spacer(1, 0.8 * cm), Paragraph("SpectraMap", styles["title"]), Spacer(1, 0.3 * cm),
        Paragraph("User manual", styles["subtitle"]), Spacer(1, 0.6 * cm),
        Paragraph("Version %s" % escape(version) + (" \u00b7 %s" % escape(date) if date else ""), styles["centre"]),
        Spacer(1, 3.5 * cm),
        Paragraph("Sanju S Pillai and Sudipta Dubey", styles["centre"]),
        Spacer(1, 0.4 * cm),
        Paragraph("Copyright \u00a9 2026 Sanju S Pillai and Sudipta Dubey. SpectraMap is free software, released under the GNU General Public License, version 3 or later.", styles["small"]),
    ]
    return story


def index_story(previous, styles):
    if not previous.index:
        return []
    terms = sorted(previous.index, key=lambda t: (t.casefold(), t))
    flow, letter = [], None
    for term in terms:
        first = term[0].upper() if term[0].isalpha() else "#"
        if first != letter:
            letter = first
            flow.append(Paragraph(first, styles["index_letter"]))
        pages = ", ".join(str(p) for p in sorted(previous.index[term]))
        flow.append(Paragraph('%s <font color="#5a6372">%s</font>' % (escape(term), pages), styles["index_entry"]))
    heading_para = Paragraph('<a name="index"/>Index', styles["h1"])
    heading_para._xref = "index"
    heading_para._toc = (0, "Index", "index")
    heading_para._chapter = (True, "Index")
    intro = Paragraph("The controls and terms that the manual describes in tables, with the pages that describe them.", styles["body"])
    body = [BalancedColumns(flow, nCols=2, needed=60, spaceBefore=0, spaceAfter=0)] if BalancedColumns else flow
    return [PageBreak(), heading_para, intro] + body


def one_pass(chapters, trees, scan, output, date, previous):
    styles = make_styles()
    collected = Collected()
    ctx = Context(styles, scan, previous, collected)
    version = read_version()
    body = []
    for (path, tree) in trees:
        ctx.file = path.name
        body.extend(blocks(tree.children, path.parent, ctx))
    toc = TableOfContents(dotsMinLevel=0)
    toc.levelStyles = [
        ParagraphStyle("toc1", fontName="Sans-Bold", fontSize=10, leading=14, spaceBefore=7, leftIndent=0, rightIndent=18, firstLineIndent=0),
        ParagraphStyle("toc2", fontName="Sans", fontSize=9, leading=12.5, leftIndent=14, rightIndent=18),
        ParagraphStyle("toc3", fontName="Sans", fontSize=8.5, leading=12, leftIndent=28, rightIndent=18, textColor=colors.HexColor("#5a6372")),
    ]
    story = title_page(version, date, styles)
    story += [NextPageTemplate("main"), PageBreak(), Paragraph("Contents", styles["toc_title"]), toc]
    story += body
    story += index_story(previous, styles)

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = ManualDoc(str(output), pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=2.2 * cm, bottomMargin=2.2 * cm,
                    title="SpectraMap %s user manual" % version, author="Sanju S Pillai and Sudipta Dubey",
                    subject="User manual of SpectraMap", collected=collected)

    def running(canvas, document):
        canvas.saveState()
        canvas.setFont("Sans", 8)
        canvas.setFillColor(colors.HexColor("#5a6372"))
        canvas.drawString(MARGIN_X, 1.25 * cm, "SpectraMap %s \u00b7 User manual" % version)
        canvas.drawRightString(PAGE_W - MARGIN_X, 1.25 * cm, str(document.page))
        starts = previous.chapter_of_page
        chapter = None if document.page in starts else starts.get(max([p for p in starts if p <= document.page] or [0]))
        if chapter:
            canvas.drawString(MARGIN_X, PAGE_H - 1.35 * cm, chapter)
            canvas.setStrokeColor(GRID)
            canvas.setLineWidth(0.4)
            canvas.line(MARGIN_X, PAGE_H - 1.5 * cm, PAGE_W - MARGIN_X, PAGE_H - 1.5 * cm)
        canvas.restoreState()

    full = Frame(0, 0, PAGE_W, PAGE_H, id="title", leftPadding=MARGIN_X, rightPadding=MARGIN_X)
    main = Frame(MARGIN_X, 2.2 * cm, TEXT_W, PAGE_H - 4.4 * cm, id="main", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("title", [full]), PageTemplate("main", [main], onPage=running)])
    doc.multiBuild(story)
    return collected, ctx, doc.page


def build(source, output, date):
    register_fonts()
    chapters = sorted(p for p in source.glob("[0-9][0-9]_*.md"))
    if not chapters:
        sys.exit("No chapters (01_*.md, 02_*.md, ...) found in %s" % source)
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    trees = [(p, SyntaxTreeNode(md.parse(p.read_text(encoding="utf-8")))) for p in chapters]
    scan = scan_headings(trees)
    previous = Collected()
    for _ in range(5):
        collected, ctx, pages = one_pass(chapters, trees, scan, output, date, previous)
        if collected.state() == previous.state():
            break
        previous = collected
    return chapters, pages, ctx, collected


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the SpectraMap user manual (PDF) from Markdown chapters.")
    parser.add_argument("--source", type=Path, default=ROOT / "docs" / "manual")
    parser.add_argument("--output", type=Path, default=ROOT / "local_data" / "manual" / "SpectraMap-manual.pdf")
    parser.add_argument("--date", default="", help="text shown after the version on the title page, for example 'December 2026'")
    parser.add_argument("--strict", action="store_true", help="fail when a TODO marker is left in the text")
    args = parser.parse_args(argv)
    chapters, pages, ctx, collected = build(args.source.resolve(), args.output.resolve(), args.date)
    print("Chapters: %d" % len(chapters))
    for path in chapters:
        print("   %s" % path.name)
    print("Sections: %d numbered" % sum(1 for h in ctx.heads if h["number"]))
    print("Cross-references resolved: %d" % ctx.references)
    print("Index terms: %d" % len(collected.index))
    print("Pages: %d" % pages)
    print("Wrote: %s (%.1f KB)" % (args.output.resolve(), args.output.stat().st_size / 1024))
    for w in ctx.warnings:
        print("WARNING: %s" % w)
    for todo in ctx.todos:
        print("TODO: %s" % todo)
    if ctx.warnings or (args.strict and ctx.todos):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())