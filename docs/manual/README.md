# Manual sources

The user manual is written as Markdown chapters in this folder and turned into one PDF by
`packaging/build_manual.py`. The chapters are the files named `01_*.md`, `02_*.md` and so on, in that order.

Build the PDF from the project root:

    pip install -r packaging/requirements-manual.txt
    python packaging/build_manual.py --output local_data/manual/SpectraMap-manual.pdf

## Writing rules

- One first-level heading (`#`) per chapter. Use `##` and `###` for sections; they are numbered
  automatically. Do not type numbers into headings.
- Write labels exactly as they appear on the screen, in bold. Write file names, commands and values that the
  user types in `monospace`.
- Link to a heading with `[text](#heading-in-lower-case-with-hyphens)`, or `[text](05_file.md#heading)` from
  another chapter. The PDF adds the section and page number.
- A screenshot is `![alt text](../images/name.png)` on a line of its own, followed by a line in *italics* that
  becomes the caption.
- Start a block quote with **Note.**, **Tip.** or **Warning.** to get a coloured box.
- A table that describes controls starts with the header **Control**, **Option**, **Setting**, **Menu entry**,
  **Button**, **Field**, **Column**, **Key**, **Term**, **Command**, **Status** or **Label**. The bold first-column
  cells of such a table go into the index.
- `<!-- TODO: what is still to be checked -->` marks an open point. `--strict` makes the build fail while any
  remain.