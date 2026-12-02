"""Build publication-grade Word (.docx) files for journal submission (Governance).

Produces:
  paper/submission/01_title_page.docx
  paper/submission/02_manuscript_anonymized.docx

Uses pandoc --citeproc with APA 7th CSL for exact citation and bibliography
resolution, renders vector figure PDFs to 300 DPI PNGs, builds native booktabs
Word tables for Tables 1 and 2, formats inline math as styled Word runs, and
scrubs all identifying metadata from the anonymized manuscript.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SUB = PAPER / "submission"
APA_CSL = Path("/usr/share/texmf-dist/tex/latex/citation-style-language/styles/apa.csl")
FONT_LATIN = "Times New Roman"
FONT_CJK = "Noto Serif CJK KR"


# ---------------------------------------------------------------------------
# Low-level python-docx helpers
# ---------------------------------------------------------------------------

def set_run_font(run, name: str = FONT_LATIN, size_pt: float | None = None,
                 bold: bool | None = None, italic: bool | None = None,
                 subscript: bool = False, superscript: bool = False):
    run.font.name = name
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if subscript:
        run.font.subscript = True
    if superscript:
        run.font.superscript = True
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), name)
    rfonts.set(qn("w:eastAsia"), FONT_CJK)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    set_run_font(run, size_pt=11)
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_bottom_rule(paragraph, sz: str = "6", color: str = "444444"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    ppr.append(pbdr)


def set_cell_margins(cell, top=50, bottom=50, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    parts = [
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>',
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>',
    ]
    if top:
        parts.append(f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>')
    else:
        parts.append('<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
    if bottom:
        parts.append(f'<w:bottom w:val="single" w:sz="{bottom}" w:space="0" w:color="000000"/>')
    else:
        parts.append('<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}>{"".join(parts)}</w:tcBorders>'))


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))


def configure_base_doc(doc: Document, page_numbers: bool = True):
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_LATIN
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), FONT_LATIN)
    rfonts.set(qn("w:hAnsi"), FONT_LATIN)
    rfonts.set(qn("w:cs"), FONT_LATIN)
    rfonts.set(qn("w:eastAsia"), FONT_CJK)

    if page_numbers:
        add_page_number_footer(sec)


def scrub_core_properties(doc: Document, title: str = ""):
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.title = title
    cp.subject = ""
    cp.keywords = ""
    cp.comments = ""
    cp.category = ""
    cp.content_status = ""


# ---------------------------------------------------------------------------
# Inline math renderer (styled native Word runs — no ugly OMML inline boxes)
# ---------------------------------------------------------------------------

def append_math(p, expr: str, size_pt: float = 12, base_italic: bool = False):
    """Render simple inline LaTeX math (beta_3, N=3,136, h=-4, symbols) cleanly."""
    s = expr.strip()
    s = s.replace("{,}", ",")
    s = s.replace(r"\blacktriangle", "▲").replace(r"\bullet", "●").replace(r"\circ", "○")
    s = s.replace(r"\beta", "β").replace(r"\ldots", "…").replace(r"\sim", "~")
    s = s.replace(r"\,", " ")
    # Space around = cleanly if needed, keep compact signs like +0.30 / -0.20 / h=-4
    # Tokenize subscripts like β_3 or β_h and single Latin/Greek letters vs numbers/operators
    tokens = re.findall(r"[A-Za-zβ]_[A-Za-z0-9]+|[A-Za-zβ]+|[0-9.,]+|[+\-=▲●○~…()]|\s+|.", s)
    for idx, tok in enumerate(tokens):
        if "_" in tok and len(tok) >= 3:
            var, sub = tok.split("_", 1)
            r1 = p.add_run(var)
            set_run_font(r1, size_pt=size_pt, italic=True)
            r2 = p.add_run(sub)
            set_run_font(r2, size_pt=size_pt, italic=(sub.isalpha()), subscript=True)
        elif tok == "-":
            r = p.add_run("\u2212")  # true minus sign
            set_run_font(r, size_pt=size_pt, italic=base_italic)
        elif tok == "=":
            # Put thin spaces around = when adjacent to non-space
            prev_sp = idx > 0 and tokens[idx - 1].isspace()
            next_sp = idx + 1 < len(tokens) and tokens[idx + 1].isspace()
            txt = ("" if prev_sp else " ") + "=" + ("" if next_sp else " ")
            r = p.add_run(txt)
            set_run_font(r, size_pt=size_pt, italic=base_italic)
        elif re.fullmatch(r"[A-Za-zβ]+", tok):
            r = p.add_run(tok)
            set_run_font(r, size_pt=size_pt, italic=True)
        else:
            r = p.add_run(tok)
            set_run_font(r, size_pt=size_pt, italic=base_italic)


def render_inlines(p, inlines: list, size_pt: float = 12,
                   bold: bool = False, italic: bool = False):
    """Walk Pandoc JSON inline AST and append formatted python-docx runs."""
    for node in inlines:
        t = node["t"]
        c = node.get("c")
        if t == "Str":
            # Convert straight ASCII hyphen between numbers or lone -- if any escaped
            r = p.add_run(c)
            set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "Space":
            r = p.add_run(" ")
            set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "SoftBreak":
            r = p.add_run(" ")
            set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "LineBreak":
            p.add_run().add_break()
        elif t == "Emph":
            render_inlines(p, c, size_pt=size_pt, bold=bold, italic=not italic)
        elif t == "Strong":
            render_inlines(p, c, size_pt=size_pt, bold=True, italic=italic)
        elif t == "Quoted":
            qtype, inner = c
            o_q, c_q = ("“", "”") if qtype["t"] == "DoubleQuote" else ("‘", "’")
            r1 = p.add_run(o_q)
            set_run_font(r1, size_pt=size_pt, bold=bold, italic=italic)
            render_inlines(p, inner, size_pt=size_pt, bold=bold, italic=italic)
            r2 = p.add_run(c_q)
            set_run_font(r2, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "Math":
            _mtype, expr = c
            append_math(p, expr, size_pt=size_pt, base_italic=italic)
        elif t == "Code":
            _attr, txt = c
            r = p.add_run(txt)
            set_run_font(r, name="Courier New", size_pt=size_pt - 1, bold=bold, italic=italic)
        elif t == "Cite":
            cites, inner = c
            # APA 7th: narrative citations (\citet -> AuthorInText) use "and", not "&"
            if cites and cites[0].get("citationMode", {}).get("t") == "AuthorInText":
                fixed = []
                for node_i in inner:
                    if node_i["t"] == "Str" and node_i["c"] == "&":
                        fixed.append({"t": "Str", "c": "and"})
                    else:
                        fixed.append(node_i)
                inner = fixed
            render_inlines(p, inner, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "Span":
            _attr, inner = c
            render_inlines(p, inner, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "Link":
            _attr, inner, _target = c
            render_inlines(p, inner, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "Superscript":
            for sub in c:
                if sub["t"] == "Str":
                    r = p.add_run(sub["c"])
                    set_run_font(r, size_pt=size_pt, bold=bold, italic=italic, superscript=True)
        elif t == "Subscript":
            for sub in c:
                if sub["t"] == "Str":
                    r = p.add_run(sub["c"])
                    set_run_font(r, size_pt=size_pt, bold=bold, italic=italic, subscript=True)
        elif t == "SmallCaps":
            render_inlines(p, c, size_pt=size_pt, bold=bold, italic=italic)
        elif t == "RawInline":
            fmt, txt = c
            if txt.strip() in (r"\newline", r"\\"):
                p.add_run().add_break()
            else:
                raise ValueError(f"Unexpected RawInline ({fmt}): {txt!r}")
        else:
            raise ValueError(f"Unhandled Pandoc inline node: {t} -> {c!r}")


def ast_plain_text(inlines: list) -> str:
    out = []
    for node in inlines:
        t = node["t"]
        c = node.get("c")
        if t == "Str":
            out.append(c)
        elif t in ("Space", "SoftBreak"):
            out.append(" ")
        elif t in ("Emph", "Strong", "SmallCaps"):
            out.append(ast_plain_text(c))
        elif t in ("Cite", "Span", "Link"):
            out.append(ast_plain_text(c[1]))
        elif t == "Quoted":
            out.append(ast_plain_text(c[1]))
        elif t == "Math":
            out.append(c[1])
        elif t == "Code":
            out.append(c[1])
    return "".join(out)


# ---------------------------------------------------------------------------
# LaTeX preprocessing (exact anonymous expansion, \cref, \ko, exhibits, bib)
# ---------------------------------------------------------------------------

def parse_aux_labels(aux_path: Path) -> dict[str, tuple[str, str]]:
    """Return {label: (kind_titlecase, number)} from out-anon/main.aux."""
    txt = aux_path.read_text()
    labels: dict[str, tuple[str, str]] = {}
    for m in re.finditer(r"\\newlabel\{([^}@]+)@cref\}\{\{\[([^\]]+)\][^}]*\}([^}]+)\}", txt):
        # Better: read standard \newlabel{lbl}{{NUM}{...}} + @cref kind
        pass
    kinds: dict[str, str] = {}
    for m in re.finditer(r"\\newlabel\{([^}@]+)@cref\}\{\{\[([^\]]+)\]", txt):
        k = m.group(2)
        if k in ("section", "subsection", "subsubsection"):
            kinds[m.group(1)] = "Section"
        elif k == "figure":
            kinds[m.group(1)] = "Figure"
        elif k == "table":
            kinds[m.group(1)] = "Table"
    for m in re.finditer(r"\\newlabel\{([^}@]+)\}\{\{([^}]+)\}", txt):
        lbl, num = m.group(1), m.group(2)
        if lbl in kinds:
            labels[lbl] = (kinds[lbl], num)
    return labels


def expand_ifanon_true(text: str) -> str:
    """Expand every \\ifanon ... \\else ... \\fi to the anonymous branch."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        pos = text.find(r"\ifanon", i)
        if pos == -1:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        j = pos + len(r"\ifanon")
        # Handle brace-grouped \ifanon{...}\else...\fi or ungrouped
        else_pos = text.find(r"\else", j)
        fi_pos = text.find(r"\fi", else_pos)
        assert else_pos != -1 and fi_pos != -1, f"Unclosed \\ifanon at {pos}"
        anon_branch = text[j:else_pos].strip()
        if anon_branch.startswith("{") and anon_branch.endswith("}"):
            anon_branch = anon_branch[1:-1]
        out.append(anon_branch)
        i = fi_pos + len(r"\fi")
        # Consume optional empty {} after \fi
        if text[i:i + 2] == "{}":
            i += 2
    return "".join(out)


def preprocess_tex_fragment(s: str, labels: dict[str, tuple[str, str]]) -> str:
    s = expand_ifanon_true(s)
    # Remove full-line comments
    s = "\n".join(line for line in s.splitlines() if not line.lstrip().startswith("%"))
    # Korean macro \ko{...} -> raw UTF-8
    s = re.sub(r"\\ko\{([^}]*)\}", r"\1", s)
    # McCune-Reischauer breve \u{o} / \u{u}
    s = s.replace(r"\u{o}", "ŏ").replace(r"\u{O}", "Ŏ").replace(r"\u{u}", "ŭ").replace(r"\u{U}", "Ŭ")
    # Resolve \cref{...} and \Cref{...}
    def repl_cref(m):
        lbl = m.group(1)
        kind, num = labels[lbl]
        return f"{kind}~{num}"
    s = re.sub(r"\\[Cc]ref\{([^}]+)\}", repl_cref, s)
    return s


def extract_figcap(block: str) -> tuple[str, str]:
    """Extract (title, note) from \\figcap{title}{note} with balanced braces."""
    idx = block.find(r"\figcap")
    assert idx != -1, f"No \\figcap found in:\n{block}"
    pos = idx + len(r"\figcap")
    args = []
    for _ in range(2):
        while pos < len(block) and block[pos].isspace():
            pos += 1
        assert block[pos] == "{"
        depth = 0
        start = pos + 1
        while pos < len(block):
            ch = block[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    args.append(block[start:pos])
                    pos += 1
                    break
            pos += 1
    return args[0], args[1]


def make_clean_bib(src_bib: Path, dst_bib: Path):
    """Convert biblatex note={...} to type={...} so apa.csl prints [In Korean] etc."""
    txt = src_bib.read_text()
    txt = re.sub(r"(?m)^(\s*)note(\s*=\s*\{)", r"\1type\2", txt)
    dst_bib.write_text(txt)


def pandoc_latex_to_json(tex_str: str, bib_path: Path | None = None) -> dict:
    cmd = ["pandoc", "-f", "latex", "-t", "json"]
    if bib_path is not None:
        cmd += ["--citeproc", "--bibliography", str(bib_path), "--csl", str(APA_CSL)]
    res = subprocess.run(cmd, input=tex_str, text=True, capture_output=True, check=True)
    if res.stderr.strip():
        print("[pandoc stderr]", res.stderr.strip())
    return json.loads(res.stdout)


# ---------------------------------------------------------------------------
# Native Word table builders (Table 1: policy_events, Table 2: rise_table2)
# ---------------------------------------------------------------------------

def clean_table_cell(raw: str) -> str:
    s = raw.strip()
    s = s.replace(r"{\scriptsize$\blacktriangle$}", "▲")
    s = s.replace(r"{\scriptsize$\bullet$}", "●")
    s = s.replace(r"{\scriptsize$\circ$}", "○")
    s = s.replace(r"\,\ldots", "…").replace(r"\ldots", "…")
    s = s.replace(r".\ ", ". ")
    s = s.replace(r"\%", "%").replace(r"\#", "#")
    s = s.replace("``", "“").replace("''", "”")
    s = s.replace("--", "–")
    s = re.sub(r"\s+", " ", s)
    return s


def parse_tabular_rows(tex_path: Path) -> tuple[list[str], list[list[str]]]:
    txt = tex_path.read_text()
    m = re.search(r"\\toprule(.*?)\\midrule(.*?)\\bottomrule", txt, re.S)
    assert m, f"Could not parse booktabs table: {tex_path}"
    hdr_raw = re.sub(r"\\\\.*", "", m.group(1).strip())
    headers = [clean_table_cell(c) for c in hdr_raw.split("&")]
    rows = []
    for line in m.group(2).strip().splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        line = re.sub(r"\\\\(\[\d+pt\])?\s*$", "", line)
        cells = [clean_table_cell(c) for c in line.split("&")]
        assert len(cells) == len(headers), f"Col mismatch in {tex_path}: {cells}"
        rows.append(cells)
    return headers, rows


def add_booktabs_table(doc: Document, num: int, title_inlines: list,
                       note_inlines: list, tex_path: Path,
                       col_widths: list[float], alignments: list[int],
                       font_pt: float = 9.5):
    # Table title ABOVE table (APA 7th / Wiley style), keep with table
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(12)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.first_line_indent = Inches(0)
    p_cap.paragraph_format.keep_with_next = True
    r_lbl = p_cap.add_run(f"Table {num}: ")
    set_run_font(r_lbl, size_pt=11, bold=True)
    render_inlines(p_cap, title_inlines, size_pt=11, bold=False)

    headers, rows = parse_tabular_rows(tex_path)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Set explicit table width + tblGrid so both Word and LibreOffice respect exact column widths
    tblPr = tbl._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(sum(col_widths) * 1440)}" w:type="dxa"/>')
    tblPr.append(tblW)
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)
    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl._tbl.remove(old_grid)
    grid_cols = "".join(f'<w:gridCol w:w="{int(w * 1440)}"/>' for w in col_widths)
    tbl._tbl.insert(1, parse_xml(f'<w:tblGrid {nsdecls("w")}>{grid_cols}</w:tblGrid>'))

    def set_cell_w(cell, width_in: float):
        tcPr = cell._tc.get_or_add_tcPr()
        for existing in tcPr.findall(qn("w:tcW")):
            tcPr.remove(existing)
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(width_in * 1440)}" w:type="dxa"/>'))

    # Header row
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_w(cell, col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=45, bottom=45, left=55, right=55)
        set_cell_borders(cell, top="12", bottom="6")
        p = cell.paragraphs[0]
        p.alignment = alignments[j]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htxt)
        set_run_font(r, size_pt=font_pt, bold=True)

    # Data rows (keep together on one page so booktabs tables don't split awkwardly)
    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_last = (i == len(rows) - 1)
        for j, val in enumerate(rvals):
            cell = row.cells[j]
            set_cell_w(cell, col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_margins(cell, top=32, bottom=32, left=55, right=55)
            set_cell_borders(cell, top=None, bottom="12" if is_last else None)
            p = cell.paragraphs[0]
            p.alignment = alignments[j]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.first_line_indent = Inches(0)
            if not is_last:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            set_run_font(r, size_pt=font_pt)

    # Table Note BELOW table
    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(4)
    p_note.paragraph_format.space_after = Pt(12)
    p_note.paragraph_format.line_spacing = 1.15
    p_note.paragraph_format.first_line_indent = Inches(0)
    p_note.paragraph_format.keep_together = True
    r_nlbl = p_note.add_run("Note: ")
    set_run_font(r_nlbl, size_pt=10, italic=True)
    render_inlines(p_note, note_inlines, size_pt=10, italic=False)


def add_figure_block(doc: Document, num: int, title_inlines: list,
                     note_inlines: list, pdf_name: str, tmpdir: Path):
    # Render crisp 300 DPI PNG from vector PDF
    pdf_path = PAPER / "figures" / pdf_name
    stem = pdf_path.stem
    png_out = tmpdir / f"{stem}_300dpi"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_out)],
        check=True,
    )
    png_file = tmpdir / f"{stem}_300dpi.png"

    # Cap tall figures (like Figure 6) so image + full caption + Note fit comfortably on one page
    from PIL import Image
    w_px, h_px = Image.open(png_file).size
    width_in = 6.3
    if (h_px / w_px) * width_in > 5.0:
        width_in = 5.0 * (w_px / h_px)

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(12)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.first_line_indent = Inches(0)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(png_file), width=Inches(width_in))

    # Figure caption + note directly beneath (keep together so Note never splits across pages)
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(12)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.first_line_indent = Inches(0)
    p_cap.paragraph_format.keep_together = True
    r_lbl = p_cap.add_run(f"Figure {num}: ")
    set_run_font(r_lbl, size_pt=10.5, bold=True)
    render_inlines(p_cap, title_inlines, size_pt=10.5, bold=False)
    p_cap.add_run().add_break()
    r_nlbl = p_cap.add_run("Note: ")
    set_run_font(r_nlbl, size_pt=10, italic=True)
    render_inlines(p_cap, note_inlines, size_pt=10, italic=False)


# ---------------------------------------------------------------------------
# 1. Build 01_title_page.docx (matching titlepage.tex, NO corresponding mark)
# ---------------------------------------------------------------------------

def build_title_page_docx(out_path: Path):
    doc = Document()
    configure_base_doc(doc, page_numbers=False)
    scrub_core_properties(doc, title="No Previews in Pyongyang — Title Page")

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.15
    r = p_title.add_run(
        "No Previews in Pyongyang: Reform Discourse and Policy Change in North Korea, 1987–2020"
    )
    set_run_font(r, size_pt=14, bold=True)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(4)
    p_auth.paragraph_format.line_spacing = 1.15
    r1 = p_auth.add_run("Steven Denney")
    set_run_font(r1, size_pt=12)
    r1s = p_auth.add_run("1")
    set_run_font(r1s, size_pt=12, superscript=True)
    rsep = p_auth.add_run("        ")
    set_run_font(rsep, size_pt=12)
    r2 = p_auth.add_run("Peter Ward")
    set_run_font(r2, size_pt=12)
    r2s = p_auth.add_run("2")
    set_run_font(r2s, size_pt=12, superscript=True)

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(0)
    p_date.paragraph_format.space_after = Pt(10)
    r = p_date.add_run("December 2026")
    set_run_font(r, size_pt=11)
    add_bottom_rule(p_date, sz="6", color="444444")

    def add_section(heading: str, parts: list[tuple[str, dict]]):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing = Pt(13.5)
        rh = p.add_run(heading)
        set_run_font(rh, size_pt=10.5, bold=True)
        p.add_run().add_break()
        for txt, kwargs in parts:
            if txt == "\n":
                p.add_run().add_break()
            else:
                rr = p.add_run(txt)
                set_run_font(rr, size_pt=10.5, **kwargs)

    add_section("Author affiliations and contact", [
        ("1", {"superscript": True}),
        ("Assistant Professor, Leiden University (s.c.denney@hum.leidenuniv.nl)", {}),
        ("\n", {}),
        ("2", {"superscript": True}),
        ("Research Fellow, Sejong Institute (pward89@sejong.org)", {}),
    ])

    add_section("Manuscript details", [
        ("Word count: 8,712 words for main text, tables, and exhibit notes excluding references "
         "(8,840 including abstract; 10,505 including references). Abstract: 128 words. "
         "Figures: 6. Tables: 2. Accompanying anonymized files: main manuscript and "
         "Supplementary Information.", {}),
    ])

    add_section("Abstract", [
        ("How are propaganda outlets used in the policy process of a closed autocracy? "
         "Beyond persuasion and intimidation, they can transmit policy information to those "
         "who implement it, writing about decisions before or after they are taken. We test "
         "this with every article in North Korea’s main economics journal, ", {}),
        ("Kyŏngje Yŏngu", {"italic": True}),
        (" (경제연구), 1987–2020 (", {}),
        ("N", {"italic": True}),
        (" = 3,136), matched to dated economic-policy measures. We find that reform vocabulary "
         "rises within the year after a domestic policy reform measure, and we detect no rise "
         "before one. We detect none after external opening or retrenchment, and the rise comes "
         "after the two broadest packages, of 2002 and 2014. The evidence indicates that the "
         "journal’s reform discourse follows policy rather than preceding it, concentrating on "
         "explaining and justifying broad domestic marketization packages.", {}),
    ])

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_before = Pt(4)
    p_kw.paragraph_format.space_after = Pt(4)
    p_kw.paragraph_format.line_spacing = 1.15
    rk1 = p_kw.add_run("Keywords: ")
    set_run_font(rk1, size_pt=10.5, bold=True)
    rk2 = p_kw.add_run(
        "propaganda; policy information; North Korea; authoritarian politics; text as data; local projections"
    )
    set_run_font(rk2, size_pt=10.5)

    add_section("Data availability", [
        ("The open corpus, including the extracted text of the 2026 supplement from library "
         "holdings, is available in Denney (2026; https://github.com/scdenney/nlp_corpora), "
         "and original archival scans are not redistributed. The replication code, stored "
         "language-model outputs and derived data are available at "
         "https://github.com/scdenney/kjyg (REPRODUCE.md).", {}),
    ])

    add_section("Ethics, funding and conflicts of interest", [
        ("The study uses published texts only and involves no human participants. The authors "
         "received no specific funding for this work and declare no conflicts of interest.", {}),
    ])

    add_section("Use of language models", [
        ("Language models were used as research instruments as described in the Methods and SI "
         "Sections S1, S2 and S7 to S9. Claude (Anthropic) was used to write analysis code, "
         "and the authors checked all code, numbers and text.", {}),
    ])

    doc.save(str(out_path))
    print(f"[build_docx] wrote {out_path}")


# ---------------------------------------------------------------------------
# 2. Build 02_manuscript_anonymized.docx from main.tex + out-anon/main.aux
# ---------------------------------------------------------------------------

def build_manuscript_docx(out_path: Path):
    labels = parse_aux_labels(PAPER / "out-anon/main.aux")
    raw_tex = (PAPER / "main.tex").read_text()

    # Slice body between \begin{document} and \end{document}
    m_doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", raw_tex, re.S)
    assert m_doc
    body = m_doc.group(1)

    # Extract abstract & keywords before stripping front matter
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    assert m_abs
    abs_tex = preprocess_tex_fragment(m_abs.group(1).strip(), labels)

    m_kw = re.search(r"\\textbf\{Keywords:\}\s*(.*?)\n", body)
    assert m_kw
    kw_text = m_kw.group(1).strip()

    # Keep from \section{Introduction} onward
    intro_pos = body.find(r"\section{Introduction}")
    assert intro_pos != -1
    main_body = body[intro_pos:]
    main_body = main_body.replace(r"\printbibliography", "")

    # Extract every figure & table environment in document order
    exhibits: dict[str, dict] = {}
    fig_counter = 0
    tab_counter = 0

    def repl_env(m):
        nonlocal fig_counter, tab_counter
        env = m.group(1)
        block = m.group(0)
        title_raw, note_raw = extract_figcap(block)
        title_clean = preprocess_tex_fragment(title_raw, labels)
        note_clean = preprocess_tex_fragment(note_raw, labels)
        if env == "figure":
            fig_counter += 1
            m_img = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
            assert m_img
            marker = f"EXHIBITMARKERFIG{fig_counter}END"
            exhibits[marker] = {
                "kind": "figure",
                "num": fig_counter,
                "title_tex": title_clean,
                "note_tex": note_clean,
                "file": m_img.group(1),
            }
            return f"\n\n{marker}\n\n"
        else:
            tab_counter += 1
            m_inp = re.search(r"\\input\{tables/([^}]+)\}", block)
            assert m_inp
            tname = m_inp.group(1)
            if not tname.endswith(".tex"):
                tname += ".tex"
            marker = f"EXHIBITMARKERTAB{tab_counter}END"
            exhibits[marker] = {
                "kind": "table",
                "num": tab_counter,
                "title_tex": title_clean,
                "note_tex": note_clean,
                "file": tname,
            }
            return f"\n\n{marker}\n\n"

    main_body = re.sub(
        r"\\begin\{(figure|table)\}.*?\\end\{\1\}",
        repl_env,
        main_body,
        flags=re.S,
    )
    assert fig_counter == 6 and tab_counter == 2, (fig_counter, tab_counter)

    main_body = preprocess_tex_fragment(main_body, labels)

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        clean_bib = tmpdir / "references_clean.bib"
        make_clean_bib(PAPER / "references.bib", clean_bib)

        # Wrap main_body into minimal LaTeX so pandoc parses sections, cites & refs cleanly
        wrapper = (
            r"\documentclass{article}" + "\n"
            r"\begin{document}" + "\n"
            + main_body + "\n"
            r"\end{document}" + "\n"
        )
        ast = pandoc_latex_to_json(wrapper, bib_path=clean_bib)
        abs_ast = pandoc_latex_to_json(
            r"\documentclass{article}\begin{document}" + "\n" + abs_tex + "\n" + r"\end{document}"
        )
        # Parse exhibit captions/notes via pandoc too (no citeproc needed)
        for ex in exhibits.values():
            t_ast = pandoc_latex_to_json(
                r"\documentclass{article}\begin{document}" + "\n" + ex["title_tex"] + "\n" + r"\end{document}"
            )
            n_ast = pandoc_latex_to_json(
                r"\documentclass{article}\begin{document}" + "\n" + ex["note_tex"] + "\n" + r"\end{document}"
            )
            ex["title_inlines"] = t_ast["blocks"][0]["c"]
            ex["note_inlines"] = n_ast["blocks"][0]["c"]

        doc = Document()
        configure_base_doc(doc, page_numbers=True)
        scrub_core_properties(doc, title="")

        # --- Page 1: Anonymized Title, Abstract, Keywords ---
        p_t = doc.add_paragraph()
        p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_t.paragraph_format.space_before = Pt(24)
        p_t.paragraph_format.space_after = Pt(12)
        p_t.paragraph_format.line_spacing = 1.15
        r = p_t.add_run(
            "No Previews in Pyongyang: Reform Discourse and Policy Change in North Korea, 1987–2020"
        )
        set_run_font(r, size_pt=14, bold=True)

        p_a = doc.add_paragraph()
        p_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_a.paragraph_format.space_before = Pt(0)
        p_a.paragraph_format.space_after = Pt(4)
        r = p_a.add_run("[author names withheld for review]")
        set_run_font(r, size_pt=12)

        p_d = doc.add_paragraph()
        p_d.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_d.paragraph_format.space_before = Pt(0)
        p_d.paragraph_format.space_after = Pt(20)
        r = p_d.add_run("December 2026")
        set_run_font(r, size_pt=11)

        p_ah = doc.add_paragraph()
        p_ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_ah.paragraph_format.space_before = Pt(6)
        p_ah.paragraph_format.space_after = Pt(6)
        r = p_ah.add_run("Abstract")
        set_run_font(r, size_pt=12, bold=True)

        p_abs = doc.add_paragraph()
        p_abs.paragraph_format.left_indent = Inches(0.4)
        p_abs.paragraph_format.right_indent = Inches(0.4)
        p_abs.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p_abs.paragraph_format.line_spacing = Pt(14.5)
        p_abs.paragraph_format.space_after = Pt(14)
        render_inlines(p_abs, abs_ast["blocks"][0]["c"], size_pt=11)

        p_kw = doc.add_paragraph()
        p_kw.paragraph_format.space_before = Pt(6)
        p_kw.paragraph_format.space_after = Pt(0)
        p_kw.paragraph_format.line_spacing = 1.15
        rk1 = p_kw.add_run("Keywords: ")
        set_run_font(rk1, size_pt=11, bold=True)
        rk2 = p_kw.add_run(kw_text)
        set_run_font(rk2, size_pt=11)

        doc.add_page_break()

        # --- Walk Pandoc blocks ---
        sec_num = 0
        sub_num = 0
        first_para_after_heading = True

        for blk in ast["blocks"]:
            bt = blk["t"]
            bc = blk.get("c")

            if bt == "Header":
                level, attr, inlines = bc
                classes = attr[1]
                unnumbered = "unnumbered" in classes
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = Inches(0)
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.line_spacing = 1.15
                if level == 1:
                    p.paragraph_format.space_before = Pt(16)
                    p.paragraph_format.space_after = Pt(6)
                    if not unnumbered:
                        sec_num += 1
                        sub_num = 0
                        r = p.add_run(f"{sec_num}. ")
                        set_run_font(r, size_pt=13, bold=True)
                    render_inlines(p, inlines, size_pt=13, bold=True)
                else:
                    p.paragraph_format.space_before = Pt(12)
                    p.paragraph_format.space_after = Pt(4)
                    if not unnumbered:
                        sub_num += 1
                        r = p.add_run(f"{sec_num}.{sub_num} ")
                        set_run_font(r, size_pt=12, bold=True)
                    render_inlines(p, inlines, size_pt=12, bold=True)
                first_para_after_heading = True

            elif bt == "Para":
                plain = ast_plain_text(bc).strip()
                if plain in exhibits:
                    ex = exhibits[plain]
                    if ex["kind"] == "figure":
                        add_figure_block(doc, ex["num"], ex["title_inlines"],
                                         ex["note_inlines"], ex["file"], tmpdir)
                    else:
                        if ex["num"] == 1:
                            add_booktabs_table(
                                doc, 1, ex["title_inlines"], ex["note_inlines"],
                                PAPER / "tables" / ex["file"],
                                col_widths=[0.30, 0.85, 0.90, 0.50, 3.95],
                                alignments=[
                                    WD_ALIGN_PARAGRAPH.CENTER,
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                    WD_ALIGN_PARAGRAPH.CENTER,
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                ],
                                font_pt=9.0,
                            )
                        else:
                            add_booktabs_table(
                                doc, 2, ex["title_inlines"], ex["note_inlines"],
                                PAPER / "tables" / ex["file"],
                                col_widths=[0.75, 1.35, 0.65, 3.75],
                                alignments=[
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                    WD_ALIGN_PARAGRAPH.CENTER,
                                    WD_ALIGN_PARAGRAPH.LEFT,
                                ],
                                font_pt=9.5,
                            )
                    first_para_after_heading = False
                    continue

                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 2.0
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.first_line_indent = (
                    Inches(0) if first_para_after_heading else Inches(0.5)
                )
                render_inlines(p, bc, size_pt=12)
                first_para_after_heading = False

            elif bt == "Div":
                attr, inner_blocks = bc
                div_id = attr[0]
                if div_id == "refs":
                    doc.add_page_break()
                    p_rh = doc.add_paragraph()
                    p_rh.paragraph_format.space_before = Pt(0)
                    p_rh.paragraph_format.space_after = Pt(10)
                    p_rh.paragraph_format.keep_with_next = True
                    r = p_rh.add_run("References")
                    set_run_font(r, size_pt=13, bold=True)

                    for ref_div in inner_blocks:
                        if ref_div["t"] != "Div":
                            continue
                        for rb in ref_div["c"][1]:
                            if rb["t"] in ("Para", "Plain"):
                                pr = doc.add_paragraph()
                                pr.paragraph_format.left_indent = Inches(0.5)
                                pr.paragraph_format.first_line_indent = Inches(-0.5)
                                pr.paragraph_format.line_spacing = 1.15
                                pr.paragraph_format.space_before = Pt(0)
                                pr.paragraph_format.space_after = Pt(6)
                                render_inlines(pr, rb["c"], size_pt=11)
                else:
                    raise ValueError(f"Unhandled Div: {attr}")
            else:
                raise ValueError(f"Unhandled block: {bt}")

        doc.save(str(out_path))
        print(f"[build_docx] wrote {out_path}")


if __name__ == "__main__":
    SUB.mkdir(parents=True, exist_ok=True)
    build_title_page_docx(SUB / "01_title_page.docx")
    build_manuscript_docx(SUB / "02_manuscript_anonymized.docx")
