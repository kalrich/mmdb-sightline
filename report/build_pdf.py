"""Build the submission PDF (two-column, US Letter) from the report's Markdown.

    python report/build_pdf.py                       # report/report.md -> report/report.pdf
    python report/build_pdf.py my_export.md          # a Markdown file downloaded from the doc
    python report/build_pdf.py --author "Full Name"  # replace the byline

Image references may be local paths (figures/fig1_*.png, resolved against
results/) or the placeholders the doc's Markdown export leaves
("[image: Figure 3. ...]"), which are mapped to results/figures/fig3_*.png.

Requires: pip install markdown playwright  (and a Chromium for Playwright).
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import os
import re

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG_DIR = os.path.join(ROOT, "results", "figures")

CSS = """
@page { size: Letter; margin: 0.6in 0.6in 0.65in 0.6in; }
html { font-family: 'Times New Roman', 'Liberation Serif', 'DejaVu Serif', serif; font-size: 9.6pt;
       line-height: 1.28; color: #111; }
body { margin: 0; }
header { text-align: center; margin-bottom: 10pt; }
header h1 { font-size: 16pt; margin: 0 0 4pt; line-height: 1.15; }
header .byline { font-size: 9.5pt; color: #333; margin-bottom: 8pt; }
header .abstract { text-align: justify; font-size: 9pt; margin: 0 0.25in; }
header .abstract b { font-variant: small-caps; }
main { column-count: 2; column-gap: 0.28in; text-align: justify; hyphens: auto; }
h2 { font-size: 11pt; margin: 9pt 0 3pt; break-after: avoid; }
h3 { font-size: 10pt; font-style: italic; margin: 7pt 0 2pt; break-after: avoid; }
p { margin: 0 0 4.5pt; }
ul, ol { margin: 0 0 4.5pt; padding-left: 13pt; }
li { margin: 0 0 1.5pt; }
li > p { margin: 0; }
code { font-family: 'DejaVu Sans Mono', 'Courier New', monospace; font-size: 7.8pt; }
pre { font-size: 7.3pt; line-height: 1.2; background: #f4f4f2; padding: 4pt 5pt; margin: 3pt 0 6pt;
      white-space: pre-wrap; break-inside: avoid; }
pre code { font-size: 7.1pt; }
table { border-collapse: collapse; width: 100%; font-size: 7.6pt; line-height: 1.2; margin: 3pt 0 6pt;
        break-inside: avoid; text-align: left; }
th, td { border-top: 0.5pt solid #999; padding: 2pt 3pt; vertical-align: top; }
thead th { border-top: 1pt solid #111; border-bottom: 0.75pt solid #111; }
tbody tr:last-child td { border-bottom: 1pt solid #111; }
.wide { column-span: all; margin: 4pt 0 6pt; }
figure { margin: 4pt 0 6pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; }
figure.narrow img { max-width: 100%; }
figure.wide img { max-width: 86%; }
figure.arch img { max-width: 100%; }
p.caption { font-size: 8.4pt; text-align: left; }
section.refs ol { font-size: 8.2pt; }
a { color: inherit; text-decoration: none; }
"""

WIDE_FIGS = {"2", "3", "4"}          # multi-panel figures span both columns
WIDE_TABLE_MIN_COLS = 5              # tables with this many columns span both columns


def fig_path(num: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(FIG_DIR, f"fig{num}_*.png")))
    return hits[0] if hits else None


def data_uri(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def normalise_md(md: str) -> str:
    # doc export placeholders -> markdown images
    md = re.sub(r"&#91;image:\s*(Figure\s+(\d+)[^\\\]]*)\\?\]", lambda m: f"![{m.group(1)}](FIG{m.group(2)})", md)
    # local figure paths -> placeholder tokens resolved later
    md = re.sub(r"!\[([^\]]*)\]\((?:\.\./)?(?:results/)?figures/fig(\d+)_[^)]*\)", lambda m: f"![{m.group(1)}](FIG{m.group(2)})", md)
    return md


def build_html(md: str, author: str | None) -> str:
    md = normalise_md(md)
    lines = md.splitlines()
    # title, byline, abstract = everything before the first "## "
    title = lines[0].lstrip("# ").strip()
    first_h2 = next(i for i, l in enumerate(lines) if l.startswith("## "))
    front = [l for l in lines[1:first_h2] if l.strip()]
    byline, abstract = (front[0], " ".join(front[1:])) if len(front) > 1 else ("", " ".join(front))
    if author:
        byline = author
    byline = re.sub(r"@", "", byline)
    body_md = "\n".join(lines[first_h2:])
    body = markdown.markdown(body_md, extensions=["tables", "fenced_code", "sane_lists"])

    # images -> figures (inline data URIs so the PDF is self-contained)
    def img(m):
        alt, num = html.unescape(m.group(1)), m.group(2)
        path = fig_path(num)
        if not path:
            return f"<p>[missing figure {num}]</p>"
        cls = "wide" if num in WIDE_FIGS else ("arch" if num == "0" else "narrow")
        return f'<figure class="{cls}"><img src="{data_uri(path)}" alt="{html.escape(alt)}"></figure>'
    body = re.sub(r'<p><img alt="([^"]*)" src="FIG(\d+)"\s*/?></p>', img, body)
    # caption paragraphs ("Figure N." / "Table N.") get caption style; wide figure captions span too
    def cap(m):
        num_kind, num = m.group(1), m.group(2)
        wide = num_kind == "Figure" and num in WIDE_FIGS
        return f'<p class="caption{" wide" if wide else ""}"><strong>{num_kind} {num}.'
    body = re.sub(r"<p><strong>(Figure|Table) (\d+)\.", cap, body)
    # wide tables
    def table(m):
        t = m.group(0)
        cols = len(re.findall(r"<th", t.split("</tr>")[0]))
        return f'<div class="wide">{t}</div>' if cols >= WIDE_TABLE_MIN_COLS else t
    body = re.sub(r"<table>.*?</table>", table, body, flags=re.S)
    body = body.replace("<pre>", '<pre class="wide">')
    # references in their own section
    body = re.sub(r'(<h2>References</h2>)', r'<section class="refs">\1', body) + ("</section>" if "References</h2>" in body else "")
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<header><h1>{html.escape(title)}</h1><div class='byline'>{html.escape(byline)}</div>"
            f"<div class='abstract'><b>Abstract.</b> {markdown.markdown(abstract)[3:-4]}</div></header>"
            f"<main>{body}</main></body></html>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default=os.path.join(HERE, "report.md"))
    ap.add_argument("-o", "--output", default=os.path.join(HERE, "report.pdf"))
    ap.add_argument("--author")
    a = ap.parse_args()
    with open(a.source, encoding="utf-8") as f:
        page = build_html(f.read(), a.author)
    html_path = os.path.splitext(a.output)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto("file://" + os.path.abspath(html_path))
        pg.pdf(path=a.output, format="Letter", print_background=True,
               margin={"top": "0.6in", "bottom": "0.65in", "left": "0.6in", "right": "0.6in"},
               display_header_footer=True, header_template="<span></span>",
               footer_template="<div style='font-size:8px;width:100%;text-align:center;font-family:serif'>"
                               "<span class='pageNumber'></span></div>")
        b.close()
    try:
        from pypdf import PdfReader
        print(f"{a.output}: {len(PdfReader(a.output).pages)} pages")
    except ImportError:
        print(a.output)


if __name__ == "__main__":
    main()
