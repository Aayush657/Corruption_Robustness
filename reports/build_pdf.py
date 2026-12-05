"""Build reports/research_report.pdf from reports/research_report.md (Markdown -> HTML -> PDF with headless Edge/Chrome).

  python reports/build_pdf.py [--browser "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]

Needs the `markdown` package (pip install markdown). The Markdown file is the source of truth; the PDF is a rendering.
"""
import argparse
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CSS = """
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.4; margin: 0 1.2cm; color: #222; }
h1 { font-size: 17pt; line-height: 1.25; } h2 { font-size: 13pt; margin-top: 1.4em; border-bottom: 1px solid #ccc; }
table { border-collapse: collapse; font-size: 8.5pt; margin: 0.6em 0; }
th, td { border: 1px solid #bbb; padding: 2px 5px; text-align: left; vertical-align: top; }
th { background: #f2f2f2; } blockquote { border-left: 3px solid #999; margin-left: 0; padding-left: 0.8em; color: #444; }
code { font-size: 9pt; } li { margin: 0.15em 0; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", default="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    args = ap.parse_args()
    body = markdown.markdown((HERE / "research_report.md").read_text(encoding="utf-8"), extensions=["tables"])
    html = HERE / "research_report.html"
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>",
                    encoding="utf-8")
    pdf = HERE / "research_report.pdf"
    subprocess.run([args.browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, timeout=120)
    html.unlink()
    print(f"pdf -> {pdf}")


if __name__ == "__main__":
    main()
