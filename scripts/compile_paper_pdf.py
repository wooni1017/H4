"""Compile H4 HTML paper documents to PDFs in reports/ via Playwright Chromium."""

from __future__ import annotations

import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"

TARGETS = [
    (
        ROOT / "paper" / "H4_Empirical_Research_Report.html",
        ROOT / "reports" / "H4_Empirical_Research_Report.pdf",
    ),
    (
        ROOT / "paper" / "H4_Subframe_Academic_Paper.html",
        ROOT / "reports" / "H4_Subframe_Academic_Paper.pdf",
    ),
]

REQUIRED_FIGS = [
    "fig1_h4_architecture.png",
    "fig2_e4_rtx3060_latency.png",
    "fig3_antigravity_h2h_suites.png",
    "fig4_falsification_journey.png",
]


def compile_html_to_pdf(browser, html_path: Path, pdf_path: Path) -> None:
    """Render a single HTML document to A4 PDF and print per-page text stats."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    page = browser.new_page(viewport={"width": 794, "height": 1123})
    page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
    page.evaluate("() => document.fonts.ready")
    page.pdf(
        path=str(pdf_path),
        format="A4",
        print_background=True,
        prefer_css_page_size=True,
    )
    page.close()

    reader = PdfReader(str(pdf_path))
    print(f"Compiled {pdf_path} ({len(reader.pages)} pages, {pdf_path.stat().st_size} bytes)")
    for idx, pdf_page in enumerate(reader.pages, start=1):
        txt_len = len((pdf_page.extract_text() or "").strip())
        print(f"  Page {idx}: {txt_len} extracted chars")


def main() -> int:
    missing_figs = [f for f in REQUIRED_FIGS if not (FIG_DIR / f).exists()]
    if missing_figs:
        print(f"ERROR: Missing figures in {FIG_DIR}: {missing_figs}", file=sys.stderr)
        return 1

    missing_html = [str(h) for h, _ in TARGETS if not h.exists()]
    if missing_html:
        print(f"ERROR: Missing HTML sources: {missing_html}", file=sys.stderr)
        return 1

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for html_path, pdf_path in TARGETS:
                compile_html_to_pdf(browser, html_path, pdf_path)
        finally:
            browser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
