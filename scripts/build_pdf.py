#!/usr/bin/env python3
"""Build print-ready 37-page 16:9 PDF from print.html using headless Chromium via Playwright."""

import http.server
import os
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
DIST.mkdir(exist_ok=True)
OUT_PDF = DIST / "sol-in-the-absence-of-lookbook.pdf"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, format, *args):
        pass


def main():
    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            page.goto(f"http://127.0.0.1:{port}/print.html", wait_until="networkidle")
            page.wait_for_function("window.__SOL_LOOKBOOK_READY__ === true", timeout=15000)
            # Ensure all images have decoded
            page.evaluate("""async () => {
                const imgs = Array.from(document.images);
                await Promise.all(imgs.map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; })));
            }""")
            page.pdf(
                path=str(OUT_PDF),
                width="11in",
                height="6.1875in",
                print_background=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
                prefer_css_page_size=True,
            )
            browser.close()
        print(f"Generated print-ready PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
