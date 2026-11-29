"""Capture README screenshots of the running app (dev tool, not part of the app).

Needs the app running on http://localhost:8501 (e.g. `docker run --rm -p 8501:8501 -p 8000:8000 seller-pricing`)
and Playwright:  pip install playwright && python -m playwright install chromium
Run:  python scripts/take_screenshots.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
URL = "http://localhost:8501"


def wait_idle(page, ms: int = 2500) -> None:
    """Wait until Streamlit has finished running the script, then let charts draw."""
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120_000)
    page.wait_for_timeout(ms)


def trim(path: Path, pad: int = 24) -> None:
    """Cut the empty space below the last content (the window is taller than the page)."""
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        im.crop((0, 0, im.width, min(im.height, box[3] + pad))).save(path, optimize=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        # Streamlit scrolls inside its own container, so use a tall window to render the whole tab.
        page = browser.new_page(viewport={"width": 1400, "height": 3400}, device_scale_factor=1)
        page.goto(URL, wait_until="networkidle")
        page.add_style_tag(content='[data-testid="stToolbar"], [data-testid="stDecoration"] {display: none !important;}')
        page.wait_for_selector("text=Find best price", timeout=120_000)

        # Tab 1: Amazon India (defaults: Men's Shoes, cost 450, 500 g)
        page.get_by_role("button", name="Find best price").first.click()
        page.wait_for_selector("text=Your profit", timeout=120_000)
        wait_idle(page)
        page.screenshot(path=str(OUT / "amazon_tab.png"), full_page=False)
        trim(OUT / "amazon_tab.png")

        # Tab 2: quick commerce (defaults: Snack Foods on Blinkit)
        page.get_by_role("tab", name="Quick commerce").click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Find best price").last.click()
        page.wait_for_selector("text=What matters most", timeout=120_000)
        wait_idle(page)
        page.screenshot(path=str(OUT / "quickcommerce_tab.png"), full_page=False)
        trim(OUT / "quickcommerce_tab.png")
        browser.close()
    for f in sorted(OUT.glob("*.png")):
        print(f"{f.name}: {f.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
