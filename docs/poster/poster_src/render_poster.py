import os
import subprocess
from pathlib import Path
from PIL import Image
from pypdf import PdfReader
from playwright.sync_api import sync_playwright

ROOT = Path(r"d:\grind fyp")
SRC_HTML = ROOT / "poster_src" / "poster.html"
OUT_PDF = ROOT / "FYPPoster-F26-192-GRIND-Redesigned.pdf"
OUT_JPG = ROOT / "FYPPoster-F26-192-GRIND-Redesigned.jpg"
SCRATCH_DIR = Path(
    r"C:\Users\USER\.gemini\antigravity\brain\e01eee7c-80ef-409e-b149-1a12de89110f\scratch"
)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    file_url = SRC_HTML.as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 2160, "height": 3312}, device_scale_factor=1)
        page.goto(file_url, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        # Wait slightly for font layout settle
        page.wait_for_timeout(500)

        metrics = page.evaluate(
            """() => {
                const doc = document.documentElement;
                const poster = document.querySelector('.poster');
                const main = document.querySelector('.main');
                const footer = document.querySelector('.footer');
                const fontsLoaded = [];
                document.fonts.forEach(f => {
                    if (f.status === 'loaded') fontsLoaded.push(`${f.family}:${f.weight}`);
                });
                return {
                    scrollWidth: doc.scrollWidth,
                    scrollHeight: doc.scrollHeight,
                    clientWidth: doc.clientWidth,
                    clientHeight: doc.clientHeight,
                    posterRect: poster.getBoundingClientRect(),
                    mainRect: main.getBoundingClientRect(),
                    footerRect: footer.getBoundingClientRect(),
                    fontsLoaded: Array.from(new Set(fontsLoaded))
                };
            }"""
        )
        print("DOM Metrics:", metrics)

        page.pdf(
            path=str(OUT_PDF),
            width="22.5in",
            height="34.5in",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            page_ranges="1",
        )
        browser.close()

    # Verify PDF dimensions
    reader = PdfReader(str(OUT_PDF))
    num_pages = len(reader.pages)
    pg = reader.pages[0]
    w_in = float(pg.mediabox.width) / 72.0
    h_in = float(pg.mediabox.height) / 72.0
    print(f"PDF verified: {num_pages} page(s), {w_in:.2f} in x {h_in:.2f} in")
    assert num_pages == 1, f"Expected 1 page, got {num_pages}"
    assert abs(w_in - 22.5) < 0.02 and abs(h_in - 34.5) < 0.02, f"Unexpected dimensions: {w_in}x{h_in}"

    # Render 300 DPI JPEG via pdftoppm
    jpg_prefix = SCRATCH_DIR / "render_300dpi"
    subprocess.run(
        [
            "pdftoppm",
            "-jpeg",
            "-r",
            "300",
            "-singlefile",
            "-jpegopt",
            "quality=95",
            str(OUT_PDF),
            str(jpg_prefix),
        ],
        check=True,
    )
    rendered_jpg = Path(f"{jpg_prefix}.jpg")
    im = Image.open(rendered_jpg)
    print(f"300 DPI JPEG size: {im.size}, mode: {im.mode}")
    # Embed explicit 300 DPI metadata and save to final target
    im.save(OUT_JPG, "JPEG", quality=95, dpi=(300, 300), subsampling=0)
    print(f"Saved final JPEG: {OUT_JPG} ({OUT_JPG.stat().st_size} bytes)")

    # Create 100 DPI preview PNG + zoomed crops for visual inspection
    preview_prefix = SCRATCH_DIR / "preview_full"
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "100",
            "-singlefile",
            str(OUT_PDF),
            str(preview_prefix),
        ],
        check=True,
    )
    full_png = Path(f"{preview_prefix}.png")
    pim = Image.open(full_png)
    pw, ph = pim.size
    print(f"Preview PNG size: {pw}x{ph}")

    # Zoomed crops (Header+Problem, Architecture, Middle Split, Results+Timeline+Footer)
    crops = {
        "crop_header.png": (0, 0, pw, int(ph * 0.28)),
        "crop_arch.png": (0, int(ph * 0.26), pw, int(ph * 0.54)),
        "crop_middle.png": (0, int(ph * 0.52), pw, int(ph * 0.74)),
        "crop_bottom.png": (0, int(ph * 0.72), pw, ph),
    }
    for name, box in crops.items():
        pim.crop(box).save(SCRATCH_DIR / name)
    print("Crops saved to", SCRATCH_DIR)


if __name__ == "__main__":
    main()
