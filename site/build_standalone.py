"""Build site/index.html: artifact.html with data.json embedded, so it opens by double-click (file://).

artifact.html is the source (published as the artifact, which fetches data.json beside it). Browsers
block fetch() of local files, so the double-click copy needs the data inlined. Run after any change
to artifact.html or data.json:
    python build_standalone.py
"""
from pathlib import Path

here = Path(__file__).parent
html = (here / "artifact.html").read_text(encoding="utf-8")
data = (here / "data.json").read_text(encoding="utf-8").replace("</", "<\\/")
inject = f'<script>window.SITE_DATA = {data};</script>\n'
marker = '<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/'
assert marker in html, "d3 script tag not found"
html = html.replace(marker, inject + marker, 1)
if not html.lstrip().lower().startswith("<!doctype"):
    html = "<!doctype html>\n" + html
# the artifact wrapper adds a viewport meta; a file opened from disk needs its own for phones
html = html.replace('<meta charset="utf-8">',
                    '<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">', 1)
(here / "index.html").write_text(html, encoding="utf-8")
print(f"wrote index.html ({len(html) / 1024:.0f} KB)")
