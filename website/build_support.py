#!/usr/bin/env python3
"""Build-time helpers for the FunGen-xQTL Jupyter Book site.

Jupyter Book 2 (MyST) builds straight from the repository layout: the TOC in
myst.yml points at notebooks where they live, MyST derives a flat page slug from
each basename (code/SoS/reference_data/reference_data.ipynb -> /reference-data/)
and resolves relative links and images itself. Nothing needs staging or
rewriting, so this script covers only the four things MyST does not do:

  --stage-widget  The workflow builder is a self-contained HTML widget. MyST
                  renders a {raw} html block as escaped text and strips <style>
                  and <script> from page content, so the widget cannot live on a
                  book page. This writes a slimmed copy of its notebook (widget
                  replaced by a link) for the TOC to point at.
  --widget        Write the widget itself as a standalone page, extracted from
                  the same notebook so the two cannot drift.
  --redirects     Jupyter Book 1 published /<basename>.html and older builds
                  published /code/.../<name>.html. MyST publishes /<slug>/, so
                  emit redirect stubs for both legacy forms. Slugs are read back
                  from MyST's own build output rather than recomputed.
  --site-url      MyST's static build does not know where the site is served,
                  so sitemap.xml, robots.txt and each page's site config name the
                  placeholder host http://pre.render. Replace it with the real
                  address (sitemap entries also gain the base path).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from pathlib import Path

import nbformat
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "code" / "SoS"
CONFIG = REPO_ROOT / "myst.yml"

RAW_HTML_BLOCK_RE = re.compile(r"^(`{3,})\{raw\}[ \t]+html[ \t]*\n(.*?)\n\1[ \t]*$", re.S | re.M)

WIDGET_NOTEBOOK = SOURCE_ROOT / "xqtl_protocol_workflow_builder.ipynb"
WIDGET_PAGE = "xqtl_protocol_workflow_builder.html"
STAGED_WIDGET = REPO_ROOT / "website" / "_generated" / "xqtl_protocol_workflow_builder.ipynb"
WIDGET_PREFIX = (
    '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
    "<title>xQTL Analysis Workflow Builder</title>"
    '<meta name="description" content="See how an xQTL analysis fits together, try it on the example data, then '
    'get the FunGen-xQTL protocol commands for your own study, in order, to copy or download.">'
    '<link rel="canonical" href="https://statfungen.github.io/xqtl-protocol/xqtl_protocol_workflow_builder.html">'
    '<meta property="og:type" content="website"><meta property="og:site_name" content="FunGen-xQTL Protocol">'
    '<meta property="og:title" content="xQTL Analysis Workflow Builder">'
    '<meta property="og:description" content="Choose a molecular phenotype and an analysis goal to get the '
    'FunGen-xQTL protocol modules, in order, with example commands.">'
    '<meta property="og:url" content="https://statfungen.github.io/xqtl-protocol/xqtl_protocol_workflow_builder.html">'
    '<meta name="twitter:card" content="summary">'
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700'
    '&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">'
    "<style>body{margin:0;padding:24px 16px;background:#fff;color:#202b35}</style></head><body>\n"
)
WIDGET_SUFFIX = "</body></html>\n"
# Absolute: MyST would otherwise prepend BASE_URL to a root-relative path, or
# content-hash anything it can resolve as a local asset.
# XQTL_SITE_URL lets a fork build a preview (e.g. https://<user>.github.io/xqtl-protocol)
SITE_URL = os.environ.get("XQTL_SITE_URL", "https://statfungen.github.io/xqtl-protocol").rstrip("/")
WIDGET_URL = f"{SITE_URL}/{WIDGET_PAGE}"
# The book page shows the builder in place, at full width. MyST does not execute scripts inside
# raw HTML, so the page uses MyST's anywidget directive: an ES module that renders the builder
# into the page (inside a shadow root, which keeps the theme's styles and the builder's apart).
WIDGET_MODULE = "xqtl_builder_widget.mjs"
# Written next to the staged notebook before the MyST build, so MyST bundles it as a local file
# (a URL would be fetched at build time, before the module is published).
STAGED_MODULE = STAGED_WIDGET.parent / WIDGET_MODULE
WIDGET_EMBED = (
    f":::{{anywidget}} {WIDGET_MODULE}\n"
    ":class: fx-builder\n"
    ":::\n\n"
    f"[Open the builder in its own window ↗]({WIDGET_URL})\n"
)
SCRIPT_RE = re.compile(r"<script>\s*(.*?)\s*</script>\s*", re.S)


def toc_entries():
    """Yield every (file, path) pair in the myst.yml table of contents."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    def walk(items):
        for item in items:
            if "file" in item:
                yield item["file"]
            yield from walk(item.get("children", []))

    return list(walk(config["project"]["toc"]))


def toc_notebooks():
    return [f for f in toc_entries() if f.endswith(".ipynb")]


# --------------------------------------------------------------------------- #
# Workflow builder widget
# --------------------------------------------------------------------------- #


def _markdown_cells(notebook):
    return [c for c in notebook.cells if c.cell_type == "markdown"]


def extract_widget_html():
    """Return the standalone builder page, built from its notebook."""
    notebook = nbformat.read(WIDGET_NOTEBOOK, as_version=4)
    blocks = []
    for cell in _markdown_cells(notebook):
        blocks += [m.group(2) for m in RAW_HTML_BLOCK_RE.finditer(cell.source)]
    if len(blocks) != 1:
        raise SystemExit(
            f"Expected exactly one ```{{raw}} html block in {WIDGET_NOTEBOOK.name}, found {len(blocks)}."
        )
    return WIDGET_PREFIX + blocks[0] + "\n" + WIDGET_SUFFIX


def widget_module():
    """The builder as an ES module for MyST's anywidget directive: markup, data and styles go in
    as one HTML string; page.js runs with XQB_ROOT set to the shadow root it renders into."""
    notebook = nbformat.read(WIDGET_NOTEBOOK, as_version=4)
    block = next(m.group(2) for c in _markdown_cells(notebook) for m in RAW_HTML_BLOCK_RE.finditer(c.source))
    scripts = SCRIPT_RE.findall(block)
    if not scripts:
        raise SystemExit("No builder script found in the widget block.")
    markup = SCRIPT_RE.sub("", block)
    return (
        "// Generated by website/build_support.py from the builder notebook. Do not edit.\n"
        f"const HTML = {json.dumps(markup)};\n"
        "export default {\n"
        "  render({ el }) {\n"
        "    const wrap = document.createElement('div');\n"
        "    wrap.className = 'xq-widget';\n"
        "    wrap.innerHTML = HTML;\n"
        "    el.appendChild(wrap);\n"
        "    const XQB_ROOT = el.getRootNode();\n"
        f"{scripts[-1]}\n"
        "  },\n"
        "};\n"
    )


def stage_widget_notebook():
    """Write the book-page copy of the builder notebook: widget shown in a frame."""
    notebook = nbformat.read(WIDGET_NOTEBOOK, as_version=4)
    replaced = 0
    for cell in _markdown_cells(notebook):
        cell.source, count = RAW_HTML_BLOCK_RE.subn(lambda _: WIDGET_EMBED, cell.source)
        if count:
            # the builder's headings live inside the widget, so the page outline would be empty;
            # hiding it lets the builder use the outline's column too (see fungen.css)
            cell.source = "---\nsite:\n  hide_outline: true\n---\n" + cell.source
        replaced += count
    if replaced != 1:
        raise SystemExit(f"Expected to replace exactly one widget block, replaced {replaced}.")
    STAGED_WIDGET.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, STAGED_WIDGET)
    module = widget_module()
    rev = protocol_revision()
    if rev:
        module = module.replace(REVISION_PLACEHOLDER, rev)
    STAGED_MODULE.write_text(module, encoding="utf-8")
    print(f"Staged book page {STAGED_WIDGET.relative_to(REPO_ROOT)} and {STAGED_MODULE.relative_to(REPO_ROOT)}")


REVISION_PLACEHOLDER = "__XQTL_PROTOCOL_REV__"


def protocol_revision():
    """The commit the site is built from: GITHUB_SHA in CI, else the local checkout."""
    rev = os.environ.get("GITHUB_SHA", "").strip()
    if not rev:
        try:
            import subprocess
            rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                 text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            rev = ""
    return rev if re.fullmatch(r"[0-9a-f]{7,40}", rev) else ""


def write_widget(html_root: Path):
    """Write the deployed builder page, stamped with the Protocol revision so exported
    routes record which version of the commands they came from. The committed copy
    keeps the placeholder, so it stays identical to the notebook."""
    target = html_root / WIDGET_PAGE
    target.parent.mkdir(parents=True, exist_ok=True)
    page = extract_widget_html()
    rev = protocol_revision()
    if rev:
        page = page.replace(REVISION_PLACEHOLDER, rev)
    target.write_text(page, encoding="utf-8")
    print(f"Wrote standalone {WIDGET_PAGE} ({target.stat().st_size} bytes) under {html_root}")



# --------------------------------------------------------------------------- #
# Legacy URL redirects
# --------------------------------------------------------------------------- #


def published_slugs(html_root: Path):
    """Map source path -> published slug, read from MyST's own build output."""
    slugs = {}
    for page in sorted(html_root.glob("*.json")):
        try:
            data = json.loads(page.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if "slug" in data and "location" in data:
            slugs[data["location"].lstrip("/")] = data["slug"]
    if not slugs:
        raise SystemExit(f"No MyST page manifests found under {html_root}; run the build first.")
    return slugs


def redirect_document(target: str):
    escaped = html.escape(target, quote=True)
    js_target = json.dumps(target)
    return (
        "<!doctype html>\n"
        '<meta charset="utf-8">\n'
        "<title>Redirecting...</title>\n"
        f'<meta http-equiv="refresh" content="0; url={escaped}">\n'
        f'<link rel="canonical" href="{escaped}">\n'
        f"<script>location.replace({js_target});</script>\n"
        f'<p>Redirecting to <a href="{escaped}">{escaped}</a>.</p>\n'
    )


def write_redirect(path: Path, target: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(target, path.parent).replace(os.sep, "/")
    path.write_text(redirect_document(rel_target), encoding="utf-8")


def write_redirects(html_root: Path):
    slugs = published_slugs(html_root)
    missing = [f for f in toc_notebooks() if f not in slugs]
    if missing:
        raise SystemExit(
            "These TOC notebooks were not published (basename collision after "
            "slugification?):\n  " + "\n  ".join(missing)
        )

    count = 0
    for source, slug in sorted(slugs.items()):
        path = Path(source)
        if path.suffix != ".ipynb":
            continue  # README.md and website/about.md have no notebook URLs
        is_widget = path.name == WIDGET_NOTEBOOK.name
        target = html_root / (WIDGET_PAGE if is_widget else f"{slug}/index.html")

        old_paths = []
        if not is_widget:
            # Jupyter Book 1 published /<basename>.html.
            old_paths.append(html_root / f"{path.stem}.html")
        # The builder page is generated elsewhere; its legacy URLs follow the
        # notebook it is generated from.
        source = WIDGET_NOTEBOOK.relative_to(REPO_ROOT) if is_widget else path
        try:
            rel = source.relative_to("code/SoS").with_suffix(".html")
        except ValueError:
            rel = None  # generated pages have no repository-relative legacy URL
        if rel is not None:
            old_paths += [html_root / prefix / rel for prefix in ("code", "code/SoS")]

        for old in old_paths:
            write_redirect(old, target)
            count += 1

    # The contributors list moved into the About page.
    about = slugs.get("website/about.md")
    if about and not (html_root / "contributors" / "index.html").exists():
        write_redirect(html_root / "contributors" / "index.html", html_root / about / "index.html")
        count += 1
    print(f"Wrote {count} compatibility redirects under {html_root}")


# --------------------------------------------------------------------------- #
# Site address in sitemap.xml, robots.txt and page configs
# --------------------------------------------------------------------------- #

PLACEHOLDER_HOST = "http://pre.render"


def write_site_url(html_root: Path, site_url: str):
    """Replace MyST's placeholder host with the address the site is served from.

    sitemap.xml and robots.txt get the full address (host and base path, e.g.
    https://statfungen.github.io/xqtl-protocol); the site config embedded in each
    HTML page holds only the host, as MyST adds the base path itself."""
    site_url = site_url.rstrip("/")
    host = re.match(r"https?://[^/]+", site_url)
    if host is None:
        raise SystemExit(f"--site-url needs a full address such as https://example.org/path, not {site_url}")
    host = host.group(0)
    count = 0
    for name in ("sitemap.xml", "robots.txt"):
        path = html_root / name
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if PLACEHOLDER_HOST in text:
                path.write_text(text.replace(PLACEHOLDER_HOST, site_url), encoding="utf-8")
                count += 1
    for path in html_root.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        if PLACEHOLDER_HOST in text:
            path.write_text(text.replace(PLACEHOLDER_HOST, host), encoding="utf-8")
            count += 1
    print(f"Replaced {PLACEHOLDER_HOST} with {site_url} in {count} files under {html_root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage-widget", action="store_true",
                        help="write the slimmed builder notebook the TOC points at")
    parser.add_argument("--widget", type=Path, metavar="HTML_ROOT",
                        help="write the standalone builder page into a built site")
    parser.add_argument("--widget-file", type=Path,
                        help="write the standalone builder page to this path (refreshes the committed copy)")
    parser.add_argument("--redirects", type=Path, metavar="HTML_ROOT",
                        help="write legacy-URL redirect stubs into a built site")
    parser.add_argument("--site-url", nargs=2, metavar=("HTML_ROOT", "URL"),
                        help="replace MyST's placeholder host with URL in a built site's sitemap, robots.txt and pages")
    args = parser.parse_args(argv)

    if not any([args.stage_widget, args.widget, args.widget_file, args.redirects, args.site_url]):
        parser.error("provide --stage-widget, --widget, --widget-file, --redirects or --site-url")
    if args.stage_widget:
        stage_widget_notebook()
    if args.widget:
        write_widget(args.widget)
    if args.widget_file:
        args.widget_file.write_text(extract_widget_html(), encoding="utf-8")
        print(f"Wrote {args.widget_file}")
    if args.redirects:
        write_redirects(args.redirects)
    if args.site_url:
        write_site_url(Path(args.site_url[0]), args.site_url[1])


if __name__ == "__main__":
    main()
