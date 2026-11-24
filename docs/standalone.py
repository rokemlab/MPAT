#!/usr/bin/env python
"""One built docs page as a single, self-contained HTML file: its images, videos, stylesheets and
scripts inlined (data: URIs and inline tags), so it opens anywhere, e.g. sent on Slack.

    python docs/standalone.py docs/build/html/galerkin.html          # -> galerkin_standalone.html

Links to the docs' other pages stay as they were (they will not resolve outside the build).
Fonts referenced from the theme's stylesheets are left out (the page falls back to system fonts).
"""
import base64
import mimetypes
import re
import sys
from pathlib import Path

MIME = {".mp4": "video/mp4", ".webm": "video/webm", ".svg": "image/svg+xml", ".gif": "image/gif"}


def data_uri(f):
    mime = MIME.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"


def local(base, ref):
    """The file ``ref`` names relative to the page, or None (remote, anchor, missing)."""
    if re.match(r"^(?:[a-z]+:|//|#)", ref):
        return None
    f = (base / ref.split("#")[0].split("?")[0]).resolve()
    return f if f.is_file() else None


def main(page, out=None):
    page = Path(page)
    base, html = page.parent, page.read_text(encoding="utf-8")

    def stylesheet(m):
        f = local(base, m.group(1))
        if f is None:
            return m.group(0)
        css = re.sub(r"url\((['\"]?)(?!data:)[^)'\"]+\.(?:woff2?|ttf|eot|otf)[^)]*\1\)", "none",
                     f.read_text(encoding="utf-8", errors="replace"))
        return f"<style>\n{css}\n</style>"

    def script(m):
        f = local(base, m.group(2))
        if f is None:
            return m.group(0)
        js = f.read_text(encoding="utf-8", errors="replace").replace("</script", "<\\/script")
        return f"<script{m.group(1)}{m.group(3)}>{js}</script>"

    def media(m):
        f = local(base, m.group(3))
        return m.group(0) if f is None else f"{m.group(1)}{m.group(2)}{data_uri(f)}{m.group(2)}"

    html = re.sub(r'<link[^>]*rel="stylesheet"[^>]*href="([^"]+)"[^>]*/?>', stylesheet, html)
    html = re.sub(r'<link[^>]*href="([^"]+)"[^>]*rel="stylesheet"[^>]*/?>', stylesheet, html)
    html = re.sub(r'<script([^>]*?)\ssrc="([^"]+)"([^>]*)>\s*</script>', script, html)
    html = re.sub(r'(<(?:img|video|source|audio)\b[^>]*?\s(?:src|poster)=)(["\'])([^"\']+)\2', media, html)
    html = re.sub(r'(<(?:video)\b[^>]*?\sposter=)(["\'])([^"\']+)\2', media, html)   # poster after src
    html = re.sub(r'(<a\b[^>]*?\shref=)(["\'])([^"\']+\.(?:png|svg|gif|mp4|webm))\2', media, html)
    out = Path(out or page.with_name(page.stem + "_standalone.html").name)
    out.write_text(html, encoding="utf-8")
    left = sorted(set(re.findall(r'(?:src|poster)=["\'](?!data:|https?:|//)([^"\']+)', html)))
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB" + (f"; not found, left as links: {left}" if left else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
