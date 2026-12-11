"""Build README.html, a formatted, self-navigating version of README.md.

Usage (from the project root):

    python scripts/build_readme_html.py

README.md stays the single source of truth; run this after editing it. The HTML has a
side menu, rendered Mermaid diagrams (loaded from a CDN, so an internet connection is
needed for the diagrams), light/dark themes and the same relative links and images as
the Markdown, so it must stay in the project root.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import mistune

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "README.md", ROOT / "README.html"


def slugify(text: str, seen: dict) -> str:
    """GitHub-style heading anchor, so links written for GitHub work here too."""
    s = re.sub(r"<[^>]+>", "", text)
    s = html.unescape(s).strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    s = s.replace(" ", "-")
    n = seen.get(s, 0)
    seen[s] = n + 1
    return s if n == 0 else f"{s}-{n}"


def render(md_text: str) -> tuple[str, list]:
    md = mistune.create_markdown(escape=False, plugins=["table", "strikethrough", "url"])
    body = md(md_text)
    body = re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>',
                  r'<pre class="mermaid">\1</pre>', body, flags=re.S)
    seen, toc = {}, []
    first = re.search(r"<h1>(.*?)</h1>", body, flags=re.S)
    title_slug = [slugify(first.group(1), {}) if first else None]  # page title is not listed in the menu

    def add_id(m):
        level, inner = m.group(1), m.group(2)
        slug = slugify(inner, seen)
        if level in ("1", "2") and slug != title_slug[0]:
            toc.append((int(level), re.sub(r"<[^>]+>", "", inner), slug))
        return f'<h{level} id="{slug}"><a class="anchor" href="#{slug}">#</a>{inner}</h{level}>'

    body = re.sub(r"<h([1-4])>(.*?)</h\1>", add_id, body, flags=re.S)
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    return body, toc


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Metabolic Risk Clusters in NHANES 2021–2023 · README</title>
<script>
  (function () {
    var t = localStorage.getItem("readme-theme") ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = t;
  })();
</script>
<style>
  :root {
    --accent: #1E90FF; --accent-text: #1873cc; --bg: #ffffff; --surface: #f6f7f9; --surface-2: #eef0f3;
    --border: #e3e6ea; --text: #1c2430; --muted: #5f6b78; --code-bg: #f3f4f6;
  }
  [data-theme="dark"] {
    --accent: #1E90FF; --accent-text: #5aaeff; --bg: #121417; --surface: #1b1f24; --surface-2: #22272e;
    --border: #2b3038; --text: #e8eaed; --muted: #9aa4af; --code-bg: #1b1f24;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; scroll-padding-top: 72px; }
  body { margin: 0; background: var(--bg); color: var(--text);
    font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", "Source Sans 3", Roboto, Helvetica, Arial, sans-serif; }
  header.top { position: sticky; top: 0; z-index: 10; display: flex; align-items: center; gap: 12px;
    padding: 10px 24px; background: var(--bg); border-bottom: 1px solid var(--border); }
  header.top .mark { width: 30px; height: 30px; background: var(--accent); color: #fff; display: inline-flex;
    align-items: center; justify-content: center; flex: 0 0 auto; }
  header.top .name { font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  header.top .spacer { flex: 1; }
  header.top a.btn, header.top button { font: inherit; font-size: .88rem; color: var(--text); background: var(--surface);
    border: 1px solid var(--border); padding: 6px 12px; cursor: pointer; text-decoration: none; display: inline-flex;
    align-items: center; gap: 6px; }
  header.top button:hover, header.top a.btn:hover { border-color: var(--accent); }
  #menu-btn { display: none; }
  .layout { display: grid; grid-template-columns: 290px minmax(0, 1fr); }
  nav.toc { position: sticky; top: 51px; align-self: start; height: calc(100vh - 51px); overflow-y: auto;
    padding: 22px 18px 40px 24px; background: var(--surface); border-right: 1px solid var(--border); font-size: .9rem; }
  nav.toc .label { font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
    color: var(--muted); margin: 0 0 8px; }
  nav.toc a { display: block; color: var(--text); text-decoration: none; padding: 4px 8px; border-left: 2px solid transparent; }
  nav.toc a.l1 { font-weight: 700; margin-top: 14px; }
  nav.toc a.l2 { padding-left: 16px; color: var(--muted); }
  nav.toc a:hover { color: var(--accent-text); }
  nav.toc a.active { border-left-color: var(--accent); color: var(--accent-text); background: rgba(30,144,255,.08); }
  main { padding: 36px clamp(20px, 6vw, 72px) 80px; }
  article { max-width: 940px; margin: 0 auto; }
  h1, h2, h3, h4 { line-height: 1.25; position: relative; scroll-margin-top: 72px; }
  h1 { font-size: 2rem; margin: 2.4em 0 .6em; padding-top: .4em; border-top: 3px solid var(--accent); }
  article > h1:first-child { margin-top: 0; border-top: 0; padding-top: 0; font-size: 2.1rem; }
  h2 { font-size: 1.5rem; margin: 2.2em 0 .6em; padding-bottom: .3em; border-bottom: 1px solid var(--border); }
  h3 { font-size: 1.2rem; margin: 1.8em 0 .5em; }
  h4 { font-size: 1.02rem; margin: 1.4em 0 .4em; }
  .anchor { position: absolute; left: -1.1em; color: var(--muted); text-decoration: none; opacity: 0; font-weight: 400; }
  h1:hover .anchor, h2:hover .anchor, h3:hover .anchor, h4:hover .anchor { opacity: 1; }
  a { color: var(--accent-text); }
  p, li { max-width: 80ch; }
  hr { border: 0; border-top: 1px solid var(--border); margin: 2.4em 0; }
  blockquote { margin: 1.2em 0; padding: 12px 18px; border-left: 4px solid var(--accent); background: var(--surface); }
  blockquote p { margin: .3em 0; }
  code { font: .86em/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--code-bg);
    padding: 1px 5px; border: 1px solid var(--border); }
  pre { background: var(--code-bg); border: 1px solid var(--border); padding: 14px 16px; overflow-x: auto; }
  pre code { background: none; border: 0; padding: 0; }
  pre.mermaid { background: var(--surface); text-align: center; padding: 18px; white-space: pre;
    font: 15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  thead tr:has(> th:empty:first-child):has(> th:empty:last-child) { display: none; }
  .table-wrap { overflow-x: auto; margin: 1em 0 1.4em; }
  table { border-collapse: collapse; width: 100%; font-size: .92rem; }
  th, td { border: 1px solid var(--border); padding: 7px 11px; text-align: left; vertical-align: top; }
  th { background: var(--surface-2); font-weight: 650; }
  tr:nth-child(even) td { background: var(--surface); }
  img { max-width: 100%; height: auto; border: 1px solid var(--border); background: #fff; }
  td img { display: block; }
  em { color: var(--muted); }
  footer { margin-top: 60px; padding-top: 14px; border-top: 1px solid var(--border); color: var(--muted); font-size: .85rem; }
  @media (max-width: 980px) {
    .layout { grid-template-columns: 1fr; }
    #menu-btn { display: inline-flex; }
    nav.toc { display: none; position: fixed; top: 51px; left: 0; right: 0; bottom: 0; z-index: 9; height: auto; }
    nav.toc.open { display: block; }
    .anchor { display: none; }
  }
</style>
</head>
<body>
<header class="top">
  <button id="menu-btn" aria-label="Show contents">&#9776; Contents</button>
  <span class="mark" aria-hidden="true">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"
      stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg></span>
  <span class="name">Metabolic Risk Clusters · NHANES 2021–2023</span>
  <span class="spacer"></span>
  <a class="btn" href="https://nhanes-metabolic-risk.streamlit.app" target="_blank" rel="noopener">Live app</a>
  <button id="theme-btn" aria-label="Switch theme"></button>
</header>
<div class="layout">
  <nav class="toc" id="toc"><p class="label">Contents</p>__TOC__</nav>
  <main><article>__BODY__
  <footer>Generated from README.md by <code>scripts/build_readme_html.py</code>. Educational project, not medical advice.</footer>
  </article></main>
</div>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>
  var theme = document.documentElement.dataset.theme;
  var btn = document.getElementById("theme-btn");
  btn.textContent = theme === "dark" ? "\\u2600 Light" : "\\u263E Dark";
  btn.onclick = function () {
    localStorage.setItem("readme-theme", theme === "dark" ? "light" : "dark");
    location.reload();
  };
  if (window.mermaid) {
    mermaid.initialize({ startOnLoad: true, securityLevel: "loose", theme: theme === "dark" ? "dark" : "default",
      themeVariables: { fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif', fontSize: "15px", primaryColor: theme === "dark" ? "#1b2a3a" : "#e8f3ff",
        primaryBorderColor: "#1E90FF", lineColor: theme === "dark" ? "#9aa4af" : "#5f6b78" } });
  }
  var toc = document.getElementById("toc");
  document.getElementById("menu-btn").onclick = function () { toc.classList.toggle("open"); };
  toc.addEventListener("click", function (e) { if (e.target.tagName === "A") toc.classList.remove("open"); });
  var links = [].slice.call(toc.querySelectorAll("a"));
  var targets = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
  function onScroll() {
    var y = window.scrollY + 90, idx = 0;
    targets.forEach(function (t, i) { if (t && t.offsetTop <= y) idx = i; });
    links.forEach(function (a, i) { a.classList.toggle("active", i === idx); });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
</script>
</body>
</html>
"""


def main() -> None:
    body, toc = render(SRC.read_text(encoding="utf-8"))
    toc_html = "".join(f'<a class="l{lvl}" href="#{slug}">{html.escape(text)}</a>'
                       for lvl, text, slug in toc if text.strip())
    OUT.write_text(TEMPLATE.replace("__TOC__", toc_html).replace("__BODY__", body), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(toc)} menu entries)")


if __name__ == "__main__":
    main()
