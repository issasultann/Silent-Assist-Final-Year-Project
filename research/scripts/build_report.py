"""Build docs/report/SilentAssist-CL-report.{html,pdf} from the Markdown source. Offline, no installs.

  .venv/Scripts/python.exe scripts/build_report.py [--pdf]

The HTML is self-contained (figures embedded as data URIs). --pdf prints it with a local headless
Microsoft Edge or Chrome (no network). The Markdown file stays the source of truth.
Supported Markdown subset: #-headings, paragraphs, **bold**, *italic*, `code`, [links](url),
![images](path), pipe tables, - / 1. lists, > quotes, --- rules, ``` code fences, $...$ is left as-is.
"""
import argparse
import base64
import html
import os
import re
import subprocess

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "docs", "report", "SilentAssist-CL-report.md")

CSS = """
:root{--ink:#191919;--ink2:#555;--rule:#d9d9d9;--accent:#257de0;--bg:#fff;--zebra:#f7f9fc}
*{box-sizing:border-box}
body{font-family:Georgia,'Times New Roman',serif;color:var(--ink);background:var(--bg);max-width:900px;margin:32px auto;
padding:0 28px;line-height:1.5;font-size:15px}
h1{font-family:Segoe UI,Arial,sans-serif;font-size:26px;line-height:1.25;margin:8px 0 6px}
h2{font-family:Segoe UI,Arial,sans-serif;font-size:19px;border-bottom:1px solid var(--rule);padding-bottom:4px;margin-top:30px}
h3{font-family:Segoe UI,Arial,sans-serif;font-size:16px;margin-top:22px}
h4{font-family:Segoe UI,Arial,sans-serif;font-size:14px;margin-top:16px}
p,li{text-align:justify}
code{font-family:Consolas,monospace;font-size:12.5px;background:#f3f3f3;padding:1px 4px;border-radius:3px}
pre{background:#f6f6f6;border:1px solid #e3e3e3;padding:10px;overflow-x:auto;font-size:12px;line-height:1.35}
pre code{background:none;padding:0}
table{border-collapse:collapse;margin:10px 0 16px;font-family:Segoe UI,Arial,sans-serif;font-size:12px;width:100%}
th,td{border:1px solid var(--rule);padding:4px 6px;text-align:left;vertical-align:top}
th{background:#eef3fa}
tr:nth-child(even) td{background:var(--zebra)}
td:not(:first-child),th:not(:first-child){font-variant-numeric:tabular-nums}
img{max-width:100%;display:block;margin:10px auto 4px}
blockquote{border-left:3px solid var(--accent);margin:12px 0;padding:4px 14px;color:var(--ink2);background:#f8fbff}
hr{border:none;border-top:1px solid var(--rule);margin:24px 0}
a{color:var(--accent)}
.caption{font-size:12.5px;color:var(--ink2);text-align:center;margin-bottom:16px}
@media print{body{margin:0 auto;font-size:12.5px;max-width:none}h2{break-after:avoid}table,img,pre{break-inside:avoid}}
"""


def inline(t, base):
    out, i = [], 0
    for m in re.finditer(r"`([^`]+)`", t):                 # protect code spans first
        out.append(_fmt(t[i:m.start()], base))
        out.append("<code>" + html.escape(m.group(1)) + "</code>")
        i = m.end()
    out.append(_fmt(t[i:], base))
    return "".join(out)


def _fmt(t, base):
    t = html.escape(t, quote=False)

    def img(m):
        path = os.path.normpath(os.path.join(base, m.group(2)))
        data = base64.b64encode(open(path, "rb").read()).decode()
        return f'<img alt="{m.group(1)}" src="data:image/png;base64,{data}">'
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", img, t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", t)
    return t


def convert(md, base):
    lines, out, i = md.splitlines(), [], 0
    para = []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para), base) + "</p>")
            para.clear()
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush()
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(lines[j])
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
            i = j + 1
            continue
        if not s:
            flush()
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            n = len(m.group(1))
            ident = re.sub(r"[^a-z0-9]+", "-", m.group(2).lower()).strip("-")
            out.append(f'<h{n} id="{ident}">' + inline(m.group(2), base) + f"</h{n}>")
            i += 1
            continue
        if s == "---":
            flush()
            out.append("<hr>")
            i += 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            flush()
            hdr = [c.strip() for c in s.strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c, base)}</th>" for c in hdr) + "</tr></thead><tbody>"]
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{inline(c, base)}</td>" for c in r) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
            i = j
            continue
        if re.match(r"^(-|\d+\.)\s+", s):
            flush()
            ordered = bool(re.match(r"^\d+\.", s))
            tag = "ol" if ordered else "ul"
            items = []                     # [html, [nested html], nested_is_ordered]
            j = i
            while j < len(lines) and re.match(r"^\s*(-|\d+\.)\s+", lines[j]):
                line = lines[j]
                indent = len(line) - len(line.lstrip(" "))
                txt = re.sub(r"^\s*(-|\d+\.)\s+", "", line)
                k = j + 1
                while k < len(lines) and lines[k].startswith("  ") and lines[k].strip() and \
                        not re.match(r"^\s*(-|\d+\.)\s+", lines[k]):
                    txt += " " + lines[k].strip()
                    k += 1
                if indent >= 2 and items:      # one level of nesting
                    items[-1][1].append(inline(txt, base))
                    items[-1][2] = bool(re.match(r"^\s*\d+\.", line))
                else:
                    items.append([inline(txt, base), [], False])
                j = k
            html_items = []
            for t, sub, sub_ord in items:
                st = "ol" if sub_ord else "ul"
                subh = (f"<{st}>" + "".join(f"<li>{x}</li>" for x in sub) + f"</{st}>") if sub else ""
                html_items.append(f"<li>{t}{subh}</li>")
            out.append(f"<{tag}>" + "".join(html_items) + f"</{tag}>")
            i = j
            continue
        if s.startswith(">"):
            flush()
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            out.append("<blockquote>" + inline(" ".join(buf), base) + "</blockquote>")
            continue
        if s.startswith("*Figure") or s.startswith("*Table"):
            flush()
            out.append('<div class="caption">' + inline(s.strip("*"), base) + "</div>")
            i += 1
            continue
        para.append(s)
        i += 1
    flush()
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    a.src = os.path.abspath(a.src)            # a relative path would make an invalid file:/// URL
    md = open(a.src, encoding="utf-8").read()
    base = os.path.dirname(a.src)
    title = re.search(r"^#\s+(.*)$", md, re.M).group(1)
    body = convert(md, base)
    doc = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
           f"<body>{body}</body></html>")
    out_html = os.path.splitext(a.src)[0] + ".html"
    open(out_html, "w", encoding="utf-8").write(doc)
    print("html ->", out_html, f"({os.path.getsize(out_html) // 1024} KB)")
    if a.pdf:
        out_pdf = os.path.splitext(a.src)[0] + ".pdf"
        for exe in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
            if os.path.exists(exe):
                url = "file:///" + out_html.replace("\\", "/")
                t0 = os.path.getmtime(out_pdf) if os.path.exists(out_pdf) else -1.0
                subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                                f"--print-to-pdf={out_pdf}", url], check=False, timeout=180,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(out_pdf) and os.path.getmtime(out_pdf) > t0:   # really (re)written
                    print("pdf  ->", out_pdf, f"({os.path.getsize(out_pdf) // 1024} KB)")
                    break
        else:
            print("pdf  -> NOT written (no browser printed it); the old PDF, if any, is unchanged")


if __name__ == "__main__":
    main()
