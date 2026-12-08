"""Convert the research report's Markdown tables into LaTeX table bodies for the FYP report.

  .venv/Scripts/python.exe scripts/report_tables_tex.py [--src ../docs/report/SilentAssist-CL-report.md]
      [--out ../docs/report/latex/tables]

Why: every number in the LaTeX report must be the number in the checked Markdown report, so the
tables are converted by script instead of being retyped. Output, one file per table:
  md_<id>.tex  for "*Table <id>. ...*" tables (e.g. md_2b.tex), and
  form10.tex, form10_bank.tex, form11.tex, form12.tex, form13.tex, form13_sign.tex for Appendix B.
Each file holds only an xltabular (long tables) or tabularx body; captions and labels are written
in the chapter files. Cross-references inside cells that point at the Markdown report's own numbering
(e.g. "§6.3", "Table 2b") are rewritten through REF_MAP when the target exists in the LaTeX report.
"""
import argparse
import os
import re

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.normpath(os.path.join(RESEARCH, ".."))

UNI = {"−": r"$-$", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "≈": r"$\approx$", "⊕": r"$\oplus$",
       "λ": r"$\lambda$", "η": r"$\eta$", "ε": r"$\varepsilon$", "τ": r"$\tau$", "Δ": r"$\Delta$", "×": r"$\times$",
       "≥": r"$\geq$", "≤": r"$\leq$", "†": r"\textsuperscript{\textdagger}", "‡": r"\textsuperscript{\textdaggerdbl}",
       "·": r"$\cdot$", "±": r"$\pm$", "≠": r"$\neq$", "µ": r"$\mu$", "½": r"$\frac{1}{2}$", "∪": r"$\cup$",
       "∈": r"$\in$", "Σ": r"$\Sigma$", "↓": r"$\downarrow$", "“": "``", "”": "''", "‘": "`", "’": "'",
       "–": "--", "—": "---", "…": r"\ldots{}", "⁻": r"$^{-}$", "°": r"\textdegree{}", "✓": r"$\checkmark$",
       "✕": r"$\times$", "⚑": "", "≥ ": r"$\geq$ ", "\u00a0": "~", "ü": r"\"u", "é": r"\'e", "á": r"\'a", "ö": r"\"o",
       "ê": r"\^e", "ä": r"\"a", "ç": r"\c{c}", "§": r"\S{}", "↔": r"$\leftrightarrow$"}
SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
           "_": r"\_", "^": r"\^{}", "~": r"\textasciitilde{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def esc(t):
    out = []
    for ch in t:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in UNI:
            out.append(UNI[ch])
        elif ord(ch) > 127:
            raise ValueError(f"unmapped character {ch!r} (U+{ord(ch):04X}) in: {t[:80]}")
        else:
            out.append(ch)
    return "".join(out)


def code(t):
    """Inline code: typewriter, breakable after / _ - ."""
    s = esc(t)
    for a in (r"\_", "/", "-", "."):
        s = s.replace(a, a + r"\allowbreak{}")
    return r"\texttt{" + s + "}"


def inline(t, refmap):
    parts, i = [], 0
    for m in re.finditer(r"`([^`]+)`", t):
        parts.append(fmt(t[i:m.start()], refmap))
        parts.append(code(m.group(1)))
        i = m.end()
    parts.append(fmt(t[i:], refmap))
    return "".join(parts)


CITE = re.compile(r"\[((?:[A-Z][A-Za-z]+\d{2}[a-z]?)(?:;\s*[A-Z][A-Za-z]+\d{2}[a-z]?)*)\]")


def fmt(t, refmap):
    for k in sorted(refmap, key=len, reverse=True):          # longest first: "Tables 2b-2c" before "Table 2b"
        t = t.replace(k, "\x00" + refmap[k] + "\x01")
    # citation keys of the Markdown report, e.g. [Altaheri22] or [Ferrez08; Chavarriaga14] -> \cite{...}
    t = CITE.sub(lambda m: "\x00" + r"\cite{" + ",".join(k.strip() for k in m.group(1).split(";")) + "}" + "\x01", t)
    links = []

    def link(m):
        links.append((m.group(1), m.group(2)))
        return f"\x02{len(links) - 1}\x03"
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, t)
    keep = re.split(r"(\x00.*?\x01|\x02\d+\x03)", t)
    out = []
    for k in keep:
        if k.startswith("\x00"):
            out.append(k[1:-1])
        elif k.startswith("\x02"):
            txt, url = links[int(k[1:-1])]
            out.append(r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + esc(txt) + "}")
        else:
            out.append(esc(k))
    s = "".join(out)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![*\w])\*([^*]+?)\*(?![*\w])", r"\\textit{\1}", s)
    return s


def parse(md):
    """Yield (key, header, rows) for every pipe table, keyed by its caption or form heading."""
    lines = md.splitlines()
    i, heading, form_count = 0, "", {}
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("### "):
            heading = ln[4:]
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            hdr = [c.strip() for c in ln.strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            key = None
            for back in range(1, 5):
                m = re.match(r"^\*Table ([0-9]+[a-z]?)\.", lines[i - back].strip()) if i - back >= 0 else None
                if m:
                    key = "md_" + m.group(1)
                    break
            if key is None:
                fm = re.match(r"Form (\d+)", heading)
                if fm:
                    n = fm.group(1)
                    form_count[n] = form_count.get(n, 0) + 1
                    key = f"form{n}" + {1: "", 2: "_2", 3: "_3"}[form_count[n]]
            if key:
                yield key, hdr, rows
            i = j
            continue
        i += 1


def colspec(hdr, rows, widths=None):
    n = len(hdr)
    if widths:
        return "".join(widths)
    spec = []
    for c in range(n):
        cells = [hdr[c]] + [r[c] if c < len(r) else "" for r in rows]
        plain = [re.sub(r"[*`]", "", x) for x in cells]
        mx = max(len(x) for x in plain)
        spec.append(r">{\raggedright\arraybackslash}X" if mx > 16 else "c")
    if "X" not in "".join(spec):
        spec[0] = r">{\raggedright\arraybackslash}X"
    return "".join(spec)


def render(hdr, rows, refmap, long=False, widths=None):
    spec = colspec(hdr, rows, widths)
    env = "xltabular" if long else "tabularx"
    out = [r"\begin{" + env + r"}{\linewidth}{@{}" + spec + r"@{}}", r"\toprule",
           " & ".join(r"\textbf{" + inline(h, refmap) + "}" for h in hdr) + r" \\", r"\midrule"]
    if long:
        out += [r"\endfirsthead", r"\toprule",
                " & ".join(r"\textbf{" + inline(h, refmap) + "}" for h in hdr) + r" \\", r"\midrule", r"\endhead",
                r"\midrule \multicolumn{" + str(len(hdr)) + r"}{r}{\textit{continued on the next page}} \\", r"\endfoot",
                r"\bottomrule", r"\endlastfoot"]
    for r in rows:
        r = r + [""] * (len(hdr) - len(r))
        out.append(" & ".join(inline(c, refmap) for c in r[:len(hdr)]) + r" \\")
    if not long:
        out.append(r"\bottomrule")
    out.append(r"\end{" + env + "}")
    return "\n".join(out) + "\n"


# Markdown-report cross-references -> LaTeX labels (only those the LaTeX report defines).
REF_MAP = {
    "§4.4": r"Section~\ref{sec:gpu-run}", "§6.3": r"Section~\ref{sec:ablations}", "§6.7": r"Section~\ref{sec:newuser}",
    "§6.8": r"Section~\ref{sec:calibration}", "§6.2": r"Section~\ref{sec:loso}", "§6.5": r"Section~\ref{sec:adapt}",
    "§6.6": r"Section~\ref{sec:closedloop}", "§3": r"Section~\ref{sec:replication}", "§4.1": r"Section~\ref{sec:sfegatplus}",
    "§7.3-7.5": r"Sections~\ref{sec:tools}--\ref{sec:security}", "§7.4": r"Section~\ref{sec:tools}",
    "Tables 2b-2c": r"Tables~\ref{tab:gpu-sd}--\ref{tab:gpu-stats}", "Tables 13-15": r"Tables~\ref{tab:calib}--\ref{tab:calib-cl}",
    "Tables 1b, 2b, 2c, 3 and 4b": r"Tables~\ref{tab:tcv}, \ref{tab:gpu-sd}, \ref{tab:gpu-stats}, \ref{tab:loso} and \ref{tab:abl-gpu}",
    "(Table 1)": r"(Table~\ref{tab:deviations})", "Table 4b": r"Table~\ref{tab:abl-gpu}", "Table 2c": r"Table~\ref{tab:gpu-stats}",
    "Table 5": r"Table~\ref{tab:errp}", "Appendix A": r"Appendix~\ref{app:repro}",
    "Table 7b": r"Table~\ref{tab:cl-gpu}", "Table 2b": r"Table~\ref{tab:gpu-sd}", "Table 1, ": r"Table~\ref{tab:deviations}, ",
    "§4.3": r"Section~\ref{sec:errp-loop}", "§4.2": r"Section~\ref{sec:intent}",
    "§6.5-6.6": r"Sections~\ref{sec:adapt} and~\ref{sec:closedloop}",
}
LONG = {"form10", "form10_2", "md_17", "form13"}
WIDTHS = {
    "form10": [r">{\raggedright\arraybackslash}p{1.1cm}", r">{\raggedright\arraybackslash}p{1.7cm}",
               r">{\raggedright\arraybackslash}p{2.2cm}",
               r">{\raggedright\arraybackslash}p{1.9cm}", r">{\raggedright\arraybackslash}p{1.6cm}",
               r">{\raggedright\arraybackslash}p{3.2cm}", r">{\raggedright\arraybackslash}X",
               r">{\raggedright\arraybackslash}p{1.5cm}"],
    "form13": [r">{\raggedright\arraybackslash}p{3.7cm}", r">{\raggedright\arraybackslash}X",
               r">{\raggedright\arraybackslash}p{2.2cm}", r">{\raggedright\arraybackslash}X",
               r">{\raggedright\arraybackslash}X"],
    "md_17": [r">{\raggedright\arraybackslash}p{3.2cm}", r">{\raggedright\arraybackslash}X",
              r">{\raggedright\arraybackslash}p{4.3cm}"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "docs", "report", "SilentAssist-CL-report.md"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "report", "latex", "tables"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = open(a.src, encoding="utf-8").read()
    done = []
    for key, hdr, rows in parse(md):
        tex = render(hdr, rows, REF_MAP, long=key in LONG, widths=WIDTHS.get(key))
        open(os.path.join(a.out, key + ".tex"), "w", encoding="utf-8").write(
            f"% generated by research/scripts/report_tables_tex.py from {os.path.basename(a.src)}; do not edit\n" + tex)
        done.append(f"{key}({len(rows)}x{len(hdr)})")
    print(len(done), "tables:", " ".join(done))


if __name__ == "__main__":
    main()
