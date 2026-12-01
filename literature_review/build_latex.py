"""
Build the LaTeX and PDF versions of the literature review from the Markdown file.

    python build_latex.py      # writes task_based_models_literature_review.tex and .pdf

Requires pandoc and xelatex. Display equations (```math blocks) become LaTeX display
math; maths written inline in the text (Greek letters, subscripts such as gamma_K(i),
operators) is converted to inline LaTeX maths.
"""
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "task_based_models_literature_review"
SRC = os.path.join(HERE, BASE + ".md")

GREEK = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ζ": r"\zeta", "ε": r"\varepsilon",
    "η": r"\eta", "θ": r"\theta", "ι": r"\iota", "κ": r"\kappa", "λ": r"\lambda",
    "μ": r"\mu", "ν": r"\nu", "π": r"\pi", "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau",
    "φ": r"\phi", "ϕ": r"\phi", "ψ": r"\psi", "ω": r"\omega", "ϱ": r"\varrho",
    "Φ": r"\Phi", "Ω": r"\Omega", "Λ": r"\Lambda", "Δ": r"\Delta", "ℓ": r"\ell",
}
GREEK_CHARS = "".join(GREEK)


def tex_atom(s):
    return "".join(GREEK.get(ch, ch) + (" " if ch in GREEK and GREEK[ch][-1].isalpha() else "") for ch in s).strip()


def sub(m):
    base, s, arg = m.group(1), m.group(2).strip("{}"), m.group(3) or ""
    s_tex = r"\text{%s}" % s if (len(s) > 1 and s.isalpha() and s.lower() == s) or s in ("TFP",) else tex_atom(s)
    arg_tex = tex_atom(arg)
    return "$%s_{%s}%s$" % (tex_atom(base), s_tex, arg_tex)


def inline_math(line):
    # special symbols first
    line = line.replace("μ̂\\_A", r"$\hat{\mu}_A$").replace("μ̂_A", r"$\hat{\mu}_A$")
    line = line.replace("ζ̄", r"$\bar{\zeta}$").replace("β̃", r"$\tilde{\beta}$")
    line = line.replace("π̄", r"$\bar{\pi}$").replace("ī", r"$\bar{\imath}$")
    line = line.replace("ṅ", r"$\dot n$").replace("Ṅ", r"$\dot N$")
    line = line.replace(r"\[0, 1\]", "$[0, 1]$").replace(r"\[N − 1, N\]", "$[N - 1, N]$")
    line = re.sub(r"([%s])\(([a-zA-Z%s])\)" % (GREEK_CHARS, GREEK_CHARS),
                  lambda m: "$%s(%s)$" % (GREEK[m.group(1)], tex_atom(m.group(2))), line)
    line = line.replace("p(i) = min{w/γ\\_L(i), R/γ\\_K(i)}",
                        r"$p(i) = \min\{w/\gamma_L(i),\, R/\gamma_K(i)\}$")
    # exponents written as K^α, L^(1−α), 10^4
    line = re.sub(r"([A-Za-z0-9]+)\^\(([^)]*)\)", lambda m: "$%s^{%s}$" % (m.group(1), tex_atom(m.group(2).replace("−", "-"))), line)
    line = re.sub(r"([A-Za-z0-9]+)\^([0-9]+|[%s])" % GREEK_CHARS, lambda m: "$%s^{%s}$" % (m.group(1), tex_atom(m.group(2))), line)
    # subscripted symbols written as gamma\_K(i), s\_exp, X\_A
    line = re.sub(r"(?<![\\$A-Za-z])([A-Za-z%s]{1,2})\\?_(\{?[A-Za-z0-9]+\}?)(\([a-zA-Z%s]\))?" % (GREEK_CHARS, GREEK_CHARS),
                  sub, line)
    # remaining Greek letters and math operators outside $...$
    parts = re.split(r"(\$[^$]*\$)", line)
    out = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append(p)
            continue
        p = re.sub("[%s]" % GREEK_CHARS, lambda m: "$%s$" % GREEK[m.group(0)], p)
        out.append(p)
    line = "".join(out)
    # merge whole formula spans ("$\\psi$ = $\\lambda$/(1 − $\\phi$)") into one inline formula
    ops = {"<": "<", ">": ">", "=": "=", "≤": r"\le ", "≥": r"\ge ", "≡": r"\equiv ", "∈": r"\in ",
           "→": r"\to ", "≪": r"\ll ", "≫": r"\gg ", "·": r"\cdot ", "+": "+", "−": "-", "/": "/", "×": r"\times "}
    tok = r"(?:\$[^$]+\$|(?<![A-Za-z\\])[A-Za-z](?![A-Za-z'])|\d+(?:\.\d+)?(?!\.?\d*%)|[()]|[<>=≤≥≡∈→≪≫·+−/×])"
    span = re.compile(tok + r"(?:[ ]*" + tok + r")*")

    def fix(m):
        sp = m.group(0)
        toks = re.findall(tok, sp)
        if len(toks) < 2 or not any(t in ops for t in toks):
            return sp
        pre = post = ""
        while sp.startswith("(") and sp.count("(") > sp.count(")"):
            pre, sp = pre + "(", sp[1:]
        while (sp.endswith(")") and sp.count(")") > sp.count("(")) or sp.endswith("("):
            ch, sp = sp[-1], sp[:-1]
            ws = sp[len(sp.rstrip()):]          # keep the space before a moved bracket
            post, sp = ws + ch + post, sp.rstrip()
        body = re.sub(r"\$([^$]+)\$",
                      lambda k: k.group(1) + (" " if re.search(r"\\[A-Za-z]+$", k.group(1)) else ""), sp)
        body = "".join(ops.get(ch, ch) if ch in ops and ch not in "<>=+/" else ch for ch in body)
        return "%s$%s$%s" % (pre, body.strip(), post)

    line = span.sub(fix, line)
    return line


def convert(md):
    out, in_math = [], False
    for ln in md.splitlines():
        if ln.startswith("```math"):
            out.append("$$")
            in_math = True
            continue
        if in_math and ln.startswith("```"):
            out.append("$$")
            in_math = False
            continue
        if in_math:
            out.append(ln)
            continue
        if ln.startswith("# "):            # title goes into the YAML block
            continue
        if re.match(r"^[A-Z][a-z]{2} \d{1,2}, \d{4} · ", ln):   # byline
            continue
        if ln.startswith("| Rungcharoenkitkul"):      # long name in a narrow table column
            ln = ln.replace("Rungcharoenkitkul", "Rungcharoen`\\-`{=latex}kitkul", 1)
        if ln.startswith("!["):                       # images: drop alt text (caption follows below)
            out.append(re.sub(r"^!\[[^\]]*\]", "![]", ln) + "{width=100%}")
            continue
        out.append(inline_math(ln))
    body = "\n".join(out)
    title = re.search(r"^# (.*)$", md, re.M).group(1)
    date = re.search(r"^([A-Z][a-z]{2} \d{1,2}, \d{4}) · (.*)$", md, re.M)
    yaml = "---\ntitle: \"%s\"\nauthor: \"%s\"\ndate: \"%s\"\n---\n\n" % (title, date.group(2), date.group(1))
    return yaml + body


HEADER = r"""
\usepackage{amsmath,amssymb}
\usepackage{newunicodechar}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{≤}{\ensuremath{\le}}
\newunicodechar{≥}{\ensuremath{\ge}}
\newunicodechar{≪}{\ensuremath{\ll}}
\newunicodechar{≫}{\ensuremath{\gg}}
\newunicodechar{∞}{\ensuremath{\infty}}
\newunicodechar{→}{\ensuremath{\to}}
\newunicodechar{∈}{\ensuremath{\in}}
\newunicodechar{≡}{\ensuremath{\equiv}}
\newunicodechar{·}{\ensuremath{\cdot}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{∫}{\ensuremath{\int}}
\newunicodechar{⊆}{\ensuremath{\subseteq}}
\newunicodechar{𝒯}{\ensuremath{\mathcal{T}}}
\newunicodechar{𝒜}{\ensuremath{\mathcal{A}}}
\newunicodechar{𝒞}{\ensuremath{\mathcal{C}}}
\usepackage{microtype}
\usepackage{booktabs}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
"""


def main():
    md = open(SRC, encoding="utf-8").read()
    pmd = os.path.join(HERE, "_build.md")
    open(pmd, "w", encoding="utf-8").write(convert(md))
    hdr = os.path.join(HERE, "_header.tex")
    open(hdr, "w").write(HEADER)
    common = ["pandoc", pmd, "--from", "markdown+tex_math_dollars+smart", "--pdf-engine=xelatex",
              "-V", "geometry:a4paper,margin=2.5cm", "-V", "fontsize=11pt", "-V", "documentclass=article",
              "-V", "colorlinks=true", "-V", "linkcolor=blue", "-V", "urlcolor=blue",
              "--toc", "-H", hdr, "--resource-path", HERE]
    subprocess.run(common + ["--standalone", "-o", os.path.join(HERE, BASE + ".tex")], check=True)
    subprocess.run(common + ["-o", os.path.join(HERE, BASE + ".pdf")], check=True)
    os.remove(pmd)
    os.remove(hdr)


if __name__ == "__main__":
    main()
