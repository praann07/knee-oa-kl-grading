"""Mechanical port of paper/paper.tex (IEEEtran) to the MIDL 2027 / PMLR template.

Formatting only: it swaps the preamble, author block, keyword/float environments,
citation commands and bibliography call. It does not add, remove or rewrite any
sentence. Run:  python -I paper/midl/port_to_midl.py
Output: paper/midl/paper_midl.tex  (compile in paper/midl with pdflatex + bibtex)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "paper.tex"
OUT = HERE / "paper_midl.tex"

src = SRC.read_text(encoding="utf8")

# ---- split the source into: title/abstract/body ---------------------------
m_title = re.search(r"\\title\{(.*?)\}\s*\n", src, re.S)
assert m_title, "title not found"
title = m_title.group(1).strip()

m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S)
assert m_abs, "abstract not found"
abstract = m_abs.group(1).strip()

m_kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", src, re.S)
assert m_kw, "keywords not found"
keywords = m_kw.group(1).strip()

i_body = src.index(r"\section{Introduction}")
i_end = src.index(r"\balance")
body = src[i_body:i_end]

# ---- body transforms (formatting only) ------------------------------------
body = body.replace(r"\begin{table*}", r"\begin{table}").replace(r"\end{table*}", r"\end{table}")
body = body.replace(r"\columnwidth", r"\linewidth")
# MIDL: no font-size changes in main text or tables
body = re.sub(r"^\\footnotesize\s*\n", "", body, flags=re.M)

# "Name et al. \cite{K}"  ->  "\citet{K}"   (log every replacement)
log = []


def tcite(m):
    log.append((m.group(0), r"\citet{%s}" % m.group(2)))
    return r"\citet{%s}" % m.group(2)


pat = re.compile(
    r"([A-Z][A-Za-z]+(?:~[A-Z][A-Za-z]+)?(?: and [A-Z][A-Za-z~]+(?:~[A-Z][A-Za-z]+)?)?)"
    r"(?:~\\textit\{et al\.\}|\s+et al\.)?\\?\s*(?:\d{4}\s+)?\\cite\{([A-Za-z0-9]+)\}"
)
# restrict to the known author-named citations to avoid touching "(\cite{..})" lists
KNOWN = {
    "Antony2016", "Tiulpin2018", "Chen2019", "Yong2022", "Jain2024", "Pi2023",
    "Jeong2025", "Momenpour2025", "Alkhatatbeh2026", "BenAmmar2026", "AGENet2026",
}


def tcite_checked(m):
    return tcite(m) if m.group(2) in KNOWN else m.group(0)


body = pat.sub(tcite_checked, body)
body = body.replace(r"Ben \citet{BenAmmar2026}", r"\citet{BenAmmar2026}")  # regex left a stray "Ben "


# ---- wide tables: MIDL forbids shrinking fonts, so re-lay them out ----------
def split_arms_table(block):
    """tab:arms has 11 columns; stack it as two panels (same rows, same numbers)."""
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}\n(.*?)\\end\{tabular\}", block, re.S)
    lines = m.group(1).strip("\n").split("\n")
    a, b = [], []
    for ln in lines:
        s = ln.strip()
        if s.startswith("\\toprule") or s.startswith("\\midrule") or s.startswith("\\bottomrule"):
            a.append(s)
            b.append(s)
            continue
        cells = [c.strip() for c in s.rstrip("\\").rstrip().split(" & ")]
        # careful: the row ends with "\\" ; rstrip("\\") removed both backslashes
        assert len(cells) == 11, (len(cells), s)
        a.append(" & ".join([cells[0], cells[2], cells[3], cells[4], cells[5], cells[6]]) + r" \\")
        b.append(" & ".join([cells[0], cells[1], cells[7], cells[8], cells[9], cells[10]]) + r" \\")
    tab_a = (
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.33\\linewidth}lrrrr}\n"
        + "\n".join(a)
        .replace("Acc.\\ raw (\\%)", "\\shortstack[r]{Acc.\\ raw\\\\(\\%)}")
        .replace("Acc.\\ tuned (\\%)", "\\shortstack[r]{Acc.\\ tuned\\\\(\\%)}")
        + "\n\\end{tabular}"
    )
    tab_b = (
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.40\\linewidth}lrrrr}\n"
        + "\n".join(b) + "\n\\end{tabular}"
    )
    new_inner = (
        "\\centering\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "{\\raggedright (a) Accuracy\\par}\\smallskip\n" + tab_a + "\n\\bigskip\n"
        "{\\raggedright (b) Initialisation, agreement and class-balanced metrics (same rows)\\par}\\smallskip\n"
        + tab_b + "\n"
    )
    head = block[: block.index("\\centering")]
    return head + new_inner + "\\end{table}"


def fix_compare_table(block):
    block = re.sub(
        r"\\begin\{tabular\}\{llp\{3\.0cm\}p\{8\.4cm\}\}",
        r"\\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.27\\linewidth}l"
        r">{\\raggedright\\arraybackslash}p{0.20\\linewidth}>{\\raggedright\\arraybackslash}p{0.33\\linewidth}}",
        block,
    )
    return block


def apply_to_table(text, label, fn):
    i = text.index("\\label{%s}" % label)
    s = text.rindex("\\begin{table}", 0, i)
    e = text.index("\\end{table}", i) + len("\\end{table}")
    return text[:s] + fn(text[s:e]) + text[e:]


body = apply_to_table(body, "tab:arms", split_arms_table)
body = apply_to_table(body, "tab:compare", fix_compare_table)

header = r"""% =====================================================================
% GENERATED by port_to_midl.py from ../paper.tex  -- do not edit by hand;
% edit paper.tex (or, for submission, rewrite the text yourself) and re-run.
%
% POLICY WARNING (MIDL 2027 author instructions, Policy on the use of LLMs):
% "Generating research ideas, study designs, analyses, results, or substantive
% text with an LLM is not allowed." The prose below was drafted with an LLM
% assistant and is a SCAFFOLD ONLY. The human authors must write the abstract,
% introduction, discussion, limitations and conclusion themselves before
% submission. See paper/midl/HUMAN_CHECKLIST.md.
% =====================================================================
\documentclass{midl}

\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{textcomp}
\usepackage{microtype}
\graphicspath{{../figures/}}
\newcommand{\qwk}{\ensuremath{\kappa}}
\emergencystretch=2em % line-breaking tolerance only; font size, spacing and margins untouched

\jmlrvolume{-- Under Review}
\jmlryear{2027}
\jmlrworkshop{Full Paper -- MIDL 2027 submission}
\editors{Under Review for MIDL 2027}

\title[Auditing the Knee OA Severity Benchmark]{@@TITLE@@}

\midlauthor{\Name{M. Som Praneeth} \Email{cb.sc.u4aie24029@cb.students.amrita.edu}\\
\Name{Charith Dasari} \Email{cb.sc.u4aie24014@cb.students.amrita.edu}\\
\addr Department of Artificial Intelligence and Engineering, Amrita Vishwa Vidyapeetham, Coimbatore, India}

\begin{document}

\maketitle

\begin{abstract}
@@ABSTRACT@@
\end{abstract}

\begin{keywords}
@@KEYWORDS@@
\end{keywords}

""".replace("@@TITLE@@", title).replace("@@ABSTRACT@@", abstract).replace("@@KEYWORDS@@", keywords)

footer = r"""
\clearpage % references, acknowledgements and appendices do not count toward the page limit
\bibliography{../references}

\end{document}
"""

OUT.write_text(header + body + footer, encoding="utf8")
print("wrote", OUT, "bytes", OUT.stat().st_size)
print("citet replacements:", len(log))
for a, b in log:
    print("  ", a, "->", b)
