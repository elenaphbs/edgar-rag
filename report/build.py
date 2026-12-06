"""Build report.pdf from report.md: pandoc converts the body, report.tex (course template) wraps it.
Usage (from report/): python3 build.py"""
import re
import subprocess

md = open("report.md", encoding="utf-8").read()

# Title, team and repository go in the template's title block, not the body
md = md[md.index("## 1 Executive Summary"):]
# LaTeX numbers sections itself
md = re.sub(r"^(#{2,4}) \d+(\.\d+)* ", r"\1 ", md, flags=re.M)
# Notes to ourselves about the PDF
md = re.sub(r"^\*\[For the PDF[^\n]*\n", "", md, flags=re.M)

FIG = r"""```{=latex}
\begin{figure}[tbp]\centering
\includegraphics[width=%s]{figures/%s}
\caption{%s}
\end{figure}
```
"""
# System diagram replaces the text drawing
diagram = FIG % (r"\linewidth", "architecture.pdf",
            "System overview. Online: question to answer with passage-level sec.gov citations. Offline: ingestion into Weaviate.")
md = re.sub(r"```\n +┌.*?```\n", lambda m: diagram, md, flags=re.S)
md = md.replace("#### What the analysis changed",
                FIG % (r"\linewidth", "chunk_length.pdf",
                "Chunk length in characters. Dashed line: the 1,500-character chunk size.")
                + "\n#### What the analysis changed")
md = md.replace("#### Where the chunks come from",
                FIG % (r"0.75\linewidth", "chunks_per_company.pdf", "Chunks per company (10-K and 10-Q together).")
                + "\n#### Where the chunks come from")

body = subprocess.run(
    ["pandoc", "-f", "markdown-implicit_figures", "-t", "latex", "--shift-heading-level-by=-1",
     "--no-highlight", "--wrap=preserve"],
    input=md, capture_output=True, text=True, check=True).stdout

# Characters pdflatex's utf8 input does not know
for a, b in {"≤": r"$\le$", "≥": r"$\ge$", "→": r"$\rightarrow$", "×": r"$\times$",
             "·": r"$\cdot$", "≈": r"$\approx$"}.items():
    body = body.replace(a, b)
# Long code names (Qwen/Qwen3-8B, /api/xbrl/companyfacts) may break after / and -
body = re.sub(r"\\texttt\{([^{}]*)\}",
              lambda m: r"\texttt{" + m.group(1).replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}") + "}",
              body)
# A thin rule between body rows: long cells wrap, and rows are hard to tell apart without it
def rule_rows(m):
    rows = m.group(2).split("\\\\\n")  # row ends; the last piece is empty
    return m.group(1) + "\\\\ \\midrule[0.2pt]\n".join(rows[:-2]) + ("\\\\ \\midrule[0.2pt]\n" if len(rows) > 2 else "") + "\\\\\n".join(rows[-2:])
body = re.sub(r"(\\endlastfoot\n)(.*?)(?=\\end\{longtable\})", rule_rows, body, flags=re.S)
# Unnumbered back matter
body = body.replace(r"\section{Contributions}", r"\section*{Contributions}")
body = body.replace(r"\section{References}", r"\section*{References}")
open("body.tex", "w", encoding="utf-8").write(body)

for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                   check=True, stdout=subprocess.DEVNULL)
print("built report.pdf")
