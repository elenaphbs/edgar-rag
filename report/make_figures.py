"""Figures for the report. Run from the repo root: uv run --with matplotlib python report/make_figures.py"""
import glob, os, sys
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append("backend")
from config import config  # noqa: E402
from document_processor import DocumentProcessor  # noqa: E402

BLUE, INK, INK2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OUT = os.path.join("report", "figures")
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS})

dp = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
prose, tables, per_co = [], [], Counter()
for f in sorted(glob.glob("data/sec_filings/*/*.md")):
    _, chunks = dp.process_filing_document(f)
    for c in chunks:
        (tables if c.is_table else prose).append(len(c.raw_text))
        per_co[c.ticker] += 1


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# Chunk length: prose and tables as small multiples, same scale
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=False)
bins = range(0, 5001, 250)
for ax, data, title in ((axes[0], prose, f"Prose chunks (n = {len(prose):,})"),
                        (axes[1], tables, f"Table chunks (n = {len(tables):,})")):
    ax.hist(data, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
    ax.axvline(config.CHUNK_SIZE, color=INK2, linestyle="--", linewidth=1)
    ax.text(config.CHUNK_SIZE + 80, ax.get_ylim()[1] * 0.9, "chunk size\n1,500", color=INK2, fontsize=7.5, va="top")
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Characters")
    style(ax)
axes[0].set_ylabel("Chunks")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chunk_length.pdf"))

# Chunks per company, sorted
items = per_co.most_common()[::-1]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh([t for t, _ in items], [n for _, n in items], color=BLUE, height=0.7)
for i, (_, n) in enumerate(items):
    if i in (0, len(items) - 1):
        ax.text(n + 10, i, f"{n:,}", va="center", fontsize=7.5, color=INK)
ax.set_xlabel("Chunks (10-K + 10-Q)")
ax.tick_params(axis="y", labelsize=7.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chunks_per_company.pdf"))
print("saved", os.listdir(OUT))
