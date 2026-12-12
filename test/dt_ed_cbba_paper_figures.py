"""Figs. 2-4 of the DT-ED-CBBA paper, drawn from the formal trials.

The data comes from test/dt_ed_cbba_paper_stats.py (the same code that writes
paper_stats.json), so the figures and Table I always share one source.

  Fig. 2  fig2_validity.pdf     valid runs against packet loss, by team size and topology
  Fig. 3  fig3_link_bytes.pdf   mean link-attempt MB against loss, 24 robots, log scale
  Fig. 4  fig4_composition.pdf  link-attempt MB by message type, 24 robots, sparse graph,
                                30% and 60% loss

Usage: python test/dt_ed_cbba_paper_figures.py [RESULTS_DIR] [OUT_DIR]
Defaults: RESULTS_DIR = results/dt_ed_cbba/formal, OUT_DIR = RESULTS_DIR/figures
Requires Matplotlib.
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "dt_ed_cbba_paper_stats", ROOT / "test" / "dt_ed_cbba_paper_stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)

# Short method names as in the draft's legends.
SHORT = dict(standard="Standard", ed="ED", refresh="Refresh/5", dt="DT-ED")
STYLE = dict(
    standard=dict(color="#222222", ls=":", marker="s", mfc="white"),
    ed=dict(color="#b5520f", ls="--", marker="x"),
    refresh=dict(color="#1f5aa6", ls="-.", marker="o", mfc="white"),
    dt=dict(color="#0b7a5a", ls="-", marker="^"),
)
TOPOLOGY = dict(threshold="Minimum connected range", full="Fully connected")
PARTS = (("state", "Full-state broadcasts", "#2457a0"),
         ("digest", "Digests", "#0b8f6e"),
         ("request", "Repair requests", "#a3460f"),
         ("repair", "Repair responses", "#7a4fa3"))

plt.rcParams.update({
    "font.family": ["DejaVu Sans"], "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
LINE = dict(lw=1.4, ms=4.5, mew=1.0)


def pct(xs):
    return [100 * x for x in xs]


def method_legend(fig, axes):
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.6)


def fig2_validity(data, out):
    xs = pct(data["losses"])
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.3), sharex=True, sharey=True)
    for a, panel in zip(axes.flat, data["panels"]):
        for m, cell in panel["methods"].items():
            frac = [100 * v / n for v, n in zip(cell["valid"], cell["runs"])]
            a.plot(xs, frac, label=SHORT[m], **STYLE[m], **LINE)
        a.set_title(f"{panel['size']} robots")
        a.set_xticks(xs)
        a.set_ylim(-4, 106)
        a.set_yticks([0, 25, 50, 75, 100])
        a.grid(axis="x", visible=False)
    for row, topology in zip(axes, ("threshold", "full")):
        row[0].set_ylabel(f"{TOPOLOGY[topology]}\nValid runs (%)")
    for a in axes[-1]:
        a.set_xlabel("Packet loss (%)")
    method_legend(fig, axes[0, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.8)
    fig.savefig(out)
    plt.close(fig)


def fig3_link_bytes(data, out):
    xs = pct(data["losses"])
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
    for a, panel in zip(axes, data["panels"]):
        for m, mb in panel["methods"].items():
            a.plot(xs, mb, label=SHORT[m], **STYLE[m], **LINE)
        a.set_title(TOPOLOGY[panel["topology"]])
        a.set_yscale("log")
        a.set_xticks(xs)
        a.set_xlabel("Packet loss (%)")
        a.grid(axis="x", visible=False)
        a.grid(axis="y", which="minor", color="#f2f2f2", linewidth=0.4)
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel(f"Mean link-attempt MB\n({data['size']} robots, log scale)")
    method_legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out)
    plt.close(fig)


def fig4_composition(data, out):
    panels = data["panels"]
    top = max(sum(b[f"{k}_mb"] for k, _, _ in PARTS) for p in panels for b in p["bars"])
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
    for a, panel in zip(axes, panels):
        bars = panel["bars"]
        x = range(len(bars))
        bottom = [0.0] * len(bars)
        for key, label, colour in PARTS:
            h = [b[f"{key}_mb"] for b in bars]
            a.bar(x, h, 0.62, bottom=bottom, color=colour, label=label, zorder=2)
            bottom = [lo + hi for lo, hi in zip(bottom, h)]
        for i, b in enumerate(bars):
            a.annotate(f"{b['valid']}/{b['runs']} valid", (i, bottom[i]), xytext=(0, 3),
                       textcoords="offset points", ha="center", va="bottom", fontsize=8)
        a.set_xticks(list(x), [SHORT[b["method"]] for b in bars])
        a.set_title(f"{round(100 * panel['loss'])}% packet loss")
        a.set_ylim(0, top * 1.2)
        a.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean link-attempt MB")
    method_legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out)
    plt.close(fig)


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out_dir = Path(argv[2]) if len(argv) > 2 else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = stats.compute(results_dir)
    for name, draw in (("fig2_validity", fig2_validity), ("fig3_link_bytes", fig3_link_bytes),
                       ("fig4_composition", fig4_composition)):
        path = out_dir / f"{name}.pdf"
        draw(data[name], path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv)
